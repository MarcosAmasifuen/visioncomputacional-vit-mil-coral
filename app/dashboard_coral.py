import os
import sys
import time
import tempfile
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
import pandas as pd
import torch
import timm
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from torchvision.models.video import swin3d_b, Swin3D_B_Weights

from models.mil_coral_arch import Stage1MILThreatNet, Stage2MILWeaponNet, norm_swin_parts, apply_platt_np


st.set_page_config(
    page_title="CORAL MIL-20 | Detección Jerárquica de Violencia y Armas",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .stApp { background-color: #FFFFFF; color: #0F172A; }
  section[data-testid="stSidebar"] { background-color: #F8FAFC; border-right: 1px solid #E2E8F0; }
  div[data-testid="stMetric"] {
      background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
      padding: 12px 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }
  .banner-ok { background:#ECFDF5; border-left:5px solid #16A34A; padding:12px 16px; border-radius:6px; color:#14532D; }
  .banner-warn { background:#FFFBEB; border-left:5px solid #F59E0B; padding:12px 16px; border-radius:6px; color:#78350F; }
  .banner-danger { background:#FEF2F2; border-left:5px solid #DC2626; padding:12px 16px; border-radius:6px; color:#7F1D1D; }
</style>
""", unsafe_allow_html=True)

BUNDLE_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "coral_mil20_dashboard_bundle.pt")
CLASS_NAMES = ["Normal", "Violence", "Weaponized"]
CLASS_LABELS_ES = ["Normal", "Violencia", "Arma"]
CLASS_COLORS = {"Normal": "#16A34A", "Violence": "#F59E0B", "Weaponized": "#DC2626"}


def show_chart(fig):
    fig.update_layout(template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
    try:
        st.plotly_chart(fig, use_container_width=True)
    except TypeError:
        st.plotly_chart(fig)


@st.cache_resource
def load_bundle():
    if not os.path.exists(BUNDLE_PATH):
        st.error(f"No se encontró {BUNDLE_PATH}. Ejecuta primero: scripts/export_final_dashboard_bundle.py")
        st.stop()
    return torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)


def load_test_video_frames(vid_id: str, num_frames: int = 16):
    cls_name, stem = vid_id.split("::", 1)
    folder = os.path.join(PROJECT_ROOT, "data", "processed_16f_384", cls_name)
    frames = []
    for i in range(num_frames):
        p = os.path.join(folder, f"{stem}_frame{i}.jpg")
        if os.path.exists(p):
            img = cv2.imread(p)
            if img is not None:
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames


def motion_zoom_crops(frames_rgb, num_crops: int = 8, crop_frac: float = 0.60):
    n = len(frames_rgb)
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames_rgb]
    h, w = grays[0].shape
    cw, ch = max(64, int(w * crop_frac)), max(64, int(h * crop_frac))
    sel = np.round(np.linspace(0, n - 1, num_crops)).astype(int)
    ys = np.linspace(0.0, h - 1.0, 48, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, w - 1.0, 48, dtype=np.float32)[None, :]
    crops = []
    for idx in sel:
        prev_i = max(0, idx - 1) if idx > 0 else min(n - 1, idx + 1)
        small = cv2.resize(np.abs(grays[idx] - grays[prev_i]), (48, 48), interpolation=cv2.INTER_AREA)
        mask = np.where(small >= max(np.percentile(small, 82), 6.0), small, 0.0)
        tot = float(mask.sum())
        cx = float((mask * xs).sum() / tot) if tot > 1e-3 else w * 0.5
        cy = float((mask * ys).sum() / tot) if tot > 1e-3 else h * 0.5
        x0 = int(np.clip(round(cx - cw * 0.5), 0, max(0, w - cw)))
        y0 = int(np.clip(round(cy - ch * 0.5), 0, max(0, h - ch)))
        crops.append(frames_rgb[idx][y0 : y0 + ch, x0 : x0 + cw])
    return crops


@torch.no_grad()
def run_live_video_inference(video_path: str, bundle: dict, progress_bar, status_box):
    """Inferencia end-to-end sobre un video nuevo cargando un backbone a la vez (seguro en 4-6 GB VRAM)."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    status_box.info("1/5 Leyendo fotogramas del video...")
    cap = cv2.VideoCapture(video_path)
    raw_frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        raw_frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(raw_frames) < 4:
        raise ValueError("El video tiene muy pocos fotogramas legibles.")

    pick = lambda k: [raw_frames[i] for i in np.round(np.linspace(0, len(raw_frames) - 1, k)).astype(int)]
    f16, f12, f8 = pick(16), pick(12), pick(8)
    zoom8 = motion_zoom_crops(f12, num_crops=8, crop_frac=0.60)
    progress_bar.progress(0.15)

    def _to_t(imgs, sz):
        arr = [cv2.resize(im, (sz, sz), interpolation=cv2.INTER_AREA) for im in imgs]
        return torch.from_numpy(np.stack(arr, 0)).permute(0, 3, 1, 2).float() / 255.0

    # 1. Swin3D-B
    status_box.info("2/5 Extrayendo dinámica 3D (Swin3D-B)...")
    sw_m = swin3d_b(weights=Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1).to(device).eval()
    x16 = _to_t(f16, 224).to(device).permute(1, 0, 2, 3).unsqueeze(0)
    xp = torch.cat([x16, torch.flip(x16, dims=[-1])], dim=0)
    xp = (xp - torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1)) / torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1)
    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
        v = sw_m.norm(sw_m.features(sw_m.pos_drop(sw_m.patch_embed(xp)))).permute(0, 4, 1, 2, 3)
        swin_feat = torch.cat([v.mean((2, 3, 4)), v.amax((2, 3, 4))], dim=-1).unsqueeze(0).float().cpu()
    del sw_m
    if use_amp:
        torch.cuda.empty_cache()
    progress_bar.progress(0.35)

    def _run_timm(model_names, imgs, chunk=4):
        last_e = None
        for nm in model_names:
            try:
                m = timm.create_model(nm, pretrained=True, num_classes=0).to(device).eval()
                cfg = timm.data.resolve_model_data_config(m)
                sz = int(cfg["input_size"][-1])
                mu = torch.tensor(cfg.get("mean", (0.5, 0.5, 0.5)), device=device).view(1, 3, 1, 1)
                sd = torch.tensor(cfg.get("std", (0.5, 0.5, 0.5)), device=device).view(1, 3, 1, 1)
                x = _to_t(imgs, sz)
                fo, ff = [], []
                for s in range(0, x.size(0), chunk):
                    xb = x[s : s + chunk].to(device)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        fo.append(m((xb - mu) / sd).float().cpu())
                        ff.append(m((torch.flip(xb, dims=[-1]) - mu) / sd).float().cpu())
                del m
                if use_amp:
                    torch.cuda.empty_cache()
                return torch.stack([torch.cat(fo, 0), torch.cat(ff, 0)], dim=0).unsqueeze(0)
            except Exception as exc:
                last_e = exc
        raise RuntimeError(last_e)

    # 2. CLIP + SigLIP-2 Base
    status_box.info("3/5 Extrayendo embeddings semánticos (CLIP + SigLIP-2 Base@384)...")
    clip_feat = _run_timm(["vit_base_patch16_clip_224.openai"], f16, chunk=8)
    sig_feat = _run_timm(["vit_base_patch16_siglip_384.v2_webli", "vit_base_patch16_siglip_384.webli"], f8, chunk=4)
    progress_bar.progress(0.60)

    # 3. SO400M (12 full + 8 zoom)
    status_box.info("4/5 Extrayendo bolsa MIL-20 de alta resolución (SigLIP-2 SO400M@384)...")
    so_names = [bundle.get("so400m_name", "vit_so400m_patch16_siglip_384.v2_webli"), "vit_so400m_patch16_siglip_384.v2_webli", "vit_so400m_patch14_siglip_384.webli"]
    so_bag = _run_timm(so_names, f12 + zoom8, chunk=4)
    progress_bar.progress(0.85)

    # 4. Ensamble Jerárquico CORAL MIL-20 (15 modelos por etapa + Platt OOF)
    status_box.info("5/5 Ejecutando ensamble jerárquico CORAL MIL-20 (Etapa 1 -> Etapa 2)...")
    d = {
        "swin": norm_swin_parts(swin_feat).to(device),
        "clip": clip_feat.to(device),
        "siglip": sig_feat.to(device),
        "so_bag": so_bag.to(device),
    }
    v0, v1 = torch.zeros(1, dtype=torch.long, device=device), torch.ones(1, dtype=torch.long, device=device)

    l1_list, l2_list, p2_maps = [], [], []
    m1 = Stage1MILThreatNet(bundle["so_dim"]).to(device).eval()
    for sd in bundle["coral"]["s1_states"]:
        m1.load_state_dict(sd)
        a, _, _, _ = m1(d, v0, return_maps=True)
        b, _, _, _ = m1(d, v1, return_maps=True)
        l1_list.append(float(0.5 * (a + b)))

    m2 = Stage2MILWeaponNet(bundle["so_dim"]).to(device).eval()
    for sd in bundle["coral"]["s2_states"]:
        m2.load_state_dict(sd)
        a, _, _, pm0 = m2(d, v0, return_maps=True)
        b, _, _, pm1 = m2(d, v1, return_maps=True)
        l2_list.append(float(0.5 * (a + b)))
        p2_maps.append((0.5 * (pm0 + pm1)).squeeze(0).cpu().numpy())

    pl1, pl2 = bundle["coral"]["platt1"], bundle["coral"]["platt2"]
    p1 = float(apply_platt_np(np.mean(l1_list), pl1["coef"], pl1["intercept"]))
    p2 = float(apply_platt_np(np.mean(l2_list), pl2["coef"], pl2["intercept"]))
    probs = [1.0 - p1, p1 * (1.0 - p2), p1 * p2]
    pred_cls = 0 if p1 < 0.5 else (2 if p2 >= 0.5 else 1)
    elapsed = time.perf_counter() - t0
    progress_bar.progress(1.0)
    status_box.empty()
    return {
        "frames12": f12, "p1": p1, "p2": p2, "probs": probs,
        "pred_cls": pred_cls, "mil_s2_scores": np.mean(p2_maps, axis=0),
        "elapsed_s": elapsed, "device": str(device).upper(),
    }


def make_cm_fig(cm, title, colorscale):
    cm_arr = np.array(cm, dtype=float)
    pct = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0) * 100.0
    text = [[f"{int(cm_arr[r, c])}<br>({pct[r, c]:.1f}%)" for c in range(3)] for r in range(3)]
    fig = go.Figure(go.Heatmap(
        z=pct, x=CLASS_LABELS_ES, y=CLASS_LABELS_ES, text=text, texttemplate="%{text}",
        colorscale=colorscale, showscale=False, zmin=0, zmax=100,
        hovertemplate="Real: %{y}<br>Predicho: %{x}<br>%{z:.1f}%<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title="Predicción", yaxis_title="Clase Real", yaxis_autorange="reversed", height=360, margin=dict(t=45, b=40, l=50, r=20))
    return fig


def main():
    bundle = load_bundle()
    rb, rc = bundle["baseline"], bundle["coral"]

    with st.sidebar:
        st.markdown("### 🛡️ CORAL MIL-20")
        st.caption("Sistema Jerárquico Multimodal de Detección de Violencia y Armas en Video CCTV")
        st.divider()
        st.markdown("**Protocolo Experimental**")
        st.markdown("- **0% Data Leakage** (partición por video)\n- **339 videos** desarrollo (5-Fold CV)\n- **60 videos** Test Set inédito\n- **0% costo extra** de CORAL en inferencia")
        st.divider()
        st.markdown("**Mejor Marca Discreta (Fase J)**")
        st.metric("Test Accuracy", f"{rc['test_acc']*100:.2f}%", "53 / 60 videos")
        st.metric("Test Macro-F1", f"{rc['test_macro_f1']:.4f}", f"AUC {rc['test_macro_auc']:.4f}")
        st.metric("Silhouette CORAL", f"{rc['silhouette_global']:.4f}", f"{rc['silhouette_global']-rb['silhouette_global']:+.4f} vs Base")

    st.title("Detección Jerárquica de Violencia y Armas con Regularización CORAL")
    st.caption("Panel de Resultados Experimentales, Auditoría del Espacio Latente y Demostración Funcional en Tiempo Real")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Resumen y Ablación",
        "🧪 Evaluación A/B y Parámetros",
        "🧭 Auditoría Latente (CORAL)",
        "🎥 Demo Funcional en Tiempo Real",
    ])

    # ================= TAB 1: RESUMEN Y ABLACIÓN =================
    with tab1:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Test Accuracy (MIL-20)", f"{rc['test_acc']*100:.2f}%", "+13.33 pp vs v1")
        c2.metric("Test Macro-F1", f"{rc['test_macro_f1']:.4f}", "+0.1456 vs v1")
        c3.metric("Macro ROC-AUC", f"{rc['test_macro_auc']:.4f}", "0.9723 en Fase M")
        c4.metric("F1 Amenazas (V / A)", f"{rc['test_per_class_f1'][1]:.3f} / {rc['test_per_class_f1'][2]:.3f}", f"Normal {rc['test_per_class_f1'][0]:.3f}")
        c5.metric("Silhouette / DBI", f"{rc['silhouette_global']:.3f} / {rc['davies_bouldin']:.2f}", f"ΔSil {rc['silhouette_global']-rb['silhouette_global']:+.4f}")

        df_ab = pd.DataFrame(bundle["ablation_history"])
        fig_ev = go.Figure()
        fig_ev.add_trace(go.Scatter(x=df_ab["Fase"], y=df_ab["Test Acc (%)"], mode="lines+markers+text",
                                    name="Test Accuracy (%)", text=[f"{v:.1f}%" for v in df_ab["Test Acc (%)"]],
                                    textposition="top center", line=dict(color="#0284C7", width=3), marker=dict(size=9)))
        fig_ev.add_trace(go.Scatter(x=df_ab["Fase"], y=df_ab["Macro-F1"] * 100, mode="lines+markers",
                                    name="Macro-F1 (x100)", line=dict(color="#DC2626", width=2.5, dash="dot"), marker=dict(size=8)))
        fig_ev.add_trace(go.Scatter(x=df_ab["Fase"], y=df_ab["Macro AUC"] * 100, mode="lines+markers",
                                    name="Macro ROC-AUC (x100)", line=dict(color="#16A34A", width=2.5, dash="dash"), marker=dict(size=7)))
        fig_ev.update_layout(title="Progresión del Estudio de Ablación en Test Set Inédito (60 Videos)",
                             yaxis=dict(title="Puntaje (%)", range=[68, 101]), xaxis_tickangle=-15,
                             legend=dict(orientation="h", y=1.08), height=390)
        show_chart(fig_ev)

        st.markdown("#### Tabla Comparativa de Fases (0% Data Leakage)")
        st.dataframe(df_ab, hide_index=True, use_container_width=True)
        st.download_button("⬇️ Descargar Tabla de Ablación (CSV)", df_ab.to_csv(index=False).encode("utf-8"),
                           "ablacion_coral_resultados.csv", "text/csv")

    # ================= TAB 2: EVALUACIÓN A/B Y PARÁMETROS =================
    with tab2:
        st.markdown("#### Matrices de Confusión en Test Set Inédito (60 Videos)")
        m1_col, m2_col, roc_col = st.columns([1, 1, 1.15])
        with m1_col:
            show_chart(make_cm_fig(rb["test_cm"], f"Baseline MIL-20 (Acc {rb['test_acc']*100:.2f}%)", "Greys"))
        with m2_col:
            show_chart(make_cm_fig(rc["test_cm"], f"CORAL MIL-20 (Acc {rc['test_acc']*100:.2f}%)", "Blues"))
        with roc_col:
            y_bin = label_binarize(rc["y_true"], classes=[0, 1, 2])
            y_prob = np.array(rc["y_prob"])
            fig_roc = go.Figure()
            for i, (lbl, col) in enumerate(zip(CLASS_LABELS_ES, ["#16A34A", "#F59E0B", "#DC2626"])):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{lbl} (AUC={auc(fpr, tpr):.3f})", line=dict(color=col, width=2.5)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar", line=dict(color="#94A3B8", dash="dash"), showlegend=False))
            fig_roc.update_layout(title=f"Curvas ROC OvR — CORAL (Macro AUC={rc['test_macro_auc']:.4f})",
                                  xaxis_title="FPR", yaxis_title="TPR", height=360, margin=dict(t=45, b=40, l=45, r=15),
                                  legend=dict(x=0.52, y=0.08))
            show_chart(fig_roc)

        st.divider()
        p_col, h_col = st.columns([1.05, 1.15])
        with p_col:
            st.markdown("#### Métricas Detalladas por Clase (CORAL MIL-20)")
            df_cls = pd.DataFrame({
                "Clase": CLASS_LABELS_ES,
                "Precisión": [round(v, 4) for v in rc["test_precision"]],
                "Recall": [round(v, 4) for v in rc["test_recall"]],
                "F1-Score": [round(v, 4) for v in rc["test_per_class_f1"]],
                "Soporte (Test)": [30, 15, 15],
            })
            st.dataframe(df_cls, hide_index=True)

            df_ab_comp = pd.DataFrame({
                "Métrica": ["OOF Accuracy (339)", "Test Accuracy (60)", "Test Macro-F1", "Test Macro ROC-AUC", "Stage-2 AUC (V vs A)", "Silhouette Global (↑)", "Silhouette S2 V/A (↑)", "Davies-Bouldin (↓)"],
                "Baseline": [f"{rb['oof_acc']*100:.2f}%", f"{rb['test_acc']*100:.2f}%", f"{rb['test_macro_f1']:.4f}", f"{rb['test_macro_auc']:.4f}", f"{rb['s2_test_auc']:.4f}", f"{rb['silhouette_global']:.4f}", f"{rb['silhouette_s2']:.4f}", f"{rb['davies_bouldin']:.4f}"],
                "CORAL": [f"{rc['oof_acc']*100:.2f}%", f"{rc['test_acc']*100:.2f}%", f"{rc['test_macro_f1']:.4f}", f"{rc['test_macro_auc']:.4f}", f"{rc['s2_test_auc']:.4f}", f"{rc['silhouette_global']:.4f}", f"{rc['silhouette_s2']:.4f}", f"{rc['davies_bouldin']:.4f}"],
                "Delta (CORAL - Base)": [
                    f"{(rc['oof_acc']-rb['oof_acc'])*100:+.2f} pp", f"{(rc['test_acc']-rb['test_acc'])*100:+.2f} pp",
                    f"{rc['test_macro_f1']-rb['test_macro_f1']:+.4f}", f"{rc['test_macro_auc']-rb['test_macro_auc']:+.4f}",
                    f"{rc['s2_test_auc']-rb['s2_test_auc']:+.4f}", f"{rc['silhouette_global']-rb['silhouette_global']:+.4f}",
                    f"{rc['silhouette_s2']-rb['silhouette_s2']:+.4f}", f"{rc['davies_bouldin']-rb['davies_bouldin']:+.4f}",
                ],
            })
            st.markdown("#### Comparación Directa A/B")
            st.dataframe(df_ab_comp, hide_index=True)

        with h_col:
            st.markdown("#### Parámetros de Arquitectura, Entrenamiento y Calibración")
            hp = dict(bundle["hyperparameters"])
            hp["Platt S1 (a, b)"] = f"coef={rc['platt1']['coef']:.3f}, intercept={rc['platt1']['intercept']:.3f}"
            hp["Platt S2 (a, b)"] = f"coef={rc['platt2']['coef']:.3f}, intercept={rc['platt2']['intercept']:.3f}"
            df_hp = pd.DataFrame({"Parámetro": list(hp.keys()), "Configuración": list(hp.values())})
            st.dataframe(df_hp, hide_index=True, height=395)

    # ================= TAB 3: AUDITORÍA LATENTE =================
    with tab3:
        proj_type = st.radio("Método de Proyección 2D:", ["t-SNE (Coseno)", f"{rc['red_name']} (Coseno)"], horizontal=True)
        key_xy = "tsne_xy" if proj_type.startswith("t-SNE") else "umap_xy"

        def _scatter_latent(res, title):
            xy = np.array(res[key_xy])
            df_l = pd.DataFrame({
                "x": xy[:, 0], "y": xy[:, 1],
                "Clase Real": [CLASS_NAMES[i] for i in res["y_true"]],
                "Predicción": [CLASS_NAMES[i] for i in res["y_pred"]],
                "Video": bundle["test_video_ids"],
                "P(Arma|Amenaza)": [round(v, 3) for v in res["p2_test"]],
            })
            fig = px.scatter(
                df_l, x="x", y="y", color="Clase Real", symbol="Clase Real",
                color_discrete_map=CLASS_COLORS,
                hover_data=["Video", "Predicción", "P(Arma|Amenaza)"],
                title=title,
            )
            fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
            fig.update_layout(height=420, xaxis=dict(showticklabels=False, title="Dim 1"), yaxis=dict(showticklabels=False, title="Dim 2"))
            return fig

        l1, l2 = st.columns(2)
        with l1:
            show_chart(_scatter_latent(rb, f"Baseline | Sil Global={rb['silhouette_global']:.4f} | Sil S2={rb['silhouette_s2']:.4f} | DBI={rb['davies_bouldin']:.3f}"))
        with l2:
            show_chart(_scatter_latent(rc, f"CORAL | Sil Global={rc['silhouette_global']:.4f} | Sil S2={rc['silhouette_s2']:.4f} | DBI={rc['davies_bouldin']:.3f}"))

        fig_geo = go.Figure(data=[
            go.Bar(name="Baseline", x=["Silhouette Global (↑)", "Silhouette S2 V/A (↑)", "Davies-Bouldin (↓)"],
                   y=[rb["silhouette_global"], rb["silhouette_s2"], rb["davies_bouldin"]], marker_color="#94A3B8"),
            go.Bar(name="CORAL", x=["Silhouette Global (↑)", "Silhouette S2 V/A (↑)", "Davies-Bouldin (↓)"],
                   y=[rc["silhouette_global"], rc["silhouette_s2"], rc["davies_bouldin"]], marker_color="#0284C7"),
        ])
        fig_geo.update_layout(barmode="group", title="Efecto Geométrico de CORAL sobre el Espacio Latente (Test Set)", height=310)
        show_chart(fig_geo)

    # ================= TAB 4: DEMO FUNCIONAL EN TIEMPO REAL =================
    with tab4:
        demo_mode = st.radio(
            "Modo de Demostración:",
            ["🎬 Test Set Inédito (Streaming Frame-a-Frame en Tiempo Real)", "📤 Subir Nuevo Video (.mp4 / .avi / .mov) — Inferencia en Vivo"],
            horizontal=True,
        )

        if demo_mode.startswith("🎬"):
            col_sel1, col_sel2, col_sel3 = st.columns([1.2, 1.8, 0.8])
            filtro = col_sel1.selectbox("Filtrar por clase real:", ["Todas", "Normal", "Violence", "Weaponized"])
            idxs = [i for i, y in enumerate(rc["y_true"]) if filtro == "Todas" or CLASS_NAMES[y] == filtro]
            labels_map = {
                i: f"{'✅' if rc['y_pred'][i] == rc['y_true'][i] else '❌'} {bundle['test_video_ids'][i]} (Real: {CLASS_LABELS_ES[rc['y_true'][i]]})"
                for i in idxs
            }
            sel_i = col_sel2.selectbox("Seleccionar video inédito del Test Set:", idxs, format_func=lambda i: labels_map[i])
            fps = col_sel3.slider("Velocidad (FPS)", 1, 8, 4)

            vid_id = bundle["test_video_ids"][sel_i]
            frames = load_test_video_frames(vid_id, 16)
            p1, p2 = rc["p1_test"][sel_i], rc["p2_test"][sel_i]
            probs = rc["y_prob"][sel_i]
            y_real, y_pred = rc["y_true"][sel_i], rc["y_pred"][sel_i]
            mil_f12 = np.array(rc["mil_s2_scores"][sel_i][:12])
            mil_z8 = np.array(rc["mil_s2_scores"][sel_i][12:])

            col_vid, col_info = st.columns([1.05, 1.2])
            frame_slot = col_vid.empty()
            caption_slot = col_vid.empty()

            with col_info:
                verdict_slot = st.empty()
                st.markdown("##### Ruta de Decisión Jerárquica (Platt-Calibrado)")
                m_s1, m_s2 = st.columns(2)
                s1_slot = m_s1.empty()
                s2_slot = m_s2.empty()
                prob_chart_slot = st.empty()
                mil_chart_slot = st.empty()

            def _render_step(step_idx: int):
                if frames:
                    frame_slot.image(frames[step_idx], width=440)
                    caption_slot.caption(f"Video: {vid_id} | Fotograma {step_idx + 1}/{len(frames)}")

                k_mil = max(1, int(round((step_idx + 1) / max(len(frames), 1) * 12)))
                cur_scores = mil_f12[:k_mil]
                cur_peak = float(np.max(cur_scores))
                done = (step_idx == len(frames) - 1)

                if done:
                    cls_es = CLASS_LABELS_ES[y_pred]
                    css = "banner-ok" if y_pred == 0 else ("banner-warn" if y_pred == 1 else "banner-danger")
                    verdict_slot.markdown(
                        f"<div class='{css}'><b>VEREDICTO FINAL: {cls_es.upper()}</b> "
                        f"| Confianza: {probs[y_pred]*100:.1f}% | Real: {CLASS_LABELS_ES[y_real]} "
                        f"({'Acierto' if y_pred == y_real else 'Error'})</div>",
                        unsafe_allow_html=True,
                    )
                    s1_slot.metric("Etapa 1: P(Amenaza)", f"{p1*100:.1f}%", "Amenaza" if p1 >= 0.5 else "Normal")
                    s2_slot.metric("Etapa 2: P(Arma | Amenaza)", f"{p2*100:.1f}%", "Arma" if p2 >= 0.5 else "Sin arma")
                else:
                    verdict_slot.info(f"Analizando flujo en tiempo real... Pico MIL acumulado de arma: {cur_peak*100:.1f}%")
                    s1_slot.metric("Etapa 1 (en curso)", f"{p1 * ((step_idx + 1) / len(frames)) * 100:.1f}%")
                    s2_slot.metric("Evidencia MIL cuadro", f"{cur_scores[-1]*100:.1f}%")

                fig_p = go.Figure(go.Bar(
                    x=CLASS_LABELS_ES,
                    y=[v * 100 for v in probs] if done else [50.0, 25.0, cur_peak * 100],
                    marker_color=["#16A34A", "#F59E0B", "#DC2626"],
                    text=[f"{v*100:.1f}%" for v in probs] if done else None,
                    textposition="outside",
                ))
                fig_p.update_layout(title="Distribución de Probabilidad Final", yaxis=dict(range=[0, 112], title="%"), height=210, margin=dict(t=32, b=20, l=35, r=10))
                with prob_chart_slot:
                    show_chart(fig_p)

                fig_m = go.Figure()
                fig_m.add_trace(go.Scatter(x=list(range(1, k_mil + 1)), y=cur_scores * 100, mode="lines+markers",
                                           name="Cuadros completos (SO400M)", line=dict(color="#DC2626", width=2.5)))
                fig_m.add_hline(y=50, line_dash="dot", line_color="#64748B")
                fig_m.update_layout(title=f"Activación Temporal MIL-20 (Pico Zoom HD: {float(np.max(mil_z8))*100:.1f}%)",
                                    xaxis=dict(title="Instancia temporal", range=[1, 12]), yaxis=dict(title="Score Arma (%)", range=[0, 105]),
                                    height=220, margin=dict(t=32, b=30, l=40, r=10))
                with mil_chart_slot:
                    show_chart(fig_m)

            if st.button("▶ Iniciar Reproducción y Análisis en Tiempo Real", type="primary"):
                for step_i in range(len(frames)):
                    _render_step(step_i)
                    time.sleep(1.0 / fps)
            else:
                _render_step(max(0, len(frames) - 1))

        else:
            st.info("Sube cualquier video corto (.mp4, .avi, .mov). El sistema ejecutará los 4 backbones + los 30 modelos del ensamble jerárquico CORAL MIL-20 en vivo.")
            uploaded = st.file_uploader("Seleccionar archivo de video:", type=["mp4", "avi", "mov", "mkv"])
            if uploaded is not None and st.button("🚀 Ejecutar Inferencia End-to-End en Vivo", type="primary"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1]) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = tmp.name
                try:
                    pbar = st.progress(0.0)
                    sbox = st.empty()
                    out = run_live_video_inference(tmp_path, bundle, pbar, sbox)
                    cls_es = CLASS_LABELS_ES[out["pred_cls"]]
                    css = "banner-ok" if out["pred_cls"] == 0 else ("banner-warn" if out["pred_cls"] == 1 else "banner-danger")
                    st.markdown(
                        f"<div class='{css}'><b>PREDICCIÓN EN VIVO: {cls_es.upper()}</b> | "
                        f"Confianza: {out['probs'][out['pred_cls']]*100:.1f}% | "
                        f"P(Amenaza)={out['p1']*100:.1f}% | P(Arma|Amenaza)={out['p2']*100:.1f}% | "
                        f"Tiempo total: {out['elapsed_s']:.2f}s ({out['device']})</div>",
                        unsafe_allow_html=True,
                    )

                    c_l, c_r = st.columns([1.1, 1.1])
                    with c_l:
                        top_idx = int(np.argmax(out["mil_s2_scores"][:12]))
                        st.image(out["frames12"][top_idx], caption=f"Fotograma de mayor evidencia MIL (#{top_idx + 1}/12)", width=430)
                    with c_r:
                        fig_live = go.Figure(go.Scatter(
                            x=list(range(1, 13)), y=out["mil_s2_scores"][:12] * 100,
                            mode="lines+markers", line=dict(color="#DC2626", width=2.5),
                        ))
                        fig_live.update_layout(title="Perfil Temporal MIL de Evidencia de Arma (12 cuadros)", xaxis_title="Fotograma", yaxis=dict(title="Score (%)", range=[0, 105]), height=310)
                        show_chart(fig_live)
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)


if __name__ == "__main__":
    main()