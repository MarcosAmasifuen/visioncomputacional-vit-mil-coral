import os
import sys
import json
import time
import warnings
from collections import defaultdict
from dataclasses import replace

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
    roc_curve, auc, roc_auc_score, silhouette_score, davies_bouldin_score, f1_score,
)
from sklearn.preprocessing import label_binarize
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

from configs.config import ProjectConfig
from data.coral_dataset import build_dataloaders
from models.coral_vit import CORALSpatioTemporalViT


def load_trained_model(cfg: ProjectConfig, ckpt_path: str, device: torch.device) -> CORALSpatioTemporalViT:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No se encontró el checkpoint:\n{ckpt_path}")
    model = CORALSpatioTemporalViT(
        num_classes=cfg.num_classes, num_frames=cfg.seq_length, embed_dim=cfg.embed_dim,
        proj_dim=cfg.proj_dim, num_heads=cfg.num_heads, temporal_layers=cfg.temporal_layers,
        dropout=cfg.dropout, backbone_name=cfg.backbone_name,
        unfreeze_blocks=cfg.unfreeze_blocks, pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model.eval()


@torch.no_grad()
def benchmark_inference(model: CORALSpatioTemporalViT, cfg: ProjectConfig, device: torch.device, runs: int = 20):
    use_amp = (device.type == "cuda") and cfg.use_amp
    dummy = torch.randn(1, cfg.seq_length, 3, cfg.img_size, cfg.img_size, device=device)
    for _ in range(5):
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            _ = model(dummy, return_features=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            _ = model(dummy, return_features=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return (elapsed / runs) * 1000.0, runs / elapsed


@torch.no_grad()
def collect_video_predictions(model: CORALSpatioTemporalViT, loader, cfg: ProjectConfig, device: torch.device):
    model.eval()
    use_amp = (device.type == "cuda") and cfg.use_amp
    all_probs, all_labels, all_h = [], [], []
    for clips, labels in loader:
        clips = clips.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits, _, h_b = model(clips, return_features=True)
            probs = torch.softmax(logits, dim=1)
            if cfg.use_tta:
                logits_f, _, h_f = model(torch.flip(clips, dims=[-1]), return_features=True)
                probs = 0.5 * (probs + torch.softmax(logits_f, dim=1))
                h_b = 0.5 * (h_b + h_f)
        all_probs.append(probs.float().cpu().numpy())
        all_labels.append(labels.numpy())
        all_h.append(h_b.float().cpu().numpy())

    y_prob_clip = np.concatenate(all_probs, axis=0)
    y_true_clip = np.concatenate(all_labels, axis=0)
    h_clip = np.concatenate(all_h, axis=0)

    vid_probs, vid_feats, vid_true = defaultdict(list), defaultdict(list), {}
    for vid_id, p, h, lbl in zip(loader.dataset.video_ids, y_prob_clip, h_clip, y_true_clip):
        vid_probs[vid_id].append(p)
        vid_feats[vid_id].append(h)
        vid_true[vid_id] = int(lbl)

    y_true_v, y_prob_v, h_v = [], [], []
    for vid_id in sorted(vid_probs.keys()):
        y_prob_v.append(np.mean(vid_probs[vid_id], axis=0))
        y_true_v.append(vid_true[vid_id])
        h_v.append(np.mean(vid_feats[vid_id], axis=0))
    return y_true_clip, y_prob_clip, h_clip, np.array(y_true_v), np.array(y_prob_v), np.array(h_v)


def fit_val_prior_calibration(y_true_val: np.ndarray, y_prob_val: np.ndarray):
    """Ajusta [1.0, w_v, w_w] estrictamente sobre Validación (0% fuga de Test)."""
    best_w = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    base_pred = np.argmax(y_prob_val, axis=1)
    best_score = (f1_score(y_true_val, base_pred, average="macro", zero_division=0), accuracy_score(y_true_val, base_pred))
    grid = np.linspace(0.65, 1.45, 17)
    for w_v in grid:
        for w_w in grid:
            w = np.array([1.0, w_v, w_w], dtype=np.float32)
            pred = np.argmax(y_prob_val * w, axis=1)
            sc = (f1_score(y_true_val, pred, average="macro", zero_division=0), accuracy_score(y_true_val, pred))
            if sc[0] > best_score[0] + 0.01 or (abs(sc[0] - best_score[0]) <= 1e-6 and sc[1] > best_score[1] + 0.015):
                best_score, best_w = sc, w
    return best_w


def evaluate_on_test(model, val_loader, test_loader, cfg: ProjectConfig, device: torch.device):
    _, _, _, y_true_val, y_prob_val, _ = collect_video_predictions(model, val_loader, cfg, device)
    cal_w = fit_val_prior_calibration(y_true_val, y_prob_val)
    y_true_c, y_prob_c, h_c, y_true_v, y_prob_v, h_v = collect_video_predictions(model, test_loader, cfg, device)

    classes = list(range(cfg.num_classes))
    y_pred_c = np.argmax(y_prob_c, axis=1)
    _, _, clip_f1, _ = precision_recall_fscore_support(y_true_c, y_pred_c, labels=classes, zero_division=0)

    y_pred_v = np.argmax(y_prob_v, axis=1)
    _, _, vid_f1, _ = precision_recall_fscore_support(y_true_v, y_pred_v, labels=classes, zero_division=0)
    vid_auc = roc_auc_score(label_binarize(y_true_v, classes=classes), y_prob_v, average="macro", multi_class="ovr")

    y_pred_v_cal = np.argmax(y_prob_v * cal_w, axis=1)
    _, _, vid_f1_cal, _ = precision_recall_fscore_support(y_true_v, y_pred_v_cal, labels=classes, zero_division=0)

    ms_clip, fps_clip = benchmark_inference(model, cfg, device)
    return {
        "clip": {
            "y_true": y_true_c, "h": h_c,
            "accuracy": float(accuracy_score(y_true_c, y_pred_c)),
            "macro_f1": float(np.mean(clip_f1)),
            "silhouette_cosine": float(silhouette_score(h_c, y_true_c, metric="cosine")),
            "davies_bouldin": float(davies_bouldin_score(h_c, y_true_c)),
        },
        "video": {
            "y_true": y_true_v, "y_pred": y_pred_v, "y_prob": y_prob_v,
            "accuracy": float(accuracy_score(y_true_v, y_pred_v)),
            "macro_f1": float(np.mean(vid_f1)),
            "per_class_f1": [float(v) for v in vid_f1],
            "macro_auc": float(vid_auc),
            "confusion_matrix": confusion_matrix(y_true_v, y_pred_v).tolist(),
            "cal_weights": [float(v) for v in cal_w],
            "cal_accuracy": float(accuracy_score(y_true_v, y_pred_v_cal)),
            "cal_macro_f1": float(np.mean(vid_f1_cal)),
            "cal_confusion_matrix": confusion_matrix(y_true_v, y_pred_v_cal).tolist(),
        },
        "benchmark": {"ms_per_clip": float(ms_clip), "fps_clips": float(fps_clip)},
    }


def plot_training_curves(cfg: ProjectConfig, out_path: str):
    p_base = os.path.join(cfg.outputs_dir, "history_baseline_vit3d.json")
    p_coral = os.path.join(cfg.outputs_dir, "history_coral_vit3d.json")
    if not (os.path.exists(p_base) and os.path.exists(p_coral)):
        return
    hb, hc = json.load(open(p_base, encoding="utf-8")), json.load(open(p_coral, encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300, facecolor="white", constrained_layout=True)
    fig.suptitle("Dinámica A/B: Baseline vs. CORAL (Swin3D-B + SigLIP-2@384)", fontsize=13.5, fontweight="bold")

    axes[0].plot(hb["epochs"], hb["val_vid_macro_f1"], "o--", color="#64748b", lw=2, label="Baseline Video F1")
    axes[0].plot(hc["epochs"], hc["val_vid_macro_f1"], "s-", color="#e11d48", lw=2.4, label="CORAL Video F1")
    axes[0].plot(hb["epochs"], hb["val_clip_macro_f1"], "^:", color="#94a3b8", lw=1.6, label="Baseline Clip F1")
    axes[0].plot(hc["epochs"], hc["val_clip_macro_f1"], "d-", color="#0284c7", lw=2.0, label="CORAL Clip F1")
    axes[0].set(title="Generalización en Validación (0% Leakage)", xlabel="Época", ylabel="Macro F1-Score")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].plot(hb["epochs"], hb["train_ce_loss"], "o--", color="#64748b", lw=1.8, label="Baseline Train CE")
    axes[1].plot(hc["epochs"], hc["train_ce_loss"], "s-", color="#0284c7", lw=2.2, label="CORAL Train CE")
    axes[1].set(title="Desenredado Contrastivo Residual", xlabel="Época", ylabel="Cross-Entropy Loss")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    ax2_r = axes[1].twinx()
    ax2_r.plot(hc["epochs"], hc["train_supcon_loss"], "d-", color="#ea580c", lw=2.2, label="CORAL SupCon")
    ax2_r.set_ylabel("SupCon Loss", color="#ea580c")
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, fontsize=8.5, loc="upper right")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_test_comparison(res_base: dict, res_coral: dict, out_path: str):
    etiquetas = ["NORMAL", "VIOLENCIA", "ARMA"]
    n_vids, n_clips = len(res_coral["video"]["y_true"]), len(res_coral["clip"]["y_true"])
    fig = plt.figure(figsize=(13.5, 9.5), dpi=300, facecolor="white", constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 0.95])
    fig.suptitle(f"Evaluación Final Test Set ({n_vids} Videos / {n_clips} Clips)", fontsize=15, fontweight="bold")

    for idx, (res, nombre, cmap) in enumerate([
        (res_base, "Baseline (Swin3D + SigLIP-2)", "Greys"),
        (res_coral, "CORAL (Swin3D + SigLIP-2)", "Blues"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        cm = confusion_matrix(res["video"]["y_true"], res["video"]["y_pred"])
        cm_n = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        sns.heatmap(cm_n, annot=True, fmt=".1%", cmap=cmap, xticklabels=etiquetas, yticklabels=etiquetas,
                    cbar=False, annot_kws={"size": 10, "weight": "bold"}, ax=ax)
        ax.set(title=f"{nombre}\n(Acc: {res['video']['accuracy']:.1%} | F1: {res['video']['macro_f1']:.4f})",
               ylabel="Real", xlabel="Predicción")

    ax3 = fig.add_subplot(gs[0, 2])
    y_bin = label_binarize(res_coral["video"]["y_true"], classes=[0, 1, 2])
    for i, col in enumerate(["#16a34a", "#f59e0b", "#dc2626"]):
        fpr, tpr, _ = roc_curve(y_bin[:, i], res_coral["video"]["y_prob"][:, i])
        ax3.plot(fpr, tpr, color=col, lw=2.2, label=f"CORAL {etiquetas[i]} (AUC={auc(fpr, tpr):.3f})")
    ax3.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5)
    ax3.set(title=f"ROC OvR | AUC: Base={res_base['video']['macro_auc']:.3f} vs CORAL={res_coral['video']['macro_auc']:.3f}",
            xlabel="FPR", ylabel="TPR")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower right", fontsize=8.5)

    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis("off")
    vb, vc, cb, cc = res_base["video"], res_coral["video"], res_base["clip"], res_coral["clip"]
    bb, bc = res_base["benchmark"], res_coral["benchmark"]
    rows = [
        ["Accuracy Global (Video)", f"{vb['accuracy']:.2%}", f"{vc['accuracy']:.2%}", f"{(vc['accuracy']-vb['accuracy'])*100:+.2f} pp"],
        ["Accuracy Video (CalVal)", f"{vb['cal_accuracy']:.2%}", f"{vc['cal_accuracy']:.2%}", f"{(vc['cal_accuracy']-vb['cal_accuracy'])*100:+.2f} pp"],
        ["Macro F1-Score (Video)", f"{vb['macro_f1']:.4f}", f"{vc['macro_f1']:.4f}", f"{vc['macro_f1']-vb['macro_f1']:+.4f}"],
        [f"Macro F1 (Clip, N={n_clips})", f"{cb['macro_f1']:.4f}", f"{cc['macro_f1']:.4f}", f"{cc['macro_f1']-cb['macro_f1']:+.4f}"],
        ["F1 N / V / A", f"{vb['per_class_f1'][0]:.3f}/{vb['per_class_f1'][1]:.3f}/{vb['per_class_f1'][2]:.3f}", f"{vc['per_class_f1'][0]:.3f}/{vc['per_class_f1'][1]:.3f}/{vc['per_class_f1'][2]:.3f}", "Video"],
        ["Macro ROC-AUC (Video)", f"{vb['macro_auc']:.4f}", f"{vc['macro_auc']:.4f}", f"{vc['macro_auc']-vb['macro_auc']:+.4f}"],
        ["Silhouette Latente (Cos ↑)", f"{cb['silhouette_cosine']:.4f}", f"{cc['silhouette_cosine']:.4f}", f"{cc['silhouette_cosine']-cb['silhouette_cosine']:+.4f}"],
        ["Davies-Bouldin (↓ mejor)", f"{cb['davies_bouldin']:.4f}", f"{cc['davies_bouldin']:.4f}", f"{cc['davies_bouldin']-cb['davies_bouldin']:+.4f}"],
        ["Inferencia GPU (sin f_phi)", f"{bb['ms_per_clip']:.2f} ms ({bb['fps_clips']:.1f}/s)", f"{bc['ms_per_clip']:.2f} ms ({bc['fps_clips']:.1f}/s)", "0% extra"],
    ]
    tabla = ax4.table(cellText=rows, colLabels=["Métrica (Test Set)", "Baseline", "CORAL", "Delta"],
                      loc="center", cellLoc="center", bbox=[0.04, 0.02, 0.92, 0.92])
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9.5)
    for (r, c), cell in tabla.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", weight="bold")
        elif c == 0:
            cell.set_facecolor("#f8fafc")
            cell.set_text_props(weight="bold")
        elif c == 2:
            cell.set_facecolor("#eff6ff")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_latent_audit(res_base: dict, res_coral: dict, cfg: ProjectConfig, out_path: str):
    h_b, y_b = res_base["clip"]["h"], res_base["clip"]["y_true"]
    h_c, y_c = res_coral["clip"]["h"], res_coral["clip"]["y_true"]
    perp = min(30, max(5, len(y_b) // 6))
    tsne_b = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=cfg.seed).fit_transform(h_b)
    tsne_c = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=cfg.seed).fit_transform(h_c)
    if HAS_UMAP:
        red = "UMAP"
        umap_b = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=cfg.seed).fit_transform(h_b)
        umap_c = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=cfg.seed).fit_transform(h_c)
    else:
        red = "PCA"
        umap_b = PCA(n_components=2, random_state=cfg.seed).fit_transform(h_b)
        umap_c = PCA(n_components=2, random_state=cfg.seed).fit_transform(h_c)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300, facecolor="white", constrained_layout=True)
    fig.suptitle(f"Auditoría Latente (h ∈ ℝ^{cfg.embed_dim}): Baseline vs. Residual CORAL", fontsize=14, fontweight="bold")
    colores, nombres, marcs = {0: "#16a34a", 1: "#f59e0b", 2: "#dc2626"}, {0: "Normal", 1: "Violencia", 2: "Arma"}, {0: "o", 1: "^", 2: "s"}
    paneles = [
        (axes[0, 0], tsne_b, y_b, f"t-SNE | Baseline (Sil={res_base['clip']['silhouette_cosine']:.4f} | DBI={res_base['clip']['davies_bouldin']:.3f})"),
        (axes[0, 1], tsne_c, y_c, f"t-SNE | CORAL (Sil={res_coral['clip']['silhouette_cosine']:.4f} | DBI={res_coral['clip']['davies_bouldin']:.3f})"),
        (axes[1, 0], umap_b, y_b, f"{red} | Baseline Dual-Stream"),
        (axes[1, 1], umap_c, y_c, f"{red} | Residual CORAL Dual-Stream"),
    ]
    for ax, coords, labels, titulo in paneles:
        for cid in [0, 1, 2]:
            m = labels == cid
            ax.scatter(coords[m, 0], coords[m, 1], c=colores[cid], label=nombres[cid], marker=marcs[cid], s=36, alpha=0.8, edgecolors="white", linewidths=0.4)
        ax.set(title=titulo, xticks=[], yticks=[])
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.legend(fontsize=9, loc="best")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    cfg = replace(ProjectConfig(), cache_in_ram=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.outputs_dir, exist_ok=True)
    print("=" * 84)
    print(" EVALUACIÓN FINAL EN TEST SET Y AUDITORÍA LATENTE (Swin3D-B + SigLIP-2@384) ")
    print("=" * 84)

    _, val_loader, test_loader, info = build_dataloaders(cfg, use_stratified_sampler=False)
    print(f"[*] Test Set cargado: {len(info['test_videos'])} videos inéditos | {len(info['test_ds'])} secuencias")

    m_base = load_trained_model(cfg, os.path.join(cfg.checkpoints_dir, "best_baseline_vit3d.pth"), device)
    res_base = evaluate_on_test(m_base, val_loader, test_loader, cfg, device)
    del m_base
    if device.type == "cuda":
        torch.cuda.empty_cache()

    m_coral = load_trained_model(cfg, os.path.join(cfg.checkpoints_dir, "best_coral_vit3d.pth"), device)
    res_coral = evaluate_on_test(m_coral, val_loader, test_loader, cfg, device)
    del m_coral
    if device.type == "cuda":
        torch.cuda.empty_cache()

    f1 = os.path.join(cfg.outputs_dir, "01_curvas_entrenamiento_ab.png")
    f2 = os.path.join(cfg.outputs_dir, "02_evaluacion_test_ab.png")
    f3 = os.path.join(cfg.outputs_dir, "03_auditoria_latente_coral.png")
    plot_training_curves(cfg, f1)
    plot_test_comparison(res_base, res_coral, f2)
    plot_latent_audit(res_base, res_coral, cfg, f3)

    resumen = {
        "test_videos": len(info["test_videos"]), "test_clips": len(info["test_ds"]),
        **{
            k: {
                "video_accuracy": r["video"]["accuracy"], "video_macro_f1": r["video"]["macro_f1"],
                "video_cal_accuracy": r["video"]["cal_accuracy"], "video_cal_macro_f1": r["video"]["cal_macro_f1"],
                "video_per_class_f1": dict(zip(cfg.class_names, r["video"]["per_class_f1"])),
                "video_macro_auc": r["video"]["macro_auc"], "clip_macro_f1": r["clip"]["macro_f1"],
                "latent_silhouette_cosine": r["clip"]["silhouette_cosine"],
                "latent_davies_bouldin": r["clip"]["davies_bouldin"],
                "confusion_matrix_video": r["video"]["confusion_matrix"],
                "cal_confusion_matrix_video": r["video"]["cal_confusion_matrix"],
                "benchmark": r["benchmark"],
            }
            for k, r in [("baseline", res_base), ("coral", res_coral)]
        },
    }
    json_path = os.path.join(cfg.outputs_dir, "reporte_test_ab.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2)

    vb, vc, cb, cc = res_base["video"], res_coral["video"], res_base["clip"], res_coral["clip"]
    print("\n--- RESULTADOS DEFINITIVOS EN TEST SET (60 VIDEOS INÉDITOS) ---")
    print(f"Baseline -> Vid Acc: {vb['accuracy']:.2%} (CalVal: {vb['cal_accuracy']:.2%}) | Vid F1: {vb['macro_f1']:.4f} | Clip F1: {cb['macro_f1']:.4f} | AUC: {vb['macro_auc']:.4f}")
    print(f"   F1 Video: Normal={vb['per_class_f1'][0]:.4f} | Violence={vb['per_class_f1'][1]:.4f} | Weaponized={vb['per_class_f1'][2]:.4f}")
    print(f"   Matriz Confusión Video [N,V,A]: {vb['confusion_matrix']} | CalVal: {vb['cal_confusion_matrix']}")
    print(f"   Latente : Silhouette(Cos)={cb['silhouette_cosine']:.4f} | DBI={cb['davies_bouldin']:.4f} | {res_base['benchmark']['ms_per_clip']:.2f} ms/clip")
    print("-" * 84)
    print(f"CORAL    -> Vid Acc: {vc['accuracy']:.2%} (CalVal: {vc['cal_accuracy']:.2%}) | Vid F1: {vc['macro_f1']:.4f} | Clip F1: {cc['macro_f1']:.4f} | AUC: {vc['macro_auc']:.4f}")
    print(f"   F1 Video: Normal={vc['per_class_f1'][0]:.4f} | Violence={vc['per_class_f1'][1]:.4f} | Weaponized={vc['per_class_f1'][2]:.4f}")
    print(f"   Matriz Confusión Video [N,V,A]: {vc['confusion_matrix']} | CalVal: {vc['cal_confusion_matrix']}")
    print(f"   Latente : Silhouette(Cos)={cc['silhouette_cosine']:.4f} | DBI={cc['davies_bouldin']:.4f} | {res_coral['benchmark']['ms_per_clip']:.2f} ms/clip")
    print("=" * 84)
    print(f"Delta Video F1 : {vc['macro_f1'] - vb['macro_f1']:+.4f} | Delta Clip F1 : {cc['macro_f1'] - cb['macro_f1']:+.4f}")
    print(f"Delta Silhouette: {cc['silhouette_cosine'] - cb['silhouette_cosine']:+.4f} (mayor es mejor)")
    print(f"\n[OK] Figuras generadas en 'outputs/':\n  1) {f1}\n  2) {f2}\n  3) {f3}\n  4) {json_path}")


if __name__ == "__main__":
    main()