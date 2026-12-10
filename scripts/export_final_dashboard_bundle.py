import os
import sys
import copy
import math
import time
import random
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
    roc_auc_score, silhouette_score, davies_bouldin_score, f1_score,
)
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

from models.mil_coral_arch import Stage1MILThreatNet, Stage2MILWeaponNet, norm_swin_parts


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class BinarySupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.14):
        super().__init__()
        self.temperature = temperature

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z = F.normalize(z.float(), p=2, dim=1)
        y = y.view(-1)
        B = z.shape[0]
        logits = torch.matmul(z, z.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
        mask_self = ~torch.eye(B, dtype=torch.bool, device=z.device)
        pos_mask = torch.eq(y.view(-1, 1), y.view(1, -1)) & mask_self
        exp_l = torch.exp(logits) * mask_self.float()
        log_p = logits - torch.log(exp_l.sum(dim=1, keepdim=True) + 1e-12)
        cnt = pos_mask.sum(dim=1)
        valid = cnt > 0
        if not valid.any():
            return torch.tensor(0.0, device=z.device, requires_grad=True)
        return -((pos_mask.float() * log_p).sum(dim=1)[valid] / cnt[valid].float()).mean()


class LightEMA:
    def __init__(self, model: nn.Module, decay: float = 0.94):
        self.decay, self.updates = decay, 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def export(self, model: nn.Module):
        sd = copy.deepcopy(model.state_dict())
        for k, v in self.shadow.items():
            sd[k] = v.clone()
        return sd


@torch.no_grad()
def predict_stage_tta(model, d: dict, device: torch.device, with_maps: bool = False):
    model.eval()
    n = d["swin"].shape[0]
    v0 = torch.zeros(n, dtype=torch.long, device=device)
    v1 = torch.ones(n, dtype=torch.long, device=device)
    if with_maps:
        l0, h0, w0, p0 = model(d, v0, return_maps=True)
        l1, h1, w1, p1 = model(d, v1, return_maps=True)
        w_map = (0.5 * (w0 + w1)).cpu().numpy()
        p_map = (0.5 * (p0 + p1)).cpu().numpy()
    else:
        l0, _, h0 = model(d, v0, return_features=True)
        l1, _, h1 = model(d, v1, return_features=True)
        w_map, p_map = None, None
    mean_logit = 0.5 * (l0 + l1)
    mean_prob = 0.5 * (torch.sigmoid(l0) + torch.sigmoid(l1))
    h = F.normalize(0.5 * (h0 + h1), p=2, dim=-1)
    return mean_prob.cpu().numpy(), mean_logit.cpu().numpy(), h.cpu().numpy(), mean_logit, w_map, p_map


def train_stage(model, tr, va, te, y_tr, y_va, use_coral: bool, device, seed: int, epochs: int, lam_max: float):
    set_seed(seed)
    model = model.to(device)
    ema = LightEMA(model, decay=0.94)
    con_fn = BinarySupConLoss(temperature=0.14)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.16)

    n = y_tr.numel()
    y_va_np = y_va.cpu().numpy()
    best_sc, best_sd = (-1.0, -float("inf")), None

    for ep in range(1, epochs + 1):
        model.train()
        lr_s = (ep / 6.0) if ep <= 6 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 6) / (epochs - 6))))
        for pg in opt.param_groups:
            pg["lr"] = 6e-4 * lr_s

        view = torch.randint(0, 2, (n,), device=device)
        y_soft = y_tr.float() * 0.94 + 0.03
        lam = 0.0 if (not use_coral or ep <= 5) else (lam_max * min(1.0, (ep - 5) / 10.0))

        opt.zero_grad(set_to_none=True)
        if use_coral:
            logit, z, _ = model(tr, view, return_features=True)
            loss = F.binary_cross_entropy_with_logits(logit, y_soft)
            if lam > 0.0:
                loss = loss + lam * con_fn(z, y_tr)
        else:
            logit = model(tr, view, return_features=False)
            loss = F.binary_cross_entropy_with_logits(logit, y_soft)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)

        p_va, _, _, l_va_t, _, _ = predict_stage_tta(model, va, device)
        bce_raw = float(F.binary_cross_entropy_with_logits(l_va_t, y_va.float()).item())
        sc_raw = (round(float(roc_auc_score(y_va_np, p_va)), 3), -bce_raw)
        chosen_sc, chosen_sd = sc_raw, None

        if ep >= 15:
            ema_sd = ema.export(model)
            raw_sd = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_sd)
            p_e, _, _, l_e_t, _, _ = predict_stage_tta(model, va, device)
            bce_ema = float(F.binary_cross_entropy_with_logits(l_e_t, y_va.float()).item())
            sc_ema = (round(float(roc_auc_score(y_va_np, p_e)), 3), -bce_ema)
            model.load_state_dict(raw_sd)
            if sc_ema > sc_raw:
                chosen_sc, chosen_sd = sc_ema, ema_sd

        if chosen_sc > best_sc:
            best_sc = chosen_sc
            best_sd = chosen_sd if chosen_sd is not None else copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    _, l_va, _, _, _, _ = predict_stage_tta(model, va, device, with_maps=False)
    _, l_te, h_te, _, w_te, p_te = predict_stage_tta(model, te, device, with_maps=True)
    sd_cpu = {k: v.cpu() for k, v in best_sd.items()}
    return l_va, l_te, h_te, w_te, p_te, sd_cpu


def run_cv_export(dev: dict, test: dict, use_coral: bool, device: torch.device, save_states: bool = False):
    y_dev = dev["y"].numpy()
    so_dim = dev["so_bag"].shape[-1]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    seeds = (42, 142, 242)

    oof_l1, oof_l2 = np.zeros(len(y_dev), dtype=np.float32), np.zeros(len(y_dev), dtype=np.float32)
    te_l1_l, te_l2_l, te_h1_l, te_h2_l = [], [], [], []
    te_w1_l, te_p1_l, te_w2_l, te_p2_l = [], [], [], []
    s1_states, s2_states = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_dev)), y_dev), 1):
        tr_t, va_t = torch.as_tensor(tr_idx), torch.as_tensor(va_idx)

        def _pack(src, idx_t=None):
            get = lambda k: src[k] if idx_t is None else src[k][idx_t]
            return {
                "swin": norm_swin_parts(get("swin")).to(device),
                "clip": get("clip").float().to(device),
                "siglip": get("siglip").float().to(device),
                "so_bag": get("so_bag").float().to(device),
            }

        tr_all, va_all, te_all = _pack(dev, tr_t), _pack(dev, va_t), _pack(test)
        y1_tr = torch.as_tensor((y_dev[tr_idx] > 0).astype(int), device=device)
        y1_va = torch.as_tensor((y_dev[va_idx] > 0).astype(int), device=device)

        m_tr2, m_va2 = y_dev[tr_idx] > 0, y_dev[va_idx] > 0
        tr_th, va_th = _pack(dev, tr_t[m_tr2]), _pack(dev, va_t[m_va2])
        y2_tr = torch.as_tensor((y_dev[tr_idx][m_tr2] == 2).astype(int), device=device)
        y2_va = torch.as_tensor((y_dev[va_idx][m_va2] == 2).astype(int), device=device)

        fl1, fl2 = [], []
        for sb in seeds:
            sd_f = sb + fold * 19
            l1_va, l1_te, h1_te, w1_te, p1_te, sd1 = train_stage(
                Stage1MILThreatNet(so_dim), tr_all, va_all, te_all, y1_tr, y1_va,
                use_coral, device, sd_f, epochs=65, lam_max=0.16,
            )
            l2_va, l2_te, h2_te, w2_te, p2_te, sd2 = train_stage(
                Stage2MILWeaponNet(so_dim), tr_th, va_th, te_all, y2_tr, y2_va,
                use_coral, device, sd_f + 7, epochs=80, lam_max=0.22,
            )
            fl1.append(l1_va)
            l2_full = np.zeros(len(va_idx), dtype=np.float32)
            l2_full[m_va2] = l2_va
            fl2.append(l2_full)

            te_l1_l.append(l1_te)
            te_l2_l.append(l2_te)
            te_h1_l.append(h1_te)
            te_h2_l.append(h2_te)
            te_w1_l.append(w1_te)
            te_p1_l.append(p1_te)
            te_w2_l.append(w2_te)
            te_p2_l.append(p2_te)
            if save_states:
                s1_states.append(sd1)
                s2_states.append(sd2)

        oof_l1[va_idx] = np.mean(fl1, axis=0)
        oof_l2[va_idx] = np.mean(fl2, axis=0)

    l1_te, l2_te = np.mean(te_l1_l, axis=0), np.mean(te_l2_l, axis=0)

    # Calibración Platt estrictamente sobre OOF (0% fuga de Test)
    y1 = (y_dev > 0).astype(int)
    pl1 = LogisticRegression(C=10.0).fit(oof_l1.reshape(-1, 1), y1)
    p1_oof = pl1.predict_proba(oof_l1.reshape(-1, 1))[:, 1]
    p1_te = pl1.predict_proba(l1_te.reshape(-1, 1))[:, 1]

    m_oof = y_dev > 0
    y2 = (y_dev[m_oof] == 2).astype(int)
    pl2 = LogisticRegression(C=10.0).fit(oof_l2[m_oof].reshape(-1, 1), y2)
    p2_oof = pl2.predict_proba(oof_l2.reshape(-1, 1))[:, 1]
    p2_te = pl2.predict_proba(l2_te.reshape(-1, 1))[:, 1]

    def _pred_h(p1, p2):
        pr = np.zeros(len(p1), dtype=int)
        th = p1 >= 0.5
        pr[th] = np.where(p2[th] >= 0.5, 2, 1)
        return pr

    oof_pred = _pred_h(p1_oof, p2_oof)
    y_test = test["y"].numpy()
    m_te = y_test > 0
    p_test = np.stack([1.0 - p1_te, p1_te * (1.0 - p2_te), p1_te * p2_te], axis=1)
    pred_test = _pred_h(p1_te, p2_te)

    prec, rec, f1_cls, _ = precision_recall_fscore_support(y_test, pred_test, labels=[0, 1, 2], zero_division=0)
    h1_te, h2_te = np.mean(te_h1_l, axis=0), np.mean(te_h2_l, axis=0)
    h1_n = h1_te / np.maximum(np.linalg.norm(h1_te, axis=1, keepdims=True), 1e-8)
    h2_n = h2_te / np.maximum(np.linalg.norm(h2_te, axis=1, keepdims=True), 1e-8)
    h_joint = np.concatenate([h1_n, h2_n], axis=1)

    perp = min(18, max(5, len(y_test) // 4))
    tsne_xy = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=42).fit_transform(h_joint)
    if HAS_UMAP:
        umap_xy = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.1, metric="cosine", random_state=42).fit_transform(h_joint)
        red_name = "UMAP"
    else:
        umap_xy = PCA(n_components=2, random_state=42).fit_transform(h_joint)
        red_name = "PCA"

    return {
        "platt1": {"coef": float(pl1.coef_[0, 0]), "intercept": float(pl1.intercept_[0])},
        "platt2": {"coef": float(pl2.coef_[0, 0]), "intercept": float(pl2.intercept_[0])},
        "s1_states": s1_states,
        "s2_states": s2_states,
        "oof_acc": float(accuracy_score(y_dev, oof_pred)),
        "oof_macro_f1": float(f1_score(y_dev, oof_pred, average="macro")),
        "oof_cm": confusion_matrix(y_dev, oof_pred).tolist(),
        "s1_oof_auc": float(roc_auc_score(y1, p1_oof)),
        "s2_oof_acc": float(accuracy_score(y2, (p2_oof[m_oof] >= 0.5).astype(int))),
        "s2_oof_auc": float(roc_auc_score(y2, p2_oof[m_oof])),
        "test_acc": float(accuracy_score(y_test, pred_test)),
        "test_macro_f1": float(np.mean(f1_cls)),
        "test_precision": [float(v) for v in prec],
        "test_recall": [float(v) for v in rec],
        "test_per_class_f1": [float(v) for v in f1_cls],
        "test_macro_auc": float(roc_auc_score(label_binarize(y_test, classes=[0, 1, 2]), p_test, average="macro", multi_class="ovr")),
        "s2_test_auc": float(roc_auc_score((y_test[m_te] == 2).astype(int), p2_te[m_te])),
        "test_cm": confusion_matrix(y_test, pred_test).tolist(),
        "silhouette_global": float(silhouette_score(h_joint, y_test, metric="cosine")),
        "silhouette_s2": float(silhouette_score(h2_n[m_te], y_test[m_te], metric="cosine")),
        "davies_bouldin": float(davies_bouldin_score(h_joint, y_test)),
        "y_true": y_test.tolist(),
        "y_pred": pred_test.tolist(),
        "p1_test": p1_te.tolist(),
        "p2_test": p2_te.tolist(),
        "y_prob": p_test.tolist(),
        "tsne_xy": tsne_xy.tolist(),
        "umap_xy": umap_xy.tolist(),
        "red_name": red_name,
        "mil_s1_scores": np.mean(te_p1_l, axis=0).tolist(),
        "mil_s2_scores": np.mean(te_p2_l, axis=0).tolist(),
        "mil_s2_attn": np.mean(te_w2_l, axis=0).tolist(),
    }


def main():
    t0 = time.time()
    p1 = os.path.join(PROJECT_ROOT, "data", "tristream_features_cache.pt")
    p2 = os.path.join(PROJECT_ROOT, "data", "stage2_hd_cache.pt")
    if not (os.path.exists(p1) and os.path.exists(p2)):
        raise FileNotFoundError("Faltan tristream_features_cache.pt o stage2_hd_cache.pt en data/.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b1 = torch.load(p1, map_location="cpu", weights_only=False)
    b2 = torch.load(p2, map_location="cpu", weights_only=False)
    splits = np.array(b1["splits"])
    so_bag = torch.cat([b2["so400m_full"], b2["so400m_zoom"]], dim=2)

    dev_m, test_m = (splits == "train") | (splits == "val"), (splits == "test")
    test_ids = [b1["video_ids"][i] for i in np.where(test_m)[0]]

    dev = {
        "swin": b1["swin"][dev_m], "clip": b1["clip"][dev_m], "siglip": b1["siglip"][dev_m],
        "so_bag": so_bag[dev_m], "y": b1["labels"][dev_m],
    }
    test = {
        "swin": b1["swin"][test_m], "clip": b1["clip"][test_m], "siglip": b1["siglip"][test_m],
        "so_bag": so_bag[test_m], "y": b1["labels"][test_m],
    }

    print("=" * 84)
    print(" EXPORTANDO PAQUETE FINAL PARA DASHBOARD (MIL-20 BASELINE vs CORAL | 0% LEAKAGE) ")
    print("=" * 84)
    res_base = run_cv_export(dev, test, use_coral=False, device=device, save_states=False)
    res_coral = run_cv_export(dev, test, use_coral=True, device=device, save_states=True)

    ablation_history = [
        {"Fase": "v1 — CORAL ViT-Tiny", "Streams": "ViT-Tiny (10f)", "OOF Acc (%)": None, "Test Acc (%)": 75.00, "Macro-F1": 0.7094, "Macro AUC": 0.8819, "S2 AUC (V/A)": None, "Silhouette": 0.2689},
        {"Fase": "v2.1 — CORAL CLIP-B/16", "Streams": "CLIP-ViT-B/16 (10f)", "OOF Acc (%)": None, "Test Acc (%)": 85.00, "Macro-F1": 0.8196, "Macro AUC": 0.9310, "S2 AUC (V/A)": None, "Silhouette": 0.5405},
        {"Fase": "v3.1 — Dual-Stream CORAL", "Streams": "Swin3D-B + CLIP (16f)", "OOF Acc (%)": None, "Test Acc (%)": 86.67, "Macro-F1": 0.8284, "Macro AUC": 0.9419, "S2 AUC (V/A)": None, "Silhouette": 0.4255},
        {"Fase": "Fase G — Jerárquico Base", "Streams": "Swin3D + CLIP + SigLIP-2 + OWLv2", "OOF Acc (%)": 85.84, "Test Acc (%)": 86.67, "Macro-F1": 0.8190, "Macro AUC": 0.9590, "S2 AUC (V/A)": 0.8622, "Silhouette": 0.3846},
        {"Fase": "Fase H — Jerárquico HD", "Streams": "SO400M (Full+Zoom) + SigLIP-2 + Swin3D", "OOF Acc (%)": 85.84, "Test Acc (%)": 86.67, "Macro-F1": 0.8289, "Macro AUC": 0.9654, "S2 AUC (V/A)": 0.9200, "Silhouette": 0.4341},
        {"Fase": "Fase J — CORAL MIL-20 (Activo)", "Streams": "SO400M MIL-20 + SigLIP-2 + Swin3D + CLIP", "OOF Acc (%)": round(res_coral["oof_acc"] * 100, 2), "Test Acc (%)": round(res_coral["test_acc"] * 100, 2), "Macro-F1": round(res_coral["test_macro_f1"], 4), "Macro AUC": round(res_coral["test_macro_auc"], 4), "S2 AUC (V/A)": round(res_coral["s2_test_auc"], 4), "Silhouette": round(res_coral["silhouette_global"], 4)},
        {"Fase": "Fase K — Dual-View OOF-Stack", "Streams": "MIL-20 + Contexto + Ancla L2", "OOF Acc (%)": 87.61, "Test Acc (%)": 86.67, "Macro-F1": 0.8289, "Macro AUC": 0.9681, "S2 AUC (V/A)": 0.9022, "Silhouette": 0.4682},
        {"Fase": "Fase M — SO400M 2x2 Tiles", "Streams": "SO400M (F+Z+Tiles) + SigLIP-2 + Swin3D", "OOF Acc (%)": 86.43, "Test Acc (%)": 86.67, "Macro-F1": 0.8318, "Macro AUC": 0.9723, "S2 AUC (V/A)": 0.9289, "Silhouette": 0.4976},
    ]

    bundle = {
        "class_names": ["Normal", "Violence", "Weaponized"],
        "so_dim": int(so_bag.shape[-1]),
        "so400m_name": b2.get("so400m_name", "vit_so400m_patch16_siglip_384.v2_webli"),
        "test_video_ids": test_ids,
        "ablation_history": ablation_history,
        "baseline": res_base,
        "coral": res_coral,
        "hyperparameters": {
            "Arquitectura": "Jerárquica 2 Etapas (S1: Normal vs Amenaza | S2: Violence vs Weaponized)",
            "Agregación Temporal": "Gated Multiple Instance Learning (MIL-20: 12 cuadros + 8 zooms activos)",
            "Backbones S1 / S2": "Swin3D-B + SigLIP-2 SO400M@384 + SigLIP-2 Base@384 (+ CLIP en S1)",
            "Regularización Latente": "CORAL (Residual SupCon, τ=0.14, λ_S1=0.16, λ_S2=0.22; descartada en inferencia)",
            "Calibración Probabilística": "Platt Scaling ajustado exclusivamente sobre 339 videos OOF (0% fuga)",
            "Esquema de Validación": "5-Fold Stratified CV x 3 semillas (15 modelos/etapa) -> Test Set inédito (60 videos)",
            "Optimizador / Regularización": "AdamW (lr=6e-4, cosine decay, wd=0.16, LightEMA=0.94, label smoothing=0.03)",
            "Dataset Total": "399 videos (339 desarrollo OOF + 60 Test Set estrictamente aislado)",
        },
    }

    os.makedirs(os.path.join(PROJECT_ROOT, "checkpoints"), exist_ok=True)
    out_path = os.path.join(PROJECT_ROOT, "checkpoints", "coral_mil20_dashboard_bundle.pt")
    torch.save(bundle, out_path)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[OK] Baseline -> Test Acc: {res_base['test_acc']:.2%} | F1: {res_base['test_macro_f1']:.4f} | Sil: {res_base['silhouette_global']:.4f}")
    print(f"[OK] CORAL    -> Test Acc: {res_coral['test_acc']:.2%} | F1: {res_coral['test_macro_f1']:.4f} | AUC: {res_coral['test_macro_auc']:.4f} | Sil: {res_coral['silhouette_global']:.4f}")
    print(f"[OK] Paquete exportado: {out_path} ({mb:.1f} MB | {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()