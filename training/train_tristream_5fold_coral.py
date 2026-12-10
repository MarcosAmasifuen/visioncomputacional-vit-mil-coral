import os
import sys
import copy
import json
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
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


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_owl_clean(owl_seq: torch.Tensor) -> torch.Tensor:
    """Extrae 46 indicadores depurados de armas/pelea desde OWLv2 [N, 8, 24] sin fuga entre videos."""
    top1 = owl_seq.float()[:, :, :12]  # [N, 8, 12]
    w = top1[:, :, :8]                 # 8 consultas de armas
    f = top1[:, :, 8:10]               # 2 consultas de pelea
    n = top1[:, :, 10:12]              # 2 consultas normales

    c_max = top1.amax(dim=1)
    c_top2 = top1.topk(k=2, dim=1).values.mean(dim=1)
    c_mean = top1.mean(dim=1)

    w_f = w.amax(dim=-1)               # [N, 8]
    f_f = f.amax(dim=-1)
    n_f = n.amax(dim=-1)
    summary = torch.stack([
        w_f.amax(dim=1),
        w_f.topk(k=2, dim=1).values.mean(dim=1),
        w_f.mean(dim=1),
        (w_f > 0.15).float().mean(dim=1),
        (w_f > 0.25).float().mean(dim=1),
        f_f.amax(dim=1),
        f_f.mean(dim=1),
        n_f.amax(dim=1),
        w_f.amax(dim=1) - f_f.amax(dim=1),
        w_f.amax(dim=1) - n_f.amax(dim=1),
    ], dim=-1)
    return torch.cat([c_max, c_top2, c_mean, summary], dim=-1)  # [N, 46]


def build_kinematics(seq: torch.Tensor) -> torch.Tensor:
    """Extrae 6 métricas de velocidad y cambio semántico cuadro a cuadro desde [N, 2, T, 768]."""
    s = F.normalize(seq.float(), dim=-1)
    d = s[:, :, 1:, :] - s[:, :, :-1, :]
    spd = d.norm(dim=-1)
    cos = (s[:, :, 1:, :] * s[:, :, :-1, :]).sum(dim=-1)
    return torch.stack([
        spd.mean(dim=-1), spd.amax(dim=-1), spd.std(dim=-1),
        cos.mean(dim=-1), cos.amin(dim=-1), cos.std(dim=-1),
    ], dim=-1)  # [N, 2, 6]


class HardNegSupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.10, hard_neg_weight: float = 2.5):
        super().__init__()
        self.temperature = temperature
        self.hard_neg_weight = hard_neg_weight

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = z.device
        z = F.normalize(z.float(), p=2, dim=1)
        y = labels.view(-1)
        B = z.shape[0]

        logits = torch.matmul(z, z.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
        logits_mask = ~torch.eye(B, dtype=torch.bool, device=device)
        pos_mask = torch.eq(y.view(-1, 1), y.view(1, -1)) & logits_mask

        neg_w = torch.ones((B, B), dtype=torch.float32, device=device)
        hard_pair = ((y.view(-1, 1) == 1) & (y.view(1, -1) == 2)) | ((y.view(-1, 1) == 2) & (y.view(1, -1) == 1))
        neg_w = torch.where(hard_pair, torch.full_like(neg_w, self.hard_neg_weight), neg_w)

        exp_logits = torch.exp(logits) * logits_mask.float() * neg_w
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)
        pos_cnt = pos_mask.sum(dim=1)
        valid = pos_cnt > 0
        if not valid.any():
            return torch.tensor(0.0, device=device, requires_grad=True)
        return -((pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_cnt[valid].float()).mean()


class TriStreamV2Net(nn.Module):
    """
    Tri-Stream v2 con Cinemática Explícita (CLIP+SigLIP Δf), OWLv2 Compacto (64-D) y CORAL Dual-Margin:
    - En inferencia solo usa los encoders + fusión + clasificador lineal (0% costo extra por CORAL).
    """

    def __init__(self, aux_dim: int = 58, embed_dim: int = 256, num_classes: int = 3, dropout: float = 0.45):
        super().__init__()
        self.swin_enc = nn.Sequential(nn.Linear(2048, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))

        self.clip_attn = nn.Sequential(nn.Linear(768, 96), nn.Tanh(), nn.Linear(96, 1))
        self.clip_enc = nn.Sequential(nn.Linear(768 * 3, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))

        self.sig_attn = nn.Sequential(nn.Linear(768, 96), nn.Tanh(), nn.Linear(96, 1))
        self.sig_enc = nn.Sequential(nn.Linear(768 * 3, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))

        # Rama auxiliar compacta (64-D) para evidencia de armas + cinemática sin dominar la clase Normal
        self.aux_enc = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(aux_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU(),
        )

        self.fuse_proj = nn.Sequential(
            nn.Linear(192 * 3 + 64, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )

        # Cabezas auxiliares de entrenamiento CORAL (descartadas en inferencia)
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.threat_head = nn.Linear(embed_dim, 1)  # Separa Violence (0) vs Weaponized (1)

        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, num_classes))

    def _pool_temporal(self, seq: torch.Tensor, attn_net: nn.Module) -> torch.Tensor:
        s = F.normalize(seq, dim=-1)
        w = torch.softmax(attn_net(s), dim=1)
        if self.training:
            keep = (torch.rand(s.size(0), s.size(1), 1, device=s.device) > 0.15).float()
            keep[:, 0, :] = 1.0
            w = w * keep
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        f_attn = (s * w).sum(dim=1)
        f_max = s.amax(dim=1)
        f_diff = (s[:, 1:, :] - s[:, :-1, :]).abs().mean(dim=1)
        return torch.cat([f_attn, f_max, f_diff], dim=-1)

    def forward(self, swin, clip_seq, sig_seq, aux_vec, return_features: bool = False):
        h_s = self.swin_enc(F.normalize(swin, dim=-1))
        h_c = self.clip_enc(self._pool_temporal(clip_seq, self.clip_attn))
        h_g = self.sig_enc(self._pool_temporal(sig_seq, self.sig_attn))
        h_a = self.aux_enc(aux_vec)

        if self.training:
            h_s = h_s * (torch.rand(h_s.size(0), 1, device=h_s.device) > 0.08).float()
            h_c = h_c * (torch.rand(h_c.size(0), 1, device=h_c.device) > 0.08).float()
            h_g = h_g * (torch.rand(h_g.size(0), 1, device=h_g.device) > 0.08).float()

        h = self.fuse_proj(torch.cat([h_s, h_c, h_g, h_a], dim=-1))
        logits = self.classifier(h)
        if return_features:
            z = F.normalize(h + 0.5 * self.projection_head(h), p=2, dim=-1)
            threat_logit = self.threat_head(h).squeeze(-1)
            return logits, z, h, threat_logit
        return logits


class LightEMA:
    def __init__(self, model: nn.Module, decay: float = 0.94):
        self.decay = decay
        self.updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def export_state(self, model: nn.Module):
        sd = copy.deepcopy(model.state_dict())
        for k, v in self.shadow.items():
            sd[k] = v.clone()
        return sd


@torch.no_grad()
def predict_tta(model, swin, clip_s, sig_s, aux_s):
    model.eval()
    l0, _, h0, _ = model(swin[:, 0], clip_s[:, 0], sig_s[:, 0], aux_s[:, 0], return_features=True)
    l1, _, h1, _ = model(swin[:, 1], clip_s[:, 1], sig_s[:, 1], aux_s[:, 1], return_features=True)
    probs = 0.5 * (torch.softmax(l0, dim=1) + torch.softmax(l1, dim=1))
    h = F.normalize(0.5 * (h0 + h1), p=2, dim=-1)
    return probs.cpu().numpy(), h.cpu().numpy(), 0.5 * (l0 + l1)


def fit_oof_calibration(y_oof: np.ndarray, p_oof: np.ndarray):
    """Calibra prior [1.0, w_v, w_w] estrictamente sobre los 339 videos OOF (0% fuga de Test)."""
    best_w = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    base_pred = np.argmax(p_oof, axis=1)
    best_sc = (f1_score(y_oof, base_pred, average="macro", zero_division=0), accuracy_score(y_oof, base_pred))
    for w_v in np.linspace(0.75, 1.35, 25):
        for w_w in np.linspace(0.75, 1.35, 25):
            w = np.array([1.0, w_v, w_w], dtype=np.float32)
            pred = np.argmax(p_oof * w, axis=1)
            sc = (f1_score(y_oof, pred, average="macro", zero_division=0), accuracy_score(y_oof, pred))
            if sc[0] > best_sc[0] + 0.005 or (abs(sc[0] - best_sc[0]) <= 1e-6 and sc[1] > best_sc[1] + 0.005):
                best_sc, best_w = sc, w
    return best_w


def run_single_fold(tr, va, te, use_coral: bool, device: torch.device, seed: int, epochs: int = 65):
    set_seed(seed)
    model = TriStreamV2Net(aux_dim=tr["aux"].shape[-1]).to(device)
    ema = LightEMA(model, decay=0.94)
    ce_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    con_fn = HardNegSupConLoss(temperature=0.10, hard_neg_weight=2.5)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.08)

    n_tr = tr["y"].shape[0]
    batch_size = 64
    best_state, best_sc, best_ep = None, (-1.0, -1.0, float("inf")), 0
    hist = {"val_f1": [], "ce": [], "con": []}

    for ep in range(1, epochs + 1):
        model.train()
        lr_scale = (ep / 5.0) if ep <= 5 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 5) / (epochs - 5))))
        for pg in opt.param_groups:
            pg["lr"] = 6e-4 * lr_scale

        perm = torch.randperm(n_tr, device=device)
        lam_con = 0.0 if (not use_coral or ep <= 3) else (0.25 * min(1.0, (ep - 3) / 6.0))
        lam_thr = 0.0 if (not use_coral or ep <= 3) else (0.25 * min(1.0, (ep - 3) / 6.0))
        s_ce, s_con, tot = 0.0, 0.0, 0

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            y = tr["y"][idx]
            view = torch.randint(0, 2, (idx.numel(),), device=device)
            b_idx = torch.arange(idx.numel(), device=device)

            s_x = tr["swin"][idx][b_idx, view] + 0.03 * torch.randn(idx.numel(), 2048, device=device)
            c_x = tr["clip"][idx][b_idx, view] + 0.03 * torch.randn(idx.numel(), 16, 768, device=device)
            g_x = tr["siglip"][idx][b_idx, view] + 0.03 * torch.randn(idx.numel(), 8, 768, device=device)
            a_x = tr["aux"][idx][b_idx, view] + 0.06 * torch.randn(idx.numel(), tr["aux"].shape[-1], device=device)

            opt.zero_grad(set_to_none=True)
            if use_coral:
                logits, z, _, thr_logit = model(s_x, c_x, g_x, a_x, return_features=True)
                l_ce = ce_fn(logits, y)
                l_con = con_fn(z, y) if lam_con > 0.0 else torch.tensor(0.0, device=device)
                t_mask = (y == 1) | (y == 2)
                if lam_thr > 0.0 and t_mask.any():
                    l_thr = F.binary_cross_entropy_with_logits(thr_logit[t_mask], (y[t_mask] == 2).float())
                else:
                    l_thr = torch.tensor(0.0, device=device)
                loss = l_ce + lam_con * l_con + lam_thr * l_thr
            else:
                logits = model(s_x, c_x, g_x, a_x, return_features=False)
                l_ce = ce_fn(logits, y)
                l_con = torch.tensor(0.0, device=device)
                loss = l_ce

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)

            bs = y.size(0)
            s_ce += l_ce.item() * bs
            s_con += l_con.item() * bs
            tot += bs

        # Evaluar RAW y EMA en el fold de validación
        p_val, _, l_val = predict_tta(model, va["swin"], va["clip"], va["siglip"], va["aux"])
        y_v_np = va["y"].cpu().numpy()
        sc_raw = (
            float(f1_score(y_v_np, np.argmax(p_val, axis=1), average="macro", zero_division=0)),
            float(accuracy_score(y_v_np, np.argmax(p_val, axis=1))),
            -float(F.cross_entropy(l_val, va["y"]).item()),
        )
        chosen_sc, chosen_sd = sc_raw, None

        if ep >= 10:
            ema_sd = ema.export_state(model)
            raw_sd = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_sd)
            p_e, _, l_e = predict_tta(model, va["swin"], va["clip"], va["siglip"], va["aux"])
            sc_ema = (
                float(f1_score(y_v_np, np.argmax(p_e, axis=1), average="macro", zero_division=0)),
                float(accuracy_score(y_v_np, np.argmax(p_e, axis=1))),
                -float(F.cross_entropy(l_e, va["y"]).item()),
            )
            model.load_state_dict(raw_sd)
            if sc_ema > sc_raw:
                chosen_sc, chosen_sd = sc_ema, ema_sd

        hist["val_f1"].append(chosen_sc[0])
        hist["ce"].append(s_ce / tot)
        hist["con"].append(s_con / tot)

        if chosen_sc > best_sc:
            best_sc, best_ep = chosen_sc, ep
            best_state = chosen_sd if chosen_sd is not None else copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    p_oof, h_oof, _ = predict_tta(model, va["swin"], va["clip"], va["siglip"], va["aux"])
    p_test, h_test, _ = predict_tta(model, te["swin"], te["clip"], te["siglip"], te["aux"])
    return p_oof, h_oof, p_test, h_test, hist, best_ep, best_state


def run_5fold_cv(dev: dict, test: dict, use_coral: bool, device: torch.device, n_splits: int = 5):
    y_dev_np = dev["y"].cpu().numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_probs = np.zeros((len(y_dev_np), 3), dtype=np.float32)
    oof_h = np.zeros((len(y_dev_np), 256), dtype=np.float32)
    test_probs_folds, test_h_folds, hists, best_eps, states = [], [], [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_dev_np)), y_dev_np), 1):
        tr_t = torch.as_tensor(tr_idx, dtype=torch.long)
        va_t = torch.as_tensor(va_idx, dtype=torch.long)

        # Escalado de aux (OWLv2 + Cinemática) ESTRICTAMENTE con el fold de entrenamiento
        aux_tr_raw = dev["aux"][tr_t]
        mu = aux_tr_raw.reshape(-1, aux_tr_raw.shape[-1]).mean(dim=0, keepdim=True).unsqueeze(0)
        sd = aux_tr_raw.reshape(-1, aux_tr_raw.shape[-1]).std(dim=0, keepdim=True).clamp(min=1e-5).unsqueeze(0)

        def _pack(src, idx_t=None):
            s = src["swin"] if idx_t is None else src["swin"][idx_t]
            c = src["clip"] if idx_t is None else src["clip"][idx_t]
            g = src["siglip"] if idx_t is None else src["siglip"][idx_t]
            a = src["aux"] if idx_t is None else src["aux"][idx_t]
            y = src["y"] if idx_t is None else src["y"][idx_t]
            a_norm = ((a - mu) / sd).clamp(-5.0, 5.0)
            return {
                "swin": s.float().to(device), "clip": c.float().to(device),
                "siglip": g.float().to(device), "aux": a_norm.float().to(device),
                "y": y.long().to(device),
            }

        p_va, h_va, p_te, h_te, hist, b_ep, b_sd = run_single_fold(
            _pack(dev, tr_t), _pack(dev, va_t), _pack(test),
            use_coral=use_coral, device=device, seed=42 + fold * 100, epochs=65,
        )
        oof_probs[va_idx] = p_va
        oof_h[va_idx] = h_va
        test_probs_folds.append(p_te)
        test_h_folds.append(h_te)
        hists.append(hist)
        best_eps.append(b_ep)
        states.append(b_sd)

    # Métricas OOF (339 videos) y calibración ciega
    oof_pred = np.argmax(oof_probs, axis=1)
    oof_acc = float(accuracy_score(y_dev_np, oof_pred))
    oof_f1 = float(f1_score(y_dev_np, oof_pred, average="macro", zero_division=0))
    oof_auc = float(roc_auc_score(label_binarize(y_dev_np, classes=[0, 1, 2]), oof_probs, average="macro", multi_class="ovr"))
    cal_w = fit_oof_calibration(y_dev_np, oof_probs)

    # Ensamble de 5 folds sobre Test Set inédito (60 videos)
    p_test = np.mean(test_probs_folds, axis=0)
    h_test = np.mean(test_h_folds, axis=0)
    h_test = h_test / np.maximum(np.linalg.norm(h_test, axis=1, keepdims=True), 1e-8)

    y_test = test["y"].cpu().numpy()
    pred_test = np.argmax(p_test, axis=1)
    pred_cal = np.argmax(p_test * cal_w, axis=1)

    _, _, f1_cls, _ = precision_recall_fscore_support(y_test, pred_test, labels=[0, 1, 2], zero_division=0)
    _, _, f1_cal, _ = precision_recall_fscore_support(y_test, pred_cal, labels=[0, 1, 2], zero_division=0)
    test_auc = float(roc_auc_score(label_binarize(y_test, classes=[0, 1, 2]), p_test, average="macro", multi_class="ovr"))

    return {
        "best_epochs": best_eps,
        "states": states,
        "hist_val_f1_mean": np.mean([h["val_f1"] for h in hists], axis=0).tolist(),
        "hist_val_f1_std": np.std([h["val_f1"] for h in hists], axis=0).tolist(),
        "hist_ce_mean": np.mean([h["ce"] for h in hists], axis=0).tolist(),
        "hist_con_mean": np.mean([h["con"] for h in hists], axis=0).tolist(),
        "oof_acc": oof_acc,
        "oof_macro_f1": oof_f1,
        "oof_auc": oof_auc,
        "oof_cm": confusion_matrix(y_dev_np, oof_pred).tolist(),
        "y_true": y_test,
        "y_pred": pred_test,
        "y_prob": p_test,
        "h": h_test,
        "accuracy": float(accuracy_score(y_test, pred_test)),
        "macro_f1": float(np.mean(f1_cls)),
        "per_class_f1": [float(v) for v in f1_cls],
        "macro_auc": test_auc,
        "confusion_matrix": confusion_matrix(y_test, pred_test).tolist(),
        "cal_weights": [float(v) for v in cal_w],
        "cal_accuracy": float(accuracy_score(y_test, pred_cal)),
        "cal_macro_f1": float(np.mean(f1_cal)),
        "cal_confusion_matrix": confusion_matrix(y_test, pred_cal).tolist(),
        "silhouette_cosine": float(silhouette_score(h_test, y_test, metric="cosine")),
        "davies_bouldin": float(davies_bouldin_score(h_test, y_test)),
    }


def save_figures(res_b: dict, res_c: dict, out_dir: str, seed: int = 42):
    os.makedirs(out_dir, exist_ok=True)
    ep = np.arange(1, len(res_c["hist_val_f1_mean"]) + 1)

    # Figura 1: Curvas promedio 5-Fold CV
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300, facecolor="white", constrained_layout=True)
    fig.suptitle("Validación Cruzada 5-Fold (339 Videos OOF): Baseline vs. CORAL Dual-Margin", fontsize=13, fontweight="bold")
    bm, bs = np.array(res_b["hist_val_f1_mean"]), np.array(res_b["hist_val_f1_std"])
    cm_, cs = np.array(res_c["hist_val_f1_mean"]), np.array(res_c["hist_val_f1_std"])
    axes[0].plot(ep, bm, "--", color="#64748b", lw=2, label="Baseline 5-Fold Val F1")
    axes[0].fill_between(ep, bm - bs, bm + bs, color="#94a3b8", alpha=0.18)
    axes[0].plot(ep, cm_, "-", color="#e11d48", lw=2.3, label="CORAL 5-Fold Val F1")
    axes[0].fill_between(ep, cm_ - cs, cm_ + cs, color="#fda4af", alpha=0.22)
    axes[0].set(title="Macro-F1 Promedio ± Desv. Est. (5 Folds)", xlabel="Época", ylabel="Macro F1")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="lower right")

    axes[1].plot(ep, res_b["hist_ce_mean"], "--", color="#64748b", lw=1.8, label="Baseline CE")
    axes[1].plot(ep, res_c["hist_ce_mean"], "-", color="#0284c7", lw=2.2, label="CORAL CE")
    axes[1].set(title="Convergencia Media CE + Hard-Negative SupCon", xlabel="Época", ylabel="CE Loss")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    ax2 = axes[1].twinx()
    ax2.plot(ep, res_c["hist_con_mean"], "-", color="#ea580c", lw=2.0, label="CORAL SupCon")
    ax2.set_ylabel("SupCon Loss", color="#ea580c")
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, loc="upper right")
    fig.savefig(os.path.join(out_dir, "01_curvas_entrenamiento_ab.png"), dpi=300, facecolor="white")
    plt.close(fig)

    # Figura 2: Test Set
    etq = ["NORMAL", "VIOLENCIA", "ARMA"]
    fig = plt.figure(figsize=(13.5, 9.4), dpi=300, facecolor="white", constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 0.95])
    fig.suptitle("Evaluación Final en Test Set Inédito (60 Videos) — Tri-Stream v2 (5-Fold CV)", fontsize=14.5, fontweight="bold")
    for idx, (res, nom, cmap) in enumerate([(res_b, "Baseline 5-Fold", "Greys"), (res_c, "CORAL Dual-Margin 5-Fold", "Blues")]):
        ax = fig.add_subplot(gs[0, idx])
        cm = np.array(res["confusion_matrix"], dtype=float)
        sns.heatmap(cm / np.maximum(cm.sum(1, keepdims=True), 1), annot=True, fmt=".1%", cmap=cmap,
                    xticklabels=etq, yticklabels=etq, cbar=False, annot_kws={"size": 10, "weight": "bold"}, ax=ax)
        ax.set(title=f"{nom}\n(Acc: {res['accuracy']:.1%} | F1: {res['macro_f1']:.4f})", ylabel="Real", xlabel="Predicción")

    ax3 = fig.add_subplot(gs[0, 2])
    yb = label_binarize(res_c["y_true"], classes=[0, 1, 2])
    for i, col in enumerate(["#16a34a", "#f59e0b", "#dc2626"]):
        fpr, tpr, _ = roc_curve(yb[:, i], res_c["y_prob"][:, i])
        ax3.plot(fpr, tpr, color=col, lw=2.2, label=f"CORAL {etq[i]} (AUC={auc(fpr, tpr):.3f})")
    ax3.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5)
    ax3.set(title=f"ROC OvR | AUC: Base={res_b['macro_auc']:.3f} vs CORAL={res_c['macro_auc']:.3f}", xlabel="FPR", ylabel="TPR")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower right", fontsize=8.5)

    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis("off")
    rows = [
        ["OOF Accuracy / F1 (339 Videos)", f"{res_b['oof_acc']:.2%} / {res_b['oof_macro_f1']:.4f}", f"{res_c['oof_acc']:.2%} / {res_c['oof_macro_f1']:.4f}", f"{(res_c['oof_acc']-res_b['oof_acc'])*100:+.2f} pp"],
        ["Test Accuracy (60 Videos)", f"{res_b['accuracy']:.2%}", f"{res_c['accuracy']:.2%}", f"{(res_c['accuracy']-res_b['accuracy'])*100:+.2f} pp"],
        ["Test Accuracy (CalOOF 339)", f"{res_b['cal_accuracy']:.2%}", f"{res_c['cal_accuracy']:.2%}", f"{(res_c['cal_accuracy']-res_b['cal_accuracy'])*100:+.2f} pp"],
        ["Test Macro F1-Score", f"{res_b['macro_f1']:.4f}", f"{res_c['macro_f1']:.4f}", f"{res_c['macro_f1']-res_b['macro_f1']:+.4f}"],
        ["Test F1 N / V / A", f"{res_b['per_class_f1'][0]:.3f}/{res_b['per_class_f1'][1]:.3f}/{res_b['per_class_f1'][2]:.3f}", f"{res_c['per_class_f1'][0]:.3f}/{res_c['per_class_f1'][1]:.3f}/{res_c['per_class_f1'][2]:.3f}", "Video"],
        ["Test Macro ROC-AUC", f"{res_b['macro_auc']:.4f}", f"{res_c['macro_auc']:.4f}", f"{res_c['macro_auc']-res_b['macro_auc']:+.4f}"],
        ["Silhouette Latente (Cos ↑)", f"{res_b['silhouette_cosine']:.4f}", f"{res_c['silhouette_cosine']:.4f}", f"{res_c['silhouette_cosine']-res_b['silhouette_cosine']:+.4f}"],
        ["Davies-Bouldin (↓ mejor)", f"{res_b['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']-res_b['davies_bouldin']:+.4f}"],
    ]
    tb = ax4.table(cellText=rows, colLabels=["Métrica (0% Data Leakage)", "Baseline 5-Fold", "CORAL 5-Fold", "Delta"],
                   loc="center", cellLoc="center", bbox=[0.04, 0.03, 0.92, 0.90])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9.5)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", weight="bold")
        elif c == 2:
            cell.set_facecolor("#eff6ff")
    fig.savefig(os.path.join(out_dir, "02_evaluacion_test_ab.png"), dpi=300, facecolor="white")
    plt.close(fig)

    # Figura 3: Auditoría Latente
    perp = min(18, max(5, len(res_b["y_true"]) // 4))
    tb_xy = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=seed).fit_transform(res_b["h"])
    tc_xy = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=seed).fit_transform(res_c["h"])
    red = "UMAP" if HAS_UMAP else "PCA"
    ub_xy = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(res_b["h"]) if HAS_UMAP else PCA(n_components=2, random_state=seed).fit_transform(res_b["h"])
    uc_xy = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(res_c["h"]) if HAS_UMAP else PCA(n_components=2, random_state=seed).fit_transform(res_c["h"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), dpi=300, facecolor="white", constrained_layout=True)
    fig.suptitle("Auditoría Latente (h ∈ ℝ^256, Test Set): Baseline vs. CORAL Dual-Margin", fontsize=14, fontweight="bold")
    cols, noms, mks = {0: "#16a34a", 1: "#f59e0b", 2: "#dc2626"}, {0: "Normal", 1: "Violencia", 2: "Arma"}, {0: "o", 1: "^", 2: "s"}
    for ax, xy, y, tit in [
        (axes[0, 0], tb_xy, res_b["y_true"], f"t-SNE | Baseline (Sil={res_b['silhouette_cosine']:.4f} | DBI={res_b['davies_bouldin']:.3f})"),
        (axes[0, 1], tc_xy, res_c["y_true"], f"t-SNE | CORAL (Sil={res_c['silhouette_cosine']:.4f} | DBI={res_c['davies_bouldin']:.3f})"),
        (axes[1, 0], ub_xy, res_b["y_true"], f"{red} | Baseline 5-Fold"),
        (axes[1, 1], uc_xy, res_c["y_true"], f"{red} | CORAL Dual-Margin 5-Fold"),
    ]:
        for cid in [0, 1, 2]:
            m = y == cid
            ax.scatter(xy[m, 0], xy[m, 1], c=cols[cid], label=noms[cid], marker=mks[cid], s=55, alpha=0.85, edgecolors="white", linewidths=0.5)
        ax.set(title=tit, xticks=[], yticks=[])
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.legend(fontsize=9)
    fig.savefig(os.path.join(out_dir, "03_auditoria_latente_coral.png"), dpi=300, facecolor="white")
    plt.close(fig)


def main():
    t0 = time.time()
    cache_path = os.path.join(PROJECT_ROOT, "data", "tristream_features_cache.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"No se encontró {cache_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(cache_path, map_location="cpu", weights_only=False)
    splits = np.array(blob["splits"])

    owl_46 = build_owl_clean(blob["owl"]).unsqueeze(1).expand(-1, 2, -1)  # [N, 2, 46]
    kin_clip = build_kinematics(blob["clip"])                              # [N, 2, 6]
    kin_sig = build_kinematics(blob["siglip"])                             # [N, 2, 6]
    aux_all = torch.cat([owl_46, kin_clip, kin_sig], dim=-1)               # [N, 2, 58]

    dev_m = (splits == "train") | (splits == "val")
    test_m = splits == "test"

    dev = {
        "swin": blob["swin"][dev_m], "clip": blob["clip"][dev_m],
        "siglip": blob["siglip"][dev_m], "aux": aux_all[dev_m], "y": blob["labels"][dev_m],
    }
    test = {
        "swin": blob["swin"][test_m], "clip": blob["clip"][test_m],
        "siglip": blob["siglip"][test_m], "aux": aux_all[test_m], "y": blob["labels"][test_m],
    }

    res_b = run_5fold_cv(dev, test, use_coral=False, device=device, n_splits=5)
    res_c = run_5fold_cv(dev, test, use_coral=True, device=device, n_splits=5)

    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    out_dir = os.path.join(PROJECT_ROOT, "outputs")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(res_b["states"], os.path.join(ckpt_dir, "best_baseline_tristream_5fold.pth"))
    torch.save(res_c["states"], os.path.join(ckpt_dir, "best_coral_tristream_5fold.pth"))
    save_figures(res_b, res_c, out_dir)

    keys = (
        "best_epochs", "oof_acc", "oof_macro_f1", "oof_auc", "oof_cm",
        "accuracy", "cal_accuracy", "macro_f1", "cal_macro_f1", "per_class_f1",
        "macro_auc", "silhouette_cosine", "davies_bouldin", "confusion_matrix", "cal_confusion_matrix", "cal_weights",
    )
    report = {k: {m: r[m] for m in keys} for k, r in [("baseline", res_b), ("coral", res_c)]}
    with open(os.path.join(out_dir, "reporte_test_ab.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 92)
    print(f" RESULTADOS TRI-STREAM v2 (5-FOLD CV OOF=339 -> TEST=60 | {time.time() - t0:.1f}s) ")
    print("=" * 92)
    for nom, r in [("Baseline", res_b), ("CORAL   ", res_c)]:
        print(f"{nom} -> OOF(339): Acc {r['oof_acc']:.2%} | F1 {r['oof_macro_f1']:.4f} | AUC {r['oof_auc']:.4f} | CM OOF: {r['oof_cm']}")
        print(f"           TEST(60): Acc {r['accuracy']:.2%} (CalOOF: {r['cal_accuracy']:.2%}) | F1 {r['macro_f1']:.4f} | AUC {r['macro_auc']:.4f}")
        print(f"           F1 Video: Normal={r['per_class_f1'][0]:.4f} | Violence={r['per_class_f1'][1]:.4f} | Weaponized={r['per_class_f1'][2]:.4f}")
        print(f"           CM Test [N,V,A]: {r['confusion_matrix']} | CalOOF: {r['cal_confusion_matrix']} (w={[round(x,2) for x in r['cal_weights']]})")
        print(f"           Latente : Silhouette(Cos)={r['silhouette_cosine']:.4f} | DBI={r['davies_bouldin']:.4f}")
        print("-" * 92)
    print(f"Delta OOF Acc   : {(res_c['oof_acc'] - res_b['oof_acc'])*100:+.2f} pp | Delta OOF F1 : {res_c['oof_macro_f1'] - res_b['oof_macro_f1']:+.4f}")
    print(f"Delta Test Acc  : {(res_c['accuracy'] - res_b['accuracy'])*100:+.2f} pp | Delta Test F1: {res_c['macro_f1'] - res_b['macro_f1']:+.4f}")
    print(f"Delta Silhouette: {res_c['silhouette_cosine'] - res_b['silhouette_cosine']:+.4f} (mayor es mejor)")
    print("[OK] Figuras y reporte_test_ab.json actualizados en outputs/")


if __name__ == "__main__":
    main()