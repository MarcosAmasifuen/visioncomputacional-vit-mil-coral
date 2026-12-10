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
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
    roc_curve, auc, roc_auc_score, silhouette_score, davies_bouldin_score, f1_score,
)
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
    top1 = owl_seq.float()[:, :, :12]
    w, f, n = top1[:, :, :8], top1[:, :, 8:10], top1[:, :, 10:12]
    w_f, f_f, n_f = w.amax(dim=-1), f.amax(dim=-1), n.amax(dim=-1)
    summary = torch.stack([
        w_f.amax(1), w_f.topk(2, dim=1).values.mean(1), w_f.mean(1),
        (w_f > 0.15).float().mean(1), (w_f > 0.25).float().mean(1),
        f_f.amax(1), f_f.mean(1), n_f.amax(1),
        w_f.amax(1) - f_f.amax(1), w_f.amax(1) - n_f.amax(1),
    ], dim=-1)
    return torch.cat([top1.amax(1), top1.topk(2, dim=1).values.mean(1), top1.mean(1), summary], dim=-1)


def build_kinematics(seq: torch.Tensor) -> torch.Tensor:
    s = F.normalize(seq.float(), dim=-1)
    d = s[:, :, 1:, :] - s[:, :, :-1, :]
    spd = d.norm(dim=-1)
    cos = (s[:, :, 1:, :] * s[:, :, :-1, :]).sum(dim=-1)
    return torch.stack([spd.mean(-1), spd.amax(-1), spd.std(-1), cos.mean(-1), cos.amin(-1), cos.std(-1)], dim=-1)


def norm_swin_parts(swin: torch.Tensor) -> torch.Tensor:
    """Normaliza AvgPool (1024) y MaxPool (1024) por separado para equilibrar sus escalas."""
    s = swin.float()
    return torch.cat([F.normalize(s[..., :1024], dim=-1), F.normalize(s[..., 1024:], dim=-1)], dim=-1)


def audit_streams_oof(dev: dict):
    """Diagnóstico lineal 5-Fold estrictamente en OOF (339 videos, 0% fuga de Test)."""
    y = dev["y"].numpy()
    swin_m = norm_swin_parts(dev["swin"]).mean(1).numpy()
    clip_n = F.normalize(dev["clip"].float(), dim=-1).mean(1)
    clip_m = torch.cat([clip_n.mean(1), clip_n.amax(1)], dim=-1).numpy()
    sig_n = F.normalize(dev["siglip"].float(), dim=-1).mean(1)
    sig_m = torch.cat([sig_n.mean(1), sig_n.amax(1)], dim=-1).numpy()
    owl_m = dev["aux"][:, 0, :46].numpy()
    kin_m = dev["aux"][:, :, 46:].mean(1).numpy()
    all_m = np.concatenate([swin_m, clip_m, sig_m, owl_m, kin_m], axis=1)

    streams = [
        ("Swin3D-B (3D)", swin_m),
        ("CLIP-ViT-B/16", clip_m),
        ("SigLIP-2@384", sig_m),
        ("OWLv2 Armas", owl_m),
        ("Cinemática Δf", kin_m),
        ("Concat Lineal", all_m),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("=" * 90)
    print(" AUDITORÍA DE STREAMS EN OOF (339 VIDEOS | 0% FUGA DE TEST) ")
    print(f" {'Stream':<18} | {'3-Cls Acc':>9} | {'3-Cls F1':>8} | {'S1(N vs T) AUC':>14} | {'S2(V vs A) Acc / AUC':>20}")
    print("-" * 90)
    for name, X in streams:
        p3 = np.zeros((len(y), 3))
        p1 = np.zeros(len(y))
        p2 = np.full(len(y), np.nan)
        for tr, va in skf.split(X, y):
            sc = StandardScaler()
            Xtr, Xva = sc.fit_transform(X[tr]), sc.transform(X[va])
            clf3 = LogisticRegression(C=0.1, max_iter=1000).fit(Xtr, y[tr])
            p3[va] = clf3.predict_proba(Xva)
            clf1 = LogisticRegression(C=0.1, max_iter=1000).fit(Xtr, (y[tr] > 0).astype(int))
            p1[va] = clf1.predict_proba(Xva)[:, 1]
            m_tr, m_va = y[tr] > 0, y[va] > 0
            clf2 = LogisticRegression(C=0.1, max_iter=1000).fit(Xtr[m_tr], (y[tr][m_tr] == 2).astype(int))
            p2[va[m_va]] = clf2.predict_proba(Xva[m_va])[:, 1]
        acc3 = accuracy_score(y, np.argmax(p3, axis=1)) * 100.0
        f1_3 = f1_score(y, np.argmax(p3, axis=1), average="macro")
        auc1 = roc_auc_score((y > 0).astype(int), p1)
        m_th = y > 0
        y2 = (y[m_th] == 2).astype(int)
        acc2 = accuracy_score(y2, (p2[m_th] >= 0.5).astype(int)) * 100.0
        auc2 = roc_auc_score(y2, p2[m_th])
        print(f" {name:<18} | {acc3:8.2f}% | {f1_3:8.4f} | {auc1:14.4f} | {acc2:7.2f}% / {auc2:7.4f}")
    print("=" * 90)


class BinarySupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.12):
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


class CompactStageNet(nn.Module):
    """Red compacta por etapa (~350K params) con proyección Residual CORAL descartable en inferencia."""

    def __init__(self, aux_dim: int = 58, embed_dim: int = 128, dropout: float = 0.50):
        super().__init__()
        self.swin_enc = nn.Sequential(nn.Linear(2048, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.clip_attn = nn.Linear(768, 1)
        self.clip_enc = nn.Sequential(nn.Linear(1536, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.sig_attn = nn.Linear(768, 1)
        self.sig_enc = nn.Sequential(nn.Linear(1536, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.aux_enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(aux_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.30))

        self.fuse = nn.Sequential(
            nn.Linear(64 * 3 + 32, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 1))

    def _pool(self, seq: torch.Tensor, attn: nn.Linear) -> torch.Tensor:
        s = F.normalize(seq, dim=-1)
        w = torch.softmax(attn(s), dim=1)
        if self.training:
            keep = (torch.rand(s.size(0), s.size(1), 1, device=s.device) > 0.15).float()
            keep[:, 0, :] = 1.0
            w = (w * keep) / (w * keep).sum(dim=1, keepdim=True).clamp(min=1e-6)
        return torch.cat([(s * w).sum(dim=1), s.amax(dim=1)], dim=-1)

    def forward(self, swin, clip_s, sig_s, aux_v, return_features: bool = False):
        hs = self.swin_enc(swin)
        hc = self.clip_enc(self._pool(clip_s, self.clip_attn))
        hg = self.sig_enc(self._pool(sig_s, self.sig_attn))
        ha = self.aux_enc(aux_v)
        h = self.fuse(torch.cat([hs, hc, hg, ha], dim=-1))
        logit = self.head(h).squeeze(-1)
        if return_features:
            z = F.normalize(h + 0.5 * self.proj_head(h), p=2, dim=-1)
            return logit, z, h
        return logit


@torch.no_grad()
def predict_stage_tta(model, d: dict):
    model.eval()
    l0, _, h0 = model(d["swin"][:, 0], d["clip"][:, 0], d["siglip"][:, 0], d["aux"][:, 0], return_features=True)
    l1, _, h1 = model(d["swin"][:, 1], d["clip"][:, 1], d["siglip"][:, 1], d["aux"][:, 1], return_features=True)
    p = 0.5 * (torch.sigmoid(l0) + torch.sigmoid(l1))
    h = F.normalize(0.5 * (h0 + h1), p=2, dim=-1)
    return p.cpu().numpy(), h.cpu().numpy(), 0.5 * (l0 + l1)


def train_binary_stage(tr: dict, va: dict, te: dict, y_tr: torch.Tensor, y_va: torch.Tensor,
                       use_coral: bool, device: torch.device, seed: int, epochs: int = 75, lam_max: float = 0.28):
    set_seed(seed)
    model = CompactStageNet(aux_dim=tr["aux"].shape[-1]).to(device)
    con_fn = BinarySupConLoss(temperature=0.12)
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=0.12)

    n = y_tr.numel()
    y_va_np = y_va.cpu().numpy()
    best_sc, best_sd = (-1.0, -float("inf")), None

    for ep in range(1, epochs + 1):
        model.train()
        lr_s = (ep / 6.0) if ep <= 6 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 6) / (epochs - 6))))
        for pg in opt.param_groups:
            pg["lr"] = 7e-4 * lr_s

        # Full-batch por etapa (N<=272) -> SupCon sin cola ni ruido de micro-lote
        view = torch.randint(0, 2, (n,), device=device)
        bi = torch.arange(n, device=device)
        sx = tr["swin"][bi, view] + 0.035 * torch.randn(n, 2048, device=device)
        cx = tr["clip"][bi, view] + 0.035 * torch.randn(n, 16, 768, device=device)
        gx = tr["siglip"][bi, view] + 0.035 * torch.randn(n, 8, 768, device=device)
        ax = tr["aux"][bi, view] + 0.07 * torch.randn(n, tr["aux"].shape[-1], device=device)

        y_soft = y_tr.float() * 0.94 + 0.03
        lam = 0.0 if (not use_coral or ep <= 4) else (lam_max * min(1.0, (ep - 4) / 8.0))

        opt.zero_grad(set_to_none=True)
        if use_coral:
            logit, z, _ = model(sx, cx, gx, ax, return_features=True)
            l_bce = F.binary_cross_entropy_with_logits(logit, y_soft)
            l_con = con_fn(z, y_tr) if lam > 0.0 else torch.tensor(0.0, device=device)
            loss = l_bce + lam * l_con
        else:
            logit = model(sx, cx, gx, ax, return_features=False)
            loss = F.binary_cross_entropy_with_logits(logit, y_soft)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        p_va, _, l_va = predict_stage_tta(model, va)
        va_auc = float(roc_auc_score(y_va_np, p_va))
        va_loss = float(F.binary_cross_entropy_with_logits(l_va, y_va.float()).item())
        sc = (round(va_auc, 3), -va_loss)
        if sc > best_sc:
            best_sc = sc
            best_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    p_va, h_va, _ = predict_stage_tta(model, va)
    p_te, h_te, _ = predict_stage_tta(model, te)
    return p_va, h_va, p_te, h_te


def combine_probs(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    return np.stack([1.0 - p1, p1 * (1.0 - p2), p1 * p2], axis=1)


def predict_with_thresholds(p1: np.ndarray, p2: np.ndarray, t1: float = 0.5, t2: float = 0.5) -> np.ndarray:
    pred = np.zeros(len(p1), dtype=int)
    is_th = p1 >= t1
    pred[is_th] = np.where(p2[is_th] >= t2, 2, 1)
    return pred


def fit_oof_thresholds(y_oof: np.ndarray, p1_oof: np.ndarray, p2_oof: np.ndarray):
    """Ajusta (t1, t2) estrictamente en OOF (339 videos, 0% fuga de Test)."""
    base_pred = predict_with_thresholds(p1_oof, p2_oof, 0.5, 0.5)
    best_sc = (f1_score(y_oof, base_pred, average="macro"), accuracy_score(y_oof, base_pred))
    best_t = (0.50, 0.50)
    for t1 in np.linspace(0.35, 0.65, 13):
        for t2 in np.linspace(0.35, 0.65, 13):
            pr = predict_with_thresholds(p1_oof, p2_oof, t1, t2)
            sc = (f1_score(y_oof, pr, average="macro"), accuracy_score(y_oof, pr))
            if sc[0] > best_sc[0] + 0.004 or (abs(sc[0] - best_sc[0]) <= 1e-6 and sc[1] > best_sc[1] + 0.004):
                best_sc, best_t = sc, (float(t1), float(t2))
    return best_t


def run_hierarchical_cv(dev: dict, test: dict, use_coral: bool, device: torch.device, n_splits: int = 5, seeds=(42, 142)):
    y_dev = dev["y"].numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_p1, oof_p2 = np.zeros(len(y_dev), dtype=np.float32), np.zeros(len(y_dev), dtype=np.float32)
    te_p1_list, te_p2_list, te_h1_list, te_h2_list = [], [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_dev)), y_dev), 1):
        tr_t, va_t = torch.as_tensor(tr_idx), torch.as_tensor(va_idx)
        aux_tr = dev["aux"][tr_t]
        mu = aux_tr.reshape(-1, aux_tr.shape[-1]).mean(0, keepdim=True).unsqueeze(0)
        sd = aux_tr.reshape(-1, aux_tr.shape[-1]).std(0, keepdim=True).clamp(min=1e-5).unsqueeze(0)

        def _pack(src, idx_t=None):
            s = src["swin"] if idx_t is None else src["swin"][idx_t]
            c = src["clip"] if idx_t is None else src["clip"][idx_t]
            g = src["siglip"] if idx_t is None else src["siglip"][idx_t]
            a = src["aux"] if idx_t is None else src["aux"][idx_t]
            return {
                "swin": norm_swin_parts(s).to(device), "clip": c.float().to(device),
                "siglip": g.float().to(device), "aux": ((a - mu) / sd).clamp(-5.0, 5.0).float().to(device),
            }

        tr_all, va_all, te_all = _pack(dev, tr_t), _pack(dev, va_t), _pack(test)
        y1_tr = torch.as_tensor((y_dev[tr_idx] > 0).astype(int), device=device)
        y1_va = torch.as_tensor((y_dev[va_idx] > 0).astype(int), device=device)

        m_tr2 = y_dev[tr_idx] > 0
        m_va2 = y_dev[va_idx] > 0
        tr_th = _pack(dev, tr_t[m_tr2])
        va_th = _pack(dev, va_t[m_va2])
        y2_tr = torch.as_tensor((y_dev[tr_idx][m_tr2] == 2).astype(int), device=device)
        y2_va = torch.as_tensor((y_dev[va_idx][m_va2] == 2).astype(int), device=device)

        f_va_p1, f_va_p2 = [], []
        for s_base in seeds:
            sd_fold = s_base + fold * 17
            p1_va, _, p1_te, h1_te = train_binary_stage(tr_all, va_all, te_all, y1_tr, y1_va, use_coral, device, sd_fold, epochs=65, lam_max=0.20)
            p2_va_all, _, p2_te, h2_te = train_binary_stage(tr_th, va_th, te_all, y2_tr, y2_va, use_coral, device, sd_fold + 7, epochs=80, lam_max=0.35)
            # Evaluar también Stage 2 sobre todo va_all para completar p2 en OOF
            f_va_p1.append(p1_va)
            p2_full_va = np.full(len(va_idx), 0.5, dtype=np.float32)
            p2_full_va[m_va2] = p2_va_all
            f_va_p2.append(p2_full_va)
            te_p1_list.append(p1_te)
            te_p2_list.append(p2_te)
            te_h1_list.append(h1_te)
            te_h2_list.append(h2_te)

        oof_p1[va_idx] = np.mean(f_va_p1, axis=0)
        oof_p2[va_idx] = np.mean(f_va_p2, axis=0)

    # Métricas OOF (339 videos)
    oof_probs = combine_probs(oof_p1, oof_p2)
    oof_pred = np.argmax(oof_probs, axis=1)
    t1, t2 = fit_oof_thresholds(y_dev, oof_p1, oof_p2)

    m_oof_th = y_dev > 0
    s1_oof_auc = float(roc_auc_score((y_dev > 0).astype(int), oof_p1))
    s2_oof_auc = float(roc_auc_score((y_dev[m_oof_th] == 2).astype(int), oof_p2[m_oof_th]))
    s2_oof_acc = float(accuracy_score((y_dev[m_oof_th] == 2).astype(int), (oof_p2[m_oof_th] >= 0.5).astype(int)))

    # Predicción en Test Set (60 videos)
    p1_te = np.mean(te_p1_list, axis=0)
    p2_te = np.mean(te_p2_list, axis=0)
    h1_te = np.mean(te_h1_list, axis=0)
    h2_te = np.mean(te_h2_list, axis=0)
    h_joint = np.concatenate([
        h1_te / np.maximum(np.linalg.norm(h1_te, axis=1, keepdims=True), 1e-8),
        h2_te / np.maximum(np.linalg.norm(h2_te, axis=1, keepdims=True), 1e-8),
    ], axis=1)

    y_test = test["y"].numpy()
    p_test = combine_probs(p1_te, p2_te)
    pred_test = np.argmax(p_test, axis=1)
    pred_cal = predict_with_thresholds(p1_te, p2_te, t1, t2)

    _, _, f1_cls, _ = precision_recall_fscore_support(y_test, pred_test, labels=[0, 1, 2], zero_division=0)
    _, _, f1_cal, _ = precision_recall_fscore_support(y_test, pred_cal, labels=[0, 1, 2], zero_division=0)
    test_auc = float(roc_auc_score(label_binarize(y_test, classes=[0, 1, 2]), p_test, average="macro", multi_class="ovr"))
    m_te_th = y_test > 0
    s2_te_auc = float(roc_auc_score((y_test[m_te_th] == 2).astype(int), p2_te[m_te_th]))

    return {
        "oof_acc": float(accuracy_score(y_dev, oof_pred)),
        "oof_macro_f1": float(f1_score(y_dev, oof_pred, average="macro")),
        "oof_auc": float(roc_auc_score(label_binarize(y_dev, classes=[0, 1, 2]), oof_probs, average="macro", multi_class="ovr")),
        "oof_cm": confusion_matrix(y_dev, oof_pred).tolist(),
        "s1_oof_auc": s1_oof_auc,
        "s2_oof_acc": s2_oof_acc,
        "s2_oof_auc": s2_oof_auc,
        "s2_test_auc": s2_te_auc,
        "thresholds": [t1, t2],
        "y_true": y_test, "y_pred": pred_test, "y_prob": p_test, "h": h_joint,
        "accuracy": float(accuracy_score(y_test, pred_test)),
        "macro_f1": float(np.mean(f1_cls)),
        "per_class_f1": [float(v) for v in f1_cls],
        "macro_auc": test_auc,
        "confusion_matrix": confusion_matrix(y_test, pred_test).tolist(),
        "cal_accuracy": float(accuracy_score(y_test, pred_cal)),
        "cal_macro_f1": float(np.mean(f1_cal)),
        "cal_per_class_f1": [float(v) for v in f1_cal],
        "cal_confusion_matrix": confusion_matrix(y_test, pred_cal).tolist(),
        "silhouette_cosine": float(silhouette_score(h_joint, y_test, metric="cosine")),
        "davies_bouldin": float(davies_bouldin_score(h_joint, y_test)),
    }


def save_figures(res_b: dict, res_c: dict, out_dir: str, seed: int = 42):
    os.makedirs(out_dir, exist_ok=True)
    etq = ["NORMAL", "VIOLENCIA", "ARMA"]
    fig = plt.figure(figsize=(13.5, 9.2), dpi=300, facecolor="white", constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 0.95])
    fig.suptitle("Evaluación Jerárquica 2-Etapas en Test Set Inédito (60 Videos)", fontsize=14.5, fontweight="bold")
    for idx, (res, nom, cmap) in enumerate([(res_b, "Baseline Jerárquico", "Greys"), (res_c, "CORAL Jerárquico", "Blues")]):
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
        ["OOF Acc / F1 (339 Videos)", f"{res_b['oof_acc']:.2%} / {res_b['oof_macro_f1']:.4f}", f"{res_c['oof_acc']:.2%} / {res_c['oof_macro_f1']:.4f}", f"{(res_c['oof_acc']-res_b['oof_acc'])*100:+.2f} pp"],
        ["Stage-2 V vs A AUC (OOF / Test)", f"{res_b['s2_oof_auc']:.3f} / {res_b['s2_test_auc']:.3f}", f"{res_c['s2_oof_auc']:.3f} / {res_c['s2_test_auc']:.3f}", f"{res_c['s2_test_auc']-res_b['s2_test_auc']:+.3f}"],
        ["Test Accuracy (60 Videos)", f"{res_b['accuracy']:.2%}", f"{res_c['accuracy']:.2%}", f"{(res_c['accuracy']-res_b['accuracy'])*100:+.2f} pp"],
        ["Test Accuracy (CalOOF t1,t2)", f"{res_b['cal_accuracy']:.2%}", f"{res_c['cal_accuracy']:.2%}", f"{(res_c['cal_accuracy']-res_b['cal_accuracy'])*100:+.2f} pp"],
        ["Test Macro F1-Score", f"{res_b['macro_f1']:.4f}", f"{res_c['macro_f1']:.4f}", f"{res_c['macro_f1']-res_b['macro_f1']:+.4f}"],
        ["Test F1 N / V / A", f"{res_b['per_class_f1'][0]:.3f}/{res_b['per_class_f1'][1]:.3f}/{res_b['per_class_f1'][2]:.3f}", f"{res_c['per_class_f1'][0]:.3f}/{res_c['per_class_f1'][1]:.3f}/{res_c['per_class_f1'][2]:.3f}", "Video"],
        ["Silhouette Latente (Cos ↑)", f"{res_b['silhouette_cosine']:.4f}", f"{res_c['silhouette_cosine']:.4f}", f"{res_c['silhouette_cosine']-res_b['silhouette_cosine']:+.4f}"],
        ["Davies-Bouldin (↓ mejor)", f"{res_b['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']-res_b['davies_bouldin']:+.4f}"],
    ]
    tb = ax4.table(cellText=rows, colLabels=["Métrica (0% Data Leakage)", "Baseline Jerárquico", "CORAL Jerárquico", "Delta"],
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

    perp = min(18, max(5, len(res_b["y_true"]) // 4))
    tb_xy = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=seed).fit_transform(res_b["h"])
    tc_xy = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=seed).fit_transform(res_c["h"])
    red = "UMAP" if HAS_UMAP else "PCA"
    ub_xy = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(res_b["h"]) if HAS_UMAP else PCA(n_components=2, random_state=seed).fit_transform(res_b["h"])
    uc_xy = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(res_c["h"]) if HAS_UMAP else PCA(n_components=2, random_state=seed).fit_transform(res_c["h"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), dpi=300, facecolor="white", constrained_layout=True)
    fig.suptitle("Auditoría Latente Jerárquica (h_s1 ⊕ h_s2 ∈ ℝ^256): Baseline vs. CORAL", fontsize=14, fontweight="bold")
    cols, noms, mks = {0: "#16a34a", 1: "#f59e0b", 2: "#dc2626"}, {0: "Normal", 1: "Violencia", 2: "Arma"}, {0: "o", 1: "^", 2: "s"}
    for ax, xy, y, tit in [
        (axes[0, 0], tb_xy, res_b["y_true"], f"t-SNE | Baseline (Sil={res_b['silhouette_cosine']:.4f} | DBI={res_b['davies_bouldin']:.3f})"),
        (axes[0, 1], tc_xy, res_c["y_true"], f"t-SNE | CORAL (Sil={res_c['silhouette_cosine']:.4f} | DBI={res_c['davies_bouldin']:.3f})"),
        (axes[1, 0], ub_xy, res_b["y_true"], f"{red} | Baseline Jerárquico"),
        (axes[1, 1], uc_xy, res_c["y_true"], f"{red} | CORAL Jerárquico"),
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

    owl_46 = build_owl_clean(blob["owl"]).unsqueeze(1).expand(-1, 2, -1)
    aux_all = torch.cat([owl_46, build_kinematics(blob["clip"]), build_kinematics(blob["siglip"])], dim=-1)

    dev_m, test_m = (splits == "train") | (splits == "val"), (splits == "test")
    dev = {k: blob[k][dev_m] for k in ("swin", "clip", "siglip")} | {"aux": aux_all[dev_m], "y": blob["labels"][dev_m]}
    test = {k: blob[k][test_m] for k in ("swin", "clip", "siglip")} | {"aux": aux_all[test_m], "y": blob["labels"][test_m]}

    # 1. Diagnóstico leak-free por stream en OOF (339 videos)
    audit_streams_oof(dev)

    # 2. Entrenamiento Jerárquico 2-Etapas (5-Fold x 2 seeds)
    res_b = run_hierarchical_cv(dev, test, use_coral=False, device=device)
    res_c = run_hierarchical_cv(dev, test, use_coral=True, device=device)

    out_dir = os.path.join(PROJECT_ROOT, "outputs")
    save_figures(res_b, res_c, out_dir)
    keys = (
        "oof_acc", "oof_macro_f1", "oof_auc", "oof_cm", "s1_oof_auc", "s2_oof_acc", "s2_oof_auc", "s2_test_auc",
        "thresholds", "accuracy", "cal_accuracy", "macro_f1", "cal_macro_f1", "per_class_f1", "cal_per_class_f1",
        "macro_auc", "silhouette_cosine", "davies_bouldin", "confusion_matrix", "cal_confusion_matrix",
    )
    with open(os.path.join(out_dir, "reporte_test_ab.json"), "w", encoding="utf-8") as f:
        json.dump({k: {m: r[m] for m in keys} for k, r in [("baseline", res_b), ("coral", res_c)]}, f, indent=2)

    print("\n" + "=" * 92)
    print(f" RESULTADOS JERÁRQUICOS 2-ETAPAS (OOF=339 -> TEST=60 | {time.time() - t0:.1f}s) ")
    print("=" * 92)
    for nom, r in [("Baseline", res_b), ("CORAL   ", res_c)]:
        print(f"{nom} -> OOF(339): Acc {r['oof_acc']:.2%} | F1 {r['oof_macro_f1']:.4f} | S1 AUC {r['s1_oof_auc']:.4f} | S2(V/A) Acc {r['s2_oof_acc']:.2%} AUC {r['s2_oof_auc']:.4f}")
        print(f"           TEST(60): Acc {r['accuracy']:.2%} (CalOOF: {r['cal_accuracy']:.2%}) | F1 {r['macro_f1']:.4f} | AUC {r['macro_auc']:.4f} | S2 AUC {r['s2_test_auc']:.4f}")
        print(f"           F1 Video: Normal={r['per_class_f1'][0]:.4f} | Violence={r['per_class_f1'][1]:.4f} | Weaponized={r['per_class_f1'][2]:.4f}")
        print(f"           CM Test [N,V,A]: {r['confusion_matrix']} | CalOOF: {r['cal_confusion_matrix']} (t={[round(x,2) for x in r['thresholds']]})")
        print(f"           Latente : Silhouette(Cos)={r['silhouette_cosine']:.4f} | DBI={r['davies_bouldin']:.4f}")
        print("-" * 92)
    print(f"Delta OOF Acc   : {(res_c['oof_acc'] - res_b['oof_acc'])*100:+.2f} pp | Delta OOF F1 : {res_c['oof_macro_f1'] - res_b['oof_macro_f1']:+.4f}")
    print(f"Delta Test Acc  : {(res_c['accuracy'] - res_b['accuracy'])*100:+.2f} pp | Delta Test F1: {res_c['macro_f1'] - res_b['macro_f1']:+.4f}")
    print(f"Delta Silhouette: {res_c['silhouette_cosine'] - res_b['silhouette_cosine']:+.4f} (mayor es mejor)")
    print("[OK] Figuras y reporte_test_ab.json actualizados en outputs/")


if __name__ == "__main__":
    main()