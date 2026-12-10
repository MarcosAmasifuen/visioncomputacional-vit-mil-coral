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


def norm_swin_parts(swin: torch.Tensor) -> torch.Tensor:
    s = swin.float()
    return torch.cat([F.normalize(s[..., :1024], dim=-1), F.normalize(s[..., 1024:], dim=-1)], dim=-1)


def build_owl_hd_features(owl_seq: torch.Tensor) -> torch.Tensor:
    """Extrae 52 indicadores depurados desde OWLv2-HD [N, 10, 28] (10 consultas de armas + 2 pelea + 2 normal)."""
    top1 = owl_seq.float()[:, :, :14]
    w, f, n = top1[:, :, :10], top1[:, :, 10:12], top1[:, :, 12:14]
    w_f, f_f, n_f = w.amax(dim=-1), f.amax(dim=-1), n.amax(dim=-1)
    summary = torch.stack([
        w_f.amax(1),
        w_f.topk(2, dim=1).values.mean(1),
        w_f.topk(3, dim=1).values.mean(1),
        w_f.mean(1),
        (w_f > 0.12).float().mean(1),
        (w_f > 0.20).float().mean(1),
        (w_f > 0.30).float().mean(1),
        f_f.amax(1),
        w_f.amax(1) - f_f.amax(1),
        w_f.amax(1) - n_f.amax(1),
    ], dim=-1)
    return torch.cat([top1.amax(1), top1.topk(2, dim=1).values.mean(1), top1.mean(1), summary], dim=-1)


def audit_hd_streams_oof(dev: dict):
    y = dev["y"].numpy()
    swin_m = norm_swin_parts(dev["swin"]).mean(1).numpy()
    sf = F.normalize(dev["so_full"].float(), dim=-1).mean(1)
    sf_m = torch.cat([sf.mean(1), sf.amax(1)], dim=-1).numpy()
    sz = F.normalize(dev["so_zoom"].float(), dim=-1).mean(1)
    sz_m = torch.cat([sz.mean(1), sz.amax(1)], dim=-1).numpy()
    sb = F.normalize(dev["siglip"].float(), dim=-1).mean(1)
    sb_m = torch.cat([sb.mean(1), sb.amax(1)], dim=-1).numpy()
    owl_m = dev["owl_hd"].numpy()
    combo_s2 = np.concatenate([sf_m, sz_m, sb_m, swin_m, owl_m], axis=1)

    streams = [
        ("SigLIP-SO400M Full", sf_m),
        ("SigLIP-SO400M Zoom", sz_m),
        ("SigLIP-2 Base@384", sb_m),
        ("OWLv2-HD Nativo", owl_m),
        ("Swin3D-B (3D)", swin_m),
        ("Combo S2 Lineal", combo_s2),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("=" * 90)
    print(" AUDITORÍA HD EN OOF (339 VIDEOS | 0% FUGA DE TEST) ")
    print(f" {'Stream':<20} | {'S1(N vs T) AUC':>14} | {'S2(V vs A) Acc':>14} | {'S2(V vs A) AUC':>14}")
    print("-" * 90)
    for name, X in streams:
        p1 = np.zeros(len(y))
        p2 = np.full(len(y), np.nan)
        for tr, va in skf.split(X, y):
            sc = StandardScaler()
            Xtr, Xva = sc.fit_transform(X[tr]), sc.transform(X[va])
            p1[va] = LogisticRegression(C=0.1, max_iter=1000).fit(Xtr, (y[tr] > 0).astype(int)).predict_proba(Xva)[:, 1]
            m_tr, m_va = y[tr] > 0, y[va] > 0
            p2[va[m_va]] = LogisticRegression(C=0.1, max_iter=1000).fit(Xtr[m_tr], (y[tr][m_tr] == 2).astype(int)).predict_proba(Xva[m_va])[:, 1]
        auc1 = roc_auc_score((y > 0).astype(int), p1)
        m_th = y > 0
        y2 = (y[m_th] == 2).astype(int)
        acc2 = accuracy_score(y2, (p2[m_th] >= 0.5).astype(int)) * 100.0
        auc2 = roc_auc_score(y2, p2[m_th])
        print(f" {name:<20} | {auc1:14.4f} | {acc2:13.2f}% | {auc2:14.4f}")
    print("=" * 90)


class BinarySupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.16):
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


class Stage1ThreatNet(nn.Module):
    """Etapa 1 depurada (Normal vs Amenaza): solo Swin3D + SigLIP-SO400M Full + CLIP."""

    def __init__(self, so_dim: int, embed_dim: int = 128, dropout: float = 0.45):
        super().__init__()
        self.swin_enc = nn.Sequential(nn.Linear(2048, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.so_attn = nn.Linear(so_dim, 1)
        self.so_enc = nn.Sequential(nn.Linear(so_dim * 2, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.clip_attn = nn.Linear(768, 1)
        self.clip_enc = nn.Sequential(nn.Linear(1536, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout))
        self.fuse = nn.Sequential(
            nn.Linear(176, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.proj_head = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 1))

    def _pool(self, seq: torch.Tensor, attn: nn.Linear) -> torch.Tensor:
        s = F.normalize(seq, dim=-1)
        w = torch.softmax(attn(s), dim=1)
        return torch.cat([(s * w).sum(dim=1), s.amax(dim=1)], dim=-1)

    def forward(self, d, view_idx, return_features: bool = False):
        bi = torch.arange(view_idx.numel(), device=view_idx.device)
        sx = d["swin"][bi, view_idx]
        fx = d["so_full"][bi, view_idx]
        cx = d["clip"][bi, view_idx]
        if self.training:
            sx = sx + 0.03 * torch.randn_like(sx)
            fx = fx + 0.03 * torch.randn_like(fx)
            cx = cx + 0.03 * torch.randn_like(cx)
        h = self.fuse(torch.cat([self.swin_enc(sx), self.so_enc(self._pool(fx, self.so_attn)), self.clip_enc(self._pool(cx, self.clip_attn))], dim=-1))
        logit = self.head(h).squeeze(-1)
        if return_features:
            return logit, F.normalize(h + 0.5 * self.proj_head(h), p=2, dim=-1), h
        return logit


class Stage2WeaponSpecialistNet(nn.Module):
    """Etapa 2 especialista (Violence vs Weaponized): SO400M Full + Motion-Zoom + SigLIP-Base + OWLv2-HD + Swin3D."""

    def __init__(self, so_dim: int, owl_dim: int, embed_dim: int = 128, dropout: float = 0.50):
        super().__init__()
        self.sf_attn = nn.Linear(so_dim, 1)
        self.sf_enc = nn.Sequential(nn.Linear(so_dim * 2, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.sz_attn = nn.Linear(so_dim, 1)
        self.sz_enc = nn.Sequential(nn.Linear(so_dim * 2, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.sb_attn = nn.Linear(768, 1)
        self.sb_enc = nn.Sequential(nn.Linear(1536, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout))
        self.swin_enc = nn.Sequential(nn.Linear(2048, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout))
        self.owl_enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(owl_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.25))

        self.fuse = nn.Sequential(
            nn.Linear(256, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.proj_head = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 1))

    def _pool(self, seq: torch.Tensor, attn: nn.Linear) -> torch.Tensor:
        s = F.normalize(seq, dim=-1)
        w = torch.softmax(attn(s), dim=1)
        if self.training:
            keep = (torch.rand(s.size(0), s.size(1), 1, device=s.device) > 0.15).float()
            keep[:, 0, :] = 1.0
            w = (w * keep) / (w * keep).sum(dim=1, keepdim=True).clamp(min=1e-6)
        return torch.cat([(s * w).sum(dim=1), s.amax(dim=1)], dim=-1)

    def forward(self, d, view_idx, return_features: bool = False):
        bi = torch.arange(view_idx.numel(), device=view_idx.device)
        sf = d["so_full"][bi, view_idx]
        sz = d["so_zoom"][bi, view_idx]
        sb = d["siglip"][bi, view_idx]
        sw = d["swin"][bi, view_idx]
        ow = d["owl_hd"]
        if self.training:
            sf = sf + 0.04 * torch.randn_like(sf)
            sz = sz + 0.04 * torch.randn_like(sz)
            sb = sb + 0.04 * torch.randn_like(sb)
            sw = sw + 0.04 * torch.randn_like(sw)
            ow = ow + 0.08 * torch.randn_like(ow)

        h_sf = self.sf_enc(self._pool(sf, self.sf_attn))
        h_sz = self.sz_enc(self._pool(sz, self.sz_attn))
        h_sb = self.sb_enc(self._pool(sb, self.sb_attn))
        h_sw = self.swin_enc(sw)
        h_ow = self.owl_enc(ow)

        if self.training:
            h_sb = h_sb * (torch.rand(h_sb.size(0), 1, device=h_sb.device) > 0.15).float()
            h_sw = h_sw * (torch.rand(h_sw.size(0), 1, device=h_sw.device) > 0.15).float()

        h = self.fuse(torch.cat([h_sf, h_sz, h_sb, h_sw, h_ow], dim=-1))
        logit = self.head(h).squeeze(-1)
        if return_features:
            return logit, F.normalize(h + 0.5 * self.proj_head(h), p=2, dim=-1), h
        return logit


@torch.no_grad()
def predict_stage_tta(model, d: dict, device: torch.device):
    model.eval()
    n = d["swin"].shape[0]
    v0 = torch.zeros(n, dtype=torch.long, device=device)
    v1 = torch.ones(n, dtype=torch.long, device=device)
    l0, _, h0 = model(d, v0, return_features=True)
    l1, _, h1 = model(d, v1, return_features=True)
    p = 0.5 * (torch.sigmoid(l0) + torch.sigmoid(l1))
    h = F.normalize(0.5 * (h0 + h1), p=2, dim=-1)
    return p.cpu().numpy(), h.cpu().numpy(), 0.5 * (l0 + l1)


def train_stage(model, tr, va, te, y_tr, y_va, use_coral: bool, device, seed: int, epochs: int, lam_max: float):
    set_seed(seed)
    model = model.to(device)
    ema = LightEMA(model, decay=0.94)
    con_fn = BinarySupConLoss(temperature=0.16)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.15)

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

        p_va, _, l_va = predict_stage_tta(model, va, device)
        sc_raw = (round(float(roc_auc_score(y_va_np, p_va)), 3), -float(F.binary_cross_entropy_with_logits(l_va, y_va.float()).item()))
        chosen_sc, chosen_sd = sc_raw, None

        if ep >= 15:
            ema_sd = ema.export(model)
            raw_sd = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_sd)
            p_e, _, l_e = predict_stage_tta(model, va, device)
            sc_ema = (round(float(roc_auc_score(y_va_np, p_e)), 3), -float(F.binary_cross_entropy_with_logits(l_e, y_va.float()).item()))
            model.load_state_dict(raw_sd)
            if sc_ema > sc_raw:
                chosen_sc, chosen_sd = sc_ema, ema_sd

        if chosen_sc > best_sc:
            best_sc = chosen_sc
            best_sd = chosen_sd if chosen_sd is not None else copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    p_va, h_va, _ = predict_stage_tta(model, va, device)
    p_te, h_te, _ = predict_stage_tta(model, te, device)
    return p_va, h_va, p_te, h_te


def combine_probs(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    return np.stack([1.0 - p1, p1 * (1.0 - p2), p1 * p2], axis=1)


def predict_hier(p1: np.ndarray, p2: np.ndarray, t1: float = 0.5, t2: float = 0.5) -> np.ndarray:
    pred = np.zeros(len(p1), dtype=int)
    is_th = p1 >= t1
    pred[is_th] = np.where(p2[is_th] >= t2, 2, 1)
    return pred


def fit_decoupled_oof_thresholds(y_dev: np.ndarray, p1_oof: np.ndarray, p2_oof: np.ndarray):
    """Calibra t1 en los 339 OOF y t2 estrictamente en las 169 amenazas OOF (rango conservador [0.42, 0.58])."""
    y1 = (y_dev > 0).astype(int)
    t1_best, sc1_best = 0.50, f1_score(y1, (p1_oof >= 0.50).astype(int))
    for t1 in np.linspace(0.42, 0.58, 17):
        sc = f1_score(y1, (p1_oof >= t1).astype(int))
        if sc > sc1_best + 0.005:
            sc1_best, t1_best = sc, float(t1)

    m = y_dev > 0
    y2, p2 = (y_dev[m] == 2).astype(int), p2_oof[m]
    t2_best, sc2_best = 0.50, f1_score(y2, (p2 >= 0.50).astype(int), average="macro")
    for t2 in np.linspace(0.42, 0.58, 17):
        sc = f1_score(y2, (p2 >= t2).astype(int), average="macro")
        if sc > sc2_best + 0.005:
            sc2_best, t2_best = sc, float(t2)
    return t1_best, t2_best


def run_cv(dev: dict, test: dict, use_coral: bool, device: torch.device, seeds=(42, 142, 242)):
    y_dev = dev["y"].numpy()
    so_dim, owl_dim = dev["so_full"].shape[-1], dev["owl_hd"].shape[-1]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_p1 = np.zeros(len(y_dev), dtype=np.float32)
    oof_p2 = np.zeros(len(y_dev), dtype=np.float32)
    te_p1_l, te_p2_l, te_h1_l, te_h2_l = [], [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_dev)), y_dev), 1):
        tr_t, va_t = torch.as_tensor(tr_idx), torch.as_tensor(va_idx)
        owl_tr = dev["owl_hd"][tr_t]
        mu, sd = owl_tr.mean(0, keepdim=True), owl_tr.std(0, keepdim=True).clamp(min=1e-5)

        def _pack(src, idx_t=None):
            get = lambda k: src[k] if idx_t is None else src[k][idx_t]
            return {
                "swin": norm_swin_parts(get("swin")).to(device),
                "clip": get("clip").float().to(device),
                "siglip": get("siglip").float().to(device),
                "so_full": get("so_full").float().to(device),
                "so_zoom": get("so_zoom").float().to(device),
                "owl_hd": ((get("owl_hd") - mu) / sd).clamp(-5.0, 5.0).float().to(device),
            }

        tr_all, va_all, te_all = _pack(dev, tr_t), _pack(dev, va_t), _pack(test)
        y1_tr = torch.as_tensor((y_dev[tr_idx] > 0).astype(int), device=device)
        y1_va = torch.as_tensor((y_dev[va_idx] > 0).astype(int), device=device)

        m_tr2, m_va2 = y_dev[tr_idx] > 0, y_dev[va_idx] > 0
        tr_th, va_th = _pack(dev, tr_t[m_tr2]), _pack(dev, va_t[m_va2])
        y2_tr = torch.as_tensor((y_dev[tr_idx][m_tr2] == 2).astype(int), device=device)
        y2_va = torch.as_tensor((y_dev[va_idx][m_va2] == 2).astype(int), device=device)

        fp1, fp2 = [], []
        for sb in seeds:
            sd_f = sb + fold * 19
            p1_va, _, p1_te, h1_te = train_stage(Stage1ThreatNet(so_dim), tr_all, va_all, te_all, y1_tr, y1_va, use_coral, device, sd_f, epochs=65, lam_max=0.12)
            p2_va, _, p2_te, h2_te = train_stage(Stage2WeaponSpecialistNet(so_dim, owl_dim), tr_th, va_th, te_all, y2_tr, y2_va, use_coral, device, sd_f + 7, epochs=80, lam_max=0.14)
            fp1.append(p1_va)
            p2_full = np.full(len(va_idx), 0.5, dtype=np.float32)
            p2_full[m_va2] = p2_va
            fp2.append(p2_full)
            te_p1_l.append(p1_te)
            te_p2_l.append(p2_te)
            te_h1_l.append(h1_te)
            te_h2_l.append(h2_te)

        oof_p1[va_idx] = np.mean(fp1, axis=0)
        oof_p2[va_idx] = np.mean(fp2, axis=0)

    t1, t2 = fit_decoupled_oof_thresholds(y_dev, oof_p1, oof_p2)
    oof_probs = combine_probs(oof_p1, oof_p2)
    oof_pred = predict_hier(oof_p1, oof_p2, 0.5, 0.5)
    m_oof = y_dev > 0

    p1_te, p2_te = np.mean(te_p1_l, axis=0), np.mean(te_p2_l, axis=0)
    h1_te, h2_te = np.mean(te_h1_l, axis=0), np.mean(te_h2_l, axis=0)
    h_joint = np.concatenate([
        h1_te / np.maximum(np.linalg.norm(h1_te, axis=1, keepdims=True), 1e-8),
        h2_te / np.maximum(np.linalg.norm(h2_te, axis=1, keepdims=True), 1e-8),
    ], axis=1)

    y_test = test["y"].numpy()
    p_test = combine_probs(p1_te, p2_te)
    pred_test = predict_hier(p1_te, p2_te, 0.5, 0.5)
    pred_cal = predict_hier(p1_te, p2_te, t1, t2)

    _, _, f1_cls, _ = precision_recall_fscore_support(y_test, pred_test, labels=[0, 1, 2], zero_division=0)
    _, _, f1_cal, _ = precision_recall_fscore_support(y_test, pred_cal, labels=[0, 1, 2], zero_division=0)
    m_te = y_test > 0

    return {
        "oof_acc": float(accuracy_score(y_dev, oof_pred)),
        "oof_macro_f1": float(f1_score(y_dev, oof_pred, average="macro")),
        "s1_oof_auc": float(roc_auc_score((y_dev > 0).astype(int), oof_p1)),
        "s2_oof_acc": float(accuracy_score((y_dev[m_oof] == 2).astype(int), (oof_p2[m_oof] >= 0.5).astype(int))),
        "s2_oof_auc": float(roc_auc_score((y_dev[m_oof] == 2).astype(int), oof_p2[m_oof])),
        "s2_test_auc": float(roc_auc_score((y_test[m_te] == 2).astype(int), p2_te[m_te])),
        "thresholds": [t1, t2],
        "y_true": y_test, "y_pred": pred_test, "y_prob": p_test, "h": h_joint,
        "accuracy": float(accuracy_score(y_test, pred_test)),
        "macro_f1": float(np.mean(f1_cls)),
        "per_class_f1": [float(v) for v in f1_cls],
        "macro_auc": float(roc_auc_score(label_binarize(y_test, classes=[0, 1, 2]), p_test, average="macro", multi_class="ovr")),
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
    fig.suptitle("Evaluación Jerárquica HD (SO400M + Zoom + OWLv2-HD) en Test Set (60 Videos)", fontsize=14, fontweight="bold")
    for idx, (res, nom, cmap) in enumerate([(res_b, "Baseline HD Jerárquico", "Greys"), (res_c, "CORAL HD Jerárquico", "Blues")]):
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
        ["Stage-2 V vs A (OOF Acc / Test AUC)", f"{res_b['s2_oof_acc']:.2%} / {res_b['s2_test_auc']:.3f}", f"{res_c['s2_oof_acc']:.2%} / {res_c['s2_test_auc']:.3f}", f"{res_c['s2_test_auc']-res_b['s2_test_auc']:+.3f}"],
        ["Test Accuracy (60 Videos)", f"{res_b['accuracy']:.2%}", f"{res_c['accuracy']:.2%}", f"{(res_c['accuracy']-res_b['accuracy'])*100:+.2f} pp"],
        ["Test Accuracy (CalOOF t1,t2)", f"{res_b['cal_accuracy']:.2%}", f"{res_c['cal_accuracy']:.2%}", f"{(res_c['cal_accuracy']-res_b['cal_accuracy'])*100:+.2f} pp"],
        ["Test Macro F1-Score", f"{res_b['macro_f1']:.4f}", f"{res_c['macro_f1']:.4f}", f"{res_c['macro_f1']-res_b['macro_f1']:+.4f}"],
        ["Test F1 N / V / A", f"{res_b['per_class_f1'][0]:.3f}/{res_b['per_class_f1'][1]:.3f}/{res_b['per_class_f1'][2]:.3f}", f"{res_c['per_class_f1'][0]:.3f}/{res_c['per_class_f1'][1]:.3f}/{res_c['per_class_f1'][2]:.3f}", "Video"],
        ["Silhouette Latente (Cos ↑)", f"{res_b['silhouette_cosine']:.4f}", f"{res_c['silhouette_cosine']:.4f}", f"{res_c['silhouette_cosine']-res_b['silhouette_cosine']:+.4f}"],
        ["Davies-Bouldin (↓ mejor)", f"{res_b['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']-res_b['davies_bouldin']:+.4f}"],
    ]
    tb = ax4.table(cellText=rows, colLabels=["Métrica (0% Leakage)", "Baseline HD", "CORAL HD", "Delta"],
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
    fig.suptitle("Auditoría Latente Jerárquica HD (h_s1 ⊕ h_s2): Baseline vs. CORAL", fontsize=14, fontweight="bold")
    cols, noms, mks = {0: "#16a34a", 1: "#f59e0b", 2: "#dc2626"}, {0: "Normal", 1: "Violencia", 2: "Arma"}, {0: "o", 1: "^", 2: "s"}
    for ax, xy, y, tit in [
        (axes[0, 0], tb_xy, res_b["y_true"], f"t-SNE | Baseline (Sil={res_b['silhouette_cosine']:.4f} | DBI={res_b['davies_bouldin']:.3f})"),
        (axes[0, 1], tc_xy, res_c["y_true"], f"t-SNE | CORAL (Sil={res_c['silhouette_cosine']:.4f} | DBI={res_c['davies_bouldin']:.3f})"),
        (axes[1, 0], ub_xy, res_b["y_true"], f"{red} | Baseline HD"),
        (axes[1, 1], uc_xy, res_c["y_true"], f"{red} | CORAL HD"),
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
    p_base = os.path.join(PROJECT_ROOT, "data", "tristream_features_cache.pt")
    p_hd = os.path.join(PROJECT_ROOT, "data", "stage2_hd_cache.pt")
    if not (os.path.exists(p_base) and os.path.exists(p_hd)):
        raise FileNotFoundError("Ejecuta primero scripts/extract_stage2_hd_features.py.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b1 = torch.load(p_base, map_location="cpu", weights_only=False)
    b2 = torch.load(p_hd, map_location="cpu", weights_only=False)
    assert b1["video_ids"] == b2["video_ids"], "Desalineación entre cachés de videos."

    splits = np.array(b1["splits"])
    owl_hd_52 = build_owl_hd_features(b2["owl_hd"])

    dev_m, test_m = (splits == "train") | (splits == "val"), (splits == "test")
    dev = {
        "swin": b1["swin"][dev_m], "clip": b1["clip"][dev_m], "siglip": b1["siglip"][dev_m],
        "so_full": b2["so400m_full"][dev_m], "so_zoom": b2["so400m_zoom"][dev_m],
        "owl_hd": owl_hd_52[dev_m], "y": b1["labels"][dev_m],
    }
    test = {
        "swin": b1["swin"][test_m], "clip": b1["clip"][test_m], "siglip": b1["siglip"][test_m],
        "so_full": b2["so400m_full"][test_m], "so_zoom": b2["so400m_zoom"][test_m],
        "owl_hd": owl_hd_52[test_m], "y": b1["labels"][test_m],
    }

    audit_hd_streams_oof(dev)
    res_b = run_cv(dev, test, use_coral=False, device=device)
    res_c = run_cv(dev, test, use_coral=True, device=device)

    out_dir = os.path.join(PROJECT_ROOT, "outputs")
    save_figures(res_b, res_c, out_dir)
    keys = (
        "oof_acc", "oof_macro_f1", "s1_oof_auc", "s2_oof_acc", "s2_oof_auc", "s2_test_auc",
        "thresholds", "accuracy", "cal_accuracy", "macro_f1", "cal_macro_f1", "per_class_f1",
        "cal_per_class_f1", "macro_auc", "silhouette_cosine", "davies_bouldin",
        "confusion_matrix", "cal_confusion_matrix",
    )
    with open(os.path.join(out_dir, "reporte_test_ab.json"), "w", encoding="utf-8") as f:
        json.dump({k: {m: r[m] for m in keys} for k, r in [("baseline", res_b), ("coral", res_c)]}, f, indent=2)

    print("\n" + "=" * 92)
    print(f" RESULTADOS JERÁRQUICOS HD (SO400M + ZOOM + OWLv2-HD | OOF=339 -> TEST=60 | {time.time() - t0:.1f}s) ")
    print("=" * 92)
    for nom, r in [("Baseline", res_b), ("CORAL   ", res_c)]:
        print(f"{nom} -> OOF(339): Acc {r['oof_acc']:.2%} | F1 {r['oof_macro_f1']:.4f} | S1 AUC {r['s1_oof_auc']:.4f} | S2 Acc {r['s2_oof_acc']:.2%} AUC {r['s2_oof_auc']:.4f}")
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