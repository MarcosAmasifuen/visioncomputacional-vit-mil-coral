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


def audit_new_streams_oof(dev: dict):
    """Auditoría lineal 5-Fold estrictamente sobre OOF (339 videos, 0% fuga de Test)."""
    y = dev["y"].numpy()
    sw = norm_swin_parts(dev["swin"]).mean(1).numpy()
    sf = F.normalize(dev["so_bag"][:, :, :12, :].float(), dim=-1).mean(1)
    sz = F.normalize(dev["so_bag"][:, :, 12:, :].float(), dim=-1).mean(1)
    st = F.normalize(dev["so_tiles"].float(), dim=-1)
    df = F.normalize(dev["dino_bag"][:, :, :8, :].float(), dim=-1).mean(1)
    dz = F.normalize(dev["dino_bag"][:, :, 8:, :].float(), dim=-1).mean(1)

    p = lambda t: torch.cat([t.mean(1), t.amax(1)], dim=-1).numpy()
    so_all = np.concatenate([p(sf), p(sz), p(st)], axis=1)
    dino_all = np.concatenate([p(df), p(dz)], axis=1)
    combo = np.concatenate([so_all, dino_all, sw], axis=1)

    streams = [
        ("DINOv2@518 Full", p(df)),
        ("DINOv2@518 Zoom", p(dz)),
        ("SO400M 2x2 Tiles", p(st)),
        ("SO400M (F+Z+Tiles)", so_all),
        ("Combo + DINOv2", combo),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("=" * 90)
    print(" AUDITORÍA NUEVAS SEÑALES HD v2 EN OOF (339 VIDEOS | 0% FUGA DE TEST) ")
    print(f" {'Stream':<20} | {'S1(N vs T) AUC':>14} | {'S2(V vs A) Acc':>14} | {'S2(V vs A) AUC':>14}")
    print("-" * 90)
    for name, X in streams:
        p1 = np.zeros(len(y))
        p2 = np.full(len(y), np.nan)
        for tr, va in skf.split(X, y):
            sc = StandardScaler()
            Xtr, Xva = sc.fit_transform(X[tr]), sc.transform(X[va])
            p1[va] = LogisticRegression(C=0.05, max_iter=1000).fit(Xtr, (y[tr] > 0).astype(int)).predict_proba(Xva)[:, 1]
            mt, mv = y[tr] > 0, y[va] > 0
            p2[va[mv]] = LogisticRegression(C=0.05, max_iter=1000).fit(Xtr[mt], (y[tr][mt] == 2).astype(int)).predict_proba(Xva[mv])[:, 1]
        auc1 = roc_auc_score((y > 0).astype(int), p1)
        m = y > 0
        y2 = (y[m] == 2).astype(int)
        print(f" {name:<20} | {auc1:14.4f} | {accuracy_score(y2, (p2[m] >= 0.5).astype(int))*100:13.2f}% | {roc_auc_score(y2, p2[m]):14.4f}")
    print("=" * 90)


class BinarySupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.15):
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


class GatedMILBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 64, dropout: float = 0.45, beta: float = 2.8):
        super().__init__()
        self.beta = beta
        self.inst_enc = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout))
        self.attn_v = nn.Linear(out_dim, out_dim // 2)
        self.attn_u = nn.Linear(out_dim, out_dim // 2)
        self.attn_w = nn.Linear(out_dim // 2, 1)
        self.inst_scorer = nn.Linear(out_dim, 1)
        self.mil_bias = nn.Parameter(torch.zeros(1))

    def forward(self, bag: torch.Tensor, drop_rate: float = 0.15):
        h_inst = self.inst_enc(bag)
        a_logits = self.attn_w(torch.tanh(self.attn_v(h_inst)) * torch.sigmoid(self.attn_u(h_inst))).squeeze(-1)
        s_inst = self.inst_scorer(h_inst).squeeze(-1)
        if self.training and drop_rate > 0.0:
            keep = torch.rand_like(a_logits) > drop_rate
            keep[:, 0] = True
            a_logits = a_logits.masked_fill(~keep, -1e4)
            s_masked = s_inst.masked_fill(~keep, -1e4)
        else:
            s_masked = s_inst

        w_attn = torch.softmax(a_logits, dim=1).unsqueeze(-1)
        w_peak = torch.softmax(s_masked * self.beta, dim=1).unsqueeze(-1)
        h_bag = torch.cat([(h_inst * w_attn).sum(dim=1), (h_inst * w_peak).sum(dim=1)], dim=-1)
        mil_logit = (torch.logsumexp(s_masked * self.beta, dim=1) - math.log(bag.size(1))) / self.beta + self.mil_bias
        return h_bag, mil_logit


class Stage1MILDinoThreatNet(nn.Module):
    """Etapa 1 MIL pura (Normal vs Amenaza): Swin3D + SO400M-20 + DINOv2@518-16 + CLIP-16."""

    def __init__(self, so_dim: int, dino_dim: int, embed_dim: int = 128, dropout: float = 0.45):
        super().__init__()
        self.register_buffer("so_flag", torch.cat([torch.zeros(12), torch.ones(8)]).view(1, 20, 1))
        self.register_buffer("dino_flag", torch.cat([torch.zeros(8), torch.ones(8)]).view(1, 16, 1))

        self.swin_enc = nn.Sequential(nn.Linear(2048, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.so_mil = GatedMILBlock(so_dim + 1, out_dim=56, dropout=dropout, beta=2.0)
        self.dino_mil = GatedMILBlock(dino_dim + 1, out_dim=56, dropout=dropout, beta=2.0)
        self.clip_mil = GatedMILBlock(768, out_dim=40, dropout=dropout, beta=2.0)

        self.fuse = nn.Sequential(
            nn.Linear(64 + 112 + 112 + 80, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 1))
        self.mil_mix = nn.Parameter(torch.tensor(0.0))

    def forward(self, d, view_idx, return_features: bool = False):
        bi = torch.arange(view_idx.numel(), device=view_idx.device)
        sw = d["swin"][bi, view_idx]
        so = F.normalize(d["so_bag"][bi, view_idx], dim=-1)
        dn = F.normalize(d["dino_bag"][bi, view_idx], dim=-1)
        cl = F.normalize(d["clip"][bi, view_idx], dim=-1)
        if self.training:
            sw = sw + 0.03 * torch.randn_like(sw)
            so = so + 0.03 * torch.randn_like(so)
            dn = dn + 0.03 * torch.randn_like(dn)
            cl = cl + 0.03 * torch.randn_like(cl)

        B = sw.size(0)
        h_so, l_so = self.so_mil(torch.cat([so, self.so_flag.expand(B, -1, -1)], dim=-1), drop_rate=0.12)
        h_dn, l_dn = self.dino_mil(torch.cat([dn, self.dino_flag.expand(B, -1, -1)], dim=-1), drop_rate=0.12)
        h_cl, _ = self.clip_mil(cl, drop_rate=0.12)

        h = self.fuse(torch.cat([self.swin_enc(sw), h_so, h_dn, h_cl], dim=-1))
        w = torch.sigmoid(self.mil_mix) * 0.30
        logit = (1.0 - w) * self.head(h).squeeze(-1) + w * (0.55 * l_so + 0.45 * l_dn)
        if return_features:
            return logit, F.normalize(h + 0.5 * self.proj_head(h), p=2, dim=-1), h
        return logit


class Stage2MIL44DinoWeaponNet(nn.Module):
    """
    Etapa 2 Especialista MIL Pura (sin Channel-Max ni OWLv2):
    - MIL-44 SO400M (12 full + 8 zoom + 24 cuadrantes HD 2x2) con indicador de vista [full, zoom, tile].
    - MIL-16 DINOv2@518 (8 full + 8 zoom -> geometría fina de objetos/armas).
    - Swin3D-B (contexto cinemático 3D).
    """

    def __init__(self, so_dim: int, dino_dim: int, embed_dim: int = 128, dropout: float = 0.50):
        super().__init__()
        so_flags = torch.zeros(44, 3)
        so_flags[:12, 0] = 1.0
        so_flags[12:20, 1] = 1.0
        so_flags[20:, 2] = 1.0
        self.register_buffer("so_flags44", so_flags.unsqueeze(0))
        self.register_buffer("dino_flag16", torch.cat([torch.zeros(8), torch.ones(8)]).view(1, 16, 1))

        self.so_mil = GatedMILBlock(so_dim + 3, out_dim=72, dropout=dropout, beta=3.2)
        self.dino_mil = GatedMILBlock(dino_dim + 1, out_dim=64, dropout=dropout, beta=2.6)
        self.swin_enc = nn.Sequential(nn.Linear(2048, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout))

        self.fuse = nn.Sequential(
            nn.Linear(144 + 128 + 48, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 1))
        self.mil_mix = nn.Parameter(torch.tensor(0.0))

    def forward(self, d, view_idx, return_features: bool = False):
        bi = torch.arange(view_idx.numel(), device=view_idx.device)
        so_20 = F.normalize(d["so_bag"][bi, view_idx], dim=-1)
        so_24 = F.normalize(d["so_tiles"], dim=-1)
        so_44 = torch.cat([so_20, so_24], dim=1)
        dn_16 = F.normalize(d["dino_bag"][bi, view_idx], dim=-1)
        sw = d["swin"][bi, view_idx]

        if self.training:
            so_44 = so_44 + 0.04 * torch.randn_like(so_44)
            dn_16 = dn_16 + 0.04 * torch.randn_like(dn_16)
            sw = sw + 0.04 * torch.randn_like(sw)

        B = sw.size(0)
        h_so, l_so = self.so_mil(torch.cat([so_44, self.so_flags44.expand(B, -1, -1)], dim=-1), drop_rate=0.20)
        h_dn, l_dn = self.dino_mil(torch.cat([dn_16, self.dino_flag16.expand(B, -1, -1)], dim=-1), drop_rate=0.18)
        h_sw = self.swin_enc(sw)

        if self.training:
            h_dn = h_dn * (torch.rand(B, 1, device=sw.device) > 0.12).float()
            h_sw = h_sw * (torch.rand(B, 1, device=sw.device) > 0.20).float()

        h = self.fuse(torch.cat([h_so, h_dn, h_sw], dim=-1))
        w = torch.sigmoid(self.mil_mix) * 0.40
        logit = (1.0 - w) * self.head(h).squeeze(-1) + w * (0.60 * l_so + 0.40 * l_dn)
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
    mean_logit = 0.5 * (l0 + l1)
    mean_prob = 0.5 * (torch.sigmoid(l0) + torch.sigmoid(l1))
    h = F.normalize(0.5 * (h0 + h1), p=2, dim=-1)
    return mean_prob.cpu().numpy(), mean_logit.cpu().numpy(), h.cpu().numpy(), mean_logit


def train_stage(model, tr, va, te, y_tr, y_va, use_coral: bool, device, seed: int, epochs: int, lam_max: float):
    set_seed(seed)
    model = model.to(device)
    ema = LightEMA(model, decay=0.94)
    con_fn = BinarySupConLoss(temperature=0.15)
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
        y_soft = y_tr.float() * 0.92 + 0.04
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

        p_va, _, _, l_va_t = predict_stage_tta(model, va, device)
        bce_raw = float(F.binary_cross_entropy_with_logits(l_va_t, y_va.float()).item())
        sc_raw = (round(float(roc_auc_score(y_va_np, p_va)), 3), -bce_raw)
        chosen_sc, chosen_sd = sc_raw, None

        if ep >= 15:
            ema_sd = ema.export(model)
            raw_sd = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_sd)
            p_e, _, _, l_e_t = predict_stage_tta(model, va, device)
            bce_ema = float(F.binary_cross_entropy_with_logits(l_e_t, y_va.float()).item())
            sc_ema = (round(float(roc_auc_score(y_va_np, p_e)), 3), -bce_ema)
            model.load_state_dict(raw_sd)
            if sc_ema > sc_raw:
                chosen_sc, chosen_sd = sc_ema, ema_sd

        if chosen_sc > best_sc:
            best_sc = chosen_sc
            best_sd = chosen_sd if chosen_sd is not None else copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    p_va, l_va, h_va, _ = predict_stage_tta(model, va, device)
    p_te, l_te, h_te, _ = predict_stage_tta(model, te, device)
    return p_va, l_va, h_va, p_te, l_te, h_te


def combine_probs(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    return np.stack([1.0 - p1, p1 * (1.0 - p2), p1 * p2], axis=1)


def predict_hier(p1: np.ndarray, p2: np.ndarray, t1: float = 0.5, t2: float = 0.5) -> np.ndarray:
    pred = np.zeros(len(p1), dtype=int)
    is_th = p1 >= t1
    pred[is_th] = np.where(p2[is_th] >= t2, 2, 1)
    return pred


def fit_platt_oof(y_dev, l1_oof, l2_oof, l1_te, l2_te):
    y1 = (y_dev > 0).astype(int)
    m1 = LogisticRegression(C=10.0).fit(l1_oof.reshape(-1, 1), y1)
    p1_oof = m1.predict_proba(l1_oof.reshape(-1, 1))[:, 1]
    p1_te = m1.predict_proba(l1_te.reshape(-1, 1))[:, 1]

    m = y_dev > 0
    y2 = (y_dev[m] == 2).astype(int)
    m2 = LogisticRegression(C=10.0).fit(l2_oof[m].reshape(-1, 1), y2)
    p2_oof = m2.predict_proba(l2_oof.reshape(-1, 1))[:, 1]
    p2_te = m2.predict_proba(l2_te.reshape(-1, 1))[:, 1]
    return p1_oof, p2_oof, p1_te, p2_te


def build_linear_matrix(src: dict, include_clip: bool = False) -> np.ndarray:
    sw = norm_swin_parts(src["swin"]).mean(1).numpy()
    sf = F.normalize(src["so_bag"][:, :, :12, :].float(), dim=-1).mean(1)
    sz = F.normalize(src["so_bag"][:, :, 12:, :].float(), dim=-1).mean(1)
    st = F.normalize(src["so_tiles"].float(), dim=-1)
    df = F.normalize(src["dino_bag"][:, :, :8, :].float(), dim=-1).mean(1)
    dz = F.normalize(src["dino_bag"][:, :, 8:, :].float(), dim=-1).mean(1)
    p = lambda t: torch.cat([t.mean(1), t.amax(1)], dim=-1).numpy()
    parts = [sw, p(sf), p(sz), p(st), p(df), p(dz)]
    if include_clip:
        cl = F.normalize(src["clip"].float(), dim=-1).mean(1)
        parts.append(p(cl))
    return np.concatenate(parts, axis=1)


def fit_fold_linear_anchors(dev: dict, test: dict, n_splits: int = 5):
    y_dev = dev["y"].numpy()
    X1_dev, X1_te = build_linear_matrix(dev, include_clip=True), build_linear_matrix(test, include_clip=True)
    X2_dev, X2_te = build_linear_matrix(dev, include_clip=False), build_linear_matrix(test, include_clip=False)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_l1, oof_l2 = np.zeros(len(y_dev)), np.zeros(len(y_dev))
    te_l1_list, te_l2_list = [], []
    for tr_idx, va_idx in skf.split(np.zeros(len(y_dev)), y_dev):
        sc1 = StandardScaler().fit(X1_dev[tr_idx])
        c1 = LogisticRegression(C=0.05, max_iter=1000).fit(sc1.transform(X1_dev[tr_idx]), (y_dev[tr_idx] > 0).astype(int))
        oof_l1[va_idx] = c1.decision_function(sc1.transform(X1_dev[va_idx]))
        te_l1_list.append(c1.decision_function(sc1.transform(X1_te)))

        mt, mv = y_dev[tr_idx] > 0, y_dev[va_idx] > 0
        sc2 = StandardScaler().fit(X2_dev[tr_idx][mt])
        c2 = LogisticRegression(C=0.05, max_iter=1000).fit(sc2.transform(X2_dev[tr_idx][mt]), (y_dev[tr_idx][mt] == 2).astype(int))
        oof_l2[va_idx[mv]] = c2.decision_function(sc2.transform(X2_dev[va_idx][mv]))
        te_l2_list.append(c2.decision_function(sc2.transform(X2_te)))
    return oof_l1, oof_l2, np.mean(te_l1_list, axis=0), np.mean(te_l2_list, axis=0)


def eval_oof_stacked(y_dev, y_test, r_coral, lin_oof_l1, lin_oof_l2, lin_te_l1, lin_te_l2):
    y1 = (y_dev > 0).astype(int)
    s1 = StandardScaler().fit(np.column_stack([r_coral["oof_l1"], lin_oof_l1]))
    m1 = LogisticRegression(C=1.0).fit(s1.transform(np.column_stack([r_coral["oof_l1"], lin_oof_l1])), y1)
    p1_oof = m1.predict_proba(s1.transform(np.column_stack([r_coral["oof_l1"], lin_oof_l1])))[:, 1]
    p1_te = m1.predict_proba(s1.transform(np.column_stack([r_coral["te_l1"], lin_te_l1])))[:, 1]

    m = y_dev > 0
    y2 = (y_dev[m] == 2).astype(int)
    s2 = StandardScaler().fit(np.column_stack([r_coral["oof_l2"][m], lin_oof_l2[m]]))
    m2 = LogisticRegression(C=1.0).fit(s2.transform(np.column_stack([r_coral["oof_l2"][m], lin_oof_l2[m]])), y2)
    p2_oof = np.full(len(y_dev), 0.5)
    p2_oof[m] = m2.predict_proba(s2.transform(np.column_stack([r_coral["oof_l2"][m], lin_oof_l2[m]])))[:, 1]
    p2_te = m2.predict_proba(s2.transform(np.column_stack([r_coral["te_l2"], lin_te_l2])))[:, 1]

    oof_pred = predict_hier(p1_oof, p2_oof, 0.5, 0.5)
    te_pred = predict_hier(p1_te, p2_te, 0.5, 0.5)
    p_te = combine_probs(p1_te, p2_te)
    _, _, f1_c, _ = precision_recall_fscore_support(y_test, te_pred, labels=[0, 1, 2], zero_division=0)
    m_te = y_test > 0
    return {
        "oof_acc": float(accuracy_score(y_dev, oof_pred)),
        "oof_macro_f1": float(f1_score(y_dev, oof_pred, average="macro")),
        "s2_oof_auc": float(roc_auc_score(y2, p2_oof[m])),
        "accuracy": float(accuracy_score(y_test, te_pred)),
        "macro_f1": float(np.mean(f1_c)),
        "per_class_f1": [float(v) for v in f1_c],
        "macro_auc": float(roc_auc_score(label_binarize(y_test, classes=[0, 1, 2]), p_te, average="macro", multi_class="ovr")),
        "s2_test_auc": float(roc_auc_score((y_test[m_te] == 2).astype(int), p2_te[m_te])),
        "confusion_matrix": confusion_matrix(y_test, te_pred).tolist(),
        "s2_weights": [round(float(w), 3) for w in m2.coef_[0]],
    }


def run_cv(dev: dict, test: dict, use_coral: bool, device: torch.device, seeds=(42, 142, 242)):
    y_dev = dev["y"].numpy()
    so_dim, dino_dim = dev["so_bag"].shape[-1], dev["dino_bag"].shape[-1]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_l1, oof_l2 = np.zeros(len(y_dev), dtype=np.float32), np.zeros(len(y_dev), dtype=np.float32)
    te_l1_l, te_l2_l, te_h1_l, te_h2_l = [], [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_dev)), y_dev), 1):
        tr_t, va_t = torch.as_tensor(tr_idx), torch.as_tensor(va_idx)

        def _pack(src, idx_t=None):
            get = lambda k: src[k] if idx_t is None else src[k][idx_t]
            return {
                "swin": norm_swin_parts(get("swin")).to(device),
                "clip": get("clip").float().to(device),
                "so_bag": get("so_bag").float().to(device),
                "so_tiles": get("so_tiles").float().to(device),
                "dino_bag": get("dino_bag").float().to(device),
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
            _, l1_va, _, _, l1_te, h1_te = train_stage(
                Stage1MILDinoThreatNet(so_dim, dino_dim), tr_all, va_all, te_all, y1_tr, y1_va,
                use_coral, device, sd_f, epochs=65, lam_max=0.14,
            )
            _, l2_va, _, _, l2_te, h2_te = train_stage(
                Stage2MIL44DinoWeaponNet(so_dim, dino_dim), tr_th, va_th, te_all, y2_tr, y2_va,
                use_coral, device, sd_f + 7, epochs=80, lam_max=0.18,
            )
            fl1.append(l1_va)
            l2_full = np.zeros(len(va_idx), dtype=np.float32)
            l2_full[m_va2] = l2_va
            fl2.append(l2_full)
            te_l1_l.append(l1_te)
            te_l2_l.append(l2_te)
            te_h1_l.append(h1_te)
            te_h2_l.append(h2_te)

        oof_l1[va_idx] = np.mean(fl1, axis=0)
        oof_l2[va_idx] = np.mean(fl2, axis=0)

    l1_te, l2_te = np.mean(te_l1_l, axis=0), np.mean(te_l2_l, axis=0)
    p1_oof, p2_oof, p1_te, p2_te = fit_platt_oof(y_dev, oof_l1, oof_l2, l1_te, l2_te)

    m_oof = y_dev > 0
    oof_pred = predict_hier(p1_oof, p2_oof, 0.5, 0.5)

    h1_te, h2_te = np.mean(te_h1_l, axis=0), np.mean(te_h2_l, axis=0)
    h1_n = h1_te / np.maximum(np.linalg.norm(h1_te, axis=1, keepdims=True), 1e-8)
    h2_n = h2_te / np.maximum(np.linalg.norm(h2_te, axis=1, keepdims=True), 1e-8)
    h_joint = np.concatenate([h1_n, h2_n], axis=1)

    y_test = test["y"].numpy()
    m_te = y_test > 0
    p_test = combine_probs(p1_te, p2_te)
    pred_test = predict_hier(p1_te, p2_te, 0.5, 0.5)
    _, _, f1_cls, _ = precision_recall_fscore_support(y_test, pred_test, labels=[0, 1, 2], zero_division=0)

    return {
        "oof_l1": oof_l1, "oof_l2": oof_l2, "te_l1": l1_te, "te_l2": l2_te,
        "oof_acc": float(accuracy_score(y_dev, oof_pred)),
        "oof_macro_f1": float(f1_score(y_dev, oof_pred, average="macro")),
        "oof_cm": confusion_matrix(y_dev, oof_pred).tolist(),
        "s1_oof_auc": float(roc_auc_score((y_dev > 0).astype(int), p1_oof)),
        "s2_oof_acc": float(accuracy_score((y_dev[m_oof] == 2).astype(int), (p2_oof[m_oof] >= 0.5).astype(int))),
        "s2_oof_auc": float(roc_auc_score((y_dev[m_oof] == 2).astype(int), p2_oof[m_oof])),
        "s2_test_auc": float(roc_auc_score((y_test[m_te] == 2).astype(int), p2_te[m_te])),
        "y_true": y_test, "y_pred": pred_test, "y_prob": p_test, "h": h_joint,
        "accuracy": float(accuracy_score(y_test, pred_test)),
        "macro_f1": float(np.mean(f1_cls)),
        "per_class_f1": [float(v) for v in f1_cls],
        "confusion_matrix": confusion_matrix(y_test, pred_test).tolist(),
        "macro_auc": float(roc_auc_score(label_binarize(y_test, classes=[0, 1, 2]), p_test, average="macro", multi_class="ovr")),
        "silhouette_cosine": float(silhouette_score(h_joint, y_test, metric="cosine")),
        "silhouette_s2_cosine": float(silhouette_score(h2_n[m_te], y_test[m_te], metric="cosine")),
        "davies_bouldin": float(davies_bouldin_score(h_joint, y_test)),
    }


def save_figures(res_b: dict, res_c: dict, out_dir: str, seed: int = 42):
    os.makedirs(out_dir, exist_ok=True)
    etq = ["NORMAL", "VIOLENCIA", "ARMA"]
    fig = plt.figure(figsize=(13.5, 9.2), dpi=300, facecolor="white", constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 0.95])
    fig.suptitle("Evaluación Jerárquica MIL-44 + DINOv2@518 — Test Set Inédito (60 Videos)", fontsize=14, fontweight="bold")
    for idx, (res, nom, cmap) in enumerate([(res_b, "Baseline MIL-44 + DINOv2", "Greys"), (res_c, "CORAL MIL-44 + DINOv2", "Blues")]):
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
        ["Stage-2 V vs A (OOF / Test AUC)", f"{res_b['s2_oof_auc']:.3f} / {res_b['s2_test_auc']:.3f}", f"{res_c['s2_oof_auc']:.3f} / {res_c['s2_test_auc']:.3f}", f"{res_c['s2_test_auc']-res_b['s2_test_auc']:+.3f}"],
        ["Test Accuracy (60 Videos)", f"{res_b['accuracy']:.2%}", f"{res_c['accuracy']:.2%}", f"{(res_c['accuracy']-res_b['accuracy'])*100:+.2f} pp"],
        ["Test Macro F1-Score", f"{res_b['macro_f1']:.4f}", f"{res_c['macro_f1']:.4f}", f"{res_c['macro_f1']-res_b['macro_f1']:+.4f}"],
        ["Test F1 N / V / A", f"{res_b['per_class_f1'][0]:.3f}/{res_b['per_class_f1'][1]:.3f}/{res_b['per_class_f1'][2]:.3f}", f"{res_c['per_class_f1'][0]:.3f}/{res_c['per_class_f1'][1]:.3f}/{res_c['per_class_f1'][2]:.3f}", "Video"],
        ["Test Macro ROC-AUC", f"{res_b['macro_auc']:.4f}", f"{res_c['macro_auc']:.4f}", f"{res_c['macro_auc']-res_b['macro_auc']:+.4f}"],
        ["Silhouette Global / S2 (Cos ↑)", f"{res_b['silhouette_cosine']:.3f} / {res_b['silhouette_s2_cosine']:.3f}", f"{res_c['silhouette_cosine']:.3f} / {res_c['silhouette_s2_cosine']:.3f}", f"{res_c['silhouette_cosine']-res_b['silhouette_cosine']:+.3f}"],
        ["Davies-Bouldin (↓ mejor)", f"{res_b['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']-res_b['davies_bouldin']:+.4f}"],
    ]
    tb = ax4.table(cellText=rows, colLabels=["Métrica (0% Leakage)", "Baseline MIL-44", "CORAL MIL-44", "Delta"],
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
    fig.suptitle("Auditoría Latente MIL-44 + DINOv2@518: Baseline vs. CORAL", fontsize=14, fontweight="bold")
    cols, noms, mks = {0: "#16a34a", 1: "#f59e0b", 2: "#dc2626"}, {0: "Normal", 1: "Violencia", 2: "Arma"}, {0: "o", 1: "^", 2: "s"}
    for ax, xy, y, tit in [
        (axes[0, 0], tb_xy, res_b["y_true"], f"t-SNE | Baseline (Sil={res_b['silhouette_cosine']:.4f} | S2={res_b['silhouette_s2_cosine']:.3f})"),
        (axes[0, 1], tc_xy, res_c["y_true"], f"t-SNE | CORAL (Sil={res_c['silhouette_cosine']:.4f} | S2={res_c['silhouette_s2_cosine']:.3f})"),
        (axes[1, 0], ub_xy, res_b["y_true"], f"{red} | Baseline MIL-44"),
        (axes[1, 1], uc_xy, res_c["y_true"], f"{red} | CORAL MIL-44"),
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
    p1 = os.path.join(PROJECT_ROOT, "data", "tristream_features_cache.pt")
    p2 = os.path.join(PROJECT_ROOT, "data", "stage2_hd_cache.pt")
    p3 = os.path.join(PROJECT_ROOT, "data", "stage2_hd_v2_cache.pt")
    if not (os.path.exists(p1) and os.path.exists(p2) and os.path.exists(p3)):
        raise FileNotFoundError("Ejecuta primero scripts/extract_hd_tiling_dinov2.py.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b1 = torch.load(p1, map_location="cpu", weights_only=False)
    b2 = torch.load(p2, map_location="cpu", weights_only=False)
    b3 = torch.load(p3, map_location="cpu", weights_only=False)
    assert b1["video_ids"] == b2["video_ids"] == b3["video_ids"], "Desalineación entre cachés."

    splits = np.array(b1["splits"])
    so_bag20 = torch.cat([b2["so400m_full"], b2["so400m_zoom"]], dim=2)
    dino_bag16 = torch.cat([b3["dino_full"], b3["dino_zoom"]], dim=2)

    dev_m, test_m = (splits == "train") | (splits == "val"), (splits == "test")
    dev = {
        "swin": b1["swin"][dev_m], "clip": b1["clip"][dev_m],
        "so_bag": so_bag20[dev_m], "so_tiles": b3["so400m_tiles"][dev_m],
        "dino_bag": dino_bag16[dev_m], "y": b1["labels"][dev_m],
    }
    test = {
        "swin": b1["swin"][test_m], "clip": b1["clip"][test_m],
        "so_bag": so_bag20[test_m], "so_tiles": b3["so400m_tiles"][test_m],
        "dino_bag": dino_bag16[test_m], "y": b1["labels"][test_m],
    }

    audit_new_streams_oof(dev)
    res_b = run_cv(dev, test, use_coral=False, device=device)
    res_c = run_cv(dev, test, use_coral=True, device=device)

    lin_oof_l1, lin_oof_l2, lin_te_l1, lin_te_l2 = fit_fold_linear_anchors(dev, test)
    res_stack = eval_oof_stacked(dev["y"].numpy(), test["y"].numpy(), res_c, lin_oof_l1, lin_oof_l2, lin_te_l1, lin_te_l2)

    out_dir = os.path.join(PROJECT_ROOT, "outputs")
    save_figures(res_b, res_c, out_dir)
    keys = (
        "oof_acc", "oof_macro_f1", "oof_cm", "s1_oof_auc", "s2_oof_acc", "s2_oof_auc", "s2_test_auc",
        "accuracy", "macro_f1", "per_class_f1", "confusion_matrix", "macro_auc",
        "silhouette_cosine", "silhouette_s2_cosine", "davies_bouldin",
    )
    report = {k: {m: r[m] for m in keys} for k, r in [("baseline", res_b), ("coral", res_c)]}
    report["coral_oof_stacked_anchor"] = res_stack
    with open(os.path.join(out_dir, "reporte_test_ab.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 94)
    print(f" RESULTADOS MIL-44 + DINOv2@518 (OOF=339 -> TEST=60 | {time.time() - t0:.1f}s) ")
    print("=" * 94)
    for nom, r in [("Baseline", res_b), ("CORAL   ", res_c)]:
        print(f"{nom} -> OOF(339): Acc {r['oof_acc']:.2%} | F1 {r['oof_macro_f1']:.4f} | S1 AUC {r['s1_oof_auc']:.4f} | S2 Acc {r['s2_oof_acc']:.2%} AUC {r['s2_oof_auc']:.4f}")
        print(f"           CM OOF [N,V,A]: {r['oof_cm']}")
        print(f"           TEST(60): Acc {r['accuracy']:.2%} | F1 {r['macro_f1']:.4f} | AUC {r['macro_auc']:.4f} | S2 AUC {r['s2_test_auc']:.4f}")
        print(f"           F1 Video: Normal={r['per_class_f1'][0]:.4f} | Violence={r['per_class_f1'][1]:.4f} | Weaponized={r['per_class_f1'][2]:.4f}")
        print(f"           CM Test [N,V,A]: {r['confusion_matrix']}")
        print(f"           Latente : Sil_Global={r['silhouette_cosine']:.4f} | Sil_S2(V/A)={r['silhouette_s2_cosine']:.4f} | DBI={r['davies_bouldin']:.4f}")
        print("-" * 94)
    print(f"Delta OOF Acc   : {(res_c['oof_acc'] - res_b['oof_acc'])*100:+.2f} pp | Delta OOF F1 : {res_c['oof_macro_f1'] - res_b['oof_macro_f1']:+.4f}")
    print(f"Delta Test Acc  : {(res_c['accuracy'] - res_b['accuracy'])*100:+.2f} pp | Delta Test F1: {res_c['macro_f1'] - res_b['macro_f1']:+.4f}")
    print(f"Delta Silhouette: Global {res_c['silhouette_cosine'] - res_b['silhouette_cosine']:+.4f} | S2(V/A) {res_c['silhouette_s2_cosine'] - res_b['silhouette_s2_cosine']:+.4f}")
    print("=" * 94)
    print(f"[DIAGNÓSTICO OOF-STACKED (CORAL MIL-44 + Ancla L2 | w_S2={res_stack['s2_weights']})]")
    print(f"   OOF(339): Acc {res_stack['oof_acc']:.2%} | F1 {res_stack['oof_macro_f1']:.4f} | S2 AUC {res_stack['s2_oof_auc']:.4f}")
    print(f"   TEST(60): Acc {res_stack['accuracy']:.2%} | F1 {res_stack['macro_f1']:.4f} | AUC {res_stack['macro_auc']:.4f} | S2 AUC {res_stack['s2_test_auc']:.4f}")
    print(f"   F1 Video: Normal={res_stack['per_class_f1'][0]:.4f} | Violence={res_stack['per_class_f1'][1]:.4f} | Weaponized={res_stack['per_class_f1'][2]:.4f}")
    print(f"   CM Test : {res_stack['confusion_matrix']}")
    print("[OK] Figuras y reporte_test_ab.json actualizados en outputs/")


if __name__ == "__main__":
    main()