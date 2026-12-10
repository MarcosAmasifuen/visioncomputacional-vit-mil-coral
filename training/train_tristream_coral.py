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


def build_owl_summary(owl_seq: torch.Tensor) -> torch.Tensor:
    """Resume evidencia de armas [N, 8, 24] por video (0% estadísticas entre videos)."""
    x = owl_seq.float()
    top1 = x[:, :, :12]
    w_top1 = top1[:, :, :8]   # 8 consultas de armas
    f_top1 = top1[:, :, 8:10] # 2 consultas de pelea

    f_max = x.amax(dim=1)
    f_top2 = x.topk(k=2, dim=1).values.mean(dim=1)
    f_mean = x.mean(dim=1)
    f_std = x.std(dim=1)

    w_per_frame = w_top1.amax(dim=-1)  # [N, 8]
    f_per_frame = f_top1.amax(dim=-1)  # [N, 8]
    extra = torch.stack([
        w_per_frame.amax(dim=1),
        w_per_frame.topk(k=2, dim=1).values.mean(dim=1),
        w_per_frame.mean(dim=1),
        (w_per_frame > 0.12).float().mean(dim=1),
        (w_per_frame > 0.20).float().mean(dim=1),
        (w_per_frame > 0.30).float().mean(dim=1),
        f_per_frame.amax(dim=1),
        f_per_frame.mean(dim=1),
        w_per_frame.amax(dim=1) - f_per_frame.amax(dim=1),
    ], dim=-1)
    return torch.cat([f_max, f_top2, f_mean, f_std, extra], dim=-1)  # [N, 105]


class HardNegSupConLoss(nn.Module):
    """Supervised Contrastive Loss Full-Batch (sin cola obsoleta) con repulsión 2.5x en Violence <-> Weaponized."""

    def __init__(self, temperature: float = 0.12, hard_neg_weight: float = 2.5):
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


class TriStreamCORALNet(nn.Module):
    """Fusión Trimodal (Swin3D + CLIP + SigLIP-2 + OWLv2 Armas) con Residual CORAL (~0.7M params)."""

    def __init__(self, owl_dim: int = 105, embed_dim: int = 256, num_classes: int = 3, dropout: float = 0.45):
        super().__init__()
        self.embed_dim = embed_dim
        self.swin_enc = nn.Sequential(nn.Linear(2048, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))

        self.clip_attn = nn.Sequential(nn.Linear(768, 96), nn.Tanh(), nn.Linear(96, 1))
        self.clip_enc = nn.Sequential(nn.Linear(1536, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))

        self.sig_attn = nn.Sequential(nn.Linear(768, 96), nn.Tanh(), nn.Linear(96, 1))
        self.sig_enc = nn.Sequential(nn.Linear(1536, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))

        self.owl_enc = nn.Sequential(
            nn.Linear(owl_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(128, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.25),
        )

        self.stream_gate = nn.Sequential(nn.Linear(192 * 4, 4), nn.Softmax(dim=-1))
        self.fuse_proj = nn.Sequential(
            nn.Linear(192 * 5, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.30),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, num_classes))

    def _pool_seq(self, seq: torch.Tensor, attn_net: nn.Module) -> torch.Tensor:
        w = torch.softmax(attn_net(seq), dim=1)
        return torch.cat([(seq * w).sum(dim=1), seq.amax(dim=1)], dim=-1)

    def forward(self, swin, clip_seq, sig_seq, owl_vec, return_features: bool = False):
        h_s = self.swin_enc(F.normalize(swin, dim=-1))
        h_c = self.clip_enc(self._pool_seq(F.normalize(clip_seq, dim=-1), self.clip_attn))
        h_g = self.sig_enc(self._pool_seq(F.normalize(sig_seq, dim=-1), self.sig_attn))
        h_w = self.owl_enc(owl_vec)

        if self.training:
            # Modality dropout suave sobre ramas visuales para evitar dependencia de un solo stream
            for h_ref_name, h_val in [("s", h_s), ("c", h_c), ("g", h_g)]:
                mask = (torch.rand(h_val.size(0), 1, device=h_val.device) > 0.12).float()
                if h_ref_name == "s":
                    h_s = h_s * mask
                elif h_ref_name == "c":
                    h_c = h_c * mask
                else:
                    h_g = h_g * mask

        cat4 = torch.cat([h_s, h_c, h_g, h_w], dim=-1)
        gates = self.stream_gate(cat4)
        weighted = (
            gates[:, 0:1] * h_s + gates[:, 1:2] * h_c
            + gates[:, 2:3] * h_g + gates[:, 3:4] * h_w
        )
        h = self.fuse_proj(torch.cat([cat4, weighted], dim=-1))
        logits = self.classifier(h)
        if return_features:
            z = F.normalize(h + 0.5 * self.projection_head(h), p=2, dim=-1)
            return logits, z, h
        return logits


@torch.no_grad()
def predict_tta(model, swin, clip_s, sig_s, owl_v):
    model.eval()
    l0, _, h0 = model(swin[:, 0], clip_s[:, 0], sig_s[:, 0], owl_v, return_features=True)
    l1, _, h1 = model(swin[:, 1], clip_s[:, 1], sig_s[:, 1], owl_v, return_features=True)
    probs = 0.5 * (torch.softmax(l0, dim=1) + torch.softmax(l1, dim=1))
    h = 0.5 * (h0 + h1)
    return probs.cpu().numpy(), h.cpu().numpy(), 0.5 * (l0 + l1)


def fit_val_calibration(y_val, p_val):
    best_w = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    base_p = np.argmax(p_val, axis=1)
    best_sc = (f1_score(y_val, base_p, average="macro", zero_division=0), accuracy_score(y_val, base_p))
    for w_v in np.linspace(0.65, 1.45, 17):
        for w_w in np.linspace(0.65, 1.45, 17):
            w = np.array([1.0, w_v, w_w], dtype=np.float32)
            pred = np.argmax(p_val * w, axis=1)
            sc = (f1_score(y_val, pred, average="macro", zero_division=0), accuracy_score(y_val, pred))
            if sc[0] > best_sc[0] + 0.01 or (abs(sc[0] - best_sc[0]) <= 1e-6 and sc[1] > best_sc[1] + 0.015):
                best_sc, best_w = sc, w
    return best_w


def train_and_eval(data: dict, use_coral: bool, device: torch.device, seed: int = 42, epochs: int = 50):
    set_seed(seed)
    tr, va, te = data["train"], data["val"], data["test"]
    model = TriStreamCORALNet(owl_dim=tr["owl"].shape[1]).to(device)
    ce_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    con_fn = HardNegSupConLoss(temperature=0.12, hard_neg_weight=2.5)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.05)

    n_tr = tr["y"].shape[0]
    batch_size = 70
    best_state, best_score, best_ep = None, (-1.0, -1.0, float("inf")), 0
    hist = {"epochs": [], "train_ce_loss": [], "train_supcon_loss": [], "val_vid_macro_f1": [], "val_vid_acc": []}

    for ep in range(1, epochs + 1):
        model.train()
        lr_scale = (ep / 5.0) if ep <= 5 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 5) / (epochs - 5))))
        for pg in opt.param_groups:
            pg["lr"] = 8e-4 * lr_scale

        perm = torch.randperm(n_tr, device=device)
        lam = 0.0 if (not use_coral or ep <= 3) else (0.30 * min(1.0, (ep - 3) / 5.0))
        sum_ce, sum_con, tot = 0.0, 0.0, 0

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            y = tr["y"][idx]
            view = torch.randint(0, 2, (idx.numel(),), device=device)
            b_idx = torch.arange(idx.numel(), device=device)

            s_x = tr["swin"][idx][b_idx, view] + 0.025 * torch.randn(idx.numel(), 2048, device=device)
            c_x = tr["clip"][idx][b_idx, view] + 0.025 * torch.randn(idx.numel(), 16, 768, device=device)
            g_x = tr["siglip"][idx][b_idx, view] + 0.025 * torch.randn(idx.numel(), 8, 768, device=device)
            w_x = tr["owl"][idx] + 0.05 * torch.randn(idx.numel(), tr["owl"].shape[1], device=device)

            opt.zero_grad(set_to_none=True)
            if use_coral:
                logits, z, _ = model(s_x, c_x, g_x, w_x, return_features=True)
                l_ce = ce_fn(logits, y)
                l_con = con_fn(z, y) if lam > 0.0 else torch.tensor(0.0, device=device)
                loss = l_ce + lam * l_con
            else:
                logits = model(s_x, c_x, g_x, w_x, return_features=False)
                l_ce = ce_fn(logits, y)
                l_con = torch.tensor(0.0, device=device)
                loss = l_ce

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bs = y.size(0)
            sum_ce += l_ce.item() * bs
            sum_con += l_con.item() * bs
            tot += bs

        p_val, _, logits_val = predict_tta(model, va["swin"], va["clip"], va["siglip"], va["owl"])
        y_val_np = va["y"].cpu().numpy()
        pred_val = np.argmax(p_val, axis=1)
        val_f1 = float(f1_score(y_val_np, pred_val, average="macro", zero_division=0))
        val_acc = float(accuracy_score(y_val_np, pred_val))
        val_loss = float(F.cross_entropy(logits_val, va["y"]).item())

        hist["epochs"].append(ep)
        hist["train_ce_loss"].append(sum_ce / tot)
        hist["train_supcon_loss"].append(sum_con / tot)
        hist["val_vid_macro_f1"].append(val_f1)
        hist["val_vid_acc"].append(val_acc * 100.0)

        sc = (val_f1, val_acc, -val_loss)
        if sc > best_score:
            best_score, best_ep = sc, ep
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    p_val, _, _ = predict_tta(model, va["swin"], va["clip"], va["siglip"], va["owl"])
    cal_w = fit_val_calibration(va["y"].cpu().numpy(), p_val)

    p_test, h_test, _ = predict_tta(model, te["swin"], te["clip"], te["siglip"], te["owl"])
    y_test = te["y"].cpu().numpy()
    pred_test = np.argmax(p_test, axis=1)
    pred_cal = np.argmax(p_test * cal_w, axis=1)

    _, _, f1_cls, _ = precision_recall_fscore_support(y_test, pred_test, labels=[0, 1, 2], zero_division=0)
    _, _, f1_cal, _ = precision_recall_fscore_support(y_test, pred_cal, labels=[0, 1, 2], zero_division=0)
    auc_v = float(roc_auc_score(label_binarize(y_test, classes=[0, 1, 2]), p_test, average="macro", multi_class="ovr"))

    return {
        "best_epoch": best_ep,
        "val_macro_f1": best_score[0],
        "val_acc": best_score[1],
        "history": hist,
        "state_dict": best_state,
        "y_true": y_test,
        "y_pred": pred_test,
        "y_prob": p_test,
        "h": h_test,
        "accuracy": float(accuracy_score(y_test, pred_test)),
        "macro_f1": float(np.mean(f1_cls)),
        "per_class_f1": [float(v) for v in f1_cls],
        "macro_auc": auc_v,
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
    # Figura 1: Curvas
    hb, hc = res_b["history"], res_c["history"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300, facecolor="white", constrained_layout=True)
    fig.suptitle("Entrenamiento Tri-Stream (Swin3D + CLIP + SigLIP-2 + OWLv2): Baseline vs. CORAL", fontsize=13, fontweight="bold")
    axes[0].plot(hb["epochs"], hb["val_vid_macro_f1"], "--", color="#64748b", lw=2, label="Baseline Val F1")
    axes[0].plot(hc["epochs"], hc["val_vid_macro_f1"], "-", color="#e11d48", lw=2.4, label="CORAL Val F1")
    axes[0].set(title="Generalización en Validación (0% Leakage)", xlabel="Época", ylabel="Video Macro F1")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()
    axes[1].plot(hb["epochs"], hb["train_ce_loss"], "--", color="#64748b", lw=1.8, label="Baseline CE")
    axes[1].plot(hc["epochs"], hc["train_ce_loss"], "-", color="#0284c7", lw=2.2, label="CORAL CE")
    axes[1].set(title="Convergencia CE + Hard-Negative SupCon", xlabel="Época", ylabel="CE Loss")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    ax2 = axes[1].twinx()
    ax2.plot(hc["epochs"], hc["train_supcon_loss"], "-", color="#ea580c", lw=2.0, label="CORAL SupCon")
    ax2.set_ylabel("SupCon Loss", color="#ea580c")
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, loc="upper right")
    fig.savefig(os.path.join(out_dir, "01_curvas_entrenamiento_ab.png"), dpi=300, facecolor="white")
    plt.close(fig)

    # Figura 2: Matrices, ROC y Tabla
    etq = ["NORMAL", "VIOLENCIA", "ARMA"]
    fig = plt.figure(figsize=(13.5, 9.2), dpi=300, facecolor="white", constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 0.95])
    fig.suptitle("Evaluación Final Test Set Inédito (60 Videos) — Tri-Stream + OWLv2", fontsize=14.5, fontweight="bold")
    for idx, (res, nom, cmap) in enumerate([(res_b, "Baseline Tri-Stream", "Greys"), (res_c, "CORAL Tri-Stream", "Blues")]):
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
        ["Accuracy Video (Test)", f"{res_b['accuracy']:.2%}", f"{res_c['accuracy']:.2%}", f"{(res_c['accuracy']-res_b['accuracy'])*100:+.2f} pp"],
        ["Accuracy Video (CalVal)", f"{res_b['cal_accuracy']:.2%}", f"{res_c['cal_accuracy']:.2%}", f"{(res_c['cal_accuracy']-res_b['cal_accuracy'])*100:+.2f} pp"],
        ["Macro F1-Score (Video)", f"{res_b['macro_f1']:.4f}", f"{res_c['macro_f1']:.4f}", f"{res_c['macro_f1']-res_b['macro_f1']:+.4f}"],
        ["F1 N / V / A", f"{res_b['per_class_f1'][0]:.3f}/{res_b['per_class_f1'][1]:.3f}/{res_b['per_class_f1'][2]:.3f}", f"{res_c['per_class_f1'][0]:.3f}/{res_c['per_class_f1'][1]:.3f}/{res_c['per_class_f1'][2]:.3f}", "Video"],
        ["Macro ROC-AUC", f"{res_b['macro_auc']:.4f}", f"{res_c['macro_auc']:.4f}", f"{res_c['macro_auc']-res_b['macro_auc']:+.4f}"],
        ["Silhouette Latente (Cos ↑)", f"{res_b['silhouette_cosine']:.4f}", f"{res_c['silhouette_cosine']:.4f}", f"{res_c['silhouette_cosine']-res_b['silhouette_cosine']:+.4f}"],
        ["Davies-Bouldin (↓ mejor)", f"{res_b['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']:.4f}", f"{res_c['davies_bouldin']-res_b['davies_bouldin']:+.4f}"],
    ]
    tb = ax4.table(cellText=rows, colLabels=["Métrica (Test Set)", "Baseline", "CORAL", "Delta"], loc="center", cellLoc="center", bbox=[0.05, 0.05, 0.90, 0.88])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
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
    tb_xy = TSNE(2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=seed).fit_transform(res_b["h"])
    tc_xy = TSNE(2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=seed).fit_transform(res_c["h"])
    red = "UMAP" if HAS_UMAP else "PCA"
    ub_xy = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(
        res_b["h"]) if HAS_UMAP else PCA(n_components=2, random_state=seed).fit_transform(res_b["h"])
    uc_xy = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(
        res_c["h"]) if HAS_UMAP else PCA(n_components=2, random_state=seed).fit_transform(res_c["h"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), dpi=300, facecolor="white", constrained_layout=True)
    fig.suptitle("Auditoría Latente (h ∈ ℝ^256, Test Set): Baseline vs. CORAL Tri-Stream", fontsize=14, fontweight="bold")
    cols, noms, mks = {0: "#16a34a", 1: "#f59e0b", 2: "#dc2626"}, {0: "Normal", 1: "Violencia", 2: "Arma"}, {0: "o", 1: "^", 2: "s"}
    for ax, xy, y, tit in [
        (axes[0, 0], tb_xy, res_b["y_true"], f"t-SNE | Baseline (Sil={res_b['silhouette_cosine']:.4f} | DBI={res_b['davies_bouldin']:.3f})"),
        (axes[0, 1], tc_xy, res_c["y_true"], f"t-SNE | CORAL (Sil={res_c['silhouette_cosine']:.4f} | DBI={res_c['davies_bouldin']:.3f})"),
        (axes[1, 0], ub_xy, res_b["y_true"], f"{red} | Baseline Tri-Stream"),
        (axes[1, 1], uc_xy, res_c["y_true"], f"{red} | CORAL Tri-Stream"),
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
        raise FileNotFoundError(f"Ejecuta primero scripts/extract_tristream_features.py (no existe {cache_path})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(cache_path, map_location="cpu", weights_only=False)
    splits = np.array(blob["splits"])
    owl_all = build_owl_summary(blob["owl"])

    tr_mask = splits == "train"
    owl_mean = owl_all[tr_mask].mean(dim=0, keepdim=True)
    owl_std = owl_all[tr_mask].std(dim=0, keepdim=True).clamp(min=1e-5)
    owl_norm = ((owl_all - owl_mean) / owl_std).clamp(-5.0, 5.0)

    data = {}
    for sp in ("train", "val", "test"):
        m = splits == sp
        data[sp] = {
            "swin": blob["swin"][m].float().to(device),
            "clip": blob["clip"][m].float().to(device),
            "siglip": blob["siglip"][m].float().to(device),
            "owl": owl_norm[m].float().to(device),
            "y": blob["labels"][m].long().to(device),
        }

    res_b = train_and_eval(data, use_coral=False, device=device, seed=42, epochs=55)
    res_c = train_and_eval(data, use_coral=True, device=device, seed=42, epochs=55)

    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    out_dir = os.path.join(PROJECT_ROOT, "outputs")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(res_b["state_dict"], os.path.join(ckpt_dir, "best_baseline_tristream.pth"))
    torch.save(res_c["state_dict"], os.path.join(ckpt_dir, "best_coral_tristream.pth"))
    save_figures(res_b, res_c, out_dir)

    report = {
        k: {m: r[m] for m in ("best_epoch", "val_acc", "val_macro_f1", "accuracy", "cal_accuracy", "macro_f1", "cal_macro_f1", "per_class_f1", "macro_auc", "silhouette_cosine", "davies_bouldin", "confusion_matrix", "cal_confusion_matrix")}
        for k, r in [("baseline", res_b), ("coral", res_c)]
    }
    with open(os.path.join(out_dir, "reporte_test_ab.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 88)
    print(f" RESULTADOS TRI-STREAM + OWLv2 EN TEST SET (60 VIDEOS INÉDITOS | {time.time() - t0:.1f}s) ")
    print("=" * 88)
    for nom, r in [("Baseline", res_b), ("CORAL   ", res_c)]:
        print(f"{nom} -> Vid Acc: {r['accuracy']:.2%} (CalVal: {r['cal_accuracy']:.2%}) | Vid F1: {r['macro_f1']:.4f} | AUC: {r['macro_auc']:.4f} | ValAcc: {r['val_acc']:.2%} (Ep {r['best_epoch']})")
        print(f"   F1 Video: Normal={r['per_class_f1'][0]:.4f} | Violence={r['per_class_f1'][1]:.4f} | Weaponized={r['per_class_f1'][2]:.4f}")
        print(f"   Matriz Confusión [N,V,A]: {r['confusion_matrix']} | CalVal: {r['cal_confusion_matrix']}")
        print(f"   Latente : Silhouette(Cos)={r['silhouette_cosine']:.4f} | DBI={r['davies_bouldin']:.4f}")
        print("-" * 88)
    print(f"Delta Video Acc : {(res_c['accuracy'] - res_b['accuracy'])*100:+.2f} pp | Delta Video F1: {res_c['macro_f1'] - res_b['macro_f1']:+.4f}")
    print(f"Delta Silhouette: {res_c['silhouette_cosine'] - res_b['silhouette_cosine']:+.4f} (mayor es mejor)")
    print("[OK] Figuras y reporte_test_ab.json actualizados en outputs/")


if __name__ == "__main__":
    main()