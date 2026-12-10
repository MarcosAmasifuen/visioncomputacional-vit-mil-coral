import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def norm_swin_parts(swin: torch.Tensor) -> torch.Tensor:
    s = swin.float()
    return torch.cat([F.normalize(s[..., :1024], dim=-1), F.normalize(s[..., 1024:], dim=-1)], dim=-1)


def apply_platt_np(logits: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    z = np.clip(coef * logits + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class GatedMILBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 64, dropout: float = 0.45, beta: float = 2.5):
        super().__init__()
        self.beta = beta
        self.inst_enc = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn_v = nn.Linear(out_dim, out_dim // 2)
        self.attn_u = nn.Linear(out_dim, out_dim // 2)
        self.attn_w = nn.Linear(out_dim // 2, 1)
        self.inst_scorer = nn.Linear(out_dim, 1)
        self.mil_bias = nn.Parameter(torch.zeros(1))

    def forward(self, bag: torch.Tensor, drop_rate: float = 0.15, return_maps: bool = False):
        h_inst = self.inst_enc(bag)
        gated = torch.tanh(self.attn_v(h_inst)) * torch.sigmoid(self.attn_u(h_inst))
        a_logits = self.attn_w(gated).squeeze(-1)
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

        m = bag.size(1)
        mil_logit = (torch.logsumexp(s_masked * self.beta, dim=1) - math.log(m)) / self.beta + self.mil_bias
        if return_maps:
            return h_bag, mil_logit, w_attn.squeeze(-1), torch.sigmoid(s_inst)
        return h_bag, mil_logit


class Stage1MILThreatNet(nn.Module):
    """Etapa 1 (Normal vs Amenaza): Swin3D-B + SO400M MIL-20 + SigLIP-2 Base + CLIP."""

    def __init__(self, so_dim: int = 1152, embed_dim: int = 128, dropout: float = 0.45):
        super().__init__()
        self.register_buffer("zoom_flag", torch.cat([torch.zeros(12), torch.ones(8)]).view(1, 20, 1))
        self.swin_enc = nn.Sequential(nn.Linear(2048, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.so_mil = GatedMILBlock(so_dim + 1, out_dim=64, dropout=dropout, beta=2.0)
        self.sb_mil = GatedMILBlock(768, out_dim=48, dropout=dropout, beta=2.0)
        self.clip_mil = GatedMILBlock(768, out_dim=48, dropout=dropout, beta=2.0)

        self.fuse = nn.Sequential(
            nn.Linear(64 + 128 + 96 + 96, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 1))
        self.mil_mix = nn.Parameter(torch.tensor(0.20))

    def forward(self, d, view_idx, return_features: bool = False, return_maps: bool = False):
        bi = torch.arange(view_idx.numel(), device=view_idx.device)
        sw = d["swin"][bi, view_idx]
        so_bag = F.normalize(d["so_bag"][bi, view_idx], dim=-1)
        sb = F.normalize(d["siglip"][bi, view_idx], dim=-1)
        cl = F.normalize(d["clip"][bi, view_idx], dim=-1)
        if self.training:
            sw = sw + 0.03 * torch.randn_like(sw)
            so_bag = so_bag + 0.03 * torch.randn_like(so_bag)
            sb = sb + 0.03 * torch.randn_like(sb)
            cl = cl + 0.03 * torch.randn_like(cl)

        so_in = torch.cat([so_bag, self.zoom_flag.expand(so_bag.size(0), -1, -1)], dim=-1)
        if return_maps:
            h_so, l_so, w_so, p_so = self.so_mil(so_in, drop_rate=0.0, return_maps=True)
        else:
            h_so, l_so = self.so_mil(so_in, drop_rate=0.12)
        h_sb, l_sb = self.sb_mil(sb, drop_rate=0.12)
        h_cl, _ = self.clip_mil(cl, drop_rate=0.12)
        h = self.fuse(torch.cat([self.swin_enc(sw), h_so, h_sb, h_cl], dim=-1))

        w = torch.sigmoid(self.mil_mix) * 0.35
        logit = (1.0 - w) * self.head(h).squeeze(-1) + w * (0.65 * l_so + 0.35 * l_sb)
        if return_maps:
            return logit, h, w_so, p_so
        if return_features:
            return logit, F.normalize(h + 0.5 * self.proj_head(h), p=2, dim=-1), h
        return logit


class Stage2MILWeaponNet(nn.Module):
    """Etapa 2 Especialista (Violence vs Weaponized): SO400M MIL-20 + SigLIP-2 Base + Swin3D-B."""

    def __init__(self, so_dim: int = 1152, embed_dim: int = 128, dropout: float = 0.50):
        super().__init__()
        self.register_buffer("zoom_flag", torch.cat([torch.zeros(12), torch.ones(8)]).view(1, 20, 1))
        self.so_mil = GatedMILBlock(so_dim + 1, out_dim=80, dropout=dropout, beta=2.8)
        self.sb_mil = GatedMILBlock(768, out_dim=48, dropout=dropout, beta=2.5)
        self.swin_enc = nn.Sequential(nn.Linear(2048, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout))

        self.fuse = nn.Sequential(
            nn.Linear(160 + 96 + 48, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 1))
        self.mil_mix = nn.Parameter(torch.tensor(0.0))

    def forward(self, d, view_idx, return_features: bool = False, return_maps: bool = False):
        bi = torch.arange(view_idx.numel(), device=view_idx.device)
        so_bag = F.normalize(d["so_bag"][bi, view_idx], dim=-1)
        sb = F.normalize(d["siglip"][bi, view_idx], dim=-1)
        sw = d["swin"][bi, view_idx]
        if self.training:
            so_bag = so_bag + 0.04 * torch.randn_like(so_bag)
            sb = sb + 0.04 * torch.randn_like(sb)
            sw = sw + 0.04 * torch.randn_like(sw)

        so_in = torch.cat([so_bag, self.zoom_flag.expand(so_bag.size(0), -1, -1)], dim=-1)
        if return_maps:
            h_so, l_so, w_so, p_so = self.so_mil(so_in, drop_rate=0.0, return_maps=True)
        else:
            h_so, l_so = self.so_mil(so_in, drop_rate=0.18)
        h_sb, l_sb = self.sb_mil(sb, drop_rate=0.15)
        h_sw = self.swin_enc(sw)

        if self.training:
            h_sb = h_sb * (torch.rand(h_sb.size(0), 1, device=h_sb.device) > 0.15).float()
            h_sw = h_sw * (torch.rand(h_sw.size(0), 1, device=h_sw.device) > 0.20).float()

        h = self.fuse(torch.cat([h_so, h_sb, h_sw], dim=-1))
        w = torch.sigmoid(self.mil_mix) * 0.45
        logit = (1.0 - w) * self.head(h).squeeze(-1) + w * (0.70 * l_so + 0.30 * l_sb)
        if return_maps:
            return logit, h, w_so, p_so
        if return_features:
            return logit, F.normalize(h + 0.5 * self.proj_head(h), p=2, dim=-1), h
        return logit