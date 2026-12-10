import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision.models.video import swin3d_b, Swin3D_B_Weights


def _create_semantic_backbone(backbone_name: str, pretrained: bool):
    """Carga SigLIP-2@384 con respaldo automático a SigLIP-1@384 si timm es anterior a 2025."""
    candidates = [backbone_name]
    if "siglip_384" in backbone_name:
        for fb in ("vit_base_patch16_siglip_384.webli", "vit_base_patch16_siglip_384"):
            if fb not in candidates:
                candidates.append(fb)

    last_err = None
    for name in candidates:
        try:
            model = timm.create_model(name, pretrained=pretrained, num_classes=0)
            return model, name
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"No se pudo cargar el backbone semántico {candidates}: {last_err}")


class CORALSpatioTemporalViT(nn.Module):
    """
    Arquitectura Dual-Stream v4 (Swin3D-B@224 + SigLIP-2@384 + Residual CORAL):
    - Rama 1 (Acción 3D): Swin3D-B (Kinetics-400 + IN22K) sobre 16 cuadros con Avg+Max 3D Pooling.
    - Rama 2 (Alta Resolución): SigLIP-2 ViT-B/16@384 (576 parches) sobre 8 cuadros clave con
      Temporal Attention + Temporal Max Pooling para capturar armas pequeñas en fotogramas breves.
    - Residual CORAL: z = norm(h + 0.5*MLP(h)) esculpe directamente h_bottleneck y se descarta en inferencia.
    """

    def __init__(
        self,
        num_classes: int = 3,
        num_frames: int = 16,
        embed_dim: int = 256,
        proj_dim: int = 256,
        num_heads: int = 4,
        temporal_layers: int = 1,
        dropout: float = 0.5,
        backbone_name: str = "vit_base_patch16_siglip_384.v2_webli",
        unfreeze_blocks: tuple = (11,),
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.embed_dim = embed_dim
        self.proj_dim = proj_dim

        # 1. Rama 3D de Acción: Swin3D-B (224x224)
        swin_weights = Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1 if pretrained else None
        self.video_backbone = swin3d_b(weights=swin_weights)
        self.video_backbone.head = nn.Identity()
        video_dim = 1024

        for name, param in self.video_backbone.named_parameters():
            param.requires_grad = name.startswith(("features.6.1.", "norm."))

        # 2. Rama Semántica de Alta Resolución: SigLIP-2@384
        self.spatial_backbone, self.loaded_backbone_name = _create_semantic_backbone(backbone_name, pretrained)
        sem_dim = self.spatial_backbone.num_features

        data_cfg = timm.data.resolve_model_data_config(self.spatial_backbone)
        sem_mean = data_cfg.get("mean", (0.5, 0.5, 0.5))
        sem_std = data_cfg.get("std", (0.5, 0.5, 0.5))

        self.register_buffer("imnet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1))
        self.register_buffer("imnet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1))
        self.register_buffer("sem_mean", torch.tensor(sem_mean, dtype=torch.float32).view(1, 1, 3, 1, 1))
        self.register_buffer("sem_std", torch.tensor(sem_std, dtype=torch.float32).view(1, 1, 3, 1, 1))

        unfreeze_prefixes = tuple(f"blocks.{idx}." for idx in unfreeze_blocks) + ("norm.", "fc_norm.", "attn_pool.")
        for name, param in self.spatial_backbone.named_parameters():
            param.requires_grad = name.startswith(unfreeze_prefixes)

        # Pooling temporal sobre la rama SigLIP-2 (Atención + Máximo temporal)
        self.sem_attn_pool = nn.Sequential(
            nn.Linear(sem_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        # 3. Fusión con Compuerta sobre representaciones Avg+Max de ambas ramas
        self.video_proj = nn.Sequential(
            nn.Linear(video_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.sem_proj = nn.Sequential(
            nn.Linear(sem_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.fusion_refine = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.bottleneck_norm = nn.LayerNorm(embed_dim)

        # 4. Cabeza Residual CORAL f_phi (descartada en inferencia -> 0% costo extra)
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )

        # 5. Clasificador Lineal Regularizado
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def _extract_video_3d(self, x_btchw: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x_btchw.shape
        if H != 224 or W != 224:
            x_224 = F.interpolate(
                x_btchw.reshape(B * T, C, H, W), size=(224, 224), mode="bilinear", align_corners=False
            ).view(B, T, C, 224, 224)
        else:
            x_224 = x_btchw

        x_bcthw = (x_224.permute(0, 2, 1, 3, 4) - self.imnet_mean) / self.imnet_std

        with torch.no_grad():
            v = self.video_backbone.patch_embed(x_bcthw)
            v = self.video_backbone.pos_drop(v)
            for layer in self.video_backbone.features[:-1]:
                v = layer(v)

        v = self.video_backbone.features[-1](v)
        v = self.video_backbone.norm(v)          # [B, T', H', W', 1024]
        v = v.permute(0, 4, 1, 2, 3)             # [B, 1024, T', H', W']
        v_avg = v.mean(dim=(2, 3, 4))
        v_max = v.amax(dim=(2, 3, 4))
        return torch.cat([v_avg, v_max], dim=-1) # [B, 2048]

    def _extract_semantic_384(self, x_btchw: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x_btchw.shape
        x_sem = x_btchw[:, ::2, :, :, :] if T >= 12 else x_btchw
        Tc = x_sem.shape[1]

        x_sem = (x_sem - self.sem_mean) / self.sem_std
        feats = self.spatial_backbone(x_sem.reshape(B * Tc, C, H, W)).view(B, Tc, -1)  # [B, Tc, 768]

        attn_w = torch.softmax(self.sem_attn_pool(feats), dim=1)
        f_attn = (feats * attn_w).sum(dim=1)
        f_max = feats.amax(dim=1)
        return torch.cat([f_attn, f_max], dim=-1)  # [B, 1536]

    def extract_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        h_vid = self.video_proj(self._extract_video_3d(x))
        h_sem = self.sem_proj(self._extract_semantic_384(x))

        concat = torch.cat([h_vid, h_sem], dim=-1)
        gate = self.fusion_gate(concat)
        blended = gate * h_vid + (1.0 - gate) * h_sem
        return self.bottleneck_norm(blended + 0.5 * self.fusion_refine(concat))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        h_bottleneck = self.extract_bottleneck(x)
        logits = self.classifier(h_bottleneck)

        if return_features:
            proj = self.projection_head(h_bottleneck)
            z_raw = (h_bottleneck + 0.5 * proj) if self.proj_dim == self.embed_dim else proj
            z_proj = F.normalize(z_raw, p=2, dim=-1)
            return logits, z_proj, h_bottleneck

        return logits