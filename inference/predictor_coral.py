import os
import time
from collections import deque
from typing import Dict, Optional

import cv2
import numpy as np
import torch

from configs.config import ProjectConfig
from data.transforms import get_val_frame_transform
from models.coral_vit import CORALSpatioTemporalViT


class CORALPredictor3D:
    """
    Motor de inferencia en tiempo real para CORAL-ViT-3D y Baseline ViT-3D.
    - Ejecuta el modelo con return_features=False (descarta projection_head -> 0% costo extra).
    - Integra suavizado EMA Asimétrico para estabilidad de alertas.
    - Combina varianza temporal de ViT (blocks[-1]) con MOG2 para explicabilidad XAI híbrida.
    """

    def __init__(
        self,
        cfg: Optional[ProjectConfig] = None,
        model_variant: str = "coral",
        device: Optional[torch.device] = None,
    ):
        self.cfg = cfg if cfg is not None else ProjectConfig()
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_length = self.cfg.seq_length
        self.classes = ["NORMAL", "VIOLENCIA DETECTADA", "ARMA DETECTADA"]

        self.transform = get_val_frame_transform(img_size=self.cfg.img_size)
        self.frame_buffer = deque(maxlen=self.seq_length)

        # Filtro EMA Asimétrico: reacción rápida al peligro, descenso suave
        self.alpha_attack = 0.65
        self.alpha_decay = 0.15
        self.ema_probs = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=180, varThreshold=32, detectShadows=False
        )
        self.block_features = None
        self.hook_handle = None
        self.model = None
        self.model_variant = model_variant

        self.load_variant(model_variant)

    def _get_checkpoint_path(self, variant: str) -> str:
        filename = "best_coral_vit3d.pth" if variant == "coral" else "best_baseline_vit3d.pth"
        return os.path.join(self.cfg.checkpoints_dir, filename)

    def load_variant(self, variant: str):
        """Carga en GPU/CPU los pesos de CORAL-ViT-3D o Baseline ViT-3D."""
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

        ckpt_path = self._get_checkpoint_path(variant)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"No se encontró el checkpoint en:\n{ckpt_path}")

        model = CORALSpatioTemporalViT(
            num_classes=self.cfg.num_classes,
            num_frames=self.cfg.seq_length,
            embed_dim=self.cfg.embed_dim,
            proj_dim=self.cfg.proj_dim,
            num_heads=self.cfg.num_heads,
            temporal_layers=self.cfg.temporal_layers,
            dropout=self.cfg.dropout,
            backbone_name=self.cfg.backbone_name,
            pretrained=False,
        ).to(self.device)

        state_dict = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()

        # Hook en el último bloque espacial del ViT para mapa de varianza temporal XAI
        last_block = model.spatial_backbone.blocks[-1]
        self.hook_handle = last_block.register_forward_hook(self._hook_fn)

        self.model = model
        self.model_variant = variant
        self.reset_state()

    def _hook_fn(self, module, inp, out):
        tensor = out[0] if isinstance(out, tuple) else out
        self.block_features = tensor.detach().cpu()

    def reset_state(self):
        """Reinicia búfer temporal, EMA y modelo de fondo MOG2 al cargar un nuevo video."""
        self.frame_buffer.clear()
        self.ema_probs = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.block_features = None
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=180, varThreshold=32, detectShadows=False
        )

    def _build_xai_overlay(self, frame_bgr: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
        """Fusión Híbrida XAI (Saliency Gating): Varianza Temporal ViT ⊙ Máscara Física MOG2."""
        h, w = frame_bgr.shape[:2]

        # 1. Máscara física de movimiento (suprime fondos fijos y logotipos CCTV)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_clean = cv2.dilate(fg_clean, kernel, iterations=3)
        physical_mask = cv2.GaussianBlur(fg_clean.astype(np.float32) / 255.0, (25, 25), 0)

        # 2. Mapa neuronal desde los 196 parches (14x14) de blocks.11 a través de T=5
        if self.block_features is not None and self.block_features.ndim == 3 and self.block_features.shape[1] == 197:
            patch_features = self.block_features[:, 1:, :]
            motion_map = patch_features.var(dim=0).sum(dim=-1).view(14, 14).numpy()

            min_val, max_val = float(motion_map.min()), float(motion_map.max())
            if max_val > min_val:
                motion_map = (motion_map - min_val) / (max_val - min_val)
            else:
                motion_map = np.zeros_like(motion_map)

            motion_map = np.power(motion_map, 1.5)
            neural_map = cv2.resize(motion_map, (w, h), interpolation=cv2.INTER_CUBIC)
            fused = neural_map * physical_mask
        else:
            fused = physical_mask

        if fused.max() > 0.02:
            fused = fused / fused.max()
        else:
            fused = np.zeros_like(fused)

        heatmap_color = cv2.applyColorMap(np.uint8(255 * fused), cv2.COLORMAP_JET)
        alpha = fused[..., np.newaxis] * 0.55
        blended = frame_bgr.astype(np.float32) * (1.0 - alpha) + heatmap_color.astype(np.float32) * alpha
        return np.clip(blended, 0, 255).astype(np.uint8)

    @torch.no_grad()
    def predict_frame(self, frame_bgr: np.ndarray, compute_xai: bool = False) -> Dict:
        """Procesa un fotograma BGR y devuelve clase suavizada, certeza, riesgo y capa XAI opcional."""
        fg_mask = self.bg_subtractor.apply(frame_bgr)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(frame_rgb)

        self.frame_buffer.append(tensor)
        while len(self.frame_buffer) < self.seq_length:
            self.frame_buffer.append(tensor)

        clip_tensor = torch.stack(list(self.frame_buffer), dim=0).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        # Inferencia pura sin projection_head (cero sobrecarga CORAL)
        logits = self.model(clip_tensor, return_features=False)
        raw_probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Actualización EMA Asimétrica
        for k in range(3):
            alpha = self.alpha_attack if raw_probs[k] >= self.ema_probs[k] else self.alpha_decay
            self.ema_probs[k] = alpha * raw_probs[k] + (1.0 - alpha) * self.ema_probs[k]
        self.ema_probs = self.ema_probs / np.sum(self.ema_probs)

        class_idx = int(np.argmax(self.ema_probs))
        confidence = float(self.ema_probs[class_idx]) * 100.0
        risk_score = float(self.ema_probs[1] + self.ema_probs[2]) * 100.0

        xai_frame = self._build_xai_overlay(frame_bgr, fg_mask) if compute_xai else None

        return {
            "class_idx": class_idx,
            "class_name": self.classes[class_idx],
            "confidence": confidence,
            "risk_score": risk_score,
            "ema_probs": self.ema_probs.copy(),
            "raw_probs": raw_probs,
            "latency_ms": latency_ms,
            "xai_frame": xai_frame,
        }