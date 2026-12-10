import os
from dataclasses import dataclass
from typing import Optional, Tuple


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_WORKSPACE = os.path.dirname(BASE_DIR)

PROCESSED_384_DIR = os.path.join(BASE_DIR, "data", "processed_16f_384")
PROCESSED_16F_DIR = os.path.join(BASE_DIR, "data", "processed_16f")
DEFAULT_PROCESSED_DIR = os.path.join(PARENT_WORKSPACE, "visioncomputacional", "data", "processed")
LOCAL_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")


def _resolve_data_dir() -> str:
    for path in (PROCESSED_384_DIR, PROCESSED_16F_DIR, DEFAULT_PROCESSED_DIR, LOCAL_PROCESSED_DIR):
        if os.path.exists(path):
            return path
    return DEFAULT_PROCESSED_DIR


@dataclass
class ProjectConfig:
    # --- Rutas ---
    data_dir: str = _resolve_data_dir()
    checkpoints_dir: str = os.path.join(BASE_DIR, "checkpoints")
    outputs_dir: str = os.path.join(BASE_DIR, "outputs")

    # --- Reproducibilidad y Partición a Nivel de Video (misma partición de 60 videos en Test) ---
    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    long_tail_ratio: Optional[float] = None
    cache_in_ram: bool = True

    # --- Datos: 16 Fotogramas en Alta Resolución (384x384 para SigLIP-2, 224x224 en GPU para Swin3D) ---
    class_names: Tuple[str, ...] = ("Normal", "Violence", "Weaponized")
    num_classes: int = 3
    img_size: int = 384
    seq_length: int = 16
    window_stride: int = 1
    clips_per_train_video: int = 2
    eval_temporal_views: int = 3

    # --- Arquitectura Dual-Stream: Swin3D-B (Kinetics-400) + SigLIP-2 ViT-B/16@384 ---
    backbone_name: str = "vit_base_patch16_siglip_384.v2_webli"
    unfreeze_blocks: Tuple[int, ...] = (11,)
    embed_dim: int = 256
    proj_dim: int = 256                        # Misma dimensión que h para proyección residual CORAL
    num_heads: int = 4
    temporal_layers: int = 1
    dropout: float = 0.5

    # --- Entrenamiento Optimizado para 6 GB VRAM (micro_batch=4 x grad_accum=3 = lote efectivo 12) ---
    epochs: int = 14
    micro_batch_size: int = 4
    grad_accum_steps: int = 3
    samples_per_class_in_batch: int = 4        # Compatibilidad si se usa muestreador estratificado
    backbone_lr: float = 1.5e-5
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    lr_warmup_epochs: int = 2
    use_amp: bool = True
    use_tta: bool = True
    use_model_ema: bool = True
    ema_decay: float = 0.95
    num_workers: int = 0

    # --- Regularización Residual CORAL + Hard-Negative Repulsion (Violence <-> Weaponized) ---
    use_coral: bool = True
    tau_sc: float = 0.10
    lambda_base: float = 0.22
    coral_warmup_epochs: int = 2               # Ep 1: 0.0 -> Ep 2: 0.11 -> Ep 3+: 0.22
    queue_size: int = 64
    hard_neg_weight: float = 2.5
    coral_ce_weights: Optional[Tuple[float, ...]] = None

    @property
    def batch_size(self) -> int:
        return self.micro_batch_size