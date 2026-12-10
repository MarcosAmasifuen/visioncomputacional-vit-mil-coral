import os
import sys
import json
import math
import time
import random
import argparse
from collections import defaultdict
from dataclasses import replace

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score

from configs.config import ProjectConfig
from data.coral_dataset import build_dataloaders
from models.coral_vit import CORALSpatioTemporalViT
from models.coral_losses import CORALCombinedLoss


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.95):
        self.decay = decay
        self.updates = 0
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.backup = {}

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module):
        self.backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model: nn.Module):
        for name, param in model.named_parameters():
            if name in self.backup:
                param.copy_(self.backup[name])
        self.backup = {}


@torch.no_grad()
def evaluate_validation(model, val_loader, device, num_classes: int, use_tta: bool = True):
    model.eval()
    ce_eval = nn.CrossEntropyLoss()

    running_loss = 0.0
    all_probs, all_preds, all_labels = [], [], []

    for clips, labels in val_loader:
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(clips, return_features=False)
            loss = ce_eval(logits, labels)
            probs = torch.softmax(logits, dim=1)

            if use_tta:
                logits_flip = model(torch.flip(clips, dims=[-1]), return_features=False)
                probs = 0.5 * (probs + torch.softmax(logits_flip, dim=1))

        preds = torch.argmax(probs, dim=1)
        running_loss += loss.item() * labels.size(0)
        all_probs.extend(probs.float().cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    val_loss = running_loss / max(len(all_labels), 1)
    clip_acc = accuracy_score(all_labels, all_preds) * 100.0
    clip_macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    video_ids = val_loader.dataset.video_ids
    video_probs = defaultdict(list)
    video_true = {}
    for vid_id, prob_vec, lbl in zip(video_ids, all_probs, all_labels):
        video_probs[vid_id].append(prob_vec)
        video_true[vid_id] = lbl

    vid_preds, vid_labels = [], []
    for vid_id, plist in video_probs.items():
        vid_preds.append(int(np.argmax(np.mean(plist, axis=0))))
        vid_labels.append(video_true[vid_id])

    vid_acc = accuracy_score(vid_labels, vid_preds) * 100.0
    vid_macro_f1 = f1_score(vid_labels, vid_preds, average="macro", zero_division=0)
    vid_per_class_f1 = f1_score(
        vid_labels, vid_preds, labels=list(range(num_classes)), average=None, zero_division=0
    )

    return {
        "val_loss": val_loss,
        "clip_acc": clip_acc,
        "clip_macro_f1": clip_macro_f1,
        "vid_acc": vid_acc,
        "vid_macro_f1": vid_macro_f1,
        "vid_per_class_f1": vid_per_class_f1,
    }


def _is_better(m_new: dict, best_vid_f1: float, best_clip_f1: float, best_val_loss: float) -> bool:
    return (
        (m_new["vid_macro_f1"] > best_vid_f1 + 1e-6)
        or (abs(m_new["vid_macro_f1"] - best_vid_f1) <= 1e-6 and m_new["clip_macro_f1"] > best_clip_f1 + 1e-6)
        or (
            abs(m_new["vid_macro_f1"] - best_vid_f1) <= 1e-6
            and abs(m_new["clip_macro_f1"] - best_clip_f1) <= 1e-6
            and m_new["val_loss"] < best_val_loss
        )
    )


def run_experiment(cfg: ProjectConfig, experiment_name: str, shared_cache=None):
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and cfg.use_amp

    os.makedirs(cfg.checkpoints_dir, exist_ok=True)
    os.makedirs(cfg.outputs_dir, exist_ok=True)

    eff_batch = cfg.micro_batch_size * cfg.grad_accum_steps
    print("\n" + "=" * 94)
    print(f" {experiment_name.upper()} | DUAL-STREAM (Swin3D-B@224 + SigLIP-2@384) | CORAL={cfg.use_coral} | λ={cfg.lambda_base if cfg.use_coral else 0.0} ")
    print(f" Datos: {cfg.data_dir} | T={cfg.seq_length} | MicroBatch={cfg.micro_batch_size}x{cfg.grad_accum_steps}={eff_batch} | HardNeg={cfg.hard_neg_weight} ")
    print("=" * 94)

    train_loader, val_loader, _, info = build_dataloaders(
        cfg, use_stratified_sampler=False, frame_cache=shared_cache
    )
    shared_cache = info["frame_cache"]

    model = CORALSpatioTemporalViT(
        num_classes=cfg.num_classes,
        num_frames=cfg.seq_length,
        embed_dim=cfg.embed_dim,
        proj_dim=cfg.proj_dim,
        num_heads=cfg.num_heads,
        temporal_layers=cfg.temporal_layers,
        dropout=cfg.dropout,
        backbone_name=cfg.backbone_name,
        unfreeze_blocks=cfg.unfreeze_blocks,
        pretrained=True,
    ).to(device)

    model_ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.use_model_ema else None

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"[*] Backbone semántico activo: {model.loaded_backbone_name}")
    print(f"[*] Parámetros totales: {total_count:,} | Entrenables: {trainable_count:,} ({100*trainable_count/total_count:.1f}%)")

    criterion = CORALCombinedLoss(
        use_coral=cfg.use_coral,
        lambda_base=cfg.lambda_base,
        tau_sc=cfg.tau_sc,
        proj_dim=cfg.proj_dim,
        queue_size=cfg.queue_size,
        hard_neg_weight=cfg.hard_neg_weight,
        warmup_epochs=cfg.coral_warmup_epochs,
        label_smoothing=0.05,
        class_weights=cfg.coral_ce_weights if cfg.use_coral else None,
    ).to(device)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("spatial_backbone.", "video_backbone.")):
            backbone_params.append(p)
        else:
            head_params.append(p)

    trainable_params = backbone_params + head_params
    optimizer = optim.AdamW(
        [
            {"params": backbone_params, "lr": cfg.backbone_lr},
            {"params": head_params, "lr": cfg.learning_rate},
        ],
        weight_decay=cfg.weight_decay,
    )

    def lr_lambda(ep_idx: int):
        if ep_idx < cfg.lr_warmup_epochs:
            return float(ep_idx + 1) / float(max(1, cfg.lr_warmup_epochs))
        progress = (ep_idx - cfg.lr_warmup_epochs) / float(max(1, cfg.epochs - cfg.lr_warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_vid_f1, best_clip_f1, best_val_loss, best_epoch = -1.0, -1.0, float("inf"), 0

    suffix = f"_lt{cfg.long_tail_ratio}" if cfg.long_tail_ratio is not None else ""
    ckpt_path = os.path.join(cfg.checkpoints_dir, f"best_{experiment_name}{suffix}.pth")
    hist_path = os.path.join(cfg.outputs_dir, f"history_{experiment_name}{suffix}.json")

    history = {
        "experiment": experiment_name,
        "backbone": f"Swin3D-B + {model.loaded_backbone_name}",
        "use_coral": cfg.use_coral,
        "epochs": [],
        "train_total_loss": [],
        "train_ce_loss": [],
        "train_supcon_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_clip_acc": [],
        "val_clip_macro_f1": [],
        "val_vid_acc": [],
        "val_vid_macro_f1": [],
        "lambda_val": [],
        "epoch_seconds": [],
        "best_epoch": 0,
        "best_val_vid_macro_f1": 0.0,
        "best_val_clip_macro_f1": 0.0,
    }

    accum = max(1, cfg.grad_accum_steps)
    num_steps = len(train_loader)

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        model.video_backbone.patch_embed.eval()
        model.video_backbone.pos_drop.eval()
        model.video_backbone.features[:-1].eval()
        criterion.reset_queue()

        optimizer.zero_grad(set_to_none=True)
        sum_total, sum_ce, sum_con = 0.0, 0.0, 0.0
        correct, total_samples = 0, 0
        lam_actual = 0.0

        for step, (clips, labels) in enumerate(train_loader):
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if cfg.use_coral:
                    logits, z_proj, _ = model(clips, return_features=True)
                else:
                    logits = model(clips, return_features=False)
                    z_proj = None

                loss, stats = criterion(logits, z_proj, labels, epoch=epoch, total_epochs=cfg.epochs)
                loss_scaled = loss / float(accum)

            scaler.scale(loss_scaled).backward()

            if (step + 1) % accum == 0 or (step + 1) == num_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                if model_ema is not None:
                    model_ema.update(model)

            bs = labels.size(0)
            sum_total += stats["total"] * bs
            sum_ce += stats["ce"] * bs
            sum_con += stats["supcon"] * bs
            lam_actual = stats["lambda"]

            preds = torch.argmax(logits.detach(), dim=1)
            correct += (preds == labels).sum().item()
            total_samples += bs

        scheduler.step()

        train_total = sum_total / max(total_samples, 1)
        train_ce = sum_ce / max(total_samples, 1)
        train_con = sum_con / max(total_samples, 1)
        train_acc = (correct / max(total_samples, 1)) * 100.0

        val_raw = evaluate_validation(model, val_loader, device, cfg.num_classes, use_tta=cfg.use_tta)
        val_m = val_raw
        used_ema = False

        if model_ema is not None and epoch >= 3:
            model_ema.apply_shadow(model)
            val_ema = evaluate_validation(model, val_loader, device, cfg.num_classes, use_tta=cfg.use_tta)
            if _is_better(val_ema, val_raw["vid_macro_f1"], val_raw["clip_macro_f1"], val_raw["val_loss"]):
                val_m = val_ema
                used_ema = True
            else:
                model_ema.restore(model)

        elapsed = time.time() - t0
        marca = ""
        if _is_better(val_m, best_vid_f1, best_clip_f1, best_val_loss):
            best_vid_f1 = val_m["vid_macro_f1"]
            best_clip_f1 = val_m["clip_macro_f1"]
            best_val_loss = val_m["val_loss"]
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            marca = f"  <-- [MEJOR {'EMA' if used_ema else 'RAW'}]"

        if used_ema:
            model_ema.restore(model)

        print(
            f"Ep {epoch:02d}/{cfg.epochs} ({elapsed:5.1f}s) | "
            f"TrAcc:{train_acc:5.1f}% CE:{train_ce:.3f} Con:{train_con:.3f} λ:{lam_actual:.3f} || "
            f"ValLoss:{val_m['val_loss']:.3f} | ClipF1:{val_m['clip_macro_f1']:.4f} | "
            f"VidAcc:{val_m['vid_acc']:5.1f}% VidF1:{val_m['vid_macro_f1']:.4f}{marca}"
        )
        if marca:
            f1_str = " | ".join(f"{cfg.class_names[i]}: {val_m['vid_per_class_f1'][i]:.4f}" for i in range(cfg.num_classes))
            print(f"    -> F1 Video por clase: {f1_str}")

        history["epochs"].append(epoch)
        history["train_total_loss"].append(train_total)
        history["train_ce_loss"].append(train_ce)
        history["train_supcon_loss"].append(train_con)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_m["val_loss"])
        history["val_clip_acc"].append(val_m["clip_acc"])
        history["val_clip_macro_f1"].append(val_m["clip_macro_f1"])
        history["val_vid_acc"].append(val_m["vid_acc"])
        history["val_vid_macro_f1"].append(val_m["vid_macro_f1"])
        history["lambda_val"].append(lam_actual)
        history["epoch_seconds"].append(elapsed)

    history["best_epoch"] = best_epoch
    history["best_val_vid_macro_f1"] = best_vid_f1
    history["best_val_clip_macro_f1"] = best_clip_f1
    history["checkpoint_path"] = ckpt_path

    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    del model, model_ema, optimizer, scheduler, criterion
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"\n[OK] {experiment_name.upper()} finalizado | Mejor Época: {best_epoch} | "
        f"Vid Macro-F1: {best_vid_f1:.4f} | Clip Macro-F1: {best_clip_f1:.4f}"
    )
    return history, shared_cache


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento A/B Dual-Stream (Swin3D-B + SigLIP-2@384) + Residual CORAL")
    parser.add_argument("--mode", type=str, default="both", choices=["baseline", "coral", "both"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lt_ratio", type=float, default=None)
    args = parser.parse_args()

    base_cfg = ProjectConfig()
    if args.epochs is not None:
        base_cfg = replace(base_cfg, epochs=args.epochs)
    if args.lt_ratio is not None:
        base_cfg = replace(base_cfg, long_tail_ratio=args.lt_ratio)

    results = {}
    shared_cache = None

    if args.mode in ("baseline", "both"):
        results["baseline"], shared_cache = run_experiment(
            replace(base_cfg, use_coral=False), "baseline_vit3d", shared_cache=shared_cache
        )

    if args.mode in ("coral", "both"):
        results["coral"], shared_cache = run_experiment(
            replace(base_cfg, use_coral=True), "coral_vit3d", shared_cache=shared_cache
        )

    if "baseline" in results and "coral" in results:
        vb, vc = results["baseline"]["best_val_vid_macro_f1"], results["coral"]["best_val_vid_macro_f1"]
        cb, cc = results["baseline"]["best_val_clip_macro_f1"], results["coral"]["best_val_clip_macro_f1"]
        print("\n" + "=" * 94)
        print(" RESUMEN COMPARATIVO VALIDACIÓN (Swin3D-B@224 + SigLIP-2@384 | 0% LEAKAGE) ")
        print(f" Baseline Dual-Stream -> Vid Macro-F1: {vb:.4f} | Clip Macro-F1: {cb:.4f} (Ep {results['baseline']['best_epoch']})")
        print(f" CORAL Dual-Stream    -> Vid Macro-F1: {vc:.4f} | Clip Macro-F1: {cc:.4f} (Ep {results['coral']['best_epoch']})")
        print(f" Delta (CORAL - Base) -> Video: {vc - vb:+.4f} | Clip: {cc - cb:+.4f}")
        print("=" * 94)


if __name__ == "__main__":
    main()