import os
import sys
import time
from dataclasses import replace

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import timm
from torchvision.models.video import swin3d_b, Swin3D_B_Weights

try:
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
except ImportError as exc:
    raise ImportError("Falta 'transformers'. Ejecuta en la Terminal: pip install -U transformers") from exc

from configs.config import ProjectConfig
from data.coral_dataset import create_video_level_splits
from models.coral_vit import _create_semantic_backbone


OWL_MODEL_ID = "google/owlv2-base-patch16-ensemble"
OWL_QUERIES = [
    "a handgun",
    "a pistol",
    "a rifle",
    "a knife",
    "a machete",
    "a baseball bat",
    "a stick or club",
    "a weapon in hand",
    "people fighting",
    "a person punching or kicking",
    "a person walking calmly",
    "normal everyday scene",
]


def load_video_rgb(frame_paths, seq_length: int = 16):
    idxs = np.round(np.linspace(0, len(frame_paths) - 1, seq_length)).astype(int)
    frames = []
    for i in idxs:
        img = cv2.imread(frame_paths[i])
        if img is None:
            frames.append(np.zeros((384, 384, 3), dtype=np.uint8))
        else:
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames


def frames_to_tensor(frames_rgb, size: int) -> torch.Tensor:
    arr = [
        cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) if (f.shape[0] != size or f.shape[1] != size) else f
        for f in frames_rgb
    ]
    t = torch.from_numpy(np.stack(arr, axis=0)).permute(0, 3, 1, 2).float() / 255.0
    return t  # [T, 3, H, W]


@torch.no_grad()
def extract_swin3d(records, device):
    print("\n[1/4] Extrayendo Swin3D-B (Kinetics-400 + IN22K, Avg+Max 3D)...")
    t0 = time.time()
    model = swin3d_b(weights=Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1)

    feats = []
    for i, rec in enumerate(records, 1):
        x = frames_to_tensor(load_video_rgb(rec["paths"], 16), 224).to(device)
        x = x.permute(1, 0, 2, 3).unsqueeze(0)  # [1, 3, 16, 224, 224]
        x_pair = torch.cat([x, torch.flip(x, dims=[-1])], dim=0)
        x_pair = (x_pair - mean) / std

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            v = model.patch_embed(x_pair)
            v = model.pos_drop(v)
            v = model.features(v)
            v = model.norm(v).permute(0, 4, 1, 2, 3)
            out = torch.cat([v.mean(dim=(2, 3, 4)), v.amax(dim=(2, 3, 4))], dim=-1)  # [2, 2048]
        feats.append(out.half().cpu())
        if i % 100 == 0 or i == len(records):
            print(f"      Swin3D-B: {i}/{len(records)} videos ({time.time() - t0:.1f}s)")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.stack(feats, dim=0)  # [N, 2, 2048]


@torch.no_grad()
def extract_clip(records, device):
    print("\n[2/4] Extrayendo CLIP-ViT-B/16 (16 fotogramas, orig + flip)...")
    t0 = time.time()
    model = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True, num_classes=0).to(device).eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    feats = []
    for i, rec in enumerate(records, 1):
        x = frames_to_tensor(load_video_rgb(rec["paths"], 16), 224).to(device)
        x_orig = (x - mean) / std
        x_flip = (torch.flip(x, dims=[-1]) - mean) / std
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            f_o = model(x_orig)
            f_f = model(x_flip)
        feats.append(torch.stack([f_o, f_f], dim=0).half().cpu())  # [2, 16, 768]
        if i % 100 == 0 or i == len(records):
            print(f"      CLIP-ViT-B/16: {i}/{len(records)} videos ({time.time() - t0:.1f}s)")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.stack(feats, dim=0)  # [N, 2, 16, 768]


@torch.no_grad()
def extract_siglip(records, device):
    print("\n[3/4] Extrayendo SigLIP-2@384 (8 fotogramas clave, orig + flip)...")
    t0 = time.time()
    model, name = _create_semantic_backbone("vit_base_patch16_siglip_384.v2_webli", pretrained=True)
    model = model.to(device).eval()
    dcfg = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(dcfg.get("mean", (0.5, 0.5, 0.5)), device=device).view(1, 3, 1, 1)
    std = torch.tensor(dcfg.get("std", (0.5, 0.5, 0.5)), device=device).view(1, 3, 1, 1)
    print(f"      Modelo activo: {name}")

    feats = []
    for i, rec in enumerate(records, 1):
        x = frames_to_tensor(load_video_rgb(rec["paths"], 8), 384).to(device)
        x_orig = (x - mean) / std
        x_flip = (torch.flip(x, dims=[-1]) - mean) / std
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            f_o = model(x_orig)
            f_f = model(x_flip)
        feats.append(torch.stack([f_o, f_f], dim=0).half().cpu())  # [2, 8, 768]
        if i % 100 == 0 or i == len(records):
            print(f"      SigLIP-2@384: {i}/{len(records)} videos ({time.time() - t0:.1f}s)")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.stack(feats, dim=0)  # [N, 2, 8, 768]


@torch.no_grad()
def extract_owlv2(records, device):
    print(f"\n[4/4] Extrayendo Evidencia Localizada de Armas ({OWL_MODEL_ID}, 8 cuadros/video)...")
    t0 = time.time()
    processor = Owlv2Processor.from_pretrained(OWL_MODEL_ID)
    model = Owlv2ForObjectDetection.from_pretrained(OWL_MODEL_ID).to(device).eval()

    feats = []
    for i, rec in enumerate(records, 1):
        frames_pil = [Image.fromarray(f) for f in load_video_rgb(rec["paths"], 8)]
        vid_cues = []
        for s in range(0, 8, 2):
            batch_pil = frames_pil[s : s + 2]
            inputs = processor(
                text=[OWL_QUERIES] * len(batch_pil),
                images=batch_pil,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                outputs = model(**inputs)
                probs = torch.sigmoid(outputs.logits.float())  # [2, N_boxes, 12]
                top1 = probs.max(dim=1).values
                top3 = probs.topk(k=3, dim=1).values.mean(dim=1)
                vid_cues.append(torch.cat([top1, top3], dim=-1).cpu())  # [2, 24]

        feats.append(torch.cat(vid_cues, dim=0).half())  # [8, 24]
        if i % 40 == 0 or i == len(records):
            print(f"      OWLv2 Armas: {i}/{len(records)} videos ({time.time() - t0:.1f}s)")

    del model, processor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.stack(feats, dim=0)  # [N, 8, 24]


def main():
    cfg = replace(ProjectConfig(), cache_in_ram=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_v, val_v, test_v = create_video_level_splits(cfg)

    records = []
    for split_name, group in [("train", train_v), ("val", val_v), ("test", test_v)]:
        for vid_key, label, paths in group:
            records.append({"split": split_name, "video_id": vid_key, "label": int(label), "paths": paths})

    print("=" * 84)
    print(f" EXTRACCIÓN TRI-STREAM (0% DATA LEAKAGE) | {len(records)} VIDEOS ({len(train_v)}/{len(val_v)}/{len(test_v)}) ")
    print("=" * 84)

    swin = extract_swin3d(records, device)
    clip = extract_clip(records, device)
    siglip = extract_siglip(records, device)
    owl = extract_owlv2(records, device)

    out_path = os.path.join(PROJECT_ROOT, "data", "tristream_features_cache.pt")
    payload = {
        "splits": [r["split"] for r in records],
        "video_ids": [r["video_id"] for r in records],
        "labels": torch.tensor([r["label"] for r in records], dtype=torch.long),
        "swin": swin,
        "clip": clip,
        "siglip": siglip,
        "owl": owl,
        "owl_queries": OWL_QUERIES,
        "class_names": cfg.class_names,
    }
    torch.save(payload, out_path)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print("\n" + "=" * 84)
    print(f"[OK] Caché Tri-Stream guardado: {out_path} ({mb:.1f} MB)")
    print("=" * 84)


if __name__ == "__main__":
    main()