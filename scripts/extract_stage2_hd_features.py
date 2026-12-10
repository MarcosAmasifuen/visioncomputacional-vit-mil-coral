import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_WORKSPACE = os.path.dirname(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
from PIL import Image
import torch
import timm
from transformers import Owlv2Processor, Owlv2ForObjectDetection


RAW_CANDIDATES = [
    os.path.join(PARENT_WORKSPACE, "visioncomputacional", "data", "raw"),
    os.path.join(PROJECT_ROOT, "data", "raw"),
]
VIDEO_EXTS = (".avi", ".mp4", ".mkv", ".mov", ".mpeg")
OWL_MODEL_ID = "google/owlv2-base-patch16-ensemble"
OWL_HD_QUERIES = [
    "a handgun",
    "a pistol",
    "a revolver",
    "a rifle or shotgun",
    "a knife or blade",
    "a machete",
    "a baseball bat",
    "an iron pipe or baton",
    "a stick or club",
    "a weapon held in hand",
    "people fighting with bare hands",
    "a person punching or kicking",
    "people walking calmly",
    "a normal peaceful street scene",
]


def detect_class(rel_path: str):
    parts = [p.lower() for p in rel_path.replace("\\", "/").split("/")[:-1]]
    joined = " ".join(parts)
    if "weapon" in joined:
        return "Weaponized"
    if "normal" in joined or "non" in joined:
        return "Normal"
    if "violen" in joined:
        return "Violence"
    return None


def map_video_ids_to_raw(raw_dir: str):
    """Replica el mapeo exacto ClassName::stem de extract_16frames_384.py."""
    used_stems = {"Normal": set(), "Violence": set(), "Weaponized": set()}
    id_to_path = {}
    for root, _, files in os.walk(raw_dir):
        for fname in sorted(files):
            if not fname.lower().endswith(VIDEO_EXTS):
                continue
            full_path = os.path.join(root, fname)
            cls_name = detect_class(os.path.relpath(full_path, raw_dir))
            if cls_name is None:
                continue
            stem = os.path.splitext(fname)[0]
            if stem in used_stems[cls_name]:
                stem = f"{os.path.basename(root)}_{stem}"
            used_stems[cls_name].add(stem)
            id_to_path[f"{cls_name}::{stem}"] = full_path
    return id_to_path


def read_native_frames(video_path: str, num_frames: int = 12):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        return [np.zeros((384, 384, 3), dtype=np.uint8) for _ in range(num_frames)]
    idxs = np.round(np.linspace(0, len(frames) - 1, num_frames)).astype(int)
    return [cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in idxs]


def read_fallback_384(vid_id: str, num_frames: int = 12):
    cls_name, stem = vid_id.split("::", 1)
    folder = os.path.join(PROJECT_ROOT, "data", "processed_16f_384", cls_name)
    paths = [os.path.join(folder, f"{stem}_frame{i}.jpg") for i in range(16)]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        return [np.zeros((384, 384, 3), dtype=np.uint8) for _ in range(num_frames)]
    idxs = np.round(np.linspace(0, len(paths) - 1, num_frames)).astype(int)
    out = []
    for i in idxs:
        img = cv2.imread(paths[i])
        out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else np.zeros((384, 384, 3), dtype=np.uint8))
    return out


def motion_zoom_crops(frames_rgb, num_crops: int = 8, crop_frac: float = 0.60):
    """Recorta en resolución nativa el 60% centrado en la zona activa de movimiento."""
    n = len(frames_rgb)
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames_rgb]
    h, w = grays[0].shape
    cw, ch = max(64, int(w * crop_frac)), max(64, int(h * crop_frac))

    sel = np.round(np.linspace(0, n - 1, num_crops)).astype(int)
    crops = []
    ys_grid = np.linspace(0.0, h - 1.0, 48, dtype=np.float32)[:, None]
    xs_grid = np.linspace(0.0, w - 1.0, 48, dtype=np.float32)[None, :]

    for idx in sel:
        prev_i = max(0, idx - 1) if idx > 0 else min(n - 1, idx + 1)
        diff = np.abs(grays[idx] - grays[prev_i])
        small = cv2.resize(diff, (48, 48), interpolation=cv2.INTER_AREA)
        thr = np.percentile(small, 82)
        mask = np.where(small >= max(thr, 6.0), small, 0.0)
        total = float(mask.sum())
        if total > 1e-3:
            cx = float((mask * xs_grid).sum() / total)
            cy = float((mask * ys_grid).sum() / total)
        else:
            cx, cy = w * 0.5, h * 0.5

        x0 = int(np.clip(round(cx - cw * 0.5), 0, max(0, w - cw)))
        y0 = int(np.clip(round(cy - ch * 0.5), 0, max(0, h - ch)))
        crops.append(frames_rgb[idx][y0 : y0 + ch, x0 : x0 + cw])
    return crops


def create_siglip_so400m(device):
    candidates = [
        "vit_so400m_patch16_siglip_384.v2_webli",
        "vit_large_patch16_siglip_384.v2_webli",
        "vit_so400m_patch14_siglip_384.webli",
        "vit_so400m_patch14_siglip_384",
    ]
    last_err = None
    for name in candidates:
        try:
            model = timm.create_model(name, pretrained=True, num_classes=0).to(device).eval()
            dcfg = timm.data.resolve_model_data_config(model)
            img_size = int(dcfg["input_size"][-1])
            mean = torch.tensor(dcfg.get("mean", (0.5, 0.5, 0.5)), device=device).view(1, 3, 1, 1)
            std = torch.tensor(dcfg.get("std", (0.5, 0.5, 0.5)), device=device).view(1, 3, 1, 1)
            return model, name, img_size, mean, std
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"No se pudo cargar SigLIP-2 SO400M/Large: {last_err}")


@torch.no_grad()
def encode_images_in_chunks(model, frames_rgb, img_size, mean, std, device, chunk_size: int = 4):
    arr = [cv2.resize(f, (img_size, img_size), interpolation=cv2.INTER_AREA) for f in frames_rgb]
    x = torch.from_numpy(np.stack(arr, axis=0)).permute(0, 3, 1, 2).float() / 255.0
    fo_list, ff_list = [], []
    for s in range(0, x.shape[0], chunk_size):
        xb = x[s : s + chunk_size].to(device, non_blocking=True)
        xo = (xb - mean) / std
        xf = (torch.flip(xb, dims=[-1]) - mean) / std
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            fo_list.append(model(xo).half().cpu())
            ff_list.append(model(xf).half().cpu())
    return torch.stack([torch.cat(fo_list, dim=0), torch.cat(ff_list, dim=0)], dim=0)


def main():
    t_all = time.time()
    cache_in = os.path.join(PROJECT_ROOT, "data", "tristream_features_cache.pt")
    if not os.path.exists(cache_in):
        raise FileNotFoundError(f"Falta {cache_in}. Ejecuta antes extract_tristream_features.py.")

    raw_dir = next((p for p in RAW_CANDIDATES if os.path.exists(p)), None)
    if raw_dir is None:
        raise FileNotFoundError(f"No se encontró data/raw en {RAW_CANDIDATES}")

    blob = torch.load(cache_in, map_location="cpu", weights_only=False)
    video_ids = blob["video_ids"]
    raw_map = map_video_ids_to_raw(raw_dir)
    matched = sum(1 for vid in video_ids if vid in raw_map)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 86)
    print(f" EXTRACCIÓN HD NATIVA (ETAPA 2) | {len(video_ids)} VIDEOS ({matched}/{len(video_ids)} desde data/raw) ")
    print("=" * 86)

    # 1. SigLIP-2 SO400M@384 (12 cuadros completos + 8 recortes de zoom activo por video)
    print("\n[1/2] Cargando SigLIP-2 SO400M@384...")
    t0 = time.time()
    so_model, so_name, so_size, so_mean, so_std = create_siglip_so400m(device)
    print(f"      Modelo activo: {so_name} | Resolución: {so_size}x{so_size} | Dim: {so_model.num_features}")

    so_full_all, so_zoom_all = [], []
    for i, vid in enumerate(video_ids, 1):
        frames = read_native_frames(raw_map[vid], 12) if vid in raw_map else read_fallback_384(vid, 12)
        crops = motion_zoom_crops(frames, num_crops=8, crop_frac=0.60)
        so_full_all.append(encode_images_in_chunks(so_model, frames, so_size, so_mean, so_std, device, chunk_size=4))
        so_zoom_all.append(encode_images_in_chunks(so_model, crops, so_size, so_mean, so_std, device, chunk_size=4))
        if i % 50 == 0 or i == len(video_ids):
            print(f"      SigLIP-SO400M: {i}/{len(video_ids)} videos ({time.time() - t0:.1f}s)")

    so_full = torch.stack(so_full_all, dim=0)
    so_zoom = torch.stack(so_zoom_all, dim=0)
    del so_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. OWLv2 HD en resolución nativa (10 cuadros por video, 14 consultas de armas/pelea)
    print(f"\n[2/2] Extrayendo OWLv2 HD nativo ({OWL_MODEL_ID}, 10 cuadros/video)...")
    t1 = time.time()
    processor = Owlv2Processor.from_pretrained(OWL_MODEL_ID)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWL_MODEL_ID).to(device).eval()

    owl_all = []
    with torch.no_grad():
        for i, vid in enumerate(video_ids, 1):
            frames = read_native_frames(raw_map[vid], 10) if vid in raw_map else read_fallback_384(vid, 10)
            pils = [Image.fromarray(f) for f in frames]
            vid_scores = []
            for s in range(0, len(pils), 2):
                batch_p = pils[s : s + 2]
                inputs = processor(
                    text=[OWL_HD_QUERIES] * len(batch_p),
                    images=batch_p,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = owl_model(**inputs).logits.float()
                    probs = torch.sigmoid(logits)
                    top1 = probs.max(dim=1).values
                    top3 = probs.topk(k=3, dim=1).values.mean(dim=1)
                    vid_scores.append(torch.cat([top1, top3], dim=-1).cpu())
            owl_all.append(torch.cat(vid_scores, dim=0).half())
            if i % 40 == 0 or i == len(video_ids):
                print(f"      OWLv2-HD: {i}/{len(video_ids)} videos ({time.time() - t1:.1f}s)")

    owl_hd = torch.stack(owl_all, dim=0)
    del owl_model, processor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out_path = os.path.join(PROJECT_ROOT, "data", "stage2_hd_cache.pt")
    torch.save({
        "video_ids": video_ids,
        "splits": blob["splits"],
        "labels": blob["labels"],
        "so400m_name": so_name,
        "so400m_full": so_full,
        "so400m_zoom": so_zoom,
        "owl_hd": owl_hd,
        "owl_hd_queries": OWL_HD_QUERIES,
    }, out_path)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print("\n" + "=" * 86)
    print(f"[OK] Caché HD guardado: {out_path} ({mb:.1f} MB | {time.time() - t_all:.1f}s)")
    print("=" * 86)


if __name__ == "__main__":
    main()