import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_WORKSPACE = os.path.dirname(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
import torch
import timm


RAW_CANDIDATES = [
    os.path.join(PARENT_WORKSPACE, "visioncomputacional", "data", "raw"),
    os.path.join(PROJECT_ROOT, "data", "raw"),
]
VIDEO_EXTS = (".avi", ".mp4", ".mkv", ".mov", ".mpeg")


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


def read_native_frames(video_path: str, num_frames: int = 8):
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


def read_fallback_384(vid_id: str, num_frames: int = 8):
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


def extract_2x2_tiles(frames_rgb, tile_frac: float = 0.58):
    """Divide cada cuadro nativo en 4 cuadrantes superpuestos (58%) para magnificar armas sin puntos ciegos."""
    tiles = []
    for img in frames_rgb:
        h, w = img.shape[:2]
        cw = min(w, max(64, int(w * tile_frac)))
        ch = min(h, max(64, int(h * tile_frac)))
        x1, y1 = max(0, w - cw), max(0, h - ch)
        tiles.append(img[0:ch, 0:cw])
        tiles.append(img[0:ch, x1:w])
        tiles.append(img[y1:h, 0:cw])
        tiles.append(img[y1:h, x1:w])
    return tiles


def motion_zoom_crops(frames_rgb, crop_frac: float = 0.58):
    n = len(frames_rgb)
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames_rgb]
    h, w = grays[0].shape
    cw, ch = min(w, max(64, int(w * crop_frac))), min(h, max(64, int(h * crop_frac)))
    ys_grid = np.linspace(0.0, h - 1.0, 48, dtype=np.float32)[:, None]
    xs_grid = np.linspace(0.0, w - 1.0, 48, dtype=np.float32)[None, :]

    crops = []
    for idx in range(n):
        prev_i = max(0, idx - 1) if idx > 0 else min(n - 1, idx + 1)
        diff = np.abs(grays[idx] - grays[prev_i])
        small = cv2.resize(diff, (48, 48), interpolation=cv2.INTER_AREA)
        mask = np.where(small >= max(np.percentile(small, 82), 6.0), small, 0.0)
        tot = float(mask.sum())
        cx = float((mask * xs_grid).sum() / tot) if tot > 1e-3 else w * 0.5
        cy = float((mask * ys_grid).sum() / tot) if tot > 1e-3 else h * 0.5
        x0 = int(np.clip(round(cx - cw * 0.5), 0, max(0, w - cw)))
        y0 = int(np.clip(round(cy - ch * 0.5), 0, max(0, h - ch)))
        crops.append(frames_rgb[idx][y0 : y0 + ch, x0 : x0 + cw])
    return crops


def load_timm_backbone(candidates, device):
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
    raise RuntimeError(f"No se pudo cargar ninguno de {candidates}: {last_err}")


@torch.no_grad()
def encode_images(model, frames_rgb, img_size, mean, std, device, with_flip: bool = False, chunk_size: int = 4):
    arr = [cv2.resize(f, (img_size, img_size), interpolation=cv2.INTER_AREA) for f in frames_rgb]
    x = torch.from_numpy(np.stack(arr, axis=0)).permute(0, 3, 1, 2).float() / 255.0
    fo_list, ff_list = [], []
    for s in range(0, x.shape[0], chunk_size):
        xb = x[s : s + chunk_size].to(device, non_blocking=True)
        xo = (xb - mean) / std
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            fo_list.append(model(xo).half().cpu())
            if with_flip:
                xf = (torch.flip(xb, dims=[-1]) - mean) / std
                ff_list.append(model(xf).half().cpu())
    fo = torch.cat(fo_list, dim=0)
    if with_flip:
        return torch.stack([fo, torch.cat(ff_list, dim=0)], dim=0)
    return fo


def main():
    t_all = time.time()
    cache_in = os.path.join(PROJECT_ROOT, "data", "tristream_features_cache.pt")
    if not os.path.exists(cache_in):
        raise FileNotFoundError(f"Falta {cache_in}.")

    raw_dir = next((p for p in RAW_CANDIDATES if os.path.exists(p)), None)
    if raw_dir is None:
        raise FileNotFoundError(f"No se encontró data/raw en {RAW_CANDIDATES}")

    blob = torch.load(cache_in, map_location="cpu", weights_only=False)
    video_ids = blob["video_ids"]
    raw_map = map_video_ids_to_raw(raw_dir)
    matched = sum(1 for vid in video_ids if vid in raw_map)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    print(f" EXTRACCIÓN HD v2: SO400M 2x2 TILES + DINOv2@518 | {len(video_ids)} VIDEOS ({matched} en data/raw) ")
    print("=" * 88)

    # 1. SigLIP-2 SO400M ya en caché local -> 24 cuadrantes HD por video (6 cuadros x 4 tiles)
    print("\n[1/2] Extrayendo 24 cuadrantes 2x2 HD con SigLIP-2 SO400M (desde caché local)...")
    t0 = time.time()
    so_candidates = [
        "vit_so400m_patch16_siglip_384.v2_webli",
        "vit_large_patch16_siglip_384.v2_webli",
        "vit_so400m_patch14_siglip_384.webli",
    ]
    so_model, so_name, so_size, so_mean, so_std = load_timm_backbone(so_candidates, device)
    print(f"      Activo: {so_name} | {so_size}x{so_size} | Dim={so_model.num_features}")

    so_tiles_list = []
    for i, vid in enumerate(video_ids, 1):
        frames6 = read_native_frames(raw_map[vid], 6) if vid in raw_map else read_fallback_384(vid, 6)
        tiles24 = extract_2x2_tiles(frames6, tile_frac=0.58)
        so_tiles_list.append(encode_images(so_model, tiles24, so_size, so_mean, so_std, device, with_flip=False, chunk_size=4))
        if i % 50 == 0 or i == len(video_ids):
            print(f"      SO400M 2x2 Tiles: {i}/{len(video_ids)} videos ({time.time() - t0:.1f}s)")

    so_tiles = torch.stack(so_tiles_list, dim=0)  # [N, 24, 1152]
    del so_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. DINOv2-Base-reg4 @ 518x518 (~345 MB, 1369 parches/cuadro -> geometría fina de objetos/armas)
    print("\n[2/2] Extrayendo DINOv2-Base-reg4@518 (8 cuadros completos + 8 zooms activos)...")
    t1 = time.time()
    dino_candidates = [
        "vit_base_patch14_reg4_dinov2.lvd142m",
        "vit_base_patch14_dinov2.lvd142m",
    ]
    dino_model, dino_name, dino_size, dino_mean, dino_std = load_timm_backbone(dino_candidates, device)
    print(f"      Activo: {dino_name} | {dino_size}x{dino_size} | Dim={dino_model.num_features}")

    dino_full_list, dino_zoom_list = [], []
    for i, vid in enumerate(video_ids, 1):
        frames8 = read_native_frames(raw_map[vid], 8) if vid in raw_map else read_fallback_384(vid, 8)
        crops8 = motion_zoom_crops(frames8, crop_frac=0.58)
        dino_full_list.append(encode_images(dino_model, frames8, dino_size, dino_mean, dino_std, device, with_flip=True, chunk_size=4))
        dino_zoom_list.append(encode_images(dino_model, crops8, dino_size, dino_mean, dino_std, device, with_flip=True, chunk_size=4))
        if i % 50 == 0 or i == len(video_ids):
            print(f"      DINOv2@518: {i}/{len(video_ids)} videos ({time.time() - t1:.1f}s)")

    dino_full = torch.stack(dino_full_list, dim=0)  # [N, 2, 8, 768]
    dino_zoom = torch.stack(dino_zoom_list, dim=0)  # [N, 2, 8, 768]
    del dino_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out_path = os.path.join(PROJECT_ROOT, "data", "stage2_hd_v2_cache.pt")
    torch.save({
        "video_ids": video_ids,
        "splits": blob["splits"],
        "labels": blob["labels"],
        "so400m_name": so_name,
        "so400m_tiles": so_tiles,
        "dino_name": dino_name,
        "dino_full": dino_full,
        "dino_zoom": dino_zoom,
    }, out_path)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print("\n" + "=" * 88)
    print(f"[OK] Caché HD v2 guardado: {out_path} ({mb:.1f} MB | {time.time() - t_all:.1f}s)")
    print("=" * 88)


if __name__ == "__main__":
    main()