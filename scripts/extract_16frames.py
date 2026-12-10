import os
import sys
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_WORKSPACE = os.path.dirname(PROJECT_ROOT)

RAW_CANDIDATES = [
    os.path.join(PARENT_WORKSPACE, "visioncomputacional", "data", "raw"),
    os.path.join(PROJECT_ROOT, "data", "raw"),
]
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed_16f")
NUM_FRAMES = 16
SAVE_SIZE = 256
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


def extract_uniform_frames(video_path: str, num_frames: int = 16, size: int = 256):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return []

    indices = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
    selected = []
    for idx in indices:
        resized = cv2.resize(frames[idx], (size, size), interpolation=cv2.INTER_AREA)
        selected.append(resized)
    return selected


def main():
    raw_dir = next((p for p in RAW_CANDIDATES if os.path.exists(p)), None)
    if raw_dir is None:
        raise FileNotFoundError(f"No se encontró la carpeta data/raw en: {RAW_CANDIDATES}")

    print(f"[*] Origen de videos crudos: {raw_dir}")
    print(f"[*] Destino 16 fotogramas  : {OUTPUT_DIR}")

    for cls_name in ("Normal", "Violence", "Weaponized"):
        os.makedirs(os.path.join(OUTPUT_DIR, cls_name), exist_ok=True)

    counts = {"Normal": 0, "Violence": 0, "Weaponized": 0}
    used_stems = {k: set() for k in counts}
    skipped = 0

    for root, _, files in os.walk(raw_dir):
        for fname in sorted(files):
            if not fname.lower().endswith(VIDEO_EXTS):
                continue

            full_path = os.path.join(root, fname)
            rel_path = os.path.relpath(full_path, raw_dir)
            cls_name = detect_class(rel_path)
            if cls_name is None:
                skipped += 1
                continue

            stem = os.path.splitext(fname)[0]
            if stem in used_stems[cls_name]:
                parent_tag = os.path.basename(root)
                stem = f"{parent_tag}_{stem}"
            used_stems[cls_name].add(stem)

            frames = extract_uniform_frames(full_path, num_frames=NUM_FRAMES, size=SAVE_SIZE)
            if len(frames) < NUM_FRAMES:
                skipped += 1
                continue

            out_cls_dir = os.path.join(OUTPUT_DIR, cls_name)
            for i, img in enumerate(frames):
                out_file = os.path.join(out_cls_dir, f"{stem}_frame{i}.jpg")
                cv2.imwrite(out_file, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            counts[cls_name] += 1

    total = sum(counts.values())
    print("\n" + "=" * 70)
    print(f"[OK] Extracción completada: {total} videos x {NUM_FRAMES} fotogramas ({total * NUM_FRAMES} imágenes)")
    print(f"     Desglose por clase -> {counts} | Omitidos: {skipped}")
    print("=" * 70)


if __name__ == "__main__":
    main()