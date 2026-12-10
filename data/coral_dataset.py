import os
import time
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.model_selection import train_test_split

from configs.config import ProjectConfig
from data.transforms import SequenceTransform


def _parse_frame_index(filename: str) -> int:
    try:
        suffix = filename.rsplit("_frame", 1)[1]
        return int(os.path.splitext(suffix)[0])
    except (IndexError, ValueError):
        return 0


def scan_videos_by_class(root_dir: str, class_names: Tuple[str, ...]) -> Dict[int, Dict[str, List[str]]]:
    if not os.path.exists(root_dir):
        raise FileNotFoundError(
            f"No se encontró la carpeta de datos procesados en:\n{root_dir}\n"
            "Ejecuta scripts/extract_16frames_384.py o verifica 'data_dir' en configs/config.py."
        )

    videos_by_class: Dict[int, Dict[str, List[str]]] = {}
    for label, class_name in enumerate(class_names):
        class_dir = os.path.join(root_dir, class_name)
        video_map: Dict[str, List[str]] = defaultdict(list)

        if os.path.exists(class_dir):
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")) and "_frame" in fname:
                    vid_id = fname.rsplit("_frame", 1)[0]
                    video_map[vid_id].append(os.path.join(class_dir, fname))

        for vid_id in list(video_map.keys()):
            video_map[vid_id].sort(key=lambda p: _parse_frame_index(os.path.basename(p)))

        videos_by_class[label] = dict(video_map)

    return videos_by_class


def create_video_level_splits(
    cfg: ProjectConfig,
) -> Tuple[List[Tuple[str, int, List[str]]], List[Tuple[str, int, List[str]]], List[Tuple[str, int, List[str]]]]:
    videos_by_class = scan_videos_by_class(cfg.data_dir, cfg.class_names)

    all_entries, all_labels = [], []
    for label, video_map in videos_by_class.items():
        for vid_id, frame_paths in sorted(video_map.items()):
            if len(frame_paths) >= 8:
                all_entries.append((f"{cfg.class_names[label]}::{vid_id}", label, frame_paths))
                all_labels.append(label)

    if not all_entries:
        raise RuntimeError(f"No se encontraron videos válidos en {cfg.data_dir}.")

    temp_ratio = cfg.val_ratio + cfg.test_ratio
    train_videos, temp_videos, _, temp_labels = train_test_split(
        all_entries, all_labels, test_size=temp_ratio, stratify=all_labels, random_state=cfg.seed
    )

    relative_test = cfg.test_ratio / temp_ratio
    val_videos, test_videos = train_test_split(
        temp_videos, test_size=relative_test, stratify=temp_labels, random_state=cfg.seed
    )

    if cfg.long_tail_ratio is not None:
        rng = random.Random(cfg.seed)
        grouped = defaultdict(list)
        for item in train_videos:
            grouped[item[1]].append(item)

        n_max = max(len(v) for v in grouped.values())
        c_total = cfg.num_classes
        train_lt = []
        for cls_idx in range(c_total):
            vids = grouped[cls_idx]
            rng.shuffle(vids)
            target_n = max(2, int(n_max * (cfg.long_tail_ratio ** (cls_idx / max(c_total - 1, 1)))))
            train_lt.extend(vids[: min(len(vids), target_n)])
        train_videos = train_lt

    return train_videos, val_videos, test_videos


def preload_frames_cache(
    video_groups: List[List[Tuple[str, int, List[str]]]],
) -> Dict[str, bytes]:
    """Almacena los bytes JPEG en RAM (~250 MB en lugar de ~2.7 GB descomprimidos)."""
    t0 = time.time()
    unique_paths = set()
    for group in video_groups:
        for _, _, paths in group:
            unique_paths.update(paths)

    cache: Dict[str, bytes] = {}
    total_bytes = 0
    for path in unique_paths:
        if os.path.exists(path):
            with open(path, "rb") as f:
                raw = f.read()
            cache[path] = raw
            total_bytes += len(raw)

    mb = total_bytes / (1024 * 1024)
    print(f"[RAM Cache] {len(cache)} fotogramas JPEG precargados en {time.time() - t0:.1f}s ({mb:.1f} MB)")
    return cache


def _deterministic_views(n_frames: int, seq_length: int, num_views: int = 3) -> List[List[int]]:
    v0 = np.round(np.linspace(0, n_frames - 1, seq_length)).astype(int).tolist()
    v1 = np.round(np.linspace(0, max(0, n_frames - 2), seq_length)).astype(int).tolist()
    v2 = np.round(np.linspace(min(1, n_frames - 1), n_frames - 1, seq_length)).astype(int).tolist()
    return [v0, v1, v2][:num_views]


class CORALSequenceDataset(Dataset):
    def __init__(
        self,
        video_entries: List[Tuple[str, int, List[str]]],
        seq_length: int = 16,
        img_size: int = 384,
        is_train: bool = True,
        clips_per_train_video: int = 2,
        eval_temporal_views: int = 3,
        frame_cache: Optional[Dict[str, bytes]] = None,
    ):
        self.seq_length = seq_length
        self.img_size = img_size
        self.is_train = is_train
        self.transform = SequenceTransform(img_size=img_size, is_train=is_train)
        self.frame_cache = frame_cache

        self.samples: List[Tuple[List[str], Optional[List[int]]]] = []
        self.labels: List[int] = []
        self.video_ids: List[str] = []

        for vid_key, label, frame_paths in video_entries:
            if is_train:
                for _ in range(clips_per_train_video):
                    self.samples.append((frame_paths, None))
                    self.labels.append(label)
                    self.video_ids.append(vid_key)
            else:
                for view_indices in _deterministic_views(len(frame_paths), seq_length, eval_temporal_views):
                    self.samples.append((frame_paths, view_indices))
                    self.labels.append(label)
                    self.video_ids.append(vid_key)

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_train_indices(self, n_frames: int) -> List[int]:
        base = np.linspace(0, n_frames - 1, self.seq_length)
        jitter = np.random.randint(-1, 2, size=self.seq_length)
        indices = np.clip(np.round(base + jitter).astype(int), 0, n_frames - 1)
        indices.sort()
        return indices.tolist()

    def _read_rgb(self, path: str) -> np.ndarray:
        img = None
        if self.frame_cache is not None and path in self.frame_cache:
            buf = np.frombuffer(self.frame_cache[path], dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(path)

        if img is None:
            return np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int):
        frame_paths, fixed_indices = self.samples[idx]
        label = self.labels[idx]

        indices = self._sample_train_indices(len(frame_paths)) if fixed_indices is None else fixed_indices
        frames_rgb = [self._read_rgb(frame_paths[i]) for i in indices]

        clip_tensor = self.transform(frames_rgb)
        return clip_tensor, torch.tensor(label, dtype=torch.long)


class StratifiedBatchSampler(Sampler[List[int]]):
    def __init__(self, labels: List[int], samples_per_class: int = 2, seed: int = 42):
        self.labels = labels
        self.samples_per_class = samples_per_class
        self.seed = seed
        self.epoch = 0

        self.class_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            self.class_to_indices[lbl].append(idx)

        self.classes = sorted(self.class_to_indices.keys())
        self.batch_size = len(self.classes) * samples_per_class
        self.num_batches = max(1, len(labels) // self.batch_size)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        pools = {c: list(idxs) for c, idxs in self.class_to_indices.items()}
        pointers = {c: 0 for c in self.classes}
        for c in self.classes:
            rng.shuffle(pools[c])

        for _ in range(self.num_batches):
            batch = []
            for c in self.classes:
                pool = pools[c]
                ptr = pointers[c]
                selected = []
                while len(selected) < self.samples_per_class:
                    if ptr >= len(pool):
                        rng.shuffle(pool)
                        ptr = 0
                    selected.append(pool[ptr])
                    ptr += 1
                pointers[c] = ptr
                batch.extend(selected)
            rng.shuffle(batch)
            yield batch


def build_dataloaders(
    cfg: ProjectConfig,
    use_stratified_sampler: bool = False,
    frame_cache: Optional[Dict[str, bytes]] = None,
):
    train_vids, val_vids, test_vids = create_video_level_splits(cfg)

    set_train = {v[0] for v in train_vids}
    set_val = {v[0] for v in val_vids}
    set_test = {v[0] for v in test_vids}
    assert len(set_train & set_val) == 0, "Fuga detectada entre Train y Val"
    assert len(set_train & set_test) == 0, "Fuga detectada entre Train y Test"
    assert len(set_val & set_test) == 0, "Fuga detectada entre Val y Test"

    if frame_cache is None and cfg.cache_in_ram:
        frame_cache = preload_frames_cache([train_vids, val_vids, test_vids])

    train_ds = CORALSequenceDataset(
        train_vids,
        seq_length=cfg.seq_length,
        img_size=cfg.img_size,
        is_train=True,
        clips_per_train_video=cfg.clips_per_train_video,
        frame_cache=frame_cache,
    )
    val_ds = CORALSequenceDataset(
        val_vids,
        seq_length=cfg.seq_length,
        img_size=cfg.img_size,
        is_train=False,
        eval_temporal_views=cfg.eval_temporal_views,
        frame_cache=frame_cache,
    )
    test_ds = CORALSequenceDataset(
        test_vids,
        seq_length=cfg.seq_length,
        img_size=cfg.img_size,
        is_train=False,
        eval_temporal_views=cfg.eval_temporal_views,
        frame_cache=frame_cache,
    )

    if use_stratified_sampler:
        batch_sampler = StratifiedBatchSampler(
            train_ds.labels, samples_per_class=cfg.samples_per_class_in_batch, seed=cfg.seed
        )
        train_loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=cfg.num_workers, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)

    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    split_summary = {
        "train_videos": train_vids,
        "val_videos": val_vids,
        "test_videos": test_vids,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "frame_cache": frame_cache,
    }
    return train_loader, val_loader, test_loader, split_summary