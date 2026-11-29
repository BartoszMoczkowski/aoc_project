"""Dataset frame/clip discovery, image loading, and atomic file I/O helpers."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_clips(scenario_dir: Path, split: str) -> list[Path]:
    """Return sorted clip directories for one scenario/split."""
    split_dir = scenario_dir / split / "frames"
    if not split_dir.exists():
        raise FileNotFoundError(f"missing split dir: {split_dir}")
    return sorted(p for p in split_dir.iterdir() if p.is_dir())


def list_clip_files(clip_dir: Path) -> list[Path]:
    """Return sorted image files for one clip directory."""
    return sorted(f for f in clip_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)


def _resize_if_needed(img: np.ndarray, resize: int | None) -> np.ndarray:
    if resize is not None:
        h, w = img.shape[:2]
        if w != resize:
            img = cv2.resize(
                img,
                (resize, int(round(h * resize / w))),
                interpolation=cv2.INTER_AREA,
            )
    return img


def load_gray_frame(path: Path, resize: int | None = None) -> np.ndarray | None:
    """Load one grayscale image as float32 in [0, 1], resizing only if width differs."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = _resize_if_needed(img, resize)
    return img.astype(np.float32) / np.float32(255.0)


def load_bgr_frame(path: Path, resize: int | None = None) -> np.ndarray | None:
    """Load one BGR color image as float32 in [0, 1], resizing only if width differs."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = _resize_if_needed(img, resize)
    return img.astype(np.float32) / np.float32(255.0)


def iter_frames(clip_dir: Path, resize: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, gray-frame float32 in [0, 1]) for a clip, in sorted order."""
    for i, path in enumerate(list_clip_files(clip_dir)):
        img = load_gray_frame(path, resize)
        if img is None:
            continue
        yield i, img


def sample_clip_frames(
    clips: list[Path],
    loader: Callable[[Path], np.ndarray | None],
    min_frames: int,
    target_frames: int = 60,
    single_clip_threshold: int = 50,
    scenario: str = "",
) -> list[np.ndarray]:
    """Sample representative normal frames from the first clip or across clips."""
    sample: list[np.ndarray] = []
    files0 = list_clip_files(clips[0])
    if len(files0) >= single_clip_threshold:
        idxs = np.linspace(0, len(files0) - 1, min(target_frames, len(files0)), dtype=int)
        for idx in idxs:
            frame = loader(files0[int(idx)])
            if frame is not None:
                sample.append(frame)
    else:
        for clip in clips:
            for path in list_clip_files(clip):
                frame = loader(path)
                if frame is not None:
                    sample.append(frame)
                    if len(sample) >= target_frames:
                        break
            if len(sample) >= target_frames:
                break

    if len(sample) < min_frames:
        prefix = f"{scenario}: " if scenario else ""
        raise ValueError(f"{prefix}training stream too short ({len(sample)})")
    return sample


def _tmp_path_for(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}")


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    """Atomically write a NumPy .npy array via a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(path)
    try:
        with open(tmp, "wb") as f:
            np.save(f, arr)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_save_npz(path: Path, compressed: bool = False, **arrays) -> None:
    """Atomically write a NumPy .npz archive via a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(path)
    try:
        with open(tmp, "wb") as f:
            if compressed:
                np.savez_compressed(f, **arrays)
            else:
                np.savez(f, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, obj: dict) -> None:
    """Atomically write a JSON dictionary with indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(path)
    try:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_json_safe(path: Path) -> dict | None:
    """Read a JSON object safely, returning None if missing or malformed."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
