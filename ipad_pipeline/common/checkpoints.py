"""Per-clip checkpoint storage and scenario-level completion verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ipad_pipeline.common.io import atomic_save_npy, atomic_write_json, read_json_safe


class ClipCheckpointStore:
    """Manages per-clip .npy + .json checkpoints keyed by config_hash and file count."""

    def __init__(self, base_dir: Path, config_hash: str, enabled: bool = True) -> None:
        self.base_dir = base_dir
        self.config_hash = config_hash
        self.enabled = enabled

    def paths(self, clip_name: str) -> tuple[Path, Path]:
        """Return (npy_path, meta_json_path) for one clip."""
        return self.base_dir / f"{clip_name}.npy", self.base_dir / f"{clip_name}.json"

    def load_meta_if_valid(self, clip_name: str, expected_n_files: int) -> tuple[Path, dict] | None:
        """Return (npy_path, meta) if a valid checkpoint exists for this clip."""
        if not self.enabled:
            return None
        npy_path, meta_path = self.paths(clip_name)
        meta = read_json_safe(meta_path)
        if (
            meta is not None
            and meta.get("config_hash") == self.config_hash
            and meta.get("n_files") == expected_n_files
            and npy_path.exists()
        ):
            return npy_path, meta
        return None

    def load_if_valid(self, clip_name: str, expected_n_files: int) -> tuple[np.ndarray, dict] | None:
        """Load cached float32 array and metadata if checkpoint is valid."""
        hit = self.load_meta_if_valid(clip_name, expected_n_files)
        if hit is None:
            return None
        npy_path, meta = hit
        arr = np.load(npy_path).astype(np.float32, copy=False)
        return arr, meta

    def save(self, clip_name: str, array: np.ndarray, meta: dict) -> Path:
        """Save array and metadata atomically, injecting config_hash."""
        npy_path, meta_path = self.paths(clip_name)
        payload = {"config_hash": self.config_hash, **meta}
        atomic_save_npy(npy_path, array)
        atomic_write_json(meta_path, payload)
        return npy_path


def is_stage1_complete(out_dir: Path, cfg_hash: str) -> dict | None:
    """Return cached diagnostics if Stage 1 output is complete and compatible."""
    diag = read_json_safe(out_dir / "diagnostics.json")
    if diag is None or diag.get("config_hash") != cfg_hash:
        return None

    status = diag.get("status")
    if status == "PERIOD_NOT_CONFIDENT":
        return diag
    if status == "OK":
        required = ("atlas.npz", "train_scores.npy", "test_scores.npy")
        if all((out_dir / name).exists() for name in required):
            return diag
    return None


def is_stage2_complete(out_dir: Path, cfg_hash: str) -> dict | None:
    """Return cached diagnostics if Stage 2 output is complete and compatible."""
    diag = read_json_safe(out_dir / "diagnostics.json")
    if diag is None or diag.get("config_hash") != cfg_hash:
        return None
    if diag.get("status") != "OK":
        return None
    required = ("fsm.json", "train_scores.npy", "test_scores.npy", "subscores_test.npz")
    if all((out_dir / name).exists() for name in required):
        return diag
    return None
