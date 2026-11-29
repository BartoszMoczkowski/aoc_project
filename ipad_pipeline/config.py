"""Configuration dataclasses and deterministic config hashing for IPAD."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass

# Only the four real IPAD scenarios are processed in this pipeline.
SCENARIOS = ["R01", "R02", "R03", "R04"]

# Real-world counterparts used for migration reporting (S01-S04 <-> R01-R04).
REAL_TO_SYNTH_MAP = {"R01": "S01", "R02": "S02", "R03": "S03", "R04": "S04"}

STAGE1_ALGO_CONFIG_KEYS = (
    "resize",
    "ecc_max_warp",
    "ecc_motion_mode",
    "ecc_max_angle_deg",
    "static_bg_frac",
    "hp_cutoff_frac",
    "hp_order",
    "min_cycles",
    "min_cycle_ncc",
    "max_phases",
    "min_frames_per_phase",
    "phase_beam",
    "sat_c",
    "eps",
    "target_fpr",
)

STAGE2_ALGO_CONFIG_KEYS = (
    "resize",
    "ecc_max_warp",
    "ecc_motion_mode",
    "ecc_max_angle_deg",
    "static_bg_frac",
    "hp_cutoff_frac",
    "hp_order",
    "n_states",
    "min_blob_area",
    "bg_quantile",
    "dwell_tol_factor",
    "smooth_window",
    "sat_z",
    "fusion_alpha_a",
    "fusion_alpha_l",
    "target_fpr",
)


def compute_config_hash(cfg: object, keys: tuple[str, ...]) -> str:
    """Return a deterministic 16-char SHA-256 hash over algorithm-affecting fields."""
    raw = asdict(cfg)  # type: ignore[arg-type]
    algo_cfg = {k: raw[k] for k in keys}
    payload = json.dumps(algo_cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class FrontEndConfig:
    """Shared parameters for frame resizing, ECC stabilization, and photometric filtering."""

    resize: int | None = 256
    ecc_max_warp: float = 12.0
    ecc_motion_mode: str = "euclidean"
    ecc_max_angle_deg: float = 5.0
    static_bg_frac: float = 0.55
    hp_cutoff_frac: float = 0.06
    hp_order: int = 2


@dataclass
class Stage1Config:
    """All tunable knobs of Stage 1 (front-end + Solution A golden-cycle atlas)."""

    dataset_root: str = "./IPAD"
    out_dir: str = "./stage1_out"
    resize: int | None = 256
    ecc_max_warp: float = 12.0
    ecc_motion_mode: str = "euclidean"
    ecc_max_angle_deg: float = 5.0
    static_bg_frac: float = 0.55
    hp_cutoff_frac: float = 0.06
    hp_order: int = 2
    min_cycles: int = 3
    min_cycle_ncc: float = 0.35
    max_phases: int = 128
    min_frames_per_phase: int = 30
    phase_beam: int = 4
    sat_c: float = 6.0
    eps: float = 1e-3
    target_fpr: float = 0.005
    n_workers: int = min(8, os.cpu_count() or 1)
    resume: bool = True
    keep_checkpoints: bool = False
    show_progress: bool = True

    def config_hash(self) -> str:
        """Deterministic 16-char hash of Stage 1 algorithm-affecting config fields."""
        return compute_config_hash(self, STAGE1_ALGO_CONFIG_KEYS)

    def to_frontend_config(self) -> FrontEndConfig:
        """Extract the shared front-end subset."""
        return FrontEndConfig(
            resize=self.resize,
            ecc_max_warp=self.ecc_max_warp,
            ecc_motion_mode=self.ecc_motion_mode,
            ecc_max_angle_deg=self.ecc_max_angle_deg,
            static_bg_frac=self.static_bg_frac,
            hp_cutoff_frac=self.hp_cutoff_frac,
            hp_order=self.hp_order,
        )


@dataclass
class Stage2Config:
    """All tunable knobs of Stage 2 (Solution C tracking + FSM + Stage 1/2 fusion)."""

    dataset_root: str = "./IPAD"
    stage1_dir: str = "./stage1_out"
    out_dir: str = "./stage2_out"
    resize: int | None = 256
    ecc_max_warp: float = 12.0
    ecc_motion_mode: str = "euclidean"
    ecc_max_angle_deg: float = 5.0
    static_bg_frac: float = 0.55
    hp_cutoff_frac: float = 0.06
    hp_order: int = 2
    n_states: int = 16
    min_blob_area: int = 25
    bg_quantile: float = 0.90
    dwell_tol_factor: float = 1.25
    smooth_window: int = 15
    sat_z: float = 8.0
    fusion_alpha_a: float = 0.5
    fusion_alpha_l: float = 0.5
    target_fpr: float = 0.005
    n_workers: int = min(8, os.cpu_count() or 1)
    resume: bool = True
    keep_checkpoints: bool = False
    show_progress: bool = True

    def config_hash(self) -> str:
        """Deterministic 16-char hash of Stage 2 algorithm-affecting config fields."""
        return compute_config_hash(self, STAGE2_ALGO_CONFIG_KEYS)

    def to_frontend_config(self) -> FrontEndConfig:
        """Extract the shared front-end subset."""
        return FrontEndConfig(
            resize=self.resize,
            ecc_max_warp=self.ecc_max_warp,
            ecc_motion_mode=self.ecc_motion_mode,
            ecc_max_angle_deg=self.ecc_max_angle_deg,
            static_bg_frac=self.static_bg_frac,
            hp_cutoff_frac=self.hp_cutoff_frac,
            hp_order=self.hp_order,
        )
