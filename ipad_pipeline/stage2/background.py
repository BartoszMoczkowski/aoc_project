"""Background modeling and illumination-robust foreground distance for Stage 2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ipad_pipeline.common.io import (
    atomic_save_npz,
    load_bgr_frame,
    sample_clip_frames,
)
from ipad_pipeline.config import Stage2Config
from ipad_pipeline.frontend.photometric import (
    butterworth_highpass_rfft,
    photometric_normalize_rfft,
)
from ipad_pipeline.frontend.stabilization import Stabilizer, build_motion_mask


@dataclass(frozen=True)
class BackgroundModel:
    """Stabilized background model and adaptive foreground threshold for a scenario."""

    ref_norm: np.ndarray
    motion_mask: np.ndarray
    bg_bgr: np.ndarray
    bg_rg: np.ndarray
    bg_thr: float


def bgr_to_chromaticity(bgr: np.ndarray) -> np.ndarray:
    """Normalized chromaticity from the first two BGR channels for illumination invariance."""
    total = bgr.sum(axis=-1, keepdims=True) + np.float32(1e-4)
    return bgr[..., :2] / total


def foreground_distance_map(
    aligned_norm: np.ndarray,
    aligned_bgr: np.ndarray,
    bg: BackgroundModel | None = None,
    *,
    ref_norm: np.ndarray | None = None,
    bg_bgr: np.ndarray | None = None,
    bg_rg: np.ndarray | None = None,
) -> np.ndarray:
    """Illumination-robust foreground distance combining normalized intensity, colour, and chromaticity."""
    if bg is not None:
        ref_n = bg.ref_norm
        b_bgr = bg.bg_bgr
        b_rg = bg.bg_rg
    else:
        assert ref_norm is not None and bg_bgr is not None and bg_rg is not None
        ref_n, b_bgr, b_rg = ref_norm, bg_bgr, bg_rg

    rg = bgr_to_chromaticity(aligned_bgr)
    d_norm = np.minimum(np.abs(aligned_norm - ref_n), np.float32(5.0)) * np.float32(0.1)
    d_rg = np.linalg.norm(rg - b_rg, axis=-1) * np.float32(1.5)
    d_bgr = np.linalg.norm(aligned_bgr - b_bgr, axis=-1) * np.float32(0.5)
    return d_norm + d_rg + d_bgr


def load_or_build_background(
    scenario: str,
    train_clips: list[Path],
    ckpt_dir: Path,
    cfg: Stage2Config,
    cfg_hash: str,
) -> BackgroundModel:
    """Load cached stabilized background model or compute from sampled normal frames."""
    ref_path = ckpt_dir / "bg_ref.npz"
    if cfg.resume and ref_path.exists():
        try:
            with np.load(ref_path) as data:
                saved_hash = (
                    str(data["config_hash"].item()) if "config_hash" in data else ""
                )
                if saved_hash == cfg_hash:
                    return BackgroundModel(
                        ref_norm=np.array(data["ref_norm"], dtype=np.float32),
                        motion_mask=np.array(data["motion_mask"], dtype=np.uint8),
                        bg_bgr=np.array(data["bg_bgr"], dtype=np.float32),
                        bg_rg=np.array(data["bg_rg"], dtype=np.float32),
                        bg_thr=float(data["bg_thr"].item()),
                    )
        except Exception:
            pass

    sample_bgr = sample_clip_frames(
        train_clips,
        lambda p: load_bgr_frame(p, cfg.resize),
        min_frames=30,
        target_frames=60,
        single_clip_threshold=50,
        scenario=scenario,
    )

    h, w = sample_bgr[0].shape[:2]
    hp_r = butterworth_highpass_rfft((h, w), cfg.hp_cutoff_frac, cfg.hp_order)
    norm_sample = [
        photometric_normalize_rfft(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), hp_r)
        for b in sample_bgr
    ]
    ref_norm = np.median(np.stack(norm_sample, axis=0), axis=0).astype(np.float32)
    motion_mask = build_motion_mask(norm_sample, static_bg_frac=cfg.static_bg_frac)

    stabilizer = Stabilizer(cfg)
    stabilizer.set_reference(ref_norm, motion_mask)

    aligned_norms: list[np.ndarray] = []
    aligned_bgrs: list[np.ndarray] = []
    for bgr, norm in zip(sample_bgr, norm_sample):
        res = stabilizer.align_stateless(norm)
        if res.accepted:
            al_bgr = cv2.warpAffine(
                bgr,
                res.warp,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        else:
            al_bgr = bgr
        aligned_norms.append(res.frame)
        aligned_bgrs.append(al_bgr)

    bg_bgr = np.median(np.stack(aligned_bgrs, axis=0), axis=0).astype(np.float32)
    bg_rg = bgr_to_chromaticity(bg_bgr)
    dists = np.stack(
        [
            foreground_distance_map(
                an, ab, ref_norm=ref_norm, bg_bgr=bg_bgr, bg_rg=bg_rg
            )
            for an, ab in zip(aligned_norms, aligned_bgrs)
        ],
        axis=0,
    )
    bg_thr = max(0.12, float(np.quantile(dists, cfg.bg_quantile)))

    atomic_save_npz(
        ref_path,
        compressed=False,
        ref_norm=ref_norm,
        motion_mask=motion_mask,
        bg_bgr=bg_bgr,
        bg_rg=bg_rg,
        bg_thr=np.array(bg_thr, dtype=np.float32),
        config_hash=np.array(cfg_hash),
    )
    return BackgroundModel(
        ref_norm=ref_norm,
        motion_mask=motion_mask,
        bg_bgr=bg_bgr,
        bg_rg=bg_rg,
        bg_thr=bg_thr,
    )
