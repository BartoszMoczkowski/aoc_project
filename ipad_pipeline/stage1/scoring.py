"""Clip gradient preprocessing and phase-continuity GoldenAtlas scoring."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ipad_pipeline.common.io import load_gray_frame
from ipad_pipeline.common.parallel import ordered_map
from ipad_pipeline.common.progress import ProgressBar
from ipad_pipeline.config import Stage1Config
from ipad_pipeline.frontend.photometric import (
    gradient_domain,
    photometric_normalize_rfft,
)
from ipad_pipeline.frontend.stabilization import Stabilizer
from ipad_pipeline.stage1.atlas import GoldenAtlas


def process_clip_to_grads(
    clip_files: list[Path],
    stabilizer: Stabilizer,
    hp_r: np.ndarray,
    resize: int | None,
    n_workers: int,
    pbar: ProgressBar | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> tuple[np.ndarray, int]:
    """Load, photometrically normalize, stabilize, and compute gradients for one clip."""

    def _process_one(path: Path) -> tuple[np.ndarray, bool] | None:
        frame = load_gray_frame(path, resize)
        if frame is None:
            return None
        norm = photometric_normalize_rfft(frame, hp_r)
        res = stabilizer.align_stateless(norm)
        grad = gradient_domain(res.frame)
        return grad, res.accepted

    results: list[tuple[np.ndarray, bool]] = []
    ecc_ok = 0

    for item in ordered_map(_process_one, clip_files, executor=executor, n_workers=n_workers):
        if item is not None:
            results.append(item)
            if item[1]:
                ecc_ok += 1
        if pbar is not None:
            pbar.update(1)

    if not results:
        h, w = stabilizer.reference.shape if stabilizer.reference is not None else (0, 0)
        return np.empty((0, h, w), dtype=np.float32), 0

    h, w = results[0][0].shape
    grads = np.empty((len(results), h, w), dtype=np.float32)
    for idx, (grad, _) in enumerate(results):
        grads[idx] = grad
    return grads, ecc_ok


def score_grad_stream(
    atlas: GoldenAtlas,
    grads: np.ndarray,
    cfg: Stage1Config,
    pbar: ProgressBar | None = None,
) -> np.ndarray:
    """Phase-continuity scoring of a precomputed (N, H, W) gradient array."""
    n = len(grads)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    scores = np.empty(n, dtype=np.float32)
    buf = np.empty(grads[0].shape, dtype=np.float32)
    n_phases = len(atlas.templates)
    phase_step = n_phases / max(1, atlas.period)
    phase_f = 0.0

    for i in range(n):
        g = grads[i]
        if i == 0:
            phase, _ = atlas.match_phase_full(g)
            phase_f = float(phase)
        else:
            phase_f = (phase_f + phase_step) % n_phases
            pred = int(round(phase_f)) % n_phases
            phase, _ = atlas.match_phase(g, pred, cfg.phase_beam)
            delta = ((phase - phase_f + n_phases / 2.0) % n_phases) - n_phases / 2.0
            if abs(delta) >= 1.0:
                phase_f = (phase_f + delta) % n_phases
        scores[i] = atlas.residual_score(g, phase, sat_c=cfg.sat_c, buf=buf)
        if pbar is not None:
            pbar.update(1)
    return scores


def score_frame_stream(
    atlas: GoldenAtlas, frames: list[np.ndarray], cfg: Stage1Config
) -> np.ndarray:
    """Phase-continuity scoring of one aligned+normalized frame stream."""
    if not frames:
        return np.empty(0, dtype=np.float32)
    h, w = frames[0].shape
    grads = np.empty((len(frames), h, w), dtype=np.float32)
    for i, frame in enumerate(frames):
        grads[i] = gradient_domain(frame)
    return score_grad_stream(atlas, grads, cfg)
