"""Foreground blob detection, optical flow, and 14-D trajectory feature extraction."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ipad_pipeline.common.io import load_bgr_frame
from ipad_pipeline.common.parallel import ordered_map
from ipad_pipeline.common.progress import ProgressBar
from ipad_pipeline.config import Stage2Config
from ipad_pipeline.frontend.photometric import photometric_normalize_rfft
from ipad_pipeline.frontend.stabilization import Stabilizer
from ipad_pipeline.stage2.background import (
    BackgroundModel,
    bgr_to_chromaticity,
    foreground_distance_map,
)

FEATURE_NAMES = (
    "cx",
    "cy",
    "vx",
    "vy",
    "speed",
    "flow_mag",
    "area_norm",
    "aspect",
    "log_hu0",
    "log_hu1",
    "chrom_r",
    "chrom_g",
    "hsv_sat",
    "present",
)

KIN_IDX = [0, 1, 2, 3, 4, 5, 6]
ATT_IDX = [6, 7, 8, 9, 10, 11, 12]
FLOW_IDX = [4, 5]
PRESENT_IDX = 13

KIN_MAD_FLOORS = np.array(
    [0.03, 0.03, 0.005, 0.005, 0.005, 0.05, 0.02], dtype=np.float32
)
ATT_MAD_FLOORS = np.array(
    [0.02, 0.15, 0.25, 0.50, 0.02, 0.02, 0.04], dtype=np.float32
)


@dataclass(frozen=True)
class BlobCandidate:
    """Geometric and colour descriptors for one detected foreground blob."""

    cx: float
    cy: float
    area_norm: float
    aspect: float
    log_hu0: float
    log_hu1: float
    chrom_r: float
    chrom_g: float
    hsv_sat: float


@dataclass(frozen=True)
class FrameObservation:
    """Per-frame intermediate observation before sequential blob association."""

    candidates: list[BlobCandidate]
    gray_small: np.ndarray
    ecc_accepted: bool


def detect_frame_blobs(
    al_bgr: np.ndarray,
    fg_dist: np.ndarray,
    bg_thr: float,
    min_blob_area: int,
    open_kernel: np.ndarray,
    close_kernel: np.ndarray,
) -> list[BlobCandidate]:
    """Segment foreground blobs and compute descriptors for the top 3 largest candidates."""
    h, w = fg_dist.shape
    inv_w = np.float32(1.0 / max(1, w))
    inv_h = np.float32(1.0 / max(1, h))
    inv_hw = np.float32(1.0 / max(1, h * w))

    mask = (fg_dist > bg_thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    cnt, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if cnt <= 1:
        return []

    areas = stats[1:, cv2.CC_STAT_AREA]
    valid_ids = [
        1 + int(idx)
        for idx in np.argsort(areas)[::-1]
        if areas[idx] >= min_blob_area
    ][:3]
    if not valid_ids:
        return []

    rg = bgr_to_chromaticity(al_bgr)
    candidates: list[BlobCandidate] = []
    for cid in valid_ids:
        area = float(stats[cid, cv2.CC_STAT_AREA])
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        roi_mask = labels[y0 : y0 + bh, x0 : x0 + bw] == cid

        hu = cv2.HuMoments(cv2.moments(roi_mask.astype(np.uint8))).ravel()
        log_hu0 = float(-math.copysign(1.0, hu[0]) * math.log10(abs(hu[0]) + 1e-12))
        log_hu1 = float(-math.copysign(1.0, hu[1]) * math.log10(abs(hu[1]) + 1e-12))

        rg_roi = rg[y0 : y0 + bh, x0 : x0 + bw][roi_mask]
        bgr_roi = al_bgr[y0 : y0 + bh, x0 : x0 + bw][roi_mask]
        c_max = bgr_roi.max(axis=1)
        c_min = bgr_roi.min(axis=1)
        hsv_sat = float(np.median((c_max - c_min) / (c_max + np.float32(1e-4))))
        chrom_r = float(np.median(rg_roi[:, 0]))
        chrom_g = float(np.median(rg_roi[:, 1]))

        cx = float(centroids[cid][0] * inv_w)
        cy = float(centroids[cid][1] * inv_h)
        area_norm = float(math.sqrt(area * float(inv_hw)))
        aspect = float(bw / max(1, bh))
        candidates.append(
            BlobCandidate(
                cx=cx,
                cy=cy,
                area_norm=area_norm,
                aspect=aspect,
                log_hu0=log_hu0,
                log_hu1=log_hu1,
                chrom_r=chrom_r,
                chrom_g=chrom_g,
                hsv_sat=hsv_sat,
            )
        )
    return candidates


def select_tracked_blob(
    candidates: list[BlobCandidate],
    prev_cx: float,
    prev_cy: float,
    has_prev: bool,
) -> BlobCandidate:
    """Pick the candidate closest to the previous centroid with a mild area tie-breaker."""
    if has_prev and len(candidates) > 1:
        return min(
            candidates,
            key=lambda c: math.hypot(c.cx - prev_cx, c.cy - prev_cy) - 0.15 * c.area_norm,
        )
    return candidates[0]


def compute_farneback_magnitude(
    prev_small: np.ndarray, curr_small: np.ndarray
) -> float:
    """Mean Farneback optical flow magnitude between two 64x64 grayscale frames."""
    flow = cv2.calcOpticalFlowFarneback(
        prev_small,
        curr_small,
        None,
        pyr_scale=0.5,
        levels=2,
        winsize=9,
        iterations=2,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    return float(np.mean(np.hypot(flow[..., 0], flow[..., 1])))


def compute_smoothed_velocities(
    cx: np.ndarray, cy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute finite-difference (vx, vy, speed) after mild 5-frame trajectory smoothing."""
    n = len(cx)
    if n >= 5:
        kernel = np.ones(5, dtype=np.float32) / np.float32(5.0)
        cx_s = np.convolve(np.pad(cx, 2, mode="edge"), kernel, mode="valid")
        cy_s = np.convolve(np.pad(cy, 2, mode="edge"), kernel, mode="valid")
    else:
        cx_s, cy_s = cx, cy

    vx = np.gradient(cx_s).astype(np.float32) if n >= 2 else np.zeros(n, dtype=np.float32)
    vy = np.gradient(cy_s).astype(np.float32) if n >= 2 else np.zeros(n, dtype=np.float32)
    speed = np.hypot(vx, vy)
    return vx, vy, speed


def assemble_clip_feature_matrix(observations: list[FrameObservation]) -> np.ndarray:
    """Associate blobs sequentially and build the (N, 14) feature matrix for a clip."""
    n = len(observations)
    if n == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)

    feats = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    prev_cx, prev_cy = 0.5, 0.5
    has_prev = False
    prev_small = observations[0].gray_small

    for t, obs in enumerate(observations):
        if t > 0:
            feats[t, 5] = compute_farneback_magnitude(prev_small, obs.gray_small)
        prev_small = obs.gray_small

        if obs.candidates:
            chosen = select_tracked_blob(obs.candidates, prev_cx, prev_cy, has_prev)
            prev_cx, prev_cy = chosen.cx, chosen.cy
            has_prev = True
            feats[t, 0] = chosen.cx
            feats[t, 1] = chosen.cy
            feats[t, 6] = chosen.area_norm
            feats[t, 7] = chosen.aspect
            feats[t, 8] = chosen.log_hu0
            feats[t, 9] = chosen.log_hu1
            feats[t, 10] = chosen.chrom_r
            feats[t, 11] = chosen.chrom_g
            feats[t, 12] = chosen.hsv_sat
            feats[t, 13] = 1.0
        else:
            feats[t, 0] = prev_cx
            feats[t, 1] = prev_cy
            feats[t, 7] = 1.0
            feats[t, 10] = 0.333
            feats[t, 11] = 0.333
            feats[t, 13] = 0.0

    vx, vy, speed = compute_smoothed_velocities(feats[:, 0], feats[:, 1])
    feats[:, 2] = vx
    feats[:, 3] = vy
    feats[:, 4] = speed
    if n >= 2:
        feats[0, 5] = feats[1, 5]
    return feats


def extract_clip_features(
    clip_files: list[Path],
    stabilizer: Stabilizer,
    hp_r: np.ndarray,
    bg: BackgroundModel,
    cfg: Stage2Config,
    pbar: ProgressBar | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> tuple[np.ndarray, int]:
    """Extract (N, 14) deterministic blob+kinematic+flow features for one clip."""
    h, w = bg.ref_norm.shape
    open_k = np.ones((3, 3), dtype=np.uint8)
    close_k = np.ones((5, 5), dtype=np.uint8)

    def _process_one(path: Path) -> FrameObservation | None:
        bgr = load_bgr_frame(path, cfg.resize)
        if bgr is None:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        norm = photometric_normalize_rfft(gray, hp_r)
        res = stabilizer.align_stateless(norm)
        if res.accepted:
            al_bgr = cv2.warpAffine(
                bgr,
                res.warp,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            al_gray = cv2.cvtColor(al_bgr, cv2.COLOR_BGR2GRAY)
        else:
            al_bgr = bgr
            al_gray = gray

        gray_small = cv2.resize(
            np.clip(al_gray * np.float32(255.0), 0.0, 255.0).astype(np.uint8),
            (64, 64),
            interpolation=cv2.INTER_AREA,
        )
        fg_dist = foreground_distance_map(res.frame, al_bgr, bg)
        candidates = detect_frame_blobs(
            al_bgr, fg_dist, bg.bg_thr, cfg.min_blob_area, open_k, close_k
        )
        return FrameObservation(
            candidates=candidates,
            gray_small=gray_small,
            ecc_accepted=res.accepted,
        )

    observations: list[FrameObservation] = []
    ecc_ok = 0

    for obs in ordered_map(
        _process_one, clip_files, executor=executor, n_workers=cfg.n_workers
    ):
        if obs is not None:
            observations.append(obs)
            if obs.ecc_accepted:
                ecc_ok += 1
        if pbar is not None:
            pbar.update(1)

    return assemble_clip_feature_matrix(observations), ecc_ok
