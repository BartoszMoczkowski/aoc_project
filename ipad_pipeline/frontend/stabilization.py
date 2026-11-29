"""Jitter stabilization via motion-masked Enhanced Correlation Coefficient (ECC)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ipad_pipeline.config import FrontEndConfig, Stage1Config, Stage2Config

ECC_MODES = {
    "translation": cv2.MOTION_TRANSLATION,
    "euclidean": cv2.MOTION_EUCLIDEAN,
    "affine": cv2.MOTION_AFFINE,
}


@dataclass(frozen=True)
class AlignmentResult:
    """Outcome of aligning a single frame to the reference."""

    frame: np.ndarray
    warp: np.ndarray
    accepted: bool
    tx: float
    ty: float


class Stabilizer:
    """Registers every frame to a fixed reference via ECC alignment.

    Why ECC: the Enhanced Correlation Coefficient criterion is robust to the
    photometric distortion (illumination changes) present in IPAD, where plain
    Lucas-Kanade SSD alignment can diverge.

    Transparency: a warp whose translation exceeds cfg.ecc_max_warp, rotation
    exceeds cfg.ecc_max_angle_deg, or fails to improve static-background
    correlation is REJECTED (identity used instead).
    """

    def __init__(self, cfg: FrontEndConfig | Stage1Config | Stage2Config) -> None:
        self.cfg = cfg.to_frontend_config() if hasattr(cfg, "to_frontend_config") else cfg
        mode_key = self.cfg.ecc_motion_mode.lower()
        if mode_key not in ECC_MODES:
            raise ValueError(f"unsupported ecc_motion_mode: {self.cfg.ecc_motion_mode!r}")
        self._motion_type = ECC_MODES[mode_key]
        self.reference: np.ndarray | None = None
        self.motion_mask: np.ndarray | None = None  # 1 = background (use), 0 = ignore
        self._mask_u8: np.ndarray | None = None
        self._mask_bool: np.ndarray | None = None
        self._ref_bg_zero: np.ndarray | None = None
        self._ref_bg_norm: float = 1.0
        self._criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
        self.log: list[dict] = []

    def set_reference(
        self, ref_frame: np.ndarray, motion_mask: np.ndarray | None = None
    ) -> None:
        """Set the reference image and static-background mask (1 = keep, 0 = ignore)."""
        self.reference = ref_frame.astype(np.float32, copy=False)
        self.motion_mask = (
            motion_mask
            if motion_mask is not None
            else np.ones_like(ref_frame, dtype=np.uint8)
        )
        self._mask_u8 = (self.motion_mask * 255).astype(np.uint8)
        self._mask_bool = self.motion_mask.astype(bool)
        if np.any(self._mask_bool):
            ref_bg = self.reference[self._mask_bool]
            self._ref_bg_zero = ref_bg - ref_bg.mean()
            self._ref_bg_norm = float(np.linalg.norm(self._ref_bg_zero)) + 1e-12
        else:
            self._ref_bg_zero = None
            self._ref_bg_norm = 1.0

    def _background_correlation(self, frame: np.ndarray) -> float:
        """Pearson correlation against reference on the static background mask."""
        if self._mask_bool is None or self._ref_bg_zero is None:
            return 0.0
        f_bg = frame[self._mask_bool]
        fz = f_bg - f_bg.mean()
        fn = float(np.linalg.norm(fz)) + 1e-12
        return float(np.dot(self._ref_bg_zero, fz) / (self._ref_bg_norm * fn))

    def align_stateless(self, frame: np.ndarray) -> AlignmentResult:
        """Thread-safe ECC alignment returning an AlignmentResult."""
        assert self.reference is not None and self._mask_u8 is not None, (
            "call set_reference() first"
        )
        warp = np.eye(2, 3, dtype=np.float32)
        corr_before = self._background_correlation(frame)
        try:
            _, warp = cv2.findTransformECC(
                self.reference,
                frame,
                warp,
                self._motion_type,
                self._criteria,
                inputMask=self._mask_u8,
                gaussFiltSize=5,
            )
        except cv2.error:
            return AlignmentResult(frame, warp, False, float("nan"), float("nan"))

        tx, ty = float(warp[0, 2]), float(warp[1, 2])
        valid = abs(tx) <= self.cfg.ecc_max_warp and abs(ty) <= self.cfg.ecc_max_warp
        if valid and self._motion_type != cv2.MOTION_TRANSLATION:
            angle_deg = abs(
                math.degrees(math.atan2(float(warp[1, 0]), float(warp[0, 0])))
            )
            valid = angle_deg <= self.cfg.ecc_max_angle_deg
        if not valid:
            return AlignmentResult(
                frame, np.eye(2, 3, dtype=np.float32), False, tx, ty
            )

        h, w = frame.shape
        aligned = cv2.warpAffine(
            frame,
            warp,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if self._background_correlation(aligned) <= corr_before:
            return AlignmentResult(
                frame, np.eye(2, 3, dtype=np.float32), False, tx, ty
            )
        return AlignmentResult(aligned, warp, True, tx, ty)

    def align(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """Align a frame and append warp telemetry to self.log."""
        res = self.align_stateless(frame)
        if not math.isnan(res.tx):
            self.log.append({"tx": res.tx, "ty": res.ty, "accepted": res.accepted})
        return res.frame, res.warp, res.accepted


def build_motion_mask(
    frames_sample: list[np.ndarray],
    thresh: float | None = None,
    static_bg_frac: float = 0.55,
) -> np.ndarray:
    """Mask of static background pixels across the sample (1 = background, 0 = motion).

    Uses robust temporal spread (90th - 10th percentile). When thresh is None,
    selects the least-varying `static_bg_frac` fraction of pixels so residual
    noise/flicker never collapses the background mask.
    """
    stack = np.stack(frames_sample, axis=0)
    spread = np.percentile(stack, 90, axis=0) - np.percentile(stack, 10, axis=0)
    if thresh is not None:
        mask = (spread < thresh).astype(np.uint8)
    else:
        thr = float(np.quantile(spread, static_bg_frac))
        mask = (spread <= thr).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
