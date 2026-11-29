"""Photometric normalization (log domain + Butterworth high-pass) and gradient domain."""

from __future__ import annotations

import cv2
import numpy as np


def butterworth_highpass(
    shape: tuple[int, int], cutoff_frac: float, order: int
) -> np.ndarray:
    """Centered 2-D Butterworth high-pass transfer function."""
    h, w = shape
    u = np.fft.fftfreq(h)[:, None]
    v = np.fft.fftfreq(w)[None, :]
    d = np.sqrt(u**2 + v**2)
    d[0, 0] = 1e-6
    return 1.0 / (1.0 + (cutoff_frac / d) ** (2 * order))


def butterworth_highpass_rfft(
    shape: tuple[int, int], cutoff_frac: float, order: int
) -> np.ndarray:
    """Half-spectrum float32 2-D Butterworth high-pass transfer function for rfft2."""
    h, w = shape
    u = np.fft.fftfreq(h)[:, None]
    v = np.fft.rfftfreq(w)[None, :]
    d = np.sqrt(u**2 + v**2)
    d[0, 0] = 1e-6
    return (1.0 / (1.0 + (cutoff_frac / d) ** (2 * order))).astype(np.float32)


def photometric_normalize(frame: np.ndarray, hp: np.ndarray) -> np.ndarray:
    """Homomorphic chain: log intensity -> FFT high-pass -> robust per-frame rescale.

    Multiplicative illumination becomes additive in log domain and lives at
    low spatial frequencies; the high-pass removes it while edges and texture
    (the anomaly signal) survive.
    """
    log_img = np.log(frame + 1e-4)
    spec = np.fft.fft2(log_img)
    filt = np.real(np.fft.ifft2(spec * hp))
    med = float(np.median(filt))
    s = float(np.percentile(np.abs(filt - med), 75)) + 1e-6
    return ((filt - med) / s).astype(np.float32)


def photometric_normalize_rfft(frame: np.ndarray, hp_r: np.ndarray) -> np.ndarray:
    """Fast real-FFT homomorphic normalization matching photometric_normalize."""
    log_img = np.log(frame + np.float32(1e-4))
    spec = np.fft.rfft2(log_img)
    filt = np.fft.irfft2(spec * hp_r, s=frame.shape)
    flat = filt.ravel()
    med = float(np.median(flat))
    s = float(np.percentile(np.abs(flat - med), 75)) + 1e-6
    return ((filt - med) / s).astype(np.float32)


def gradient_domain(frame: np.ndarray) -> np.ndarray:
    """Sobel gradient-magnitude map: invariant to global multiplicative intensity change."""
    gx = cv2.Sobel(frame, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(frame, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)
