"""Period estimation via AutoPeriod-style periodogram + autocorrelation validation."""

from __future__ import annotations

import numpy as np

from ipad_pipeline.frontend.photometric import gradient_domain


def motion_energy_signal(frames: list[np.ndarray]) -> np.ndarray:
    """1-D scalar signal: mean gradient magnitude per frame."""
    return np.array([float(np.mean(gradient_domain(f))) for f in frames])


def autocorrelation(signal: np.ndarray) -> np.ndarray:
    """Normalized autocorrelation for lags 0..len(signal)-1 (FFT-based)."""
    x = signal - signal.mean()
    n = len(x)
    spec = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(spec * np.conjugate(spec))[:n]
    return ac / (ac[0] + 1e-12)


def estimate_period(signal: np.ndarray, min_period: int = 8) -> tuple[int | None, dict]:
    """AutoPeriod-style hybrid: periodogram peaks validated by autocorrelation.

    Returns (period_frames or None, diagnostics). If no confident peak exists,
    period=None so the caller can fall back or report PERIOD_NOT_CONFIDENT.
    """
    t = np.arange(len(signal))
    x = signal - np.polyval(np.polyfit(t, signal, 1), t)
    n = len(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0)
    valid = (freqs > 0) & (freqs <= 1.0 / min_period)
    if not np.any(valid):
        return None, {"reason": "signal too short"}

    idx = int(np.argmax(spec[valid]))
    f0 = float(freqs[valid][idx])
    period = int(round(1.0 / f0))

    ac = autocorrelation(x)
    if period >= len(ac):
        return None, {"reason": "period exceeds signal length"}

    prominence = float(spec[valid][idx] / (np.mean(spec[valid]) + 1e-12))
    acf_peak = float(ac[period])
    confident = (prominence > 5.0) and (acf_peak > 0.3)
    diag = {
        "period": period,
        "spectral_prominence": prominence,
        "acf_at_period": acf_peak,
        "confident": confident,
    }
    return (period if confident else None), diag
