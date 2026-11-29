"""Lightweight, zero-dependency ASCII progress bar writing to stderr."""

from __future__ import annotations

import math
import sys
import time


def format_duration(seconds: float) -> str:
    """Format seconds as MM:SS (or HH:MM:SS when >= 1 hour)."""
    if not math.isfinite(seconds) or seconds < 0:
        return "--:--"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


class ProgressBar:
    """Lightweight, zero-dependency ASCII progress bar writing to stderr."""

    def __init__(
        self,
        total: int,
        desc: str = "",
        unit: str = "frame",
        enabled: bool = True,
        width: int = 24,
        min_interval: float = 0.1,
    ) -> None:
        self.total = max(0, int(total))
        self.desc = desc
        self.unit = unit
        self.enabled = enabled
        self.width = width
        self.min_interval = min_interval
        self.current = 0
        self.postfix = ""
        self._start = time.monotonic()
        self._last_draw = 0.0
        self._max_len = 0
        self._closed = False
        self._rendered_final = False
        if self.enabled:
            self._render(force=True)

    def __enter__(self) -> ProgressBar:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def set_postfix(self, text: str) -> None:
        """Update status suffix shown on the right side of the bar."""
        self.postfix = text
        if self.enabled and not self._closed:
            self._render(force=False)

    def update(self, n: int = 1) -> None:
        """Advance progress by n units."""
        if n <= 0:
            return
        self.current = min(self.total, self.current + n) if self.total > 0 else self.current + n
        if self.enabled and not self._closed:
            is_final = self.total > 0 and self.current >= self.total
            self._render(force=is_final)
            if is_final:
                self._rendered_final = True

    def _render(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_draw) < self.min_interval:
            return
        self._last_draw = now
        if self.total > 0 and self.current >= self.total:
            self._rendered_final = True
        elapsed = max(0.0, now - self._start)
        rate = self.current / elapsed if elapsed > 1e-6 else 0.0

        if self.total > 0:
            frac = min(1.0, max(0.0, self.current / self.total))
            filled = int(round(self.width * frac))
            bar = "#" * filled + "-" * (self.width - filled)
            pct = f"{frac * 100:5.1f}%"
            counts = f"{self.current}/{self.total}"
            eta = (self.total - self.current) / rate if rate > 1e-9 else float("nan")
            eta_str = format_duration(eta)
        else:
            bar = "-" * self.width
            pct = "100.0%"
            counts = f"{self.current}/0"
            eta_str = "00:00"

        line = (
            f"{self.desc}: [{bar}] {pct} {counts} "
            f"[{format_duration(elapsed)}<{eta_str}, {rate:6.1f} {self.unit}/s]"
        )
        if self.postfix:
            line += f" | {self.postfix}"

        pad = max(0, self._max_len - len(line))
        self._max_len = max(self._max_len, len(line))
        sys.stderr.write("\r" + line + (" " * pad))
        sys.stderr.flush()

    def close(self) -> None:
        """Finalize and print trailing newline if enabled."""
        if self._closed:
            return
        self._closed = True
        if self.enabled:
            if not self._rendered_final:
                self._render(force=True)
            sys.stderr.write("\n")
            sys.stderr.flush()
