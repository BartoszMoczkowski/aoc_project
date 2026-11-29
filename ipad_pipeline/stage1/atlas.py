"""Solution A: phase-aligned GoldenAtlas (per-phase median gradient templates + MAD)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ipad_pipeline.common.io import atomic_save_npz
from ipad_pipeline.common.progress import ProgressBar
from ipad_pipeline.config import Stage1Config
from ipad_pipeline.frontend.photometric import gradient_domain


@dataclass
class GoldenAtlas:
    """Classical periodic memory storing per-phase median gradient maps and MAD bounds.

    templates : (P, H, W) per-phase median gradient-magnitude maps.
    mad       : (P, H, W) per-phase per-pixel MAD (allowed normal variation).
    period    : cycle length in frames.
    """

    templates: np.ndarray
    mad: np.ndarray
    period: int
    diagnostics: dict = field(default_factory=dict)
    _t_unit: np.ndarray = field(init=False, repr=False)
    _inv_mad: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.templates = np.ascontiguousarray(self.templates, dtype=np.float32)
        self.mad = np.ascontiguousarray(self.mad, dtype=np.float32)
        p = len(self.templates)
        t_flat = self.templates.reshape(p, -1)
        t_zero = t_flat - t_flat.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(t_zero, axis=1, keepdims=True) + np.float32(1e-12)
        self._t_unit = np.ascontiguousarray(t_zero / norms, dtype=np.float32)
        self._inv_mad = np.ascontiguousarray(np.float32(1.0) / self.mad, dtype=np.float32)

    @classmethod
    def load(cls, path: Path) -> GoldenAtlas:
        """Load a saved GoldenAtlas from an atlas.npz file."""
        with np.load(path) as data:
            return cls(
                np.array(data["templates"], dtype=np.float32),
                np.array(data["mad"], dtype=np.float32),
                int(data["period"]),
            )

    def save(self, path: Path) -> None:
        """Save templates, MAD maps, and canonical period atomically as atlas.npz."""
        atomic_save_npz(
            path,
            compressed=True,
            templates=self.templates,
            mad=self.mad,
            period=self.period,
        )

    @staticmethod
    def _compute_phase_stats(
        slab: np.ndarray, eps: float
    ) -> tuple[np.ndarray, np.ndarray]:
        med = np.median(slab, axis=0)
        mad = np.median(np.abs(slab - med), axis=0) + eps
        return med.astype(np.float32), mad.astype(np.float32)

    @staticmethod
    def _build_clip_signatures(
        grads: np.ndarray, valid_slices: list[tuple[int, int]], n_phases: int
    ) -> list[np.ndarray]:
        """Build compact (P, 64*64) unit-normalized phase signatures for each clip."""
        sigs: list[np.ndarray] = []
        for a, b in valid_slices:
            clip_g = grads[a:b]
            clip_len = b - a
            sig = np.empty((n_phases, 64 * 64), dtype=np.float32)
            for p in range(n_phases):
                lo = int(p * clip_len / n_phases)
                hi = max(int((p + 1) * clip_len / n_phases), lo + 1)
                mean_map = clip_g[lo:hi].mean(axis=0)
                small = cv2.resize(mean_map, (64, 64), interpolation=cv2.INTER_AREA)
                sig[p] = small.ravel()
            sig -= sig.mean(axis=1, keepdims=True)
            sig /= np.linalg.norm(sig, axis=1, keepdims=True) + np.float32(1e-12)
            sigs.append(sig)
        return sigs

    @staticmethod
    def _best_circular_shift(
        ref_sig: np.ndarray, sig: np.ndarray, n_phases: int
    ) -> tuple[int, float]:
        scores = [
            float(np.mean(np.sum(ref_sig * np.roll(sig, -s, axis=0), axis=1)))
            for s in range(n_phases)
        ]
        best_s = int(np.argmax(scores))
        return best_s, scores[best_s]

    @classmethod
    def analyze_clips(
        cls,
        grads: np.ndarray,
        clip_slices: list[tuple[int, int]],
        cfg: Stage1Config,
    ) -> dict:
        """Align training clips circularly in phase space and measure cycle consistency."""
        valid_slices = [(a, b) for a, b in clip_slices if b > a]
        if len(valid_slices) < cfg.min_cycles:
            return {
                "confident": False,
                "reason": f"only {len(valid_slices)} clips; need >= {cfg.min_cycles}",
            }

        lengths = [b - a for a, b in valid_slices]
        canonical_period = max(1, int(round(float(np.median(lengths)))))
        total_frames = sum(lengths)
        n_phases = min(
            canonical_period,
            cfg.max_phases,
            max(1, total_frames // cfg.min_frames_per_phase),
        )

        sigs = cls._build_clip_signatures(grads, valid_slices, n_phases)

        # Pass 1: align each clip circularly to clip 0
        ref_sig = sigs[0]
        shifts1 = [cls._best_circular_shift(ref_sig, sig, n_phases)[0] for sig in sigs]

        # Pass 2: consensus median signature + refined circular shifts
        rolled = np.median(
            np.stack(
                [np.roll(sig, -sh, axis=0) for sig, sh in zip(sigs, shifts1)], axis=0
            ),
            axis=0,
        ).astype(np.float32)
        rolled -= rolled.mean(axis=1, keepdims=True)
        rolled /= np.linalg.norm(rolled, axis=1, keepdims=True) + np.float32(1e-12)

        shifts: list[int] = []
        clip_nccs: list[float] = []
        for sig in sigs:
            best_s, best_ncc = cls._best_circular_shift(rolled, sig, n_phases)
            shifts.append(best_s)
            clip_nccs.append(best_ncc)

        median_ncc = float(np.median(clip_nccs))
        return {
            "canonical_period": canonical_period,
            "n_clips": len(valid_slices),
            "n_phases": n_phases,
            "median_cycle_ncc": median_ncc,
            "min_cycle_ncc": float(np.min(clip_nccs)),
            "max_cycle_ncc": float(np.max(clip_nccs)),
            "shifts": shifts,
            "confident": bool(median_ncc >= cfg.min_cycle_ncc),
        }

    @classmethod
    def _build_phases_parallel(
        cls,
        n_phases: int,
        height: int,
        width: int,
        compute_phase_fn,
        n_workers: int,
        pbar: ProgressBar | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        tmpl = np.empty((n_phases, height, width), dtype=np.float32)
        mad = np.empty((n_phases, height, width), dtype=np.float32)

        if n_workers > 1 and n_phases > 1:
            workers = min(n_workers, n_phases)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = [ex.submit(compute_phase_fn, p) for p in range(n_phases)]
                for fut in as_completed(futures):
                    p, med, m = fut.result()
                    tmpl[p] = med
                    mad[p] = m
                    if pbar is not None:
                        pbar.update(1)
        else:
            for p in range(n_phases):
                _, med, m = compute_phase_fn(p)
                tmpl[p] = med
                mad[p] = m
                if pbar is not None:
                    pbar.update(1)

        return tmpl, mad

    @classmethod
    def build_from_grads(
        cls,
        grads: np.ndarray,
        period: int,
        cfg: Stage1Config,
        pbar: ProgressBar | None = None,
    ) -> GoldenAtlas:
        """Build a golden-cycle atlas directly from a contiguous (N, H, W) gradient cube."""
        n_cycles = len(grads) // period
        if n_cycles < cfg.min_cycles:
            raise ValueError(f"only {n_cycles} cycles; need >= {cfg.min_cycles}")
        h, w = grads.shape[1], grads.shape[2]
        cube = grads[: n_cycles * period].reshape(n_cycles, period, h, w)
        n_phases = min(
            period,
            cfg.max_phases,
            max(1, (n_cycles * period) // cfg.min_frames_per_phase),
        )
        chunk = period / n_phases

        def _compute_phase(p: int) -> tuple[int, np.ndarray, np.ndarray]:
            lo = int(p * chunk)
            hi = max(int((p + 1) * chunk), lo + 1)
            slab = cube[:, lo:hi].reshape(-1, h, w)
            med, m = cls._compute_phase_stats(slab, cfg.eps)
            return p, med, m

        tmpl, mad = cls._build_phases_parallel(
            n_phases, h, w, _compute_phase, cfg.n_workers, pbar=pbar
        )
        return cls(
            tmpl,
            mad,
            period,
            {"n_cycles": n_cycles, "n_phases": n_phases, "chunk": chunk},
        )

    @classmethod
    def build_from_clips(
        cls,
        grads: np.ndarray,
        clip_slices: list[tuple[int, int]],
        cfg: Stage1Config,
        pbar: ProgressBar | None = None,
        cycle_diag: dict | None = None,
    ) -> GoldenAtlas:
        """Build a phase-aligned golden atlas by linearly time-warping each clip to P phases."""
        valid_slices = [(a, b) for a, b in clip_slices if b > a]
        if len(valid_slices) < cfg.min_cycles:
            raise ValueError(f"only {len(valid_slices)} cycles; need >= {cfg.min_cycles}")
        if cycle_diag is None or "shifts" not in cycle_diag:
            cycle_diag = cls.analyze_clips(grads, valid_slices, cfg)

        canonical_period = int(cycle_diag["canonical_period"])
        n_phases = int(cycle_diag["n_phases"])
        shifts = [int(s) for s in cycle_diag["shifts"]]
        h, w = grads.shape[1], grads.shape[2]

        def _compute_phase(p: int) -> tuple[int, np.ndarray, np.ndarray]:
            chunks = []
            for (a, b), sh in zip(valid_slices, shifts):
                clip_len = b - a
                src_p = (p + sh) % n_phases
                lo = int(src_p * clip_len / n_phases)
                hi = max(int((src_p + 1) * clip_len / n_phases), lo + 1)
                chunks.append(grads[a + lo : a + hi])
            slab = np.concatenate(chunks, axis=0)
            med, m = cls._compute_phase_stats(slab, cfg.eps)
            return p, med, m

        tmpl, mad = cls._build_phases_parallel(
            n_phases, h, w, _compute_phase, cfg.n_workers, pbar=pbar
        )
        return cls(
            tmpl,
            mad,
            canonical_period,
            {
                "n_cycles": len(valid_slices),
                "n_phases": n_phases,
                "median_cycle_ncc": float(cycle_diag["median_cycle_ncc"]),
            },
        )

    @classmethod
    def build(
        cls, norm_frames: list[np.ndarray], period: int, cfg: Stage1Config
    ) -> GoldenAtlas:
        """Build an atlas from already normalized + stabilized frames."""
        n_cycles = len(norm_frames) // period
        if n_cycles < cfg.min_cycles:
            raise ValueError(f"only {n_cycles} cycles; need >= {cfg.min_cycles}")
        usable = norm_frames[: n_cycles * period]
        h, w = usable[0].shape
        grads = np.empty((len(usable), h, w), dtype=np.float32)
        for i, frame in enumerate(usable):
            grads[i] = gradient_domain(frame)
        return cls.build_from_grads(grads, period, cfg)

    def match_phase(
        self, grad_map: np.ndarray, phase_pred: int, beam: int
    ) -> tuple[int, float]:
        """Beam-limited NCC search around the continuity-predicted phase."""
        n_phases = len(self.templates)
        best_p, best_s = phase_pred, -1.0
        gf = grad_map.ravel()
        gz = gf - gf.mean()
        gnorm = float(np.linalg.norm(gz)) + 1e-12
        for k in range(-beam, beam + 1):
            p = (phase_pred + k) % n_phases
            ncc = float(np.dot(self._t_unit[p], gz)) / gnorm
            if ncc > best_s:
                best_s, best_p = ncc, p
        return best_p, best_s

    def match_phase_full(self, grad_map: np.ndarray) -> tuple[int, float]:
        """Full-atlas NCC scan across all phases (used for cold start)."""
        gf = grad_map.ravel()
        gz = gf - gf.mean()
        gnorm = float(np.linalg.norm(gz)) + 1e-12
        nccs = (self._t_unit @ gz) / gnorm
        best_p = int(np.argmax(nccs))
        return best_p, float(nccs[best_p])

    def residual(
        self, grad_map: np.ndarray, phase: int, sat_c: float = 6.0
    ) -> tuple[np.ndarray, float]:
        """Phase-aligned, MAD-normalized residual map and saturated frame score s_A."""
        r = np.abs(grad_map - self.templates[phase]) * self._inv_mad[phase]
        r_sat = np.minimum(r, sat_c)
        return r, float(np.mean(r_sat))

    def residual_score(
        self,
        grad_map: np.ndarray,
        phase: int,
        sat_c: float = 6.0,
        buf: np.ndarray | None = None,
    ) -> float:
        """Fast scalar s_A using a preallocated buffer to avoid per-frame allocations."""
        if buf is None:
            buf = np.empty_like(grad_map, dtype=np.float32)
        np.subtract(grad_map, self.templates[phase], out=buf)
        np.abs(buf, out=buf)
        np.multiply(buf, self._inv_mad[phase], out=buf)
        np.minimum(buf, sat_c, out=buf)
        return float(np.mean(buf))
