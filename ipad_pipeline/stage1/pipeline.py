"""Stage 1 pipeline orchestration for a single IPAD real scenario (R01-R04)."""

from __future__ import annotations

import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ipad_pipeline.common.checkpoints import ClipCheckpointStore, is_stage1_complete
from ipad_pipeline.common.io import (
    atomic_save_npy,
    atomic_save_npz,
    atomic_write_json,
    list_clip_files,
    list_clips,
    load_gray_frame,
    read_json_safe,
    sample_clip_frames,
)
from ipad_pipeline.common.parallel import OpenCVThreadPool
from ipad_pipeline.common.progress import ProgressBar
from ipad_pipeline.config import Stage1Config
from ipad_pipeline.frontend.periodicity import estimate_period
from ipad_pipeline.frontend.photometric import (
    butterworth_highpass_rfft,
    photometric_normalize_rfft,
)
from ipad_pipeline.frontend.stabilization import Stabilizer, build_motion_mask
from ipad_pipeline.stage1.atlas import GoldenAtlas
from ipad_pipeline.stage1.scoring import process_clip_to_grads, score_grad_stream


def load_or_build_reference(
    scenario: str,
    train_clips: list[Path],
    ckpt_dir: Path,
    cfg: Stage1Config,
    cfg_hash: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached normalized median reference + adaptive motion mask, or compute them."""
    ref_path = ckpt_dir / "reference.npz"
    if cfg.resume and ref_path.exists():
        try:
            with np.load(ref_path) as data:
                saved_hash = (
                    str(data["config_hash"].item()) if "config_hash" in data else ""
                )
                if saved_hash == cfg_hash:
                    return (
                        np.array(data["reference"], dtype=np.float32),
                        np.array(data["motion_mask"], dtype=np.uint8),
                    )
        except Exception:
            pass

    total_train_files = sum(len(list_clip_files(c)) for c in train_clips)
    if total_train_files < 50:
        raise ValueError(f"{scenario}: training stream too short ({total_train_files})")

    sample_raw = sample_clip_frames(
        train_clips,
        lambda p: load_gray_frame(p, cfg.resize),
        min_frames=50,
        target_frames=60,
        single_clip_threshold=50,
        scenario=scenario,
    )
    hp_r = butterworth_highpass_rfft(
        sample_raw[0].shape, cfg.hp_cutoff_frac, cfg.hp_order
    )
    norm_sample = [photometric_normalize_rfft(f, hp_r) for f in sample_raw]
    reference = np.median(np.stack(norm_sample, axis=0), axis=0).astype(np.float32)
    motion_mask = build_motion_mask(norm_sample, static_bg_frac=cfg.static_bg_frac)
    atomic_save_npz(
        ref_path,
        compressed=False,
        reference=reference,
        motion_mask=motion_mask,
        config_hash=np.array(cfg_hash),
    )
    return reference, motion_mask


class Stage1Pipeline:
    """Runs Stage 1 (stabilization, normalization, GoldenAtlas, scoring) for a scenario."""

    def __init__(self, cfg: Stage1Config) -> None:
        self.cfg = cfg
        self.cfg_hash = cfg.config_hash()

    def run_scenario(self, scenario: str) -> dict:
        """Execute Stage 1 for one scenario and return its diagnostics summary."""
        sdir = Path(self.cfg.dataset_root) / scenario
        out = Path(self.cfg.out_dir) / scenario
        out.mkdir(parents=True, exist_ok=True)

        if self.cfg.resume:
            cached = is_stage1_complete(out, self.cfg_hash)
            if cached is not None:
                if self.cfg.show_progress:
                    sys.stderr.write(f"[{scenario}] Skipped (already complete)\n")
                    sys.stderr.flush()
                return cached

        ckpt_dir = out / "checkpoints"
        train_ckpt_dir = ckpt_dir / "train"
        test_ckpt_dir = ckpt_dir / "test"

        train_clips = list_clips(sdir, "training")
        test_clips = list_clips(sdir, "testing")

        reference, motion_mask = load_or_build_reference(
            scenario, train_clips, ckpt_dir, self.cfg, self.cfg_hash
        )
        stabilizer = Stabilizer(self.cfg)
        stabilizer.set_reference(reference, motion_mask)
        hp_r = butterworth_highpass_rfft(
            reference.shape, self.cfg.hp_cutoff_frac, self.cfg.hp_order
        )

        resumed = self._try_resume_training(scenario, out, ckpt_dir)
        atlas = resumed["atlas"] if resumed else None
        train_scores = resumed["train_scores"] if resumed else None
        period_diag = resumed["period_diag"] if resumed else None
        cycle_diag = resumed["cycle_diag"] if resumed else None
        n_cycles = resumed["n_cycles"] if resumed else 0
        ecc_ok = resumed["ecc_ok"] if resumed else 0
        total_valid_train = resumed["n_train_frames"] if resumed else 0

        with OpenCVThreadPool(self.cfg.n_workers) as pool:
            if atlas is None or train_scores is None:
                clip_records, ecc_ok, total_valid_train = (
                    self._preprocess_training_clips(
                        scenario,
                        train_clips,
                        train_ckpt_dir,
                        stabilizer,
                        hp_r,
                        reference.shape,
                        pool.executor,
                    )
                )
                train_grads, clip_slices = self._assemble_training_grads(
                    clip_records, total_valid_train, reference.shape
                )

                signal = train_grads.mean(axis=(1, 2), dtype=np.float64)
                _, period_diag = estimate_period(signal)
                cycle_diag = GoldenAtlas.analyze_clips(
                    train_grads, clip_slices, self.cfg
                )
                is_periodic = bool(period_diag.get("confident")) or bool(
                    cycle_diag.get("confident")
                )
                if not is_periodic or "canonical_period" not in cycle_diag:
                    diag = {
                        "scenario": scenario,
                        "status": "PERIOD_NOT_CONFIDENT",
                        "period_diag": period_diag,
                        "cycle_diag": cycle_diag,
                        "ecc_accept_ratio": ecc_ok / max(1, total_valid_train),
                        "config_hash": self.cfg_hash,
                    }
                    atomic_write_json(out / "diagnostics.json", diag)
                    del train_grads
                    self._cleanup_dir(ckpt_dir)
                    return diag

                n_cycles = int(cycle_diag["n_clips"])
                atlas = self._build_or_load_atlas(
                    scenario, out, ckpt_dir, train_grads, clip_slices, cycle_diag
                )
                train_scores = self._score_training_stream(
                    scenario,
                    out,
                    ckpt_dir,
                    atlas,
                    train_grads,
                    period_diag,
                    cycle_diag,
                    n_cycles,
                    ecc_ok,
                    total_valid_train,
                )
                del train_grads
                self._cleanup_dir(train_ckpt_dir)

            assert (
                atlas is not None
                and train_scores is not None
                and period_diag is not None
            )
            med = float(np.median(train_scores))
            mad_s = float(np.median(np.abs(train_scores - med))) + 1e-6
            ucl = float(np.quantile(train_scores, 1.0 - self.cfg.target_fpr))

            test_scores, test_offsets = self._score_test_clips(
                scenario,
                test_clips,
                test_ckpt_dir,
                atlas,
                stabilizer,
                hp_r,
                pool.executor,
            )

        atomic_save_npy(out / "test_scores.npy", test_scores)
        diag = {
            "scenario": scenario,
            "status": "OK",
            "period_diag": period_diag,
            "cycle_diag": cycle_diag,
            "n_cycles": n_cycles,
            "n_phases": len(atlas.templates),
            "ecc_accept_ratio": ecc_ok / max(1, total_valid_train),
            "train_score_median": med,
            "train_score_mad": mad_s,
            "train_score_UCL": ucl,
            "test_offsets": test_offsets,
            "config_hash": self.cfg_hash,
        }
        atomic_write_json(out / "diagnostics.json", diag)
        self._cleanup_dir(ckpt_dir)
        return diag

    def _try_resume_training(
        self, scenario: str, out: Path, ckpt_dir: Path
    ) -> dict | None:
        if not self.cfg.resume:
            return None
        atlas_path = out / "atlas.npz"
        train_scores_path = out / "train_scores.npy"
        train_meta = read_json_safe(ckpt_dir / "train_meta.json")
        if (
            train_meta is not None
            and train_meta.get("config_hash") == self.cfg_hash
            and atlas_path.exists()
            and train_scores_path.exists()
        ):
            atlas = GoldenAtlas.load(atlas_path)
            train_scores = np.load(train_scores_path)
            if self.cfg.show_progress:
                sys.stderr.write(
                    f"[{scenario}] Resumed from saved atlas & train scores\n"
                )
                sys.stderr.flush()
            return {
                "atlas": atlas,
                "train_scores": train_scores,
                "period_diag": train_meta["period_diag"],
                "cycle_diag": train_meta.get("cycle_diag"),
                "n_cycles": int(train_meta["n_cycles"]),
                "ecc_ok": int(train_meta["ecc_ok"]),
                "n_train_frames": int(train_meta["n_train_frames"]),
            }
        return None

    def _preprocess_training_clips(
        self,
        scenario: str,
        train_clips: list[Path],
        train_ckpt_dir: Path,
        stabilizer: Stabilizer,
        hp_r: np.ndarray,
        ref_shape: tuple[int, int],
        executor: ThreadPoolExecutor | None,
    ) -> tuple[list[tuple[Path, int, tuple[int, int]]], int, int]:
        train_clip_files = [list_clip_files(c) for c in train_clips]
        total_train_files = sum(len(fs) for fs in train_clip_files)
        if total_train_files < 50:
            raise ValueError(
                f"{scenario}: training stream too short ({total_train_files})"
            )

        store = ClipCheckpointStore(
            train_ckpt_dir, self.cfg_hash, enabled=self.cfg.resume
        )
        clip_records: list[tuple[Path, int, tuple[int, int]]] = []
        ecc_ok = 0
        total_valid_train = 0

        with ProgressBar(
            total_train_files,
            desc=f"[{scenario}] Train prep",
            unit="frame",
            enabled=self.cfg.show_progress,
        ) as pbar:
            for clip, files in zip(train_clips, train_clip_files):
                hit = store.load_meta_if_valid(clip.name, len(files))
                if hit is not None:
                    npy_path, meta = hit
                    n_frames = int(meta["n_frames"])
                    clip_ecc = int(meta["ecc_ok"])
                    shape = (int(meta["h"]), int(meta["w"]))
                    pbar.set_postfix(f"clip {clip.name} (cached)")
                    pbar.update(len(files))
                else:
                    pbar.set_postfix(f"clip {clip.name}")
                    grads_clip, clip_ecc = process_clip_to_grads(
                        files,
                        stabilizer,
                        hp_r,
                        self.cfg.resize,
                        self.cfg.n_workers,
                        pbar=pbar,
                        executor=executor,
                    )
                    n_frames = len(grads_clip)
                    shape = (
                        (grads_clip.shape[1], grads_clip.shape[2])
                        if n_frames > 0
                        else ref_shape
                    )
                    npy_path = store.save(
                        clip.name,
                        grads_clip,
                        {
                            "n_files": len(files),
                            "n_frames": n_frames,
                            "ecc_ok": clip_ecc,
                            "h": shape[0],
                            "w": shape[1],
                        },
                    )
                    del grads_clip

                clip_records.append((npy_path, n_frames, shape))
                ecc_ok += clip_ecc
                total_valid_train += n_frames

        if total_valid_train < 50:
            raise ValueError(
                f"{scenario}: training stream too short ({total_valid_train})"
            )
        return clip_records, ecc_ok, total_valid_train

    @staticmethod
    def _assemble_training_grads(
        clip_records: list[tuple[Path, int, tuple[int, int]]],
        total_valid_train: int,
        ref_shape: tuple[int, int],
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        h, w = ref_shape
        train_grads = np.empty((total_valid_train, h, w), dtype=np.float32)
        clip_slices: list[tuple[int, int]] = []
        cursor = 0
        for npy_path, n_frames, _ in clip_records:
            if n_frames == 0:
                continue
            arr = np.load(npy_path)
            train_grads[cursor : cursor + n_frames] = arr
            clip_slices.append((cursor, cursor + n_frames))
            cursor += n_frames
            del arr
        return train_grads, clip_slices

    def _build_or_load_atlas(
        self,
        scenario: str,
        out: Path,
        ckpt_dir: Path,
        train_grads: np.ndarray,
        clip_slices: list[tuple[int, int]],
        cycle_diag: dict,
    ) -> GoldenAtlas:
        atlas_path = out / "atlas.npz"
        atlas_meta_path = ckpt_dir / "atlas_meta.json"
        atlas_meta = read_json_safe(atlas_meta_path) if self.cfg.resume else None
        if (
            self.cfg.resume
            and atlas_meta is not None
            and atlas_meta.get("config_hash") == self.cfg_hash
            and atlas_path.exists()
        ):
            return GoldenAtlas.load(atlas_path)

        n_phases = int(cycle_diag["n_phases"])
        canonical_period = int(cycle_diag["canonical_period"])
        n_cycles = int(cycle_diag["n_clips"])
        with ProgressBar(
            n_phases,
            desc=f"[{scenario}] Atlas build",
            unit="phase",
            enabled=self.cfg.show_progress,
        ) as pbar:
            atlas = GoldenAtlas.build_from_clips(
                train_grads, clip_slices, self.cfg, pbar=pbar, cycle_diag=cycle_diag
            )
        atlas.save(atlas_path)
        atomic_write_json(
            atlas_meta_path,
            {
                "config_hash": self.cfg_hash,
                "n_cycles": n_cycles,
                "period": canonical_period,
            },
        )
        return atlas

    def _score_training_stream(
        self,
        scenario: str,
        out: Path,
        ckpt_dir: Path,
        atlas: GoldenAtlas,
        train_grads: np.ndarray,
        period_diag: dict,
        cycle_diag: dict,
        n_cycles: int,
        ecc_ok: int,
        total_valid_train: int,
    ) -> np.ndarray:
        train_scores_path = out / "train_scores.npy"
        train_meta_path = ckpt_dir / "train_meta.json"
        train_meta = read_json_safe(train_meta_path) if self.cfg.resume else None
        if (
            self.cfg.resume
            and train_meta is not None
            and train_meta.get("config_hash") == self.cfg_hash
            and train_scores_path.exists()
        ):
            return np.load(train_scores_path)

        with ProgressBar(
            total_valid_train,
            desc=f"[{scenario}] Train score",
            unit="frame",
            enabled=self.cfg.show_progress,
        ) as pbar:
            train_scores = score_grad_stream(atlas, train_grads, self.cfg, pbar=pbar)
        atomic_save_npy(train_scores_path, train_scores)
        atomic_write_json(
            train_meta_path,
            {
                "config_hash": self.cfg_hash,
                "period_diag": period_diag,
                "cycle_diag": cycle_diag,
                "n_cycles": n_cycles,
                "ecc_ok": ecc_ok,
                "n_train_frames": total_valid_train,
            },
        )
        return train_scores

    def _score_test_clips(
        self,
        scenario: str,
        test_clips: list[Path],
        test_ckpt_dir: Path,
        atlas: GoldenAtlas,
        stabilizer: Stabilizer,
        hp_r: np.ndarray,
        executor: ThreadPoolExecutor | None,
    ) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
        test_clip_files = [list_clip_files(c) for c in test_clips]
        total_test_files = sum(len(fs) for fs in test_clip_files)
        store = ClipCheckpointStore(
            test_ckpt_dir, self.cfg_hash, enabled=self.cfg.resume
        )

        test_scores_chunks: list[np.ndarray] = []
        test_offsets: dict[str, tuple[int, int]] = {}
        cursor = 0

        with ProgressBar(
            total_test_files,
            desc=f"[{scenario}] Test score",
            unit="frame",
            enabled=self.cfg.show_progress,
        ) as pbar:
            for clip, files in zip(test_clips, test_clip_files):
                hit = store.load_if_valid(clip.name, len(files))
                if hit is not None:
                    scores, _ = hit
                    pbar.set_postfix(f"clip {clip.name} (cached)")
                    pbar.update(len(files))
                else:
                    pbar.set_postfix(f"clip {clip.name}")
                    clip_grads, _ = process_clip_to_grads(
                        files,
                        stabilizer,
                        hp_r,
                        self.cfg.resize,
                        self.cfg.n_workers,
                        pbar=pbar,
                        executor=executor,
                    )
                    scores = score_grad_stream(atlas, clip_grads, self.cfg)
                    store.save(
                        clip.name,
                        scores,
                        {"n_files": len(files), "n_frames": len(scores)},
                    )
                    del clip_grads

                test_offsets[clip.name] = (cursor, cursor + len(scores))
                cursor += len(scores)
                test_scores_chunks.append(scores)

        test_scores = (
            np.concatenate(test_scores_chunks, axis=0).astype(np.float32, copy=False)
            if test_scores_chunks
            else np.empty(0, dtype=np.float32)
        )
        return test_scores, test_offsets

    def _cleanup_dir(self, path: Path) -> None:
        if not self.cfg.keep_checkpoints and path.exists():
            shutil.rmtree(path, ignore_errors=True)


def run_stage1_scenario(scenario: str, cfg: Stage1Config) -> dict:
    """Run full Stage 1 for one real scenario (R01-R04)."""
    return Stage1Pipeline(cfg).run_scenario(scenario)
