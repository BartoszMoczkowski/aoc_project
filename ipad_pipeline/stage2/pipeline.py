"""Stage 2 pipeline orchestration (Solution C tracking + FSM) per scenario."""

from __future__ import annotations

import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ipad_pipeline.common.checkpoints import ClipCheckpointStore, is_stage2_complete
from ipad_pipeline.common.io import (
    atomic_save_npy,
    atomic_save_npz,
    atomic_write_json,
    list_clip_files,
    list_clips,
    read_json_safe,
)
from ipad_pipeline.common.parallel import OpenCVThreadPool
from ipad_pipeline.common.progress import ProgressBar
from ipad_pipeline.config import Stage2Config
from ipad_pipeline.frontend.photometric import butterworth_highpass_rfft
from ipad_pipeline.frontend.stabilization import Stabilizer
from ipad_pipeline.stage2.background import BackgroundModel, load_or_build_background
from ipad_pipeline.stage2.features import PRESENT_IDX, extract_clip_features
from ipad_pipeline.stage2.fsm import CycleFSM


def load_stage1_cycle_shifts(
    scenario: str, cfg: Stage2Config
) -> tuple[list[int] | None, int | None]:
    """Read Stage 1 cycle shifts and phase count if available."""
    diag = read_json_safe(Path(cfg.stage1_dir) / scenario / "diagnostics.json")
    if not isinstance(diag, dict):
        return None, None
    cd = diag.get("cycle_diag")
    if not isinstance(cd, dict):
        return None, None
    shifts = cd.get("shifts")
    n_phases = cd.get("n_phases")
    if isinstance(shifts, list) and isinstance(n_phases, int) and n_phases > 0:
        return [int(s) for s in shifts], int(n_phases)
    return None, None


class Stage2Pipeline:
    """Runs Stage 2 (background model, blob features, CycleFSM, scoring) for a scenario."""

    def __init__(self, cfg: Stage2Config) -> None:
        self.cfg = cfg
        self.cfg_hash = cfg.config_hash()

    def run_scenario(self, scenario: str) -> dict:
        """Execute Stage 2 for one real scenario and return its diagnostics summary."""
        sdir = Path(self.cfg.dataset_root) / scenario
        out = Path(self.cfg.out_dir) / scenario
        out.mkdir(parents=True, exist_ok=True)

        if self.cfg.resume:
            cached = is_stage2_complete(out, self.cfg_hash)
            if cached is not None:
                if self.cfg.show_progress:
                    sys.stderr.write(
                        f"[{scenario}] Stage 2 skipped (already complete)\n"
                    )
                    sys.stderr.flush()
                return cached

        ckpt_dir = out / "checkpoints"
        train_ckpt_dir = ckpt_dir / "train"
        test_ckpt_dir = ckpt_dir / "test"

        train_clips = list_clips(sdir, "training")
        test_clips = list_clips(sdir, "testing")

        bg = load_or_build_background(
            scenario, train_clips, ckpt_dir, self.cfg, self.cfg_hash
        )
        stabilizer = Stabilizer(self.cfg)
        stabilizer.set_reference(bg.ref_norm, bg.motion_mask)
        hp_r = butterworth_highpass_rfft(
            bg.ref_norm.shape, self.cfg.hp_cutoff_frac, self.cfg.hp_order
        )

        resumed = self._try_resume_training(scenario, out, ckpt_dir)
        fsm = resumed["fsm"] if resumed else None
        train_scores = resumed["train_scores"] if resumed else None
        ecc_ok = resumed["ecc_ok"] if resumed else 0
        total_valid_train = resumed["n_train_frames"] if resumed else 0
        present_ratio = resumed["present_ratio"] if resumed else 0.0

        with OpenCVThreadPool(self.cfg.n_workers) as pool:
            if fsm is None or train_scores is None:
                train_feats_list, ecc_ok = self._extract_training_features(
                    scenario,
                    train_clips,
                    train_ckpt_dir,
                    stabilizer,
                    hp_r,
                    bg,
                    pool.executor,
                )
                total_valid_train = sum(len(f) for f in train_feats_list)
                present_ratio = float(
                    np.mean(
                        np.concatenate(
                            [f[:, PRESENT_IDX] for f in train_feats_list if len(f) > 0]
                        )
                    )
                )
                s1_shifts, s1_n_phases = load_stage1_cycle_shifts(scenario, self.cfg)
                fsm = CycleFSM.induce(
                    train_feats_list,
                    self.cfg,
                    stage1_shifts=s1_shifts,
                    stage1_n_phases=s1_n_phases,
                )
                atomic_write_json(out / "fsm.json", fsm.to_dict())

                train_score_chunks = [
                    fsm.score_clip(f, self.cfg).score for f in train_feats_list
                ]
                train_scores = (
                    np.concatenate(train_score_chunks, axis=0).astype(
                        np.float32, copy=False
                    )
                    if train_score_chunks
                    else np.empty(0, dtype=np.float32)
                )
                atomic_save_npy(out / "train_scores.npy", train_scores)
                atomic_write_json(
                    ckpt_dir / "train_meta.json",
                    {
                        "config_hash": self.cfg_hash,
                        "ecc_ok": ecc_ok,
                        "n_train_frames": total_valid_train,
                        "present_ratio": present_ratio,
                    },
                )
                self._cleanup_dir(train_ckpt_dir)

            assert fsm is not None and train_scores is not None
            med = float(np.median(train_scores))
            mad_s = float(np.median(np.abs(train_scores - med))) + 1e-6
            ucl = float(np.quantile(train_scores, 1.0 - self.cfg.target_fpr))

            test_bundle = self._score_test_clips(
                scenario,
                test_clips,
                test_ckpt_dir,
                fsm,
                stabilizer,
                hp_r,
                bg,
                pool.executor,
            )

        diag = self._write_outputs(
            scenario,
            out,
            fsm,
            bg.bg_thr,
            present_ratio,
            ecc_ok,
            total_valid_train,
            med,
            mad_s,
            ucl,
            test_bundle,
        )
        self._cleanup_dir(ckpt_dir)
        return diag

    def _try_resume_training(
        self, scenario: str, out: Path, ckpt_dir: Path
    ) -> dict | None:
        if not self.cfg.resume:
            return None
        fsm_path = out / "fsm.json"
        train_scores_path = out / "train_scores.npy"
        train_meta = read_json_safe(ckpt_dir / "train_meta.json")
        if (
            train_meta is not None
            and train_meta.get("config_hash") == self.cfg_hash
            and fsm_path.exists()
            and train_scores_path.exists()
        ):
            fsm_dict = read_json_safe(fsm_path)
            if fsm_dict is not None:
                if self.cfg.show_progress:
                    sys.stderr.write(
                        f"[{scenario}] Resumed from saved FSM & train scores\n"
                    )
                    sys.stderr.flush()
                return {
                    "fsm": CycleFSM.from_dict(fsm_dict),
                    "train_scores": np.load(train_scores_path),
                    "ecc_ok": int(train_meta["ecc_ok"]),
                    "n_train_frames": int(train_meta["n_train_frames"]),
                    "present_ratio": float(train_meta["present_ratio"]),
                }
        return None

    def _extract_training_features(
        self,
        scenario: str,
        train_clips: list[Path],
        train_ckpt_dir: Path,
        stabilizer: Stabilizer,
        hp_r: np.ndarray,
        bg: BackgroundModel,
        executor: ThreadPoolExecutor | None,
    ) -> tuple[list[np.ndarray], int]:
        train_clip_files = [list_clip_files(c) for c in train_clips]
        total_train_files = sum(len(fs) for fs in train_clip_files)
        store = ClipCheckpointStore(
            train_ckpt_dir, self.cfg_hash, enabled=self.cfg.resume
        )
        train_feats_list: list[np.ndarray] = []
        ecc_ok = 0

        with ProgressBar(
            total_train_files,
            desc=f"[{scenario}] S2 Train feat",
            unit="frame",
            enabled=self.cfg.show_progress,
        ) as pbar:
            for clip, files in zip(train_clips, train_clip_files):
                hit = store.load_if_valid(clip.name, len(files))
                if hit is not None:
                    feats, meta = hit
                    clip_ecc = int(meta["ecc_ok"])
                    pbar.set_postfix(f"clip {clip.name} (cached)")
                    pbar.update(len(files))
                else:
                    pbar.set_postfix(f"clip {clip.name}")
                    feats, clip_ecc = extract_clip_features(
                        files,
                        stabilizer,
                        hp_r,
                        bg,
                        self.cfg,
                        pbar=pbar,
                        executor=executor,
                    )
                    store.save(
                        clip.name,
                        feats,
                        {
                            "n_files": len(files),
                            "n_frames": len(feats),
                            "ecc_ok": clip_ecc,
                        },
                    )
                train_feats_list.append(feats)
                ecc_ok += clip_ecc
        return train_feats_list, ecc_ok

    def _score_test_clips(
        self,
        scenario: str,
        test_clips: list[Path],
        test_ckpt_dir: Path,
        fsm: CycleFSM,
        stabilizer: Stabilizer,
        hp_r: np.ndarray,
        bg: BackgroundModel,
        executor: ThreadPoolExecutor | None,
    ) -> dict:
        test_clip_files = [list_clip_files(c) for c in test_clips]
        total_test_files = sum(len(fs) for fs in test_clip_files)
        store = ClipCheckpointStore(
            test_ckpt_dir, self.cfg_hash, enabled=self.cfg.resume
        )

        test_scores_chunks: list[np.ndarray] = []
        kin_chunks: list[np.ndarray] = []
        att_chunks: list[np.ndarray] = []
        dw_chunks: list[np.ndarray] = []
        tr_chunks: list[np.ndarray] = []
        test_offsets: dict[str, tuple[int, int]] = {}
        violations: dict[str, list[dict]] = {}
        cursor = 0
        test_present_sum = 0.0
        test_frame_total = 0

        with ProgressBar(
            total_test_files,
            desc=f"[{scenario}] S2 Test score",
            unit="frame",
            enabled=self.cfg.show_progress,
        ) as pbar:
            for clip, files in zip(test_clips, test_clip_files):
                hit = store.load_if_valid(clip.name, len(files))
                if hit is not None:
                    feats, _ = hit
                    pbar.set_postfix(f"clip {clip.name} (cached)")
                    pbar.update(len(files))
                else:
                    pbar.set_postfix(f"clip {clip.name}")
                    feats, _ = extract_clip_features(
                        files,
                        stabilizer,
                        hp_r,
                        bg,
                        self.cfg,
                        pbar=pbar,
                        executor=executor,
                    )
                    store.save(
                        clip.name,
                        feats,
                        {"n_files": len(files), "n_frames": len(feats)},
                    )

                if len(feats) > 0:
                    test_present_sum += float(np.sum(feats[:, PRESENT_IDX]))
                    test_frame_total += len(feats)

                parsed = fsm.score_clip(feats, self.cfg)
                s = parsed.score
                test_offsets[clip.name] = (cursor, cursor + len(s))
                cursor += len(s)
                test_scores_chunks.append(s)
                kin_chunks.append(parsed.kinematic)
                att_chunks.append(parsed.attribute)
                dw_chunks.append(parsed.dwell)
                tr_chunks.append(parsed.transition)
                if parsed.events:
                    violations[clip.name] = parsed.events[:20]

        return {
            "test_scores_chunks": test_scores_chunks,
            "kin_chunks": kin_chunks,
            "att_chunks": att_chunks,
            "dw_chunks": dw_chunks,
            "tr_chunks": tr_chunks,
            "test_offsets": test_offsets,
            "violations": violations,
            "test_present_sum": test_present_sum,
            "test_frame_total": test_frame_total,
        }

    def _write_outputs(
        self,
        scenario: str,
        out: Path,
        fsm: CycleFSM,
        bg_thr: float,
        present_ratio: float,
        ecc_ok: int,
        total_valid_train: int,
        med: float,
        mad_s: float,
        ucl: float,
        test_bundle: dict,
    ) -> dict:
        test_scores_chunks = test_bundle["test_scores_chunks"]
        test_scores = (
            np.concatenate(test_scores_chunks, axis=0).astype(np.float32, copy=False)
            if test_scores_chunks
            else np.empty(0, dtype=np.float32)
        )
        atomic_save_npy(out / "test_scores.npy", test_scores)

        def _cat(chunks: list[np.ndarray]) -> np.ndarray:
            return (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.empty(0, dtype=np.float32)
            )

        atomic_save_npz(
            out / "subscores_test.npz",
            compressed=True,
            kinematic=_cat(test_bundle["kin_chunks"]),
            attribute=_cat(test_bundle["att_chunks"]),
            dwell=_cat(test_bundle["dw_chunks"]),
            transition=_cat(test_bundle["tr_chunks"]),
        )
        atomic_write_json(out / "violations.json", test_bundle["violations"])

        diag = {
            "scenario": scenario,
            "status": "OK",
            "n_states": fsm.n_states,
            "bg_thr": bg_thr,
            "train_blob_present_ratio": present_ratio,
            "test_blob_present_ratio": test_bundle["test_present_sum"]
            / max(1, test_bundle["test_frame_total"]),
            "ecc_accept_ratio": ecc_ok / max(1, total_valid_train),
            "channel_med": fsm.channel_med.tolist(),
            "channel_mad": fsm.channel_mad.tolist(),
            "train_score_median": med,
            "train_score_mad": mad_s,
            "train_score_UCL": ucl,
            "test_offsets": test_bundle["test_offsets"],
            "config_hash": self.cfg_hash,
        }
        atomic_write_json(out / "diagnostics.json", diag)
        return diag

    def _cleanup_dir(self, path: Path) -> None:
        if not self.cfg.keep_checkpoints and path.exists():
            shutil.rmtree(path, ignore_errors=True)


def run_stage2_scenario(scenario: str, cfg: Stage2Config) -> dict:
    """Run full Stage 2 (Solution C: tracking + FSM) for one real scenario."""
    return Stage2Pipeline(cfg).run_scenario(scenario)
