"""Stage 2 evaluation and robust Stage 1 + Stage 2 score fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ipad_pipeline.common.io import atomic_save_npy, read_json_safe
from ipad_pipeline.common.metrics import align_clip_arrays, frame_level_auc
from ipad_pipeline.config import SCENARIOS, Stage2Config


def fuse_scores(
    s1_test: np.ndarray,
    s1_train: np.ndarray,
    s2_test: np.ndarray,
    s2_train: np.ndarray,
    alpha_a: float,
    alpha_l: float,
    sat_z: float,
) -> np.ndarray:
    """Fuse Stage 1 and Stage 2 curves via robust training median/MAD z-scores."""
    med1 = float(np.median(s1_train))
    mad1 = float(np.median(np.abs(s1_train - med1))) + 1e-6
    med2 = float(np.median(s2_train))
    mad2 = float(np.median(np.abs(s2_train - med2))) + 1e-6

    z1 = np.clip((s1_test - med1) / mad1, -sat_z, sat_z)
    z2 = np.clip((s2_test - med2) / mad2, -sat_z, sat_z)
    return alpha_a * z1 + alpha_l * z2


def evaluate_stage2(cfg: Stage2Config) -> dict[str, dict]:
    """Frame-level AUC for Stage 2 (Solution C), subchannels, Stage 1, and Stage 1+2 fusion."""
    report: dict[str, dict] = {}
    for sc in SCENARIOS:
        out = Path(cfg.out_dir) / sc
        s1_out = Path(cfg.stage1_dir) / sc
        labels_paths = sorted((Path(cfg.dataset_root) / sc / "test_label").glob("*.npy"))
        if not (out / "test_scores.npy").exists() or not labels_paths:
            report[sc] = {"stage2_auc": None, "note": "scores or labels missing"}
            continue

        s2_test = np.load(out / "test_scores.npy").ravel()
        s2_train = np.load(out / "train_scores.npy").ravel()
        diag2 = read_json_safe(out / "diagnostics.json") or {}
        offsets = diag2.get("test_offsets")

        labels_al, s2_al, mismatches = align_clip_arrays(
            s2_test, labels_paths, offsets
        )
        entry: dict = {"stage2_auc": frame_level_auc(labels_al, s2_al)}

        sub_path = out / "subscores_test.npz"
        if sub_path.exists():
            sub_aucs = {}
            with np.load(sub_path) as sub:
                for key in ("kinematic", "attribute", "dwell", "transition"):
                    if key in sub:
                        arr = np.asarray(sub[key]).ravel()
                        _, arr_al, _ = align_clip_arrays(arr, labels_paths, offsets)
                        sub_aucs[key] = frame_level_auc(labels_al, arr_al)
            entry["subchannel_aucs"] = sub_aucs

        if (s1_out / "test_scores.npy").exists() and (
            s1_out / "train_scores.npy"
        ).exists():
            s1_test = np.load(s1_out / "test_scores.npy").ravel()
            s1_train = np.load(s1_out / "train_scores.npy").ravel()
            _, s1_al, _ = align_clip_arrays(s1_test, labels_paths, offsets)
            entry["stage1_auc"] = frame_level_auc(labels_al, s1_al)

            if len(s1_test) == len(s2_test):
                fused_full = fuse_scores(
                    s1_test,
                    s1_train,
                    s2_test,
                    s2_train,
                    cfg.fusion_alpha_a,
                    cfg.fusion_alpha_l,
                    cfg.sat_z,
                ).astype(np.float32)
                atomic_save_npy(out / "fused_scores.npy", fused_full)

            fused_al = fuse_scores(
                s1_al,
                s1_train,
                s2_al,
                s2_train,
                cfg.fusion_alpha_a,
                cfg.fusion_alpha_l,
                cfg.sat_z,
            )
            entry["fused_auc"] = frame_level_auc(labels_al, fused_al)

        if mismatches:
            entry["length_mismatches"] = mismatches
        report[sc] = entry
    return report
