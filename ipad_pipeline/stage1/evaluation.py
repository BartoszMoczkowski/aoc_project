"""Frame-level AUC evaluation for Stage 1 across R01-R04."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ipad_pipeline.common.io import read_json_safe
from ipad_pipeline.common.metrics import align_clip_arrays, frame_level_auc
from ipad_pipeline.config import SCENARIOS, Stage1Config


def evaluate_stage1(cfg: Stage1Config) -> dict[str, dict]:
    """Compute frame-level AUC per real scenario (R01-R04) under the IPAD protocol."""
    report: dict[str, dict] = {}
    for sc in SCENARIOS:
        out = Path(cfg.out_dir) / sc
        labels_paths = sorted((Path(cfg.dataset_root) / sc / "test_label").glob("*.npy"))
        if not (out / "test_scores.npy").exists() or not labels_paths:
            report[sc] = {"auc": None, "note": "scores or labels missing"}
            continue

        scores = np.load(out / "test_scores.npy").ravel()
        diag = read_json_safe(out / "diagnostics.json")
        test_offsets = diag.get("test_offsets") if isinstance(diag, dict) else None
        labels_al, scores_al, mismatches = align_clip_arrays(
            scores, labels_paths, test_offsets
        )
        entry: dict = {"auc": frame_level_auc(labels_al, scores_al)}
        if mismatches:
            entry["length_mismatches"] = mismatches
        report[sc] = entry
    return report
