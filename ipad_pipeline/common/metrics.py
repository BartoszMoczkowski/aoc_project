"""Evaluation metrics and clip-level score/label alignment helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def frame_level_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC as the Mann-Whitney probability P(score_anom > score_norm).

    Computed with average ranks for ties. `labels` must follow the IPAD
    protocol: scenario-level concatenation, one label per test frame.
    """
    labels = np.asarray(labels).ravel().astype(bool)
    scores = np.asarray(scores).ravel()
    if len(labels) != len(scores):
        raise ValueError(
            f"labels ({len(labels)}) and scores ({len(scores)}) length mismatch"
        )
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(scores, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)

    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = sums[inv] / cnt[inv]

    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def normalize_clip_key(name: str) -> str:
    """Normalize numeric clip names (e.g., '01' -> '1') for label matching."""
    return str(int(name)) if name.isdigit() else name


def align_clip_arrays(
    scores: np.ndarray,
    labels_paths: list[Path],
    test_offsets: dict | None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Align per-frame scores and labels clip-by-clip (handles +-1 IPAD count drift)."""
    label_map = {normalize_clip_key(p.stem): p for p in labels_paths}
    if (
        isinstance(test_offsets, dict)
        and test_offsets
        and all(normalize_clip_key(k) in label_map for k in test_offsets)
    ):
        aligned_labels, aligned_scores = [], []
        mismatches: dict[str, dict[str, int]] = {}
        for clip_name, (start, end) in test_offsets.items():
            clip_labels = np.load(label_map[normalize_clip_key(clip_name)]).ravel()
            clip_scores = scores[int(start) : int(end)]
            n = min(len(clip_scores), len(clip_labels))
            if len(clip_scores) != len(clip_labels):
                mismatches[clip_name] = {
                    "scores": int(len(clip_scores)),
                    "labels": int(len(clip_labels)),
                }
            aligned_labels.append(clip_labels[:n])
            aligned_scores.append(clip_scores[:n])
        return (
            np.concatenate(aligned_labels, axis=0),
            np.concatenate(aligned_scores, axis=0),
            mismatches,
        )

    labels = np.concatenate([np.load(p).ravel() for p in labels_paths], axis=0)
    n = min(len(labels), len(scores))
    mismatches = (
        {"scenario": {"scores": int(len(scores)), "labels": int(len(labels))}}
        if len(labels) != len(scores)
        else {}
    )
    return labels[:n], scores[:n], mismatches
