"""Shared utilities for I/O, progress reporting, parallel pools, checkpoints, and metrics."""

from ipad_pipeline.common.checkpoints import (
    ClipCheckpointStore,
    is_stage1_complete,
    is_stage2_complete,
)
from ipad_pipeline.common.io import (
    IMAGE_EXTS,
    atomic_save_npy,
    atomic_save_npz,
    atomic_write_json,
    iter_frames,
    list_clip_files,
    list_clips,
    load_bgr_frame,
    load_gray_frame,
    read_json_safe,
    sample_clip_frames,
)
from ipad_pipeline.common.metrics import (
    align_clip_arrays,
    frame_level_auc,
    normalize_clip_key,
)
from ipad_pipeline.common.parallel import OpenCVThreadPool, ordered_map
from ipad_pipeline.common.progress import ProgressBar, format_duration

__all__ = [
    "IMAGE_EXTS",
    "ClipCheckpointStore",
    "OpenCVThreadPool",
    "ProgressBar",
    "align_clip_arrays",
    "atomic_save_npy",
    "atomic_save_npz",
    "atomic_write_json",
    "format_duration",
    "frame_level_auc",
    "is_stage1_complete",
    "is_stage2_complete",
    "iter_frames",
    "list_clip_files",
    "list_clips",
    "load_bgr_frame",
    "load_gray_frame",
    "normalize_clip_key",
    "ordered_map",
    "read_json_safe",
    "sample_clip_frames",
]
