"""Stage 2 (Solution C): foreground blob tracking, CycleFSM, and Stage 1+2 fusion."""

from ipad_pipeline.stage2.background import (
    BackgroundModel,
    bgr_to_chromaticity,
    foreground_distance_map,
    load_or_build_background,
)
from ipad_pipeline.stage2.evaluation import evaluate_stage2, fuse_scores
from ipad_pipeline.stage2.features import (
    ATT_IDX,
    ATT_MAD_FLOORS,
    FEATURE_NAMES,
    FLOW_IDX,
    KIN_IDX,
    KIN_MAD_FLOORS,
    PRESENT_IDX,
    BlobCandidate,
    FrameObservation,
    assemble_clip_feature_matrix,
    compute_farneback_magnitude,
    compute_smoothed_velocities,
    detect_frame_blobs,
    extract_clip_features,
    select_tracked_blob,
)
from ipad_pipeline.stage2.fsm import (
    ClipScoreResult,
    CycleFSM,
    motion_direction_tag,
    smooth_circular_states,
)
from ipad_pipeline.stage2.pipeline import (
    Stage2Pipeline,
    load_stage1_cycle_shifts,
    run_stage2_scenario,
)

__all__ = [
    "ATT_IDX",
    "ATT_MAD_FLOORS",
    "BackgroundModel",
    "BlobCandidate",
    "ClipScoreResult",
    "CycleFSM",
    "FEATURE_NAMES",
    "FLOW_IDX",
    "FrameObservation",
    "KIN_IDX",
    "KIN_MAD_FLOORS",
    "PRESENT_IDX",
    "Stage2Pipeline",
    "assemble_clip_feature_matrix",
    "bgr_to_chromaticity",
    "compute_farneback_magnitude",
    "compute_smoothed_velocities",
    "detect_frame_blobs",
    "evaluate_stage2",
    "extract_clip_features",
    "foreground_distance_map",
    "fuse_scores",
    "load_or_build_background",
    "load_stage1_cycle_shifts",
    "motion_direction_tag",
    "run_stage2_scenario",
    "select_tracked_blob",
    "smooth_circular_states",
]
