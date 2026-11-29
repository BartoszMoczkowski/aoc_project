"""Stage 1 (Solution A): phase-aligned GoldenAtlas pipeline and evaluation."""

from ipad_pipeline.stage1.atlas import GoldenAtlas
from ipad_pipeline.stage1.evaluation import evaluate_stage1
from ipad_pipeline.stage1.pipeline import (
    Stage1Pipeline,
    load_or_build_reference,
    run_stage1_scenario,
)
from ipad_pipeline.stage1.scoring import (
    process_clip_to_grads,
    score_frame_stream,
    score_grad_stream,
)

__all__ = [
    "GoldenAtlas",
    "Stage1Pipeline",
    "evaluate_stage1",
    "load_or_build_reference",
    "process_clip_to_grads",
    "run_stage1_scenario",
    "score_frame_stream",
    "score_grad_stream",
]
