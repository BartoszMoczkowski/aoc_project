"""Modular, explainable classical anomaly detection pipeline for IPAD (R01-R04)."""

from ipad_pipeline.config import (
    REAL_TO_SYNTH_MAP,
    SCENARIOS,
    FrontEndConfig,
    Stage1Config,
    Stage2Config,
)
from ipad_pipeline.frontend import Stabilizer
from ipad_pipeline.stage1 import GoldenAtlas, evaluate_stage1, run_stage1_scenario
from ipad_pipeline.stage2 import CycleFSM, evaluate_stage2, run_stage2_scenario

__all__ = [
    "CycleFSM",
    "FrontEndConfig",
    "GoldenAtlas",
    "REAL_TO_SYNTH_MAP",
    "SCENARIOS",
    "Stabilizer",
    "Stage1Config",
    "Stage2Config",
    "evaluate_stage1",
    "evaluate_stage2",
    "run_stage1_scenario",
    "run_stage2_scenario",
]
