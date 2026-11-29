"""CLI entry point for Stage 2 (Solution C tracking + FSM + Stage 1/2 fusion)."""

from __future__ import annotations

import argparse
import json

from ipad_pipeline.config import SCENARIOS, Stage2Config
from ipad_pipeline.stage2.evaluation import evaluate_stage2
from ipad_pipeline.stage2.pipeline import run_stage2_scenario


def parse_args(argv: list[str] | None = None) -> tuple[list[str], Stage2Config]:
    """Parse CLI arguments for Stage 2 execution."""
    defaults = Stage2Config()
    parser = argparse.ArgumentParser(
        description="Stage 2 Solution C (tracking + FSM) + Stage 1/2 fusion (IPAD R01-R04)."
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=SCENARIOS,
        help="Scenarios to process (default: R01 R02 R03 R04).",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=defaults.dataset_root,
        help=f"IPAD dataset root directory (default: {defaults.dataset_root}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=defaults.n_workers,
        help=f"Worker threads for parallel feature extraction (default: {defaults.n_workers}).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute from scratch instead of resuming from checkpoints.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable terminal progress bars.",
    )
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Keep per-clip temporary checkpoints after scenario completion.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=defaults.out_dir,
        help=f"Stage 2 output directory (default: {defaults.out_dir}).",
    )
    parser.add_argument(
        "--stage1-dir",
        type=str,
        default=defaults.stage1_dir,
        help=f"Stage 1 output directory for cycle shifts & fusion (default: {defaults.stage1_dir}).",
    )
    args = parser.parse_args(argv)
    cfg = Stage2Config(
        dataset_root=args.dataset_root,
        stage1_dir=args.stage1_dir,
        out_dir=args.out_dir,
        n_workers=max(1, args.workers),
        resume=not args.no_resume,
        show_progress=not args.no_progress,
        keep_checkpoints=args.keep_checkpoints,
    )
    return args.scenarios, cfg


def main(argv: list[str] | None = None) -> None:
    """Run Stage 2 across requested scenarios and print diagnostics + AUCs."""
    scenarios, cfg = parse_args(argv)
    results = {sc: run_stage2_scenario(sc, cfg) for sc in scenarios}
    print(json.dumps(results, indent=2, default=str))
    print(json.dumps(evaluate_stage2(cfg), indent=2))


if __name__ == "__main__":
    main()
