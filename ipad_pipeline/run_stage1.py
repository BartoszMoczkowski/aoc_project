"""CLI entry point for Stage 1 (front-end + Solution A GoldenAtlas)."""

from __future__ import annotations

import argparse
import json

from ipad_pipeline.config import SCENARIOS, Stage1Config
from ipad_pipeline.stage1.evaluation import evaluate_stage1
from ipad_pipeline.stage1.pipeline import run_stage1_scenario


def parse_args(argv: list[str] | None = None) -> tuple[list[str], Stage1Config]:
    """Parse CLI arguments for Stage 1 execution."""
    defaults = Stage1Config()
    parser = argparse.ArgumentParser(
        description="Stage 1 classical front-end + GoldenAtlas (IPAD R01-R04)."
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
        help=f"Worker threads for parallel preprocessing (default: {defaults.n_workers}).",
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
        help=f"Output directory (default: {defaults.out_dir}).",
    )
    args = parser.parse_args(argv)
    cfg = Stage1Config(
        dataset_root=args.dataset_root,
        out_dir=args.out_dir,
        n_workers=max(1, args.workers),
        resume=not args.no_resume,
        show_progress=not args.no_progress,
        keep_checkpoints=args.keep_checkpoints,
    )
    return args.scenarios, cfg


def main(argv: list[str] | None = None) -> None:
    """Run Stage 1 across requested scenarios and print diagnostics + AUCs."""
    scenarios, cfg = parse_args(argv)
    results = {sc: run_stage1_scenario(sc, cfg) for sc in scenarios}
    print(json.dumps(results, indent=2, default=str))
    print(json.dumps(evaluate_stage1(cfg), indent=2))


if __name__ == "__main__":
    main()
