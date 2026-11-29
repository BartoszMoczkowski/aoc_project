# `ipad_pipeline`

Modular, human-readable reorganization of the classical IPAD anomaly detection pipeline (`R01`–`R04` only, zero neural networks or ML classifiers).

## Package Layout

```text
ipad_pipeline/
├── config.py             # Scenario constants, FrontEndConfig, Stage1Config, Stage2Config
├── run_stage1.py         # CLI entry point for Stage 1 (Solution A)
├── run_stage2.py         # CLI entry point for Stage 2 (Solution C + Stage 1/2 fusion)
├── common/
│   ├── io.py             # Clip/file discovery, frame loaders, sampling, atomic I/O
│   ├── parallel.py       # OpenCVThreadPool and ordered_map()
│   ├── progress.py       # Zero-dependency ASCII ProgressBar
│   ├── checkpoints.py    # ClipCheckpointStore and completion checks
│   └── metrics.py        # Mann-Whitney frame_level_auc() and clip alignment
├── frontend/
│   ├── photometric.py    # Butterworth high-pass, homomorphic normalization, Sobel gradients
│   ├── stabilization.py  # Motion-masked ECC Stabilizer and static-background mask
│   └── periodicity.py    # AutoPeriod-style periodogram + ACF period estimator
├── stage1/
│   ├── atlas.py          # GoldenAtlas (circular clip alignment, per-phase templates/MAD)
│   ├── scoring.py        # Clip gradient extraction and phase-continuity scoring
│   ├── pipeline.py       # Stage1Pipeline and run_stage1_scenario()
│   └── evaluation.py     # evaluate_stage1()
└── stage2/
    ├── background.py     # Stabilized background model and foreground distance map
    ├── features.py       # Foreground blob detection, tracking, Farneback flow, 14-D features
    ├── fsm.py            # CycleFSM induction, state assignment, dwell/transition scoring
    ├── pipeline.py       # Stage2Pipeline and run_stage2_scenario()
    └── evaluation.py     # fuse_scores() and evaluate_stage2()
```

## CLI Usage

Run from the repository root:

```powershell
python -m ipad_pipeline.run_stage1
python -m ipad_pipeline.run_stage2
```

Both commands support `--scenarios`, `--dataset-root`, `--workers`, `--no-resume`, `--no-progress`, `--keep-checkpoints`, and `--out-dir` (plus `--stage1-dir` for Stage 2).
