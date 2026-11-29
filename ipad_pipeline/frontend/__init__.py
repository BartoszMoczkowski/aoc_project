"""Common front-end preprocessing: stabilization, photometric normalization, periodicity."""

from ipad_pipeline.frontend.periodicity import (
    autocorrelation,
    estimate_period,
    motion_energy_signal,
)
from ipad_pipeline.frontend.photometric import (
    butterworth_highpass,
    butterworth_highpass_rfft,
    gradient_domain,
    photometric_normalize,
    photometric_normalize_rfft,
)
from ipad_pipeline.frontend.stabilization import (
    ECC_MODES,
    AlignmentResult,
    Stabilizer,
    build_motion_mask,
)

__all__ = [
    "ECC_MODES",
    "AlignmentResult",
    "Stabilizer",
    "autocorrelation",
    "build_motion_mask",
    "butterworth_highpass",
    "butterworth_highpass_rfft",
    "estimate_period",
    "gradient_domain",
    "motion_energy_signal",
    "photometric_normalize",
    "photometric_normalize_rfft",
]
