"""Independent numpy reference implementation of the frozen phase-diversity model.

This package deliberately shares no code with the C++ core.  It exists so the
C++ forward model, cost function and dataset handling can be checked against a
second implementation (correctness gate, docs/02 section 1).

All conventions are frozen in docs/01-口径冻结清单.md; the Zernike radial
polynomial is evaluated through the Jacobi recurrence here, while the C++ core
uses the factorial sum, so the two paths are independent.
"""

from .errors import ErrorCode, PdError
from .zernike import (
    FIRST_STATE_NOLL,
    LAST_STATE_NOLL,
    NUM_STATE_TERMS,
    STATE_NOLL,
    coeffs_to_string,
    legacy45_truth,
    noll_to_nm,
    parse_coeffs,
    parse_term_label,
    radial_polynomial,
    state_index,
    zernike_value,
)
from .pupil import (
    MAX_FRAMES,
    MAX_FFT_SIZE,
    MIN_FRAMES,
    OpticalParams,
    pupil_grid,
    validate_optics,
    wavefront_rms,
    zernike_basis,
)
from .forward import psf, psf_stack
from .dataset import (
    CostResult,
    Preprocessed,
    Problem,
    compute_cost,
    fnv1a64,
    load_problem,
    model_frames_for,
    normalize_model_frames,
    preprocess,
    read_key_value,
)

__all__ = [
    "CostResult",
    "ErrorCode",
    "FIRST_STATE_NOLL",
    "LAST_STATE_NOLL",
    "MAX_FRAMES",
    "MAX_FFT_SIZE",
    "MIN_FRAMES",
    "NUM_STATE_TERMS",
    "OpticalParams",
    "PdError",
    "Preprocessed",
    "Problem",
    "STATE_NOLL",
    "coeffs_to_string",
    "compute_cost",
    "fnv1a64",
    "legacy45_truth",
    "load_problem",
    "model_frames_for",
    "noll_to_nm",
    "normalize_model_frames",
    "parse_coeffs",
    "parse_term_label",
    "preprocess",
    "psf",
    "psf_stack",
    "pupil_grid",
    "radial_polynomial",
    "read_key_value",
    "state_index",
    "validate_optics",
    "wavefront_rms",
    "zernike_basis",
    "zernike_value",
]
