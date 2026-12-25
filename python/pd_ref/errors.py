"""Error codes mirroring pd::ErrorCode so the reference can report the same
names as the C++ core (docs/01 section 8: no implicit NaN / huge-cost failures)."""

from __future__ import annotations


class ErrorCode:
    OK = "kOk"
    INVALID_ARGUMENT = "kInvalidArgument"
    INVALID_DIMENSION = "kInvalidDimension"
    NON_FINITE_INPUT = "kNonFiniteInput"
    NEGATIVE_EXPOSURE = "kNegativeExposure"
    INVALID_MASK = "kInvalidMask"
    MISSING_FRAME = "kMissingFrame"
    NUMERICAL_FAILURE = "kNumericalFailure"
    INSUFFICIENT_MEMORY = "kInsufficientMemory"
    DEVICE_UNAVAILABLE = "kDeviceUnavailable"
    PLAN_FAILURE = "kPlanFailure"
    NOT_CONVERGED = "kNotConverged"
    IO_ERROR = "kIoError"
    BACKEND_UNAVAILABLE = "kBackendUnavailable"
    INTERNAL = "kInternal"


class PdError(Exception):
    """Every failure carries an explicit code; nothing is signalled by NaN."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
