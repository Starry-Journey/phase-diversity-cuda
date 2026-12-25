"""Pupil grid and Zernike basis on the masked samples (docs/01 section 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .errors import ErrorCode, PdError
from .zernike import NUM_STATE_TERMS, STATE_NOLL, noll_to_nm, zernike_value

MAX_FFT_SIZE = 8192
MIN_FRAMES = 2
MAX_FRAMES = 16


@dataclass(frozen=True)
class OpticalParams:
    """fft_size = img_size * oversample and must be a power of two."""

    img_size: int = 256
    oversample: int = 2
    pupil_radius: float = 0.45
    obscuration: float = 0.0

    @property
    def fft_size(self) -> int:
        return self.img_size * self.oversample

    @property
    def img_total(self) -> int:
        return self.img_size * self.img_size

    @property
    def fft_total(self) -> int:
        return self.fft_size * self.fft_size


def validate_optics(params: OpticalParams) -> None:
    if params.img_size <= 0 or params.oversample <= 0:
        raise PdError(ErrorCode.INVALID_DIMENSION, "img_size and oversample must be positive")
    n = params.fft_size
    if n < 8 or n > MAX_FFT_SIZE:
        raise PdError(
            ErrorCode.INVALID_DIMENSION,
            f"fft_size = img_size*oversample must be in [8, {MAX_FFT_SIZE}], got {n}",
        )
    if n & (n - 1):
        raise PdError(ErrorCode.INVALID_DIMENSION, f"fft_size must be a power of two, got {n}")
    if not math.isfinite(params.pupil_radius) or not 0.0 < params.pupil_radius <= 1.0:
        raise PdError(ErrorCode.INVALID_ARGUMENT, "pupil_radius must be in (0, 1]")
    if (
        not math.isfinite(params.obscuration)
        or params.obscuration < 0.0
        or params.obscuration >= 1.0
    ):
        raise PdError(ErrorCode.INVALID_ARGUMENT, "obscuration must be in [0, 1)")


def pupil_grid(params: OpticalParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Endpoint-inclusive grid on [-1, 1]^2, indexed [y][x].

    Returns (rho, theta, mask) with rho = r / pupil_radius.
    """
    validate_optics(params)
    n = params.fft_size
    scale = 2.0 / float(n - 1)
    axis = -1.0 + np.arange(n, dtype=np.float64) * scale
    nx, ny = np.meshgrid(axis, axis, indexing="xy")
    r = np.sqrt(nx * nx + ny * ny)
    rho = r / params.pupil_radius
    theta = np.arctan2(ny, nx)
    mask = (r <= params.pupil_radius) & (r >= params.obscuration * params.pupil_radius)
    if not mask.any():
        raise PdError(
            ErrorCode.INVALID_ARGUMENT,
            "pupil mask is empty for the given radius/obscuration",
        )
    return rho, theta, mask


def zernike_basis(params: OpticalParams, method: str = "jacobi") -> Tuple[np.ndarray, np.ndarray]:
    """Returns (masked_index, terms); terms[k] holds Z_{N4+k} at the masked samples."""
    rho, theta, mask = pupil_grid(params)
    masked_index = np.flatnonzero(mask.reshape(-1))
    terms = np.empty((NUM_STATE_TERMS, masked_index.size), dtype=np.float64)
    rho_m = rho.reshape(-1)[masked_index]
    theta_m = theta.reshape(-1)[masked_index]
    for k, noll_j in enumerate(STATE_NOLL):
        n, m = noll_to_nm(noll_j)
        terms[k] = zernike_value(n, m, rho_m, theta_m, method=method)
    return masked_index, terms


def wavefront_rms(pred, truth, terms: np.ndarray) -> float:
    """RMS(W_pred - W_true) over the masked pupil, in waves."""
    delta = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    if delta.shape != (NUM_STATE_TERMS,):
        raise PdError(ErrorCode.INVALID_DIMENSION, "coefficient vectors must hold 12 terms")
    if terms.shape[0] != NUM_STATE_TERMS:
        raise PdError(ErrorCode.INVALID_DIMENSION, "basis must hold 12 terms")
    if terms.shape[1] == 0:
        return 0.0
    w = delta @ terms
    return float(np.sqrt(np.mean(w * w)))
