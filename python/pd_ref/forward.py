"""Forward model: aberrated pupil -> normalised PSF stack (docs/01 sections 3-4).

Pipeline: phase = sum_k c_k Z_k + defocus * Z_N4 (waves) -> exp(i 2 pi phase)
-> unnormalised forward 2D FFT -> |F|^2 -> fftshift -> block sum over
oversample x oversample -> normalise to sum = 1.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from .errors import ErrorCode, PdError
from .pupil import MAX_FRAMES, OpticalParams, zernike_basis
from .zernike import NUM_STATE_TERMS, state_index

TWO_PI = 2.0 * math.pi
MIN_PSF_ENERGY = 1e-20


def _check_coeffs(coeffs) -> np.ndarray:
    values = np.asarray(coeffs, dtype=np.float64)
    if values.shape != (NUM_STATE_TERMS,):
        raise PdError(ErrorCode.INVALID_DIMENSION, "coefficient vector must hold 12 terms")
    if not np.all(np.isfinite(values)):
        raise PdError(ErrorCode.NON_FINITE_INPUT, "coefficient vector contains NaN/Inf")
    return values


def _check_defocus(defocus: Sequence[float]) -> list:
    values = [float(d) for d in defocus]
    if len(values) < 1 or len(values) > MAX_FRAMES:
        raise PdError(ErrorCode.INVALID_DIMENSION, "frame count out of range")
    for d in values:
        if not math.isfinite(d):
            raise PdError(ErrorCode.NON_FINITE_INPUT, "defocus is NaN/Inf")
    return values


def psf_stack(coeffs, defocus: Iterable[float], params: OpticalParams,
              method: str = "jacobi") -> np.ndarray:
    """Returns an array of shape (n_frames, img_size, img_size), each frame summing to 1."""
    values = _check_coeffs(coeffs)
    frames_defocus = _check_defocus(list(defocus))

    masked_index, terms = zernike_basis(params, method=method)
    n = params.fft_size
    img = params.img_size
    os_ = params.oversample
    half = n // 2

    out = np.empty((len(frames_defocus), img, img), dtype=np.float64)
    field = np.zeros((n, n), dtype=np.complex128)
    for f, d in enumerate(frames_defocus):
        c = values.copy()
        c[state_index(4)] += d  # the known defocus acts on N4
        phase = c @ terms
        field.fill(0.0)
        field.reshape(-1)[masked_index] = np.exp(1j * TWO_PI * phase)

        spectrum = np.fft.fft2(field)  # unnormalised forward transform, like FFTW_FORWARD
        power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
        # out[i] = buf[(i + n/2) % n] is exactly fftshift for even n.
        shifted = np.roll(power, (-half, -half), axis=(0, 1))
        blocks = shifted.reshape(img, os_, img, os_).sum(axis=(1, 3))

        total = float(blocks.sum())
        if not math.isfinite(total) or not total > MIN_PSF_ENERGY:
            raise PdError(
                ErrorCode.NUMERICAL_FAILURE,
                "PSF energy is not positive; refusing to normalise",
            )
        out[f] = blocks / total
    return out


def psf(coeffs, defocus: float, params: OpticalParams, method: str = "jacobi") -> np.ndarray:
    """Single frame, shape (img_size, img_size)."""
    return psf_stack(coeffs, [defocus], params, method=method)[0]
