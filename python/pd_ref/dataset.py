"""Dataset I/O, preprocessing and the cost function (docs/01 sections 5-7).

Directory layout: manifest.cfg (key = value) + frame_%03d.f32 (float32 little
endian, row major) + optional mask.u8 / variance.f32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .errors import ErrorCode, PdError
from .pupil import MAX_FRAMES, MIN_FRAMES, OpticalParams
from .zernike import parse_coeffs

FNV_OFFSET_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = 0xFFFFFFFFFFFFFFFF
MIN_FRAME_SIGNAL = 1e-12
MIN_MODEL_ENERGY = 1e-20


def fnv1a64(data: bytes) -> int:
    """FNV-1a 64 over raw bytes (same as the C++ manifest hashes)."""
    h = FNV_OFFSET_BASIS
    for byte in data:
        h ^= byte
        h = (h * FNV_PRIME) & MASK64
    return h


def read_key_value(path) -> Dict[str, str]:
    """'#' starts a comment, blank lines are ignored, the first '=' separates."""
    raw = Path(path).read_bytes().decode("utf-8", errors="replace")
    out: Dict[str, str] = {}
    for lineno, line in enumerate(raw.splitlines(), start=1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise PdError(ErrorCode.INVALID_ARGUMENT, f"{path}: line {lineno} is not key = value")
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def parse_float_list(text: str) -> List[float]:
    out: List[float] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            value = float(item)
        except ValueError as exc:
            raise PdError(ErrorCode.INVALID_ARGUMENT, f"bad number in list: '{item}'") from exc
        if not math.isfinite(value):
            raise PdError(ErrorCode.INVALID_ARGUMENT, f"bad number in list: '{item}'")
        out.append(value)
    return out


@dataclass
class Problem:
    directory: str
    manifest: Dict[str, str]
    optics: OpticalParams
    defocus: List[float]
    defocus_true: List[float]
    truth: np.ndarray
    frames: np.ndarray  # (n_frames, img_total) float64
    mask: Optional[np.ndarray]  # (img_total,) uint8 or None
    variance: Optional[np.ndarray]  # (img_total,) float64 or None
    background: float
    exposure: float
    frame_files: List[str]
    frame_hashes: List[int]


def load_problem(directory, verify_hashes: bool = False) -> Problem:
    d = Path(directory)
    manifest = read_key_value(d / "manifest.cfg")
    for key in ("format_version", "img_size", "oversample", "pupil_radius", "defocus"):
        if key not in manifest:
            raise PdError(ErrorCode.IO_ERROR, f"manifest missing key: {key}")
    if int(manifest["format_version"]) != 1:
        raise PdError(ErrorCode.IO_ERROR, "unsupported manifest format_version")

    optics = OpticalParams(
        img_size=int(manifest["img_size"]),
        oversample=int(manifest["oversample"]),
        pupil_radius=float(manifest["pupil_radius"]),
        obscuration=float(manifest.get("obscuration", "0")),
    )
    defocus = parse_float_list(manifest["defocus"])
    if "defocus_true" in manifest:
        defocus_true = parse_float_list(manifest["defocus_true"])
    else:
        defocus_true = list(defocus)
    if len(defocus_true) != len(defocus):
        raise PdError(ErrorCode.INVALID_DIMENSION, "defocus and defocus_true differ in length")

    truth = parse_coeffs(manifest.get("truth", ""))
    n_frames = len(defocus)
    img_total = optics.img_total

    frame_files: List[str] = []
    frame_hashes: List[int] = []
    frames = np.empty((n_frames, img_total), dtype=np.float64)
    for f in range(n_frames):
        key = f"frame_{f}"
        if key not in manifest:
            raise PdError(ErrorCode.IO_ERROR, f"manifest missing key: {key}")
        name = manifest[key]
        path = d / name
        if not path.exists():
            raise PdError(ErrorCode.MISSING_FRAME, f"frame {f} missing: {path}")
        raw = path.read_bytes()
        if len(raw) != img_total * 4:
            raise PdError(
                ErrorCode.INVALID_DIMENSION,
                f"{path} has the wrong size for img_size {optics.img_size}",
            )
        hash_key = key + "_fnv1a64"
        expected = int(manifest[hash_key], 16) if hash_key in manifest else 0
        if verify_hashes and expected != 0 and fnv1a64(raw) != expected:
            raise PdError(ErrorCode.IO_ERROR, f"hash mismatch for {path}")
        frame_hashes.append(expected)
        frame_files.append(name)
        frames[f] = np.frombuffer(raw, dtype="<f4").astype(np.float64)

    mask = None
    if "mask" in manifest:
        raw = (d / manifest["mask"]).read_bytes()
        if len(raw) != img_total:
            raise PdError(ErrorCode.INVALID_DIMENSION, "mask size does not match img_size^2")
        mask = np.frombuffer(raw, dtype=np.uint8).copy()

    variance = None
    if "variance" in manifest:
        raw = (d / manifest["variance"]).read_bytes()
        if len(raw) != img_total * 4:
            raise PdError(ErrorCode.INVALID_DIMENSION, "variance size does not match img_size^2")
        variance = np.frombuffer(raw, dtype="<f4").astype(np.float64)

    return Problem(
        directory=str(d),
        manifest=manifest,
        optics=optics,
        defocus=defocus,
        defocus_true=defocus_true,
        truth=truth,
        frames=frames,
        mask=mask,
        variance=variance,
        background=float(manifest.get("background", "0")),
        exposure=float(manifest.get("exposure", "1")),
        frame_files=frame_files,
        frame_hashes=frame_hashes,
    )


@dataclass
class Preprocessed:
    img_size: int
    n_frames: int
    frames: np.ndarray  # background subtracted and energy normalised
    mask: np.ndarray  # bool, True = valid
    weights: np.ndarray  # 0 for invalid pixels
    has_variance: bool
    variance: Optional[np.ndarray]
    background_used: np.ndarray
    frame_sums: np.ndarray
    n_valid: int


def preprocess(problem: Problem) -> Preprocessed:
    optics = problem.optics
    img_total = optics.img_total
    frames_raw = problem.frames
    if frames_raw.ndim != 2 or frames_raw.shape[1] != img_total:
        raise PdError(ErrorCode.INVALID_DIMENSION, "frame shape does not match img_size^2")
    n_frames = frames_raw.shape[0]
    if n_frames < MIN_FRAMES or n_frames > MAX_FRAMES:
        raise PdError(
            ErrorCode.INVALID_DIMENSION, f"frame count must be in [{MIN_FRAMES}, {MAX_FRAMES}]"
        )
    if not np.all(np.isfinite(frames_raw)):
        raise PdError(ErrorCode.NON_FINITE_INPUT, "a frame contains NaN/Inf")
    if not np.all(np.isfinite(np.asarray(problem.defocus, dtype=np.float64))):
        raise PdError(ErrorCode.NON_FINITE_INPUT, "defocus contains NaN/Inf")

    exposure = problem.exposure
    if not math.isfinite(exposure):
        raise PdError(ErrorCode.NON_FINITE_INPUT, "exposure is NaN/Inf")
    if exposure < 0.0:
        raise PdError(ErrorCode.NEGATIVE_EXPOSURE, "exposure must not be negative")
    if exposure == 0.0:
        raise PdError(ErrorCode.INVALID_ARGUMENT, "exposure must be positive")

    if problem.mask is not None:
        if problem.mask.size != img_total:
            raise PdError(ErrorCode.INVALID_MASK, "mask size does not match img_size^2")
        if np.any(problem.mask > 1):
            raise PdError(ErrorCode.INVALID_MASK, "mask entries must be 0 or 1")
        mask = problem.mask.astype(bool)
        if not mask.any():
            raise PdError(ErrorCode.INVALID_MASK, "mask marks every pixel invalid")
    else:
        mask = np.ones(img_total, dtype=bool)

    variance = problem.variance
    if variance is not None:
        if variance.size != img_total:
            raise PdError(ErrorCode.INVALID_DIMENSION, "variance size does not match img_size^2")
        if not np.all(np.isfinite(variance)):
            raise PdError(ErrorCode.NON_FINITE_INPUT, "variance contains NaN/Inf")
        if np.any(variance <= 0.0):
            raise PdError(ErrorCode.INVALID_ARGUMENT, "variance must be positive")
        weights = np.where(mask, 1.0 / variance, 0.0)
    else:
        weights = np.where(mask, 1.0, 0.0)

    n_valid = int(mask.sum())
    frames = np.empty_like(frames_raw)
    background_used = np.empty(n_frames, dtype=np.float64)
    frame_sums = np.empty(n_frames, dtype=np.float64)
    for f in range(n_frames):
        # A manifest background of 0 means "unknown": fall back to the median
        # over the valid pixels (negatives are preserved, never clipped).
        if problem.background > 0.0:
            bg = problem.background
        else:
            bg = float(np.median(frames_raw[f][mask]))
        background_used[f] = bg
        values = frames_raw[f] - bg
        total = float(values[mask].sum())
        if not math.isfinite(total) or not total > MIN_FRAME_SIGNAL:
            raise PdError(
                ErrorCode.NUMERICAL_FAILURE,
                f"frame {f} has non-positive total signal after background subtraction",
            )
        frame_sums[f] = total
        frames[f] = values / total

    return Preprocessed(
        img_size=optics.img_size,
        n_frames=n_frames,
        frames=frames,
        mask=mask,
        weights=weights,
        has_variance=variance is not None,
        variance=variance,
        background_used=background_used,
        frame_sums=frame_sums,
        n_valid=n_valid,
    )


def normalize_model_frames(model: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Re-normalise model frames over the same valid mask as the data."""
    out = np.array(model, dtype=np.float64, copy=True)
    valid = weights > 0.0
    for f in range(out.shape[0]):
        total = float(out[f][valid].sum())
        if not math.isfinite(total) or not total > MIN_MODEL_ENERGY:
            raise PdError(ErrorCode.NUMERICAL_FAILURE, f"model frame {f} has non-positive energy")
        out[f] /= total
    return out


@dataclass
class CostResult:
    cost: float  # weighted mean squared residual
    sse_sum: float  # sum w (m - d)^2
    weight_sum: float  # sum w
    residual_rms: float  # sqrt(cost)
    frame_costs: np.ndarray
    n_valid: int


def compute_cost(data: Preprocessed, model: np.ndarray) -> CostResult:
    """Weighted mean squared residual; no regularisation term (docs/01 section 5)."""
    model = np.asarray(model, dtype=np.float64)
    if model.shape != data.frames.shape:
        raise PdError(ErrorCode.INVALID_DIMENSION, "model frame count does not match data")
    valid = data.weights > 0.0
    w = data.weights[valid]
    diff = (model - data.frames)[:, valid]
    frame_sse = (w[None, :] * diff * diff).sum(axis=1)
    frame_w = float(w.sum())
    sse = float(frame_sse.sum())
    weight_sum = frame_w * data.frames.shape[0]
    if not math.isfinite(sse) or not math.isfinite(weight_sum):
        raise PdError(ErrorCode.NUMERICAL_FAILURE, "cost is not finite")
    cost = sse / weight_sum if weight_sum > 0.0 else 0.0
    frame_costs = frame_sse / frame_w if frame_w > 0.0 else np.zeros_like(frame_sse)
    return CostResult(
        cost=cost,
        sse_sum=sse,
        weight_sum=weight_sum,
        residual_rms=math.sqrt(cost),
        frame_costs=frame_costs,
        n_valid=data.n_valid,
    )


def model_frames_for(problem: Problem, coeffs, defocus=None, method: str = "jacobi") -> np.ndarray:
    """Flat model frames (n_frames, img_total) for the solver's assumed defocus."""
    from .forward import psf_stack

    used = problem.defocus if defocus is None else defocus
    stack = psf_stack(coeffs, used, problem.optics, method=method)
    return stack.reshape(stack.shape[0], -1)
