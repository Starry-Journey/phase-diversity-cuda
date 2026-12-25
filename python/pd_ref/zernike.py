"""Noll/OSA Zernike basis, frozen convention (docs/01 section 1).

State vector: Noll N4..N15 (12 terms), coefficients in waves.
Normalisation: sqrt(n+1) for m == 0, sqrt(2(n+1)) otherwise; m > 0 uses
cos(m*theta), m < 0 uses sin(|m|*theta).

The radial polynomial is available through two independent formulations:

* "jacobi"    R_n^|m|(rho) = (-1)^k rho^|m| P_k^(|m|,0)(1 - 2 rho^2), k = (n-|m|)/2,
              with P evaluated by the three-term recurrence (default);
* "factorial" the classical closed sum over factorials.

The C++ core uses the factorial sum, so "jacobi" is an independent check.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from .errors import ErrorCode, PdError

FIRST_STATE_NOLL = 4
LAST_STATE_NOLL = 15
NUM_STATE_TERMS = LAST_STATE_NOLL - FIRST_STATE_NOLL + 1
STATE_NOLL = tuple(range(FIRST_STATE_NOLL, LAST_STATE_NOLL + 1))

# Legacy engineering labels kept as aliases only (docs/01 section 1).
LEGACY_ALIASES = {"Z4": 4, "Z8": 8, "Z9": 7}


def state_index(noll_j: int) -> int:
    """Index into the 12-term state vector (noll - 4)."""
    if not FIRST_STATE_NOLL <= noll_j <= LAST_STATE_NOLL:
        raise PdError(ErrorCode.INVALID_ARGUMENT, f"N{noll_j} is outside the state N4..N15")
    return noll_j - FIRST_STATE_NOLL


def noll_to_nm(j: int) -> Tuple[int, int]:
    """Noll j -> (n, m); even j uses cos, odd j uses sin."""
    if j < 1:
        raise PdError(ErrorCode.INVALID_ARGUMENT, f"Noll index must be >= 1, got {j}")
    n = 0
    while j > (n + 1) * (n + 2) // 2:
        n += 1
    k = j - n * (n + 1) // 2  # 1-based position inside the shell
    if n % 2 == 0:
        am = 2 * (k // 2)
    else:
        am = 2 * ((k - 1) // 2) + 1
    m = am if j % 2 == 0 else -am
    return n, m


def _jacobi(k: int, alpha: int, beta: int, x: np.ndarray) -> np.ndarray:
    """Jacobi polynomial P_k^{(alpha,beta)}(x) via the three-term recurrence."""
    if k < 0:
        raise PdError(ErrorCode.INVALID_ARGUMENT, "Jacobi degree must not be negative")
    p0 = np.ones_like(x)
    if k == 0:
        return p0
    a = float(alpha)
    b = float(beta)
    p1 = 0.5 * ((a + b + 2.0) * x + (a - b))
    if k == 1:
        return p1
    for n in range(1, k):
        two_n_ab = 2.0 * n + a + b
        denom = 2.0 * (n + 1) * (n + a + b + 1.0) * two_n_ab
        numer = (two_n_ab + 1.0) * (two_n_ab * (two_n_ab + 2.0) * x + a * a - b * b)
        numer = numer * p1
        numer = numer - 2.0 * (n + a) * (n + b) * (two_n_ab + 2.0) * p0
        p2 = numer / denom
        p0, p1 = p1, p2
    return p1


def radial_polynomial(n: int, am: int, rho, method: str = "jacobi") -> np.ndarray:
    """R_n^{am}(rho) with am >= 0 and (n - am) even."""
    if am < 0 or am > n or (n - am) % 2 != 0:
        raise PdError(ErrorCode.INVALID_ARGUMENT, f"invalid (n, |m|) = ({n}, {am})")
    rho = np.asarray(rho, dtype=np.float64)
    k = (n - am) // 2
    if method == "jacobi":
        return ((-1.0) ** k) * np.power(rho, am) * _jacobi(k, am, 0, 1.0 - 2.0 * rho * rho)
    if method == "factorial":
        total = np.zeros_like(rho)
        for s in range(k + 1):
            num = math.factorial(n - s)
            den = (
                math.factorial(s)
                * math.factorial((n + am) // 2 - s)
                * math.factorial((n - am) // 2 - s)
            )
            sign = -1.0 if s % 2 else 1.0
            total = total + sign * (num / den) * np.power(rho, n - 2 * s)
        return total
    raise PdError(ErrorCode.INVALID_ARGUMENT, f"unknown radial method '{method}'")


def zernike_value(n: int, m: int, rho, theta, method: str = "jacobi") -> np.ndarray:
    """Noll/OSA normalised Zernike value at (rho, theta)."""
    am = abs(m)
    norm = math.sqrt(n + 1.0) if am == 0 else math.sqrt(2.0 * (n + 1.0))
    rad = radial_polynomial(n, am, rho, method=method)
    if m > 0:
        return norm * rad * np.cos(am * np.asarray(theta, dtype=np.float64))
    if m < 0:
        return norm * rad * np.sin(am * np.asarray(theta, dtype=np.float64))
    return norm * rad


def parse_term_label(label: str) -> int:
    text = label.strip()
    if len(text) >= 2 and text[0] in "Nn":
        try:
            j = int(text[1:])
        except ValueError:
            j = -1
        if 1 <= j <= LAST_STATE_NOLL:
            return j
        raise PdError(ErrorCode.INVALID_ARGUMENT, f"Noll label out of range (N1..N15): {label}")
    upper = text.upper()
    if upper in LEGACY_ALIASES:
        return LEGACY_ALIASES[upper]
    raise PdError(
        ErrorCode.INVALID_ARGUMENT,
        f"unknown Zernike label '{label}' (use N4..N15; legacy Z4/Z8/Z9)",
    )


def parse_coeffs(spec: str) -> np.ndarray:
    """'N4=0.1,N7=-0.05' -> state vector (missing terms are zero)."""
    out = np.zeros(NUM_STATE_TERMS, dtype=np.float64)
    if not spec.strip():
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise PdError(ErrorCode.INVALID_ARGUMENT, f"coefficient item without '=': '{item}'")
        label, value = item.split("=", 1)
        noll_j = parse_term_label(label)
        idx = state_index(noll_j)
        if out[idx] != 0.0:
            raise PdError(ErrorCode.INVALID_ARGUMENT, f"duplicate coefficient for N{noll_j}")
        try:
            v = float(value)
        except ValueError as exc:
            raise PdError(
                ErrorCode.INVALID_ARGUMENT, f"coefficient value is not a number: '{value}'"
            ) from exc
        if not math.isfinite(v):
            raise PdError(ErrorCode.NON_FINITE_INPUT, f"coefficient N{noll_j} is not finite")
        out[idx] = v
    return out


def coeffs_to_string(coeffs) -> str:
    values = np.asarray(coeffs, dtype=np.float64)
    if values.shape != (NUM_STATE_TERMS,):
        raise PdError(ErrorCode.INVALID_DIMENSION, "coefficient vector must hold 12 terms")
    return ",".join(f"N{FIRST_STATE_NOLL + k}={values[k]:.17g}" for k in range(NUM_STATE_TERMS))


def legacy45_truth() -> np.ndarray:
    """Legacy 45 degree regression truth (= old make_aberration_model(45))."""
    delta = math.pi / 4.0
    c = np.zeros(NUM_STATE_TERMS, dtype=np.float64)
    c[state_index(4)] = 1.8 * math.sin(delta) + 0.2
    c[state_index(8)] = 0.20 * math.sin(delta) + 0.03
    c[state_index(7)] = 0.16 * math.sin(delta + math.pi / 4.0) + 0.02
    return c
