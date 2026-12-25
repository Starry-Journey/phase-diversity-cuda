"""Self-tests for the independent numpy reference.

Standard library unittest only, so they run without pytest:
    python -m unittest discover -s python/tests
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd_ref import (  # noqa: E402
    NUM_STATE_TERMS,
    STATE_NOLL,
    ErrorCode,
    OpticalParams,
    PdError,
    compute_cost,
    fnv1a64,
    legacy45_truth,
    load_problem,
    noll_to_nm,
    normalize_model_frames,
    parse_coeffs,
    preprocess,
    psf,
    psf_stack,
    radial_polynomial,
    read_key_value,
    state_index,
    wavefront_rms,
    zernike_basis,
    zernike_value,
)


class ZernikeTests(unittest.TestCase):
    def test_noll_mapping_matches_the_frozen_table(self):
        expected = {
            4: (2, 0), 5: (2, -2), 6: (2, 2),
            7: (3, -1), 8: (3, 1), 9: (3, -3), 10: (3, 3),
            11: (4, 0), 12: (4, 2), 13: (4, -2), 14: (4, 4), 15: (4, -4),
        }
        for noll_j, nm in expected.items():
            self.assertEqual(noll_to_nm(noll_j), nm, f"N{noll_j}")

    def test_radial_formulations_agree(self):
        rho = np.linspace(0.0, 1.0, 257)
        for noll_j in STATE_NOLL:
            n, m = noll_to_nm(noll_j)
            jacobi = radial_polynomial(n, abs(m), rho, method="jacobi")
            factorial = radial_polynomial(n, abs(m), rho, method="factorial")
            self.assertLess(float(np.max(np.abs(jacobi - factorial))), 1e-12, f"N{noll_j}")

    def test_known_values(self):
        self.assertAlmostEqual(float(zernike_value(2, 0, 1.0, 0.0)), math.sqrt(3.0), places=12)
        self.assertAlmostEqual(float(zernike_value(2, 0, 0.0, 0.0)), -math.sqrt(3.0), places=12)
        self.assertAlmostEqual(float(zernike_value(2, -2, 1.0, math.pi / 4.0)),
                               math.sqrt(6.0), places=12)
        self.assertAlmostEqual(float(zernike_value(4, 0, 1.0, 0.0)), math.sqrt(5.0), places=12)

    def test_basis_is_orthonormal_on_the_masked_pupil(self):
        # The endpoint-inclusive grid with a hard mask only approximates the
        # continuum orthonormality: at 64^2 the worst Gram entry is ~2.3e-2.
        _, terms = zernike_basis(OpticalParams(img_size=64, oversample=2))
        gram = terms @ terms.T / terms.shape[1]
        worst = float(np.max(np.abs(gram - np.eye(NUM_STATE_TERMS))))
        self.assertLess(worst, 5e-2)

    def test_parse_coeffs_labels_and_errors(self):
        values = parse_coeffs("N4=0.5,Z9=0.25")
        self.assertAlmostEqual(float(values[state_index(4)]), 0.5)
        self.assertAlmostEqual(float(values[state_index(7)]), 0.25)  # legacy Z9 -> N7
        with self.assertRaises(PdError) as ctx:
            parse_coeffs("N4=0.1,N4=0.2")
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARGUMENT)
        with self.assertRaises(PdError):
            parse_coeffs("N2=0.1")
        with self.assertRaises(PdError):
            parse_coeffs("Q9=0.1")
        with self.assertRaises(PdError) as ctx:
            parse_coeffs("N4=nan")
        self.assertEqual(ctx.exception.code, ErrorCode.NON_FINITE_INPUT)

    def test_legacy45_truth(self):
        values = legacy45_truth()
        self.assertAlmostEqual(float(values[state_index(4)]), 1.4728, places=4)
        self.assertAlmostEqual(float(values[state_index(8)]), 0.1714, places=4)
        self.assertAlmostEqual(float(values[state_index(7)]), 0.18, places=4)
        self.assertEqual(int(np.count_nonzero(values)), 3)

    def test_wavefront_rms_definition(self):
        params = OpticalParams(img_size=64, oversample=2)
        _, terms = zernike_basis(params)
        zero = np.zeros(NUM_STATE_TERMS)
        self.assertEqual(wavefront_rms(zero, zero, terms), 0.0)
        delta = np.zeros(NUM_STATE_TERMS)
        delta[state_index(8)] = 0.2
        rms = wavefront_rms(delta, zero, terms)
        # each basis term has unit RMS on the unit disk, so the metric is ~|dc|
        self.assertAlmostEqual(rms, 0.2, delta=0.2 * 5e-2)


class ForwardTests(unittest.TestCase):
    def setUp(self):
        # oversample = 1 keeps the block sum trivial, which makes the exact
        # symmetry invariants below hold without discretisation artefacts.
        self.params = OpticalParams(img_size=32, oversample=1)
        self.zero = np.zeros(NUM_STATE_TERMS)

    def test_frames_are_normalised_and_non_negative(self):
        stack = psf_stack(legacy45_truth(), [-1.0, 0.0, 1.0], self.params)
        self.assertEqual(stack.shape, (3, 32, 32))
        for frame in stack:
            self.assertAlmostEqual(float(frame.sum()), 1.0, places=12)
            self.assertTrue(bool(np.all(frame >= 0.0)))

    def test_diffraction_peak_sits_on_the_dc_pixel(self):
        frame = psf(self.zero, 0.0, self.params)
        self.assertEqual(np.unravel_index(int(np.argmax(frame)), frame.shape), (16, 16))

    def test_zero_aberration_is_centrosymmetric(self):
        frame = psf(self.zero, 0.0, self.params)
        mirrored = np.roll(frame[::-1, ::-1], 1, axis=(0, 1))
        self.assertTrue(bool(np.allclose(frame, mirrored, atol=1e-12)))

    def test_defocus_sign_does_not_matter_without_aberration(self):
        plus = psf(self.zero, 1.0, self.params)
        minus = psf(self.zero, -1.0, self.params)
        self.assertTrue(bool(np.allclose(plus, minus, atol=1e-12)))

    def test_defocus_lowers_the_peak(self):
        sharp = psf(self.zero, 0.0, self.params)
        blurred = psf(self.zero, 1.0, self.params)
        self.assertLess(float(blurred.max()), float(sharp.max()))

    def test_aberration_changes_the_psf(self):
        coeffs = np.zeros(NUM_STATE_TERMS)
        coeffs[state_index(7)] = 0.3
        self.assertFalse(bool(np.allclose(psf(coeffs, 0.0, self.params),
                                          psf(self.zero, 0.0, self.params))))

    def test_invalid_inputs_raise_explicit_codes(self):
        bad = np.zeros(NUM_STATE_TERMS)
        bad[0] = np.nan
        with self.assertRaises(PdError) as ctx:
            psf_stack(bad, [0.0], self.params)
        self.assertEqual(ctx.exception.code, ErrorCode.NON_FINITE_INPUT)
        with self.assertRaises(PdError) as ctx:
            psf_stack(self.zero, [float("nan")], self.params)
        self.assertEqual(ctx.exception.code, ErrorCode.NON_FINITE_INPUT)
        with self.assertRaises(PdError) as ctx:
            psf_stack(self.zero, [], self.params)
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_DIMENSION)
        with self.assertRaises(PdError) as ctx:
            psf_stack(np.zeros(3), [0.0], self.params)
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_DIMENSION)
        with self.assertRaises(PdError) as ctx:
            psf_stack(self.zero, [0.0], OpticalParams(img_size=100, oversample=1))
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_DIMENSION)


class DatasetTests(unittest.TestCase):
    img_size = 4
    oversample = 2

    def _write(self, directory: Path, frames, mask=None, variance=None, background=0.0,
               exposure=1.0, truth="N4=0.1"):
        directory.mkdir(parents=True, exist_ok=True)
        lines = [
            "# unit test problem",
            "format_version = 1",
            "dataset = unit",
            "problem_id = 0",
            "seed = 7",
            f"img_size = {self.img_size}",
            f"oversample = {self.oversample}",
            "pupil_radius = 0.45",
            "defocus = -1,1",
            "defocus_true = -1,1",
            f"truth = {truth}",
            f"background = {background}",
            f"exposure = {exposure}",
        ]
        for index, frame in enumerate(frames):
            name = f"frame_{index:03d}.f32"
            raw = np.asarray(frame, dtype="<f4").tobytes()
            (directory / name).write_bytes(raw)
            lines.append(f"frame_{index} = {name}")
            lines.append(f"frame_{index}_fnv1a64 = {fnv1a64(raw):016x}")
        if mask is not None:
            (directory / "mask.u8").write_bytes(np.asarray(mask, dtype=np.uint8).tobytes())
            lines.append("mask = mask.u8")
        if variance is not None:
            (directory / "variance.f32").write_bytes(np.asarray(variance, dtype="<f4").tobytes())
            lines.append("variance = variance.f32")
        (directory / "manifest.cfg").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _peak_frames(self):
        total = self.img_size * self.img_size
        first = np.ones(total)
        first[0] = 100.0
        second = np.full(total, 2.0)
        second[0] = 200.0
        return [first, second]

    def test_fnv1a64_known_vectors(self):
        self.assertEqual(fnv1a64(b""), 0xCBF29CE484222325)
        self.assertEqual(fnv1a64(b"a"), 0xAF63DC4C8601EC8C)

    def test_key_value_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kv.cfg"
            path.write_text("# comment\nkey = value\n\nother=1 # trailing\n", encoding="utf-8")
            self.assertEqual(read_key_value(path), {"key": "value", "other": "1"})
            path.write_text("no equals sign\n", encoding="utf-8")
            with self.assertRaises(PdError) as ctx:
                read_key_value(path)
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARGUMENT)

    def test_round_trip_and_hash_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "problem"
            frames = self._peak_frames()
            self._write(directory, frames)
            problem = load_problem(directory, verify_hashes=True)
            self.assertEqual(problem.optics.img_size, self.img_size)
            self.assertEqual(problem.defocus, [-1.0, 1.0])
            self.assertTrue(np.allclose(problem.frames[0], frames[0]))
            self.assertAlmostEqual(float(problem.truth[state_index(4)]), 0.1)

            # tamper with a frame: the manifest hash must catch it
            tampered = np.full(self.img_size * self.img_size, 3.0, dtype="<f4")
            (directory / "frame_001.f32").write_bytes(tampered.tobytes())
            with self.assertRaises(PdError) as ctx:
                load_problem(directory, verify_hashes=True)
            self.assertEqual(ctx.exception.code, ErrorCode.IO_ERROR)
            load_problem(directory, verify_hashes=False)

    def test_missing_frame_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "problem"
            self._write(directory, self._peak_frames())
            (directory / "frame_001.f32").unlink()
            with self.assertRaises(PdError) as ctx:
                load_problem(directory)
            self.assertEqual(ctx.exception.code, ErrorCode.MISSING_FRAME)

    def test_preprocess_uses_the_median_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "problem"
            self._write(directory, self._peak_frames())
            data = preprocess(load_problem(directory))
            self.assertAlmostEqual(float(data.background_used[0]), 1.0)
            self.assertAlmostEqual(float(data.background_used[1]), 2.0)
            for frame in data.frames:
                self.assertAlmostEqual(float(frame.sum()), 1.0, places=12)
            self.assertEqual(data.n_valid, self.img_size * self.img_size)

    def test_cost_matches_a_hand_computed_value(self):
        total = self.img_size * self.img_size
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "problem"
            self._write(directory, self._peak_frames())
            data = preprocess(load_problem(directory))

            model = np.zeros((2, total))
            model[:, 1] = 1.0  # peak on the wrong pixel
            normalised = normalize_model_frames(model, data.weights)
            result = compute_cost(data, normalised)
            self.assertAlmostEqual(result.sse_sum, 4.0, places=12)
            self.assertAlmostEqual(result.weight_sum, 2.0 * total, places=12)
            self.assertAlmostEqual(result.cost, 4.0 / (2.0 * total), places=12)
            self.assertAlmostEqual(result.residual_rms, math.sqrt(result.cost), places=12)

            # with a variance map the weights change the value
            variance = np.ones(total)
            variance[0] = 4.0
            self._write(directory, self._peak_frames(), variance=variance)
            weighted = preprocess(load_problem(directory))
            result = compute_cost(weighted, normalize_model_frames(model, weighted.weights))
            expected_sse = 2.0 * (0.25 + 1.0)
            expected_wsum = 2.0 * (0.25 + (total - 1))
            self.assertAlmostEqual(result.cost, expected_sse / expected_wsum, places=12)

    def test_invalid_masks_and_exposure_are_rejected(self):
        total = self.img_size * self.img_size
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "problem"
            self._write(directory, self._peak_frames(), mask=np.full(total, 2, dtype=np.uint8))
            with self.assertRaises(PdError) as ctx:
                preprocess(load_problem(directory))
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_MASK)

            self._write(directory, self._peak_frames(), mask=np.zeros(total, dtype=np.uint8))
            with self.assertRaises(PdError) as ctx:
                preprocess(load_problem(directory))
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_MASK)

            self._write(directory, self._peak_frames(), exposure=-1.0)
            with self.assertRaises(PdError) as ctx:
                preprocess(load_problem(directory))
            self.assertEqual(ctx.exception.code, ErrorCode.NEGATIVE_EXPOSURE)

    def test_zero_energy_model_is_rejected(self):
        total = self.img_size * self.img_size
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "problem"
            self._write(directory, self._peak_frames())
            data = preprocess(load_problem(directory))
            with self.assertRaises(PdError) as ctx:
                normalize_model_frames(np.zeros((2, total)), data.weights)
            self.assertEqual(ctx.exception.code, ErrorCode.NUMERICAL_FAILURE)


if __name__ == "__main__":
    unittest.main()
