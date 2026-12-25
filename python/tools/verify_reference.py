#!/usr/bin/env python3
"""Verify the C++ core against the independent numpy reference.

Correctness gate, docs/02 section 1:

* forward model: normalised PSF relative L2 error <= 1e-7 (float64), for several
  image sizes, frame counts, defocus sets (including zero and duplicated
  defocus), pupil radii, obscurations and aberration states;
* cost function: cost at the truth and at the zero state, plus the cost of the
  returned solution, against the reference implementation;
* error paths: every invalid input must produce an explicit status code, never
  a NaN or a huge cost.

Exit code 0 = every case passed, 1 = at least one failure.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd_ref import (  # noqa: E402
    NUM_STATE_TERMS,
    OpticalParams,
    PdError,
    coeffs_to_string,
    compute_cost,
    load_problem,
    model_frames_for,
    normalize_model_frames,
    parse_coeffs,
    preprocess,
    psf_stack,
    read_key_value,
    wavefront_rms,
    zernike_basis,
)
from pd_ref.dataset import parse_float_list  # noqa: E402

PSF_CASES = [
    dict(name="64x3_zero_aberration", img_size=64, oversample=2, pupil_radius=0.45,
         obscuration=0.0, defocus=[-1.0, 0.0, 1.0], coeffs=""),
    dict(name="64x3_legacy45", img_size=64, oversample=2, pupil_radius=0.45,
         obscuration=0.0, defocus=[-1.0, 0.0, 1.0], coeffs="N4=1.4728,N8=0.1714,N7=0.18"),
    dict(name="64x4_duplicate_defocus", img_size=64, oversample=2, pupil_radius=0.45,
         obscuration=0.0, defocus=[-1.0, -1.0, 1.0, 1.0], coeffs="N5=0.2,N6=-0.15"),
    dict(name="64x2_zero_defocus", img_size=64, oversample=2, pupil_radius=0.45,
         obscuration=0.0, defocus=[0.0, 0.0], coeffs="N11=0.25"),
    dict(name="32x2_oversample4", img_size=32, oversample=4, pupil_radius=0.45,
         obscuration=0.0, defocus=[-0.5, 0.5], coeffs="N4=0.4,N7=-0.2,N12=0.1"),
    dict(name="128x5_main_like", img_size=128, oversample=2, pupil_radius=0.45,
         obscuration=0.0, defocus=[-2.0, -1.0, 0.0, 1.0, 2.0],
         coeffs=("N4=0.31,N5=-0.12,N6=0.08,N7=0.10,N8=-0.05,N9=0.04,"
                 "N10=-0.03,N11=0.06,N12=0.02,N13=-0.02,N14=0.01,N15=-0.01")),
    dict(name="64x3_obscuration", img_size=64, oversample=2, pupil_radius=0.5,
         obscuration=0.3, defocus=[-1.0, 0.0, 1.0], coeffs="N4=0.3,N8=0.1"),
    dict(name="64x2_full_pupil", img_size=64, oversample=2, pupil_radius=1.0,
         obscuration=0.0, defocus=[-0.75, 0.75], coeffs="N6=0.2"),
    dict(name="16x2_tiny", img_size=16, oversample=2, pupil_radius=0.45,
         obscuration=0.0, defocus=[0.0, 1.0], coeffs="N4=0.5"),
]

# Every entry must fail with an explicit status; "expect" is matched against stderr.
NEGATIVE_CASES = [
    dict(name="nan_coefficient", args=["--coeffs", "N4=nan"], expect="kNonFiniteInput"),
    dict(name="inf_coefficient", args=["--coeffs", "N7=inf"], expect="kNonFiniteInput"),
    dict(name="non_power_of_two", args=["--img-size", "100", "--oversample", "1"],
         expect="kInvalidDimension"),
    dict(name="zero_img_size", args=["--img-size", "0"], expect="kInvalidDimension"),
    dict(name="pupil_radius_zero", args=["--pupil-radius", "0"], expect="kInvalidArgument"),
    dict(name="obscuration_one", args=["--obscuration", "1.0"], expect="kInvalidArgument"),
    dict(name="bad_defocus_list", args=["--defocus", "1,abc"], expect="kInvalidArgument"),
    dict(name="unknown_option", args=["--bogus", "1"], expect="unknown option"),
    dict(name="unknown_label", args=["--coeffs", "Q9=0.1"], expect="kInvalidArgument"),
    dict(name="term_outside_state", args=["--coeffs", "N2=0.1"], expect="kInvalidArgument"),
    dict(name="duplicate_term", args=["--coeffs", "N4=0.1,N4=0.2"], expect="kInvalidArgument"),
]


def run(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.sum((a - b) ** 2))
    den = float(np.sum(b * b))
    if den <= 0.0:
        return float("inf") if num > 0.0 else 0.0
    return math.sqrt(num / den)


def psf_case(pd_dump: Path, case: Dict, work_dir: Path, tol: float) -> Dict:
    out_dir = work_dir / case["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(pd_dump),
        "--out", str(out_dir),
        "--img-size", str(case["img_size"]),
        "--oversample", str(case["oversample"]),
        "--pupil-radius", repr(case["pupil_radius"]),
        "--obscuration", repr(case["obscuration"]),
        "--defocus", ",".join(repr(d) for d in case["defocus"]),
    ]
    if case["coeffs"]:
        cmd += ["--coeffs", case["coeffs"]]
    proc = run(cmd)
    record = dict(case, status="FAIL", worst_frame_rel_l2=None, max_abs_diff=None,
                  sum_error=None, note="")
    if proc.returncode != 0:
        record["note"] = f"pd_dump exited with {proc.returncode}: {proc.stderr.strip()}"
        return record

    cfg = read_key_value(out_dir / "dump.cfg")
    optics = OpticalParams(
        img_size=int(cfg["img_size"]),
        oversample=int(cfg["oversample"]),
        pupil_radius=float(cfg["pupil_radius"]),
        obscuration=float(cfg.get("obscuration", "0")),
    )
    defocus = parse_float_list(cfg["defocus"])
    coeffs = parse_coeffs(cfg["coeffs"])
    reference = psf_stack(coeffs, defocus, optics).reshape(len(defocus), -1)
    mine = np.fromfile(out_dir / cfg["psf"], dtype="<f8").reshape(len(defocus), -1)
    if mine.shape != reference.shape:
        record["note"] = f"shape mismatch: {mine.shape} vs {reference.shape}"
        return record

    worst = max(rel_l2(mine[f], reference[f]) for f in range(len(defocus)))
    record["worst_frame_rel_l2"] = worst
    record["max_abs_diff"] = float(np.max(np.abs(mine - reference)))
    record["sum_error"] = float(np.max(np.abs(mine.sum(axis=1) - 1.0)))
    record["negative_pixels"] = int(np.sum(mine < 0.0))
    ok = worst <= tol and record["sum_error"] <= 1e-12 and record["negative_pixels"] == 0
    record["status"] = "PASS" if ok else "FAIL"
    if not ok:
        record["note"] = f"tolerance {tol:g} exceeded or normalisation violated"
    return record


def negative_case(pd_dump: Path, case: Dict, work_dir: Path) -> Dict:
    out_dir = work_dir / ("neg_" + case["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(pd_dump), "--out", str(out_dir)] + case["args"]
    proc = run(cmd)
    stderr = (proc.stderr or "") + (proc.stdout or "")
    ok = proc.returncode != 0 and case["expect"] in stderr
    return dict(
        name=case["name"],
        argv=case["args"],
        expected=case["expect"],
        exit_code=proc.returncode,
        status="PASS" if ok else "FAIL",
        stderr=stderr.strip()[:400],
    )


def coeffs_from_json(mapping: Dict[str, float]) -> np.ndarray:
    values = np.zeros(NUM_STATE_TERMS, dtype=np.float64)
    for label, value in mapping.items():
        values[int(label[1:]) - 4] = float(value)
    return values


def cost_case(pd_sim: Path, pd_solve: Path, config: Optional[Path], work_dir: Path,
              tol: float) -> Dict:
    record: Dict = {"status": "FAIL", "note": ""}
    sim_dir = work_dir / "sim"
    proc = run([
        str(pd_sim), "--out", str(sim_dir), "--dataset", "refcheck", "--preset", "detector",
        "--problems", "1", "--seed", "20261225", "--img-size", "64", "--defocus", "-1,0,1",
    ])
    if proc.returncode != 0:
        record["note"] = f"pd_sim failed: {proc.stderr.strip()}"
        return record

    problem_dir = sim_dir / "problem_000"
    out_json = work_dir / "solve.json"
    cmd = [
        str(pd_solve), "--problem", str(problem_dir), "--out", str(out_json),
        # Screening only: keeps the check independent of the NLopt backend.
        "--refine", "0", "--starts", "4", "--screen-rounds", "1",
        "--screen-perturbations", "2", "--seed", "20261225",
    ]
    if config is not None:
        cmd += ["--config", str(config)]
    proc = run(cmd)
    if proc.returncode != 0:
        record["note"] = f"pd_solve failed: {proc.stderr.strip()}"
        return record

    try:
        problem = load_problem(problem_dir, verify_hashes=True)
    except PdError as exc:
        record["note"] = f"dataset integrity check failed: {exc}"
        return record
    data = preprocess(problem)
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    result = doc["result"]

    zero = np.zeros(NUM_STATE_TERMS, dtype=np.float64)
    ref_true = compute_cost(data, normalize_model_frames(model_frames_for(problem, problem.truth),
                                                         data.weights))
    ref_zero = compute_cost(data, normalize_model_frames(model_frames_for(problem, zero),
                                                         data.weights))
    solution = coeffs_from_json(result["coeffs"])
    ref_solution = compute_cost(data, normalize_model_frames(model_frames_for(problem, solution),
                                                             data.weights))
    _, terms = zernike_basis(problem.optics)
    ref_wfe = wavefront_rms(solution, problem.truth, terms)

    def rel(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-300)

    record.update({
        "problem": str(problem_dir),
        "manifest_hashes_verified": True,
        "cost_true_cpp": result["cost_true"],
        "cost_true_ref": ref_true.cost,
        "cost_true_rel": rel(result["cost_true"], ref_true.cost),
        "cost_zero_cpp": result["cost_zero"],
        "cost_zero_ref": ref_zero.cost,
        "cost_zero_rel": rel(result["cost_zero"], ref_zero.cost),
        "cost_solution_cpp": result["cost"],
        "cost_solution_ref": ref_solution.cost,
        "cost_solution_rel": rel(result["cost"], ref_solution.cost),
        "wavefront_rms_cpp": result["wavefront_rms"],
        "wavefront_rms_ref": ref_wfe,
        "wavefront_rms_rel": rel(result["wavefront_rms"], ref_wfe),
        "sse_sum_ref": ref_true.sse_sum,
        "weight_sum_ref": ref_true.weight_sum,
        "tolerance": tol,
    })
    ok = all(record[key] <= tol for key in
             ("cost_true_rel", "cost_zero_rel", "cost_solution_rel", "wavefront_rms_rel"))
    record["status"] = "PASS" if ok else "FAIL"
    if not ok:
        record["note"] = f"relative error above {tol:g}"
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pd-dump", required=True)
    parser.add_argument("--pd-sim", default=None)
    parser.add_argument("--pd-solve", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--tol-psf", type=float, default=1e-7)
    parser.add_argument("--tol-cost", type=float, default=1e-8)
    args = parser.parse_args()

    pd_dump = Path(args.pd_dump)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    psf_records = [psf_case(pd_dump, case, work_dir, args.tol_psf) for case in PSF_CASES]
    negative_records = [negative_case(pd_dump, case, work_dir) for case in NEGATIVE_CASES]

    cost_record = None
    if args.pd_sim and args.pd_solve:
        config = Path(args.config) if args.config else None
        cost_record = cost_case(Path(args.pd_sim), Path(args.pd_solve), config, work_dir,
                                args.tol_cost)

    failures = [r for r in psf_records if r["status"] != "PASS"]
    failures += [r for r in negative_records if r["status"] != "PASS"]
    if cost_record is not None and cost_record["status"] != "PASS":
        failures.append(cost_record)

    report = {
        "schema": "pd.reference/1",
        "generator": "python/tools/verify_reference.py",
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "tolerances": {"psf_rel_l2": args.tol_psf, "cost_rel": args.tol_cost},
        "psf_cases": psf_records,
        "negative_cases": negative_records,
        "cost_case": cost_record,
        "summary": {
            "n_psf_cases": len(psf_records),
            "n_negative_cases": len(negative_records),
            "cost_case_ran": cost_record is not None,
            "n_failed": len(failures),
            "status": "PASS" if not failures else "FAIL",
        },
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")

    print("reference check (CPU float64 vs independent numpy reference)")
    for record in psf_records:
        worst = record["worst_frame_rel_l2"]
        worst_text = "n/a" if worst is None else f"{worst:.3e}"
        print(f"  psf  {record['status']:4s} {record['name']:26s} rel L2 {worst_text}")
    for record in negative_records:
        print(f"  err  {record['status']:4s} {record['name']:26s} exit {record['exit_code']}"
              f" ({record['expected']})")
    if cost_record is not None:
        print(f"  cost {cost_record['status']:4s} cost_true rel {cost_record.get('cost_true_rel')}"
              f" cost_zero rel {cost_record.get('cost_zero_rel')}")
    else:
        print("  cost SKIP (no --pd-sim/--pd-solve given)")
    print(f"  report: {report_path}  status={report['summary']['status']}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
