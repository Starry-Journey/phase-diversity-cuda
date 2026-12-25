#!/usr/bin/env python3
"""Generate the four core result tables and three figures from JSON only.

Every cell comes from a result JSON written by pd_solve / pd_bench /
verify_reference.py.  Nothing is typed by hand and missing data renders as TBD,
so the report can never disagree with the measurements (docs/02 section 5).

Inputs (all optional):
  --reference  results/reference_check.json   schema pd.reference/1
  --solve-dir  results/solve                  schema pd.solve/1, one file per problem
  --bench-dir  results/bench                  schema pd.bench/1
  --ablation   results/ablation.json          schema pd.ablation/1
  --gates      configs/quality_gates.json     frozen quality thresholds
  --out-dir    results/report
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

TBD = "TBD"

ABLATION_TEMPLATE = [
    ("V0", "每候选独立求值"),
    ("V1", "多起点合并成批量"),
    ("V2", "复用输入、工作区与 FFT 计划"),
    ("V3", "合并残差与归约、减少同步"),
    ("V4", "按 Profiler 优化访存或拷贝"),
]

DATASET_ORDER = ["ideal", "detector", "stress", "legacy45"]


# --------------------------------------------------------------------------- helpers
def load_json(path: Path) -> Optional[Dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def median(values: List[float]) -> Optional[float]:
    return float(np.median(np.asarray(values, dtype=np.float64))) if values else None


def percentile(values: List[float], q: float) -> Optional[float]:
    """Nearest-rank percentile, identical to pd_bench's convention."""
    if not values:
        return None
    ordered = sorted(values)
    idx = math.ceil(q * len(ordered))
    return float(ordered[min(idx, len(ordered)) - 1])


def num(value, spec: str = "{:.4g}") -> str:
    if value is None:
        return TBD
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return TBD
    if not math.isfinite(as_float):
        return TBD
    return spec.format(as_float)


def ratio(value: Optional[float], base: Optional[float]) -> str:
    if value is None or base is None or base == 0.0:
        return TBD
    return f"{value / base:.2f}x"


def table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------- solve
def read_solve(path: Path) -> Optional[Dict]:
    doc = load_json(path)
    if not doc or doc.get("schema") != "pd.solve/1":
        return None
    res = doc.get("result", {})
    coeffs = res.get("coeffs", {})
    truth = res.get("truth", {})
    keys = sorted(coeffs.keys(), key=lambda k: int(k[1:]))
    errs = []
    for key in keys:
        got = coeffs.get(key)
        want = truth.get(key, 0.0)
        if got is None or want is None:
            continue
        errs.append(float(got) - float(want))
    return {
        "file": path.name,
        "dataset": doc.get("dataset", "?"),
        "problem_id": doc.get("problem_id", "?"),
        "img_size": doc.get("img_size"),
        "n_frames": doc.get("n_frames"),
        "threads": doc.get("threads"),
        "outcome": res.get("outcome"),
        "status": res.get("status"),
        "wfe": res.get("wavefront_rms"),
        "boundary_hit": bool(res.get("boundary_hit")),
        "pseudo_solution": bool(res.get("pseudo_solution")),
        "underfit_solution": bool(res.get("underfit_solution")),
        "cost": res.get("cost"),
        "cost_true": res.get("cost_true"),
        "cost_zero": res.get("cost_zero"),
        "nfev": res.get("nfev"),
        "stop_reason": res.get("stop_reason"),
        "threshold": doc.get("options", {}).get("success_wfe_threshold"),
        "max_abs_coeff_err": max((abs(e) for e in errs), default=None),
        "coeff_rmse": math.sqrt(sum(e * e for e in errs) / len(errs)) if errs else None,
        "solve_s": doc.get("timing", {}).get("solve_s"),
    }


def dataset_stats(records: List[Dict]) -> Dict:
    n = len(records)
    wfe = [r["wfe"] for r in records if r["wfe"] is not None]
    outcomes = [r["outcome"] for r in records]
    worst = None
    for record in records:
        if record["wfe"] is None:
            continue
        if worst is None or record["wfe"] > worst["wfe"]:
            worst = record
    failed = [
        {
            "problem_id": r["problem_id"],
            "outcome": r["outcome"],
            "wfe": r["wfe"],
            "stop_reason": r["stop_reason"],
            "status": r["status"],
        }
        for r in records
        if r["outcome"] != "converged_ok"
    ]
    return {
        "n": n,
        "median_wfe": median(wfe),
        "p90_wfe": percentile(wfe, 0.90),
        "p95_wfe": percentile(wfe, 0.95),
        "worst_wfe": max(wfe) if wfe else None,
        "worst_problem": worst["problem_id"] if worst else None,
        "success_rate": outcomes.count("converged_ok") / n if n else None,
        "silent_failure_rate": outcomes.count("silent_failure") / n if n else None,
        "failed_reported_rate": outcomes.count("failed_reported") / n if n else None,
        "unclassified_rate": outcomes.count("unclassified") / n if n else None,
        "boundary_rate": sum(1 for r in records if r["boundary_hit"]) / n if n else None,
        "median_nfev": median([r["nfev"] for r in records if r["nfev"] is not None]),
        "median_max_abs_coeff_err": median(
            [r["max_abs_coeff_err"] for r in records if r["max_abs_coeff_err"] is not None]),
        "median_coeff_rmse": median(
            [r["coeff_rmse"] for r in records if r["coeff_rmse"] is not None]),
        "median_cost": median([r["cost"] for r in records if r["cost"] is not None]),
        "median_cost_true": median([r["cost_true"] for r in records if r["cost_true"] is not None]),
        "median_solve_s": median([r["solve_s"] for r in records if r["solve_s"] is not None]),
        "thresholds_used": sorted({r["threshold"] for r in records if r["threshold"] is not None}),
        "failed_samples": failed,
        "records": records,
    }


def evaluate_gate(stats: Dict, gate: Dict) -> str:
    if not gate or not stats.get("n"):
        return "-"
    checks = []
    if "median_wfe_max" in gate and stats["median_wfe"] is not None:
        checks.append(stats["median_wfe"] <= gate["median_wfe_max"])
    if "p95_wfe_max" in gate and stats["p95_wfe"] is not None:
        checks.append(stats["p95_wfe"] <= gate["p95_wfe_max"])
    if "success_rate_min" in gate and stats["success_rate"] is not None:
        checks.append(stats["success_rate"] >= gate["success_rate_min"])
    if not checks:
        return "-"
    return "PASS" if all(checks) else "FAIL"


def quality_tables(solve_records: List[Dict], gates: Dict) -> Dict:
    by_dataset: Dict[str, List[Dict]] = {}
    for record in solve_records:
        by_dataset.setdefault(record["dataset"], []).append(record)
    names = [d for d in DATASET_ORDER if d in by_dataset]
    names += sorted(d for d in by_dataset if d not in DATASET_ORDER)

    stats = {name: dataset_stats(by_dataset[name]) for name in names}
    rows_main, rows_extra = [], []
    for name in names:
        s = stats[name]
        gate = gates.get("datasets", {}).get(name, {})
        rows_main.append([
            name,
            str(s["n"]),
            num(s["median_wfe"], "{:.4f}"),
            num(s["p95_wfe"], "{:.4f}"),
            num(s["worst_wfe"], "{:.4f}"),
            num(s["success_rate"], "{:.1%}"),
            num(s["boundary_rate"], "{:.1%}"),
            num(s["silent_failure_rate"], "{:.1%}"),
            num(s["failed_reported_rate"], "{:.1%}"),
            num(s["median_nfev"], "{:.0f}"),
            evaluate_gate(s, gate),
        ])
        rows_extra.append([
            name,
            num(s["p90_wfe"], "{:.4f}"),
            num(s["median_max_abs_coeff_err"], "{:.4f}"),
            num(s["median_coeff_rmse"], "{:.4f}"),
            num(s["median_cost"], "{:.4e}"),
            num(s["median_cost_true"], "{:.4e}"),
            num(s["median_solve_s"], "{:.3f}"),
            ",".join(num(t, "{:g}") for t in s["thresholds_used"]) or TBD,
        ])
    return {"stats": stats, "rows_main": rows_main, "rows_extra": rows_extra, "names": names}


# --------------------------------------------------------------------------- bench
def read_bench(path: Path) -> Optional[Dict]:
    doc = load_json(path)
    if not doc or doc.get("schema") != "pd.bench/1":
        return None
    doc["_file"] = path.name
    return doc


def pick_main_bench(benches: List[Dict]) -> Optional[Dict]:
    for bench in benches:
        problem = bench.get("problem", {})
        if problem.get("img_size") == 256 and problem.get("n_frames") == 5:
            return bench
    return benches[0] if benches else None


def pick_main_batch(matrix: List[Dict]) -> Optional[int]:
    batches = sorted({row["batch"] for row in matrix})
    if not batches:
        return None
    if 32 in batches:
        return 32
    smaller = [b for b in batches if b <= 64]
    return smaller[-1] if smaller else batches[-1]


def performance_tables(bench: Optional[Dict]) -> Dict:
    empty = {"rows": [], "main_batch": None, "batches": [], "scaling_rows": [],
             "efficiency_rows": [], "solve_rows": [], "environment": None,
             "problem": {}, "file": None}
    if not bench:
        return empty
    matrix = bench.get("batch_matrix", [])
    main_batch = pick_main_batch(matrix)
    env = bench.get("environment", {})
    at_main = [row for row in matrix if row["batch"] == main_batch]
    single = next((row for row in at_main if row["threads"] == 1), None)
    best = max(at_main, key=lambda r: r.get("throughput_cand_per_s", 0.0), default=None)
    peak_rss_kb = bench.get("peak_rss_kb")
    peak_text = num(peak_rss_kb / 1024.0, "{:.0f} MB") if peak_rss_kb else TBD

    rows = []
    if single:
        rows.append([
            "CPU 单线程",
            num(single["median_s"], "{:.4f}"),
            num(single["p95_s"], "{:.4f}"),
            num(single["throughput_cand_per_s"], "{:.1f}"),
            peak_text,
            "1.00x",
        ])
    if best is not None and best is not single:
        rows.append([
            f"CPU OpenMP（最佳 {best['threads']} 线程）",
            num(best["median_s"], "{:.4f}"),
            num(best["p95_s"], "{:.4f}"),
            num(best["throughput_cand_per_s"], "{:.1f}"),
            peak_text,
            ratio(best.get("throughput_cand_per_s"),
                  single.get("throughput_cand_per_s") if single else None),
        ])
    rows.append(["CUDA 优化前（V0）", TBD, TBD, TBD, TBD, TBD])
    rows.append(["CUDA 最终版", TBD, TBD, TBD, TBD, TBD])

    threads = sorted({row["threads"] for row in matrix})
    batches = sorted({row["batch"] for row in matrix})
    lookup = {(row["threads"], row["batch"]): row for row in matrix}
    scaling_rows = []
    for t in threads:
        cells = [str(t)]
        for b in batches:
            row = lookup.get((t, b))
            cells.append(num(row["throughput_cand_per_s"], "{:.1f}") if row else TBD)
        scaling_rows.append(cells)

    # Thread scaling at the main batch size, with the parallel efficiency the
    # performance gate asks for (speedup / threads) and cold start vs warm.
    efficiency_rows = []
    base_throughput = single["throughput_cand_per_s"] if single else None
    for t in threads:
        row = lookup.get((t, main_batch))
        if row and base_throughput:
            speedup = row["throughput_cand_per_s"] / base_throughput
            efficiency_rows.append([
                str(t),
                num(row["throughput_cand_per_s"], "{:.1f}"),
                f"{speedup:.2f}x",
                f"{speedup / t:.1%}",
                num(row.get("cold_first_eval_s"), "{:.4f}"),
                num(row["median_s"], "{:.4f}"),
            ])
        else:
            efficiency_rows.append([str(t), TBD, TBD, TBD, TBD, TBD])

    solve_rows = []
    for entry in bench.get("solve", []):
        solve_rows.append([
            str(entry.get("threads")),
            num(entry.get("median_s"), "{:.3f}"),
            num(entry.get("p95_s"), "{:.3f}"),
            num(entry.get("nfev"), "{:.0f}"),
            entry.get("outcome", TBD),
            num(entry.get("wavefront_rms"), "{:.5f}"),
        ])
    return {
        "rows": rows,
        "main_batch": main_batch,
        "batches": batches,
        "scaling_rows": scaling_rows,
        "efficiency_rows": efficiency_rows,
        "solve_rows": solve_rows,
        "environment": env,
        "problem": bench.get("problem", {}),
        "file": bench.get("_file"),
    }


# --------------------------------------------------------------------------- reference
def reference_tables(doc: Optional[Dict]) -> Dict:
    empty = {"rows": [], "error_rows": [], "cost_row": None, "summary": None}
    if not doc or doc.get("schema") != "pd.reference/1":
        return empty
    rows = []
    for case in doc.get("psf_cases", []):
        rows.append([
            case.get("name"),
            "float64",
            num(case.get("worst_frame_rel_l2"), "{:.3e}"),
            "-",
            "CPU / 1",
            case.get("status", TBD),
        ])
    rows.append(["256x256 x 5 帧（主场景）", "float64", TBD, TBD, "CUDA", TBD])
    rows.append(["256x256 x 5 帧（主场景）", "float32", TBD, TBD, "CUDA", TBD])

    error_rows = [
        [case.get("name"), case.get("expected"), str(case.get("exit_code")), case.get("status")]
        for case in doc.get("negative_cases", [])
    ]
    cost = doc.get("cost_case")
    cost_row = None
    if cost:
        cost_row = [
            num(cost.get("cost_true_rel"), "{:.3e}"),
            num(cost.get("cost_zero_rel"), "{:.3e}"),
            num(cost.get("cost_solution_rel"), "{:.3e}"),
            num(cost.get("wavefront_rms_rel"), "{:.3e}"),
            cost.get("status", TBD),
        ]
    return {"rows": rows, "error_rows": error_rows, "cost_row": cost_row,
            "summary": doc.get("summary")}


# --------------------------------------------------------------------------- ablation
def ablation_table(doc: Optional[Dict]) -> List[List[str]]:
    steps = {}
    if doc and doc.get("schema") == "pd.ablation/1":
        for step in doc.get("steps", []):
            steps[step.get("name")] = step
    rows = []
    previous = None
    for name, change in ABLATION_TEMPLATE:
        step = steps.get(name)
        if not step:
            rows.append([name, change, TBD, TBD, TBD, TBD, TBD])
            continue
        median_s = step.get("median_s")
        rows.append([
            name,
            step.get("change", change),
            step.get("correctness", TBD),
            num(median_s, "{:.4f}"),
            num(step.get("p95_s"), "{:.4f}"),
            ratio(median_s, previous) if previous else "1.00x",
            num(step.get("throughput_cand_per_s"), "{:.1f}"),
        ])
        if median_s:
            previous = median_s
    return rows


# --------------------------------------------------------------------------- figures
def make_figures(out_dir: Path, solve_stats: Dict, bench: Optional[Dict],
                 ablation: Optional[Dict]) -> List[str]:
    notes: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # optional dependency
        return [f"matplotlib 不可用（{exc}），图未生成"]

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if solve_stats:
        names = [n for n in DATASET_ORDER if n in solve_stats]
        names += sorted(n for n in solve_stats if n not in DATASET_ORDER)
        data = [[r["wfe"] for r in solve_stats[n]["records"] if r["wfe"] is not None]
                for n in names]
        if any(data):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.boxplot(data, showfliers=True)
            ax.set_xticks(range(1, len(names) + 1))
            ax.set_xticklabels(names)
            ax.set_ylabel("wavefront RMS error (waves)")
            ax.set_title("Inversion error per difficulty set")
            ax.grid(alpha=0.3, axis="y")
            fig.tight_layout()
            fig.savefig(fig_dir / "error_vs_difficulty.png", dpi=150)
            plt.close(fig)
            notes.append("figures/error_vs_difficulty.png")
    if not notes:
        notes.append("无求解结果，跳过 error_vs_difficulty.png")

    if bench and bench.get("batch_matrix"):
        matrix = bench["batch_matrix"]
        threads = sorted({row["threads"] for row in matrix})
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        for t in threads:
            rows = sorted((r for r in matrix if r["threads"] == t), key=lambda r: r["batch"])
            xs = [r["batch"] for r in rows]
            ax1.plot(xs, [r["median_s"] for r in rows], marker="o", label=f"{t} threads")
            ax1.fill_between(xs, [r["max_s"] for r in rows], [r["min_s"] for r in rows],
                             alpha=0.15)
            ax2.plot(xs, [r["throughput_cand_per_s"] for r in rows], marker="o",
                     label=f"{t} threads")
        ax1.set_xscale("log", base=2)
        ax1.set_yscale("log")
        ax1.set_xlabel("batch size (candidates)")
        ax1.set_ylabel("batch latency (s, median with min-max band)")
        ax1.grid(alpha=0.3)
        ax1.legend()
        ax2.set_xscale("log", base=2)
        ax2.set_xlabel("batch size (candidates)")
        ax2.set_ylabel("throughput (candidates / s)")
        ax2.grid(alpha=0.3)
        ax2.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "batch_scaling.png", dpi=150)
        plt.close(fig)
        notes.append("figures/batch_scaling.png")
    else:
        notes.append("无 bench 结果，跳过 batch_scaling.png")

    if ablation and ablation.get("steps"):
        steps = ablation["steps"]
        names = [s.get("name") for s in steps]
        medians = [s.get("median_s") for s in steps]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(names, medians)
        ax.set_ylabel("main scenario latency (s, median)")
        ax.set_title("Optimisation ablation")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(fig_dir / "ablation.png", dpi=150)
        plt.close(fig)
        notes.append("figures/ablation.png")
    else:
        notes.append("无消融数据（M2/M3），跳过 ablation.png")
    return notes


# --------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="results/reference_check.json")
    parser.add_argument("--solve-dir", default="results/solve")
    parser.add_argument("--bench-dir", default="results/bench")
    parser.add_argument("--ablation", default="results/ablation.json")
    parser.add_argument("--gates", default="configs/quality_gates.json")
    parser.add_argument("--out-dir", default="results/report")
    args = parser.parse_args()

    gates = load_json(Path(args.gates)) or {}
    reference_doc = load_json(Path(args.reference))
    solve_records = []
    solve_dir = Path(args.solve_dir)
    if solve_dir.is_dir():
        for path in sorted(solve_dir.glob("*.json")):
            record = read_solve(path)
            if record:
                solve_records.append(record)
    benches = []
    bench_dir = Path(args.bench_dir)
    if bench_dir.is_dir():
        for path in sorted(bench_dir.glob("*.json")):
            bench = read_bench(path)
            if bench:
                benches.append(bench)
    main_bench = pick_main_bench(benches)
    ablation_doc = load_json(Path(args.ablation))

    quality = quality_tables(solve_records, gates)
    perf = performance_tables(main_bench)
    ref = reference_tables(reference_doc)
    ablation_rows = ablation_table(ablation_doc)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_payload = {
        "generated_by": "python/tools/make_report.py",
        "inputs": {
            "reference": args.reference if reference_doc else None,
            "solve_files": [r["file"] for r in solve_records],
            "bench_files": [b.get("_file") for b in benches],
            "ablation": args.ablation if ablation_doc else None,
        },
        "quality": quality["stats"],
        "performance": {
            "main_bench": perf.get("file"),
            "main_batch": perf.get("main_batch"),
            "rows": perf.get("rows"),
        },
        "reference_summary": ref.get("summary"),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats_payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8")

    figure_notes = make_figures(out_dir, quality["stats"], main_bench, ablation_doc)

    problem = perf.get("problem") or {}
    size = problem.get("img_size")
    frames = problem.get("n_frames")
    problem_text = f"{size}x{size} / {frames} 帧" if size and frames else TBD

    lines: List[str] = []
    lines.append("# 结果报告（自动生成）")
    lines.append("")
    lines.append("> 本文件由 `python/tools/make_report.py` 从结果 JSON 生成，**不要手工编辑**。")
    lines.append("> 缺失的数据一律显示 TBD；门槛为立项目标，基线后允许调整一次，之后冻结。")
    lines.append("")

    lines.append("## 表一 数值一致性")
    lines.append("")
    lines.append(table(["场景", "精度", "PSF 相对误差", "代价误差", "设备/线程", "状态"],
                       ref["rows"] or [[TBD] * 6]))
    lines.append("")
    if ref["cost_row"]:
        lines.append("代价函数与独立参考（相对误差）：")
        lines.append("")
        lines.append(table(["cost_true", "cost_zero", "cost（返回解）", "波前 RMS", "状态"],
                           [ref["cost_row"]]))
        lines.append("")
    if ref["error_rows"]:
        lines.append("错误路径（必须返回明确状态码）：")
        lines.append("")
        lines.append(table(["用例", "期望状态", "退出码", "状态"], ref["error_rows"]))
        lines.append("")

    lines.append("## 表二 反演质量")
    lines.append("")
    lines.append(table(["数据集", "样本数", "中位波前误差", "P95", "最差", "成功率",
                        "边界命中", "静默失败", "报错失败", "nfev 中位", "门槛判定"],
                       quality["rows_main"] or [[TBD] * 11]))
    lines.append("")
    lines.append("补充指标（单系数误差、残差与真值残差、求解耗时、成功阈值口径）：")
    lines.append("")
    lines.append(table(["数据集", "P90", "单系数最大误差中位", "系数 RMSE 中位",
                        "残差 cost 中位", "真值 cost_true 中位", "求解秒中位", "成功阈值"],
                       quality["rows_extra"] or [[TBD] * 8]))
    lines.append("")
    for name in quality["names"]:
        failed = quality["stats"][name]["failed_samples"]
        if not failed:
            continue
        lines.append(f"**{name} 失败样本诊断（保留在统计内）**")
        lines.append("")
        lines.append(table(["problem_id", "outcome", "波前误差", "stop_reason", "status"],
                           [[f["problem_id"], f["outcome"], num(f["wfe"], "{:.4f}"),
                             f["stop_reason"], f["status"]] for f in failed]))
        lines.append("")

    lines.append("## 表三 性能")
    lines.append("")
    if perf.get("environment"):
        env = perf["environment"]
        lines.append(f"环境：{env.get('cpu_model', TBD)}；OpenMP 最大线程 "
                     f"{env.get('omp_max_threads', TBD)}；编译器 {env.get('compiler', TBD)}；"
                     f"FFT {env.get('fft_backend', TBD)}；版本 {env.get('version', TBD)}。")
        lines.append("")
    if perf.get("main_batch"):
        lines.append(f"主场景批量 = {perf['main_batch']} 候选（来源 `{perf.get('file')}`，"
                     f"问题 {problem_text}）。")
        lines.append("")
    lines.append(table(["配置", "中位延迟 (s)", "P95 (s)", "吞吐 (候选/s)", "峰值内存",
                        "相对单线程 CPU"], perf["rows"] or [[TBD] * 6]))
    lines.append("")
    lines.append("> CUDA 行在 M2/M3 完成前保持 TBD；峰值内存一栏 CPU 为进程峰值 RSS。")
    lines.append("")

    lines.append("## 表四 扩展性与消融")
    lines.append("")
    if perf["scaling_rows"]:
        headers = ["线程"] + [f"batch {b}" for b in perf["batches"]]
        lines.append("批量吞吐矩阵（候选/秒）：")
        lines.append("")
        lines.append(table(headers, perf["scaling_rows"]))
        lines.append("")
    if perf.get("efficiency_rows"):
        lines.append("线程扩展与并行效率（主场景批量；并行效率 = 相对单线程加速比 / 线程数）：")
        lines.append("")
        lines.append(table(["线程", "吞吐 (候选/s)", "相对单线程", "并行效率",
                            "冷启动首次求值 (s)", "预热后中位 (s)"],
                           perf["efficiency_rows"]))
        lines.append("")
    if perf["solve_rows"]:
        lines.append("端到端求解（同一问题，重复运行）：")
        lines.append("")
        lines.append(table(["线程", "中位 (s)", "P95 (s)", "nfev", "outcome", "波前误差"],
                           perf["solve_rows"]))
        lines.append("")
    lines.append("优化消融：")
    lines.append("")
    lines.append(table(["版本", "主要变化", "正确性", "主场景中位延迟 (s)", "P95 (s)",
                        "相对上一版", "吞吐 (候选/s)"], ablation_rows))
    lines.append("")

    lines.append("## 图")
    lines.append("")
    for note in figure_notes:
        lines.append(f"- {note}")
    lines.append("")

    (out_dir / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"make_report: wrote {out_dir / 'tables.md'} and {out_dir / 'stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
