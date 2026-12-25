# 结果 JSON 契约

> 结果只以 JSON 落盘；四张表与三张图全部由 `python/tools/make_report.py` 从 JSON 生成，
> 任何数字都不手工抄写。改动字段必须同步 `apps/pd_solve.cpp`、`apps/pd_bench.cpp`、
> `python/tools/verify_reference.py` 与 `python/tools/make_report.py`。

## 通用规则

- 每个文件顶层必须有 `schema`，格式 `pd.<kind>/<major>`；消费者遇到未知 schema 必须拒绝，不得猜测。
- 数值用 `%.17g`（可往返）；**非有限值写 `null`**，不写 NaN/Infinity 字面量。
- 时间单位秒；内存单位写在字段名里（`_kb` / `_mb`）。
- 失败**不靠"很大的代价"**表示：`status`、`outcome` 与诊断字段必须显式给出（docs/01 §6、§8）。
- `results/` 与 `data/` 不入库（.gitignore），由脚本重新生成。

## pd.solve/1（`pd_solve --out`）

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema` | string | 固定 `pd.solve/1` |
| `dataset` / `problem_id` / `dataset_seed` | string / string / uint | 数据集标识与生成种子 |
| `version` / `backend` / `compiler` / `fft_backend` | string | 版本与后端标识（`backend` 本轮恒为 `cpu`） |
| `threads` | int | 实际使用的 CPU 线程数（0 表示 OpenMP 默认） |
| `img_size` / `oversample` / `n_frames` | int | 光学与数据规模 |
| `terms` | string[] | 参与求解的 Noll 项（本轮 `N4..N15`） |
| `options` | object | `n_starts / screen_rounds / screen_perturbations / screen_step0 / n_refine / refine_maxeval / seed / success_wfe_threshold` |
| `result.status` / `status_message` | string | `pd::ErrorCode` 名称与消息 |
| `result.outcome` | string | `converged_ok` / `failed_reported` / `silent_failure` / `unclassified` |
| `result.coeffs` / `truth` | object(N4..N15) | 解与真值系数（waves） |
| `result.cost` / `cost_true` / `cost_zero` | number | 残差代价、真值点代价、零系数代价（加权均方） |
| `result.wavefront_rms` | number | 波前 RMS 误差（λ），光瞳掩膜内数值积分 |
| `result.pseudo_solution` / `underfit_solution` / `zero_baseline` / `boundary_hit` | bool | 双向代价门与边界诊断 |
| `result.gradient_stationary` / `grad_inf` / `grad_ref` | bool / number / number | 相对驻点判据（docs/01 v1.1）；未开探针时 `grad_*` 为 0 |
| `result.residual_rms` / `noise_floor_rms` | number | 残差 RMS 与噪声底 |
| `result.stop_reason` | string | `converged` / `maxeval` / `forced` / `screened_only` 等 |
| `result.nfev` / `screen_batches` / `refine_runs` / `refine_ok` / `dedup_replaced` | int | 求值与批次计数 |
| `result.start_costs` | number[] | 筛选后每个起点的代价 |
| `timing` | object | `prepare_s / solve_s / screen_s / refine_s` |

## pd.bench/1（`pd_bench --out`）

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema` | string | 固定 `pd.bench/1` |
| `environment` | object | `cpu_model / omp_max_threads / compiler / fft_backend / version` |
| `problem` | object | `dataset / problem_id / img_size / fft_size / n_frames` |
| `batch_matrix[]` | object[] | 每个 (threads, batch) 一行：`repeats / warmup / median_s / p95_s / min_s / max_s / throughput_cand_per_s / cold_first_eval_s / prepare_s` |
| `solve[]` | object[] | 每个线程配置一行：`repeats / median_s / p95_s / nfev / outcome / wavefront_rms / screen_s / refine_s` |
| `peak_rss_kb` | int | 进程峰值常驻内存（KB） |

## pd.reference/1（`verify_reference.py --report`）

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema` | string | 固定 `pd.reference/1` |
| `numpy_version` / `python_version` | string | 参考实现环境 |
| `tolerances` | object | `psf_rel_l2`（默认 1e-7）、`cost_rel`（默认 1e-8） |
| `psf_cases[]` | object[] | 场景参数 + `worst_frame_rel_l2 / max_abs_diff / sum_error / negative_pixels / status` |
| `negative_cases[]` | object[] | `argv / expected / exit_code / status / stderr`（错误路径必须返回明确状态码） |
| `cost_case` | object / null | `cost_true_rel / cost_zero_rel / cost_solution_rel / wavefront_rms_rel` 等；未提供 `--pd-sim/--pd-solve` 时为 null |
| `summary` | object | `n_psf_cases / n_negative_cases / cost_case_ran / n_failed / status` |

## pd.ablation/1（M2/M3 产出，报告已预留）

`make_report.py` 读取 `results/ablation.json`；文件缺失时表四的消融部分整列为 TBD。

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema` | string | 固定 `pd.ablation/1` |
| `scenario` | string | 主场景描述（256² × 5 帧 × 12 项 × 32 起点 × float32） |
| `environment` | object | GPU 型号、驱动、CUDA、编译器与编译选项 |
| `steps[]` | object[] | `name`（V0..V4）、`change`、`correctness`、`median_s`、`p95_s`、`throughput_cand_per_s`、`peak_vram_mb`、`notes` |

## 报告侧统计口径（实验前固定）

- 中位数 = 排序后中间值（偶数取两者平均）；P90/P95 = nearest-rank，即 `sorted[ceil(q*n)-1]`（与 `pd_bench` 一致）；最差 = max。
- 成功率 = `outcome == converged_ok` 的比例；另报边界命中率、静默失败率、报错失败率、未分类率。
- 成功阈值取自每个 JSON 的 `options.success_wfe_threshold`；报告原样列出用到的全部取值，
  **口径不一致时必须先修数据，不得在报告里平均或挑选**。
- **失败样本保留在统计内**，并单独输出诊断表（problem_id / outcome / 波前误差 / stop_reason / status）。
- 门槛来自 `configs/quality_gates.json`（立项目标，基线后允许调整一次，之后冻结）。
