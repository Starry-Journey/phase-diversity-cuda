# phase-diversity-cuda

把原科研课题（相位差分波前反演）重构成一个**可独立运行的批量求解引擎**：冻结物理模型与 Zernike 口径，
CPU 参考后端 + 批量求值接口，CUDA 批量后端在 M2 接入。仓库只保留求解引擎本身，
Qt / FEA / Zemax / 控制补偿 / CNN / 数据库 / Web API / 分布式调度都不在本仓内，后续需要时通过接口接入。

## 本轮范围（M0 + M1）

已交付：

- **设计包**：`docs/01–06`（口径冻结清单、验收标准与流程、架构与模块契约、实施路线图、旧仓对照、结果 JSON 契约）。
- **仓库骨架**：CMake + CMakePresets（cpu / cpu-debug / cpu-asan / cuda）、.clang-format、.editorconfig、.gitignore、pyproject、CI 工作流。
- **CPU 核心库**：状态码、Zernike(N4–N15)、光瞳网格、FFT 后端（FFTW 或内置 radix-2）、前向模型、
  观测预处理、代价函数、问题契约、数据集 I/O、确定性 RNG、CPU 批量求值器、求解服务（批量筛选 + BOBYQA）。
- **CLI**：`pd_sim`（数据生成）、`pd_solve`（单题求解 + JSON）、`pd_bench`（性能基线）、`pd_dump`（前向导出）。
- **测试**：C++ 单测 + 金标 + 与独立参考的一致性检查（CTest）；Python 参考实现自测。
- **独立参考实现与报告工具**：`python/pd_ref`、`python/tools`。
- **CPU 基线结果**：`results/`（不入库，由脚本生成）。

不在本轮：CUDA 批量后端（M2）、优化消融与 Profiler 闭环（M3）、全量质量统计收口（M4）、工程交付收口（M5）。
本轮 CMake 已具备**自动启用 CUDA 且不写死架构**的逻辑，并提供一个仅验证工具链的 `pd_device_query` 目标。

## 目录结构

```
include/pd/         公共头：status / types / zernike / pupil / fft / forward / observation /
                    cost / problem / io / rng / evaluator / solver / build_info
src/core/           CPU 核心实现（无 CUDA、无 OpenCV、无 GUI 依赖）
src/cuda/           device_query.cu（工具链冒烟目标；批量后端 M2 起）
apps/               pd_sim / pd_solve / pd_bench / pd_dump
tests/              C++ 单测与金标比对
fixtures/golden/    金标 PSF（由独立参考生成，禁止由 C++ 产出）
python/pd_ref/      独立 numpy 参考实现（不共享任何 C++ 代码）
python/tools/       verify_reference.py / gen_golden.py / make_report.py
python/tests/       参考实现自测（标准库 unittest，无需 pytest）
configs/            求解配置与质量门槛（quality_gates.json）
scripts/            一键复现脚本
docs/               设计包
```

## 快速开始

```bash
bash scripts/build_cpu.sh          # CPU 构建 + CTest（无 CUDA 依赖）
bash scripts/gen_datasets.sh       # 一条命令生成数据（ideal / detector / stress / legacy45）
bash scripts/verify_reference.sh   # 正确性门：CPU vs 独立参考 + 错误路径
bash scripts/run_solve.sh          # 一条命令求解，每题一个 JSON
bash scripts/run_bench.sh          # CPU 性能基线（threads × batch + 端到端）
bash scripts/make_report.sh        # 一条命令生成四张表与三张图
# 或者一次跑完：
bash scripts/run_all.sh
```

CMake 预设：`cmake --preset cpu`、`--preset cpu-debug`、`--preset cpu-asan`（ASan+UBSan）、
`--preset cuda`（自动探测 CUDA，架构默认 `native`，可用 `-DCMAKE_CUDA_ARCHITECTURES=...` 覆盖）。
Python 侧只需要 numpy；matplotlib 缺失时报告只出表不出图。

## 四道验收门与当前状态

| 门 | 目标（立项） | 本轮状态 | 证据 |
|---|---|---|---|
| 正确性 | CPU float64 vs 独立参考：归一化 PSF 相对 L2 ≤ 1e-7；单候选与批量一致；顺序无关；错误必须返回明确状态码 | CPU 部分已通过；CUDA 一致性 TBD（M2） | CTest `pd_unit` + `pd_reference_check`；`results/reference_check.json`；报告表一 |
| 反演质量 | ideal / detector / stress 三难度集的中位数、P95、成功率、边界命中、静默失败 | CPU 基线已产出；门槛为立项目标，允许调整一次 | `results/solve/*.json`；报告表二（含失败样本诊断） |
| 性能 | 批量吞吐、端到端、线程扩展、显存预算 | CPU 基线已产出；CUDA 与消融 TBD（M2/M3） | `results/bench/*.json`；报告表三、表四与图 |
| 工程交付 | 无 CUDA 可构建、CUDA 自动启用不写死架构、可选依赖可降级、CI、一键复现、仓库卫生 | 本轮项已落地 | `.github/workflows/ci.yml`、`scripts/`、`CMakePresets.json` |

**README 不写任何实测数字**：所有数值只在 `results/report/tables.md`（由 JSON 自动生成）里出现，
避免手工抄写导致文档与实验结果不一致。

## 冻结口径要点（详见 `docs/01-口径冻结清单.md`）

- 状态为 **Noll N4…N15 共 12 项**，Noll/OSA 归一，系数单位 waves；旧标签 `Z4/Z8/Z9` 只作别名（`Z9=N7`）。
- 光瞳网格含端点、`pupil_radius=0.45`、硬边掩膜；`fft_size = img_size × oversample` 必须是 2 的幂。
- 离焦作用在 N4；帧序升序；**离焦只从 manifest 读**，求解器不猜。
- PSF = |FFT|² → fftshift → oversample 块求和 → 归一到 sum = 1（能量 ≤ 1e-20 报 `kNumericalFailure`）。
- 代价 = 加权均方残差（mask / 方差权重），同时报 `sse_sum`；无正则项。
- 三分类 `converged_ok / failed_reported / silent_failure`；全接口返回 `Status`，
  **禁止用 NaN 或一个很大的代价隐式表示失败**。
- 仓内确定性 RNG（xoshiro256** + 精确泊松 + Box-Muller），数据集带每帧 FNV-1a 64 哈希。

## 可选依赖与降级行为

| 依赖 | 缺失时 |
|---|---|
| FFTW | 回退内置 radix-2 FFT（结果一致，吞吐下降） |
| NLopt | 请求精修返回 `kBackendUnavailable`；`n_refine = 0` 为纯筛选，仍可求解 |
| OpenMP | CPU 后端单线程 |
| CUDA | 自动跳过，只构建 CPU 目标 |
| matplotlib | 报告只生成表，不生成图 |
| numpy | 参考比对与报告无法运行（C++ 核心不依赖 Python） |

## 结果与复现

- `data/`、`results/`、`build/`、`.venv/` 都不入库。
- 结果 JSON 契约见 `docs/06-结果JSON契约.md`；报告输入为 `results/reference_check.json`、
  `results/solve/*.json`、`results/bench/*.json`、可选 `results/ablation.json`。
- 报告输出：`results/report/tables.md`（四张表）、`results/report/stats.json`（每格数字的审计副本）、
  `results/report/figures/*.png`（三张图）。
- 金标 fixture 由 `python3 python/tools/gen_golden.py` 从独立参考重新生成；口径变更后必须重生成。

## 已知限制与下一步

- **CUDA 批量后端未实现**（M2）：CMake 自动探测与 `pd_device_query` 已就位，批量求值接口已按"两个真实实现"抽象。
- CPU 只有 float64 路径；float32 留给 CUDA 后端与性能对比。
- 12 维反演比旧仓 3 维难：筛选轮数与扰动数是配置项，基线后再定；批量收益集中在筛选阶段，
  BOBYQA 精修逐点串行，报告时必须分开陈述端到端与批量吞吐。
- 消融表 V0–V4 与两个 Profiler 闭环属于 M3；四表三图的完整版属于 M4。

## 与旧仓的关系

旧课题仓 `telescope_gpu` 的物理模型、Zernike 口径与反演目标被沿用；取舍与不可横比之处
（旧 C++ 代价是 Σ、Python 是 mean；旧槽位号 ≠ Noll 号；旧基线数字的口径）见 `docs/05-旧仓对照与取舍.md`。
