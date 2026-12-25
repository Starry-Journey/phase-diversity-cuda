#include "pd/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "pd/build_info.hpp"
#include "pd/evaluator.hpp"
#include "pd/pupil.hpp"
#include "pd/rng.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(PD_WITH_NLOPT)
#include <nlopt.hpp>
#endif

namespace pd {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct RefineContext {
    const PreparedProblem* problem = nullptr;
    CpuBatchEvaluator* eval = nullptr;
    const std::vector<int>* terms = nullptr;
    long long nfev = 0;
    bool failed = false;
    Status failure;
    double best_cost = std::numeric_limits<double>::infinity();
    std::vector<double> best_x;
};

struct RefineOut {
    Coeffs coeffs{};
    double cost = std::numeric_limits<double>::infinity();
    std::string reason = "not_run";
    long long nfev = 0;
    bool ok = false;
};

#if defined(PD_WITH_NLOPT)
double refine_objective(const std::vector<double>& x, std::vector<double>& /*grad*/, void* data) {
    auto* ctx = static_cast<RefineContext*>(data);
    Coeffs c{};
    c.fill(0.0);
    for (std::size_t a = 0; a < ctx->terms->size(); ++a) {
        c[(*ctx->terms)[a]] = x[a];
    }

    CandidateBatch batch;
    batch.resize(1);
    batch.set(0, c);
    CostBatch cb;
    Status st = ctx->eval->evaluate(*ctx->problem, batch, cb, false);
    ++ctx->nfev;

    if (!st.ok() || cb.status[0] != static_cast<int>(ErrorCode::kOk)) {
        // Never fake a failure with a huge cost: record it and stop this run.
        ctx->failed = true;
        ctx->failure = st.ok()
                           ? Status(static_cast<ErrorCode>(cb.status[0]),
                                    "candidate evaluation failed during refinement")
                           : st;
        throw nlopt::forced_stop();
    }
    if (cb.cost[0] < ctx->best_cost) {
        ctx->best_cost = cb.cost[0];
        ctx->best_x = x;
    }
    return cb.cost[0];
}
#endif

RefineOut run_refine(const PreparedProblem& problem, CpuBatchEvaluator& eval,
                     const std::vector<int>& terms, const Coeffs& start,
                     const SolveOptions& opt) {
    RefineOut out;
    out.coeffs = start;

#if defined(PD_WITH_NLOPT)
    RefineContext ctx;
    ctx.problem = &problem;
    ctx.eval = &eval;
    ctx.terms = &terms;

    try {
        nlopt::opt o(nlopt::LN_BOBYQA, static_cast<unsigned>(terms.size()));
        std::vector<double> lower(terms.size());
        std::vector<double> upper(terms.size());
        std::vector<double> x(terms.size());
        for (std::size_t a = 0; a < terms.size(); ++a) {
            lower[a] = problem.spec.lower[terms[a]];
            upper[a] = problem.spec.upper[terms[a]];
            x[a] = start[terms[a]];
        }
        o.set_lower_bounds(lower);
        o.set_upper_bounds(upper);
        o.set_min_objective(refine_objective, &ctx);
        o.set_maxeval(opt.refine_maxeval);
        o.set_ftol_rel(opt.ftol_rel);
        o.set_xtol_abs(std::vector<double>(terms.size(), opt.xtol_abs));

        double minf = 0.0;
        nlopt::result status = nlopt::SUCCESS;
        bool forced = false;
        try {
            status = o.optimize(x, minf);
        } catch (const nlopt::forced_stop&) {
            forced = true;
        }

        out.nfev = ctx.nfev;
        if (ctx.failed) {
            out.reason = "eval_failed";
            out.ok = false;
            return out;
        }
        // After a forced stop NLopt does not guarantee that (x, minf) carries
        // the best point, so prefer the tracked best.
        if (ctx.best_x.size() == x.size() && ctx.best_cost < minf) {
            minf = ctx.best_cost;
            x = ctx.best_x;
        }
        for (std::size_t a = 0; a < terms.size(); ++a) {
            out.coeffs[terms[a]] = std::min(std::max(x[a], lower[a]), upper[a]);
        }
        out.cost = minf;
        out.ok = std::isfinite(minf);
        if (forced) {
            out.reason = "forced";
        } else if (status == nlopt::MAXEVAL_REACHED) {
            out.reason = "maxeval";
        } else if (status == nlopt::FTOL_REACHED || status == nlopt::XTOL_REACHED ||
                   status == nlopt::SUCCESS) {
            out.reason = "converged";
        } else {
            out.reason = "forced";
        }
    } catch (const std::exception&) {
        out.reason = "nlopt_error";
        out.ok = false;
        out.nfev = ctx.nfev;
    }
#else
    (void)problem;
    (void)eval;
    (void)terms;
    (void)start;
    (void)opt;
#endif
    return out;
}

// Latin hypercube sampling inside the start box, restricted to the active
// terms; inactive terms stay at zero.
std::vector<Coeffs> generate_starts(int n, const ProblemSpec& spec, const std::vector<int>& terms,
                                    Rng& rng, int* dedup_replaced) {
    const int d = static_cast<int>(terms.size());
    std::vector<std::vector<double>> strata(static_cast<std::size_t>(d),
                                           std::vector<double>(static_cast<std::size_t>(n), 0.0));
    for (int j = 0; j < d; ++j) {
        std::vector<int> perm(static_cast<std::size_t>(n));
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = n - 1; i > 0; --i) {
            const int k = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(i + 1));
            std::swap(perm[static_cast<std::size_t>(i)], perm[static_cast<std::size_t>(k)]);
        }
        for (int i = 0; i < n; ++i) {
            strata[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] =
                (static_cast<double>(perm[static_cast<std::size_t>(i)]) + rng.uniform()) /
                static_cast<double>(n);
        }
    }

    auto draw_uniform = [&]() {
        Coeffs c{};
        c.fill(0.0);
        for (int j = 0; j < d; ++j) {
            const int k = terms[static_cast<std::size_t>(j)];
            c[k] = spec.start_lo[k] + rng.uniform() * (spec.start_hi[k] - spec.start_lo[k]);
        }
        return c;
    };

    std::vector<Coeffs> starts(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        Coeffs c{};
        c.fill(0.0);
        for (int j = 0; j < d; ++j) {
            const int k = terms[static_cast<std::size_t>(j)];
            c[k] = spec.start_lo[k] +
                   strata[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] *
                       (spec.start_hi[k] - spec.start_lo[k]);
        }
        starts[static_cast<std::size_t>(i)] = c;
    }

    // De-duplicate: a start that is nearly identical to an earlier one is
    // redrawn so the batch does not waste evaluations.
    int replaced = 0;
    for (int i = 1; i < n; ++i) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            bool too_close = false;
            for (int p = 0; p < i && !too_close; ++p) {
                double dist2 = 0.0;
                for (int j = 0; j < d; ++j) {
                    const int k = terms[static_cast<std::size_t>(j)];
                    const double width = spec.start_hi[k] - spec.start_lo[k];
                    const double delta =
                        (starts[static_cast<std::size_t>(i)][k] -
                         starts[static_cast<std::size_t>(p)][k]) /
                        (width > 0.0 ? width : 1.0);
                    dist2 += delta * delta;
                }
                if (std::sqrt(dist2) < 1e-3) too_close = true;
            }
            if (!too_close) break;
            starts[static_cast<std::size_t>(i)] = draw_uniform();
            ++replaced;
        }
    }
    if (dedup_replaced) *dedup_replaced = replaced;
    return starts;
}

// Noise floor in the same normalised units as residual_rms.  With a variance
// map it is sqrt(mean(var)) / frame_sum; otherwise it is estimated from the
// outer 5% border of the normalised frames (a PSF cutout has no "source free"
// region in the old sense).
double estimate_noise_floor(const PreprocessedData& data) {
    const int img = data.img_size;
    const std::size_t img_total = data.img_total();
    const int border = std::max(1, img / 20);
    double acc = 0.0;
    int frames = 0;
    for (int f = 0; f < data.n_frames; ++f) {
        const double* d = data.frames.data() + static_cast<std::size_t>(f) * img_total;
        double s = 0.0;
        int n = 0;
        if (data.has_variance) {
            for (std::size_t i = 0; i < img_total; ++i) {
                if (!(data.weights[i] > 0.0)) continue;
                s += data.variance[i];
                ++n;
            }
            if (n == 0 || !(data.frame_sums[static_cast<std::size_t>(f)] > 0.0)) continue;
            acc += std::sqrt(s / static_cast<double>(n)) /
                   data.frame_sums[static_cast<std::size_t>(f)];
        } else {
            for (int y = 0; y < img; ++y) {
                for (int x = 0; x < img; ++x) {
                    if (y >= border && y < img - border && x >= border && x < img - border) continue;
                    const std::size_t i = static_cast<std::size_t>(y) * img + x;
                    if (!(data.weights[i] > 0.0)) continue;
                    s += d[i] * d[i];
                    ++n;
                }
            }
            if (n == 0) continue;
            acc += std::sqrt(s / static_cast<double>(n));
        }
        ++frames;
    }
    return frames > 0 ? acc / static_cast<double>(frames) : 0.0;
}

}  // namespace

const char* to_string(Outcome outcome) {
    switch (outcome) {
        case Outcome::kConvergedOk: return "converged_ok";
        case Outcome::kFailedReported: return "failed_reported";
        case Outcome::kSilentFailure: return "silent_failure";
        case Outcome::kUnclassified: return "unclassified";
    }
    return "unknown";
}

Status solve(const PreparedProblem& problem, const SolveOptions& opt, SolveResult& out) {
    out = SolveResult{};

    if (opt.n_starts < 1) {
        return Status(ErrorCode::kInvalidArgument, "n_starts must be >= 1");
    }
    if (opt.screen_perturbations < 1) {
        return Status(ErrorCode::kInvalidArgument, "screen_perturbations must be >= 1");
    }
    if (opt.screen_rounds < 0 || opt.n_refine < 0) {
        return Status(ErrorCode::kInvalidArgument, "rounds and refine counts must not be negative");
    }
    if (!(opt.success_wfe_threshold > 0.0)) {
        return Status(ErrorCode::kInvalidArgument, "success_wfe_threshold must be positive");
    }
    if (opt.n_refine > 0 && !nlopt_available()) {
        return Status(ErrorCode::kBackendUnavailable,
                      "refinement requested but NLopt is not available; use n_refine = 0");
    }

    const ProblemSpec& spec = problem.spec;
    const std::vector<int> terms = spec.state_terms();
    const PreprocessedData& data = problem.data;
    const int n_starts = opt.n_starts;
    const int K = opt.screen_perturbations;

    CpuBatchEvaluator evaluator(opt.threads);
    PD_RETURN_IF_ERROR(evaluator.prepare(problem));
    out.has_truth = problem.has_truth;

    auto eval_single = [&](const Coeffs& c, double& cost) -> Status {
        CandidateBatch batch;
        batch.resize(1);
        batch.set(0, c);
        CostBatch cb;
        Status st = evaluator.evaluate(problem, batch, cb, false);
        ++out.nfev;
        if (st.ok() && cb.status[0] != static_cast<int>(ErrorCode::kOk)) {
            st = Status(static_cast<ErrorCode>(cb.status[0]), "reference evaluation failed");
        }
        if (st.ok()) cost = cb.cost[0];
        return st;
    };

    // Reference costs (they also give the zero baseline used by the gates).
    Coeffs zero{};
    zero.fill(0.0);
    PD_RETURN_IF_ERROR(eval_single(zero, out.cost_zero));
    if (problem.has_truth) PD_RETURN_IF_ERROR(eval_single(problem.truth, out.cost_true));

    const double abs_floor = std::max(1e-12, 1e-6 * out.cost_zero);
    out.zero_baseline = problem.has_truth && (out.cost_true <= abs_floor);

    // ---- stage 1: batched screening --------------------------------------
    const Clock::time_point t_screen = Clock::now();
    Rng rng(opt.seed);
    std::vector<Coeffs> best_coeffs =
        generate_starts(n_starts, spec, terms, rng, &out.dedup_replaced);
    std::vector<double> best_cost(static_cast<std::size_t>(n_starts), 0.0);

    {
        CandidateBatch batch;
        batch.resize(n_starts);
        for (int i = 0; i < n_starts; ++i) batch.set(i, best_coeffs[static_cast<std::size_t>(i)]);
        CostBatch cb;
        PD_RETURN_IF_ERROR(evaluator.evaluate(problem, batch, cb, false));
        out.nfev += n_starts;
        ++out.screen_batches;
        for (int i = 0; i < n_starts; ++i) {
            if (cb.status[static_cast<std::size_t>(i)] != static_cast<int>(ErrorCode::kOk)) {
                return Status(static_cast<ErrorCode>(cb.status[static_cast<std::size_t>(i)]),
                              "start candidate evaluation failed");
            }
            best_cost[static_cast<std::size_t>(i)] = cb.cost[static_cast<std::size_t>(i)];
        }
    }

    std::vector<double> step(static_cast<std::size_t>(n_starts), opt.screen_step0);
    std::vector<double> dir(terms.size(), 0.0);
    for (int round = 0; round < opt.screen_rounds; ++round) {
        bool any_active = false;
        for (int i = 0; i < n_starts; ++i) {
            if (step[static_cast<std::size_t>(i)] >= opt.screen_step_min) any_active = true;
        }
        if (!any_active) break;

        CandidateBatch batch;
        batch.resize(n_starts * K);
        for (int i = 0; i < n_starts; ++i) {
            for (int k = 0; k < K; ++k) {
                double norm2 = 0.0;
                for (std::size_t j = 0; j < terms.size(); ++j) {
                    dir[j] = rng.normal();
                    norm2 += dir[j] * dir[j];
                }
                const double scale = step[static_cast<std::size_t>(i)] / std::sqrt(norm2);
                Coeffs c = best_coeffs[static_cast<std::size_t>(i)];
                for (std::size_t j = 0; j < terms.size(); ++j) {
                    const int idx = terms[j];
                    double v = c[idx] + dir[j] * scale;
                    if (v < spec.lower[idx]) v = spec.lower[idx];
                    if (v > spec.upper[idx]) v = spec.upper[idx];
                    c[idx] = v;
                }
                batch.set(i * K + k, c);
            }
        }

        CostBatch cb;
        PD_RETURN_IF_ERROR(evaluator.evaluate(problem, batch, cb, false));
        out.nfev += n_starts * K;
        ++out.screen_batches;

        for (int i = 0; i < n_starts; ++i) {
            bool improved = false;
            for (int k = 0; k < K; ++k) {
                const std::size_t idx = static_cast<std::size_t>(i * K + k);
                if (cb.status[idx] != static_cast<int>(ErrorCode::kOk)) continue;
                if (cb.cost[idx] < best_cost[static_cast<std::size_t>(i)]) {
                    best_cost[static_cast<std::size_t>(i)] = cb.cost[idx];
                    best_coeffs[static_cast<std::size_t>(i)] = batch.coeffs_at(static_cast<int>(idx));
                    improved = true;
                }
            }
            if (!improved) step[static_cast<std::size_t>(i)] *= 0.5;
        }
    }
    out.screen_seconds = seconds_since(t_screen);
    out.start_costs = best_cost;

    std::size_t best_idx = 0;
    for (std::size_t i = 1; i < best_cost.size(); ++i) {
        if (best_cost[i] < best_cost[best_idx]) best_idx = i;
    }
    Coeffs final_coeffs = best_coeffs[best_idx];
    double final_cost = best_cost[best_idx];
    std::string stop_reason = "screened_only";

    // ---- stage 2: BOBYQA refinement of the best candidates ---------------
    if (opt.n_refine > 0) {
        const Clock::time_point t_refine = Clock::now();
        std::vector<int> order(static_cast<std::size_t>(n_starts));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return best_cost[static_cast<std::size_t>(a)] < best_cost[static_cast<std::size_t>(b)];
        });
        const int n_refine = std::min(opt.n_refine, n_starts);

        // One single-thread evaluator per refinement; plans are created
        // serially because the FFT planner is not thread safe.
        std::vector<std::unique_ptr<CpuBatchEvaluator>> evals;
        evals.reserve(static_cast<std::size_t>(n_refine));
        for (int r = 0; r < n_refine; ++r) {
            auto e = std::make_unique<CpuBatchEvaluator>(1);
            PD_RETURN_IF_ERROR(e->prepare(problem));
            evals.push_back(std::move(e));
        }

        std::vector<RefineOut> results(static_cast<std::size_t>(n_refine));
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_refine)
#endif
        for (int r = 0; r < n_refine; ++r) {
            results[static_cast<std::size_t>(r)] =
                run_refine(problem, *evals[static_cast<std::size_t>(r)], terms,
                           best_coeffs[static_cast<std::size_t>(order[static_cast<std::size_t>(r)])],
                           opt);
        }

        for (int r = 0; r < n_refine; ++r) {
            const RefineOut& ro = results[static_cast<std::size_t>(r)];
            out.nfev += ro.nfev;
            ++out.refine_runs;
            if (!ro.ok) continue;
            ++out.refine_ok;
            if (ro.cost < final_cost) {
                final_cost = ro.cost;
                final_coeffs = ro.coeffs;
                stop_reason = ro.reason;
            }
        }
        out.refine_seconds = seconds_since(t_refine);
    }

    // ---- stage 3: diagnostics -------------------------------------------
    out.coeffs = final_coeffs;
    out.cost = final_cost;
    out.stop_reason = stop_reason;

    for (int k : terms) {
        if (final_coeffs[k] <= spec.lower[k] + 1e-6 || final_coeffs[k] >= spec.upper[k] - 1e-6) {
            out.boundary_hit = true;
        }
    }

    constexpr double kCostGate = 0.01;
    if (problem.has_truth && !out.zero_baseline) {
        out.pseudo_solution = final_cost < out.cost_true * (1.0 - kCostGate) - abs_floor;
        out.underfit_solution = final_cost > out.cost_true * (1.0 + kCostGate) + abs_floor;
    }
    if (problem.has_truth) {
        out.wavefront_rms = wavefront_rms(final_coeffs, problem.truth, *problem.basis);
    }
    out.residual_rms = std::sqrt(std::max(final_cost, 0.0));
    out.noise_floor_rms = estimate_noise_floor(data);

    if (opt.post_hoc_gradient_probe) {
        // Scale free stationarity test: the final central-difference gradient
        // must be at least 1000x smaller than at the zero-coefficient point.
        // An absolute threshold would be meaningless because the frozen cost is
        // a mean (its scale differs from the old sum by ~3e5).
        const double probe = 1e-3;
        auto grad_inf_at = [&](const Coeffs& base, double& grad) -> Status {
            grad = 0.0;
            for (int k : terms) {
                Coeffs cp = base;
                Coeffs cm = base;
                cp[k] = std::min(base[k] + probe, spec.upper[k]);
                cm[k] = std::max(base[k] - probe, spec.lower[k]);
                if (!(cp[k] - cm[k] > 0.0)) continue;
                double jp = 0.0;
                double jm = 0.0;
                PD_RETURN_IF_ERROR(eval_single(cp, jp));
                PD_RETURN_IF_ERROR(eval_single(cm, jm));
                grad = std::max(grad, std::fabs((jp - jm) / (cp[k] - cm[k])));
            }
            return Status::Ok();
        };
        PD_RETURN_IF_ERROR(grad_inf_at(final_coeffs, out.grad_inf));
        PD_RETURN_IF_ERROR(grad_inf_at(zero, out.grad_ref));
        out.gradient_stationary =
            (out.grad_ref > 0.0) ? (out.grad_inf <= 1e-3 * out.grad_ref) : (out.grad_inf == 0.0);
    }

    if (!problem.has_truth) {
        out.outcome = Outcome::kUnclassified;
    } else {
        const bool finite = std::isfinite(final_cost);
        const bool gates_ok = !out.pseudo_solution && !out.underfit_solution;
        if (!finite || out.boundary_hit || !gates_ok) {
            out.outcome = Outcome::kFailedReported;
        } else if (out.wavefront_rms <= opt.success_wfe_threshold) {
            out.outcome = Outcome::kConvergedOk;
        } else {
            out.outcome = Outcome::kSilentFailure;
        }
    }

    if (!std::isfinite(final_cost)) {
        out.status = Status(ErrorCode::kNotConverged, "no finite cost was produced");
    } else if (opt.n_refine > 0 && out.refine_ok == 0) {
        out.status = Status(ErrorCode::kNotConverged, "every refinement run failed");
    } else {
        out.status = Status::Ok();
    }
    return out.status;
}

}  // namespace pd
