#include <cmath>
#include <memory>
#include <vector>

#include "pd/evaluator.hpp"
#include "pd/forward.hpp"
#include "pd/problem.hpp"
#include "pd/pupil.hpp"
#include "pd/solver.hpp"
#include "test_framework.hpp"

using namespace pd;

namespace {

// Noiseless problem: data frames are exactly flux * PSF(truth).
Status make_noiseless_problem(int img, int oversample, const std::vector<double>& defocus,
                              const Coeffs& truth, double flux, PreparedProblem& out) {
    OpticalParams optics;
    optics.img_size = img;
    optics.oversample = oversample;
    optics.pupil_radius = 0.45;

    std::shared_ptr<const PupilBasis> basis;
    PD_RETURN_IF_ERROR(PupilBasis::build(optics, basis));
    ForwardKernel kernel(basis);
    PD_RETURN_IF_ERROR(kernel.prepare());

    ObservationBundle bundle;
    bundle.img_size = img;
    bundle.defocus = defocus;
    bundle.has_truth = true;
    bundle.truth = truth;
    bundle.background.assign(defocus.size(), 0.0);
    bundle.frames.resize(defocus.size());
    for (std::size_t f = 0; f < defocus.size(); ++f) {
        std::vector<double>& frame = bundle.frames[f];
        frame.assign(static_cast<std::size_t>(optics.img_total()), 0.0);
        PD_RETURN_IF_ERROR(kernel.psf(truth, defocus[f], frame.data()));
        for (double& v : frame) v *= flux;
    }

    ProblemSpec spec = ProblemSpec::defaults();
    spec.optics = optics;
    spec.defocus = defocus;
    return prepare_problem(spec, bundle, out);
}

Coeffs small_truth() {
    Coeffs t{};
    t.fill(0.0);
    t[state_index(4)] = 0.15;
    t[state_index(7)] = -0.08;
    t[state_index(8)] = 0.05;
    return t;
}

}  // namespace

PD_TEST(single_and_batch_evaluation_agree) {
    PreparedProblem problem;
    PD_CHECK_CODE(make_noiseless_problem(32, 2, {-1.0, 0.0, 1.0}, small_truth(), 1.0e5, problem),
                  ErrorCode::kOk);

    CpuBatchEvaluator evaluator(4);
    PD_CHECK_CODE(evaluator.prepare(problem), ErrorCode::kOk);

    CandidateBatch batch;
    batch.resize(5);
    for (int i = 0; i < 5; ++i) {
        Coeffs c{};
        c.fill(0.0);
        c[state_index(4)] = 0.05 * i - 0.1;
        c[state_index(8)] = 0.02 * i;
        batch.set(i, c);
    }

    CostBatch cb;
    PD_CHECK_CODE(evaluator.evaluate(problem, batch, cb, false), ErrorCode::kOk);
    PD_CHECK(cb.n == 5);
    PD_CHECK(cb.n_failed == 0);

    for (int i = 0; i < 5; ++i) {
        CandidateBatch one;
        one.resize(1);
        one.set(0, batch.coeffs_at(i));
        CostBatch single;
        PD_CHECK_CODE(evaluator.evaluate(problem, one, single, false), ErrorCode::kOk);
        PD_CHECK(single.status[0] == static_cast<int>(ErrorCode::kOk));
        PD_CHECK_NEAR(single.cost[0], cb.cost[i], 1e-13 * std::max(1.0, std::fabs(cb.cost[i])));
        PD_CHECK_NEAR(single.sse_sum[0], cb.sse_sum[i],
                      1e-13 * std::max(1.0, std::fabs(cb.sse_sum[i])));
    }
}

PD_TEST(candidate_order_does_not_change_costs) {
    PreparedProblem problem;
    PD_CHECK_CODE(make_noiseless_problem(32, 2, {-1.0, 0.0, 1.0}, small_truth(), 1.0e5, problem),
                  ErrorCode::kOk);

    CpuBatchEvaluator evaluator(3);
    PD_CHECK_CODE(evaluator.prepare(problem), ErrorCode::kOk);

    const int n = 6;
    CandidateBatch batch;
    batch.resize(n);
    for (int i = 0; i < n; ++i) {
        Coeffs c{};
        c.fill(0.0);
        c[state_index(4)] = -0.2 + 0.07 * i;
        c[state_index(11)] = 0.01 * i;
        batch.set(i, c);
    }

    CostBatch forward;
    PD_CHECK_CODE(evaluator.evaluate(problem, batch, forward, false), ErrorCode::kOk);

    const int perm[n] = {5, 3, 0, 4, 1, 2};
    CandidateBatch shuffled;
    shuffled.resize(n);
    for (int i = 0; i < n; ++i) shuffled.set(i, batch.coeffs_at(perm[i]));

    CostBatch backward;
    PD_CHECK_CODE(evaluator.evaluate(problem, shuffled, backward, false), ErrorCode::kOk);

    for (int i = 0; i < n; ++i) {
        PD_CHECK_NEAR(backward.cost[i], forward.cost[perm[i]],
                      1e-13 * std::max(1.0, std::fabs(forward.cost[perm[i]])));
    }
}

PD_TEST(residuals_are_returned_when_requested) {
    PreparedProblem problem;
    PD_CHECK_CODE(make_noiseless_problem(32, 2, {-1.0, 1.0}, small_truth(), 1.0e5, problem),
                  ErrorCode::kOk);

    CpuBatchEvaluator evaluator(2);
    PD_CHECK_CODE(evaluator.prepare(problem), ErrorCode::kOk);

    CandidateBatch batch;
    batch.resize(2);
    Coeffs c{};
    c.fill(0.0);
    c[state_index(4)] = 0.05;
    batch.set(0, c);
    c[state_index(4)] = -0.05;
    batch.set(1, c);

    CostBatch cb;
    PD_CHECK_CODE(evaluator.evaluate(problem, batch, cb, true), ErrorCode::kOk);
    PD_CHECK(cb.has_residuals);

    const std::size_t stride = static_cast<std::size_t>(problem.n_frames()) *
                               problem.data.img_total();
    PD_CHECK(cb.residuals.size() == 2 * stride);

    for (int i = 0; i < 2; ++i) {
        double acc = 0.0;
        int count = 0;
        const double* r = cb.residuals.data() + static_cast<std::size_t>(i) * stride;
        for (std::size_t k = 0; k < stride; ++k) {
            if (!(problem.data.weights[k % problem.data.img_total()] > 0.0)) continue;
            acc += r[k] * r[k];
            ++count;
        }
        PD_CHECK(count > 0);
        PD_CHECK_NEAR(acc / count, cb.cost[i], 1e-13 * std::max(1.0, cb.cost[i]));
    }
}

PD_TEST(failed_candidates_are_reported_per_candidate) {
    PreparedProblem problem;
    PD_CHECK_CODE(make_noiseless_problem(32, 2, {-1.0, 1.0}, small_truth(), 1.0e5, problem),
                  ErrorCode::kOk);

    CpuBatchEvaluator evaluator(2);
    PD_CHECK_CODE(evaluator.prepare(problem), ErrorCode::kOk);

    CandidateBatch batch;
    batch.resize(3);
    Coeffs c{};
    c.fill(0.0);
    batch.set(0, c);
    Coeffs bad = c;
    bad[2] = std::nan("");
    batch.set(1, bad);
    batch.set(2, c);

    CostBatch cb;
    // Per-candidate failures do not fail the call; they land in status[].
    PD_CHECK_CODE(evaluator.evaluate(problem, batch, cb, false), ErrorCode::kOk);
    PD_CHECK(cb.n_failed == 1);
    PD_CHECK(cb.status[0] == static_cast<int>(ErrorCode::kOk));
    PD_CHECK(cb.status[1] == static_cast<int>(ErrorCode::kNonFiniteInput));
    PD_CHECK(cb.status[2] == static_cast<int>(ErrorCode::kOk));
    PD_CHECK(std::isfinite(cb.cost[0]));
    PD_CHECK(std::isfinite(cb.cost[2]));

    // Contract violations do fail the call.
    CandidateBatch wrong;
    wrong.n = 4;  // buffer holds only 3 candidates
    PD_CHECK_CODE(evaluator.evaluate(problem, wrong, cb, false), ErrorCode::kInvalidDimension);
}

PD_TEST(solver_recovers_a_small_noiseless_problem) {
    PreparedProblem problem;
    PD_CHECK_CODE(make_noiseless_problem(32, 2, {-1.0, 0.0, 1.0}, small_truth(), 1.0e5, problem),
                  ErrorCode::kOk);
    problem.spec.terms = {4, 7, 8};  // solve only the three terms the truth uses
    PD_CHECK_CODE(problem.spec.validate(), ErrorCode::kOk);

    SolveOptions opt;
    opt.n_starts = 8;
    opt.screen_rounds = 3;
    opt.screen_perturbations = 4;
    opt.n_refine = 2;
    opt.refine_maxeval = 200;
    opt.threads = 2;
    opt.success_wfe_threshold = 0.05;

    SolveResult res;
    const Status st = solve(problem, opt, res);
    PD_CHECK_CODE(st, ErrorCode::kOk);
    PD_CHECK(res.nfev > 0);
    PD_CHECK(res.screen_batches >= 1);
    PD_CHECK(res.refine_runs == 2);
    PD_CHECK(res.zero_baseline);  // noiseless data -> cost(true) sits at the rounding floor
    PD_CHECK(!res.boundary_hit);
    PD_CHECK(res.wavefront_rms < 0.05);
    PD_CHECK(res.outcome == Outcome::kConvergedOk);
    std::printf("    wfe=%.3e lambda, nfev=%lld, stop=%s\n", res.wavefront_rms, res.nfev,
                res.stop_reason.c_str());
}

PD_TEST(solver_screen_only_mode_returns_a_result) {
    PreparedProblem problem;
    PD_CHECK_CODE(make_noiseless_problem(32, 2, {-1.0, 1.0}, small_truth(), 1.0e5, problem),
                  ErrorCode::kOk);
    problem.spec.terms = {4, 7, 8};

    SolveOptions opt;
    opt.n_starts = 4;
    opt.screen_rounds = 2;
    opt.screen_perturbations = 4;
    opt.n_refine = 0;
    opt.threads = 1;

    SolveResult res;
    PD_CHECK_CODE(solve(problem, opt, res), ErrorCode::kOk);
    PD_CHECK(res.refine_runs == 0);
    PD_CHECK(res.stop_reason == "screened_only");
    PD_CHECK(res.start_costs.size() == 4);
}

PD_TEST(solver_rejects_invalid_options) {
    PreparedProblem problem;
    PD_CHECK_CODE(make_noiseless_problem(16, 2, {-1.0, 1.0}, small_truth(), 1.0e5, problem),
                  ErrorCode::kOk);

    SolveOptions opt;
    opt.n_starts = 0;
    SolveResult res;
    PD_CHECK_CODE(solve(problem, opt, res), ErrorCode::kInvalidArgument);

    opt = SolveOptions{};
    opt.screen_perturbations = 0;
    PD_CHECK_CODE(solve(problem, opt, res), ErrorCode::kInvalidArgument);

    opt = SolveOptions{};
    opt.success_wfe_threshold = 0.0;
    PD_CHECK_CODE(solve(problem, opt, res), ErrorCode::kInvalidArgument);
}

PD_TEST(gradient_probe_is_relative_to_the_start_gradient) {
    PreparedProblem problem;
    PD_CHECK_CODE(make_noiseless_problem(32, 2, {-1.0, 0.0, 1.0}, small_truth(), 1.0e5, problem),
                  ErrorCode::kOk);
    problem.spec.terms = {4, 7, 8};

    SolveOptions opt;
    opt.n_starts = 8;
    opt.screen_rounds = 3;
    opt.screen_perturbations = 4;
    opt.n_refine = 2;
    opt.refine_maxeval = 200;
    opt.threads = 2;
    opt.post_hoc_gradient_probe = true;

    SolveResult res;
    PD_CHECK_CODE(solve(problem, opt, res), ErrorCode::kOk);
    std::printf("    grad_inf=%.3e grad_ref=%.3e stationary=%d\n", res.grad_inf, res.grad_ref,
                res.gradient_stationary ? 1 : 0);
    PD_CHECK(res.grad_ref > 0.0);
    PD_CHECK(res.grad_inf < res.grad_ref);
}
