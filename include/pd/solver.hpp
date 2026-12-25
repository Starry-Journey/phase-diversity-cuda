#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "pd/problem.hpp"
#include "pd/status.hpp"

namespace pd {

struct SolveOptions {
    int n_starts = 32;               // multi-start count (main scenario: 32)
    int screen_rounds = 6;           // batched screening rounds
    int screen_perturbations = 8;    // K candidates per start per round
    double screen_step0 = 0.2;       // waves, L2 norm of the perturbation
    double screen_step_min = 1e-3;
    int n_refine = 3;                // BOBYQA refinements (0 = screen only)
    int refine_maxeval = 400;
    double ftol_rel = 1e-8;
    double xtol_abs = 1e-6;
    uint64_t seed = 20261225;
    bool post_hoc_gradient_probe = false;
    double success_wfe_threshold = 0.05;  // waves, for the outcome classification
    int threads = 0;                 // 0 = OpenMP default
    bool verbose = false;
};

// Frozen three-way classification used by the quality gate.
enum class Outcome {
    kConvergedOk,     // finite, not on the boundary, gates pass, WFE <= threshold
    kFailedReported,  // explicit failure status or a diagnostic flag
    kSilentFailure,   // reported ok but WFE above the threshold
    kUnclassified,    // no truth available
};

const char* to_string(Outcome outcome);

struct SolveResult {
    Status status;
    Coeffs coeffs{};
    double cost = 0.0;
    double cost_true = 0.0;
    double cost_zero = 0.0;
    bool has_truth = false;
    double wavefront_rms = 0.0;
    bool pseudo_solution = false;
    bool underfit_solution = false;
    bool zero_baseline = false;
    bool boundary_hit = false;
    bool gradient_stationary = false;
    double grad_inf = 0.0;
    double grad_ref = 0.0;
    double residual_rms = 0.0;
    double noise_floor_rms = 0.0;
    std::string stop_reason;
    long long nfev = 0;
    int screen_batches = 0;
    int refine_runs = 0;
    int refine_ok = 0;
    int dedup_replaced = 0;
    double screen_seconds = 0.0;
    double refine_seconds = 0.0;
    Outcome outcome = Outcome::kUnclassified;
    std::vector<double> start_costs;   // per start, after screening
};

Status solve(const PreparedProblem& problem, const SolveOptions& options, SolveResult& out);

}  // namespace pd
