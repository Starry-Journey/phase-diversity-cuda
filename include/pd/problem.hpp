#pragma once

#include <memory>
#include <string>
#include <vector>

#include "pd/observation.hpp"
#include "pd/pupil.hpp"
#include "pd/status.hpp"
#include "pd/types.hpp"

namespace pd {

// Everything that defines the inverse problem except the data itself.
struct ProblemSpec {
    OpticalParams optics;
    std::vector<double> defocus;   // empty -> take the bundle's defocus
    std::vector<int> terms;        // Noll indices; empty -> all of N4..N15
    Coeffs lower{};
    Coeffs upper{};
    Coeffs start_lo{};
    Coeffs start_hi{};

    static ProblemSpec defaults();

    Status validate() const;
    // Resolved state indices (noll - 4).
    std::vector<int> state_terms() const;
};

struct PreparedProblem {
    ProblemSpec spec;
    PreprocessedData data;
    std::shared_ptr<const PupilBasis> basis;
    bool has_truth = false;
    Coeffs truth{};

    int img_size() const { return data.img_size; }
    int n_frames() const { return data.n_frames; }
};

Status prepare_problem(const ProblemSpec& spec, const ObservationBundle& bundle,
                       PreparedProblem& out);

// N candidates, row-major [candidate][kNumStateTerms].
struct CandidateBatch {
    int n = 0;
    std::vector<double> coeffs;

    void resize(int count) {
        n = count;
        coeffs.assign(static_cast<std::size_t>(count) * kNumStateTerms, 0.0);
    }
    double* row(int i) { return coeffs.data() + static_cast<std::size_t>(i) * kNumStateTerms; }
    const double* row(int i) const {
        return coeffs.data() + static_cast<std::size_t>(i) * kNumStateTerms;
    }
    Coeffs coeffs_at(int i) const {
        Coeffs c{};
        const double* r = row(i);
        for (int k = 0; k < kNumStateTerms; ++k) c[k] = r[k];
        return c;
    }
    void set(int i, const Coeffs& c) {
        double* r = row(i);
        for (int k = 0; k < kNumStateTerms; ++k) r[k] = c[k];
    }
};

struct CostBatch {
    int n = 0;
    std::vector<double> cost;
    std::vector<double> sse_sum;
    std::vector<double> residual_rms;
    std::vector<int> status;        // ErrorCode per candidate
    std::vector<double> residuals;  // optional, n * frames * pixels
    bool has_residuals = false;
    int n_failed = 0;                // candidates whose status is not kOk

    void resize(int count, bool want_residuals, std::size_t residual_stride) {
        n = count;
        cost.assign(static_cast<std::size_t>(count), 0.0);
        sse_sum.assign(static_cast<std::size_t>(count), 0.0);
        residual_rms.assign(static_cast<std::size_t>(count), 0.0);
        status.assign(static_cast<std::size_t>(count), static_cast<int>(ErrorCode::kOk));
        has_residuals = want_residuals;
        if (want_residuals) {
            residuals.assign(static_cast<std::size_t>(count) * residual_stride, 0.0);
        } else {
            residuals.clear();
        }
    }
};

struct RunManifest {
    std::string dataset;
    std::string problem_id;
    uint64_t seed = 0;
    std::string version;
    std::string backend;
    std::string compiler;
    std::string fft_backend;
    int threads = 0;
    double prepare_seconds = 0.0;
    double solve_seconds = 0.0;
    double post_seconds = 0.0;
    long long nfev = 0;
    std::string config_summary;
};

}  // namespace pd
