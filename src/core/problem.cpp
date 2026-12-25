#include "pd/problem.hpp"

#include <cmath>

namespace pd {

ProblemSpec ProblemSpec::defaults() {
    ProblemSpec spec;
    spec.optics = OpticalParams{};
    spec.defocus = {-2.0, -1.0, 0.0, 1.0, 2.0};
    spec.terms.clear();
    for (int j = kFirstStateNoll; j <= kLastStateNoll; ++j) spec.terms.push_back(j);

    // Bounds per state term (waves).  The start box is 60% of the bounds so a
    // well-posed problem always has its truth inside the sampling box.
    const double bound[kNumStateTerms] = {2.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.6, 0.8, 0.5, 0.5, 0.5, 0.5};
    for (int k = 0; k < kNumStateTerms; ++k) {
        spec.lower[k] = -bound[k];
        spec.upper[k] = bound[k];
        spec.start_lo[k] = -0.6 * bound[k];
        spec.start_hi[k] = 0.6 * bound[k];
    }
    return spec;
}

std::vector<int> ProblemSpec::state_terms() const {
    std::vector<int> out;
    if (terms.empty()) {
        for (int k = 0; k < kNumStateTerms; ++k) out.push_back(k);
        return out;
    }
    out.reserve(terms.size());
    for (int j : terms) out.push_back(state_index(j));
    return out;
}

Status ProblemSpec::validate() const {
    PD_RETURN_IF_ERROR(validate_optics(optics));

    if (!defocus.empty()) {
        if (defocus.size() < static_cast<std::size_t>(kMinFrames) ||
            defocus.size() > static_cast<std::size_t>(kMaxFrames)) {
            return Status(ErrorCode::kInvalidDimension, "defocus list must hold 2..16 frames");
        }
        for (double d : defocus) {
            if (!std::isfinite(d)) {
                return Status(ErrorCode::kNonFiniteInput, "defocus contains NaN/Inf");
            }
        }
    }

    for (int j : terms) {
        if (!is_state_noll(j)) {
            return Status(ErrorCode::kInvalidArgument,
                          "term N" + std::to_string(j) + " is outside the state N4..N15");
        }
    }
    for (std::size_t i = 0; i < terms.size(); ++i) {
        for (std::size_t j = i + 1; j < terms.size(); ++j) {
            if (terms[i] == terms[j]) {
                return Status(ErrorCode::kInvalidArgument,
                              "duplicate term N" + std::to_string(terms[i]));
            }
        }
    }

    for (int k = 0; k < kNumStateTerms; ++k) {
        if (!std::isfinite(lower[k]) || !std::isfinite(upper[k]) || !std::isfinite(start_lo[k]) ||
            !std::isfinite(start_hi[k])) {
            return Status(ErrorCode::kNonFiniteInput, "bounds contain NaN/Inf");
        }
        if (!(lower[k] <= upper[k])) {
            return Status(ErrorCode::kInvalidArgument, "lower bound above upper bound");
        }
        if (!(lower[k] <= start_lo[k]) || !(start_lo[k] <= start_hi[k]) ||
            !(start_hi[k] <= upper[k])) {
            return Status(ErrorCode::kInvalidArgument,
                          "start box must satisfy lower <= start_lo <= start_hi <= upper");
        }
    }
    return Status::Ok();
}

Status prepare_problem(const ProblemSpec& spec, const ObservationBundle& bundle,
                       PreparedProblem& out) {
    PD_RETURN_IF_ERROR(spec.validate());
    PD_RETURN_IF_ERROR(validate_bundle(bundle));

    if (bundle.img_size != spec.optics.img_size) {
        return Status(ErrorCode::kInvalidDimension,
                      "bundle img_size " + std::to_string(bundle.img_size) +
                          " does not match spec img_size " + std::to_string(spec.optics.img_size));
    }

    std::vector<double> defocus = spec.defocus.empty() ? bundle.defocus : spec.defocus;
    if (defocus.size() != bundle.defocus.size()) {
        return Status(ErrorCode::kInvalidDimension,
                      "spec defocus has " + std::to_string(defocus.size()) +
                          " entries but the bundle has " + std::to_string(bundle.defocus.size()));
    }
    for (std::size_t i = 0; i < defocus.size(); ++i) {
        if (defocus[i] != bundle.defocus[i]) {
            return Status(ErrorCode::kInvalidArgument,
                          "spec defocus differs from the bundle at frame " + std::to_string(i));
        }
    }

    PreparedProblem problem;
    problem.spec = spec;
    problem.spec.defocus = defocus;
    if (problem.spec.terms.empty()) {
        for (int j = kFirstStateNoll; j <= kLastStateNoll; ++j) problem.spec.terms.push_back(j);
    }
    PD_RETURN_IF_ERROR(preprocess(bundle, problem.data));
    PD_RETURN_IF_ERROR(PupilBasis::build(spec.optics, problem.basis));
    problem.has_truth = bundle.has_truth;
    problem.truth = bundle.truth;

    out = std::move(problem);
    return Status::Ok();
}

}  // namespace pd
