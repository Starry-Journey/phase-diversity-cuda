#pragma once

#include <array>
#include <memory>
#include <vector>

#include "pd/status.hpp"
#include "pd/types.hpp"

namespace pd {

struct PupilGrid {
    int size = 0;                     // fft_size
    std::vector<double> rho;          // r / pupil_radius
    std::vector<double> theta;        // atan2(y, x)
    std::vector<unsigned char> mask;  // 1 = inside the pupil

    int total() const { return size * size; }
    int samples() const;
};

Status validate_optics(const OpticalParams& params);
Status make_pupil_grid(const OpticalParams& params, PupilGrid& out);

// Immutable, shareable description of the pupil: only the masked samples are
// stored, which is ~16% of the grid for pupil_radius = 0.45.
class PupilBasis {
public:
    static Status build(const OpticalParams& params, std::shared_ptr<const PupilBasis>& out);

    const OpticalParams& params() const { return params_; }
    const PupilGrid& grid() const { return grid_; }
    int n_masked() const { return static_cast<int>(masked_index_.size()); }
    const std::vector<int>& masked_index() const { return masked_index_; }
    // Compact per-term basis values at the masked samples, indexed by
    // state_index(noll_j) = noll_j - 4.
    const std::vector<double>& term(int state_idx) const { return terms_[state_idx]; }

private:
    OpticalParams params_;
    PupilGrid grid_;
    std::vector<int> masked_index_;
    std::array<std::vector<double>, kNumStateTerms> terms_;
};

// RMS(W_pred - W_true) over the masked pupil, in waves.
double wavefront_rms(const Coeffs& pred, const Coeffs& truth, const PupilBasis& basis);

}  // namespace pd
