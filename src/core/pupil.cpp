#include "pd/pupil.hpp"

#include <cmath>

#include "pd/zernike.hpp"

namespace pd {

int PupilGrid::samples() const {
    int n = 0;
    for (unsigned char m : mask) n += (m != 0) ? 1 : 0;
    return n;
}

Status validate_optics(const OpticalParams& params) {
    if (params.img_size <= 0 || params.oversample <= 0) {
        return Status(ErrorCode::kInvalidDimension, "img_size and oversample must be positive");
    }
    const int n = params.fft_size();
    if (n < 8 || n > kMaxFftSize) {
        return Status(ErrorCode::kInvalidDimension,
                      "fft_size = img_size*oversample must be in [8, " +
                          std::to_string(kMaxFftSize) + "], got " + std::to_string(n));
    }
    if ((n & (n - 1)) != 0) {
        return Status(ErrorCode::kInvalidDimension,
                      "fft_size must be a power of two, got " + std::to_string(n));
    }
    if (!std::isfinite(params.pupil_radius) || !(params.pupil_radius > 0.0) ||
        !(params.pupil_radius <= 1.0)) {
        return Status(ErrorCode::kInvalidArgument, "pupil_radius must be in (0, 1]");
    }
    if (!std::isfinite(params.obscuration) || params.obscuration < 0.0 ||
        params.obscuration >= 1.0) {
        return Status(ErrorCode::kInvalidArgument, "obscuration must be in [0, 1)");
    }
    return Status::Ok();
}

Status make_pupil_grid(const OpticalParams& params, PupilGrid& out) {
    PD_RETURN_IF_ERROR(validate_optics(params));

    const int n = params.fft_size();
    const int total = n * n;

    PupilGrid grid;
    grid.size = n;
    grid.rho.assign(total, 0.0);
    grid.theta.assign(total, 0.0);
    grid.mask.assign(total, 0);

    // Endpoint-inclusive grid on [-1, 1]^2 (frozen to match the old project).
    const double scale = 2.0 / static_cast<double>(n - 1);
    for (int y = 0; y < n; ++y) {
        const double ny = -1.0 + static_cast<double>(y) * scale;
        for (int x = 0; x < n; ++x) {
            const double nx = -1.0 + static_cast<double>(x) * scale;
            const int idx = y * n + x;
            const double r = std::sqrt(nx * nx + ny * ny);
            grid.rho[idx] = r / params.pupil_radius;
            grid.theta[idx] = std::atan2(ny, nx);
            const bool inside = (r <= params.pupil_radius) &&
                                (r >= params.obscuration * params.pupil_radius);
            grid.mask[idx] = inside ? 1 : 0;
        }
    }

    if (grid.samples() == 0) {
        return Status(ErrorCode::kInvalidArgument,
                      "pupil mask is empty for the given radius/obscuration");
    }
    out = std::move(grid);
    return Status::Ok();
}

Status PupilBasis::build(const OpticalParams& params, std::shared_ptr<const PupilBasis>& out) {
    auto basis = std::make_shared<PupilBasis>();
    basis->params_ = params;
    PD_RETURN_IF_ERROR(make_pupil_grid(params, basis->grid_));

    const PupilGrid& grid = basis->grid_;
    const int total = grid.total();
    basis->masked_index_.reserve(static_cast<std::size_t>(grid.samples()));
    for (int idx = 0; idx < total; ++idx) {
        if (grid.mask[idx]) basis->masked_index_.push_back(idx);
    }
    const std::size_t nm = basis->masked_index_.size();
    for (int k = 0; k < kNumStateTerms; ++k) {
        basis->terms_[k].assign(nm, 0.0);
    }
    for (std::size_t i = 0; i < nm; ++i) {
        const int idx = basis->masked_index_[i];
        for (int k = 0; k < kNumStateTerms; ++k) {
            const NollTerm t = noll_to_nm(kFirstStateNoll + k);
            basis->terms_[k][i] = zernike_value(t.n, t.m, grid.rho[idx], grid.theta[idx]);
        }
    }
    out = std::move(basis);
    return Status::Ok();
}

double wavefront_rms(const Coeffs& pred, const Coeffs& truth, const PupilBasis& basis) {
    const int nm = basis.n_masked();
    if (nm <= 0) return 0.0;
    double acc = 0.0;
    for (int i = 0; i < nm; ++i) {
        double w = 0.0;
        for (int k = 0; k < kNumStateTerms; ++k) {
            w += (pred[k] - truth[k]) * basis.term(k)[i];
        }
        acc += w * w;
    }
    return std::sqrt(acc / static_cast<double>(nm));
}

}  // namespace pd
