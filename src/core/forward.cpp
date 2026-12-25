#include "pd/forward.hpp"

#include <algorithm>
#include <cmath>

namespace pd {
namespace {
constexpr double kTwoPi = 6.283185307179586476925;
}

ForwardKernel::ForwardKernel(std::shared_ptr<const PupilBasis> basis)
    : basis_(std::move(basis)) {}

Status ForwardKernel::prepare() {
    if (!basis_) return Status(ErrorCode::kInternal, "ForwardKernel has no pupil basis");
    PD_RETURN_IF_ERROR(fft_.plan(basis_->params().fft_size()));
    prepared_ = true;
    return Status::Ok();
}

Status ForwardKernel::psf(const Coeffs& coeffs, double defocus, double* out) {
    if (!prepared_) return Status(ErrorCode::kPlanFailure, "ForwardKernel::prepare() not called");
    if (!out) return Status(ErrorCode::kInvalidArgument, "psf output pointer is null");
    return run_frame(coeffs, defocus, out);
}

Status ForwardKernel::psf_stack(const Coeffs& coeffs, const std::vector<double>& defocus,
                                double* out) {
    if (!prepared_) return Status(ErrorCode::kPlanFailure, "ForwardKernel::prepare() not called");
    if (!out) return Status(ErrorCode::kInvalidArgument, "psf_stack output pointer is null");
    if (defocus.empty() || defocus.size() > static_cast<std::size_t>(kMaxFrames)) {
        return Status(ErrorCode::kInvalidDimension, "frame count out of range");
    }
    const std::size_t img_total = static_cast<std::size_t>(basis_->params().img_total());
    for (std::size_t f = 0; f < defocus.size(); ++f) {
        PD_RETURN_IF_ERROR(run_frame(coeffs, defocus[f], out + f * img_total));
    }
    return Status::Ok();
}

Status ForwardKernel::run_frame(const Coeffs& coeffs, double defocus, double* out) {
    for (double c : coeffs) {
        if (!std::isfinite(c)) {
            return Status(ErrorCode::kNonFiniteInput, "coefficient vector contains NaN/Inf");
        }
    }
    if (!std::isfinite(defocus)) {
        return Status(ErrorCode::kNonFiniteInput, "defocus is NaN/Inf");
    }

    const OpticalParams& params = basis_->params();
    const int n = params.fft_size();
    const int img = params.img_size;
    const int os = params.oversample;
    const int total = n * n;
    const int img_total = img * img;

    std::complex<double>* buf = fft_.buffer();
    std::fill(buf, buf + total, std::complex<double>(0.0, 0.0));

    // The known defocus acts on the N4 (state index 0) term.
    Coeffs c = coeffs;
    c[state_index(4)] += defocus;

    const int nm = basis_->n_masked();
    const std::vector<int>& idx = basis_->masked_index();
    for (int i = 0; i < nm; ++i) {
        double phase = 0.0;
        for (int k = 0; k < kNumStateTerms; ++k) {
            phase += c[k] * basis_->term(k)[static_cast<std::size_t>(i)];
        }
        const double ang = kTwoPi * phase;
        buf[idx[static_cast<std::size_t>(i)]] = std::complex<double>(std::cos(ang), std::sin(ang));
    }

    PD_RETURN_IF_ERROR(fft_.execute());

    // |F|^2 with fftshift, block-summed over oversample x oversample, then
    // normalised to sum = 1.  The 1/n^2 factor and the block mean/sum choice
    // cancel in the final normalisation.
    const int half = n / 2;
    double sum = 0.0;
    for (int oy = 0; oy < img; ++oy) {
        for (int ox = 0; ox < img; ++ox) {
            double s = 0.0;
            for (int dy = 0; dy < os; ++dy) {
                const int y = oy * os + dy;
                const int sy = (y + half) % n;
                for (int dx = 0; dx < os; ++dx) {
                    const int x = ox * os + dx;
                    const int sx = (x + half) % n;
                    const std::complex<double> v = buf[sy * n + sx];
                    s += v.real() * v.real() + v.imag() * v.imag();
                }
            }
            out[oy * img + ox] = s;
            sum += s;
        }
    }

    if (!std::isfinite(sum) || !(sum > 1e-20)) {
        return Status(ErrorCode::kNumericalFailure,
                      "PSF energy is not positive; refusing to normalise");
    }
    const double inv = 1.0 / sum;
    for (int i = 0; i < img_total; ++i) out[i] *= inv;
    return Status::Ok();
}

}  // namespace pd
