#include "pd/fft.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#if defined(PD_WITH_FFTW)
#include <fftw3.h>
#endif

namespace pd {
namespace {

#if !defined(PD_WITH_FFTW)
void fft1d(std::complex<double>* data, int n, const std::complex<double>* tw) {
    // Bit-reversal permutation.
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(data[i], data[j]);
    }
    // Cooley-Tukey with table twiddles (index based, so no error accumulation).
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len / 2;
        const int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; ++j) {
                const std::complex<double> w = tw[j * step];
                const std::complex<double> u = data[i + j];
                const std::complex<double> v = data[i + j + half] * w;
                data[i + j] = u + v;
                data[i + j + half] = u - v;
            }
        }
    }
}
#endif

}  // namespace

Fft2d::~Fft2d() {
#if defined(PD_WITH_FFTW)
    if (plan_) fftw_destroy_plan(static_cast<fftw_plan>(plan_));
    if (data_) fftw_free(data_);
#else
    if (data_) std::free(data_);
    if (twiddles_) std::free(twiddles_);
#endif
}

const char* Fft2d::backend_name() {
#if defined(PD_WITH_FFTW)
    return "fftw3";
#else
    return "builtin-radix2";
#endif
}

Status Fft2d::plan(int n) {
    if (n <= 0 || (n & (n - 1)) != 0) {
        return Status(ErrorCode::kInvalidDimension,
                      "FFT size must be a power of two, got " + std::to_string(n));
    }
#if defined(PD_WITH_FFTW)
    if (plan_) {
        fftw_destroy_plan(static_cast<fftw_plan>(plan_));
        plan_ = nullptr;
    }
    if (data_) {
        fftw_free(data_);
        data_ = nullptr;
    }
    const std::size_t count = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    data_ = reinterpret_cast<std::complex<double>*>(fftw_malloc(sizeof(fftw_complex) * count));
    if (!data_) return Status(ErrorCode::kInsufficientMemory, "fftw_malloc failed");
    // FFTW_ESTIMATE keeps planning deterministic (MEASURE picks plans by
    // timing, which would make results differ between runs).
    plan_ = fftw_plan_dft_2d(n, n, reinterpret_cast<fftw_complex*>(data_),
                             reinterpret_cast<fftw_complex*>(data_), FFTW_FORWARD,
                             FFTW_ESTIMATE);
    if (!plan_) return Status(ErrorCode::kPlanFailure, "fftw_plan_dft_2d failed");
    n_ = n;
    return Status::Ok();
#else
    if (data_) std::free(data_);
    if (twiddles_) std::free(twiddles_);
    data_ = nullptr;
    twiddles_ = nullptr;
    const std::size_t count = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    data_ = static_cast<std::complex<double>*>(std::malloc(sizeof(std::complex<double>) * count));
    twiddles_ = static_cast<std::complex<double>*>(
        std::malloc(sizeof(std::complex<double>) * static_cast<std::size_t>(n / 2)));
    if (!data_ || !twiddles_) {
        return Status(ErrorCode::kInsufficientMemory, "FFT buffer allocation failed");
    }
    const double pi = 3.14159265358979323846;
    for (int k = 0; k < n / 2; ++k) {
        const double ang = -2.0 * pi * static_cast<double>(k) / static_cast<double>(n);
        twiddles_[k] = std::complex<double>(std::cos(ang), std::sin(ang));
    }
    n_ = n;
    return Status::Ok();
#endif
}

std::complex<double>* Fft2d::buffer() { return data_; }

Status Fft2d::execute() {
    if (n_ <= 0 || !data_) return Status(ErrorCode::kPlanFailure, "FFT plan not initialised");
#if defined(PD_WITH_FFTW)
    fftw_execute(static_cast<fftw_plan>(plan_));
    return Status::Ok();
#else
    std::vector<std::complex<double>> line(static_cast<std::size_t>(n_));
    const std::size_t row_bytes = sizeof(std::complex<double>) * static_cast<std::size_t>(n_);
    for (int y = 0; y < n_; ++y) {
        std::complex<double>* row = data_ + static_cast<std::size_t>(y) * n_;
        std::memcpy(line.data(), row, row_bytes);
        fft1d(line.data(), n_, twiddles_);
        std::memcpy(row, line.data(), row_bytes);
    }
    for (int x = 0; x < n_; ++x) {
        for (int y = 0; y < n_; ++y) {
            line[static_cast<std::size_t>(y)] = data_[static_cast<std::size_t>(y) * n_ + x];
        }
        fft1d(line.data(), n_, twiddles_);
        for (int y = 0; y < n_; ++y) {
            data_[static_cast<std::size_t>(y) * n_ + x] = line[static_cast<std::size_t>(y)];
        }
    }
    return Status::Ok();
#endif
}

}  // namespace pd
