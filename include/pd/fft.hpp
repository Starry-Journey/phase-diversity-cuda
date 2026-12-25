#pragma once

#include <complex>

#include "pd/status.hpp"

namespace pd {

// In-place 2D forward FFT of a power-of-two square buffer.
// FFTW is used when available (PD_WITH_FFTW); otherwise a built-in radix-2
// implementation keeps the core buildable and testable everywhere.
class Fft2d {
public:
    Fft2d() = default;
    ~Fft2d();

    Fft2d(const Fft2d&) = delete;
    Fft2d& operator=(const Fft2d&) = delete;

    // Not thread safe (the FFTW planner is not).  Create plans serially.
    Status plan(int n);

    // Aligned work buffer of n*n complex doubles.
    std::complex<double>* buffer();

    // In-place, unnormalised forward transform of buffer().
    Status execute();

    int size() const { return n_; }
    static const char* backend_name();

private:
    int n_ = 0;
    std::complex<double>* data_ = nullptr;
    void* plan_ = nullptr;
    std::complex<double>* twiddles_ = nullptr;
};

}  // namespace pd
