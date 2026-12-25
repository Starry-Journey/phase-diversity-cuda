#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace pd {

// Optical setup.  fft_size = img_size * oversample and must be a power of two.
struct OpticalParams {
    int img_size = 256;
    int oversample = 2;
    double pupil_radius = 0.45;
    double obscuration = 0.0;

    int fft_size() const { return img_size * oversample; }
    int img_total() const { return img_size * img_size; }
    int fft_total() const { return fft_size() * fft_size(); }
};

// Frozen limits (see docs/01-口径冻结清单.md).
constexpr int kMaxFrames = 16;
constexpr int kMinFrames = 2;
constexpr int kMaxFftSize = 8192;

// The solved state is Noll 4..15 (12 terms).  Index into Coeffs is noll - 4.
constexpr int kFirstStateNoll = 4;
constexpr int kLastStateNoll = 15;
constexpr int kNumStateTerms = kLastStateNoll - kFirstStateNoll + 1;

using Coeffs = std::array<double, kNumStateTerms>;

inline int state_index(int noll_j) { return noll_j - kFirstStateNoll; }
inline bool is_state_noll(int noll_j) {
    return noll_j >= kFirstStateNoll && noll_j <= kLastStateNoll;
}

// Reference truth of the legacy 45 degree case (old make_aberration_model(45)).
Coeffs legacy45_truth();

}  // namespace pd
