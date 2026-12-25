#include "pd/observation.hpp"

#include <algorithm>
#include <cmath>

namespace pd {

double median_of(std::vector<double> values) {
    if (values.empty()) return 0.0;
    const std::size_t mid = values.size() / 2;
    const auto mid_it = values.begin() + static_cast<std::ptrdiff_t>(mid);
    std::nth_element(values.begin(), mid_it, values.end());
    if (values.size() % 2 != 0) return *mid_it;
    const double upper = *mid_it;
    const double lower = *std::max_element(values.begin(), mid_it);
    return 0.5 * (lower + upper);
}

Status validate_bundle(const ObservationBundle& b) {
    if (b.img_size <= 0) {
        return Status(ErrorCode::kInvalidDimension, "img_size must be positive");
    }
    const std::size_t img_total =
        static_cast<std::size_t>(b.img_size) * static_cast<std::size_t>(b.img_size);
    const std::size_t n = b.defocus.size();
    if (n < static_cast<std::size_t>(kMinFrames) || n > static_cast<std::size_t>(kMaxFrames)) {
        return Status(ErrorCode::kInvalidDimension,
                      "frame count must be in [2, 16], got " + std::to_string(n));
    }
    if (b.frames.size() < n) {
        return Status(ErrorCode::kMissingFrame,
                      "manifest declares " + std::to_string(n) + " frames but only " +
                          std::to_string(b.frames.size()) + " are present");
    }
    if (b.frames.size() != n) {
        return Status(ErrorCode::kInvalidDimension, "frames and defocus differ in length");
    }
    for (double d : b.defocus) {
        if (!std::isfinite(d)) {
            return Status(ErrorCode::kNonFiniteInput, "defocus contains NaN/Inf");
        }
    }
    if (!std::isfinite(b.exposure)) {
        return Status(ErrorCode::kNonFiniteInput, "exposure is NaN/Inf");
    }
    if (b.exposure < 0.0) {
        return Status(ErrorCode::kNegativeExposure, "exposure must not be negative");
    }
    if (b.exposure == 0.0) {
        return Status(ErrorCode::kInvalidArgument, "exposure must be positive");
    }
    for (std::size_t f = 0; f < n; ++f) {
        if (b.frames[f].size() != img_total) {
            return Status(ErrorCode::kInvalidDimension,
                          "frame " + std::to_string(f) + " has " +
                              std::to_string(b.frames[f].size()) + " pixels, expected " +
                              std::to_string(img_total));
        }
        for (double v : b.frames[f]) {
            if (!std::isfinite(v)) {
                return Status(ErrorCode::kNonFiniteInput,
                              "frame " + std::to_string(f) + " contains NaN/Inf");
            }
        }
    }
    if (!b.mask.empty()) {
        if (b.mask.size() != img_total) {
            return Status(ErrorCode::kInvalidMask, "mask size does not match img_size^2");
        }
        std::size_t valid = 0;
        for (unsigned char m : b.mask) {
            if (m > 1) {
                return Status(ErrorCode::kInvalidMask, "mask entries must be 0 or 1");
            }
            valid += m;
        }
        if (valid == 0) {
            return Status(ErrorCode::kInvalidMask, "mask marks every pixel invalid");
        }
    }
    if (!b.variance.empty()) {
        if (b.variance.size() != img_total) {
            return Status(ErrorCode::kInvalidDimension, "variance size does not match img_size^2");
        }
        for (double v : b.variance) {
            if (!std::isfinite(v)) {
                return Status(ErrorCode::kNonFiniteInput, "variance contains NaN/Inf");
            }
            if (!(v > 0.0)) {
                return Status(ErrorCode::kInvalidArgument, "variance must be positive");
            }
        }
    }
    if (!b.background.empty()) {
        if (b.background.size() != n) {
            return Status(ErrorCode::kInvalidDimension, "background size must match frame count");
        }
        for (double v : b.background) {
            if (!std::isfinite(v)) {
                return Status(ErrorCode::kNonFiniteInput, "background contains NaN/Inf");
            }
        }
    }
    if (b.has_truth) {
        for (double v : b.truth) {
            if (!std::isfinite(v)) {
                return Status(ErrorCode::kNonFiniteInput, "truth contains NaN/Inf");
            }
        }
    }
    return Status::Ok();
}

Status preprocess(const ObservationBundle& b, PreprocessedData& out) {
    PD_RETURN_IF_ERROR(validate_bundle(b));

    const std::size_t img_total =
        static_cast<std::size_t>(b.img_size) * static_cast<std::size_t>(b.img_size);
    const std::size_t n = b.frames.size();

    PreprocessedData data;
    data.img_size = b.img_size;
    data.n_frames = static_cast<int>(n);
    data.frames.assign(n * img_total, 0.0);
    data.mask = b.mask.empty() ? std::vector<unsigned char>(img_total, 1) : b.mask;
    data.has_variance = !b.variance.empty();
    data.variance = b.variance;
    data.weights.assign(img_total, 0.0);
    for (std::size_t i = 0; i < img_total; ++i) {
        if (!data.mask[i]) continue;
        data.weights[i] = data.has_variance ? 1.0 / b.variance[i] : 1.0;
        ++data.n_valid;
    }

    // Zero defocus and duplicate frames are legal; duplicates are only noted.
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            if (b.defocus[i] == b.defocus[j]) data.has_duplicate_defocus = true;
        }
    }

    data.background_used.assign(n, 0.0);
    data.frame_sums.assign(n, 0.0);
    std::vector<double> scratch;
    for (std::size_t f = 0; f < n; ++f) {
        double bg = 0.0;
        if (!b.background.empty()) {
            bg = b.background[f];
        } else {
            scratch.clear();
            scratch.reserve(data.n_valid);
            for (std::size_t i = 0; i < img_total; ++i) {
                if (data.mask[i]) scratch.push_back(b.frames[f][i]);
            }
            bg = median_of(scratch);
        }
        data.background_used[f] = bg;

        double sum = 0.0;
        double* dst = data.frames.data() + f * img_total;
        for (std::size_t i = 0; i < img_total; ++i) {
            // Negatives are preserved on purpose: clipping would turn the
            // noise into a positive bias and pull the solution towards a
            // sharper pseudo solution.
            const double v = b.frames[f][i] - bg;
            dst[i] = v;
            if (data.mask[i]) sum += v;
        }
        if (!std::isfinite(sum) || !(sum > 1e-12)) {
            return Status(ErrorCode::kNumericalFailure,
                          "frame " + std::to_string(f) +
                              " has non-positive total signal after background subtraction");
        }
        data.frame_sums[f] = sum;
        const double inv = 1.0 / sum;
        for (std::size_t i = 0; i < img_total; ++i) dst[i] *= inv;
    }

    out = std::move(data);
    return Status::Ok();
}

}  // namespace pd
