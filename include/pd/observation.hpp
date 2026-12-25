#pragma once

#include <vector>

#include "pd/status.hpp"
#include "pd/types.hpp"

namespace pd {

// One observation: n_frames PSF cutouts plus everything the cost needs.
// mask / variance are per pixel and shared by all frames (per-frame masks are
// a later extension; the frozen dataset generator uses static bad pixels).
struct ObservationBundle {
    int img_size = 0;
    std::vector<double> defocus;                // waves, per frame
    std::vector<std::vector<double>> frames;    // [frame][pixel], raw counts
    std::vector<unsigned char> mask;            // optional, 1 = valid
    std::vector<double> variance;               // optional, per pixel
    std::vector<double> background;             // optional, per frame
    double exposure = 1.0;                      // metadata; validated, not applied
    bool has_truth = false;
    Coeffs truth{};
};

struct PreprocessedData {
    int img_size = 0;
    int n_frames = 0;
    std::vector<double> frames;               // background subtracted + normalised
    std::vector<unsigned char> mask;          // img_total, 1 = valid
    std::vector<double> weights;              // img_total, 0 = invalid
    bool has_variance = false;
    std::vector<double> variance;             // img_total (only when provided)
    std::vector<double> background_used;      // per frame
    std::vector<double> frame_sums;           // per frame, before normalisation
    bool has_duplicate_defocus = false;
    int n_valid = 0;                          // valid pixels per frame

    std::size_t img_total() const {
        return static_cast<std::size_t>(img_size) * static_cast<std::size_t>(img_size);
    }
};

Status validate_bundle(const ObservationBundle& bundle);

// Background subtraction (negatives preserved), per-frame energy
// normalisation over the valid pixels.
Status preprocess(const ObservationBundle& bundle, PreprocessedData& out);

// True median: even sample counts average the two middle values.
double median_of(std::vector<double> values);

}  // namespace pd
