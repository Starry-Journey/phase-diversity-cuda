#pragma once

#include <vector>

#include "pd/observation.hpp"
#include "pd/status.hpp"

namespace pd {

struct CostResult {
    double cost = 0.0;          // weighted mean squared residual
    double sse_sum = 0.0;       // sum w (m - d)^2  (comparable with the old C++ sum)
    double weight_sum = 0.0;    // sum w
    double residual_rms = 0.0;  // sqrt(cost)
    int n_valid = 0;            // valid pixels per frame
    std::vector<double> frame_costs;  // per-frame weighted mean
};

// Re-normalise model frames over the same valid mask as the data.
Status normalize_model_frames(double* model_frames, int n_frames, const PreprocessedData& data);

Status compute_cost(const PreprocessedData& data, const double* model_frames, CostResult& out);

// Writes model - data for every pixel (invalid pixels are zeroed).
Status compute_residuals(const PreprocessedData& data, const double* model_frames,
                         double* residual_out);

}  // namespace pd
