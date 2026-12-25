#include "pd/cost.hpp"

#include <cmath>

namespace pd {

Status normalize_model_frames(double* model_frames, int n_frames, const PreprocessedData& data) {
    if (!model_frames) return Status(ErrorCode::kInvalidArgument, "model buffer is null");
    if (n_frames != data.n_frames) {
        return Status(ErrorCode::kInvalidDimension, "model frame count does not match data");
    }
    const std::size_t img_total = data.img_total();
    for (int f = 0; f < n_frames; ++f) {
        double* frame = model_frames + static_cast<std::size_t>(f) * img_total;
        double sum = 0.0;
        for (std::size_t i = 0; i < img_total; ++i) {
            if (data.weights[i] > 0.0) sum += frame[i];
        }
        if (!std::isfinite(sum) || !(sum > 1e-20)) {
            return Status(ErrorCode::kNumericalFailure,
                          "model frame " + std::to_string(f) + " has non-positive energy");
        }
        const double inv = 1.0 / sum;
        for (std::size_t i = 0; i < img_total; ++i) frame[i] *= inv;
    }
    return Status::Ok();
}

Status compute_cost(const PreprocessedData& data, const double* model_frames, CostResult& out) {
    if (!model_frames) return Status(ErrorCode::kInvalidArgument, "model buffer is null");
    const std::size_t img_total = data.img_total();
    const int n_frames = data.n_frames;

    CostResult res;
    res.n_valid = data.n_valid;
    res.frame_costs.assign(static_cast<std::size_t>(n_frames), 0.0);

    double sse = 0.0;
    double wsum = 0.0;
    for (int f = 0; f < n_frames; ++f) {
        const double* m = model_frames + static_cast<std::size_t>(f) * img_total;
        const double* d = data.frames.data() + static_cast<std::size_t>(f) * img_total;
        double fsse = 0.0;
        double fw = 0.0;
        for (std::size_t i = 0; i < img_total; ++i) {
            const double w = data.weights[i];
            if (!(w > 0.0)) continue;
            const double diff = m[i] - d[i];
            fsse += w * diff * diff;
            fw += w;
        }
        res.frame_costs[static_cast<std::size_t>(f)] = (fw > 0.0) ? fsse / fw : 0.0;
        sse += fsse;
        wsum += fw;
    }
    if (!std::isfinite(sse) || !std::isfinite(wsum)) {
        return Status(ErrorCode::kNumericalFailure, "cost is not finite");
    }
    res.sse_sum = sse;
    res.weight_sum = wsum;
    res.cost = (wsum > 0.0) ? sse / wsum : 0.0;
    res.residual_rms = std::sqrt(res.cost);
    out = std::move(res);
    return Status::Ok();
}

Status compute_residuals(const PreprocessedData& data, const double* model_frames,
                         double* residual_out) {
    if (!model_frames || !residual_out) {
        return Status(ErrorCode::kInvalidArgument, "residual buffers are null");
    }
    const std::size_t img_total = data.img_total();
    for (int f = 0; f < data.n_frames; ++f) {
        const double* m = model_frames + static_cast<std::size_t>(f) * img_total;
        const double* d = data.frames.data() + static_cast<std::size_t>(f) * img_total;
        double* r = residual_out + static_cast<std::size_t>(f) * img_total;
        for (std::size_t i = 0; i < img_total; ++i) {
            r[i] = (data.weights[i] > 0.0) ? (m[i] - d[i]) : 0.0;
        }
    }
    return Status::Ok();
}

}  // namespace pd
