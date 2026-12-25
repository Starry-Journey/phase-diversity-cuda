#include <cmath>
#include <vector>

#include "pd/cost.hpp"
#include "pd/observation.hpp"
#include "test_framework.hpp"

using namespace pd;

namespace {

ObservationBundle make_bundle(int img, const std::vector<double>& defocus) {
    ObservationBundle b;
    b.img_size = img;
    b.defocus = defocus;
    b.frames.resize(defocus.size());
    for (std::vector<double>& f : b.frames) {
        f.assign(static_cast<std::size_t>(img) * img, 10.0);
    }
    b.exposure = 1.0;
    return b;
}

}  // namespace

PD_TEST(validate_bundle_rejects_malformed_input) {
    const std::vector<double> defocus = {-1.0, 0.0, 1.0};
    ObservationBundle good = make_bundle(4, defocus);
    PD_CHECK_CODE(validate_bundle(good), ErrorCode::kOk);

    ObservationBundle b = good;
    b.img_size = 0;
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidDimension);

    b = good;
    b.defocus = {0.0};  // single frame cannot be identified
    b.frames.resize(1);
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidDimension);

    b = good;
    b.frames.pop_back();  // manifest declares 3 frames, only 2 present
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kMissingFrame);

    b = good;
    b.frames.push_back(b.frames[0]);  // more frames than defocus entries
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidDimension);

    b = good;
    b.frames[1].pop_back();  // wrong frame size
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidDimension);

    b = good;
    b.frames[0][3] = std::nan("");
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kNonFiniteInput);

    b = good;
    b.defocus[2] = INFINITY;
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kNonFiniteInput);

    b = good;
    b.exposure = -1.0;
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kNegativeExposure);

    b = good;
    b.exposure = 0.0;
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidArgument);

    b = good;
    b.exposure = std::nan("");
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kNonFiniteInput);

    b = good;
    b.mask.assign(15, 1);  // wrong size
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidMask);

    b = good;
    b.mask.assign(16, 1);
    b.mask[0] = 2;  // not 0/1
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidMask);

    b = good;
    b.mask.assign(16, 0);  // everything invalid
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidMask);

    b = good;
    b.variance.assign(16, 0.0);  // must be positive
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidArgument);

    b = good;
    b.variance.assign(16, std::nan(""));
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kNonFiniteInput);

    b = good;
    b.background.assign(2, 10.0);  // wrong length
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kInvalidDimension);

    b = good;
    b.has_truth = true;
    b.truth[0] = std::nan("");
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kNonFiniteInput);
}

PD_TEST(zero_defocus_and_duplicate_frames_are_legal) {
    ObservationBundle b = make_bundle(4, {0.0, 0.0, 1.0});
    // Explicit background: constant frames would leave no signal after the
    // median fallback, which is a different (legal) failure mode.
    b.background = {0.0, 0.0, 0.0};
    PD_CHECK_CODE(validate_bundle(b), ErrorCode::kOk);

    PreprocessedData data;
    PD_CHECK_CODE(preprocess(b, data), ErrorCode::kOk);
    PD_CHECK(data.has_duplicate_defocus);

    ObservationBundle c = make_bundle(4, {0.0, -1.0, 1.0});
    c.background = {0.0, 0.0, 0.0};
    PD_CHECK_CODE(preprocess(c, data), ErrorCode::kOk);
    PD_CHECK(!data.has_duplicate_defocus);
}

PD_TEST(preprocess_subtracts_background_keeps_negatives_and_normalises) {
    ObservationBundle b = make_bundle(4, {-1.0, 1.0});
    b.background = {10.0, 10.0};
    // frame 0: one pixel below the background, the rest above
    b.frames[0][0] = 9.0;
    for (int i = 1; i < 16; ++i) b.frames[0][static_cast<std::size_t>(i)] = 11.0;
    for (int i = 0; i < 16; ++i) b.frames[1][static_cast<std::size_t>(i)] = 12.0;

    PreprocessedData data;
    PD_CHECK_CODE(preprocess(b, data), ErrorCode::kOk);
    PD_CHECK(data.n_frames == 2);
    PD_CHECK(data.n_valid == 16);
    PD_CHECK(data.frames[0] < 0.0);  // negatives are preserved
    PD_CHECK_NEAR(data.frame_sums[0], 14.0, 1e-12);  // -1 + 15 * (+1)

    double sum0 = 0.0;
    double sum1 = 0.0;
    for (int i = 0; i < 16; ++i) {
        sum0 += data.frames[static_cast<std::size_t>(i)];
        sum1 += data.frames[16 + static_cast<std::size_t>(i)];
    }
    PD_CHECK_NEAR(sum0, 1.0, 1e-12);
    PD_CHECK_NEAR(sum1, 1.0, 1e-12);
}

PD_TEST(preprocess_falls_back_to_the_median_background) {
    ObservationBundle b = make_bundle(4, {-1.0, 1.0});
    for (int i = 0; i < 16; ++i) {
        // 8 x 10, 7 x 11, 1 x 30: the two middle values are 10 and 11 (true
        // median 10.5) and the bright pixel keeps the signal positive.
        const double v = (i < 8) ? 10.0 : ((i < 15) ? 11.0 : 30.0);
        b.frames[0][static_cast<std::size_t>(i)] = v;
        b.frames[1][static_cast<std::size_t>(i)] = v;
    }
    PreprocessedData data;
    PD_CHECK_CODE(preprocess(b, data), ErrorCode::kOk);
    if (!data.background_used.empty()) {
        PD_CHECK_NEAR(data.background_used[0], 10.5, 1e-12);  // true median of 10/11
        PD_CHECK_NEAR(data.background_used[1], 10.5, 1e-12);
        PD_CHECK_NEAR(data.frame_sums[0], 19.0, 1e-12);
    }
}

PD_TEST(preprocess_rejects_non_positive_signal) {
    ObservationBundle b = make_bundle(4, {-1.0, 1.0});
    b.background = {10.0, 10.0};  // every pixel equals the background
    PreprocessedData data;
    PD_CHECK_CODE(preprocess(b, data), ErrorCode::kNumericalFailure);
}

PD_TEST(cost_matches_a_hand_computed_value) {
    PreprocessedData data;
    data.img_size = 2;
    data.n_frames = 2;
    data.frames = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    data.mask.assign(4, 1);
    data.weights.assign(4, 1.0);
    data.n_valid = 4;

    const double model[8] = {0.1, 0.25, 0.3, 0.35, 0.5, 0.6, 0.7, 0.9};
    CostResult cr;
    PD_CHECK_CODE(compute_cost(data, model, cr), ErrorCode::kOk);

    PD_CHECK_NEAR(cr.sse_sum, 0.015, 1e-15);
    PD_CHECK_NEAR(cr.weight_sum, 8.0, 1e-15);
    PD_CHECK_NEAR(cr.cost, 0.001875, 1e-15);
    PD_CHECK_NEAR(cr.residual_rms, std::sqrt(0.001875), 1e-15);
    PD_CHECK_NEAR(cr.frame_costs[0], 0.00125, 1e-15);
    PD_CHECK_NEAR(cr.frame_costs[1], 0.0025, 1e-15);
}

PD_TEST(cost_ignores_masked_pixels_and_uses_variance_weights) {
    PreprocessedData data;
    data.img_size = 2;
    data.n_frames = 1;
    data.frames = {0.1, 0.2, 0.3, 0.4};
    data.mask = {1, 0, 1, 1};
    data.weights = {1.0, 0.0, 2.0, 4.0};  // inverse variance weights
    data.n_valid = 3;

    const double model[4] = {0.2, 9.9, 0.4, 0.5};
    CostResult cr;
    PD_CHECK_CODE(compute_cost(data, model, cr), ErrorCode::kOk);

    // weighted: 1*(0.1)^2 + 2*(0.1)^2 + 4*(0.1)^2 = 0.07, weights 7
    PD_CHECK_NEAR(cr.sse_sum, 0.07, 1e-15);
    PD_CHECK_NEAR(cr.weight_sum, 7.0, 1e-15);
    PD_CHECK_NEAR(cr.cost, 0.01, 1e-15);

    double residual[4];
    PD_CHECK_CODE(compute_residuals(data, model, residual), ErrorCode::kOk);
    PD_CHECK(residual[1] == 0.0);  // masked pixel is zeroed
    PD_CHECK_NEAR(residual[0], 0.1, 1e-15);
}

PD_TEST(normalize_model_frames_scales_and_rejects_zero_energy) {
    PreprocessedData data;
    data.img_size = 2;
    data.n_frames = 1;
    data.frames = {0.25, 0.25, 0.25, 0.25};
    data.mask.assign(4, 1);
    data.weights.assign(4, 1.0);
    data.n_valid = 4;

    double model[4] = {1.0, 2.0, 3.0, 4.0};
    PD_CHECK_CODE(normalize_model_frames(model, 1, data), ErrorCode::kOk);
    PD_CHECK_NEAR(model[0] + model[1] + model[2] + model[3], 1.0, 1e-12);
    PD_CHECK_NEAR(model[3], 0.4, 1e-12);

    double zero[4] = {0.0, 0.0, 0.0, 0.0};
    PD_CHECK_CODE(normalize_model_frames(zero, 1, data), ErrorCode::kNumericalFailure);
    PD_CHECK_CODE(normalize_model_frames(model, 2, data), ErrorCode::kInvalidDimension);
}
