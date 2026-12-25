#include "pd/evaluator.hpp"

#include <string>

#include "pd/cost.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace pd {
namespace {

int current_thread_id() {
#if defined(_OPENMP)
    return omp_get_thread_num();
#else
    return 0;
#endif
}

}  // namespace

CpuBatchEvaluator::CpuBatchEvaluator(int threads) {
#if defined(_OPENMP)
    threads_ = threads > 0 ? threads : omp_get_max_threads();
#else
    (void)threads;
    threads_ = 1;
#endif
    if (threads_ < 1) threads_ = 1;
}

Status CpuBatchEvaluator::prepare(const PreparedProblem& problem) {
    if (!problem.basis) {
        return Status(ErrorCode::kInternal, "problem has no pupil basis");
    }
    basis_ = problem.basis;
    defocus_ = problem.spec.defocus;
    const std::size_t stride = static_cast<std::size_t>(problem.n_frames()) *
                               problem.data.img_total();

    kernels_.clear();
    model_buffers_.clear();
    kernels_.reserve(static_cast<std::size_t>(threads_));
    model_buffers_.resize(static_cast<std::size_t>(threads_));
    for (int t = 0; t < threads_; ++t) {
        auto kernel = std::make_unique<ForwardKernel>(basis_);
        // Serial on purpose: plan creation is not thread safe.
        PD_RETURN_IF_ERROR(kernel->prepare());
        kernels_.push_back(std::move(kernel));
        model_buffers_[static_cast<std::size_t>(t)].assign(stride, 0.0);
    }
    prepared_ = true;
    return Status::Ok();
}

Status CpuBatchEvaluator::evaluate(const PreparedProblem& problem, const CandidateBatch& batch,
                                   CostBatch& out, bool want_residuals) {
    if (!prepared_) {
        return Status(ErrorCode::kInternal, "CpuBatchEvaluator::prepare() was not called");
    }
    if (batch.n < 0) {
        return Status(ErrorCode::kInvalidArgument, "candidate count must not be negative");
    }
    if (batch.coeffs.size() != static_cast<std::size_t>(batch.n) * kNumStateTerms) {
        return Status(ErrorCode::kInvalidDimension, "candidate buffer size does not match n");
    }

    const PreprocessedData& data = problem.data;
    const int n_frames = data.n_frames;
    const std::size_t img_total = data.img_total();
    const std::size_t stride = static_cast<std::size_t>(n_frames) * img_total;

    out.resize(batch.n, want_residuals, stride);
    out.n_failed = 0;
    if (batch.n == 0) return Status::Ok();

    int failed = 0;
#if defined(_OPENMP)
#pragma omp parallel for num_threads(threads_) schedule(static) reduction(+ : failed)
#endif
    for (int i = 0; i < batch.n; ++i) {
        const int tid = current_thread_id();
        ForwardKernel& kernel = *kernels_[static_cast<std::size_t>(tid)];
        double* model = model_buffers_[static_cast<std::size_t>(tid)].data();

        Status st = kernel.psf_stack(batch.coeffs_at(i), defocus_, model);
        if (st.ok()) st = normalize_model_frames(model, n_frames, data);
        CostResult cr;
        if (st.ok()) st = compute_cost(data, model, cr);
        if (st.ok() && want_residuals) {
            st = compute_residuals(data, model, out.residuals.data() + static_cast<std::size_t>(i) * stride);
        }

        out.status[i] = static_cast<int>(st.code());
        if (st.ok()) {
            out.cost[i] = cr.cost;
            out.sse_sum[i] = cr.sse_sum;
            out.residual_rms[i] = cr.residual_rms;
        } else {
            ++failed;
        }
    }
    out.n_failed = failed;
    return Status::Ok();
}

}  // namespace pd
