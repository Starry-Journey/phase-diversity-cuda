#pragma once

#include <memory>
#include <vector>

#include "pd/forward.hpp"
#include "pd/problem.hpp"
#include "pd/status.hpp"

namespace pd {

// The only evaluation abstraction.  Two real implementations exist over the
// project life: the CPU backend (here) and the CUDA batch backend (M2).
class BatchEvaluator {
public:
    virtual ~BatchEvaluator() = default;

    virtual const char* name() const = 0;
    virtual int threads() const = 0;

    // Evaluates every candidate.  Per-candidate failures land in
    // out.status[i] and out.n_failed; the call itself only fails on contract
    // violations (bad sizes, unprepared backend).
    virtual Status evaluate(const PreparedProblem& problem, const CandidateBatch& batch,
                            CostBatch& out, bool want_residuals) = 0;
};

class CpuBatchEvaluator final : public BatchEvaluator {
public:
    // threads <= 0 means "use the OpenMP default".
    explicit CpuBatchEvaluator(int threads = 0);

    // Creates one FFT plan + workspace per thread.  Must be called serially:
    // the FFTW planner is not thread safe.
    Status prepare(const PreparedProblem& problem);

    Status evaluate(const PreparedProblem& problem, const CandidateBatch& batch, CostBatch& out,
                    bool want_residuals) override;

    const char* name() const override { return "cpu"; }
    int threads() const override { return threads_; }

private:
    int threads_ = 1;
    std::shared_ptr<const PupilBasis> basis_;
    std::vector<double> defocus_;
    std::vector<std::unique_ptr<ForwardKernel>> kernels_;
    std::vector<std::vector<double>> model_buffers_;
    bool prepared_ = false;
};

}  // namespace pd
