#pragma once

#include <memory>
#include <vector>

#include "pd/fft.hpp"
#include "pd/pupil.hpp"
#include "pd/status.hpp"
#include "pd/types.hpp"

namespace pd {

// Per-thread forward kernel: owns its FFT plan and work buffers, shares the
// immutable PupilBasis.  Building the plan is not thread safe, so call
// prepare() serially before entering a parallel region.
class ForwardKernel {
public:
    explicit ForwardKernel(std::shared_ptr<const PupilBasis> basis);

    Status prepare();

    // One PSF frame, normalised to sum = 1.  out has img_total entries.
    Status psf(const Coeffs& coeffs, double defocus, double* out);

    // n_frames PSFs, contiguous [frame][pixel].  defocus.size() == n_frames.
    Status psf_stack(const Coeffs& coeffs, const std::vector<double>& defocus, double* out);

    const PupilBasis& basis() const { return *basis_; }

private:
    Status run_frame(const Coeffs& coeffs, double defocus, double* out);

    std::shared_ptr<const PupilBasis> basis_;
    Fft2d fft_;
    bool prepared_ = false;
};

}  // namespace pd
