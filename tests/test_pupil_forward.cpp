#include <cmath>
#include <complex>
#include <memory>
#include <vector>

#include "pd/forward.hpp"
#include "pd/pupil.hpp"
#include "pd/zernike.hpp"
#include "test_framework.hpp"

using namespace pd;

namespace {
constexpr double kPi = 3.14159265358979323846;
}

PD_TEST(optics_validation_rejects_bad_parameters) {
    OpticalParams ok;
    PD_CHECK_CODE(validate_optics(ok), ErrorCode::kOk);

    OpticalParams bad = ok;
    bad.img_size = 0;
    PD_CHECK_CODE(validate_optics(bad), ErrorCode::kInvalidDimension);

    bad = ok;
    bad.oversample = 3;
    bad.img_size = 100;  // fft 300 is not a power of two
    PD_CHECK_CODE(validate_optics(bad), ErrorCode::kInvalidDimension);

    bad = ok;
    bad.pupil_radius = 1.5;
    PD_CHECK_CODE(validate_optics(bad), ErrorCode::kInvalidArgument);

    bad = ok;
    bad.pupil_radius = 0.0;
    PD_CHECK_CODE(validate_optics(bad), ErrorCode::kInvalidArgument);

    bad = ok;
    bad.obscuration = 1.0;
    PD_CHECK_CODE(validate_optics(bad), ErrorCode::kInvalidArgument);

    bad = ok;
    bad.img_size = 16384;  // fft 32768 exceeds the frozen limit
    PD_CHECK_CODE(validate_optics(bad), ErrorCode::kInvalidDimension);
}

PD_TEST(pupil_grid_geometry) {
    OpticalParams optics;
    optics.img_size = 32;
    optics.oversample = 2;
    optics.pupil_radius = 0.5;

    PupilGrid grid;
    PD_CHECK_CODE(make_pupil_grid(optics, grid), ErrorCode::kOk);
    PD_CHECK(grid.size == 64);
    PD_CHECK(grid.total() == 4096);

    // pi * (0.5 * 31.5)^2 ~= 779 samples
    PD_CHECK(grid.samples() > 700);
    PD_CHECK(grid.samples() < 860);
    for (int i = 0; i < grid.total(); ++i) {
        if (grid.mask[i]) {
            PD_CHECK(grid.rho[i] <= 1.0 + 1e-12);
        } else {
            PD_CHECK(grid.rho[i] > 1.0);
        }
    }

    OpticalParams obscured = optics;
    obscured.obscuration = 0.5;
    PupilGrid grid2;
    PD_CHECK_CODE(make_pupil_grid(obscured, grid2), ErrorCode::kOk);
    PD_CHECK(grid2.samples() < grid.samples());
    for (int i = 0; i < grid2.total(); ++i) {
        if (grid2.mask[i]) PD_CHECK(grid2.rho[i] >= 0.5 - 1e-12);
    }
}

PD_TEST(psf_is_normalised_non_negative_and_peaks_at_the_shifted_origin) {
    OpticalParams optics;
    optics.img_size = 32;
    optics.oversample = 2;
    std::shared_ptr<const PupilBasis> basis;
    PD_CHECK_CODE(PupilBasis::build(optics, basis), ErrorCode::kOk);

    ForwardKernel kernel(basis);
    PD_CHECK_CODE(kernel.prepare(), ErrorCode::kOk);

    Coeffs zero{};
    zero.fill(0.0);
    std::vector<double> psf(static_cast<std::size_t>(optics.img_total()));
    PD_CHECK_CODE(kernel.psf(zero, 0.0, psf.data()), ErrorCode::kOk);

    double sum = 0.0;
    double peak = -1.0;
    int peak_idx = -1;
    for (int i = 0; i < optics.img_total(); ++i) {
        sum += psf[static_cast<std::size_t>(i)];
        PD_CHECK(psf[static_cast<std::size_t>(i)] >= 0.0);
        if (psf[static_cast<std::size_t>(i)] > peak) {
            peak = psf[static_cast<std::size_t>(i)];
            peak_idx = i;
        }
    }
    PD_CHECK_NEAR(sum, 1.0, 1e-12);
    PD_CHECK(peak_idx % optics.img_size == optics.img_size / 2);
    PD_CHECK(peak_idx / optics.img_size == optics.img_size / 2);
}

PD_TEST(psf_matches_a_direct_dft) {
    // Independent brute-force check of the whole chain: grid, phase, FFT,
    // fftshift, block downsample and normalisation.
    OpticalParams optics;
    optics.img_size = 8;
    optics.oversample = 2;  // fft 16
    optics.pupil_radius = 0.45;

    std::shared_ptr<const PupilBasis> basis;
    PD_CHECK_CODE(PupilBasis::build(optics, basis), ErrorCode::kOk);
    ForwardKernel kernel(basis);
    PD_CHECK_CODE(kernel.prepare(), ErrorCode::kOk);

    Coeffs c{};
    c.fill(0.0);
    c[state_index(4)] = 0.30;
    c[state_index(7)] = -0.15;
    const double defocus = 0.7;

    std::vector<double> psf(static_cast<std::size_t>(optics.img_total()));
    PD_CHECK_CODE(kernel.psf(c, defocus, psf.data()), ErrorCode::kOk);

    const int n = optics.fft_size();
    const int img = optics.img_size;
    const int os = optics.oversample;
    const double scale = 2.0 / static_cast<double>(n - 1);

    std::vector<std::complex<double>> field(static_cast<std::size_t>(n) * n,
                                            std::complex<double>(0.0, 0.0));
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            const double nx = -1.0 + x * scale;
            const double ny = -1.0 + y * scale;
            const double r = std::sqrt(nx * nx + ny * ny);
            if (!(r <= optics.pupil_radius)) continue;
            const double rho = r / optics.pupil_radius;
            const double theta = std::atan2(ny, nx);
            double phase = 0.0;
            for (int k = 0; k < kNumStateTerms; ++k) {
                const NollTerm t = noll_to_nm(kFirstStateNoll + k);
                phase += c[static_cast<std::size_t>(k)] * zernike_value(t.n, t.m, rho, theta);
            }
            phase += defocus * zernike_value(2, 0, rho, theta);
            const double ang = 2.0 * kPi * phase;
            field[static_cast<std::size_t>(y) * n + x] =
                std::complex<double>(std::cos(ang), std::sin(ang));
        }
    }

    std::vector<double> ref(static_cast<std::size_t>(img) * img, 0.0);
    for (int oy = 0; oy < img; ++oy) {
        for (int ox = 0; ox < img; ++ox) {
            double s = 0.0;
            for (int dy = 0; dy < os; ++dy) {
                for (int dx = 0; dx < os; ++dx) {
                    const int y = oy * os + dy;
                    const int x = ox * os + dx;
                    const int sy = (y + n / 2) % n;
                    const int sx = (x + n / 2) % n;
                    std::complex<double> acc(0.0, 0.0);
                    for (int yy = 0; yy < n; ++yy) {
                        for (int xx = 0; xx < n; ++xx) {
                            const double ang = -2.0 * kPi *
                                               (static_cast<double>(sy) * yy +
                                                static_cast<double>(sx) * xx) /
                                               static_cast<double>(n);
                            acc += field[static_cast<std::size_t>(yy) * n + xx] *
                                   std::complex<double>(std::cos(ang), std::sin(ang));
                        }
                    }
                    s += std::norm(acc);
                }
            }
            ref[static_cast<std::size_t>(oy) * img + ox] = s;
        }
    }
    double sum = 0.0;
    for (double v : ref) sum += v;
    for (double& v : ref) v /= sum;

    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = psf[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / den);
    std::printf("    relative L2 vs direct DFT = %.3e\n", rel);
    PD_CHECK(rel < 1e-12);
}

PD_TEST(psf_stack_matches_single_frames_and_validates_input) {
    OpticalParams optics;
    optics.img_size = 16;
    optics.oversample = 2;
    std::shared_ptr<const PupilBasis> basis;
    PD_CHECK_CODE(PupilBasis::build(optics, basis), ErrorCode::kOk);
    ForwardKernel kernel(basis);
    PD_CHECK_CODE(kernel.prepare(), ErrorCode::kOk);

    Coeffs c{};
    c.fill(0.0);
    c[state_index(8)] = 0.2;
    const std::vector<double> defocus = {-1.0, 0.0, 1.0};

    std::vector<double> stack(defocus.size() * static_cast<std::size_t>(optics.img_total()));
    PD_CHECK_CODE(kernel.psf_stack(c, defocus, stack.data()), ErrorCode::kOk);

    for (std::size_t f = 0; f < defocus.size(); ++f) {
        std::vector<double> one(static_cast<std::size_t>(optics.img_total()));
        PD_CHECK_CODE(kernel.psf(c, defocus[f], one.data()), ErrorCode::kOk);
        for (std::size_t i = 0; i < one.size(); ++i) {
            PD_CHECK(stack[f * one.size() + i] == one[i]);
        }
    }

    Coeffs bad = c;
    bad[0] = std::nan("");
    std::vector<double> out(static_cast<std::size_t>(optics.img_total()));
    PD_CHECK_CODE(kernel.psf(bad, 0.0, out.data()), ErrorCode::kNonFiniteInput);
    PD_CHECK_CODE(kernel.psf(c, std::nan(""), out.data()), ErrorCode::kNonFiniteInput);
    PD_CHECK_CODE(kernel.psf_stack(c, {}, stack.data()), ErrorCode::kInvalidDimension);

    ForwardKernel unprepared(basis);
    PD_CHECK_CODE(unprepared.psf(c, 0.0, out.data()), ErrorCode::kPlanFailure);
}

PD_TEST(wavefront_rms_is_zero_for_identical_coefficients) {
    OpticalParams optics;
    optics.img_size = 64;
    optics.oversample = 2;
    std::shared_ptr<const PupilBasis> basis;
    PD_CHECK_CODE(PupilBasis::build(optics, basis), ErrorCode::kOk);

    Coeffs a{};
    a.fill(0.0);
    a[state_index(4)] = 0.3;
    a[state_index(9)] = -0.1;

    Coeffs b = a;
    PD_CHECK(wavefront_rms(a, b, *basis) == 0.0);

    b[state_index(4)] = 0.4;  // delta = 0.1 waves on N4 only
    const double rms = wavefront_rms(a, b, *basis);
    std::printf("    RMS for a 0.1 wave N4 error = %.6f waves\n", rms);
    PD_CHECK_NEAR(rms, 0.1, 2e-2);  // orthonormal basis -> RMS ~= |delta c|
}
