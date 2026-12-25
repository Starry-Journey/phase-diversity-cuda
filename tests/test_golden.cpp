#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "pd/forward.hpp"
#include "pd/io.hpp"
#include "pd/pupil.hpp"
#include "pd/zernike.hpp"
#include "test_framework.hpp"

using namespace pd;

namespace {

// Golden vectors are produced by the independent numpy reference
// (python/tools/gen_golden.py), never by this code base.
Status load_golden(const std::string& dir, OpticalParams& optics, std::vector<double>& defocus,
                   Coeffs& coeffs, std::vector<double>& psf) {
    std::vector<std::pair<std::string, std::string>> kv;
    PD_RETURN_IF_ERROR(KeyValueFile::load(dir + "/psf_64x3_f64.cfg", kv));
    std::map<std::string, std::string> map;
    for (const auto& entry : kv) map[entry.first] = entry.second;

    if (!map.count("img_size") || !map.count("oversample") || !map.count("defocus") ||
        !map.count("coeffs")) {
        return Status(ErrorCode::kIoError, "golden cfg is missing required keys");
    }
    optics.img_size = std::atoi(map["img_size"].c_str());
    optics.oversample = std::atoi(map["oversample"].c_str());
    optics.pupil_radius = map.count("pupil_radius") ? std::atof(map["pupil_radius"].c_str()) : 0.45;
    optics.obscuration = map.count("obscuration") ? std::atof(map["obscuration"].c_str()) : 0.0;
    PD_RETURN_IF_ERROR(parse_double_list(map["defocus"], defocus));
    PD_RETURN_IF_ERROR(parse_coeffs(map["coeffs"], coeffs));

    const std::size_t count = defocus.size() * static_cast<std::size_t>(optics.img_total());
    return read_f64(dir + "/" + map["psf"], count, psf);
}

}  // namespace

PD_TEST(golden_psf_matches_the_independent_reference) {
    const std::string dir = std::string(PD_FIXTURE_DIR) + "/golden";
    OpticalParams optics;
    std::vector<double> defocus;
    Coeffs coeffs{};
    std::vector<double> golden;
    const Status st = load_golden(dir, optics, defocus, coeffs, golden);
    if (!st.ok()) {
        ::pdtest::report_failure(__FILE__, __LINE__,
                                 "golden fixture unavailable (" + st.to_string() +
                                     "); regenerate with python/tools/gen_golden.py");
        return;
    }

    std::shared_ptr<const PupilBasis> basis;
    PD_CHECK_CODE(PupilBasis::build(optics, basis), ErrorCode::kOk);
    ForwardKernel kernel(basis);
    PD_CHECK_CODE(kernel.prepare(), ErrorCode::kOk);

    const std::size_t img_total = static_cast<std::size_t>(optics.img_total());
    std::vector<double> mine(defocus.size() * img_total, 0.0);
    PD_CHECK_CODE(kernel.psf_stack(coeffs, defocus, mine.data()), ErrorCode::kOk);

    double worst = 0.0;
    for (std::size_t f = 0; f < defocus.size(); ++f) {
        double num = 0.0;
        double den = 0.0;
        for (std::size_t i = 0; i < img_total; ++i) {
            const double d = mine[f * img_total + i] - golden[f * img_total + i];
            num += d * d;
            den += golden[f * img_total + i] * golden[f * img_total + i];
        }
        worst = std::max(worst, std::sqrt(num / den));
    }
    std::printf("    golden relative L2 (worst frame) = %.3e\n", worst);
    PD_CHECK(worst <= 1e-7);
}
