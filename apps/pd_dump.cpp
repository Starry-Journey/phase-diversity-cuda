// Dumps a PSF stack so the independent numpy reference can verify the C++
// forward model (correctness gate: normalised PSF relative L2 <= 1e-7).

#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "cli.hpp"
#include "pd/forward.hpp"
#include "pd/io.hpp"
#include "pd/pupil.hpp"
#include "pd/zernike.hpp"

using namespace pd;

static void usage() {
    std::printf(
        "pd_dump --out DIR [--img-size N] [--oversample N] [--pupil-radius R]\n"
        "         [--obscuration O] [--defocus LIST] [--coeffs N4=..,N7=..]\n"
        "Writes dump.cfg + psf.f64 (n_frames x img_size^2, float64 little endian).\n");
}

int main(int argc, char** argv) {
    pdcli::Args args;
    const Status parsed = args.parse(
        argc, argv, {"help"},
        {"out", "img-size", "oversample", "pupil-radius", "obscuration", "defocus", "coeffs"});
    if (args.flag("help")) {
        usage();
        return 0;
    }
    if (!args.ok()) {
        std::fprintf(stderr, "pd_dump: %s\n", args.error_text().c_str());
        return 2;
    }

    OpticalParams optics;
    optics.img_size = static_cast<int>(args.integer("img-size", 64));
    optics.oversample = static_cast<int>(args.integer("oversample", 2));
    optics.pupil_radius = args.num("pupil-radius", 0.45);
    optics.obscuration = args.num("obscuration", 0.0);

    std::vector<double> defocus;
    Status st = parse_double_list(args.str("defocus", "-1,0,1"), defocus);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_dump: defocus: %s\n", st.to_string().c_str());
        return 2;
    }

    Coeffs coeffs{};
    st = parse_coeffs(args.str("coeffs", ""), coeffs);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_dump: coeffs: %s\n", st.to_string().c_str());
        return 2;
    }

    std::shared_ptr<const PupilBasis> basis;
    st = PupilBasis::build(optics, basis);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_dump: %s\n", st.to_string().c_str());
        return 2;
    }

    ForwardKernel kernel(basis);
    st = kernel.prepare();
    if (!st.ok()) {
        std::fprintf(stderr, "pd_dump: %s\n", st.to_string().c_str());
        return 2;
    }

    const std::size_t img_total = static_cast<std::size_t>(optics.img_total());
    std::vector<double> psf(defocus.size() * img_total, 0.0);
    st = kernel.psf_stack(coeffs, defocus, psf.data());
    if (!st.ok()) {
        std::fprintf(stderr, "pd_dump: %s\n", st.to_string().c_str());
        return 1;
    }

    const std::string out_dir = args.str("out", "");
    if (out_dir.empty()) {
        std::fprintf(stderr, "pd_dump: --out is required\n");
        return 2;
    }

    std::error_code dir_ec;
    std::filesystem::create_directories(out_dir, dir_ec);
    if (dir_ec) {
        std::fprintf(stderr, "pd_dump: cannot create %s: %s\n", out_dir.c_str(),
                     dir_ec.message().c_str());
        return 1;
    }

    st = write_f64(out_dir + "/psf.f64", psf);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_dump: %s\n", st.to_string().c_str());
        return 1;
    }

    std::string cfg;
    char buf[512];
    cfg += "format_version = 1\n";
    std::snprintf(buf, sizeof(buf), "img_size = %d\n", optics.img_size);
    cfg += buf;
    std::snprintf(buf, sizeof(buf), "oversample = %d\n", optics.oversample);
    cfg += buf;
    std::snprintf(buf, sizeof(buf), "pupil_radius = %.17g\n", optics.pupil_radius);
    cfg += buf;
    std::snprintf(buf, sizeof(buf), "obscuration = %.17g\n", optics.obscuration);
    cfg += buf;
    std::snprintf(buf, sizeof(buf), "n_frames = %zu\n", defocus.size());
    cfg += buf;
    std::string defocus_text;
    for (std::size_t i = 0; i < defocus.size(); ++i) {
        if (i) defocus_text += ",";
        std::snprintf(buf, sizeof(buf), "%.17g", defocus[i]);
        defocus_text += buf;
    }
    cfg += "defocus = " + defocus_text + "\n";
    cfg += "coeffs = " + coeffs_to_string(coeffs) + "\n";
    cfg += "psf = psf.f64\n";

    st = write_u8(out_dir + "/dump.cfg",
                  std::vector<unsigned char>(cfg.begin(), cfg.end()));
    if (!st.ok()) {
        std::fprintf(stderr, "pd_dump: %s\n", st.to_string().c_str());
        return 1;
    }

    std::printf("pd_dump: wrote %s (%zu frames, %d x %d)\n", out_dir.c_str(), defocus.size(),
                optics.img_size, optics.img_size);
    return 0;
}
