// Generates the fixed synthetic datasets (ideal / detector / stress / legacy45).
// Deterministic: in-repo RNG, exact Poisson, manifest with per-frame hashes.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "cli.hpp"
#include "pd/forward.hpp"
#include "pd/io.hpp"
#include "pd/pupil.hpp"
#include "pd/rng.hpp"
#include "pd/zernike.hpp"

using namespace pd;

namespace {

struct Preset {
    const char* name;
    double flux;
    double background;
    double read_noise;
    bool saturation_auto;
    double saturation_factor;
    double bad_fraction;
    int drop_frame;
    double defocus_perturb;
    const char* truth;
};

const Preset kPresets[] = {
    {"ideal", 1.0e7, 0.0, 0.0, false, 0.0, 0.0, -1, 0.0, "random"},
    {"detector", 1.0e6, 200.0, 5.0, true, 0.8, 0.005, -1, 0.0, "random"},
    {"stress", 2.0e4, 500.0, 15.0, true, 0.5, 0.03, 1, 0.03, "random"},
    {"legacy45", 1.0e7, 0.0, 0.0, false, 0.0, 0.0, -1, 0.0, "legacy45"},
};

// Per-term truth amplitude (waves); must stay inside the default start box.
const double kTruthAmplitude[kNumStateTerms] = {0.6,  0.25, 0.25, 0.25, 0.25, 0.15,
                                                0.15, 0.2,  0.1,  0.1,  0.1,  0.1};

void usage() {
    std::printf(
        "pd_sim --out DIR --dataset NAME [--preset ideal|detector|stress|legacy45]\n"
        "        [--problems N] [--seed S] [--img-size N] [--oversample N]\n"
        "        [--pupil-radius R] [--obscuration O] [--defocus LIST] [--truth random|legacy45]\n"
        "        [--flux F] [--background B] [--read-noise R] [--saturation V|auto]\n"
        "        [--saturation-factor F] [--bad-fraction F] [--drop-frame K]\n"
        "        [--defocus-perturb P]\n");
}

Coeffs random_truth(Rng& rng) {
    Coeffs c{};
    c.fill(0.0);
    for (int k = 0; k < kNumStateTerms; ++k) {
        c[k] = kTruthAmplitude[k] * (2.0 * rng.uniform() - 1.0);
    }
    return c;
}

}  // namespace

int main(int argc, char** argv) {
    pdcli::Args args;
    const Status parsed = args.parse(
        argc, argv, {"help", "verbose"},
        {"out", "dataset", "preset", "problems", "seed", "img-size", "oversample",
         "pupil-radius", "obscuration", "defocus", "truth", "flux", "background", "read-noise",
         "saturation", "saturation-factor", "bad-fraction", "drop-frame", "defocus-perturb"});
    if (args.flag("help")) {
        usage();
        return 0;
    }
    if (!args.ok()) {
        std::fprintf(stderr, "pd_sim: %s\n", args.error_text().c_str());
        return 2;
    }

    const std::string out_dir = args.str("out", "");
    const std::string dataset = args.str("dataset", "dataset");
    if (out_dir.empty()) {
        std::fprintf(stderr, "pd_sim: --out is required\n");
        return 2;
    }
    std::error_code dir_ec;
    std::filesystem::create_directories(out_dir, dir_ec);
    if (dir_ec) {
        std::fprintf(stderr, "pd_sim: cannot create %s: %s\n", out_dir.c_str(),
                     dir_ec.message().c_str());
        return 1;
    }

    const std::string preset_name = args.str("preset", "detector");
    const Preset* preset = nullptr;
    for (const Preset& p : kPresets) {
        if (preset_name == p.name) preset = &p;
    }
    if (!preset) {
        std::fprintf(stderr, "pd_sim: unknown preset '%s'\n", preset_name.c_str());
        return 2;
    }

    OpticalParams optics;
    optics.img_size = static_cast<int>(args.integer("img-size", 256));
    optics.oversample = static_cast<int>(args.integer("oversample", 2));
    optics.pupil_radius = args.num("pupil-radius", 0.45);
    optics.obscuration = args.num("obscuration", 0.0);

    std::vector<double> defocus;
    Status st = parse_double_list(args.str("defocus", "-2,-1,0,1,2"), defocus);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_sim: defocus: %s\n", st.to_string().c_str());
        return 2;
    }
    const int drop_frame = static_cast<int>(args.integer("drop-frame", preset->drop_frame));
    if (drop_frame >= 0) {
        if (drop_frame >= static_cast<int>(defocus.size())) {
            std::fprintf(stderr, "pd_sim: --drop-frame %d is out of range\n", drop_frame);
            return 2;
        }
        defocus.erase(defocus.begin() + drop_frame);
    }
    if (defocus.size() < static_cast<std::size_t>(kMinFrames) ||
        defocus.size() > static_cast<std::size_t>(kMaxFrames)) {
        std::fprintf(stderr, "pd_sim: frame count must be 2..16\n");
        return 2;
    }

    const std::string truth_mode = args.str("truth", preset->truth);
    if (truth_mode != "random" && truth_mode != "legacy45") {
        std::fprintf(stderr, "pd_sim: --truth must be random or legacy45\n");
        return 2;
    }

    const uint64_t seed = static_cast<uint64_t>(args.integer("seed", 20261225));
    const int problems = static_cast<int>(args.integer("problems", 1));
    if (problems < 1) {
        std::fprintf(stderr, "pd_sim: --problems must be >= 1\n");
        return 2;
    }

    const double flux = args.num("flux", preset->flux);
    const double background = args.num("background", preset->background);
    const double read_noise = args.num("read-noise", preset->read_noise);
    const double bad_fraction = args.num("bad-fraction", preset->bad_fraction);
    const double perturb = args.num("defocus-perturb", preset->defocus_perturb);
    const std::string saturation_arg = args.str("saturation", preset->saturation_auto ? "auto" : "0");
    const bool saturation_auto = (saturation_arg == "auto");
    const double saturation_value = saturation_auto ? 0.0 : args.num("saturation", 0.0);
    const double saturation_factor = args.num("saturation-factor", preset->saturation_factor);
    if (!(flux > 0.0) || !(bad_fraction >= 0.0) || bad_fraction >= 1.0) {
        std::fprintf(stderr, "pd_sim: flux must be positive and bad-fraction in [0, 1)\n");
        return 2;
    }

    std::shared_ptr<const PupilBasis> basis;
    st = PupilBasis::build(optics, basis);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_sim: %s\n", st.to_string().c_str());
        return 2;
    }
    ForwardKernel kernel(basis);
    st = kernel.prepare();
    if (!st.ok()) {
        std::fprintf(stderr, "pd_sim: %s\n", st.to_string().c_str());
        return 2;
    }

    const std::size_t img_total = static_cast<std::size_t>(optics.img_total());
    const int n_frames = static_cast<int>(defocus.size());

    for (int p = 0; p < problems; ++p) {
        Rng rng(seed + 1000003ULL * static_cast<uint64_t>(p));
        const Coeffs truth = (truth_mode == "legacy45") ? legacy45_truth() : random_truth(rng);

        std::vector<double> defocus_true = defocus;
        if (perturb != 0.0) {
            for (int f = 0; f < n_frames; ++f) {
                defocus_true[static_cast<std::size_t>(f)] += ((f % 2 == 0) ? perturb : -perturb);
            }
        }

        std::vector<double> psf(static_cast<std::size_t>(n_frames) * img_total, 0.0);
        st = kernel.psf_stack(truth, defocus_true, psf.data());
        if (!st.ok()) {
            std::fprintf(stderr, "pd_sim: %s\n", st.to_string().c_str());
            return 1;
        }

        double peak = 0.0;
        for (int f = 0; f < n_frames; ++f) {
            for (std::size_t i = 0; i < img_total; ++i) {
                const double expected =
                    flux * psf[static_cast<std::size_t>(f) * img_total + i] + background;
                peak = std::max(peak, expected);
            }
        }
        const double saturation =
            saturation_auto ? saturation_factor * peak : saturation_value;

        std::vector<std::vector<double>> frames(static_cast<std::size_t>(n_frames));
        std::vector<double> variance(img_total, 1.0);
        std::vector<unsigned char> mask(img_total, 1);

        for (int f = 0; f < n_frames; ++f) {
            frames[static_cast<std::size_t>(f)].assign(img_total, 0.0);
            for (std::size_t i = 0; i < img_total; ++i) {
                const double expected =
                    flux * psf[static_cast<std::size_t>(f) * img_total + i] + background;
                double value = rng.poisson(expected);
                if (read_noise > 0.0) value += read_noise * rng.normal();
                if (saturation > 0.0 && value > saturation) {
                    value = saturation;
                    mask[i] = 0;  // saturated pixels carry no information
                }
                frames[static_cast<std::size_t>(f)][i] = value;
                variance[i] = std::max(expected + read_noise * read_noise, 1e-12);
            }
        }

        const int bad_count = static_cast<int>(std::lround(bad_fraction * static_cast<double>(img_total)));
        for (int b = 0; b < bad_count; ++b) {
            const std::size_t i = static_cast<std::size_t>(rng.next_u64() % img_total);
            mask[i] = 0;
            variance[i] = 1.0;
            for (int f = 0; f < n_frames; ++f) {
                frames[static_cast<std::size_t>(f)][i] = (saturation > 0.0) ? saturation : 0.0;
            }
        }

        ManifestData manifest;
        manifest.dataset = dataset;
        manifest.problem_id = std::to_string(p);
        manifest.seed = seed + 1000003ULL * static_cast<uint64_t>(p);
        manifest.optics = optics;
        manifest.defocus = defocus;
        manifest.defocus_true = defocus_true;
        manifest.truth = truth;
        manifest.flux = flux;
        manifest.background = background;
        manifest.read_noise = read_noise;
        manifest.saturation = saturation;
        manifest.exposure = 1.0;
        manifest.bad_pixels = bad_count;

        char dir_name[64];
        std::snprintf(dir_name, sizeof(dir_name), "problem_%03d", p);
        const std::string dir = out_dir + "/" + dir_name;
        std::filesystem::create_directories(dir, dir_ec);
        if (dir_ec) {
            std::fprintf(stderr, "pd_sim: cannot create %s: %s\n", dir.c_str(),
                         dir_ec.message().c_str());
            return 1;
        }
        st = save_problem_dir(dir, manifest, frames, mask, variance);
        if (!st.ok()) {
            std::fprintf(stderr, "pd_sim: %s\n", st.to_string().c_str());
            return 1;
        }

        std::printf("pd_sim: %s (%d frames, peak %.1f, saturation %.1f, bad %d)\n",
                    dir.c_str(), n_frames, peak, saturation, bad_count);
    }

    std::string index;
    char buf[512];
    index += "# pd dataset index\n";
    index += "format_version = 1\n";
    index += "dataset = " + dataset + "\n";
    index += "preset = " + preset_name + "\n";
    std::snprintf(buf, sizeof(buf), "problems = %d\n", problems);
    index += buf;
    std::snprintf(buf, sizeof(buf), "seed = %llu\n", static_cast<unsigned long long>(seed));
    index += buf;
    std::snprintf(buf, sizeof(buf), "img_size = %d\n", optics.img_size);
    index += buf;
    std::snprintf(buf, sizeof(buf), "oversample = %d\n", optics.oversample);
    index += buf;
    std::snprintf(buf, sizeof(buf), "n_frames = %d\n", n_frames);
    index += buf;
    for (int p = 0; p < problems; ++p) {
        std::snprintf(buf, sizeof(buf), "problem_%03d = problem_%03d\n", p, p);
        index += buf;
    }
    st = write_u8(out_dir + "/dataset.cfg",
                  std::vector<unsigned char>(index.begin(), index.end()));
    if (!st.ok()) {
        std::fprintf(stderr, "pd_sim: %s\n", st.to_string().c_str());
        return 1;
    }
    return 0;
}
