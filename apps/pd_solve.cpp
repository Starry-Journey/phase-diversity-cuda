// Solves one problem directory and writes a JSON result (no hand-copied
// numbers: the report generator reads these files).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "cli.hpp"
#include "pd/build_info.hpp"
#include "pd/io.hpp"
#include "pd/problem.hpp"
#include "pd/solver.hpp"
#include "pd/zernike.hpp"

using namespace pd;

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

void usage() {
    std::printf(
        "pd_solve --problem DIR [--out result.json] [--config FILE]\n"
        "         [--threads N] [--starts N] [--screen-rounds R]\n"
        "         [--screen-perturbations K] [--refine N] [--refine-maxeval M]\n"
        "         [--seed S] [--success-threshold W] [--gradient-probe]\n"
        "         [--verify-hashes]\n");
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c;
        }
    }
    return out;
}

std::string json_string(const std::string& s) { return "\"" + json_escape(s) + "\""; }

std::string json_double(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string json_bool(bool v) { return v ? "true" : "false"; }

std::string coeffs_json(const Coeffs& c) {
    std::string out = "{";
    for (int k = 0; k < kNumStateTerms; ++k) {
        if (k) out += ", ";
        out += json_string(noll_label(kFirstStateNoll + k)) + ": " + json_double(c[k]);
    }
    out += "}";
    return out;
}

// A run that never reaches the solver still writes a result file: the quality
// gate requires failed problems to stay in the statistics with their
// diagnostics (docs/02 section 2), never to vanish from the sample.
int write_failure_json(const std::string& out_path, const std::string& problem_dir,
                       const Status& status, const std::string& stop_reason,
                       double prepare_seconds) {
    ManifestData manifest;
    const bool have_manifest = read_manifest(problem_dir + "/manifest.cfg", manifest).ok();

    std::string json;
    json += "{\n";
    json += "  \"schema\": \"pd.solve/1\",\n";
    json += "  \"dataset\": " + json_string(have_manifest ? manifest.dataset : "unknown") + ",\n";
    json += "  \"problem_id\": " + json_string(have_manifest ? manifest.problem_id : "unknown") + ",\n";
    json += "  \"dataset_seed\": " + std::to_string(have_manifest ? manifest.seed : 0) + ",\n";
    json += "  \"version\": " + json_string(version()) + ",\n";
    json += "  \"backend\": \"cpu\",\n";
    json += "  \"compiler\": " + json_string(compiler()) + ",\n";
    json += "  \"fft_backend\": " + json_string(fft_backend()) + ",\n";
    json += "  \"threads\": 0,\n";
    json += "  \"img_size\": " + std::to_string(have_manifest ? manifest.optics.img_size : 0) + ",\n";
    json += "  \"oversample\": " + std::to_string(have_manifest ? manifest.optics.oversample : 0) + ",\n";
    json += "  \"n_frames\": " + std::to_string(have_manifest ? manifest.defocus.size() : 0) + ",\n";
    json += "  \"terms\": [],\n";
    json += "  \"options\": {},\n";
    json += "  \"result\": {\n";
    json += "    \"status\": " + json_string(to_string(status.code())) + ",\n";
    json += "    \"status_message\": " + json_string(status.message()) + ",\n";
    json += "    \"outcome\": \"failed_reported\",\n";
    json += "    \"coeffs\": {},\n";
    json += "    \"truth\": {},\n";
    json += "    \"cost\": null,\n";
    json += "    \"cost_true\": null,\n";
    json += "    \"cost_zero\": null,\n";
    json += "    \"wavefront_rms\": null,\n";
    json += "    \"pseudo_solution\": false,\n";
    json += "    \"underfit_solution\": false,\n";
    json += "    \"zero_baseline\": false,\n";
    json += "    \"boundary_hit\": false,\n";
    json += "    \"gradient_stationary\": false,\n";
    json += "    \"grad_inf\": null,\n";
    json += "    \"grad_ref\": null,\n";
    json += "    \"residual_rms\": null,\n";
    json += "    \"noise_floor_rms\": null,\n";
    json += "    \"stop_reason\": " + json_string(stop_reason) + ",\n";
    json += "    \"nfev\": 0,\n";
    json += "    \"screen_batches\": 0,\n";
    json += "    \"refine_runs\": 0,\n";
    json += "    \"refine_ok\": 0,\n";
    json += "    \"dedup_replaced\": 0,\n";
    json += "    \"start_costs\": []\n";
    json += "  },\n";
    json += "  \"timing\": {\"prepare_s\": " + json_double(prepare_seconds) +
            ", \"solve_s\": 0, \"screen_s\": 0, \"refine_s\": 0}\n";
    json += "}\n";

    std::error_code ec;
    const std::filesystem::path parent = std::filesystem::path(out_path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    const Status written =
        write_u8(out_path, std::vector<unsigned char>(json.begin(), json.end()));
    if (!written.ok()) {
        std::fprintf(stderr, "pd_solve: %s\n", written.to_string().c_str());
    }
    return 1;
}

Status apply_config(const std::string& path, ProblemSpec& spec, SolveOptions& opt) {
    std::vector<std::pair<std::string, std::string>> kv;
    PD_RETURN_IF_ERROR(KeyValueFile::load(path, kv));

    std::map<std::string, std::string> map;
    for (const auto& entry : kv) map[entry.first] = entry.second;

    for (const auto& entry : map) {
        const std::string& key = entry.first;
        const std::string& value = entry.second;

        if (key == "terms") {
            std::vector<int> terms;
            std::string item;
            std::size_t pos = 0;
            while (pos <= value.size()) {
                std::size_t end = value.find(',', pos);
                if (end == std::string::npos) end = value.size();
                item = value.substr(pos, end - pos);
                pos = end + 1;
                if (item.empty()) continue;
                int noll_j = 0;
                PD_RETURN_IF_ERROR(parse_term_label(item, noll_j));
                if (!is_state_noll(noll_j)) {
                    return Status(ErrorCode::kInvalidArgument,
                                  "config terms: " + item + " is outside N4..N15");
                }
                terms.push_back(noll_j);
            }
            spec.terms = terms;
            continue;
        }

        if (key.compare(0, 6, "bound_") == 0 || key.compare(0, 6, "start_") == 0) {
            int noll_j = 0;
            PD_RETURN_IF_ERROR(parse_term_label(key.substr(6), noll_j));
            if (!is_state_noll(noll_j)) {
                return Status(ErrorCode::kInvalidArgument, "config: " + key + " is not a state term");
            }
            char* end = nullptr;
            const double v = std::strtod(value.c_str(), &end);
            if (end == value.c_str() || !(v > 0.0)) {
                return Status(ErrorCode::kInvalidArgument,
                              "config: " + key + " must be a positive half-width");
            }
            const int idx = state_index(noll_j);
            if (key.compare(0, 6, "bound_") == 0) {
                spec.lower[idx] = -v;
                spec.upper[idx] = v;
            } else {
                spec.start_lo[idx] = -v;
                spec.start_hi[idx] = v;
            }
            continue;
        }

        char* end = nullptr;
        const double v = std::strtod(value.c_str(), &end);
        if (end == value.c_str()) {
            return Status(ErrorCode::kInvalidArgument, "config: " + key + " is not a number");
        }
        if (key == "n_starts") {
            opt.n_starts = static_cast<int>(v);
        } else if (key == "screen_rounds") {
            opt.screen_rounds = static_cast<int>(v);
        } else if (key == "screen_perturbations") {
            opt.screen_perturbations = static_cast<int>(v);
        } else if (key == "screen_step0") {
            opt.screen_step0 = v;
        } else if (key == "screen_step_min") {
            opt.screen_step_min = v;
        } else if (key == "n_refine") {
            opt.n_refine = static_cast<int>(v);
        } else if (key == "refine_maxeval") {
            opt.refine_maxeval = static_cast<int>(v);
        } else if (key == "ftol_rel") {
            opt.ftol_rel = v;
        } else if (key == "xtol_abs") {
            opt.xtol_abs = v;
        } else if (key == "seed") {
            opt.seed = static_cast<uint64_t>(v);
        } else if (key == "success_wfe_threshold") {
            opt.success_wfe_threshold = v;
        } else if (key == "threads") {
            opt.threads = static_cast<int>(v);
        } else if (key == "gradient_probe") {
            opt.post_hoc_gradient_probe = (v != 0.0);
        } else {
            return Status(ErrorCode::kInvalidArgument, "config: unknown key '" + key + "'");
        }
    }
    return Status::Ok();
}

}  // namespace

int main(int argc, char** argv) {
    pdcli::Args args;
    const Status parsed = args.parse(
        argc, argv, {"help", "gradient-probe", "verify-hashes"},
        {"problem", "out", "config", "threads", "starts", "screen-rounds",
         "screen-perturbations", "refine", "refine-maxeval", "seed", "success-threshold"});
    if (args.flag("help")) {
        usage();
        return 0;
    }
    if (!args.ok()) {
        std::fprintf(stderr, "pd_solve: %s\n", args.error_text().c_str());
        return 2;
    }

    const std::string problem_dir = args.str("problem", "");
    if (problem_dir.empty()) {
        std::fprintf(stderr, "pd_solve: --problem is required\n");
        return 2;
    }

    const Clock::time_point t_prepare = Clock::now();

    const std::string out_path = args.str("out", "result.json");

    ObservationBundle bundle;
    ManifestData manifest;
    Status st = load_problem_dir(problem_dir, bundle, manifest, args.flag("verify-hashes"));
    if (!st.ok()) {
        std::fprintf(stderr, "pd_solve: %s\n", st.to_string().c_str());
        return write_failure_json(out_path, problem_dir, st, "load_failed",
                                  seconds_since(t_prepare));
    }

    ProblemSpec spec = ProblemSpec::defaults();
    spec.optics = manifest.optics;
    spec.defocus.clear();  // taken from the bundle

    SolveOptions options;
    if (args.has("config")) {
        st = apply_config(args.str("config", ""), spec, options);
        if (!st.ok()) {
            std::fprintf(stderr, "pd_solve: %s\n", st.to_string().c_str());
            return 2;
        }
    }
    options.threads = static_cast<int>(args.integer("threads", options.threads));
    options.n_starts = static_cast<int>(args.integer("starts", options.n_starts));
    options.screen_rounds = static_cast<int>(args.integer("screen-rounds", options.screen_rounds));
    options.screen_perturbations =
        static_cast<int>(args.integer("screen-perturbations", options.screen_perturbations));
    options.n_refine = static_cast<int>(args.integer("refine", options.n_refine));
    options.refine_maxeval = static_cast<int>(args.integer("refine-maxeval", options.refine_maxeval));
    options.seed = static_cast<uint64_t>(args.integer("seed", static_cast<long>(options.seed)));
    options.success_wfe_threshold = args.num("success-threshold", options.success_wfe_threshold);
    if (args.flag("gradient-probe")) options.post_hoc_gradient_probe = true;

    PreparedProblem problem;
    st = prepare_problem(spec, bundle, problem);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_solve: %s\n", st.to_string().c_str());
        return write_failure_json(out_path, problem_dir, st, "prepare_failed",
                                  seconds_since(t_prepare));
    }
    const double prepare_seconds = seconds_since(t_prepare);

    const Clock::time_point t_solve = Clock::now();
    SolveResult result;
    const Status solve_status = solve(problem, options, result);
    const double solve_seconds = seconds_since(t_solve);

    const Clock::time_point t_post = Clock::now();

    std::string json;
    json += "{\n";
    json += "  \"schema\": \"pd.solve/1\",\n";
    json += "  \"dataset\": " + json_string(manifest.dataset) + ",\n";
    json += "  \"problem_id\": " + json_string(manifest.problem_id) + ",\n";
    json += "  \"dataset_seed\": " + std::to_string(manifest.seed) + ",\n";
    json += "  \"version\": " + json_string(version()) + ",\n";
    json += "  \"backend\": \"cpu\",\n";
    json += "  \"compiler\": " + json_string(compiler()) + ",\n";
    json += "  \"fft_backend\": " + json_string(fft_backend()) + ",\n";
    json += "  \"threads\": " + std::to_string(options.threads) + ",\n";
    json += "  \"img_size\": " + std::to_string(manifest.optics.img_size) + ",\n";
    json += "  \"oversample\": " + std::to_string(manifest.optics.oversample) + ",\n";
    json += "  \"n_frames\": " + std::to_string(problem.n_frames()) + ",\n";
    json += "  \"terms\": [";
    {
        const std::vector<int> terms = problem.spec.state_terms();
        for (std::size_t i = 0; i < terms.size(); ++i) {
            if (i) json += ", ";
            json += json_string(noll_label(kFirstStateNoll + terms[i]));
        }
    }
    json += "],\n";
    json += "  \"options\": {";
    json += "\"n_starts\": " + std::to_string(options.n_starts);
    json += ", \"screen_rounds\": " + std::to_string(options.screen_rounds);
    json += ", \"screen_perturbations\": " + std::to_string(options.screen_perturbations);
    json += ", \"screen_step0\": " + json_double(options.screen_step0);
    json += ", \"n_refine\": " + std::to_string(options.n_refine);
    json += ", \"refine_maxeval\": " + std::to_string(options.refine_maxeval);
    json += ", \"seed\": " + std::to_string(options.seed);
    json += ", \"success_wfe_threshold\": " + json_double(options.success_wfe_threshold);
    json += "},\n";
    json += "  \"result\": {\n";
    json += "    \"status\": " + json_string(to_string(solve_status.code())) + ",\n";
    json += "    \"status_message\": " + json_string(solve_status.message()) + ",\n";
    json += "    \"outcome\": " + json_string(to_string(result.outcome)) + ",\n";
    json += "    \"coeffs\": " + coeffs_json(result.coeffs) + ",\n";
    json += "    \"truth\": " + coeffs_json(problem.truth) + ",\n";
    json += "    \"cost\": " + json_double(result.cost) + ",\n";
    json += "    \"cost_true\": " + json_double(result.cost_true) + ",\n";
    json += "    \"cost_zero\": " + json_double(result.cost_zero) + ",\n";
    json += "    \"wavefront_rms\": " + json_double(result.wavefront_rms) + ",\n";
    json += "    \"pseudo_solution\": " + json_bool(result.pseudo_solution) + ",\n";
    json += "    \"underfit_solution\": " + json_bool(result.underfit_solution) + ",\n";
    json += "    \"zero_baseline\": " + json_bool(result.zero_baseline) + ",\n";
    json += "    \"boundary_hit\": " + json_bool(result.boundary_hit) + ",\n";
    json += "    \"gradient_stationary\": " + json_bool(result.gradient_stationary) + ",\n";
    json += "    \"grad_inf\": " + json_double(result.grad_inf) + ",\n";
    json += "    \"grad_ref\": " + json_double(result.grad_ref) + ",\n";
    json += "    \"residual_rms\": " + json_double(result.residual_rms) + ",\n";
    json += "    \"noise_floor_rms\": " + json_double(result.noise_floor_rms) + ",\n";
    json += "    \"stop_reason\": " + json_string(result.stop_reason) + ",\n";
    json += "    \"nfev\": " + std::to_string(result.nfev) + ",\n";
    json += "    \"screen_batches\": " + std::to_string(result.screen_batches) + ",\n";
    json += "    \"refine_runs\": " + std::to_string(result.refine_runs) + ",\n";
    json += "    \"refine_ok\": " + std::to_string(result.refine_ok) + ",\n";
    json += "    \"dedup_replaced\": " + std::to_string(result.dedup_replaced) + ",\n";
    json += "    \"start_costs\": [";
    for (std::size_t i = 0; i < result.start_costs.size(); ++i) {
        if (i) json += ", ";
        json += json_double(result.start_costs[i]);
    }
    json += "]\n";
    json += "  },\n";
    json += "  \"timing\": {\"prepare_s\": " + json_double(prepare_seconds) +
            ", \"solve_s\": " + json_double(solve_seconds) +
            ", \"screen_s\": " + json_double(result.screen_seconds) +
            ", \"refine_s\": " + json_double(result.refine_seconds) + "}\n";
    json += "}\n";

    std::error_code dir_ec;
    const std::filesystem::path parent = std::filesystem::path(out_path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, dir_ec);
    st = write_u8(out_path, std::vector<unsigned char>(json.begin(), json.end()));
    if (!st.ok()) {
        std::fprintf(stderr, "pd_solve: %s\n", st.to_string().c_str());
        return 1;
    }
    const double post_seconds = seconds_since(t_post);

    std::printf("pd_solve: status=%s outcome=%s wfe=%.6f lambda cost=%.6e nfev=%lld "
                "stop=%s (prepare %.3fs, solve %.3fs, post %.3fs)\n",
                to_string(solve_status.code()), to_string(result.outcome), result.wavefront_rms,
                result.cost, result.nfev, result.stop_reason.c_str(), prepare_seconds,
                solve_seconds, post_seconds);
    if (!solve_status.ok()) {
        std::fprintf(stderr, "pd_solve: %s\n", solve_status.to_string().c_str());
        return 1;
    }
    return 0;
}
