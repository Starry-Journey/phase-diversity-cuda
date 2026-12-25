// CPU baseline harness: batch evaluation throughput over (threads x batch) plus
// an optional end-to-end solve.  Emits JSON consumed by tools/make_report.py.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <sys/resource.h>

#include "cli.hpp"
#include "pd/build_info.hpp"
#include "pd/evaluator.hpp"
#include "pd/io.hpp"
#include "pd/problem.hpp"
#include "pd/rng.hpp"
#include "pd/solver.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

using namespace pd;

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t idx = static_cast<std::size_t>(std::ceil(q * static_cast<double>(v.size())));
    return v[std::min(idx, v.size()) - 1];
}

std::string json_double(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string cpu_model() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.compare(0, 10, "model name") == 0) {
            const std::size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string v = line.substr(colon + 1);
                while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
                return v;
            }
        }
    }
    return "unknown";
}

long peak_rss_kb() {
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
    return usage.ru_maxrss;
}

void usage() {
    std::printf(
        "pd_bench --problem DIR [--out bench.json] [--threads-list 1,2,4,16]\n"
        "         [--batch-list 1,8,32,64,256] [--repeats 5] [--warmup 2]\n"
        "         [--solve 1] [--solve-repeats 3] [--seed S]\n");
}

}  // namespace

int main(int argc, char** argv) {
    pdcli::Args args;
    const Status parsed = args.parse(
        argc, argv, {"help"},
        {"problem", "out", "threads-list", "batch-list", "repeats", "warmup", "solve",
         "solve-repeats", "seed"});
    if (args.flag("help")) {
        usage();
        return 0;
    }
    if (!args.ok()) {
        std::fprintf(stderr, "pd_bench: %s\n", args.error_text().c_str());
        return 2;
    }

    const std::string problem_dir = args.str("problem", "");
    if (problem_dir.empty()) {
        std::fprintf(stderr, "pd_bench: --problem is required\n");
        return 2;
    }

    std::vector<int> thread_list;
    std::vector<int> batch_list;
    Status st = parse_int_list(args.str("threads-list", "1,2,4,16"), thread_list);
    if (st.ok()) st = parse_int_list(args.str("batch-list", "1,8,32,64,256"), batch_list);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_bench: %s\n", st.to_string().c_str());
        return 2;
    }
    const int repeats = static_cast<int>(args.integer("repeats", 5));
    const int warmup = static_cast<int>(args.integer("warmup", 2));
    const bool do_solve = args.integer("solve", 1) != 0;
    const int solve_repeats = static_cast<int>(args.integer("solve-repeats", 3));
    const uint64_t seed = static_cast<uint64_t>(args.integer("seed", 20261225));

    ObservationBundle bundle;
    ManifestData manifest;
    st = load_problem_dir(problem_dir, bundle, manifest, true);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_bench: %s\n", st.to_string().c_str());
        return 1;
    }

    ProblemSpec spec = ProblemSpec::defaults();
    spec.optics = manifest.optics;
    spec.defocus.clear();
    PreparedProblem problem;
    st = prepare_problem(spec, bundle, problem);
    if (!st.ok()) {
        std::fprintf(stderr, "pd_bench: %s\n", st.to_string().c_str());
        return 1;
    }

    // Fixed candidate pool inside the start box, so every batch size evaluates
    // the same kind of work.
    const int pool_size = 256;
    Rng rng(seed);
    CandidateBatch pool;
    pool.resize(pool_size);
    for (int i = 0; i < pool_size; ++i) {
        Coeffs c{};
        c.fill(0.0);
        for (int k = 0; k < kNumStateTerms; ++k) {
            c[k] = spec.start_lo[k] + rng.uniform() * (spec.start_hi[k] - spec.start_lo[k]);
        }
        pool.set(i, c);
    }

    std::string batch_json;
    std::string solve_json;
    double prepare_seconds_max = 0.0;

    for (int threads : thread_list) {
        CpuBatchEvaluator evaluator(threads);
        const Clock::time_point t_prepare = Clock::now();
        st = evaluator.prepare(problem);
        if (!st.ok()) {
            std::fprintf(stderr, "pd_bench: %s\n", st.to_string().c_str());
            return 1;
        }
        const double prepare_seconds = seconds_since(t_prepare);
        prepare_seconds_max = std::max(prepare_seconds_max, prepare_seconds);

        // Cold start: the very first evaluation of this process/plan set.
        double cold_seconds = 0.0;
        {
            CandidateBatch one;
            one.resize(1);
            one.set(0, pool.coeffs_at(0));
            CostBatch cb;
            const Clock::time_point t0 = Clock::now();
            st = evaluator.evaluate(problem, one, cb, false);
            cold_seconds = seconds_since(t0);
            if (!st.ok()) {
                std::fprintf(stderr, "pd_bench: %s\n", st.to_string().c_str());
                return 1;
            }
        }

        for (int b = 0; b < warmup; ++b) {
            CandidateBatch batch;
            batch.resize(32);
            for (int i = 0; i < 32; ++i) batch.set(i, pool.coeffs_at(i));
            CostBatch cb;
            evaluator.evaluate(problem, batch, cb, false);
        }

        for (int batch_size : batch_list) {
            if (batch_size < 1 || batch_size > pool_size) {
                std::fprintf(stderr, "pd_bench: batch size %d out of range\n", batch_size);
                return 2;
            }
            CandidateBatch batch;
            batch.resize(batch_size);
            for (int i = 0; i < batch_size; ++i) batch.set(i, pool.coeffs_at(i));

            std::vector<double> times;
            CostBatch cb;
            for (int r = 0; r < repeats; ++r) {
                const Clock::time_point t0 = Clock::now();
                st = evaluator.evaluate(problem, batch, cb, false);
                const double dt = seconds_since(t0);
                if (!st.ok()) {
                    std::fprintf(stderr, "pd_bench: %s\n", st.to_string().c_str());
                    return 1;
                }
                times.push_back(dt);
            }
            const double med = percentile(times, 0.5);
            const double p95 = percentile(times, 0.95);
            const double mn = *std::min_element(times.begin(), times.end());
            const double mx = *std::max_element(times.begin(), times.end());

            if (!batch_json.empty()) batch_json += ",\n";
            batch_json += "    {\"threads\": " + std::to_string(threads) +
                          ", \"batch\": " + std::to_string(batch_size) +
                          ", \"repeats\": " + std::to_string(repeats) +
                          ", \"warmup\": " + std::to_string(warmup) +
                          ", \"median_s\": " + json_double(med) +
                          ", \"p95_s\": " + json_double(p95) +
                          ", \"min_s\": " + json_double(mn) +
                          ", \"max_s\": " + json_double(mx) +
                          ", \"throughput_cand_per_s\": " +
                          json_double(med > 0.0 ? static_cast<double>(batch_size) / med : 0.0) +
                          ", \"cold_first_eval_s\": " + json_double(cold_seconds) +
                          ", \"prepare_s\": " + json_double(prepare_seconds) + "}";

            std::printf("threads=%2d batch=%4d median=%.4fs p95=%.4fs throughput=%.1f cand/s\n",
                        threads, batch_size, med, p95,
                        med > 0.0 ? static_cast<double>(batch_size) / med : 0.0);
        }

        if (do_solve) {
            SolveOptions options;
            options.threads = threads;
            options.seed = seed;
            std::vector<double> times;
            SolveResult last;
            for (int r = 0; r < solve_repeats; ++r) {
                SolveResult result;
                const Clock::time_point t0 = Clock::now();
                const Status solve_status = solve(problem, options, result);
                times.push_back(seconds_since(t0));
                last = result;
                if (!solve_status.ok()) {
                    std::fprintf(stderr, "pd_bench: solve: %s\n", solve_status.to_string().c_str());
                    break;
                }
            }
            if (!solve_json.empty()) solve_json += ",\n";
            solve_json += "    {\"threads\": " + std::to_string(threads) +
                          ", \"repeats\": " + std::to_string(solve_repeats) +
                          ", \"median_s\": " + json_double(percentile(times, 0.5)) +
                          ", \"p95_s\": " + json_double(percentile(times, 0.95)) +
                          ", \"nfev\": " + std::to_string(last.nfev) +
                          ", \"outcome\": \"" + std::string(to_string(last.outcome)) + "\"" +
                          ", \"wavefront_rms\": " + json_double(last.wavefront_rms) +
                          ", \"screen_s\": " + json_double(last.screen_seconds) +
                          ", \"refine_s\": " + json_double(last.refine_seconds) + "}";
            std::printf("threads=%2d solve median=%.3fs nfev=%lld outcome=%s wfe=%.6f\n", threads,
                        percentile(times, 0.5), last.nfev, to_string(last.outcome),
                        last.wavefront_rms);
        }
    }

    int max_threads = 1;
#if defined(_OPENMP)
    max_threads = omp_get_max_threads();
#endif

    std::string json;
    json += "{\n";
    json += "  \"schema\": \"pd.bench/1\",\n";
    json += "  \"environment\": {\"cpu_model\": \"" + cpu_model() + "\"" +
            ", \"omp_max_threads\": " + std::to_string(max_threads) +
            ", \"compiler\": \"" + std::string(compiler()) + "\"" +
            ", \"fft_backend\": \"" + std::string(fft_backend()) + "\"" +
            ", \"version\": \"" + std::string(version()) + "\"},\n";
    json += "  \"problem\": {\"dataset\": \"" + manifest.dataset + "\"" +
            ", \"problem_id\": \"" + manifest.problem_id + "\"" +
            ", \"img_size\": " + std::to_string(manifest.optics.img_size) +
            ", \"fft_size\": " + std::to_string(manifest.optics.fft_size()) +
            ", \"n_frames\": " + std::to_string(problem.n_frames()) + "},\n";
    json += "  \"batch_matrix\": [\n" + batch_json + "\n  ],\n";
    json += "  \"solve\": [\n" + solve_json + "\n  ],\n";
    json += "  \"peak_rss_kb\": " + std::to_string(peak_rss_kb()) + "\n";
    json += "}\n";

    const std::string out_path = args.str("out", "bench.json");
    st = write_u8(out_path, std::vector<unsigned char>(json.begin(), json.end()));
    if (!st.ok()) {
        std::fprintf(stderr, "pd_bench: %s\n", st.to_string().c_str());
        return 1;
    }
    std::printf("pd_bench: wrote %s (peak RSS %ld kB, prepare <= %.3fs)\n", out_path.c_str(),
                peak_rss_kb(), prepare_seconds_max);
    return 0;
}
