#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "pd/io.hpp"
#include "pd/rng.hpp"
#include "pd/zernike.hpp"
#include "test_framework.hpp"

using namespace pd;

namespace {
std::string tmp(const std::string& name) { return std::string(PD_TEST_TMP_DIR) + "/" + name; }
}

PD_TEST(rng_is_deterministic_and_well_distributed) {
    Rng a(42);
    Rng b(42);
    Rng c(43);
    for (int i = 0; i < 100; ++i) {
        const uint64_t x = a.next_u64();
        PD_CHECK(x == b.next_u64());
        if (i == 0) PD_CHECK(x != c.next_u64());
    }

    Rng u(7);
    double sum = 0.0;
    const int n = 100000;
    for (int i = 0; i < n; ++i) {
        const double v = u.uniform();
        PD_CHECK(v >= 0.0 && v < 1.0);
        sum += v;
    }
    PD_CHECK_NEAR(sum / n, 0.5, 5e-3);

    Rng g(11);
    double s1 = 0.0;
    double s2 = 0.0;
    const int m = 200000;
    for (int i = 0; i < m; ++i) {
        const double v = g.normal();
        s1 += v;
        s2 += v * v;
    }
    PD_CHECK_NEAR(s1 / m, 0.0, 1e-2);
    PD_CHECK_NEAR(s2 / m, 1.0, 2e-2);
}

PD_TEST(poisson_matches_mean_and_variance) {
    for (double lambda : {3.0, 50.0}) {
        Rng r(1234 + static_cast<int>(lambda));
        const int n = 200000;
        double s1 = 0.0;
        double s2 = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = r.poisson(lambda);
            s1 += v;
            s2 += v * v;
        }
        const double mean = s1 / n;
        const double var = s2 / n - mean * mean;
        std::printf("    lambda=%.0f mean=%.4f var=%.4f\n", lambda, mean, var);
        PD_CHECK_NEAR(mean, lambda, 0.02 * lambda + 0.02);
        PD_CHECK_NEAR(var, lambda, 0.05 * lambda + 0.05);
    }
    Rng r(1);
    PD_CHECK(r.poisson(0.0) == 0.0);
    PD_CHECK(r.poisson(-1.0) == 0.0);
}

PD_TEST(fnv1a64_matches_known_vectors) {
    PD_CHECK(fnv1a64("", 0) == 0xcbf29ce484222325ULL);
    PD_CHECK(fnv1a64("a", 1) == 0xaf63dc4c8601ec8cULL);
}

PD_TEST(raw_io_round_trips_and_reports_size_errors) {
    std::filesystem::create_directories(PD_TEST_TMP_DIR);
    const std::string base = tmp("io");
    const std::vector<double> v = {0.5, -1.25, 3.0e-8, 1.0e20};

    PD_CHECK_CODE(write_f32(base + ".f32", v), ErrorCode::kOk);
    std::vector<double> back;
    PD_CHECK_CODE(read_f32(base + ".f32", v.size(), back), ErrorCode::kOk);
    for (std::size_t i = 0; i < v.size(); ++i) {
        PD_CHECK(back[i] == static_cast<double>(static_cast<float>(v[i])));
    }

    PD_CHECK_CODE(write_f64(base + ".f64", v), ErrorCode::kOk);
    PD_CHECK_CODE(read_f64(base + ".f64", v.size(), back), ErrorCode::kOk);
    for (std::size_t i = 0; i < v.size(); ++i) PD_CHECK(back[i] == v[i]);

    const std::vector<unsigned char> mask = {1, 0, 1, 1};
    PD_CHECK_CODE(write_u8(base + ".u8", mask), ErrorCode::kOk);
    std::vector<unsigned char> mask_back;
    PD_CHECK_CODE(read_u8(base + ".u8", mask.size(), mask_back), ErrorCode::kOk);
    PD_CHECK(mask_back == mask);

    PD_CHECK_CODE(read_f32(base + ".f32", 3, back), ErrorCode::kInvalidDimension);
    PD_CHECK_CODE(read_f32(base + ".missing", 4, back), ErrorCode::kIoError);
}

PD_TEST(key_value_parsing) {
    std::vector<std::pair<std::string, std::string>> kv;
    PD_CHECK_CODE(KeyValueFile::parse("# comment\nkey = value\n\nother=1 # trailing\n", kv),
                  ErrorCode::kOk);
    PD_CHECK(kv.size() == 2);
    PD_CHECK(kv[0].first == "key" && kv[0].second == "value");
    PD_CHECK(kv[1].first == "other" && kv[1].second == "1");
    PD_CHECK_CODE(KeyValueFile::parse("no equals sign\n", kv), ErrorCode::kInvalidArgument);

    std::vector<double> d;
    PD_CHECK_CODE(parse_double_list("-2,-1,0,1,2", d), ErrorCode::kOk);
    PD_CHECK(d.size() == 5 && d[0] == -2.0 && d[4] == 2.0);
    PD_CHECK_CODE(parse_double_list("1,abc", d), ErrorCode::kInvalidArgument);

    std::vector<int> ints;
    PD_CHECK_CODE(parse_int_list("1,2,3", ints), ErrorCode::kOk);
    PD_CHECK(ints.size() == 3 && ints[2] == 3);
}

PD_TEST(problem_directory_round_trip_and_missing_frame) {
    std::filesystem::create_directories(PD_TEST_TMP_DIR);
    const std::string dir = tmp("problem_rt");
    std::filesystem::create_directories(dir);

    ManifestData m;
    m.dataset = "unit";
    m.problem_id = "0";
    m.seed = 7;
    m.optics.img_size = 8;
    m.optics.oversample = 2;
    m.optics.pupil_radius = 0.45;
    m.defocus = {-1.0, 1.0};
    m.defocus_true = {-1.0, 1.0};
    m.truth = legacy45_truth();
    m.flux = 1000.0;

    std::vector<std::vector<double>> frames(2, std::vector<double>(64, 1.0));
    frames[0][0] = 2.0;
    std::vector<unsigned char> mask(64, 1);
    mask[5] = 0;
    std::vector<double> variance(64, 4.0);

    PD_CHECK_CODE(save_problem_dir(dir, m, frames, mask, variance), ErrorCode::kOk);

    ObservationBundle bundle;
    ManifestData back;
    PD_CHECK_CODE(load_problem_dir(dir, bundle, back, true), ErrorCode::kOk);
    PD_CHECK(bundle.img_size == 8);
    PD_CHECK(bundle.defocus.size() == 2);
    PD_CHECK(bundle.mask.size() == 64 && bundle.mask[5] == 0);
    PD_CHECK(bundle.variance.size() == 64 && bundle.variance[0] == 4.0);
    PD_CHECK(bundle.has_truth);
    PD_CHECK(bundle.truth[state_index(4)] == m.truth[state_index(4)]);
    PD_CHECK(bundle.frames[0][0] == 2.0);
    PD_CHECK(back.frame_hashes.size() == 2);
    PD_CHECK(back.frame_hashes[0] != 0);

    std::filesystem::remove(dir + "/frame_001.f32");
    PD_CHECK_CODE(load_problem_dir(dir, bundle, back, false), ErrorCode::kMissingFrame);
}

PD_TEST(dataset_hash_mismatch_is_detected) {
    std::filesystem::create_directories(PD_TEST_TMP_DIR);
    const std::string dir = tmp("problem_hash");
    std::filesystem::create_directories(dir);

    ManifestData m;
    m.dataset = "unit";
    m.problem_id = "1";
    m.optics.img_size = 8;
    m.optics.oversample = 2;
    m.defocus = {-1.0, 1.0};
    m.defocus_true = m.defocus;
    std::vector<std::vector<double>> frames(2, std::vector<double>(64, 1.0));
    PD_CHECK_CODE(save_problem_dir(dir, m, frames, {}, {}), ErrorCode::kOk);

    // Tamper with a frame: the manifest hash must catch it.
    std::vector<double> tampered(64, 3.0);
    PD_CHECK_CODE(write_f32(dir + "/frame_000.f32", tampered), ErrorCode::kOk);

    ObservationBundle bundle;
    ManifestData back;
    PD_CHECK_CODE(load_problem_dir(dir, bundle, back, true), ErrorCode::kIoError);
    PD_CHECK_CODE(load_problem_dir(dir, bundle, back, false), ErrorCode::kOk);
}
