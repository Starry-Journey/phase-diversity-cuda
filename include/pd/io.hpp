#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "pd/observation.hpp"
#include "pd/status.hpp"
#include "pd/types.hpp"

namespace pd {

// Minimal "key = value" text file (manifests and configs).  '#' starts a
// comment; blank lines are ignored; the first '=' separates key and value.
class KeyValueFile {
public:
    static Status load(const std::string& path,
                       std::vector<std::pair<std::string, std::string>>& out);
    static Status parse(const std::string& text,
                        std::vector<std::pair<std::string, std::string>>& out);
};

Status parse_double_list(const std::string& text, std::vector<double>& out);
Status parse_int_list(const std::string& text, std::vector<int>& out);
Status parse_u64_list(const std::string& text, std::vector<uint64_t>& out);

struct ManifestData {
    int format_version = 1;
    std::string dataset;
    std::string problem_id;
    uint64_t seed = 0;
    OpticalParams optics;
    std::vector<double> defocus;        // assumed by the solver (waves)
    std::vector<double> defocus_true;   // used for generation (differs only in stress sets)
    std::vector<std::string> frame_files;
    std::vector<uint64_t> frame_hashes;  // FNV-1a 64 over the raw frame bytes
    Coeffs truth{};
    double flux = 0.0;
    double background = 0.0;
    double read_noise = 0.0;
    double saturation = 0.0;   // 0 = no saturation
    double exposure = 1.0;
    int bad_pixels = 0;
    std::string mask_file;
    std::string variance_file;
};

Status write_manifest(const std::string& path, const ManifestData& m);
Status read_manifest(const std::string& path, ManifestData& m);

Status write_f32(const std::string& path, const std::vector<double>& data);
Status read_f32(const std::string& path, std::size_t expected_count, std::vector<double>& out);
Status write_f64(const std::string& path, const std::vector<double>& data);
Status read_f64(const std::string& path, std::size_t expected_count, std::vector<double>& out);
Status write_u8(const std::string& path, const std::vector<unsigned char>& data);
Status read_u8(const std::string& path, std::size_t expected_count, std::vector<unsigned char>& out);

// Dataset problem directory: manifest.cfg + frame_%03d.f32 (+ mask.u8 / variance.f32).
Status save_problem_dir(const std::string& dir, const ManifestData& manifest,
                        const std::vector<std::vector<double>>& frames,
                        const std::vector<unsigned char>& mask,
                        const std::vector<double>& variance);

Status load_problem_dir(const std::string& dir, ObservationBundle& bundle, ManifestData& manifest,
                        bool verify_hashes);

}  // namespace pd
