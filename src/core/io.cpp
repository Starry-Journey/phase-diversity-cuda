#include "pd/io.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

#include "pd/rng.hpp"
#include "pd/zernike.hpp"

namespace pd {
namespace {

std::string trim(const std::string& s) {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

Status read_all(const std::string& path, std::vector<unsigned char>& bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return Status(ErrorCode::kIoError, "cannot open " + path);
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) return Status(ErrorCode::kIoError, "cannot size " + path);
    in.seekg(0, std::ios::beg);
    bytes.resize(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(reinterpret_cast<char*>(bytes.data()), size);
        if (!in) return Status(ErrorCode::kIoError, "short read on " + path);
    }
    return Status::Ok();
}

Status write_all(const std::string& path, const std::vector<unsigned char>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return Status(ErrorCode::kIoError, "cannot create " + path);
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    out.flush();
    if (!out) return Status(ErrorCode::kIoError, "write failed on " + path);
    return Status::Ok();
}

void append_le(std::vector<unsigned char>& buf, const void* src, int nbytes) {
    unsigned char tmp[8];
    std::memcpy(tmp, src, static_cast<std::size_t>(nbytes));
    for (int i = 0; i < nbytes; ++i) buf.push_back(tmp[i]);
}

template <typename T>
T load_le(const unsigned char* p) {
    unsigned char tmp[sizeof(T)];
    for (std::size_t i = 0; i < sizeof(T); ++i) tmp[i] = p[i];
    T v;
    std::memcpy(&v, tmp, sizeof(T));
    return v;
}

std::string fmt_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string join_doubles(const std::vector<double>& v) {
    std::string out;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) out += ",";
        out += fmt_double(v[i]);
    }
    return out;
}

}  // namespace

Status KeyValueFile::parse(const std::string& text,
                           std::vector<std::pair<std::string, std::string>>& out) {
    out.clear();
    std::istringstream in(text);
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        const std::size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        line = trim(line);
        if (line.empty()) continue;
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) {
            return Status(ErrorCode::kInvalidArgument,
                          "line " + std::to_string(lineno) + " is not key = value");
        }
        out.emplace_back(trim(line.substr(0, eq)), trim(line.substr(eq + 1)));
    }
    return Status::Ok();
}

Status KeyValueFile::load(const std::string& path,
                          std::vector<std::pair<std::string, std::string>>& out) {
    std::vector<unsigned char> bytes;
    PD_RETURN_IF_ERROR(read_all(path, bytes));
    const std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return parse(text, out);
}

Status parse_double_list(const std::string& text, std::vector<double>& out) {
    out.clear();
    if (trim(text).empty()) return Status::Ok();
    std::string item;
    std::istringstream in(text);
    while (std::getline(in, item, ',')) {
        item = trim(item);
        if (item.empty()) continue;
        char* endptr = nullptr;
        const double v = std::strtod(item.c_str(), &endptr);
        if (endptr == item.c_str() || !std::isfinite(v)) {
            return Status(ErrorCode::kInvalidArgument, "bad number in list: '" + item + "'");
        }
        out.push_back(v);
    }
    return Status::Ok();
}

Status parse_int_list(const std::string& text, std::vector<int>& out) {
    out.clear();
    if (trim(text).empty()) return Status::Ok();
    std::string item;
    std::istringstream in(text);
    while (std::getline(in, item, ',')) {
        item = trim(item);
        if (item.empty()) continue;
        char* endptr = nullptr;
        const long v = std::strtol(item.c_str(), &endptr, 10);
        if (endptr == item.c_str()) {
            return Status(ErrorCode::kInvalidArgument, "bad integer in list: '" + item + "'");
        }
        out.push_back(static_cast<int>(v));
    }
    return Status::Ok();
}

Status parse_u64_list(const std::string& text, std::vector<uint64_t>& out) {
    out.clear();
    if (trim(text).empty()) return Status::Ok();
    std::string item;
    std::istringstream in(text);
    while (std::getline(in, item, ',')) {
        item = trim(item);
        if (item.empty()) continue;
        char* endptr = nullptr;
        const unsigned long long v = std::strtoull(item.c_str(), &endptr, 16);
        if (endptr == item.c_str()) {
            return Status(ErrorCode::kInvalidArgument, "bad hex hash in list: '" + item + "'");
        }
        out.push_back(static_cast<uint64_t>(v));
    }
    return Status::Ok();
}

Status write_f32(const std::string& path, const std::vector<double>& data) {
    std::vector<unsigned char> buf;
    buf.reserve(data.size() * 4);
    for (double v : data) {
        const float f = static_cast<float>(v);
        append_le(buf, &f, 4);
    }
    return write_all(path, buf);
}

Status read_f32(const std::string& path, std::size_t expected_count, std::vector<double>& out) {
    std::vector<unsigned char> bytes;
    PD_RETURN_IF_ERROR(read_all(path, bytes));
    if (bytes.size() != expected_count * 4) {
        return Status(ErrorCode::kInvalidDimension,
                      path + " holds " + std::to_string(bytes.size() / 4) + " values, expected " +
                          std::to_string(expected_count));
    }
    out.assign(expected_count, 0.0);
    for (std::size_t i = 0; i < expected_count; ++i) {
        out[i] = static_cast<double>(load_le<float>(bytes.data() + i * 4));
    }
    return Status::Ok();
}

Status write_f64(const std::string& path, const std::vector<double>& data) {
    std::vector<unsigned char> buf;
    buf.reserve(data.size() * 8);
    for (double v : data) append_le(buf, &v, 8);
    return write_all(path, buf);
}

Status read_f64(const std::string& path, std::size_t expected_count, std::vector<double>& out) {
    std::vector<unsigned char> bytes;
    PD_RETURN_IF_ERROR(read_all(path, bytes));
    if (bytes.size() != expected_count * 8) {
        return Status(ErrorCode::kInvalidDimension,
                      path + " holds " + std::to_string(bytes.size() / 8) + " values, expected " +
                          std::to_string(expected_count));
    }
    out.assign(expected_count, 0.0);
    for (std::size_t i = 0; i < expected_count; ++i) {
        out[i] = load_le<double>(bytes.data() + i * 8);
    }
    return Status::Ok();
}

Status write_u8(const std::string& path, const std::vector<unsigned char>& data) {
    return write_all(path, data);
}

Status read_u8(const std::string& path, std::size_t expected_count,
               std::vector<unsigned char>& out) {
    std::vector<unsigned char> bytes;
    PD_RETURN_IF_ERROR(read_all(path, bytes));
    if (bytes.size() != expected_count) {
        return Status(ErrorCode::kInvalidDimension,
                      path + " holds " + std::to_string(bytes.size()) + " bytes, expected " +
                          std::to_string(expected_count));
    }
    out = std::move(bytes);
    return Status::Ok();
}

Status write_manifest(const std::string& path, const ManifestData& m) {
    std::ostringstream out;
    out << "# pd dataset manifest v" << m.format_version << "\n";
    out << "format_version = " << m.format_version << "\n";
    out << "dataset = " << m.dataset << "\n";
    out << "problem_id = " << m.problem_id << "\n";
    out << "seed = " << m.seed << "\n";
    out << "img_size = " << m.optics.img_size << "\n";
    out << "oversample = " << m.optics.oversample << "\n";
    out << "pupil_radius = " << fmt_double(m.optics.pupil_radius) << "\n";
    out << "obscuration = " << fmt_double(m.optics.obscuration) << "\n";
    out << "n_frames = " << m.defocus.size() << "\n";
    out << "defocus = " << join_doubles(m.defocus) << "\n";
    out << "defocus_true = "
        << join_doubles(m.defocus_true.empty() ? m.defocus : m.defocus_true) << "\n";
    out << "truth = " << coeffs_to_string(m.truth) << "\n";
    out << "flux = " << fmt_double(m.flux) << "\n";
    out << "background = " << fmt_double(m.background) << "\n";
    out << "read_noise = " << fmt_double(m.read_noise) << "\n";
    out << "saturation = " << fmt_double(m.saturation) << "\n";
    out << "exposure = " << fmt_double(m.exposure) << "\n";
    out << "bad_pixels = " << m.bad_pixels << "\n";
    for (std::size_t f = 0; f < m.frame_files.size(); ++f) {
        out << "frame_" << f << " = " << m.frame_files[f] << "\n";
    }
    for (std::size_t f = 0; f < m.frame_hashes.size(); ++f) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx",
                      static_cast<unsigned long long>(m.frame_hashes[f]));
        out << "frame_" << f << "_fnv1a64 = " << buf << "\n";
    }
    if (!m.mask_file.empty()) out << "mask = " << m.mask_file << "\n";
    if (!m.variance_file.empty()) out << "variance = " << m.variance_file << "\n";

    const std::string text = out.str();
    return write_all(path, std::vector<unsigned char>(text.begin(), text.end()));
}

Status read_manifest(const std::string& path, ManifestData& m) {
    std::vector<std::pair<std::string, std::string>> kv;
    PD_RETURN_IF_ERROR(KeyValueFile::load(path, kv));

    std::map<std::string, std::string> map;
    for (const auto& entry : kv) map[entry.first] = entry.second;

    auto require = [&](const char* key, std::string& dst) -> Status {
        const auto it = map.find(key);
        if (it == map.end()) {
            return Status(ErrorCode::kIoError, std::string("manifest missing key: ") + key);
        }
        dst = it->second;
        return Status::Ok();
    };

    ManifestData out;
    std::string value;
    PD_RETURN_IF_ERROR(require("format_version", value));
    out.format_version = std::atoi(value.c_str());
    if (out.format_version != 1) {
        return Status(ErrorCode::kIoError, "unsupported manifest format_version");
    }
    if (map.count("dataset")) out.dataset = map["dataset"];
    if (map.count("problem_id")) out.problem_id = map["problem_id"];
    if (map.count("seed")) out.seed = std::strtoull(map["seed"].c_str(), nullptr, 10);

    PD_RETURN_IF_ERROR(require("img_size", value));
    out.optics.img_size = std::atoi(value.c_str());
    PD_RETURN_IF_ERROR(require("oversample", value));
    out.optics.oversample = std::atoi(value.c_str());
    PD_RETURN_IF_ERROR(require("pupil_radius", value));
    out.optics.pupil_radius = std::strtod(value.c_str(), nullptr);
    if (map.count("obscuration")) {
        out.optics.obscuration = std::strtod(map["obscuration"].c_str(), nullptr);
    }

    PD_RETURN_IF_ERROR(require("defocus", value));
    PD_RETURN_IF_ERROR(parse_double_list(value, out.defocus));
    if (map.count("defocus_true")) {
        PD_RETURN_IF_ERROR(parse_double_list(map["defocus_true"], out.defocus_true));
    } else {
        out.defocus_true = out.defocus;
    }
    if (out.defocus.size() != out.defocus_true.size()) {
        return Status(ErrorCode::kInvalidDimension, "defocus and defocus_true differ in length");
    }

    const std::size_t n = out.defocus.size();
    out.frame_files.resize(n);
    out.frame_hashes.assign(n, 0);
    for (std::size_t f = 0; f < n; ++f) {
        const std::string key = "frame_" + std::to_string(f);
        PD_RETURN_IF_ERROR(require(key.c_str(), out.frame_files[f]));
        const std::string hkey = key + "_fnv1a64";
        if (map.count(hkey)) {
            out.frame_hashes[f] = std::strtoull(map[hkey].c_str(), nullptr, 16);
        }
    }

    if (map.count("truth")) PD_RETURN_IF_ERROR(parse_coeffs(map["truth"], out.truth));
    if (map.count("flux")) out.flux = std::strtod(map["flux"].c_str(), nullptr);
    if (map.count("background")) out.background = std::strtod(map["background"].c_str(), nullptr);
    if (map.count("read_noise")) out.read_noise = std::strtod(map["read_noise"].c_str(), nullptr);
    if (map.count("saturation")) out.saturation = std::strtod(map["saturation"].c_str(), nullptr);
    if (map.count("exposure")) out.exposure = std::strtod(map["exposure"].c_str(), nullptr);
    if (map.count("bad_pixels")) out.bad_pixels = std::atoi(map["bad_pixels"].c_str());
    if (map.count("mask")) out.mask_file = map["mask"];
    if (map.count("variance")) out.variance_file = map["variance"];

    m = std::move(out);
    return Status::Ok();
}

Status save_problem_dir(const std::string& dir, const ManifestData& manifest,
                        const std::vector<std::vector<double>>& frames,
                        const std::vector<unsigned char>& mask,
                        const std::vector<double>& variance) {
    if (frames.size() != manifest.defocus.size()) {
        return Status(ErrorCode::kInvalidDimension, "frame count does not match the manifest");
    }
    ManifestData m = manifest;
    m.frame_files.clear();
    m.frame_hashes.clear();
    for (std::size_t f = 0; f < frames.size(); ++f) {
        char name[64];
        std::snprintf(name, sizeof(name), "frame_%03zu.f32", f);
        const std::string path = dir + "/" + name;
        PD_RETURN_IF_ERROR(write_f32(path, frames[f]));

        std::vector<unsigned char> bytes;
        PD_RETURN_IF_ERROR(read_all(path, bytes));
        m.frame_files.push_back(name);
        m.frame_hashes.push_back(fnv1a64(bytes.data(), bytes.size()));
    }
    if (!mask.empty()) {
        m.mask_file = "mask.u8";
        PD_RETURN_IF_ERROR(write_u8(dir + "/mask.u8", mask));
    } else {
        m.mask_file.clear();
    }
    if (!variance.empty()) {
        m.variance_file = "variance.f32";
        PD_RETURN_IF_ERROR(write_f32(dir + "/variance.f32", variance));
    } else {
        m.variance_file.clear();
    }
    return write_manifest(dir + "/manifest.cfg", m);
}

Status load_problem_dir(const std::string& dir, ObservationBundle& bundle, ManifestData& manifest,
                        bool verify_hashes) {
    ManifestData m;
    PD_RETURN_IF_ERROR(read_manifest(dir + "/manifest.cfg", m));
    if (m.optics.img_size <= 0) {
        return Status(ErrorCode::kInvalidDimension, "manifest img_size must be positive");
    }
    const std::size_t img_total =
        static_cast<std::size_t>(m.optics.img_size) * static_cast<std::size_t>(m.optics.img_size);

    ObservationBundle b;
    b.img_size = m.optics.img_size;
    b.defocus = m.defocus;
    b.exposure = m.exposure;
    b.has_truth = true;
    b.truth = m.truth;
    // A background of 0 in the manifest means "unknown": leave the list empty
    // so preprocess() falls back to the per-frame median.
    if (m.background > 0.0) b.background.assign(m.defocus.size(), m.background);

    b.frames.resize(m.defocus.size());
    for (std::size_t f = 0; f < m.defocus.size(); ++f) {
        const std::string path = dir + "/" + m.frame_files[f];
        std::vector<unsigned char> bytes;
        Status st = read_all(path, bytes);
        if (!st.ok()) {
            return Status(ErrorCode::kMissingFrame,
                          "frame " + std::to_string(f) + " missing: " + path);
        }
        if (bytes.size() != img_total * 4) {
            return Status(ErrorCode::kInvalidDimension,
                          path + " has the wrong size for img_size " +
                              std::to_string(m.optics.img_size));
        }
        if (verify_hashes && m.frame_hashes[f] != 0) {
            const uint64_t h = fnv1a64(bytes.data(), bytes.size());
            if (h != m.frame_hashes[f]) {
                return Status(ErrorCode::kIoError,
                              "hash mismatch for " + path + " (dataset was modified or was "
                              "generated on a different platform)");
            }
        }
        b.frames[f].assign(img_total, 0.0);
        for (std::size_t i = 0; i < img_total; ++i) {
            b.frames[f][i] = static_cast<double>(load_le<float>(bytes.data() + i * 4));
        }
    }

    if (!m.mask_file.empty()) {
        PD_RETURN_IF_ERROR(read_u8(dir + "/" + m.mask_file, img_total, b.mask));
    }
    if (!m.variance_file.empty()) {
        PD_RETURN_IF_ERROR(read_f32(dir + "/" + m.variance_file, img_total, b.variance));
    }

    bundle = std::move(b);
    manifest = std::move(m);
    return Status::Ok();
}

}  // namespace pd
