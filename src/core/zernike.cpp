#include "pd/zernike.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace pd {
namespace {

constexpr double kPi = 3.14159265358979323846;

double factorial(int n) {
    double f = 1.0;
    for (int i = 2; i <= n; ++i) f *= static_cast<double>(i);
    return f;
}

// Integer power by repeated multiplication: no libm pow, so the value is
// bit-identical across platforms.
double ipow(double base, int e) {
    double r = 1.0;
    for (int i = 0; i < e; ++i) r *= base;
    return r;
}

double radial(int n, int am, double rho) {
    double sum = 0.0;
    for (int k = 0; k <= (n - am) / 2; ++k) {
        const double sign = (k % 2 == 0) ? 1.0 : -1.0;
        const double num = sign * factorial(n - k);
        const double den = factorial(k) * factorial((n + am) / 2 - k) *
                           factorial((n - am) / 2 - k);
        sum += (num / den) * ipow(rho, n - 2 * k);
    }
    return sum;
}

}  // namespace

NollTerm noll_to_nm(int j) {
    if (j < 1) return NollTerm{};
    int n = 0;
    while (j > (n + 1) * (n + 2) / 2) ++n;
    const int k = j - n * (n + 1) / 2;  // 1-based index inside the shell
    int am = 0;
    if (n % 2 == 0) {
        am = 2 * (k / 2);
    } else {
        am = 2 * ((k - 1) / 2) + 1;
    }
    const int m = (j % 2 == 0) ? am : -am;
    return NollTerm{n, m};
}

double zernike_value(int n, int m, double rho, double theta) {
    const int am = m < 0 ? -m : m;
    const double norm = (am == 0) ? std::sqrt(n + 1.0) : std::sqrt(2.0 * (n + 1.0));
    const double rad = radial(n, am, rho);
    if (m > 0) return norm * rad * std::cos(am * theta);
    if (m < 0) return norm * rad * std::sin(am * theta);
    return norm * rad;
}

Status parse_term_label(const std::string& label, int& noll_j) {
    if (label.size() >= 2 && (label[0] == 'N' || label[0] == 'n')) {
        const int j = std::atoi(label.c_str() + 1);
        if (j >= 1 && j <= kLastStateNoll) {
            noll_j = j;
            return Status::Ok();
        }
        return Status(ErrorCode::kInvalidArgument,
                      "Noll label out of range (N1..N15): " + label);
    }
    // Legacy engineering labels: Z4 = N4, Z8 = N8, Z9 = N7 (y coma).
    if (label == "Z4" || label == "z4") { noll_j = 4; return Status::Ok(); }
    if (label == "Z8" || label == "z8") { noll_j = 8; return Status::Ok(); }
    if (label == "Z9" || label == "z9") { noll_j = 7; return Status::Ok(); }
    return Status(ErrorCode::kInvalidArgument,
                  "unknown Zernike label '" + label + "' (use N4..N15; legacy Z4/Z8/Z9)");
}

const char* noll_label(int noll_j) {
    static const char* kLabels[kNumStateTerms] = {"N4", "N5",  "N6",  "N7",
                                                  "N8", "N9",  "N10", "N11",
                                                  "N12", "N13", "N14", "N15"};
    if (noll_j < kFirstStateNoll || noll_j > kLastStateNoll) return "?";
    return kLabels[state_index(noll_j)];
}

Status parse_coeffs(const std::string& spec, Coeffs& out) {
    out.fill(0.0);
    if (spec.empty()) return Status::Ok();

    std::size_t pos = 0;
    while (pos <= spec.size()) {
        std::size_t end = spec.find(',', pos);
        if (end == std::string::npos) end = spec.size();
        const std::string item = spec.substr(pos, end - pos);
        pos = end + 1;
        if (item.empty()) continue;

        const std::size_t eq = item.find('=');
        if (eq == std::string::npos) {
            return Status(ErrorCode::kInvalidArgument,
                          "coefficient item without '=': '" + item + "'");
        }
        std::string label = item.substr(0, eq);
        const std::string value = item.substr(eq + 1);
        while (!label.empty() && label.front() == ' ') label.erase(label.begin());
        while (!label.empty() && label.back() == ' ') label.pop_back();

        int noll_j = 0;
        PD_RETURN_IF_ERROR(parse_term_label(label, noll_j));
        if (!is_state_noll(noll_j)) {
            return Status(ErrorCode::kInvalidArgument,
                          "term " + label + " is outside the solved state N4..N15");
        }
        const int idx = state_index(noll_j);
        if (out[idx] != 0.0) {
            return Status(ErrorCode::kInvalidArgument,
                          "duplicate coefficient for " + std::string(noll_label(noll_j)));
        }
        char* endptr = nullptr;
        const double v = std::strtod(value.c_str(), &endptr);
        if (endptr == value.c_str()) {
            return Status(ErrorCode::kInvalidArgument,
                          "coefficient value is not a number: '" + value + "'");
        }
        if (!std::isfinite(v)) {
            return Status(ErrorCode::kNonFiniteInput,
                          "coefficient " + std::string(noll_label(noll_j)) + " is not finite");
        }
        out[idx] = v;
    }
    return Status::Ok();
}

std::string coeffs_to_string(const Coeffs& coeffs) {
    std::string out;
    char buf[64];
    for (int k = 0; k < kNumStateTerms; ++k) {
        std::snprintf(buf, sizeof(buf), "%s=%.17g", noll_label(kFirstStateNoll + k), coeffs[k]);
        if (k > 0) out += ",";
        out += buf;
    }
    return out;
}

Coeffs legacy45_truth() {
    Coeffs c{};
    c.fill(0.0);
    const double delta = kPi / 4.0;  // |45deg - 90deg|
    c[state_index(4)] = 1.8 * std::sin(delta) + 0.2;
    c[state_index(8)] = 0.20 * std::sin(delta) + 0.03;
    c[state_index(7)] = 0.16 * std::sin(delta + kPi / 4.0) + 0.02;
    return c;
}

}  // namespace pd
