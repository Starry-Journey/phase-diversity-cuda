#include <cmath>
#include <memory>

#include "pd/pupil.hpp"
#include "pd/zernike.hpp"
#include "test_framework.hpp"

using namespace pd;

namespace {
constexpr double kPi = 3.14159265358979323846;
}

PD_TEST(noll_mapping_matches_the_standard_table) {
    struct Row {
        int j, n, m;
    };
    const Row rows[] = {
        {1, 0, 0},   {2, 1, 1},   {3, 1, -1},  {4, 2, 0},   {5, 2, -2},  {6, 2, 2},
        {7, 3, -1},  {8, 3, 1},   {9, 3, -3},  {10, 3, 3},  {11, 4, 0},  {12, 4, 2},
        {13, 4, -2}, {14, 4, 4},  {15, 4, -4}, {16, 5, 1},  {17, 5, -1}, {18, 5, 3},
        {19, 5, -3}, {20, 5, 5},  {21, 5, -5},
    };
    for (const Row& r : rows) {
        const NollTerm t = noll_to_nm(r.j);
        PD_CHECK(t.n == r.n);
        PD_CHECK(t.m == r.m);
    }
}

PD_TEST(zernike_values_at_known_points) {
    PD_CHECK_NEAR(zernike_value(2, 0, 1.0, 0.0), std::sqrt(3.0), 1e-14);   // N4 at the edge
    PD_CHECK_NEAR(zernike_value(2, 0, 0.0, 0.0), -std::sqrt(3.0), 1e-14);  // N4 at the centre
    PD_CHECK_NEAR(zernike_value(3, -1, 1.0, kPi / 2), std::sqrt(8.0), 1e-14);  // N7 y coma
    PD_CHECK_NEAR(zernike_value(3, 1, 1.0, 0.0), std::sqrt(8.0), 1e-14);       // N8 x coma
    PD_CHECK_NEAR(zernike_value(2, -2, 1.0, kPi / 4), std::sqrt(6.0), 1e-14);  // N5 astig 45
    PD_CHECK_NEAR(zernike_value(4, 0, 1.0, 0.0), std::sqrt(5.0), 1e-14);       // N11 spherical
    PD_CHECK_NEAR(zernike_value(0, 0, 0.5, 1.0), 1.0, 1e-14);                  // piston
}

PD_TEST(basis_is_orthonormal_over_the_pupil) {
    OpticalParams optics;
    optics.img_size = 128;
    optics.oversample = 2;  // fft 256
    std::shared_ptr<const PupilBasis> basis;
    PD_CHECK_CODE(PupilBasis::build(optics, basis), ErrorCode::kOk);

    const int nm = basis->n_masked();
    PD_CHECK(nm > 1000);
    double worst = 0.0;
    for (int a = 0; a < kNumStateTerms; ++a) {
        for (int b = a; b < kNumStateTerms; ++b) {
            double acc = 0.0;
            for (int i = 0; i < nm; ++i) acc += basis->term(a)[i] * basis->term(b)[i];
            acc /= static_cast<double>(nm);
            const double expected = (a == b) ? 1.0 : 0.0;
            worst = std::max(worst, std::fabs(acc - expected));
        }
    }
    std::printf("    max |<Zi,Zj> - delta| = %.3e over %d samples\n", worst, nm);
    // Discretisation of the endpoint-inclusive grid, not a physics gate.
    PD_CHECK(worst < 2e-2);
}

PD_TEST(term_labels_and_coefficient_parsing) {
    int j = 0;
    PD_CHECK_CODE(parse_term_label("N4", j), ErrorCode::kOk);
    PD_CHECK(j == 4);
    PD_CHECK_CODE(parse_term_label("N15", j), ErrorCode::kOk);
    PD_CHECK(j == 15);
    PD_CHECK_CODE(parse_term_label("Z4", j), ErrorCode::kOk);
    PD_CHECK(j == 4);
    PD_CHECK_CODE(parse_term_label("Z8", j), ErrorCode::kOk);
    PD_CHECK(j == 8);
    PD_CHECK_CODE(parse_term_label("Z9", j), ErrorCode::kOk);
    PD_CHECK(j == 7);  // legacy Z9 is Noll 7 (y coma), not trefoil
    PD_CHECK_CODE(parse_term_label("N16", j), ErrorCode::kInvalidArgument);
    PD_CHECK_CODE(parse_term_label("Q4", j), ErrorCode::kInvalidArgument);

    Coeffs c{};
    PD_CHECK_CODE(parse_coeffs("N4=0.25,N7=-0.5", c), ErrorCode::kOk);
    PD_CHECK(c[state_index(4)] == 0.25);
    PD_CHECK(c[state_index(7)] == -0.5);
    PD_CHECK(c[state_index(11)] == 0.0);
    PD_CHECK_CODE(parse_coeffs("N4=0.1,N4=0.2", c), ErrorCode::kInvalidArgument);
    PD_CHECK_CODE(parse_coeffs("N4=abc", c), ErrorCode::kInvalidArgument);
    PD_CHECK_CODE(parse_coeffs("N4=nan", c), ErrorCode::kNonFiniteInput);
    PD_CHECK_CODE(parse_coeffs("N3=0.1", c), ErrorCode::kInvalidArgument);  // tilt not in state
    PD_CHECK_CODE(parse_coeffs("", c), ErrorCode::kOk);

    Coeffs round{};
    PD_CHECK_CODE(parse_coeffs(coeffs_to_string(c), round), ErrorCode::kOk);
    for (int k = 0; k < kNumStateTerms; ++k) PD_CHECK(round[k] == c[k]);
}

PD_TEST(legacy45_truth_matches_the_old_model) {
    const Coeffs c = legacy45_truth();
    PD_CHECK_NEAR(c[state_index(4)], 1.8 * std::sin(kPi / 4.0) + 0.2, 1e-15);
    PD_CHECK_NEAR(c[state_index(8)], 0.20 * std::sin(kPi / 4.0) + 0.03, 1e-15);
    PD_CHECK_NEAR(c[state_index(7)], 0.18, 1e-15);
    PD_CHECK(c[state_index(5)] == 0.0);
    PD_CHECK(c[state_index(11)] == 0.0);
}
