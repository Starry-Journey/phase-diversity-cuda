#pragma once

// Minimal test harness: no external dependency, one binary, non-fatal checks.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "pd/status.hpp"

namespace pdtest {

struct TestCase {
    const char* name;
    void (*fn)();
};

std::vector<TestCase>& registry();

struct Registrar {
    Registrar(const char* name, void (*fn)());
};

void report_failure(const char* file, int line, const std::string& message);
int failure_count();

}  // namespace pdtest

#define PD_TEST(name)                                                  \
    static void name();                                                \
    static ::pdtest::Registrar pd_registrar_##name(#name, name);       \
    static void name()

#define PD_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            ::pdtest::report_failure(__FILE__, __LINE__, "PD_CHECK(" #cond ")");    \
        }                                                                           \
    } while (0)

#define PD_CHECK_NEAR(a, b, tol)                                                    \
    do {                                                                            \
        const double pd_a = (a);                                                    \
        const double pd_b = (b);                                                    \
        const double pd_t = (tol);                                                  \
        if (!(std::fabs(pd_a - pd_b) <= pd_t)) {                                    \
            char pd_buf[320];                                                       \
            std::snprintf(pd_buf, sizeof(pd_buf),                                   \
                          "PD_CHECK_NEAR(%s, %s, %g): %.17g vs %.17g (|diff| %.3e)", \
                          #a, #b, pd_t, pd_a, pd_b, std::fabs(pd_a - pd_b));        \
            ::pdtest::report_failure(__FILE__, __LINE__, pd_buf);                   \
        }                                                                           \
    } while (0)

#define PD_CHECK_CODE(status_expr, expected)                                        \
    do {                                                                            \
        const ::pd::Status pd_s = (status_expr);                                    \
        if (pd_s.code() != (expected)) {                                            \
            ::pdtest::report_failure(__FILE__, __LINE__,                            \
                                     std::string("expected ") +                     \
                                         ::pd::to_string(expected) + " but got " +  \
                                         pd_s.to_string());                         \
        }                                                                           \
    } while (0)
