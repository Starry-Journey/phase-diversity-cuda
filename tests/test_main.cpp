#include "test_framework.hpp"

#include <cstdio>

namespace pdtest {

namespace {
int g_failures = 0;
}

std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

Registrar::Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }

void report_failure(const char* file, int line, const std::string& message) {
    ++g_failures;
    std::printf("    FAILED %s:%d  %s\n", file, line, message.c_str());
}

int failure_count() { return g_failures; }

}  // namespace pdtest

int main() {
    int failed_tests = 0;
    for (const pdtest::TestCase& tc : pdtest::registry()) {
        const int before = pdtest::failure_count();
        std::printf("[ RUN  ] %s\n", tc.name);
        tc.fn();
        const bool ok = pdtest::failure_count() == before;
        std::printf("[ %s ] %s\n", ok ? " OK " : "FAIL", tc.name);
        if (!ok) ++failed_tests;
    }
    std::printf("\n%zu tests, %d failed, %d assertion failures\n",
                pdtest::registry().size(), failed_tests, pdtest::failure_count());
    return failed_tests == 0 ? 0 : 1;
}
