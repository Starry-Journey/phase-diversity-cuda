#include "pd/build_info.hpp"

#include "pd/fft.hpp"

#ifndef PD_VERSION
#define PD_VERSION "0.0.0"
#endif

namespace pd {

const char* version() { return PD_VERSION; }

const char* compiler() {
#if defined(__clang__)
    return "clang " __clang_version__;
#elif defined(__GNUC__)
    return "gcc " __VERSION__;
#else
    return "unknown";
#endif
}

const char* fft_backend() { return Fft2d::backend_name(); }

bool fftw_available() {
#if defined(PD_WITH_FFTW)
    return true;
#else
    return false;
#endif
}

bool nlopt_available() {
#if defined(PD_WITH_NLOPT)
    return true;
#else
    return false;
#endif
}

}  // namespace pd
