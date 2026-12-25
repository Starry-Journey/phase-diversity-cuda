#pragma once

namespace pd {

const char* version();
const char* compiler();
const char* fft_backend();
bool nlopt_available();
bool fftw_available();

}  // namespace pd
