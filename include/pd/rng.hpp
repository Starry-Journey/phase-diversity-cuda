#pragma once

#include <cstddef>
#include <cstdint>

namespace pd {

// Deterministic RNG used for datasets and start sampling.  The standard
// library distributions are deliberately avoided: their output depends on the
// standard library implementation, which would break cross-platform
// reproducibility of the fixed datasets.
class Rng {
public:
    explicit Rng(uint64_t seed);

    uint64_t next_u64();
    double uniform();               // [0, 1)
    double normal();                // standard normal, Box-Muller with cache
    double poisson(double lambda);  // exact: Knuth (lambda < 10) / PTRS

private:
    uint64_t s_[4];
    bool has_spare_ = false;
    double spare_ = 0.0;
};

uint64_t fnv1a64(const void* data, std::size_t bytes);

}  // namespace pd
