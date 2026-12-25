// Toolchain smoke target only (M0).  It proves that the CUDA compiler, the
// runtime and - when a GPU is visible - the device are usable.  The batch
// backend itself lands in M2; nothing in the core library depends on this file.

#include <cuda_runtime.h>

#include <cstdio>

int main() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess) {
        // A build machine without a GPU is a legitimate outcome: report it and
        // exit successfully so CI can use this target as a compile/run check.
        std::printf("pd_device_query: no usable CUDA device (%s)\n", cudaGetErrorString(err));
        return (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) ? 0 : 1;
    }
    if (device_count == 0) {
        std::printf("pd_device_query: no CUDA device visible\n");
        return 0;
    }

    int runtime_version = 0;
    if (cudaRuntimeGetVersion(&runtime_version) != cudaSuccess) runtime_version = 0;
    std::printf("pd_device_query: %d device(s), runtime %d.%d\n", device_count,
                runtime_version / 1000, (runtime_version % 1000) / 10);

    for (int d = 0; d < device_count; ++d) {
        cudaDeviceProp prop{};
        err = cudaGetDeviceProperties(&prop, d);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "pd_device_query: cudaGetDeviceProperties(%d) failed: %s\n", d,
                         cudaGetErrorString(err));
            return 1;
        }
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaSetDevice(d) == cudaSuccess) {
            cudaMemGetInfo(&free_bytes, &total_bytes);
        }
        std::printf("  [%d] %s | cc %d.%d | %d SM | %.0f MiB total, %.0f MiB free\n", d, prop.name,
                    prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0),
                    static_cast<double>(free_bytes) / (1024.0 * 1024.0));
    }
    return 0;
}
