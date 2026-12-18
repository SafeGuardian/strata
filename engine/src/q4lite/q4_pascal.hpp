#pragma once

#include <cstdlib>
#include <cuda_runtime.h>

namespace strata::q4lite::pascal {

// Read during load/init only. Do not query CUDA from a captured stream.
inline int option(const char* name, int device, int maximum) {
#if defined(STRATA_USE_HIP)
    (void)name; (void)device; (void)maximum;
    return 0;
#else
    const char* v = std::getenv(name);
    if (!v || v[0] < '1' || v[0] > '0' + maximum || v[1]) return 0;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || major != 6 ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess || minor != 1) return 0;
    return v[0] - '0';
#endif
}

}  // namespace strata::q4lite::pascal
