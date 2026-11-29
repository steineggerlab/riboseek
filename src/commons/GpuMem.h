#ifndef RIBOSEEK_GPUMEM_H
#define RIBOSEEK_GPUMEM_H
// Free device memory for the GPU budgets (host code of the .cu files). On an integrated GPU sharing the host memory
// (GB10 / Grace), cudaMemGetInfo reports the host's free memory without the page cache, which a long run fills up: the
// budget then fell to a few hundred MB although the kernel reclaims cached pages for a device allocation (tested: 20 GB
// allocated with 13 GB "free" and 115 GB available). There the host's MemAvailable is used instead.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

inline size_t gpuFreeBytes() {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return 0;
    int dev = 0, integrated = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess &&
        integrated) {
        FILE *m = fopen("/proc/meminfo", "r");
        if (m != NULL) {
            char line[256];
            unsigned long long kb = 0;
            while (fgets(line, sizeof line, m) != NULL) {
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
            }
            fclose(m);
            if (kb > 0) return static_cast<size_t>(kb) * 1024;
        }
    }
    return f;
}

#endif
