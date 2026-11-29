#ifndef RIBOSEEK_SEEDDIAGFILTER_H
#define RIBOSEEK_SEEDDIAGFILTER_H
// Seed-diagonal filter over a list of pairs on the CPU threads and, when there is one, the GPU at once: the GPU takes
// batches from the front of the list, the CPU threads chunks from the back, until they meet, so the split follows
// their actual speeds. One thread of the team drives the GPU (two batches in flight: one staged while the other
// runs). Same rule and same result on both sides (DiagonalScore::reaches on PackedNt views).
//   RIBOSEEK_GPU=0            CPU only
//   RIBOSEEK_GPU_MEM=<n>[MG]  device memory budget (default: 8 GB, never more than half of the free memory)
//   RIBOSEEK_GPU_BATCH=<n>    pairs per GPU batch (default 4M)
//   RIBOSEEK_GPU_GATHER=1     gather mode even when all sequences fit on the device (testing)
//   RIBOSEEK_GPU_GATHER_THREADS=<n>  threads staging a gather batch (default threads / 2, at most 8); the CPU side
//                             gives up as many threads so the cores are not oversubscribed
//   RIBOSEEK_GPU_CHECK=1      recompute the GPU's pairs on the CPU and count disagreements

#include "PackedNt.h"
#include "SeedDiagGpu.h"

#include <cstddef>
#include <cstdint>
#include <string>

class SeedDiagFilter {
public:
    SeedDiagFilter() = default;

    // packed must outlive this object; returns a one-line description of the setup (GPU or why not)
    std::string init(const PackedNt &packed, int threads, int minScore);

    // pass[k] = 1 when pair k reaches the minimum score; center / member are PackedNt ids, the high bit of member[k]
    // (SeedDiagGpu::REVERSE) marks a reverse pair, diag[k] as for DiagonalScore::reaches
    void run(const uint32_t *center, const uint32_t *member, const int16_t *diag, size_t n, uint8_t *pass);

    // totals over all run() calls
    size_t pairs = 0, kept = 0, gpuPairs = 0, checkDisagree = 0;
    double seconds = 0;
    bool check = false;

private:
    const PackedNt *packed = nullptr;
    DiagonalScore score;
    SeedDiagGpu gpu;
    bool useGpu = false;
    int threads = 1, minScore = 0;
};

#endif
