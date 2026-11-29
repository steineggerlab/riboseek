#include "SeedDiagFilter.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#ifdef OPENMP
#include <omp.h>
#endif

namespace {

size_t envSize(const char *name, size_t def) {
    const char *e = getenv(name);
    if (e == NULL || *e == '\0') return def;
    char *end = NULL;
    double v = strtod(e, &end);
    if (end != NULL && (*end == 'G' || *end == 'g')) v *= 1024.0 * 1024 * 1024;
    if (end != NULL && (*end == 'M' || *end == 'm')) v *= 1024.0 * 1024;
    return v > 0 ? static_cast<size_t>(v) : def;
}

bool envOn(const char *name) {
    const char *e = getenv(name);
    return e != NULL && *e != '\0' && *e != '0';
}

}  // namespace

std::string SeedDiagFilter::init(const PackedNt &p, int t, int score_) {
    packed = &p;
    threads = std::max(1, t);
    minScore = score_;
    check = envOn("RIBOSEEK_GPU_CHECK");
    const char *g = getenv("RIBOSEEK_GPU");
    if (g != NULL && *g == '0') return "CPU only (RIBOSEEK_GPU=0)";
    if (!SeedDiagGpu::available()) return "CPU only (no GPU)";
    if (threads < 2) return "CPU only (the GPU needs a driving thread next to the CPU threads)";
    const size_t freeB = SeedDiagGpu::freeMemory();
    const size_t budget = std::min(envSize("RIBOSEEK_GPU_MEM", size_t(8) << 30), freeB / 2);
    const size_t batch = envSize("RIBOSEEK_GPU_BATCH", size_t(4) << 20);
    std::string err;
    const int gatherThreads = static_cast<int>(envSize("RIBOSEEK_GPU_GATHER_THREADS", std::max(1, std::min(8, threads / 2))));
    if (!gpu.init(p, budget, batch, envOn("RIBOSEEK_GPU_GATHER"), std::min(gatherThreads, threads - 1), err)) {
        return "CPU only (GPU: " + err + ")";
    }
    useGpu = true;
    char buf[256];
    const int cpu = threads - 1 - std::max(0, gpu.gatherThreads() - 1);
    snprintf(buf, sizeof buf, "GPU + %d CPU threads; GPU %s, %zu MB of a %zu MB budget, batches of %zu pairs",
             cpu, gpu.gatherMode() ? ("gathers each batch's sequences with " + std::to_string(gpu.gatherThreads()) + " threads").c_str()
                                   : "holds all sequences",
             gpu.deviceBytes() >> 20, budget >> 20, gpu.batchPairs());
    return buf;
}

void SeedDiagFilter::run(const uint32_t *center, const uint32_t *member, const int16_t *diag, size_t n, uint8_t *pass) {
    const auto t0 = std::chrono::steady_clock::now();
    // unclaimed pairs are [lo, hi): the GPU claims from lo, the CPU threads from hi
    size_t lo = 0, hi = n;
    std::mutex claim;
    const size_t cpuChunk = 1 << 14;
    size_t onGpu = 0, disagree = 0;
    bool gpuFailed = false;
    std::string gpuErr;
    const PackedNt &p = *packed;
    auto cpuRange = [&](size_t s, size_t e, uint8_t *out, std::vector<uint64_t> &rc, std::vector<uint64_t> &rb) {
        for (size_t k = s; k < e; k++) {
            PackedNt::View m = p.get(member[k] & ~SeedDiagGpu::REVERSE);
            if (member[k] & SeedDiagGpu::REVERSE) m = PackedNt::reverseComplement(m, rc, rb);
            out[k - s] = score.reaches(p.get(center[k]), m, diag[k], minScore) ? 1 : 0;
        }
    };
#pragma omp parallel num_threads(threads) reduction(+:onGpu, disagree)
    {
        int tid = 0;
#ifdef OPENMP
        tid = omp_get_thread_num();
#endif
        std::vector<uint64_t> rc, rb;
        if (useGpu && tid == 0) {
            // two slots in flight; a slot is collected before it is reused
            size_t start[2] = {0, 0}, count[2] = {0, 0};
            size_t pendS = 0, pendE = 0;   // claimed but not yet submitted (gather mode can accept part of a batch)
            int slot = 0;
            std::vector<uint8_t> verify;
            while (true) {
                if (count[slot] > 0) {
                    if (!gpu.collect(slot, pass + start[slot], gpuErr)) { gpuFailed = true; break; }
                    if (check) {
                        verify.resize(count[slot]);
                        cpuRange(start[slot], start[slot] + count[slot], verify.data(), rc, rb);
                        for (size_t k = 0; k < count[slot]; k++) disagree += verify[k] != pass[start[slot] + k];
                    }
                    onGpu += count[slot];
                    count[slot] = 0;
                }
                if (pendS == pendE) {
                    std::lock_guard<std::mutex> lock(claim);
                    const size_t take = std::min(gpu.batchPairs(), hi - lo);
                    pendS = lo;
                    pendE = lo + take;
                    lo += take;
                }
                if (pendS == pendE) {
                    if (count[slot ^ 1] == 0) break;
                    slot ^= 1;
                    continue;
                }
                const size_t got = gpu.submit(slot, center + pendS, member + pendS, diag + pendS, pendE - pendS, minScore, gpuErr);
                if (got == SIZE_MAX) { gpuFailed = true; break; }
                start[slot] = pendS;
                count[slot] = got;
                pendS += got;
                slot ^= 1;
            }
            if (gpuFailed) {
                // leave nothing half done: the pending and in-flight pairs go back to the CPU below
                for (int s = 0; s < 2; s++) if (count[s] > 0) cpuRange(start[s], start[s] + count[s], pass + start[s], rc, rb);
                if (pendS < pendE) cpuRange(pendS, pendE, pass + pendS, rc, rb);
            }
        }
        // in the gather mode, threads 1 .. gatherThreads - 1 leave their cores to the gather helpers
        const bool gatherCore = useGpu && !gpuFailed && tid > 0 && tid < gpu.gatherThreads();
        if ((!useGpu || tid != 0 || gpuFailed) && !gatherCore) {
            while (true) {
                size_t s, e;
                {
                    std::lock_guard<std::mutex> lock(claim);
                    if (hi == lo) break;
                    const size_t take = std::min(cpuChunk, hi - lo);
                    e = hi;
                    s = hi - take;
                    hi = s;
                }
                cpuRange(s, e, pass + s, rc, rb);
            }
        }
    }
    if (gpuFailed) {
        fprintf(stderr, "Seed-diagonal filter: GPU failed (%s), the CPU finished; CPU only from now on\n", gpuErr.c_str());
        useGpu = false;
    }
    size_t k = 0;
    for (size_t i = 0; i < n; i++) k += pass[i];
    pairs += n;
    kept += k;
    gpuPairs += onGpu;
    checkDisagree += disagree;
    seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
