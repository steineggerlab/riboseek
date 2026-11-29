// GPU seed-diagonal filter (see SeedDiagGpu.h). One thread per pair; the arithmetic mirrors PackedNt::codes32 /
// bad32 / match32 and DiagonalScore::reaches. A reverse pair reads the member through reverse-complemented 32-nucleotide
// windows built on the fly: rc[j .. j + 31] = complement of forward [L - 32 - j .. L - 1 - j] reversed.
// Device memory is plain cudaMalloc: on a CPU-GPU shared memory system (GB10) the device can also read host memory
// directly, but these scattered reads are ~100x slower that way than from device allocations.

#include "SeedDiagGpu.h"

#include <cuda_runtime.h>

#include "GpuMem.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace {

struct Seqs {
    const uint64_t *code, *bad;
    const size_t *codeOff, *badOff, *len;
};

__device__ __forceinline__ uint64_t codes32(const uint64_t *w, uint32_t len, long p) {
    if (p <= -32 || p >= static_cast<long>(len)) return 0;
    const long q = p < 0 ? 0 : p;
    const uint32_t nw = (len + 31) / 32;
    const uint32_t wi = static_cast<uint32_t>(q >> 5);
    const int sh = 2 * static_cast<int>(q & 31);
    uint64_t x = w[wi] >> sh;
    if (sh != 0 && wi + 1 < nw) x |= w[wi + 1] << (64 - sh);
    return p < 0 ? x << (2 * (-p)) : x;
}

__device__ __forceinline__ uint32_t bad32(const uint64_t *w, uint32_t len, long p) {
    if (p <= -32 || p >= static_cast<long>(len)) return 0xFFFFFFFFu;
    const long q = p < 0 ? 0 : p;
    const uint32_t nw = (len + 63) / 64;
    const uint32_t wi = static_cast<uint32_t>(q >> 6);
    const int sh = static_cast<int>(q & 63);
    uint64_t x = w[wi] >> sh;
    if (sh > 32 && wi + 1 < nw) x |= w[wi + 1] << (64 - sh);
    uint32_t b = static_cast<uint32_t>(x);
    const long rest = static_cast<long>(len) - q;
    if (rest < 32) b |= ~((uint32_t(1) << rest) - 1);
    if (p < 0) b = (b << (-p)) | ((uint32_t(1) << (-p)) - 1);
    return b;
}

// reverse the 32 2-bit groups of a word
__device__ __forceinline__ uint64_t rev2(uint64_t x) {
    x = __brevll(x);
    return ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
}

// one bit per nucleotide: bit t = both 2-bit codes of nucleotide t equal
__device__ __forceinline__ uint32_t equal32(uint64_t a, uint64_t b) {
    uint64_t eq = ~(a ^ b);
    eq &= eq >> 1;
    eq &= 0x5555555555555555ULL;
    eq = (eq | (eq >> 1)) & 0x3333333333333333ULL;
    eq = (eq | (eq >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
    eq = (eq | (eq >> 4)) & 0x00FF00FF00FF00FFULL;
    eq = (eq | (eq >> 8)) & 0x0000FFFF0000FFFFULL;
    eq = (eq | (eq >> 16)) & 0x00000000FFFFFFFFULL;
    return static_cast<uint32_t>(eq);
}

// per byte of match bits: sum, best prefix, best suffix, best segment (int8 each, low byte first)
__constant__ uint32_t kTable[256];

__global__ void seedDiagKernel(Seqs s, const uint32_t *center, const uint32_t *member, const int16_t *diag, size_t n,
                               int minScore, uint8_t *pass) {
    __shared__ uint32_t tab[256];
    for (int t = threadIdx.x; t < 256; t += blockDim.x) tab[t] = kTable[t];
    __syncthreads();
    for (size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; k < n;
         k += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t c = center[k], mr = member[k];
        const bool rev = (mr & SeedDiagGpu::REVERSE) != 0;
        const uint32_t m = mr & ~SeedDiagGpu::REVERSE;
        const int d = diag[k];
        const uint32_t la = static_cast<uint32_t>(s.len[c]), lb = static_cast<uint32_t>(s.len[m]);
        const uint64_t *ac = s.code + s.codeOff[c], *ab = s.bad + s.badOff[c];
        const uint64_t *bc = s.code + s.codeOff[m], *bb = s.bad + s.badOff[m];
        const long i0 = d > 0 ? d : 0;
        const long i1 = min(static_cast<long>(la), static_cast<long>(lb) + d);
        int best = 0, cur = 0;
        uint8_t ok = 0;
        for (long i = i0; i < i1 && !ok; i += 32) {
            const long j = i - d;
            uint64_t bw;
            uint32_t bbad;
            if (rev) {
                const long f = static_cast<long>(lb) - 32 - j;
                bw = ~rev2(codes32(bc, lb, f));
                bbad = __brev(bad32(bb, lb, f));
            } else {
                bw = codes32(bc, lb, j);
                bbad = bad32(bb, lb, j);
            }
            uint32_t mb = equal32(codes32(ac, la, i), bw) & ~(bad32(ab, la, i) | bbad);
            const long rest = i1 - i;
            if (rest < 32) mb &= (uint32_t(1) << rest) - 1;
            for (int byte = 0; byte < 4; byte++) {
                const uint32_t e = tab[(mb >> (8 * byte)) & 0xFF];
                const int sum = static_cast<int8_t>(e & 0xFF), pre = static_cast<int8_t>((e >> 8) & 0xFF);
                const int suf = static_cast<int8_t>((e >> 16) & 0xFF), seg = static_cast<int8_t>(e >> 24);
                best = max(best, max(seg, cur + pre));
                cur = max(suf, cur + sum);
                if (best >= minScore) { ok = 1; break; }
            }
        }
        pass[k] = ok;
    }
}

bool cudaOk(cudaError_t e, const char *what, std::string &err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

template <typename T>
bool devAlloc(T *&p, size_t n, std::vector<void *> &owned, std::string &err) {
    if (!cudaOk(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc", err)) return false;
    owned.push_back(p);
    return true;
}

template <typename T>
bool hostAlloc(T *&p, size_t n, std::vector<void *> &owned, std::string &err) {
    if (!cudaOk(cudaMallocHost(&p, std::max<size_t>(1, n) * sizeof(T)), "cudaMallocHost", err)) return false;
    owned.push_back(p);
    return true;
}

}  // namespace

struct SeedDiagGpu::Impl {
    const PackedNt *packed = nullptr;
    bool gather = false;
    size_t batch = 0, bytes = 0;
    int grid = 0;
    std::vector<void *> dev, host;
    // resident mode: the whole PackedNt
    Seqs all{};
    struct Slot {
        cudaStream_t stream = nullptr;
        // pairs: host staging (pinned) and device
        uint32_t *hC = nullptr, *hM = nullptr, *dC = nullptr, *dM = nullptr;
        int16_t *hD = nullptr, *dD = nullptr;
        uint8_t *hPass = nullptr, *dPass = nullptr;
        size_t n = 0;
        // gather mode: the batch's sequences, compacted
        uint64_t *hCode = nullptr, *hBad = nullptr, *dCode = nullptr, *dBad = nullptr;
        size_t *hCodeOff = nullptr, *hBadOff = nullptr, *hLen = nullptr, *dCodeOff = nullptr, *dBadOff = nullptr, *dLen = nullptr;
        size_t capCode = 0, capBad = 0, capSeqs = 0;
    } slot[2];
    int gatherThreads = 1;
};

SeedDiagGpu::SeedDiagGpu() : impl(new Impl) {}

SeedDiagGpu::~SeedDiagGpu() {
    for (Impl::Slot &s : impl->slot) {
        if (s.stream != nullptr) {
            cudaStreamSynchronize(s.stream);
            cudaStreamDestroy(s.stream);
        }
    }
    for (void *p : impl->dev) cudaFree(p);
    for (void *p : impl->host) cudaFreeHost(p);
    delete impl;
}

bool SeedDiagGpu::available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

size_t SeedDiagGpu::freeMemory() {
    return available() ? gpuFreeBytes() : 0;
}

bool SeedDiagGpu::gatherMode() const { return impl->gather; }
int SeedDiagGpu::gatherThreads() const { return impl->gather ? impl->gatherThreads : 0; }
size_t SeedDiagGpu::batchPairs() const { return impl->batch; }
size_t SeedDiagGpu::deviceBytes() const { return impl->bytes; }

bool SeedDiagGpu::init(const PackedNt &packed, size_t budget, size_t batchPairs, bool forceGather, int gatherThreads,
                       std::string &err) {
    impl->packed = &packed;
    impl->gatherThreads = std::max(1, gatherThreads);
    const size_t n = packed.size();
    const size_t perPair = 2 * sizeof(uint32_t) + sizeof(int16_t) + sizeof(uint8_t);
    const size_t residentBytes = (packed.codeWords().size() + packed.badWords().size()) * sizeof(uint64_t) +
                                 3 * (n + 1) * sizeof(size_t);
    // resident when everything fits next to two full pair buffers; gather otherwise, halving the batch until two
    // slots (pairs, offsets for up to 2 sequences per pair, and at least the longest sequence's words) fit
    size_t batch = std::max<size_t>(1024, batchPairs);
    impl->gather = forceGather || residentBytes + 2 * batch * perPair > budget;
    size_t seqCapBytes = 0, capSeqs = 0;
    if (impl->gather) {
        size_t longest = 0;
        for (size_t id = 0; id < n; id++) {
            longest = std::max(longest, (packed.codeOffsets()[id + 1] - packed.codeOffsets()[id] +
                                         packed.badOffsets()[id + 1] - packed.badOffsets()[id]) * sizeof(uint64_t));
        }
        while (true) {
            capSeqs = 2 * batch;
            const size_t fixed = batch * perPair + 3 * (capSeqs + 1) * sizeof(size_t);
            // a slot never needs more words than the whole set, nor (on average) far more than its share of it
            if (budget > 2 * fixed && (budget - 2 * fixed) / 2 >= 3 * longest + (1 << 20)) {
                seqCapBytes = std::min((budget - 2 * fixed) / 2,
                                       (packed.codeWords().size() + packed.badWords().size()) * sizeof(uint64_t) + 3 * longest);
                impl->bytes = 2 * (fixed + seqCapBytes);
                break;
            }
            if (batch <= 1024) {
                err = "device budget " + std::to_string(budget >> 20) + " MB too small for the gather mode";
                return false;
            }
            batch /= 2;
        }
    } else {
        impl->bytes = residentBytes + 2 * batch * perPair;
    }
    impl->batch = batch;
    const size_t freeB = freeMemory();
    if (impl->bytes > freeB / 2) {
        err = "needs " + std::to_string(impl->bytes >> 20) + " MB of device memory, more than half of the " +
              std::to_string(freeB >> 20) + " MB free";
        return false;
    }

    uint32_t table[256];
    for (int m = 0; m < 256; m++) {
        int sum = 0, pre = 0, cur = 0, seg = 0, suf = 0, s = 0;
        for (int t = 0; t < 8; t++) {
            const int x = ((m >> t) & 1) ? 1 : -1;
            sum += x;
            pre = std::max(pre, sum);
            cur = std::max(0, cur + x);
            seg = std::max(seg, cur);
        }
        for (int t = 7; t >= 0; t--) {
            s += ((m >> t) & 1) ? 1 : -1;
            suf = std::max(suf, s);
        }
        table[m] = uint32_t(uint8_t(int8_t(sum))) | (uint32_t(uint8_t(int8_t(pre))) << 8) |
                   (uint32_t(uint8_t(int8_t(suf))) << 16) | (uint32_t(uint8_t(int8_t(seg))) << 24);
    }
    if (!cudaOk(cudaMemcpyToSymbol(kTable, table, sizeof(table)), "cudaMemcpyToSymbol", err)) return false;
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    impl->grid = std::max(1, sms) * 32;

    if (!impl->gather) {
        uint64_t *code, *bad;
        size_t *codeOff, *badOff, *len;
        if (!devAlloc(code, packed.codeWords().size(), impl->dev, err) || !devAlloc(bad, packed.badWords().size(), impl->dev, err) ||
            !devAlloc(codeOff, n + 1, impl->dev, err) || !devAlloc(badOff, n + 1, impl->dev, err) || !devAlloc(len, n, impl->dev, err) ||
            !cudaOk(cudaMemcpy(code, packed.codeWords().data(), packed.codeWords().size() * 8, cudaMemcpyHostToDevice), "copy", err) ||
            !cudaOk(cudaMemcpy(bad, packed.badWords().data(), packed.badWords().size() * 8, cudaMemcpyHostToDevice), "copy", err) ||
            !cudaOk(cudaMemcpy(codeOff, packed.codeOffsets().data(), (n + 1) * sizeof(size_t), cudaMemcpyHostToDevice), "copy", err) ||
            !cudaOk(cudaMemcpy(badOff, packed.badOffsets().data(), (n + 1) * sizeof(size_t), cudaMemcpyHostToDevice), "copy", err) ||
            !cudaOk(cudaMemcpy(len, packed.lengths().data(), n * sizeof(size_t), cudaMemcpyHostToDevice), "copy", err)) {
            return false;
        }
        impl->all = Seqs{code, bad, codeOff, badOff, len};
    }
    for (Impl::Slot &s : impl->slot) {
        const size_t b = impl->batch;
        if (!cudaOk(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "cudaStreamCreate", err) ||
            !hostAlloc(s.hC, b, impl->host, err) || !hostAlloc(s.hM, b, impl->host, err) || !hostAlloc(s.hD, b, impl->host, err) ||
            !hostAlloc(s.hPass, b, impl->host, err) || !devAlloc(s.dC, b, impl->dev, err) || !devAlloc(s.dM, b, impl->dev, err) ||
            !devAlloc(s.dD, b, impl->dev, err) || !devAlloc(s.dPass, b, impl->dev, err)) {
            return false;
        }
        if (impl->gather) {
            // packed words: code and bad words in a 2 : 1 ratio
            s.capCode = seqCapBytes * 2 / 3 / sizeof(uint64_t);
            s.capBad = seqCapBytes / 3 / sizeof(uint64_t);
            s.capSeqs = capSeqs;
            if (!hostAlloc(s.hCode, s.capCode, impl->host, err) || !hostAlloc(s.hBad, s.capBad, impl->host, err) ||
                !hostAlloc(s.hCodeOff, capSeqs + 1, impl->host, err) || !hostAlloc(s.hBadOff, capSeqs + 1, impl->host, err) ||
                !hostAlloc(s.hLen, capSeqs, impl->host, err) || !devAlloc(s.dCode, s.capCode, impl->dev, err) ||
                !devAlloc(s.dBad, s.capBad, impl->dev, err) || !devAlloc(s.dCodeOff, capSeqs + 1, impl->dev, err) ||
                !devAlloc(s.dBadOff, capSeqs + 1, impl->dev, err) || !devAlloc(s.dLen, capSeqs, impl->dev, err)) {
                return false;
            }
        }
    }
    return true;
}

size_t SeedDiagGpu::submit(int si, const uint32_t *center, const uint32_t *member, const int16_t *diag, size_t n,
                           int minScore, std::string &err) {
    Impl::Slot &s = impl->slot[si];
    n = std::min(n, impl->batch);
    size_t accepted = n;
    Seqs seqs = impl->all;
    if (!impl->gather) {
        memcpy(s.hC, center, n * sizeof(uint32_t));
        memcpy(s.hM, member, n * sizeof(uint32_t));
        memcpy(s.hD, diag, n * sizeof(int16_t));
    } else {
        // chunks filled by gatherThreads threads at once: pass 1 sizes each chunk, prefix sums place them (and decide how
        // many pairs fit the slot), pass 2 copies. A pair adds its member, and its center when a center run (or the
        // chunk) starts at it; pairs come grouped by center, so centers are copied about once, members once per pair.
        const PackedNt &p = *impl->packed;
        int T = static_cast<int>(std::max<size_t>(1, std::min<size_t>(impl->gatherThreads, (n + 4095) / 4096)));
        std::vector<size_t> cs(T + 1);
        for (int t = 0; t <= T; t++) cs[t] = n * t / T;
        struct Need { size_t s = 0, c = 0, b = 0; };
        auto pairNeed = [&](size_t k, size_t chunkStart, Need &x) {
            const uint32_t m = member[k] & ~REVERSE;
            x.s += 1;
            x.c += p.codeOffsets()[m + 1] - p.codeOffsets()[m];
            x.b += p.badOffsets()[m + 1] - p.badOffsets()[m];
            if (k == chunkStart || center[k] != center[k - 1]) {
                const uint32_t c = center[k];
                x.s += 1;
                x.c += p.codeOffsets()[c + 1] - p.codeOffsets()[c];
                x.b += p.badOffsets()[c + 1] - p.badOffsets()[c];
            }
        };
        auto fits = [&](const Need &x) { return x.s <= s.capSeqs && x.c <= s.capCode && x.b <= s.capBad; };
        auto parallel = [&](int nt, const std::function<void(int)> &f) {
            std::vector<std::thread> helpers;
            for (int t = 1; t < nt; t++) helpers.emplace_back(f, t);
            f(0);
            for (std::thread &h : helpers) h.join();
        };
        std::vector<Need> sum(T), base(T);
        parallel(T, [&](int t) {
            Need x;
            for (size_t k = cs[t]; k < cs[t + 1]; k++) pairNeed(k, cs[t], x);
            sum[t] = x;
        });
        Need acc;
        for (int t = 0; t < T; t++) {
            base[t] = acc;
            Need next{acc.s + sum[t].s, acc.c + sum[t].c, acc.b + sum[t].b};
            if (fits(next)) {
                acc = next;
                continue;
            }
            // the slot fills inside chunk t: keep its pairs up to there
            size_t k = cs[t];
            for (; k < cs[t + 1]; k++) {
                Need x = acc;
                pairNeed(k, cs[t], x);
                if (!fits(x)) break;
                acc = x;
            }
            cs[t + 1] = k;
            T = t + 1;
            accepted = k;
            break;
        }
        if (accepted == 0) {
            err = "a single pair's sequences exceed the gather buffer";
            return SIZE_MAX;
        }
        parallel(T, [&](int t) {
            size_t ns = base[t].s, nc = base[t].c, nb = base[t].b;
            auto put = [&](uint32_t id) {
                const size_t wc = p.codeOffsets()[id + 1] - p.codeOffsets()[id], wb = p.badOffsets()[id + 1] - p.badOffsets()[id];
                memcpy(s.hCode + nc, p.codeWords().data() + p.codeOffsets()[id], wc * sizeof(uint64_t));
                memcpy(s.hBad + nb, p.badWords().data() + p.badOffsets()[id], wb * sizeof(uint64_t));
                s.hCodeOff[ns] = nc;
                s.hBadOff[ns] = nb;
                s.hLen[ns] = p.lengths()[id];
                nc += wc;
                nb += wb;
                return static_cast<uint32_t>(ns++);
            };
            uint32_t cl = 0;
            for (size_t k = cs[t]; k < cs[t + 1]; k++) {
                if (k == cs[t] || center[k] != center[k - 1]) cl = put(center[k]);
                const uint32_t ml = put(member[k] & ~REVERSE);
                s.hC[k] = cl;
                s.hM[k] = ml | (member[k] & REVERSE);
                s.hD[k] = diag[k];
            }
        });
        const size_t nSeq = acc.s, nCode = acc.c, nBad = acc.b;
        s.hCodeOff[nSeq] = nCode;
        s.hBadOff[nSeq] = nBad;
        if (!cudaOk(cudaMemcpyAsync(s.dCode, s.hCode, nCode * sizeof(uint64_t), cudaMemcpyHostToDevice, s.stream), "copy", err) ||
            !cudaOk(cudaMemcpyAsync(s.dBad, s.hBad, nBad * sizeof(uint64_t), cudaMemcpyHostToDevice, s.stream), "copy", err) ||
            !cudaOk(cudaMemcpyAsync(s.dCodeOff, s.hCodeOff, (nSeq + 1) * sizeof(size_t), cudaMemcpyHostToDevice, s.stream), "copy", err) ||
            !cudaOk(cudaMemcpyAsync(s.dBadOff, s.hBadOff, (nSeq + 1) * sizeof(size_t), cudaMemcpyHostToDevice, s.stream), "copy", err) ||
            !cudaOk(cudaMemcpyAsync(s.dLen, s.hLen, nSeq * sizeof(size_t), cudaMemcpyHostToDevice, s.stream), "copy", err)) {
            return SIZE_MAX;
        }
        seqs = Seqs{s.dCode, s.dBad, s.dCodeOff, s.dBadOff, s.dLen};
    }
    s.n = accepted;
    if (accepted == 0) return 0;
    if (!cudaOk(cudaMemcpyAsync(s.dC, s.hC, accepted * sizeof(uint32_t), cudaMemcpyHostToDevice, s.stream), "copy", err) ||
        !cudaOk(cudaMemcpyAsync(s.dM, s.hM, accepted * sizeof(uint32_t), cudaMemcpyHostToDevice, s.stream), "copy", err) ||
        !cudaOk(cudaMemcpyAsync(s.dD, s.hD, accepted * sizeof(int16_t), cudaMemcpyHostToDevice, s.stream), "copy", err)) {
        return SIZE_MAX;
    }
    const int grid = static_cast<int>(std::max<size_t>(1, std::min<size_t>(impl->grid, (accepted + 255) / 256)));
    seedDiagKernel<<<grid, 256, 0, s.stream>>>(seqs, s.dC, s.dM, s.dD, accepted, minScore, s.dPass);
    if (!cudaOk(cudaGetLastError(), "kernel launch", err) ||
        !cudaOk(cudaMemcpyAsync(s.hPass, s.dPass, accepted, cudaMemcpyDeviceToHost, s.stream), "copy back", err)) {
        return SIZE_MAX;
    }
    return accepted;
}

bool SeedDiagGpu::collect(int si, uint8_t *pass, std::string &err) {
    Impl::Slot &s = impl->slot[si];
    if (!cudaOk(cudaStreamSynchronize(s.stream), "kernel", err)) return false;
    memcpy(pass, s.hPass, s.n);
    s.n = 0;
    return true;
}
