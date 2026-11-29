// One hash range of linclust k-mer records on the GPU (see KmerGpu.h). The record order comes from stable radix sorts
// of a permutation (LSD: strand bit, position, 64-bit key, length descending, k-mer without the strand bit: a total
// order, the reverse strand first among otherwise equal records), the k-mer groups
// from a flag + select; assignGroup runs one thread per group and mirrors kmermatcher.cpp's assignGroup (nucleotide
// branch, no sequence weights) step by step, including the center swap and the adjacency marks it leaves behind.

#include "KmerGpu.h"

#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <cuda_runtime.h>

#include "GpuMem.h"

#include <algorithm>
#include <climits>
#include <vector>

namespace {

const uint64_t STRAND = 1ull << 63;

struct Recs {
    uint64_t *kmer;
    uint64_t *id;
    int32_t *pos, *len;
    int16_t *count;
    uint64_t *adj;
};

__device__ __forceinline__ unsigned adjAt(uint64_t a, int j) { return static_cast<unsigned>((a >> (8 * j)) & 0xFF); }

// Util::canBeCovered (Parameters::COV_MODE_*: 0 bidirectional, 1 target, 2 query, 3 / 4 length query / target,
// 5 length shorter)
__device__ bool canBeCovered(float covThr, int covMode, float qL, float tL) {
    switch (covMode) {
        case 0: return (qL / tL >= covThr) && (tL / qL >= covThr);
        case 2: return (tL / qL) >= covThr;
        case 1: return (qL / tL) >= covThr;
        case 3: return ((tL / qL) >= covThr) && (tL / qL) <= 1.0f;
        case 4: return ((qL / tL) >= covThr) && (qL / tL) <= 1.0f;
        case 5: return (fminf(tL, qL) / fmaxf(tL, qL)) >= covThr;
        default: return true;
    }
}

struct AssignP {
    float covThr;
    int covMode;
    int includeOnlyExtendable;
    int includeAdjacency;
    int alphabet;
};
__constant__ AssignP kP;
__constant__ short kSub[64 * 64];

__device__ __forceinline__ void swapRec(Recs r, size_t a, size_t b) {
    uint64_t k = r.kmer[a]; r.kmer[a] = r.kmer[b]; r.kmer[b] = k;
    uint64_t i = r.id[a]; r.id[a] = r.id[b]; r.id[b] = i;
    int32_t p = r.pos[a]; r.pos[a] = r.pos[b]; r.pos[b] = p;
    int32_t l = r.len[a]; r.len[a] = r.len[b]; r.len[b] = l;
    int16_t c = r.count[a]; r.count[a] = r.count[b]; r.count[b] = c;
    uint64_t d = r.adj[a]; r.adj[a] = r.adj[b]; r.adj[b] = d;
}

__global__ void assignKernel(Recs r, const uint32_t *groupStart, const uint32_t *numGroups, int mode, int setup,
                             unsigned long long *writePos, uint64_t *outRep, uint64_t *outId, int32_t *outDiag,
                             int32_t *outLenDiff, uint8_t *inc) {
    const uint32_t groups = *numGroups;
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x) {
        const size_t s = groupStart[g], e = groupStart[g + 1];
        const uint64_t repKey0 = r.id[s];
        // phase 1: the mode's center to the front of the group
        if (mode == KmerGpu::ADJACENT && kP.includeAdjacency) {
            const uint64_t a0 = r.adj[s];
            if (adjAt(a0, 0) != 0xFF) {
                size_t best = s;
                int minScore = INT_MAX;
                for (size_t i = s; i < e; i++) {
                    if (r.id[i] == repKey0) r.adj[i] |= 0xFFull;   // setAdjacentSeq(0, UCHAR_MAX)
                    const uint64_t a = r.adj[i];
                    if (adjAt(a, 0) != 0xFF) {
                        int sc = 0;
                        for (int j = 0; j < 6; j++) sc += kSub[adjAt(a0, j) * kP.alphabet + adjAt(a, j)];
                        if (sc <= minScore) { minScore = sc; best = i; }
                    }
                }
                if (best != s && adjAt(r.adj[best], 0) != 0xFF) swapRec(r, best, s);
            }
        } else if (mode == KmerGpu::COUNT_TABLE) {
            size_t best = s;
            int maxCount = -1;
            for (size_t i = s + 1; i < e; i++) {
                if (r.id[i] != repKey0) {
                    const int c = r.count[i];
                    if (c >= maxCount && (kP.includeAdjacency == 0 || adjAt(r.adj[i], 0) != 0xFF)) { maxCount = c; best = i; }
                }
            }
            if (best != s && (kP.includeAdjacency == 0 || adjAt(r.adj[best], 0) != 0xFF)) swapRec(r, best, s);
        }
        // phase 2: members to the center
        if (mode == KmerGpu::ADJACENT && kP.includeAdjacency && adjAt(r.adj[s], 0) == 0xFF) continue;
        if (e - s <= 1) continue;   // a lone k-mer pairs nothing
        const uint64_t repKey = r.id[s];
        const bool repIsReverse = (r.kmer[s] & STRAND) == 0;
        const uint64_t repSeqId = repIsReverse ? (repKey & ~STRAND) : (repKey | STRAND);
        const int queryLen = r.len[s], repPos = r.pos[s];
        auto pairOf = [&](size_t i, uint64_t &rId, int &diagonal) {
            const bool targetIsReverse = (r.kmer[i] & STRAND) == 0;
            const int targetLen = r.len[i], tPos = r.pos[i];
            int queryPos, targetPos;
            bool queryNeedsToBeRev;
            if (repIsReverse && !targetIsReverse) {
                queryPos = repPos; targetPos = tPos; queryNeedsToBeRev = true;
            } else if (repIsReverse && targetIsReverse) {
                queryPos = (queryLen - 1) - repPos; targetPos = (targetLen - 1) - tPos; queryNeedsToBeRev = false;
            } else if (!repIsReverse && targetIsReverse) {
                queryPos = (queryLen - 1) - repPos; targetPos = (targetLen - 1) - tPos; queryNeedsToBeRev = true;
            } else {
                queryPos = repPos; targetPos = tPos; queryNeedsToBeRev = false;
            }
            diagonal = queryPos - targetPos;
            rId = queryNeedsToBeRev ? (repSeqId & ~STRAND) : (repSeqId | STRAND);
            const bool canBeExtended = (diagonal < 0) || (diagonal > (queryLen - targetLen));
            const bool cover = canBeCovered(kP.covThr, kP.covMode, static_cast<float>(queryLen), static_cast<float>(targetLen));
            return (kP.includeOnlyExtendable == 0 && cover) || (canBeExtended && kP.includeOnlyExtendable != 0);
        };
        if (setup) {
            for (size_t i = s; i < e; i++) {
                uint64_t rId;
                int diagonal;
                inc[i] = pairOf(i, rId, diagonal) ? 1 : 0;
            }
            continue;
        }
        unsigned long long n = 0;
        for (size_t i = s; i < e; i++) {
            uint64_t rId;
            int diagonal;
            n += pairOf(i, rId, diagonal);
        }
        if (n == 0) continue;
        unsigned long long w = atomicAdd(writePos, n);
        for (size_t i = s; i < e; i++) {
            uint64_t rId;
            int diagonal;
            if (pairOf(i, rId, diagonal)) {
                outRep[w] = rId;
                outId[w] = r.id[i];
                outDiag[w] = diagonal;
                outLenDiff[w] = queryLen - r.len[i];
                w++;
            }
        }
    }
}

__global__ void iotaKernel(uint32_t *p, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        p[i] = static_cast<uint32_t>(i);
}

// sort keys through the current permutation
__global__ void keyStrand(const uint64_t *kmer, uint64_t *key, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        key[i] = kmer[i] >> 63;
}
__global__ void keyPos(const uint32_t *perm, const int32_t *pos, uint64_t *key, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        key[i] = static_cast<uint32_t>(pos[perm[i]]);
}
__global__ void keyId(const uint32_t *perm, const uint64_t *id, uint64_t *key, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        key[i] = id[perm[i]];
}
__global__ void keyLenDesc(const uint32_t *perm, const int32_t *len, uint64_t *key, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        key[i] = 0xFFFFFFFFull - static_cast<uint32_t>(len[perm[i]]);
}
__global__ void keyKmer(const uint32_t *perm, const uint64_t *kmer, uint64_t *key, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        key[i] = kmer[perm[i]] & ~STRAND;
}
__global__ void keyDiag(const uint32_t *perm, const int32_t *diag, uint64_t *key, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        key[i] = static_cast<uint32_t>(diag[perm[i]]) ^ 0x80000000u;
}
__global__ void keyRep(const uint32_t *perm, const uint64_t *rep, uint64_t *key, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        key[i] = rep[perm[i]] & ~STRAND;
}

template <typename V>
__global__ void gather(const uint32_t *perm, const V *in, V *out, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = in[perm[i]];
}

__global__ void groupFlags(const uint64_t *kmer, uint8_t *flag, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        flag[i] = (i == 0 || ((kmer[i] | STRAND) != (kmer[i - 1] | STRAND))) ? 1 : 0;
}

// increments back to the upload order: out[perm[i]] = in[i]
__global__ void scatterBack(const uint32_t *perm, const uint8_t *in, uint8_t *out, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[perm[i]] = in[i];
}

__global__ void setEnd(uint32_t *groupStart, const uint32_t *numGroups, uint32_t n) { groupStart[*numGroups] = n; }

bool cudaOk(cudaError_t e, const char *what, std::string &err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

struct KmerGpu::Impl {
    Params p;
    size_t cap = 0, n = 0, pairs = 0;
    int grid = 0;
    Recs a{}, b{};                         // records and their gather target
    uint32_t *perm = nullptr, *perm2 = nullptr;
    uint64_t *key = nullptr, *key2 = nullptr;
    uint32_t *groupStart = nullptr, *numGroups = nullptr;
    uint8_t *flag = nullptr, *inc = nullptr;
    uint64_t *rep = nullptr, *rep2 = nullptr;
    uint64_t *pid = nullptr, *pid2 = nullptr;
    int32_t *diag = nullptr, *diag2 = nullptr, *ld = nullptr, *ld2 = nullptr;
    unsigned long long *writePos = nullptr;
    void *temp = nullptr;
    size_t tempBytes = 0;
    std::vector<void *> owned;

    template <typename V>
    bool alloc(V *&ptr, size_t count, std::string &err) {
        if (!cudaOk(cudaMalloc(&ptr, std::max<size_t>(1, count) * sizeof(V)), "cudaMalloc", err)) return false;
        owned.push_back(ptr);
        return true;
    }

    // stable sort of perm (n entries) by key (bits [0, endBit)), result back in perm / key
    bool sortPerm(size_t count, int endBit, std::string &err) {
        size_t bytes = tempBytes;
        if (!cudaOk(cub::DeviceRadixSort::SortPairs(temp, bytes, key, key2, perm, perm2, static_cast<int64_t>(count), 0, endBit),
                    "radix sort", err)) {
            return false;
        }
        std::swap(key, key2);
        std::swap(perm, perm2);
        return true;
    }
};

KmerGpu::KmerGpu() : impl(new Impl) {}

KmerGpu::~KmerGpu() {
    for (void *ptr : impl->owned) cudaFree(ptr);
    delete impl;
}

bool KmerGpu::available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

size_t KmerGpu::capacity() const { return impl->cap; }

bool KmerGpu::init(const Params &params, size_t budget, std::string &err) {
    impl->p = params;
    if (params.includeAdjacency && (params.alphabet < 1 || params.alphabet > 64)) {
        err = "adjacency alphabet of " + std::to_string(params.alphabet) + " letters (up to 64)";
        return false;
    }
    const size_t freeB = gpuFreeBytes();
    budget = std::min(budget, freeB / 2);
    // per record: records x 2 (34 B each), permutations, keys, group starts, flags, increments, pairs x 2 (center,
    // member, diagonal, length difference); plus the radix sort's temporary storage, sized for the capacity below
    const size_t perRecord = 2 * 34 + 2 * 4 + 2 * 8 + 4 + 1 + 1 + 2 * (8 + 8 + 4 + 4);
    size_t cap = budget / (perRecord + 24);
    cap = std::min<size_t>(cap, static_cast<size_t>(UINT32_MAX) - 1);
    if (cap < 1024) { err = "device budget " + std::to_string(budget >> 20) + " MB too small"; return false; }
    size_t sortBytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, impl->key, impl->key2, impl->perm, impl->perm2, static_cast<int64_t>(cap));
    size_t selectBytes = 0;
    cub::DeviceSelect::Flagged(nullptr, selectBytes, thrust::counting_iterator<uint32_t>(0), impl->flag, impl->groupStart,
                               impl->numGroups, static_cast<int64_t>(cap));
    impl->tempBytes = std::max(sortBytes, selectBytes);
    Impl &m = *impl;
    if (!m.alloc(m.a.kmer, cap, err) || !m.alloc(m.a.id, cap, err) || !m.alloc(m.a.pos, cap, err) || !m.alloc(m.a.len, cap, err) ||
        !m.alloc(m.a.count, cap, err) || !m.alloc(m.a.adj, cap, err) || !m.alloc(m.b.kmer, cap, err) || !m.alloc(m.b.id, cap, err) ||
        !m.alloc(m.b.pos, cap, err) || !m.alloc(m.b.len, cap, err) || !m.alloc(m.b.count, cap, err) || !m.alloc(m.b.adj, cap, err) ||
        !m.alloc(m.perm, cap, err) || !m.alloc(m.perm2, cap, err) || !m.alloc(m.key, cap, err) || !m.alloc(m.key2, cap, err) ||
        !m.alloc(m.groupStart, cap + 1, err) || !m.alloc(m.numGroups, 1, err) || !m.alloc(m.flag, cap, err) ||
        !m.alloc(m.inc, cap, err) || !m.alloc(m.rep, cap, err) || !m.alloc(m.rep2, cap, err) || !m.alloc(m.pid, cap, err) ||
        !m.alloc(m.pid2, cap, err) || !m.alloc(m.diag, cap, err) || !m.alloc(m.diag2, cap, err) ||
        !m.alloc(m.ld, cap, err) || !m.alloc(m.ld2, cap, err) ||
        !m.alloc(m.writePos, 1, err)) {
        return false;
    }
    if (!cudaOk(cudaMalloc(&m.temp, std::max<size_t>(1, m.tempBytes)), "cudaMalloc", err)) return false;
    m.owned.push_back(m.temp);
    AssignP ap{params.covThr, params.covMode, params.includeOnlyExtendable ? 1 : 0, params.includeAdjacency ? 1 : 0,
               std::max(1, params.alphabet)};
    std::vector<short> sub(64 * 64, 0);
    if (params.includeAdjacency) {
        for (int x = 0; x < params.alphabet; x++) {
            for (int y = 0; y < params.alphabet; y++) sub[x * params.alphabet + y] = params.subMatrix[x * params.alphabet + y];
        }
    }
    if (!cudaOk(cudaMemcpyToSymbol(kP, &ap, sizeof(ap)), "cudaMemcpyToSymbol", err) ||
        !cudaOk(cudaMemcpyToSymbol(kSub, sub.data(), sub.size() * sizeof(short)), "cudaMemcpyToSymbol", err)) {
        return false;
    }
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    m.grid = std::max(1, sms) * 16;
    m.cap = cap;
    return true;
}

bool KmerGpu::load(const uint64_t *kmer, const uint64_t *id, const int32_t *pos, const int32_t *len, const int16_t *count,
                   const uint64_t *adj, size_t n, std::string &err) {
    Impl &m = *impl;
    if (n > m.cap) { err = "range of " + std::to_string(n) + " records over the capacity " + std::to_string(m.cap); return false; }
    m.n = n;
    if (n == 0) return true;
    if (!cudaOk(cudaMemcpy(m.b.kmer, kmer, n * 8, cudaMemcpyHostToDevice), "copy", err) ||
        !cudaOk(cudaMemcpy(m.b.id, id, n * 8, cudaMemcpyHostToDevice), "copy", err) ||
        !cudaOk(cudaMemcpy(m.b.pos, pos, n * 4, cudaMemcpyHostToDevice), "copy", err) ||
        !cudaOk(cudaMemcpy(m.b.len, len, n * 4, cudaMemcpyHostToDevice), "copy", err) ||
        !cudaOk(cudaMemcpy(m.b.count, count, n * 2, cudaMemcpyHostToDevice), "copy", err) ||
        !cudaOk(cudaMemcpy(m.b.adj, adj, n * 8, cudaMemcpyHostToDevice), "copy", err)) {
        return false;
    }
    const int grid = static_cast<int>(std::min<size_t>(m.grid, (n + 255) / 256));
    // order: k-mer (strand bit ignored), length descending, key, position, strand (LSD, stable passes)
    iotaKernel<<<grid, 256>>>(m.perm, n);
    keyStrand<<<grid, 256>>>(m.b.kmer, m.key, n);
    if (!m.sortPerm(n, 1, err)) return false;
    keyPos<<<grid, 256>>>(m.perm, m.b.pos, m.key, n);
    if (!m.sortPerm(n, 32, err)) return false;
    keyId<<<grid, 256>>>(m.perm, m.b.id, m.key, n);
    if (!m.sortPerm(n, 64, err)) return false;
    keyLenDesc<<<grid, 256>>>(m.perm, m.b.len, m.key, n);
    if (!m.sortPerm(n, 32, err)) return false;
    keyKmer<<<grid, 256>>>(m.perm, m.b.kmer, m.key, n);
    if (!m.sortPerm(n, 63, err)) return false;
    gather<<<grid, 256>>>(m.perm, m.b.kmer, m.a.kmer, n);
    gather<<<grid, 256>>>(m.perm, m.b.id, m.a.id, n);
    gather<<<grid, 256>>>(m.perm, m.b.pos, m.a.pos, n);
    gather<<<grid, 256>>>(m.perm, m.b.len, m.a.len, n);
    gather<<<grid, 256>>>(m.perm, m.b.count, m.a.count, n);
    gather<<<grid, 256>>>(m.perm, m.b.adj, m.a.adj, n);
    // k-mer groups
    groupFlags<<<grid, 256>>>(m.a.kmer, m.flag, n);
    size_t bytes = m.tempBytes;
    if (!cudaOk(cub::DeviceSelect::Flagged(m.temp, bytes, thrust::counting_iterator<uint32_t>(0), m.flag, m.groupStart,
                                           m.numGroups, static_cast<int64_t>(n)), "select", err)) {
        return false;
    }
    setEnd<<<1, 1>>>(m.groupStart, m.numGroups, static_cast<uint32_t>(n));
    return cudaOk(cudaGetLastError(), "kernel", err) && cudaOk(cudaDeviceSynchronize(), "load", err);
}

bool KmerGpu::assign(Mode mode, bool setupCountTable, size_t &pairs, uint8_t *increments, std::string &err) {
    Impl &m = *impl;
    pairs = 0;
    m.pairs = 0;
    if (m.n == 0) return true;
    if (!cudaOk(cudaMemset(m.writePos, 0, sizeof(unsigned long long)), "memset", err)) return false;
    if (setupCountTable && !cudaOk(cudaMemset(m.inc, 0, m.n), "memset", err)) return false;
    assignKernel<<<m.grid, 128>>>(m.a, m.groupStart, m.numGroups, static_cast<int>(mode), setupCountTable ? 1 : 0, m.writePos,
                                  m.rep2, m.pid2, m.diag2, m.ld2, m.inc);
    if (!cudaOk(cudaGetLastError(), "assign kernel", err) || !cudaOk(cudaDeviceSynchronize(), "assign", err)) return false;
    if (setupCountTable) {
        // the permutation of the load is still in perm (no pair sort since): increments in the caller's record order
        const int grid = static_cast<int>(std::min<size_t>(m.grid, (m.n + 255) / 256));
        scatterBack<<<grid, 256>>>(m.perm, m.inc, m.flag, m.n);
        return cudaOk(cudaGetLastError(), "kernel", err) &&
               cudaOk(cudaMemcpy(increments, m.flag, m.n, cudaMemcpyDeviceToHost), "copy back", err);
    }
    unsigned long long w = 0;
    if (!cudaOk(cudaMemcpy(&w, m.writePos, sizeof(w), cudaMemcpyDeviceToHost), "copy back", err)) return false;
    pairs = m.pairs = static_cast<size_t>(w);
    if (w == 0) return true;
    // order: center (strand bit ignored), then member key, then diagonal (signed)
    const size_t n = m.pairs;
    const int grid = static_cast<int>(std::min<size_t>(m.grid, (n + 255) / 256));
    iotaKernel<<<grid, 256>>>(m.perm, n);
    keyDiag<<<grid, 256>>>(m.perm, m.diag2, m.key, n);
    if (!m.sortPerm(n, 32, err)) return false;
    keyId<<<grid, 256>>>(m.perm, m.pid2, m.key, n);
    if (!m.sortPerm(n, 64, err)) return false;
    keyRep<<<grid, 256>>>(m.perm, m.rep2, m.key, n);
    if (!m.sortPerm(n, 63, err)) return false;
    gather<<<grid, 256>>>(m.perm, m.rep2, m.rep, n);
    gather<<<grid, 256>>>(m.perm, m.pid2, m.pid, n);
    gather<<<grid, 256>>>(m.perm, m.diag2, m.diag, n);
    gather<<<grid, 256>>>(m.perm, m.ld2, m.ld, n);
    return cudaOk(cudaGetLastError(), "kernel", err) && cudaOk(cudaDeviceSynchronize(), "pair sort", err);
}

bool KmerGpu::pairsToHost(uint64_t *rep, uint64_t *id, int32_t *diagonal, int32_t *lenDiff, std::string &err) {
    Impl &m = *impl;
    const size_t n = m.pairs;
    if (n == 0) return true;
    return cudaOk(cudaMemcpy(rep, m.rep, n * 8, cudaMemcpyDeviceToHost), "copy back", err) &&
           cudaOk(cudaMemcpy(id, m.pid, n * 8, cudaMemcpyDeviceToHost), "copy back", err) &&
           cudaOk(cudaMemcpy(diagonal, m.diag, n * 4, cudaMemcpyDeviceToHost), "copy back", err) &&
           (lenDiff == nullptr || cudaOk(cudaMemcpy(lenDiff, m.ld, n * 4, cudaMemcpyDeviceToHost), "copy back", err));
}
