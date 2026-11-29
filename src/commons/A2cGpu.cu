// align2clust's first-level pair decision on the GPU (see A2cGpu.h). One thread per pair; each step mirrors the CPU
// code it replaces: DistanceCalculator::computeUngappedAlignment / ungappedAlignmentByDiagonal /
// computeSubstitutionStartEndDistance, BlockAligner::ungappedAlign, SmithWaterman::computeCov, Util::canBeCovered /
// hasCoverage / computeSeqId, countNucIdentitiesUngapped and Align2clust's gate and 3-match seed search.

#include "A2cGpu.h"

#include <cuda_runtime.h>

#include "GpuMem.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

const int S = A2cGpu::STATES;

struct Seqs {
    const uint64_t *code, *bad;
    const size_t *codeOff, *badOff, *len;
    const int32_t *minScore;
    const int32_t *gateScore;   // nullptr: the score-per-column gate
};

struct Crit {
    float covThr;
    int covMode;
    float seqIdThr;
    int seqIdMode;
    int alnLenThr;
    float scorePerColThr;
    int ungappedOnly;
    int gated;
    int edgeToCpu;
};

__device__ __forceinline__ uint64_t codes32(const uint64_t *w, int len, int p) {
    if (p <= -32 || p >= len) return 0;
    const int q = p < 0 ? 0 : p;
    const int nw = (len + 31) / 32;
    const int wi = q >> 5;
    const int sh = 2 * (q & 31);
    uint64_t x = w[wi] >> sh;
    if (sh != 0 && wi + 1 < nw) x |= w[wi + 1] << (64 - sh);
    return p < 0 ? x << (2 * (-p)) : x;
}

__device__ __forceinline__ uint32_t bad32(const uint64_t *w, int len, int p) {
    if (p <= -32 || p >= len) return 0xFFFFFFFFu;
    const int q = p < 0 ? 0 : p;
    const int nw = (len + 63) / 64;
    const int wi = q >> 6;
    const int sh = q & 63;
    uint64_t x = w[wi] >> sh;
    if (sh > 32 && wi + 1 < nw) x |= w[wi + 1] << (64 - sh);
    uint32_t b = static_cast<uint32_t>(x);
    const int rest = len - q;
    if (rest < 32) b |= ~((uint32_t(1) << rest) - 1);
    if (p < 0) b = (b << (-p)) | ((uint32_t(1) << (-p)) - 1);
    return b;
}

__device__ __forceinline__ uint64_t rev2(uint64_t x) {
    x = __brevll(x);
    return ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
}

// a sequence, reverse-complemented when rev; state(i) = dinucleotide letter state of positions i, i + 1 (first
// nucleotide * 5 + second, 4 = not A C G T or outside), read through a cached 33-nucleotide window (positions are
// visited in increasing order, so the window moves 32 at a time)
struct Strand {
    const uint64_t *code, *bad;
    int len;
    bool rev;
    int base = INT_MIN;
    uint64_t c0, c1;   // codes of base .. base + 31 and base + 1 .. base + 32
    uint32_t b0, b1;   // their bad bits (outside the sequence: bad)
    __device__ __forceinline__ void window(int p, uint64_t &c, uint32_t &b) const {
        if (rev) {
            const int f = len - 32 - p;
            c = ~rev2(codes32(code, len, f));
            b = __brev(bad32(bad, len, f));
        } else {
            c = codes32(code, len, p);
            b = bad32(bad, len, p);
        }
    }
    __device__ __forceinline__ int state(int i) {
        if (i < base || i >= base + 32) {
            base = i;
            window(i, c0, b0);
            window(i + 1, c1, b1);
        }
        return stateAt(i);
    }
    // the same for positions visited in decreasing order (the window ends at i)
    __device__ __forceinline__ int stateBack(int i) {
        if (i < base || i >= base + 32) {
            base = i - 31;
            window(base, c0, b0);
            window(base + 1, c1, b1);
        }
        return stateAt(i);
    }
    __device__ __forceinline__ int stateAt(int i) const {
        const int j = i - base;
        const int a = ((b0 >> j) & 1) ? 4 : static_cast<int>((c0 >> (2 * j)) & 3);
        const int n = ((b1 >> j) & 1) ? 4 : static_cast<int>((c1 >> (2 * j)) & 3);
        return a * 5 + n;
    }
};

struct Local {
    int startPos, endPos;
    unsigned int score, diagonalLen, distToDiagonal;
    int diagonal;
};

__device__ __forceinline__ Local localDefault() { return Local{-1, -1, 0u, 0u, 0u, 0}; }

// computeSubstitutionStartEndDistance over q[qo + pos] vs t[to + pos], pos < length
__device__ void kadane(Strand &q, int qo, Strand &t, int to, unsigned int length, const int *score, Local &res) {
    int maxScore = 0, maxEndPos = 0, maxStartPos = 0, minPos = -1, sc = 0;
    for (unsigned int pos = 0; pos < length; pos++) {
        const int curr = score[q.state(qo + pos) * S + t.state(to + pos)];
        sc = curr + sc;
        const bool isMinScore = (sc <= 0);
        sc = isMinScore ? 0 : sc;
        minPos = isMinScore ? static_cast<int>(pos) : minPos;
        const bool isNewMaxScore = (sc > maxScore);
        maxEndPos = isNewMaxScore ? static_cast<int>(pos) : maxEndPos;
        maxStartPos = isNewMaxScore ? minPos + 1 : maxStartPos;
        maxScore = isNewMaxScore ? sc : maxScore;
    }
    res.score = static_cast<unsigned int>(maxScore);
    res.startPos = maxStartPos;
    res.endPos = maxEndPos;
}

// ungappedAlignmentByDiagonal, RESCORE_MODE_ALIGNMENT
__device__ Local byDiagonal(Strand &q, Strand &t, int diagonal, const int *score) {
    const unsigned int qL = q.len, tL = t.len;
    const unsigned int dist = static_cast<unsigned int>(abs(diagonal));
    Local res = localDefault();
    res.distToDiagonal = dist;
    res.diagonal = diagonal;
    if (diagonal >= 0 && dist < qL) {
        const unsigned int len = min(tL, qL - dist);
        res.diagonalLen = len;
        kadane(q, static_cast<int>(dist), t, 0, len, score, res);
    } else if (diagonal < 0 && dist < tL) {
        const unsigned int len = min(tL - dist, qL);
        res.diagonalLen = len;
        kadane(q, 0, t, static_cast<int>(dist), len, score, res);
    }
    return res;
}

__device__ __forceinline__ float computeCov(unsigned int s, unsigned int e, unsigned int len) {
    return (min(len, max(s, e)) - min(s, e) + 1) / static_cast<float>(len);
}

// Parameters::COV_MODE_*: 0 bidirectional, 1 target, 2 query, 3 length query, 4 length target, 5 length shorter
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

__device__ bool hasCoverage(float covThr, int covMode, float qCov, float tCov) {
    switch (covMode) {
        case 0: return (qCov >= covThr) && (tCov >= covThr);
        case 2: return qCov >= covThr;
        case 1: return tCov >= covThr;
        default: return true;
    }
}

__device__ float computeSeqId(int mode, int ids, int qL, int tL, int alnLen) {
    switch (mode) {
        case 1: return static_cast<float>(ids) / static_cast<float>(min(qL, tL));
        case 2: return static_cast<float>(ids) / static_cast<float>(max(qL, tL));
        case 0: return static_cast<float>(ids) / static_cast<float>(alnLen);
    }
    return 0.0f;
}

__constant__ int kScore[S * S];
__constant__ uint8_t kIdent[S * S];

// computeUngappedAlignment's best score (the stored diagonal and its 65536-shifted aliases), as classifyKernel
__device__ Local bestUngapped(Strand &q, Strand &t, unsigned short diag, const int *score) {
    Local best = localDefault();
    for (unsigned int dv = 1; dv <= 1 + static_cast<unsigned int>(t.len) / 32768; dv++) {
        const int real = static_cast<int>(-dv * 65536 + diag);
        const Local tmp = byDiagonal(q, t, real, score);
        if (tmp.score > best.score) best = tmp;
    }
    for (unsigned int dv = 0; dv <= static_cast<unsigned int>(q.len) / 65536; dv++) {
        const int real = static_cast<int>(dv * 65536 + diag);
        const Local tmp = byDiagonal(q, t, real, score);
        if (tmp.score > best.score) best = tmp;
    }
    return best;
}

__global__ void scoreKernel(Seqs s, const uint32_t *query, const uint32_t *target, const uint16_t *diagonal, size_t n,
                            int32_t *out) {
    __shared__ int score[S * S];
    for (int i = threadIdx.x; i < S * S; i += blockDim.x) score[i] = kScore[i];
    __syncthreads();
    for (size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; k < n;
         k += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t qi = query[k], tr = target[k];
        const uint32_t ti = tr & ~A2cGpu::REVERSE;
        Strand q{s.code + s.codeOff[qi], s.bad + s.badOff[qi], static_cast<int>(s.len[qi]), false};
        Strand t{s.code + s.codeOff[ti], s.bad + s.badOff[ti], static_cast<int>(s.len[ti]), (tr & A2cGpu::REVERSE) != 0};
        out[k] = static_cast<int32_t>(bestUngapped(q, t, diagonal[k], score).score);
    }
}

__global__ void classifyKernel(Seqs s, Crit c, const uint32_t *query, const uint32_t *target, const uint16_t *diagonal,
                               size_t n, uint8_t *cls, int32_t *seedQ, int32_t *seedT) {
    __shared__ int score[S * S];
    __shared__ uint8_t ident[S * S];
    for (int i = threadIdx.x; i < S * S; i += blockDim.x) {
        score[i] = kScore[i];
        ident[i] = kIdent[i];
    }
    __syncthreads();
    for (size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; k < n;
         k += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t qi = query[k], tr = target[k];
        const uint32_t ti = tr & ~A2cGpu::REVERSE;
        Strand q{s.code + s.codeOff[qi], s.bad + s.badOff[qi], static_cast<int>(s.len[qi]), false};
        Strand t{s.code + s.codeOff[ti], s.bad + s.badOff[ti], static_cast<int>(s.len[ti]), (tr & A2cGpu::REVERSE) != 0};
        uint8_t out = A2cGpu::REJECT;
        if (!canBeCovered(c.covThr, c.covMode, static_cast<float>(q.len), static_cast<float>(t.len))) {
            cls[k] = out;
            continue;
        }
        // computeUngappedAlignment: the stored diagonal and its 65536-shifted aliases
        const Local best = bestUngapped(q, t, diagonal[k], score);
        // BlockAligner::ungappedAlign
        const int dist = static_cast<int>(best.distToDiagonal);
        int qS, qE, tS, tE;
        if (best.diagonal >= 0) {
            qS = best.startPos + dist; qE = best.endPos + dist; tS = best.startPos; tE = best.endPos;
        } else {
            qS = best.startPos; qE = best.endPos; tS = best.startPos + dist; tE = best.endPos + dist;
        }
        const int alnLen = (qE - qS) + 1;
        const float qCov = computeCov(qS, qE, q.len), tCov = computeCov(tS, tE, t.len);
        // Align2clust's criteria; the E-value test as the query's minimum score
        const bool hasEvalue = static_cast<int64_t>(best.score) >= s.minScore[qi];
        const bool hasAlnLen = alnLen >= c.alnLenThr;
        const bool cov = hasCoverage(c.covThr, c.covMode, qCov, tCov);
        float seqId = 0;
        if (hasEvalue) {
            int ids = 0;
            for (int p = qS; p <= qE; p++) ids += ident[q.state(p) * S + t.state(tS + (p - qS))];
            seqId = computeSeqId(c.seqIdMode, ids, q.len, t.len, alnLen);
        }
        const bool hasSeqId = seqId >= (c.seqIdThr - FLT_EPSILON);
        if (hasAlnLen && cov && hasSeqId && hasEvalue) {
            out = A2cGpu::ACCEPT;
        } else {
            const float perCol = static_cast<float>(best.score) / static_cast<float>(best.diagonalLen);
            const bool belowGate = c.ungappedOnly || (c.gated ? static_cast<int64_t>(best.score) < s.gateScore[qi]
                                                              : perCol < c.scorePerColThr);
            if (!belowGate && !(qS == -1 || tS == -1 || alnLen < 3)) {
                // three equal letters in a row: a running count of consecutive equal positions
                int run = 0;
                for (int b = 0; b < alnLen; b++) {
                    run = (q.state(qS + b) == t.state(tS + b)) ? run + 1 : 0;
                    if (run >= 3) {
                        // Align2clust: the seed is the middle of the first 3 equal letters
                        out = A2cGpu::BANDED;
                        seedQ[k] = qS + (b - 2) + 1;
                        seedT[k] = tS + (b - 2) + 1;
                        break;
                    }
                }
            }
        }
        cls[k] = out;
    }
}

// ---- banded stage ----
const int NEG = -1000000000;
const int MAXL = A2cGpu::MAX_BANDED_LEN;
const int BANDED_WARPS = 8;
const int WARP_SHARED = MAXL;   // query bias (int8) per warp; letter states come from the packed words
const unsigned FULL = 0xFFFFFFFFu;

struct BandedP {
    int open, ext, xdrop, xdropIter;
    int compBias;
    float scale;
    int alpha;
    int edgeSlack;
};
__constant__ BandedP kB;
// RIBOSEEK_A2C_GPU_STATS: extensions, anti-diagonal steps, steps whose cells were all outside the sequences
__device__ unsigned long long gStats[4];
__constant__ uint8_t kNum[S];
__constant__ short kSub[32 * 32];
__constant__ double kPBack[32];

// path statistics carried with each DP value: columns (bits 0-15), nucleotide identities (16-30), first step from the
// anchor a match (31)
__device__ __forceinline__ unsigned mkAux(unsigned len, unsigned ids, unsigned m) { return len | (ids << 16) | (m << 31); }
__device__ __forceinline__ unsigned auxLen(unsigned a) { return a & 0xFFFFu; }
__device__ __forceinline__ unsigned auxIds(unsigned a) { return (a >> 16) & 0x7FFFu; }
__device__ __forceinline__ unsigned auxM(unsigned a) { return a >> 31; }

struct Ext {
    int score, i, j;
    unsigned aux;
    int edge;   // a cell on the band's outermost diagonals scored within edgeSlack of the extension's best: a wider band
                // may find a better alignment
};

// One X-drop extension anchored before (qIdx, tIdx) (block-aligner convention: cell (0, 0) is the empty prefix with
// score 0, cell (i, j) has consumed i query and j target letters; a gap of length k costs open + (k - 1) * extend),
// forward over query qIdx, qIdx + 1, .. and target tIdx, .. or backward over qIdx, qIdx - 1, .. and tIdx, tIdx - 1, ..;
// on a band of 64 diagonals j - i = -32 .. 31, anti-diagonal s by anti-diagonal: lane L holds diagonals 2L - 32 and
// 2L - 31, and on anti-diagonal s exactly the one of parity s has a cell, so every lane computes one cell per step;
// its left neighbour (i, j - 1) and upper neighbour (i - 1, j) are the other diagonal of this lane or of the next lane
// (one shuffle direction per step). Like the block aligner's X-drop (which ends the extension once its block's best
// stays more than xdrop below the best so far for two steps, without pruning single cells), the extension stops once
// xdropIter anti-diagonals in a row are all more than xdrop below the best. Returns the best cell with i, j >= 1 scoring
// above the anchor (i = 0: none; ties go to the later anti-diagonal) and its path statistics.
__device__ Ext extend(int lane, bool fwd, Strand q, Strand t, const int8_t *qb, int qIdx, int tIdx,
                      int qMax, int tMax, const int *score, const uint8_t *ident) {
    q.base = INT_MIN;
    t.base = INT_MIN;
    int H[2] = {NEG, NEG}, E[2] = {NEG, NEG}, F[2] = {NEG, NEG};
    unsigned Ha[2] = {0u, 0u}, Ea[2] = {0u, 0u}, Fa[2] = {0u, 0u};
    // this lane's best cell (score, i, j, statistics, anti-diagonal) and the best over the warp (X-drop)
    int lbS = 0, lbI = 0, lbJ = 0, lbStep = -1;
    unsigned lbA = 0u;
    int best = 0, dead = 0, lmax = NEG;
    int steps = 0, outside = 0;
    int ledge = NEG;   // this lane's best cell on an outermost diagonal
    for (int s = 0; s <= qMax + tMax; s++) {
        steps++;
        const int k = s & 1;
        const int d = 2 * lane - 32 + k;
        // neighbours from anti-diagonal s - 1: k = 0: left (d - 1) is the previous lane's diagonal 1, up (d + 1) this
        // lane's diagonal 1; k = 1: left is this lane's diagonal 0, up the next lane's diagonal 0
        int hL, eL, hU, fU;
        unsigned haL, eaL, haU, faU;
        if (k == 0) {
            hL = __shfl_up_sync(FULL, H[1], 1); eL = __shfl_up_sync(FULL, E[1], 1);
            haL = __shfl_up_sync(FULL, Ha[1], 1); eaL = __shfl_up_sync(FULL, Ea[1], 1);
            if (lane == 0) { hL = NEG; eL = NEG; }
            hU = H[1]; fU = F[1]; haU = Ha[1]; faU = Fa[1];
        } else {
            hU = __shfl_down_sync(FULL, H[0], 1); fU = __shfl_down_sync(FULL, F[0], 1);
            haU = __shfl_down_sync(FULL, Ha[0], 1); faU = __shfl_down_sync(FULL, Fa[0], 1);
            if (lane == 31) { hU = NEG; fU = NEG; }
            hL = H[0]; eL = E[0]; haL = Ha[0]; eaL = Ea[0];
        }
        const int i = (s - d) >> 1, j = (s + d) >> 1;
        int h = NEG, e = NEG, f = NEG;
        unsigned ha = 0u, ea = 0u, fa = 0u;
        if (i < 0 || j < 0 || i > qMax || j > tMax) {
            // outside: stays NEG
        } else if (i == 0 && j == 0) {
            h = 0;
        } else {
            // gap in the query (target advances): from (i, j - 1); ties go to a path whose first step from the anchor
            // is a match (the block aligner's traceback finds one when it exists far more often than not)
            if (hL > NEG) { e = hL + kB.open; ea = haL; }
            if (eL > NEG && (eL + kB.ext > e || (eL + kB.ext == e && auxM(eaL) > auxM(ea)))) { e = eL + kB.ext; ea = eaL; }
            if (e > NEG) ea = mkAux(auxLen(ea) + 1, auxIds(ea), (i == 0 && j == 1) ? 0u : auxM(ea));
            // gap in the target (query advances): from (i - 1, j)
            if (hU > NEG) { f = hU + kB.open; fa = haU; }
            if (fU > NEG && (fU + kB.ext > f || (fU + kB.ext == f && auxM(faU) > auxM(fa)))) { f = fU + kB.ext; fa = faU; }
            if (f > NEG) fa = mkAux(auxLen(fa) + 1, auxIds(fa), (i == 1 && j == 0) ? 0u : auxM(fa));
            // match / mismatch: from (i - 1, j - 1), this diagonal's previous cell
            if (i >= 1 && j >= 1 && H[k] > NEG) {
                const int qp = fwd ? qIdx + i - 1 : qIdx - (i - 1);
                const int tp = fwd ? tIdx + j - 1 : tIdx - (j - 1);
                const int x = (fwd ? q.state(qp) : q.stateBack(qp)) * S + (fwd ? t.state(tp) : t.stateBack(tp));
                h = H[k] + score[x] + qb[qp];
                ha = mkAux(auxLen(Ha[k]) + 1, auxIds(Ha[k]) + ident[x], (i == 1 && j == 1) ? 1u : auxM(Ha[k]));
            }
            if (e > h || (e == h && e > NEG && auxM(ea) > auxM(ha))) { h = e; ha = ea; }
            if (f > h || (f == h && f > NEG && auxM(fa) > auxM(ha))) { h = f; ha = fa; }
            if (i >= 1 && j >= 1 && h > NEG && (h > lbS || (h == lbS && lbI > 0))) {
                lbS = h; lbI = i; lbJ = j; lbA = ha; lbStep = s;
            }
        }
        H[k] = h; E[k] = e; F[k] = f; Ha[k] = ha; Ea[k] = ea; Fa[k] = fa;
        if ((lane == 0 && k == 0) || (lane == 31 && k == 1)) ledge = max(ledge, h);
        // X-drop, checked every 4 anti-diagonals on the lanes' running maxima
        lmax = max(lmax, h);
        if ((s & 3) == 3) {
            const int m = __reduce_max_sync(FULL, lmax);
            lmax = NEG;
            outside += 4 * (m == NEG);
            if (m > best) best = m;
            if (m < best - kB.xdrop) {
                dead += 4;
                if (dead >= kB.xdropIter) break;
            } else {
                dead = 0;
            }
        }
    }
    if (lane == 0) {
        atomicAdd(&gStats[0], 1ull);
        atomicAdd(&gStats[1], static_cast<unsigned long long>(steps));
        atomicAdd(&gStats[2], static_cast<unsigned long long>(outside));
        atomicAdd(&gStats[3], static_cast<unsigned long long>(qMax + tMax));
    }
    // the best cell over the lanes: highest score, then the latest anti-diagonal, then the lowest lane
    const int bs = __reduce_max_sync(FULL, lbI > 0 ? lbS : NEG);
    const int emax = __reduce_max_sync(FULL, ledge);
    Ext r{0, 0, 0, 0u, (emax > 0 && emax >= max(bs, 0) - kB.edgeSlack) ? 1 : 0};
    if (bs > 0) {
        const int step = __reduce_max_sync(FULL, (lbI > 0 && lbS == bs) ? lbStep : -1);
        const int src = __ffs(__ballot_sync(FULL, lbI > 0 && lbS == bs && lbStep == step)) - 1;
        r.score = bs;
        r.i = __shfl_sync(FULL, lbI, src);
        r.j = __shfl_sync(FULL, lbJ, src);
        r.aux = __shfl_sync(FULL, lbA, src);
    }
    return r;
}

// letter states of a sequence and (query) its composition-bias correction, SubstitutionMatrix::
// calcLocalAaBiasCorrection with riboseek's window (50) and float / double steps, truncated to an integer as
// BlockAligner does (kept as int8: returns false when a value does not fit, the query's pairs then go to the CPU)
// sNum / sSub / sPBack: the block's shared copies of kNum / kSub / kPBack (constant memory serializes when the lanes
// read different entries, as they do here)
__device__ bool fillBias(int lane, Strand q, int L, int8_t *qb, const uint8_t *sNum, const short *sSub, const double *sPBack) {
    bool fits = true;
    for (int p = lane; p < L; p += 32) {
        if (kB.compBias == 0) { qb[p] = 0; continue; }
        const int num = sNum[q.state(p)];
        const short *row = sSub + num * kB.alpha;
        const int minPos = max(0, p - 25), maxPos = min(L, p + 25);
        const int wl = maxPos - minPos;
        int sum = 0;
        Strand w = q;
        w.base = INT_MIN;
        for (int j = minPos; j < maxPos; j++) sum += row[sNum[w.state(j)]];
        sum -= row[num];
        float dS = static_cast<float>(sum);
        dS = static_cast<float>(static_cast<double>(dS) / (-1.0 * static_cast<double>(static_cast<float>(wl))));
        for (int a = 0; a < kB.alpha; a++) {
            dS = static_cast<float>(static_cast<double>(dS) + sPBack[a] * static_cast<double>(static_cast<float>(row[a])));
        }
        const int16_t b = static_cast<int16_t>(kB.scale * dS);
        fits = fits && b >= -128 && b <= 127;
        qb[p] = static_cast<int8_t>(b);
    }
    return __all_sync(FULL, fits);
}

// warp per run of `chunk` consecutive pairs; the query's states and bias are kept while it repeats
__global__ void __launch_bounds__(32 * BANDED_WARPS, 3) bandedKernel(Seqs s, Crit c, const uint32_t *query, const uint32_t *target, const int32_t *seedQ,
                             const int32_t *seedT, size_t n, uint8_t *cls, int chunk, int32_t *dbg) {
    extern __shared__ uint8_t warpShared[];
    __shared__ int score[S * S];
    __shared__ uint8_t ident[S * S];
    __shared__ uint8_t sNum[S];
    __shared__ short sSub[32 * 32];
    __shared__ double sPBack[32];
    for (int i = threadIdx.x; i < S * S; i += blockDim.x) {
        score[i] = kScore[i];
        ident[i] = kIdent[i];
    }
    for (int i = threadIdx.x; i < 32 * 32; i += blockDim.x) sSub[i] = kSub[i];
    for (int i = threadIdx.x; i < 32; i += blockDim.x) sPBack[i] = kPBack[i];
    for (int i = threadIdx.x; i < S; i += blockDim.x) sNum[i] = kNum[i];
    __syncthreads();
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    int8_t *qb = reinterpret_cast<int8_t *>(warpShared + w * WARP_SHARED);
    const size_t warps = static_cast<size_t>(gridDim.x) * BANDED_WARPS;
    for (size_t c0 = (static_cast<size_t>(blockIdx.x) * BANDED_WARPS + w) * chunk; c0 < n; c0 += warps * chunk) {
        uint32_t curQ = UINT32_MAX;
        bool biasFits = true;
        const size_t c1 = min(n, c0 + static_cast<size_t>(chunk));
        for (size_t k = c0; k < c1; k++) {
            if (cls[k] != A2cGpu::BANDED) continue;
            const uint32_t qi = query[k], tr = target[k];
            const uint32_t ti = tr & ~A2cGpu::REVERSE;
            const int qL = static_cast<int>(s.len[qi]), tL = static_cast<int>(s.len[ti]);
            if (qL > MAXL || tL > MAXL) continue;   // stays BANDED: the CPU aligns it
            const Strand q{s.code + s.codeOff[qi], s.bad + s.badOff[qi], qL, false};
            const Strand t{s.code + s.codeOff[ti], s.bad + s.badOff[ti], tL, (tr & A2cGpu::REVERSE) != 0};
            if (qi != curQ) {
                biasFits = fillBias(lane, q, qL, qb, sNum, sSub, sPBack);
                curQ = qi;
                __syncwarp();
            }
            if (!biasFits) continue;   // stays BANDED: the CPU aligns it
            const int qIdx = seedQ[k], tIdx = seedT[k];
            uint8_t out = A2cGpu::BANDED_REJECT;
            // BlockAligner::bandedalign
            const Ext fw = extend(lane, true, q, t, qb, qIdx, tIdx, qL - qIdx, tL - tIdx, score, ident);
            Ext bwDbg{0, 0, 0, 0u, 0};
            bool edge = fw.edge != 0;
            int rawDbg = 0, lenDbg = 0, idsDbg = 0;
            if (fw.i > 0 && auxM(fw.aux)) {
                const int qEnd = qIdx + fw.i - 1, tEnd = tIdx + fw.j - 1;
                if (hasCoverage(c.covThr, c.covMode, computeCov(0, qEnd, qL), computeCov(0, tEnd, tL))) {
                    bool ok = true;
                    int qStart = qIdx, tStart = tIdx, raw = fw.score;
                    int len = static_cast<int>(auxLen(fw.aux)), ids = static_cast<int>(auxIds(fw.aux));
                    if (qIdx > 0 && tIdx > 0) {
                        const Ext bw = extend(lane, false, q, t, qb, qIdx, tIdx, qIdx + 1, tIdx + 1, score, ident);
                        bwDbg = bw;
                        edge = edge || bw.edge != 0;
                        if (bw.i > 0 && auxM(bw.aux)) {
                            Strand qq = q, tt = t;
                            const int x = qq.state(qIdx) * S + tt.state(tIdx);
                            qStart = (qIdx + 1) - bw.i;
                            tStart = (tIdx + 1) - bw.j;
                            raw = fw.score + bw.score - (score[x] + (kB.compBias ? qb[qIdx] : 0));
                            len += static_cast<int>(auxLen(bw.aux)) - 1;
                            ids += static_cast<int>(auxIds(bw.aux)) - ident[x];
                        } else {
                            ok = false;
                        }
                    }
                    rawDbg = raw; lenDbg = len; idsDbg = ids;
                    // Align2clust: E-value (as the query's minimum score), identity, coverage, length
                    if (ok && raw >= s.minScore[qi]) {
                        const float seqId = computeSeqId(c.seqIdMode, ids, qL, tL, len);
                        const bool covOk = hasCoverage(c.covThr, c.covMode, computeCov(qStart, qEnd, qL), computeCov(tStart, tEnd, tL));
                        if (seqId >= c.seqIdThr && covOk && len >= c.alnLenThr) out = A2cGpu::BANDED_ACCEPT;
                    }
                }
            }
            // RIBOSEEK_A2C_GPU_EDGE (default on): a rejection the band may have caused goes to the CPU's adaptive aligner
            if (out == A2cGpu::BANDED_REJECT && edge && c.edgeToCpu) out = A2cGpu::BANDED;
            if (lane == 0) {
                cls[k] = out;
                if (dbg != nullptr) {
                    int32_t *o = dbg + k * A2cGpu::DEBUG_INTS;
                    o[0] = qIdx; o[1] = tIdx; o[2] = fw.score; o[3] = fw.i; o[4] = fw.j;
                    o[5] = bwDbg.score; o[6] = bwDbg.i; o[7] = bwDbg.j; o[8] = rawDbg; o[9] = lenDbg; o[10] = idsDbg;
                }
            }
            __syncwarp();
        }
    }
}

bool cudaOk(cudaError_t e, const char *what, std::string &err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

template <typename T>
bool upload(T *&d, const T *h, size_t n, std::vector<void *> &owned, std::string &err) {
    if (!cudaOk(cudaMalloc(&d, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc", err)) return false;
    owned.push_back(d);
    return n == 0 || cudaOk(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice), "copy", err);
}

}  // namespace

struct A2cGpu::Impl {
    std::vector<void *> dev;
    Seqs seqs{};
    Crit crit{};
    uint32_t *dQ = nullptr, *dT = nullptr;
    uint16_t *dD = nullptr;
    uint8_t *dC = nullptr;
    int32_t *dSeedQ = nullptr, *dSeedT = nullptr, *dDbg = nullptr;
    bool banded = false;
    size_t batch = 0, bytes = 0;
    int grid = 0;
};

A2cGpu::A2cGpu() : impl(new Impl) {}

A2cGpu::~A2cGpu() {
    for (void *p : impl->dev) cudaFree(p);
    delete impl;
}

bool A2cGpu::available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

size_t A2cGpu::deviceBytes() const { return impl->bytes; }

bool A2cGpu::init(const PackedNt &packed, const int *score, const uint8_t *ident, const int32_t *minScore,
                  const Criteria &cr, const Banded &bd, size_t budget, size_t batchPairs, std::string &err) {
    const size_t n = packed.size();
    impl->batch = std::max<size_t>(1024, batchPairs);
    const size_t need = (packed.codeWords().size() + packed.badWords().size()) * sizeof(uint64_t) +
                        3 * (n + 1) * sizeof(size_t) + (cr.gateScore != nullptr ? 2 : 1) * n * sizeof(int32_t) +
                        impl->batch * (4 * sizeof(uint32_t) + sizeof(uint16_t) + sizeof(uint8_t));
    const size_t freeB = gpuFreeBytes();
    if (need > budget || need > freeB / 2) {
        err = "needs " + std::to_string(need >> 20) + " MB of device memory (budget " + std::to_string(budget >> 20) +
              " MB, free " + std::to_string(freeB >> 20) + " MB)";
        return false;
    }
    uint64_t *code, *bad;
    size_t *codeOff, *badOff, *len;
    int32_t *ms, *gs = nullptr;
    if (!upload(code, packed.codeWords().data(), packed.codeWords().size(), impl->dev, err) ||
        !upload(bad, packed.badWords().data(), packed.badWords().size(), impl->dev, err) ||
        !upload(codeOff, packed.codeOffsets().data(), n + 1, impl->dev, err) ||
        !upload(badOff, packed.badOffsets().data(), n + 1, impl->dev, err) ||
        !upload(len, packed.lengths().data(), n, impl->dev, err) || !upload(ms, minScore, n, impl->dev, err) ||
        (cr.gateScore != nullptr && !upload(gs, cr.gateScore, n, impl->dev, err)) ||
        !cudaOk(cudaMalloc(&impl->dQ, impl->batch * sizeof(uint32_t)), "cudaMalloc", err) ||
        !cudaOk(cudaMalloc(&impl->dT, impl->batch * sizeof(uint32_t)), "cudaMalloc", err) ||
        !cudaOk(cudaMalloc(&impl->dD, impl->batch * sizeof(uint16_t)), "cudaMalloc", err) ||
        !cudaOk(cudaMalloc(&impl->dC, impl->batch), "cudaMalloc", err) ||
        !cudaOk(cudaMalloc(&impl->dSeedQ, impl->batch * sizeof(int32_t)), "cudaMalloc", err) ||
        !cudaOk(cudaMalloc(&impl->dSeedT, impl->batch * sizeof(int32_t)), "cudaMalloc", err)) {
        return false;
    }
    impl->dev.push_back(impl->dSeedQ);
    impl->dev.push_back(impl->dSeedT);
    if (bd.on) {
        if (bd.alphabetSize > 32 || bd.alphabetSize < 1) {
            err = "alphabet of " + std::to_string(bd.alphabetSize) + " letters (the banded stage takes up to 32)";
            return false;
        }
        // RIBOSEEK_A2C_GPU_EDGE=<slack> (default off): a banded rejection whose band edge came within slack of the
        // extension's best score goes to the CPU (S40 cascade 3: slack 60 recovers 83% of the edges the band misses
        // but sends 69% of the pairs to the CPU)
        const char *slackEnv = getenv("RIBOSEEK_A2C_GPU_EDGE");
        const int slack = (slackEnv != NULL && *slackEnv != '\0') ? atoi(slackEnv) : 0;
        BandedP p{bd.gapOpen, bd.gapExtend, bd.xDrop, std::max(1, bd.xDropIter), bd.compBias ? 1 : 0, bd.compBiasScale, bd.alphabetSize,
                  slack};
        std::vector<short> sub(32 * 32, 0);
        for (int a = 0; a < bd.alphabetSize; a++) {
            for (int b = 0; b < bd.alphabetSize; b++) sub[a * bd.alphabetSize + b] = bd.subMatrix[a * bd.alphabetSize + b];
        }
        std::vector<double> pb(32, 0.0);
        for (int a = 0; a < bd.alphabetSize; a++) pb[a] = bd.pBack[a];
        if (!cudaOk(cudaMemcpyToSymbol(kB, &p, sizeof(p)), "cudaMemcpyToSymbol", err) ||
            !cudaOk(cudaMemcpyToSymbol(kNum, bd.numOfState, S), "cudaMemcpyToSymbol", err) ||
            !cudaOk(cudaMemcpyToSymbol(kSub, sub.data(), sub.size() * sizeof(short)), "cudaMemcpyToSymbol", err) ||
            !cudaOk(cudaMemcpyToSymbol(kPBack, pb.data(), pb.size() * sizeof(double)), "cudaMemcpyToSymbol", err)) {
            return false;
        }
        if (!cudaOk(cudaFuncSetAttribute(bandedKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BANDED_WARPS * WARP_SHARED),
                    "cudaFuncSetAttribute", err)) {
            return false;
        }
        impl->banded = true;
    }
    impl->dev.push_back(impl->dQ);
    impl->dev.push_back(impl->dT);
    impl->dev.push_back(impl->dD);
    impl->dev.push_back(impl->dC);
    if (!cudaOk(cudaMemcpyToSymbol(kScore, score, S * S * sizeof(int)), "cudaMemcpyToSymbol", err) ||
        !cudaOk(cudaMemcpyToSymbol(kIdent, ident, S * S), "cudaMemcpyToSymbol", err)) {
        return false;
    }
    impl->seqs = Seqs{code, bad, codeOff, badOff, len, ms, gs};
    const char *edgeEnv = getenv("RIBOSEEK_A2C_GPU_EDGE");
    impl->crit = Crit{cr.covThr, cr.covMode, cr.seqIdThr, cr.seqIdMode, cr.alnLenThr, cr.scorePerColThr, cr.ungappedOnly ? 1 : 0,
                      cr.gateScore != nullptr ? 1 : 0, edgeEnv != NULL && *edgeEnv != '\0' && atoi(edgeEnv) >= 0 ? 1 : 0};
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    impl->grid = std::max(1, sms) * 16;
    impl->bytes = need;
    return true;
}

bool A2cGpu::ungappedScores(const uint32_t *query, const uint32_t *target, const uint16_t *diagonal, size_t n, int32_t *score,
                            std::string &err) {
    for (size_t off = 0; off < n; off += impl->batch) {
        const size_t b = std::min(impl->batch, n - off);
        if (!cudaOk(cudaMemcpy(impl->dQ, query + off, b * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy", err) ||
            !cudaOk(cudaMemcpy(impl->dT, target + off, b * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy", err) ||
            !cudaOk(cudaMemcpy(impl->dD, diagonal + off, b * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy", err)) {
            return false;
        }
        const int grid = static_cast<int>(std::max<size_t>(1, std::min<size_t>(impl->grid, (b + 127) / 128)));
        scoreKernel<<<grid, 128>>>(impl->seqs, impl->dQ, impl->dT, impl->dD, b, impl->dSeedQ);
        if (!cudaOk(cudaGetLastError(), "kernel launch", err) ||
            !cudaOk(cudaMemcpy(score + off, impl->dSeedQ, b * sizeof(int32_t), cudaMemcpyDeviceToHost), "kernel / copy back", err)) {
            return false;
        }
    }
    return true;
}

bool A2cGpu::classify(const uint32_t *query, const uint32_t *target, const uint16_t *diagonal, size_t n, uint8_t *cls,
                      std::string &err, int32_t *debug) {
    if (debug != nullptr && impl->dDbg == nullptr) {
        if (!cudaOk(cudaMalloc(&impl->dDbg, impl->batch * DEBUG_INTS * sizeof(int32_t)), "cudaMalloc", err)) return false;
        impl->dev.push_back(impl->dDbg);
    }
    const char *statsEnv = getenv("RIBOSEEK_A2C_GPU_STATS");
    unsigned long long zero[4] = {0, 0, 0, 0};
    cudaMemcpyToSymbol(gStats, zero, sizeof(zero));
    for (size_t off = 0; off < n; off += impl->batch) {
        const size_t b = std::min(impl->batch, n - off);
        if (!cudaOk(cudaMemcpy(impl->dQ, query + off, b * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy", err) ||
            !cudaOk(cudaMemcpy(impl->dT, target + off, b * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy", err) ||
            !cudaOk(cudaMemcpy(impl->dD, diagonal + off, b * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy", err)) {
            return false;
        }
        const int grid = static_cast<int>(std::max<size_t>(1, std::min<size_t>(impl->grid, (b + 127) / 128)));
        classifyKernel<<<grid, 128>>>(impl->seqs, impl->crit, impl->dQ, impl->dT, impl->dD, b, impl->dC, impl->dSeedQ,
                                      impl->dSeedT);
        if (!cudaOk(cudaGetLastError(), "kernel launch", err)) return false;
        if (impl->banded) {
            const int chunk = 64;
            const size_t chunks = (b + chunk - 1) / chunk;
            const int bgrid = static_cast<int>(std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(impl->grid) * 4,
                                                                                    (chunks + BANDED_WARPS - 1) / BANDED_WARPS)));
            bandedKernel<<<bgrid, 32 * BANDED_WARPS, BANDED_WARPS * WARP_SHARED>>>(impl->seqs, impl->crit, impl->dQ, impl->dT, impl->dSeedQ, impl->dSeedT,
                                                       b, impl->dC, chunk, debug != nullptr ? impl->dDbg : nullptr);
        }
        if (!cudaOk(cudaGetLastError(), "kernel launch", err) ||
            !cudaOk(cudaMemcpy(cls + off, impl->dC, b, cudaMemcpyDeviceToHost), "kernel / copy back", err)) {
            return false;
        }
        if (debug != nullptr && impl->banded &&
            !cudaOk(cudaMemcpy(debug + off * DEBUG_INTS, impl->dDbg, b * DEBUG_INTS * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy", err)) {
            return false;
        }
    }
    if (statsEnv != NULL && *statsEnv == '1') {
        unsigned long long st[4];
        cudaMemcpyFromSymbol(st, gStats, sizeof(st));
        fprintf(stderr, "A2cGpu banded: %llu extensions, %.1f steps each (%.1f all outside), %.1f possible\n", st[0],
                st[0] ? (double) st[1] / st[0] : 0.0, st[0] ? (double) st[2] / st[0] : 0.0, st[0] ? (double) st[3] / st[0] : 0.0);
    }
    return true;
}
