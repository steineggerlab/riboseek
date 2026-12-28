#ifndef RNA_SWIPE_KERNEL_H
#define RNA_SWIPE_KERNEL_H
// SWIPE: inter-sequence SIMD Smith-Waterman (Rognes, BMC Bioinformatics 2011) for the forward pass of
// RnaSmithWaterman (score, target end and query end of the best local alignment).
// Every SIMD lane holds the same query cell of a different target, so no lazy-F correction is needed; a lane that
// reaches the end of its target is refilled with the next one. K vectors are processed side by side.
//
// Scores come from a per-query-position table (32 bytes per position, indexed by the target state), so the
// 24-state alphabet plus X, sequence queries with composition bias and profile queries all use the same kernel.
//
// The recurrence is the one the striped kernels of RnaSmithWaterman compute, not textbook Smith-Waterman:
// their lazy-F step does not feed corrected H values back into E, so a gap in one sequence can directly follow a
// gap in the other only when the first gap lies inside one stripe segment of segLen query positions. The kernel
// keeps two vertical gap states to reproduce that exactly: fs (restarts at every segment, the only one E sees)
// and ff (the complete one).

#include "simd.h"
#include <cstdint>
#include <cstring>
#include <climits>
#include <vector>

#if defined(AVX512)
#define RNA_SWIPE_AVAILABLE 0
#else
#define RNA_SWIPE_AVAILABLE 1
#endif

#if RNA_SWIPE_AVAILABLE
namespace rnaswipe {

static const unsigned char PAD = 0x80;   // looked up as 0 = (most negative score) + bias

#if defined(AVX2)
struct Tab { __m256i lo, hi; };
static inline Tab loadTab(const uint8_t *row) {
    Tab t;
    t.lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) row));
    t.hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (row + 16)));
    return t;
}
static inline simd_int lookup8(const Tab &t, simd_int idx) {
    // bit 4 of the index selects the upper table; index 0x80 gives 0 from both
    return _mm256_blendv_epi8(_mm256_shuffle_epi8(t.lo, idx), _mm256_shuffle_epi8(t.hi, idx), _mm256_slli_epi16(idx, 3));
}
static inline simd_int widenLo(simd_int x) { return _mm256_cvtepu8_epi16(_mm256_castsi256_si128(x)); }
static inline simd_int adds16(simd_int a, simd_int b) { return _mm256_adds_epu16(a, b); }
static inline simd_int max16(simd_int a, simd_int b) { return _mm256_max_epu16(a, b); }
static inline bool differ(simd_int a, simd_int b) { return _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) != -1; }
#elif defined(SIMDE_ARM_NEON_A64V8_NATIVE)
struct Tab { uint8x16x2_t t; };
static inline Tab loadTab(const uint8_t *row) {
    Tab t;
    t.t.val[0] = vld1q_u8(row);
    t.t.val[1] = vld1q_u8(row + 16);
    return t;
}
static inline simd_int lookup8(const Tab &t, simd_int idx) {
    return vreinterpretq_s64_u8(vqtbl2q_u8(t.t, vreinterpretq_u8_s64(idx)));
}
static inline simd_int widenLo(simd_int x) { return vreinterpretq_s64_u16(vmovl_u8(vget_low_u8(vreinterpretq_u8_s64(x)))); }
static inline simd_int adds16(simd_int a, simd_int b) { return vreinterpretq_s64_u16(vqaddq_u16(vreinterpretq_u16_s64(a), vreinterpretq_u16_s64(b))); }
static inline simd_int max16(simd_int a, simd_int b) { return vreinterpretq_s64_u16(vmaxq_u16(vreinterpretq_u16_s64(a), vreinterpretq_u16_s64(b))); }
static inline bool differ(simd_int a, simd_int b) { return vmaxvq_u32(vreinterpretq_u32_s64(veorq_s64(a, b))) != 0; }
#else
struct Tab { __m128i lo, hi; };
static inline Tab loadTab(const uint8_t *row) {
    Tab t;
    t.lo = _mm_loadu_si128((const __m128i *) row);
    t.hi = _mm_loadu_si128((const __m128i *) (row + 16));
    return t;
}
static inline simd_int lookup8(const Tab &t, simd_int idx) {
    return _mm_blendv_epi8(_mm_shuffle_epi8(t.lo, idx), _mm_shuffle_epi8(t.hi, idx), _mm_slli_epi16(idx, 3));
}
static inline simd_int widenLo(simd_int x) { return _mm_unpacklo_epi8(x, _mm_setzero_si128()); }
static inline simd_int adds16(simd_int a, simd_int b) { return _mm_adds_epu16(a, b); }
static inline simd_int max16(simd_int a, simd_int b) { return _mm_max_epu16(a, b); }
static inline bool differ(simd_int a, simd_int b) { return _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) != 0xFFFF; }
#endif

template<int BITS> struct Ops;
template<> struct Ops<8> {
    typedef uint8_t cell;
    static const int LANES = VECSIZE_INT * 4;
    static inline simd_int score(const Tab &t, simd_int idx) { return lookup8(t, idx); }
    static inline simd_int adds(simd_int a, simd_int b) { return simdui8_adds(a, b); }
    static inline simd_int subs(simd_int a, simd_int b) { return simdui8_subs(a, b); }
    static inline simd_int max(simd_int a, simd_int b) { return simdui8_max(a, b); }
    static inline simd_int set(unsigned int x) { return simdi8_set((char) x); }
    static inline simd_int eq(simd_int a, simd_int b) { return simdi8_eq(a, b); }
};
template<> struct Ops<16> {
    typedef uint16_t cell;
    static const int LANES = VECSIZE_INT * 2;
    static inline simd_int score(const Tab &t, simd_int idx) { return widenLo(lookup8(t, idx)); }
    static inline simd_int adds(simd_int a, simd_int b) { return adds16(a, b); }
    static inline simd_int subs(simd_int a, simd_int b) { return simdui16_subs(a, b); }
    static inline simd_int max(simd_int a, simd_int b) { return max16(a, b); }
    static inline simd_int set(unsigned int x) { return simdi16_set((short) x); }
    static inline simd_int eq(simd_int a, simd_int b) { return simdi16_eq(a, b); }
};

// one target column for K vectors; MASKED: lanes whose mask is 0 start a new target in this column
template<int BITS, int K, bool MASKED>
static inline void column(const uint8_t *tab, const int qlen, const int segLen, simd_int *H, simd_int *E,
                          const simd_int *d, const simd_int *mask, simd_int *smax,
                          const simd_int vBias, const simd_int vGapO, const simd_int vGapE) {
    typedef Ops<BITS> O;
    simd_int hd[K], fs[K], ff[K], sm[K], dd[K], mk[K];
    for (int k = 0; k < K; ++k) {
        hd[k] = simdi_setzero();
        ff[k] = simdi_setzero();
        sm[k] = smax[k];
        dd[k] = d[k];
        mk[k] = MASKED ? mask[k] : simdi_setzero();
    }
    for (int i0 = 0; i0 < qlen; i0 += segLen) {
        const int i1 = (i0 + segLen < qlen) ? (i0 + segLen) : qlen;
        for (int k = 0; k < K; ++k) {
            fs[k] = simdi_setzero();
        }
        for (int i = i0; i < i1; ++i) {
            const Tab t = loadTab(tab + (size_t) i * 32);
            simd_int *h = H + (size_t) i * K;
            simd_int *e = E + (size_t) i * K;
            for (int k = 0; k < K; ++k) {
                simd_int hLeft = simdi_load(h + k);
                simd_int vE = simdi_load(e + k);
                if (MASKED) {
                    hLeft = simdi_and(hLeft, mk[k]);
                    vE = simdi_and(vE, mk[k]);
                }
                // H as the striped main loop sees it: diagonal, E and the vertical gap of this segment
                simd_int vH = O::adds(hd[k], O::score(t, dd[k]));
                vH = O::subs(vH, vBias);
                vH = O::max(vH, vE);
                vH = O::max(vH, fs[k]);
                // final H: also vertical gaps that started in an earlier segment (the lazy-F correction)
                const simd_int vHfin = O::max(vH, ff[k]);
                sm[k] = O::max(sm[k], vHfin);
                simdi_store(h + k, vHfin);
                vH = O::subs(vH, vGapO);
                vE = O::max(O::subs(vE, vGapE), vH);
                simdi_store(e + k, vE);
                fs[k] = O::max(O::subs(fs[k], vGapE), vH);
                ff[k] = O::max(O::subs(ff[k], vGapE), vH);
                hd[k] = hLeft;
            }
        }
    }
    for (int k = 0; k < K; ++k) {
        smax[k] = sm[k];
    }
}

// Scores the targets listed in order[0..n) against the query table.
// scores[id], ends[id] (0-based target end, -1 for score 0) and qends[id] (0-based query end, qlen - 1 for score 0)
// are written for each target; targets whose score reaches limit are appended to overflow instead.
template<int BITS, int K>
static void run(const uint8_t *tab, const int qlen, const unsigned int bias, const unsigned int gapOpen, const unsigned int gapExtend,
                const unsigned char *const *seqs, const int32_t *lens, const uint32_t *order, const size_t n,
                uint32_t *scores, int32_t *ends, int32_t *qends, const unsigned int limit, simd_int *work, std::vector<uint32_t> &overflow) {
    typedef Ops<BITS> O;
    typedef typename O::cell cell;
    const int L = O::LANES;
    const int NL = L * K;
    const int VB = VECSIZE_INT * 4;      // bytes per vector
    const int segLen = (qlen + L - 1) / L;   // stripe segment of the striped kernel at this lane width

    simd_int *H = work;
    simd_int *E = work + (size_t) qlen * K;
    memset(work, 0, sizeof(simd_int) * (size_t) qlen * K * 2);

    // per lane state
    static const unsigned char padByte = PAD;
    const unsigned char *ptr[NL];
    size_t step[NL];
    long id[NL];
    long endCol[NL], startCol[NL];
    int32_t bestEnd[NL], bestQEnd[NL];
    unsigned char dbuf[K][VB] __attribute__((aligned(64)));
    cell maskArr[K][L] __attribute__((aligned(64)));
    cell sArr[K][L] __attribute__((aligned(64)));
    cell sOld[K][L] __attribute__((aligned(64)));
    memset(dbuf, PAD, sizeof(dbuf));

    const simd_int vBias = O::set(bias), vGapO = O::set(gapOpen), vGapE = O::set(gapExtend);
    simd_int smax[K], mask[K], d[K];
    for (int k = 0; k < K; ++k) {
        smax[k] = simdi_setzero();
    }
    for (int l = 0; l < NL; ++l) {
        id[l] = -1;
        ptr[l] = &padByte;
        step[l] = 0;
        endCol[l] = 0;          // all lanes are (re)filled in the first column
        startCol[l] = 0;
        bestEnd[l] = -1;
        bestQEnd[l] = qlen - 1;
    }

    size_t next = 0;
    long col = 0, nextEvent = 0;
    int active = 0;
    while (true) {
        bool masked = false;
        if (col == nextEvent) {
            // some lane has consumed its target: report it and load the next target into the lane
            for (int k = 0; k < K; ++k) {
                simdi_store((simd_int *) sArr[k], smax[k]);
            }
            nextEvent = LONG_MAX;
            for (int l = 0; l < NL; ++l) {
                const int k = l / L, j = l % L;
                maskArr[k][j] = (cell) ~(cell) 0;
                if (id[l] >= 0 && endCol[l] > col) {
                    if (endCol[l] < nextEvent) nextEvent = endCol[l];
                    continue;
                }
                if (id[l] >= 0) {
                    const unsigned int s = sArr[k][j];
                    if (s + bias >= limit) {
                        overflow.push_back((uint32_t) id[l]);
                    } else {
                        scores[id[l]] = s;
                        ends[id[l]] = bestEnd[l];
                        qends[id[l]] = bestQEnd[l];
                    }
                    --active;
                } else if (col > 0) {
                    continue;   // lane already idle
                }
                maskArr[k][j] = 0;
                masked = true;
                bestEnd[l] = -1;
                bestQEnd[l] = qlen - 1;
                while (next < n && lens[order[next]] <= 0) {
                    scores[order[next]] = 0;
                    ends[order[next]] = -1;
                    qends[order[next]] = qlen - 1;
                    ++next;
                }
                if (next < n) {
                    const uint32_t t = order[next++];
                    id[l] = t;
                    ptr[l] = seqs[t];
                    step[l] = 1;
                    startCol[l] = col;
                    endCol[l] = col + lens[t];
                    if (endCol[l] < nextEvent) nextEvent = endCol[l];
                    ++active;
                } else {
                    id[l] = -1;
                    ptr[l] = &padByte;
                    step[l] = 0;
                }
            }
            if (active == 0) {
                break;
            }
            for (int k = 0; k < K; ++k) {
                mask[k] = simdi_load((const simd_int *) maskArr[k]);
                smax[k] = simdi_and(smax[k], mask[k]);
            }
        }

        // residues of this column, one per lane
        for (int k = 0; k < K; ++k) {
            for (int j = 0; j < L; ++j) {
                const int l = k * L + j;
                dbuf[k][j] = *ptr[l];
                ptr[l] += step[l];
            }
            d[k] = simdi_load((const simd_int *) dbuf[k]);
        }

        simd_int before[K];
        for (int k = 0; k < K; ++k) {
            before[k] = smax[k];
        }
        if (masked) {
            column<BITS, K, true>(tab, qlen, segLen, H, E, d, mask, smax, vBias, vGapO, vGapE);
        } else {
            column<BITS, K, false>(tab, qlen, segLen, H, E, d, mask, smax, vBias, vGapO, vGapE);
        }
        // a lane whose best score rose in this column ends its best alignment here; its query end is the first
        // query position that holds the new best score in this column
        for (int k = 0; k < K; ++k) {
            if (differ(before[k], smax[k])) {
                simd_int need = simdi_andnot(O::eq(before[k], smax[k]), O::set(~0u));
                simdi_store((simd_int *) sOld[k], need);
                for (int j = 0; j < L; ++j) {
                    if (sOld[k][j] != 0) {
                        bestEnd[k * L + j] = (int32_t) (col - startCol[k * L + j]);
                    }
                }
                for (int i = 0; i < qlen; ++i) {
                    const simd_int hit = simdi_and(O::eq(simdi_load(H + (size_t) i * K + k), smax[k]), need);
                    if (differ(hit, simdi_setzero())) {
                        simdi_store((simd_int *) sArr[k], hit);
                        for (int j = 0; j < L; ++j) {
                            if (sArr[k][j] != 0) {
                                bestQEnd[k * L + j] = i;
                            }
                        }
                        need = simdi_andnot(hit, need);
                        if (differ(need, simdi_setzero()) == false) {
                            break;
                        }
                    }
                }
            }
        }
        ++col;
    }
}

}
#endif
#endif
