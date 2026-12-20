// Smith-Waterman with affine gaps and end positions for Apple GPUs, same results as marv_sw_endpos_core.h.
// One subject per SIMD-group. The query is split over the 32 lanes, NR columns each, and the lanes run as a wavefront:
// in step t lane k computes subject row t - k and then hands H, E and the subject letter of that row to lane k + 1.
// H and F of a lane stay in registers. Queries above 32 * NR columns are computed in tiles, H and E of the last column
// of a tile are carried to the next one through device memory.
#include <metal_stdlib>
#include "marv_metal_shared.h"
using namespace metal;

template<uint NR, class T, bool TILED>
kernel void sw_endpos(
    device const uchar*     dbChars        [[buffer(0)]],
    device const uint64_t*  dbOffsets      [[buffer(1)]],
    device const int32_t*   dbLengths      [[buffer(2)]],
    device const int8_t*    pssm           [[buffer(3)]],
    device int32_t*         outScores      [[buffer(4)]],
    constant MarvMetalSwParams& params     [[buffer(5)]],
    device const int32_t*   subjectIds     [[buffer(6)]],
    constant const uchar*   letterTable    [[buffer(7)]],
    device int32_t*         carryBuffer    [[buffer(8)]],
    device int32_t*         outSubjectEnds [[buffer(9)]],
    device int32_t*         outQueryEnds   [[buffer(10)]],
    uint simdgroup_id        [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]],
    uint threadgroup_id      [[threadgroup_position_in_grid]],
    uint simdgroups_per_tg   [[simdgroups_per_threadgroup]]
) {
    const uint slot = threadgroup_id * simdgroups_per_tg + simdgroup_id;
    if (slot >= params.numItems) return;
    // the database is sorted by length: longest subjects first, so that none of them is left running alone at the end
    const uint listIdx = params.listOffset + (params.numItems - 1 - slot);
    const uint seqIdx = (params.flags & MARV_METAL_FLAG_ID_LIST) ? (uint) subjectIds[params.idsBase + listIdx] : params.indexOffset + listIdx;
    // the view of the stored subject: without subjectSkip letters at its start and subjectTrim letters at its end
    const int subjectLength = max(dbLengths[params.lengthsBase + seqIdx] - (int) (params.subjectSkip + params.subjectTrim), 0);
    device const uchar* subject = dbChars + params.charsBase + params.subjectSkip
        + (dbOffsets[params.offsetsBase + seqIdx] - ((params.flags & MARV_METAL_FLAG_ZERO_OFFSETS) ? dbOffsets[params.offsetsBase] : 0u));
    const bool translate = (params.flags & MARV_METAL_FLAG_TRANSLATE) != 0;
    const ushort clampLetter = (ushort) (params.alphabetSize - 1);
    // PSSM row of rows outside the subject: every column at the minimum score, no alignment starts or grows there
    const ushort padLetter = (ushort) params.alphabetSize;
    const T gapOpen = (T) -params.gapOpen;
    const T gapExtend = (T) -params.gapExtend;
    const uint numTiles = TILED ? params.numTiles : 1;

    T best = 0;
    int bestRow = -1;
    int bestCol = -1;

    for (uint tile = 0; tile < numTiles; tile++) {
        device const int8_t* pssmLane = pssm + params.pssmBase + (tile * 32 + lane) * NR;
        // a tile reads what the previous one wrote: two rows of (H, E), used in turns
        device vec<T, 2>* carryIn = nullptr;
        device vec<T, 2>* carryOut = nullptr;
        if (TILED) {
            device vec<T, 2>* carry = (device vec<T, 2>*) (carryBuffer + params.carryBase + (uint64_t) slot * 2 * params.carryStride);
            const uint64_t other = params.carryStride * sizeof(int32_t) / sizeof(vec<T, 2>);
            carryIn = (tile & 1) ? carry : carry + other;
            carryOut = (tile & 1) ? carry + other : carry;
        }
        const bool readCarry = TILED && tile > 0;
        const bool writeCarry = TILED && tile + 1 < numTiles;

        T H[NR];
        T F[NR];
        #pragma unroll
        for (uint r = 0; r < NR; r++) {
            H[r] = 0;
            F[r] = 0;
        }
        T hIn = 0, eIn = 0, diagIn = 0;
        ushort letter = padLetter;

        // in the last tile the wavefront ends at the last lane that holds query columns
        const int steps = subjectLength + (tile + 1 == numTiles ? (int) params.lastLane : 31);
        for (int t = 0; t < steps; t++) {
            // lane 0 starts the next row, the other lanes continue with what their left neighbour handed over
            ushort entering = padLetter;
            if (t < subjectLength) {
                const uchar raw = subject[t];
                entering = min(translate ? (ushort) letterTable[raw] : (ushort) raw, clampLetter);
            }
            letter = lane == 0 ? entering : letter;
            hIn = lane == 0 ? (T) 0 : hIn;
            eIn = lane == 0 ? (T) 0 : eIn;
            if (readCarry && lane == 0 && t < subjectLength) {
                const vec<T, 2> c = carryIn[t];
                hIn = c.x;
                eIn = c.y;
            }
            device const int8_t* scores = pssmLane + (uint) letter * params.pssmStride;
            T diag = diagIn;
            T e = eIn;
            diagIn = hIn;
            T rowMax = 0;
            #pragma unroll
            for (uint r = 0; r < NR; r++) {
                const T h = max(max((T) (diag + (T) scores[r]), e), max(F[r], (T) 0));
                diag = H[r];
                H[r] = h;
                const T opened = h - gapOpen;
                e = max(opened, (T) (e - gapExtend));
                F[r] = max(opened, (T) (F[r] - gapExtend));
                rowMax = max(rowMax, h);
            }
            // ties go to the smaller subject end, then to the smaller query end
            const int row = t - (int) lane;
            if (rowMax > best || (TILED && rowMax == best && row < bestRow)) {
                best = rowMax;
                bestRow = row;
                uint first = NR - 1;
                #pragma unroll
                for (uint r = NR - 1; r-- > 0; ) first = (H[r] == rowMax) ? r : first;
                bestCol = (int) ((tile * 32 + lane) * NR + first);
            }
            if (writeCarry && lane == 31 && row >= 0) carryOut[row] = vec<T, 2>(H[NR - 1], e);
            const vec<T, 3> handed = simd_shuffle_up(vec<T, 3>(H[NR - 1], e, (T) letter), 1);
            hIn = handed.x;
            eIn = handed.y;
            letter = (ushort) handed.z;
        }
        if (writeCarry) simdgroup_barrier(mem_flags::mem_device);
    }

    const T score = simd_max(best);
    const int subjectEnd = simd_min(best == score ? bestRow : INT_MAX);
    const int queryEnd = simd_min(best == score && bestRow == subjectEnd ? bestCol : INT_MAX);
    if (lane == 0) {
        outScores[params.scoresBase + listIdx] = (int32_t) score;
        outSubjectEnds[params.subjectEndsBase + listIdx] = score > 0 ? subjectEnd + 1 : 0;
        outQueryEnds[params.queryEndsBase + listIdx] = score > 0 ? queryEnd + 1 : 0;
    }
}

#define SW_ARGS \
    device const uchar*, device const uint64_t*, device const int32_t*, device const int8_t*, device int32_t*, \
    constant MarvMetalSwParams&, device const int32_t*, constant const uchar*, device int32_t*, device int32_t*, \
    device int32_t*, uint, uint, uint, uint
#define SW_SINGLE(N) \
    template [[host_name("sw_s_r" #N)]] kernel void sw_endpos<N, short, false>(SW_ARGS); \
    template [[host_name("sw_i_r" #N)]] kernel void sw_endpos<N, int, false>(SW_ARGS);
#define SW_TILED(N) \
    template [[host_name("sw_tiled_s_r" #N)]] kernel void sw_endpos<N, short, true>(SW_ARGS); \
    template [[host_name("sw_tiled_i_r" #N)]] kernel void sw_endpos<N, int, true>(SW_ARGS);
SW_SINGLE(1) SW_SINGLE(2) SW_SINGLE(3) SW_SINGLE(4) SW_SINGLE(5) SW_SINGLE(6) SW_SINGLE(7) SW_SINGLE(8)
SW_SINGLE(10) SW_SINGLE(12) SW_SINGLE(14) SW_SINGLE(16) SW_SINGLE(20) SW_SINGLE(24)
SW_TILED(4) SW_TILED(6) SW_TILED(8) SW_TILED(10) SW_TILED(12) SW_TILED(14) SW_TILED(16) SW_TILED(20) SW_TILED(24)
