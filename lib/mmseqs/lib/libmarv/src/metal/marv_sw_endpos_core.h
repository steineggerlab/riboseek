// Smith-Waterman with affine gaps over a PSSM, one subject per call: score and exclusive end positions. Used by the SIMD
// backend and as the reference for the Metal kernels (sw_metal.metal), which must give the same result, as must the
// CUDA kernel: a gap of length n costs gapopen + (n - 1) * gapextend (both negative), ties go to the smaller subject
// end, then to the smaller query end.
#ifndef MARV_SW_ENDPOS_CORE_H
#define MARV_SW_ENDPOS_CORE_H

#ifdef __METAL_VERSION__
#define MARV_SW_DEVICE device
#define MARV_SW_TABLE constant
#else
#include <cstdint>
#define MARV_SW_DEVICE
#define MARV_SW_TABLE
#endif

struct MarvSwEndposResult {
    int score;
    int subjectEndExcl;
    int queryEndExcl;
};

// pssm[letter * pssmStride + q] scores query column q against a subject letter. H and F hold queryLength ints each
// and are overwritten. table (used if translate) maps stored bytes to letters; letters past the alphabet are clamped.
inline MarvSwEndposResult marvSwEndposOne(
    MARV_SW_DEVICE const char* subject, int subjectLength,
    MARV_SW_DEVICE const int8_t* pssm, int pssmStride, int queryLength, int alphabetSize,
    MARV_SW_TABLE const uint8_t* table, bool translate,
    int gapopen, int gapextend,
    MARV_SW_DEVICE int* H, MARV_SW_DEVICE int* F
) {
    const int NEG = -(1 << 29);
    for (int q = 0; q < queryLength; q++) {
        H[q] = 0;
        F[q] = NEG;
    }
    MarvSwEndposResult best;
    best.score = 0;
    best.subjectEndExcl = 0;
    best.queryEndExcl = 0;
    const int clampLetter = alphabetSize - 1;
    for (int i = 0; i < subjectLength; i++) {
        const int raw = (int)(uint8_t) subject[i];
        int letter = translate ? (int) table[raw] : raw;
        if (letter > clampLetter) {
            letter = clampLetter;
        }
        MARV_SW_DEVICE const int8_t* row = pssm + letter * pssmStride;
        int E = NEG;
        int diag = 0;
        int left = 0;
        for (int q = 0; q < queryLength; q++) {
            const int eOpen = left + gapopen;
            const int eExt = E + gapextend;
            E = eOpen > eExt ? eOpen : eExt;
            const int up = H[q];
            const int fOpen = up + gapopen;
            const int fExt = F[q] + gapextend;
            const int f = fOpen > fExt ? fOpen : fExt;
            F[q] = f;
            int h = diag + (int) row[q];
            if (h < E) {
                h = E;
            }
            if (h < f) {
                h = f;
            }
            if (h < 0) {
                h = 0;
            }
            H[q] = h;
            diag = up;
            left = h;
            if (h > best.score) {
                best.score = h;
                best.subjectEndExcl = i + 1;
                best.queryEndExcl = q + 1;
            }
        }
    }
    return best;
}

#endif
