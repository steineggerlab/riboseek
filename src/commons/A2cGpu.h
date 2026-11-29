#ifndef RIBOSEEK_A2CGPU_H
#define RIBOSEEK_A2CGPU_H
// align2clust's first-level pair decision on the GPU, for nucleotide input encoded into dinucleotide letters on the
// fly: per pair (query, target, k-mer diagonal; the target reverse-complemented for a reverse pair) the ungapped
// alignment on the diagonal (DistanceCalculator::computeUngappedAlignment, RESCORE_MODE_ALIGNMENT), its E-value test as
// a per-query minimum score, coverage, alignment length, nucleotide identity, the score-per-column gate and the
// 3-match seed of the banded alignment. Result per pair:
//   REJECT   align2clust drops the pair (cannot be covered, below the gate, no ungapped hit, no seed)
//   ACCEPT   the ungapped alignment meets every criterion
//   BANDED   align2clust would run its banded alignment (the CPU does, from the same ungapped alignment)
// With the banded stage on, the BANDED pairs are aligned on the GPU too (BANDED_ACCEPT / BANDED_REJECT): BlockAligner::
// bandedalign's procedure (forward and backward extensions anchored at the 3-match seed, affine gaps, X-drop, query
// composition-bias correction, the stitched alignment's E-value / identity / coverage / length criteria), but with a
// fixed band of 64 diagonals around the seed's instead of the block aligner's adaptive blocks: the same alignment
// whenever the block aligner's stays within that band, not identical otherwise. Pairs with a sequence longer than
// MAX_BANDED_LEN stay BANDED (CPU).
// The dinucleotide letter of position i depends on nucleotides i, i + 1 only (A C G T or other / past the end: 25
// states); the score / identity / letter-equality tables over these states come from the caller (its matrix and
// encoding), so the GPU and the CPU score the same letters. Same results as the CPU (exact integer / float steps).

#include "PackedNt.h"

#include <cstddef>
#include <cstdint>
#include <string>

class A2cGpu {
public:
    enum : uint8_t { REJECT = 0, ACCEPT = 1, BANDED = 2, BANDED_ACCEPT = 3, BANDED_REJECT = 4 };
    static const int MAX_BANDED_LEN = 2048;
    static const int STATES = 25;           // (first nucleotide 0..4) * 5 + (second 0..4), 4 = none
    static const uint32_t REVERSE = 0x80000000u;

    struct Criteria {
        float covThr = 0;
        int covMode = 0;
        float seqIdThr = 0;
        int seqIdMode = 0;
        int alnLenThr = 0;
        float scorePerColThr = 0;
        bool ungappedOnly = false;
        // the gate of the banded alignment as a per-query minimum ungapped score (align2clust's RIBOSEEK_A2C_GATE_*:
        // the ungapped E-value / bit score test, monotone in the score) instead of the score per column; host array of
        // one entry per sequence, copied by init (nullptr: the score-per-column gate)
        const int32_t *gateScore = nullptr;
    };

    // the banded stage: BlockAligner's gaps (negative; open includes the first extension), X-drop, and the query's
    // composition-bias correction (SubstitutionMatrix::calcLocalAaBiasCorrection, riboseek's 50-residue window) from
    // the numeric matrix: residue number of each letter state, alphabetSize x alphabetSize scores, background
    // frequencies
    struct Banded {
        bool on = false;
        int gapOpen = 0, gapExtend = 0, xDrop = 0, xDropIter = 16;   // X-drop: anti-diagonals in a row below best - xDrop
        bool compBias = false;
        float compBiasScale = 1;
        int alphabetSize = 0;
        const uint8_t *numOfState = nullptr;   // STATES entries
        const short *subMatrix = nullptr;      // alphabetSize * alphabetSize, row-major
        const double *pBack = nullptr;         // alphabetSize
    };

    A2cGpu();
    ~A2cGpu();

    static bool available();

    // packed (must outlive this object): the sequences, ids as in the pair lists; score / ident: STATES x STATES
    // tables [query state][target state] (ident: the two letters count as a nucleotide identity); minScore[id]: the
    // smallest ungapped score whose E-value passes for query id (INT32_MAX: none). Refuses (false, err) when the
    // sequences and the pair buffers need more than budget bytes of device memory or half of the free memory.
    bool init(const PackedNt &packed, const int *score, const uint8_t *ident, const int32_t *minScore,
              const Criteria &criteria, const Banded &banded, size_t budget, size_t batchPairs, std::string &err);

    size_t deviceBytes() const;

    // cls[k] for pair k: query id, target id (| REVERSE: reverse-complemented), k-mer diagonal as align2clust reads it
    bool classify(const uint32_t *query, const uint32_t *target, const uint16_t *diagonal, size_t n, uint8_t *cls,
                  std::string &err, int32_t *debug = nullptr);
    // score[k]: the ungapped alignment's score on pair k's diagonal (classify's, whatever the criteria)
    bool ungappedScores(const uint32_t *query, const uint32_t *target, const uint16_t *diagonal, size_t n, int32_t *score,
                        std::string &err);
    // debug (when given): DEBUG_INTS per pair for the GPU-aligned banded pairs: seed q, seed t, forward score / i / j,
    // backward score / i / j, stitched raw score, length, identities
    static const int DEBUG_INTS = 11;

private:
    struct Impl;
    Impl *impl;
};

#endif
