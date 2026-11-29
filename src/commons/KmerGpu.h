#ifndef RIBOSEEK_KMERGPU_H
#define RIBOSEEK_KMERGPU_H
// One hash range of linclust's k-mer records on the GPU: sort them (kmermatcher's
// compareRepSequenceAndIdAndPosReverse), run assignGroup's modes on the resident, sorted records (longest center,
// adjacent-sequence center, count-table center; the center swaps and adjacency marks of one mode stay for the next, as
// on the CPU) and sort each mode's pairs (compareRepSequenceAndIdAndDiagReverse). The device holds only the range:
// per record its k-mer, 64-bit sequence key, position, sequence length, count-table value and the 6 adjacent letters, all
// supplied by the caller (no per-sequence table on the device, so any number of sequences works); the count-table
// setup returns per-record increments for the caller's table. Records arrive and pairs leave as plain arrays.

#include <cstddef>
#include <cstdint>
#include <string>

class KmerGpu {
public:
    enum Mode { LONGEST = 0, ADJACENT = 1, COUNT_TABLE = 2 };

    struct Params {
        float covThr = 0;
        int covMode = 0;
        bool includeOnlyExtendable = false;
        bool includeAdjacency = false;
        int alphabet = 0;                    // adjacency letters (subMatrix is alphabet x alphabet, row-major)
        const short *subMatrix = nullptr;
    };

    KmerGpu();
    ~KmerGpu();

    static bool available();

    // device buffers for ranges of up to capacity() records within budget bytes (and half of the free memory)
    bool init(const Params &params, size_t budget, std::string &err);
    size_t capacity() const;

    // upload n records (adj: 6 letters in the low 6 bytes) and sort them; their k-mer groups are found once here
    bool load(const uint64_t *kmer, const uint64_t *id, const int32_t *pos, const int32_t *len, const int16_t *count,
              const uint64_t *adj, size_t n, std::string &err);

    // one assignGroup pass over the loaded records; setupCountTable: count[k] increments per record (n bytes, to host)
    // in the order the records were loaded in, instead of pairs (call it right after load); otherwise the pairs stay on
    // the device (pairs = their number)
    bool assign(Mode mode, bool setupCountTable, size_t &pairs, uint8_t *increments, std::string &err);

    // the last assign's pairs sorted by (center without strand bit, member key, diagonal), to host arrays; lenDiff
    // (optional): center length - member length
    bool pairsToHost(uint64_t *rep, uint64_t *id, int32_t *diagonal, int32_t *lenDiff, std::string &err);

private:
    struct Impl;
    Impl *impl;
};

#endif
