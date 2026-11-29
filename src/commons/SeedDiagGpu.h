#ifndef RIBOSEEK_SEEDDIAGGPU_H
#define RIBOSEEK_SEEDDIAGGPU_H
// GPU seed-diagonal filter: for each pair (center, member, diagonal), the best ungapped segment of center[i] vs
// member[i - diagonal] (the member reverse-complemented for a reverse pair), match +1 / mismatch -1, an ambiguous
// position never matching, compared against a minimum score. Same rule and same result as DiagonalScore::reaches on
// PackedNt views (PackedNt.h).
// Device memory stays within a budget:
//   resident  all packed sequences fit next to the pair buffers: copied once, pairs stream through
//   gather    otherwise: each batch carries a compact copy of only the sequences its pairs reference (ids remapped)
// Two slots (pinned host staging + device buffers + a stream each) let the host fill one batch while the device
// works on the other. One host thread drives the object. No CUDA types here: SeedDiagGpu.cu holds the kernel, and
// SeedDiagGpuStub.cpp stands in when riboseek is built without CUDA.

#include "PackedNt.h"

#include <cstddef>
#include <cstdint>
#include <string>

class SeedDiagGpu {
public:
    SeedDiagGpu();
    ~SeedDiagGpu();

    // built with CUDA and a device is present
    static bool available();

    // free device memory (bytes), 0 when there is no device
    static size_t freeMemory();

    // set up for packed (must outlive this object) with at most budget bytes of device memory and batches of up to
    // batchPairs pairs; forceGather uses the gather mode even when everything would fit (testing); gatherThreads threads
    // (the calling one and helpers) stage a gather batch
    bool init(const PackedNt &packed, size_t budget, size_t batchPairs, bool forceGather, int gatherThreads, std::string &err);
    int gatherThreads() const;

    bool gatherMode() const;
    size_t batchPairs() const;
    size_t deviceBytes() const;

    // stage up to n pairs into slot (0 or 1) and start them on the device; returns the number accepted (gather mode
    // can take fewer when the batch's sequences fill the slot's buffer; at least 1 when n > 0), or SIZE_MAX on error.
    // center / member are PackedNt ids, the high bit of member marks a reverse pair; the slot must be free (collected)
    size_t submit(int slot, const uint32_t *center, const uint32_t *member, const int16_t *diag, size_t n, int minScore,
                  std::string &err);

    // wait for the slot's batch and copy its pass flags (1 = reaches the minimum score) to pass[0 .. accepted - 1]
    bool collect(int slot, uint8_t *pass, std::string &err);

    static const uint32_t REVERSE = 0x80000000u;

private:
    struct Impl;
    Impl *impl;
};

#endif
