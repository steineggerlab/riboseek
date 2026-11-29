// SeedDiagGpu without CUDA: no device, every call refuses (SeedDiagFilter then runs on the CPU only)
#include "SeedDiagGpu.h"

struct SeedDiagGpu::Impl {};

SeedDiagGpu::SeedDiagGpu() : impl(nullptr) {}
SeedDiagGpu::~SeedDiagGpu() {}
bool SeedDiagGpu::available() { return false; }
size_t SeedDiagGpu::freeMemory() { return 0; }
int SeedDiagGpu::gatherThreads() const { return 0; }
bool SeedDiagGpu::init(const PackedNt &, size_t, size_t, bool, int, std::string &err) {
    err = "riboseek was built without CUDA";
    return false;
}
bool SeedDiagGpu::gatherMode() const { return false; }
size_t SeedDiagGpu::batchPairs() const { return 0; }
size_t SeedDiagGpu::deviceBytes() const { return 0; }
size_t SeedDiagGpu::submit(int, const uint32_t *, const uint32_t *, const int16_t *, size_t, int, std::string &err) {
    err = "riboseek was built without CUDA";
    return SIZE_MAX;
}
bool SeedDiagGpu::collect(int, uint8_t *, std::string &err) {
    err = "riboseek was built without CUDA";
    return false;
}
