// A2cGpu without CUDA: no device, every call refuses (align2clust then decides every pair on the CPU)
#include "A2cGpu.h"

struct A2cGpu::Impl {};

A2cGpu::A2cGpu() : impl(nullptr) {}
A2cGpu::~A2cGpu() {}
bool A2cGpu::available() { return false; }
size_t A2cGpu::deviceBytes() const { return 0; }
bool A2cGpu::init(const PackedNt &, const int *, const uint8_t *, const int32_t *, const Criteria &, const Banded &, size_t, size_t,
                  std::string &err) {
    err = "riboseek was built without CUDA";
    return false;
}
bool A2cGpu::ungappedScores(const uint32_t *, const uint32_t *, const uint16_t *, size_t, int32_t *, std::string &err) {
    err = "riboseek was built without CUDA";
    return false;
}
bool A2cGpu::classify(const uint32_t *, const uint32_t *, const uint16_t *, size_t, uint8_t *, std::string &err, int32_t *) {
    err = "riboseek was built without CUDA";
    return false;
}
