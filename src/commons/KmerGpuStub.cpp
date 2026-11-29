// KmerGpu without CUDA: no device, every call refuses (the k-mer matcher then sorts and assigns on the CPU)
#include "KmerGpu.h"

struct KmerGpu::Impl {};

KmerGpu::KmerGpu() : impl(nullptr) {}
KmerGpu::~KmerGpu() {}
bool KmerGpu::available() { return false; }
size_t KmerGpu::capacity() const { return 0; }
bool KmerGpu::init(const Params &, size_t, std::string &err) {
    err = "riboseek was built without CUDA";
    return false;
}
bool KmerGpu::load(const uint64_t *, const uint64_t *, const int32_t *, const int32_t *, const int16_t *, const uint64_t *,
                   size_t, std::string &err) {
    err = "riboseek was built without CUDA";
    return false;
}
bool KmerGpu::assign(Mode, bool, size_t &pairs, uint8_t *, std::string &err) {
    pairs = 0;
    err = "riboseek was built without CUDA";
    return false;
}
bool KmerGpu::pairsToHost(uint64_t *, uint64_t *, int32_t *, int32_t *, std::string &err) {
    err = "riboseek was built without CUDA";
    return false;
}
