#ifndef RIBOSEEK_PACKEDNT_H
#define RIBOSEEK_PACKEDNT_H
// 2-bit packed nucleotides of a nucleotide db, built once, for word-level comparisons (32 nucleotides per 64-bit word):
// A C G T/U = 0 1 2 3 (either case), any other letter = 0 with its bit set in a 1-bit-per-nucleotide 'bad' mask (a bad
// position never matches). Each sequence starts on a word boundary; nucleotide i of a sequence is in bits 2 (i % 32) of
// its code word i / 32 and bit i % 64 of its bad word i / 64. Indexed by reader id; any reader with getSize(),
// getSeqLen(id) and getData(id, thread) (DBReader<unsigned int>) can be packed.
// Storage: the heap, or (build with a path) a memory-mapped scratch file holding every array including the
// per-sequence offsets and lengths, so resident memory is bounded by the page cache whatever the db size; the file is
// unlinked as soon as it is mapped (nothing is left behind, even after a crash).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef OPENMP
#include <omp.h>
#endif

// read-only view of one of PackedNt's arrays (the interface its callers used on the vectors)
template <typename T>
struct PackedSpan {
    const T *p = nullptr;
    size_t n = 0;
    const T *data() const { return p; }
    size_t size() const { return n; }
    const T &operator[](size_t i) const { return p[i]; }
    const T *begin() const { return p; }
    const T *end() const { return p + n; }
};

class PackedNt {
public:
    struct View {
        const uint64_t *code;
        const uint64_t *bad;
        size_t len;
    };

    PackedNt() = default;
    PackedNt(const PackedNt &) = delete;
    PackedNt &operator=(const PackedNt &) = delete;
    ~PackedNt() { release(); }

    // path: a scratch file for the arrays (empty: the heap); false if the file cannot be made (err)
    template <typename Reader>
    bool build(Reader &db, int threads, const std::string &path, std::string &err) {
        release();
        const size_t n = db.getSize();
        // pass 1: the sizes, without a per-sequence table
        size_t nCode = 0, nBad = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:nCode, nBad)
        for (size_t id = 0; id < n; id++) {
            const size_t L = db.getSeqLen(id);
            nCode += (L + 31) / 32;
            nBad += (L + 63) / 64;
        }
        if (allocate(n, nCode, nBad, path, err) == false) return false;
        // pass 2: offsets and lengths, in place
        codeOffW[0] = 0;
        badOffW[0] = 0;
        for (size_t id = 0; id < n; id++) {
            const size_t L = db.getSeqLen(id);
            lensW[id] = L;
            codeOffW[id + 1] = codeOffW[id] + (L + 31) / 32;
            badOffW[id + 1] = badOffW[id] + (L + 63) / 64;
        }
        // pass 3: the words (zeroed: fresh file pages / value-initialized vectors)
        uint8_t map[256];
        for (int c = 0; c < 256; c++) map[c] = 4;
        map['A'] = map['a'] = 0; map['C'] = map['c'] = 1; map['G'] = map['g'] = 2;
        map['T'] = map['t'] = map['U'] = map['u'] = 3;
#pragma omp parallel for schedule(dynamic, 10000) num_threads(threads)
        for (size_t id = 0; id < n; id++) {
            int thread = 0;
#ifdef OPENMP
            thread = omp_get_thread_num();
#endif
            const unsigned char *s = reinterpret_cast<const unsigned char *>(db.getData(id, thread));
            uint64_t *cw = codesW + codeOffW[id];
            uint64_t *bw = badsW + badOffW[id];
            for (size_t i = 0; i < lensW[id]; i++) {
                const uint8_t v = map[s[i]];
                if (v < 4) {
                    cw[i >> 5] |= static_cast<uint64_t>(v) << (2 * (i & 31));
                } else {
                    bw[i >> 6] |= uint64_t(1) << (i & 63);
                }
            }
        }
        return true;
    }

    template <typename Reader>
    void build(Reader &db, int threads) {
        std::string err;
        build(db, threads, "", err);
    }

    // from sequences already packed: n sequences, lengths len(i), and their views (code / bad words in this layout,
    // e.g. from a SeqStore or a joined pair file) copied in; heap storage
    template <typename LenFn, typename ViewFn>
    void assemble(size_t n, LenFn len, ViewFn view, int threads) {
        release();
        size_t nCode = 0, nBad = 0;
        for (size_t i = 0; i < n; i++) {
            nCode += (len(i) + 31) / 32;
            nBad += (len(i) + 63) / 64;
        }
        std::string err;
        allocate(n, nCode, nBad, "", err);
        codeOffW[0] = 0;
        badOffW[0] = 0;
        for (size_t i = 0; i < n; i++) {
            lensW[i] = len(i);
            codeOffW[i + 1] = codeOffW[i] + (lensW[i] + 31) / 32;
            badOffW[i + 1] = badOffW[i] + (lensW[i] + 63) / 64;
        }
#pragma omp parallel for schedule(dynamic, 10000) num_threads(threads)
        for (size_t i = 0; i < n; i++) {
            const View v = view(i);
            std::copy(v.code, v.code + (codeOffW[i + 1] - codeOffW[i]), codesW + codeOffW[i]);
            std::copy(v.bad, v.bad + (badOffW[i + 1] - badOffW[i]), badsW + badOffW[i]);
        }
    }

    View get(size_t id) const { return View{codesW + codeOffW[id], badsW + badOffW[id], lensW[id]}; }

    // the packed arrays, for copying to a device: codes / bads of sequence id start at codeOffsets()[id] /
    // badOffsets()[id] (n + 1 entries)
    size_t size() const { return n_; }
    PackedSpan<uint64_t> codeWords() const { return PackedSpan<uint64_t>{codesW, nCode_}; }
    PackedSpan<uint64_t> badWords() const { return PackedSpan<uint64_t>{badsW, nBad_}; }
    PackedSpan<size_t> codeOffsets() const { return PackedSpan<size_t>{codeOffW, n_ + 1}; }
    PackedSpan<size_t> badOffsets() const { return PackedSpan<size_t>{badOffW, n_ + 1}; }
    PackedSpan<size_t> lengths() const { return PackedSpan<size_t>{lensW, n_}; }
    bool mapped() const { return region != nullptr; }

    size_t bytes() const { return (nCode_ + nBad_) * sizeof(uint64_t); }

    // codes of nucleotides p .. p + 31 (positions outside 0 .. len - 1 read as 0)
    static uint64_t codes32(const View &v, long p) {
        if (p <= -32 || p >= static_cast<long>(v.len)) return 0;
        if (p < 0) return codes32(v, 0) << (2 * (-p));
        const size_t nw = (v.len + 31) / 32;
        const size_t wi = static_cast<size_t>(p) >> 5;
        const int sh = 2 * (p & 31);
        uint64_t x = v.code[wi] >> sh;
        if (sh != 0 && wi + 1 < nw) x |= v.code[wi + 1] << (64 - sh);
        return x;
    }

    // bad bits of nucleotides p .. p + 31 (low 32 bits; positions outside the sequence read as bad)
    static uint32_t bad32(const View &v, long p) {
        if (p <= -32 || p >= static_cast<long>(v.len)) return 0xFFFFFFFFu;
        if (p < 0) return (bad32(v, 0) << (-p)) | ((uint32_t(1) << (-p)) - 1);
        const size_t nw = (v.len + 63) / 64;
        const size_t wi = static_cast<size_t>(p) >> 6;
        const int sh = p & 63;
        uint64_t x = v.bad[wi] >> sh;
        if (sh > 32 && wi + 1 < nw) x |= v.bad[wi + 1] << (64 - sh);
        uint32_t b = static_cast<uint32_t>(x);
        const long rest = static_cast<long>(v.len) - p;
        if (rest < 32) b |= ~((uint32_t(1) << rest) - 1);
        return b;
    }

    // reverse the 32 2-bit groups of a word
    static uint64_t rev2(uint64_t x) {
        x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
        x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
        return __builtin_bswap64(x);
    }

    static uint32_t rev32(uint32_t x) {
        x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
        x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
        x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
        return __builtin_bswap32(x);
    }

    // reverse complement of a sequence into caller buffers (same layout); returns its view
    static View reverseComplement(const View &v, std::vector<uint64_t> &code, std::vector<uint64_t> &bad) {
        const size_t L = v.len;
        const size_t nc = (L + 31) / 32;
        code.assign(nc, 0);
        bad.assign((L + 63) / 64, 0);
        for (size_t k = 0; k < nc; k++) {
            // rc positions 32k .. 32k + 31 = forward positions L - 1 - 32k down to L - 32 - 32k
            const long s = static_cast<long>(L) - 32 - 32 * static_cast<long>(k);
            code[k] = ~rev2(codes32(v, s));
            const uint64_t b = rev32(bad32(v, s));
            bad[k >> 1] |= b << (32 * (k & 1));
        }
        // the last words carry positions >= L: clear their bad bits beyond L is not needed (never read in range),
        // but keep the bit layout clean
        if (L & 63) bad.back() &= (uint64_t(1) << (L & 63)) - 1;
        return View{code.data(), bad.data(), L};
    }

    // match bits (bit t = nucleotide t equal and not bad) of a[i .. i + 31] against b[j .. j + 31]
    static uint32_t match32(const View &a, long i, const View &b, long j) {
        uint64_t eq = ~(codes32(a, i) ^ codes32(b, j));
        eq &= eq >> 1;
        eq &= 0x5555555555555555ULL;
        eq = (eq | (eq >> 1)) & 0x3333333333333333ULL;
        eq = (eq | (eq >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
        eq = (eq | (eq >> 4)) & 0x00FF00FF00FF00FFULL;
        eq = (eq | (eq >> 8)) & 0x0000FFFF0000FFFFULL;
        eq = (eq | (eq >> 16)) & 0x00000000FFFFFFFFULL;
        return static_cast<uint32_t>(eq) & ~(bad32(a, i) | bad32(b, j));
    }

private:
    // the arrays: heap vectors, or one mapped file region [codeOff | badOff | lens | codes | bads]
    bool allocate(size_t n, size_t nCode, size_t nBad, const std::string &path, std::string &err) {
        n_ = n;
        nCode_ = nCode;
        nBad_ = nBad;
        if (path.empty()) {
            heapOff.assign(2 * (n + 1) + n, 0);
            heapWords.assign(nCode + nBad, 0);
            codeOffW = heapOff.data();
            badOffW = codeOffW + (n + 1);
            lensW = badOffW + (n + 1);
            codesW = heapWords.data();
            badsW = codesW + nCode;
            return true;
        }
        regionBytes = (3 * n + 2) * sizeof(size_t) + (nCode + nBad) * sizeof(uint64_t);
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { err = "cannot create " + path; return false; }
        if (ftruncate(fd, static_cast<off_t>(regionBytes)) != 0) {
            ::close(fd);
            unlink(path.c_str());
            err = "cannot size " + path + " to " + std::to_string(regionBytes) + " bytes";
            return false;
        }
        void *m = mmap(nullptr, regionBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        unlink(path.c_str());
        if (m == MAP_FAILED) { err = "cannot map " + path; return false; }
        region = m;
        codeOffW = static_cast<size_t *>(m);
        badOffW = codeOffW + (n + 1);
        lensW = badOffW + (n + 1);
        codesW = reinterpret_cast<uint64_t *>(lensW + n);
        badsW = codesW + nCode;
        return true;
    }

    void release() {
        if (region != nullptr) munmap(region, regionBytes);
        region = nullptr;
        regionBytes = 0;
        std::vector<size_t>().swap(heapOff);
        std::vector<uint64_t>().swap(heapWords);
        codeOffW = badOffW = lensW = nullptr;
        codesW = badsW = nullptr;
        n_ = nCode_ = nBad_ = 0;
    }

    size_t n_ = 0, nCode_ = 0, nBad_ = 0;
    size_t *codeOffW = nullptr, *badOffW = nullptr, *lensW = nullptr;
    uint64_t *codesW = nullptr, *badsW = nullptr;
    std::vector<size_t> heapOff;
    std::vector<uint64_t> heapWords;
    void *region = nullptr;
    size_t regionBytes = 0;
};

// best ungapped segment of a diagonal (match +1, mismatch -1), 8 nucleotides per step through a per-byte table of
// (sum, best prefix, best suffix, best segment); Kadane's carried score c enters each byte as best = max(best, seg,
// c + prefix) and c = max(suffix, c + sum)
class DiagonalScore {
public:
    DiagonalScore() {
        for (int m = 0; m < 256; m++) {
            int sum = 0, pre = 0, cur = 0, seg = 0;
            for (int t = 0; t < 8; t++) {
                const int x = ((m >> t) & 1) ? 1 : -1;
                sum += x;
                pre = std::max(pre, sum);
                cur = std::max(0, cur + x);
                seg = std::max(seg, cur);
            }
            int suf = 0, s = 0;
            for (int t = 7; t >= 0; t--) {
                s += ((m >> t) & 1) ? 1 : -1;
                suf = std::max(suf, s);
            }
            tab[m] = Entry{static_cast<int8_t>(sum), static_cast<int8_t>(pre), static_cast<int8_t>(suf), static_cast<int8_t>(seg)};
        }
    }

    // the best segment score of center[i] vs member[i - diag], at most cap
    int best(const PackedNt::View &a, const PackedNt::View &b, int diag, int cap) const {
        const long i0 = std::max(0, diag);
        const long i1 = std::min(static_cast<long>(a.len), static_cast<long>(b.len) + diag);
        int top = 0, c = 0;
        for (long i = i0; i < i1 && top < cap; i += 32) {
            uint32_t m = PackedNt::match32(a, i, b, i - diag);
            const long n = i1 - i;
            if (n < 32) m &= (uint32_t(1) << n) - 1;
            for (int byte = 0; byte < 4; byte++) {
                const Entry &e = tab[(m >> (8 * byte)) & 0xFF];
                top = std::max(top, std::max(static_cast<int>(e.seg), c + e.pre));
                c = std::max(static_cast<int>(e.suf), c + e.sum);
            }
        }
        return std::min(top, cap);
    }

    // true once a segment of center[i] vs member[i - diag] scores >= minScore
    bool reaches(const PackedNt::View &a, const PackedNt::View &b, int diag, int minScore) const {
        const long i0 = std::max(0, diag);
        const long i1 = std::min(static_cast<long>(a.len), static_cast<long>(b.len) + diag);
        int best = 0, c = 0;
        for (long i = i0; i < i1; i += 32) {
            uint32_t m = PackedNt::match32(a, i, b, i - diag);
            const long n = i1 - i;
            if (n < 32) m &= (uint32_t(1) << n) - 1;  // past the end: mismatches, which cannot raise the best segment
            for (int byte = 0; byte < 4; byte++) {
                const Entry &e = tab[(m >> (8 * byte)) & 0xFF];
                best = std::max(best, std::max(static_cast<int>(e.seg), c + e.pre));
                c = std::max(static_cast<int>(e.suf), c + e.sum);
                if (best >= minScore) return true;
            }
        }
        return false;
    }

private:
    struct Entry { int8_t sum, pre, suf, seg; };
    Entry tab[256];
};

#endif
