#ifndef RIBOSEEK_SEQSTORE_H
#define RIBOSEEK_SEQSTORE_H
// Nucleotide sequence store for databases of any size: 64-bit sequence ids, 2-bit codes plus ambiguity runs, in shards
// that are memory-mapped (resident memory bounded by the page cache, not by the store). The codes use PackedNt's layout
// (A C G T/U = 0 1 2 3, 32 nucleotides per 64-bit word, nucleotide i in bits 2 (i % 32) of word i / 32, every sequence
// starting on a word), so a sequence's words are handed out in place; an ambiguous letter is 0 in the codes and is kept,
// with its letter, as a run in the ambiguity file. Lower case is not kept (letters are stored upper case), U is stored
// as T.
// Directory layout:
//   meta            text: "riboseek seqstore 1", then "shard <k> <first id> <sequences> <words> <runs>" lines
//   <k>.seq         the code words
//   <k>.idx         per sequence: uint64 word offset, uint32 length, uint32 runs, uint64 first run (24 bytes)
//   <k>.amb         ambiguity runs: uint64 = start (32 bits) | length - 1 (24 bits) | letter (8 bits)
//   <k>.names       one name per line, in id order
// Ids are global: shard k holds first .. first + sequences - 1.

#include "PackedNt.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

class SeqStore {
public:
    struct IdxRec {
        uint64_t word;
        uint32_t len;
        uint32_t runs;
        uint64_t run;
    };

    static uint64_t packRun(uint32_t start, uint32_t len, char letter) {
        return (static_cast<uint64_t>(start) << 32) | (static_cast<uint64_t>(len - 1) << 8) | static_cast<unsigned char>(letter);
    }
    static uint32_t runStart(uint64_t r) { return static_cast<uint32_t>(r >> 32); }
    static uint32_t runLen(uint64_t r) { return static_cast<uint32_t>((r >> 8) & 0xFFFFFF) + 1; }
    static char runLetter(uint64_t r) { return static_cast<char>(r & 0xFF); }
    static const uint32_t MAX_RUN = 1u << 24;

    ~SeqStore() { close(); }

    bool open(const std::string &directory, std::string &err) {
        close();
        dir = directory;
        std::ifstream meta(dir + "/meta");
        std::string line;
        if (!std::getline(meta, line) || line != "riboseek seqstore 1") {
            err = dir + "/meta: not a riboseek seqstore";
            return false;
        }
        while (std::getline(meta, line)) {
            std::istringstream ls(line);
            std::string key;
            Shard s;
            size_t k;
            if (!(ls >> key) || key != "shard" || !(ls >> k >> s.first >> s.n >> s.words >> s.runs)) continue;
            if (k != shards.size()) {
                err = dir + "/meta: shards out of order";
                return false;
            }
            if (!mapFile(dir + "/" + std::to_string(k) + ".idx", s.n * sizeof(IdxRec), reinterpret_cast<void **>(&s.idx), err) ||
                !mapFile(dir + "/" + std::to_string(k) + ".seq", s.words * sizeof(uint64_t), reinterpret_cast<void **>(&s.code), err) ||
                !mapFile(dir + "/" + std::to_string(k) + ".amb", s.runs * sizeof(uint64_t), reinterpret_cast<void **>(&s.amb), err)) {
                return false;
            }
            for (size_t i = 0; i < s.n; i++) maxLen = std::max<size_t>(maxLen, s.idx[i].len);
            total = s.first + s.n;
            shards.push_back(s);
        }
        if (shards.empty()) {
            err = dir + "/meta: no shards";
            return false;
        }
        zeros.assign((maxLen + 63) / 64 + 1, 0);
        return true;
    }

    void close() {
        for (Shard &s : shards) {
            if (s.idx != nullptr && s.n > 0) munmap(s.idx, s.n * sizeof(IdxRec));
            if (s.code != nullptr && s.words > 0) munmap(s.code, s.words * sizeof(uint64_t));
            if (s.amb != nullptr && s.runs > 0) munmap(s.amb, s.runs * sizeof(uint64_t));
        }
        shards.clear();
        total = 0;
        maxLen = 0;
    }

    uint64_t size() const { return total; }
    // the mapped bytes (index, codes, ambiguity runs): what random reads of the whole store keep in the page cache
    uint64_t bytes() const {
        uint64_t b = 0;
        for (const Shard &s : shards) b += s.n * sizeof(IdxRec) + (s.words + s.runs) * sizeof(uint64_t);
        return b;
    }
    size_t maxLength() const { return maxLen; }
    size_t shardCount() const { return shards.size(); }
    uint64_t shardFirst(size_t k) const { return shards[k].first; }
    uint64_t shardSize(size_t k) const { return shards[k].n; }
    std::string shardNames(size_t k) const { return dir + "/" + std::to_string(k) + ".names"; }

    const IdxRec &rec(uint64_t id) const {
        const Shard &s = shardOf(id);
        return s.idx[id - s.first];
    }
    size_t length(uint64_t id) const { return rec(id).len; }
    uint32_t runCount(uint64_t id) const { return rec(id).runs; }

    // PackedNt view: the code words in place; the bad mask from the runs into bad (or a shared zero mask)
    PackedNt::View view(uint64_t id, std::vector<uint64_t> &bad) const {
        const Shard &s = shardOf(id);
        const IdxRec &r = s.idx[id - s.first];
        const uint64_t *mask = zeros.data();
        if (r.runs > 0) {
            bad.assign((r.len + 63) / 64, 0);
            for (uint32_t k = 0; k < r.runs; k++) {
                const uint64_t run = s.amb[r.run + k];
                for (uint32_t i = runStart(run); i < runStart(run) + runLen(run) && i < r.len; i++) bad[i >> 6] |= uint64_t(1) << (i & 63);
            }
            mask = bad.data();
        }
        return PackedNt::View{s.code + r.word, mask, r.len};
    }

    // the sequence in upper-case letters (ambiguous positions with their letter)
    void decode(uint64_t id, std::string &out) const {
        static const char nt[4] = {'A', 'C', 'G', 'T'};
        const Shard &s = shardOf(id);
        const IdxRec &r = s.idx[id - s.first];
        out.resize(r.len);
        const uint64_t *w = s.code + r.word;
        for (uint32_t i = 0; i < r.len; i++) out[i] = nt[(w[i >> 5] >> (2 * (i & 31))) & 3];
        for (uint32_t k = 0; k < r.runs; k++) {
            const uint64_t run = s.amb[r.run + k];
            for (uint32_t i = runStart(run); i < runStart(run) + runLen(run) && i < r.len; i++) out[i] = runLetter(run);
        }
    }

private:
    struct Shard {
        uint64_t first = 0, n = 0, words = 0, runs = 0;
        IdxRec *idx = nullptr;
        uint64_t *code = nullptr, *amb = nullptr;
    };

    const Shard &shardOf(uint64_t id) const {
        size_t lo = 0, hi = shards.size();
        while (hi - lo > 1) {
            const size_t mid = (lo + hi) / 2;
            if (shards[mid].first <= id) lo = mid; else hi = mid;
        }
        return shards[lo];
    }

    static bool mapFile(const std::string &f, size_t bytes, void **out, std::string &err) {
        *out = nullptr;
        if (bytes == 0) return true;
        const int fd = ::open(f.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + f; return false; }
        struct stat st;
        if (fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) < bytes) {
            ::close(fd);
            err = f + ": shorter than the meta says";
            return false;
        }
        void *m = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) { err = "cannot map " + f; return false; }
        *out = m;
        return true;
    }

    std::string dir;
    std::vector<Shard> shards;
    uint64_t total = 0;
    size_t maxLen = 0;
    std::vector<uint64_t> zeros;
};

#endif
