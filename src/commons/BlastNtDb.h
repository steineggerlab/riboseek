#ifndef RIBOSEEK_BLASTNTDB_H
#define RIBOSEEK_BLASTNTDB_H
// Read-only, memory-mapped access to a BLAST nucleotide database (makeblastdb -dbtype nucl, format v4 or v5; one
// volume or an alias .nal listing volumes), indexed by OID (0 .. n - 1 across the volumes in DBLIST order). Only the
// .nin and .nsq files are read; deflines (.nhr) and the LMDB/taxonomy files are not used.
//   .nin  big-endian: version, db type (0 = nucleotide), [v5: volume number], title, [v5: LMDB name], date, number of
//         OIDs, total length (64-bit little-endian), max length, then header / sequence / ambiguity offset arrays
//         (n + 1 entries each, 32-bit big-endian)
//   .nsq  a 0 byte, then per sequence its bases at 2 bits (A C G T = 0 1 2 3, first base in the high bits; the last
//         byte holds the number of bases it carries in its low 2 bits), then its ambiguity table: a count word
//         (high bit = 64-bit entries), then per run of one ambiguous letter its NCBI4na code (A 1 C 2 G 4 T 8, N 15), run
//         length - 1 and offset, as one 32-bit word (4 / 4 / 24 bits) or two (4 / 12 / 16 unused, then the offset);
//         ambiguous positions carry a random base in the 2-bit stream
// view() unpacks one sequence into PackedNt's layout (32 nucleotides per word, first in the low bits, plus a bad mask
// set at every ambiguous position), so the PackedNt / DiagonalScore comparisons run on it unchanged.

#include "PackedNt.h"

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

class BlastNtDb {
public:
    ~BlastNtDb() { close(); }

    // path without extension; reads <path>.nal if present, else the single volume <path>.nin / <path>.nsq
    bool open(const std::string &path, std::string &err) {
        close();
        std::vector<std::string> vols;
        if (exists(path + ".nal")) {
            if (!readAlias(path, vols, err)) return false;
        } else {
            vols.push_back(path);
        }
        size_t first = 0;
        for (const std::string &v : vols) {
            Volume vol;
            if (!openVolume(v, vol, err)) return false;
            vol.first = first;
            first += vol.n;
            volumes.push_back(vol);
        }
        total = first;
        return true;
    }

    void close() {
        for (Volume &v : volumes) {
            if (v.nin != nullptr) munmap(const_cast<uint8_t *>(v.nin), v.ninSize);
            if (v.nsq != nullptr) munmap(const_cast<uint8_t *>(v.nsq), v.nsqSize);
        }
        volumes.clear();
        total = 0;
    }

    size_t size() const { return total; }

    struct Seq {
        const uint8_t *base;   // packed bases
        const uint8_t *amb;    // ambiguity table (count word first), or nullptr when there is none
        size_t len;
    };

    Seq get(size_t oid) const {
        const Volume &v = volume(oid);
        const size_t i = oid - v.first;
        const uint32_t s = be32(v.seqOff + 4 * i), a = be32(v.ambOff + 4 * i), e = be32(v.seqOff + 4 * (i + 1));
        const uint8_t *p = v.nsq + s;
        const size_t bytes = a - s;
        const size_t len = bytes == 0 ? 0 : 4 * (bytes - 1) + (p[bytes - 1] & 3);
        return Seq{p, e > a ? v.nsq + a : nullptr, len};
    }

    size_t length(size_t oid) const { return get(oid).len; }

    // calls f(position, run length, NCBI4na code) for each ambiguity run of a sequence
    template <typename F>
    static void forAmbiguity(const Seq &s, F f) {
        if (s.amb == nullptr) return;
        const uint32_t head = be32(s.amb);
        const bool wide = (head & 0x80000000u) != 0;
        const uint32_t words = head & 0x7FFFFFFFu;
        for (uint32_t w = 1; w <= words; w++) {
            const uint32_t x = be32(s.amb + 4 * w);
            if (wide) {
                const uint32_t pos = be32(s.amb + 4 * (w + 1));
                w++;
                f(static_cast<size_t>(pos), static_cast<size_t>(((x >> 16) & 0xFFF) + 1), static_cast<int>(x >> 28));
            } else {
                f(static_cast<size_t>(x & 0xFFFFFF), static_cast<size_t>(((x >> 24) & 0xF) + 1), static_cast<int>(x >> 28));
            }
        }
    }

    // ASCII sequence (A C G T, IUPAC letters at ambiguous positions) into out[0 .. len - 1]
    static void decode(const Seq &s, char *out) {
        static const char nt[4] = {'A', 'C', 'G', 'T'};
        for (size_t i = 0; i < s.len; i++) out[i] = nt[(s.base[i >> 2] >> (6 - 2 * (i & 3))) & 3];
        static const char iupac[16] = {'-', 'A', 'C', 'M', 'G', 'R', 'S', 'V', 'T', 'W', 'Y', 'H', 'K', 'D', 'B', 'N'};
        forAmbiguity(s, [&](size_t pos, size_t n, int code) {
            for (size_t k = pos; k < pos + n && k < s.len; k++) out[k] = iupac[code];
        });
    }

    // PackedNt layout of a sequence in caller buffers
    static PackedNt::View view(const Seq &s, std::vector<uint64_t> &code, std::vector<uint64_t> &bad) {
        const size_t L = s.len;
        const size_t nc = (L + 31) / 32, nb = (L + 63) / 64;
        code.assign(nc, 0);
        bad.assign(nb, 0);
        const size_t bytes = (L + 3) / 4;
        for (size_t w = 0; w < nc; w++) {
            const size_t b0 = 8 * w;
            uint64_t x = 0;
            if (b0 + 8 <= bytes) {
                memcpy(&x, s.base + b0, 8);
            } else {
                memcpy(&x, s.base + b0, bytes - b0);
            }
            // per byte, 4 bases first-in-high-bits -> first-in-low-bits: reverse the 2-bit groups within each byte
            x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
            x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
            code[w] = x;
        }
        if (L & 31) code[nc - 1] &= (uint64_t(1) << (2 * (L & 31))) - 1;   // drop the length bits / padding
        forAmbiguity(s, [&](size_t pos, size_t n, int) {
            for (size_t k = pos; k < pos + n && k < L; k++) bad[k >> 6] |= uint64_t(1) << (k & 63);
        });
        return PackedNt::View{code.data(), bad.data(), L};
    }

private:
    struct Volume {
        const uint8_t *nin = nullptr, *nsq = nullptr;
        size_t ninSize = 0, nsqSize = 0;
        const uint8_t *seqOff = nullptr, *ambOff = nullptr;
        size_t n = 0, first = 0;
    };
    std::vector<Volume> volumes;
    size_t total = 0;

    static uint32_t be32(const uint8_t *p) {
        return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
    }

    static bool exists(const std::string &f) {
        struct stat st;
        return stat(f.c_str(), &st) == 0;
    }

    const Volume &volume(size_t oid) const {
        size_t lo = 0, hi = volumes.size();
        while (hi - lo > 1) {
            const size_t mid = (lo + hi) / 2;
            if (volumes[mid].first <= oid) lo = mid; else hi = mid;
        }
        return volumes[lo];
    }

    static const uint8_t *mapFile(const std::string &f, size_t &size, std::string &err) {
        const int fd = ::open(f.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + f; return nullptr; }
        struct stat st;
        fstat(fd, &st);
        size = static_cast<size_t>(st.st_size);
        void *p = size == 0 ? nullptr : mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED || p == nullptr) { err = "cannot map " + f; return nullptr; }
        return static_cast<const uint8_t *>(p);
    }

    // DBLIST entries are relative to the alias file's directory; an entry may itself be an alias
    static bool readAlias(const std::string &path, std::vector<std::string> &vols, std::string &err) {
        std::ifstream in(path + ".nal");
        const size_t slash = path.rfind('/');
        const std::string dir = slash == std::string::npos ? "" : path.substr(0, slash + 1);
        std::string line;
        bool found = false;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string key, name;
            if (!(ls >> key) || key != "DBLIST") continue;
            found = true;
            while (ls >> name) {
                if (name.size() >= 2 && name.front() == '"' && name.back() == '"') name = name.substr(1, name.size() - 2);
                const std::string v = (!name.empty() && name[0] == '/') ? name : dir + name;
                if (exists(v + ".nal")) {
                    if (!readAlias(v, vols, err)) return false;
                } else {
                    vols.push_back(v);
                }
            }
        }
        if (!found) { err = path + ".nal has no DBLIST"; return false; }
        return true;
    }

    static bool openVolume(const std::string &v, Volume &vol, std::string &err) {
        vol.nin = mapFile(v + ".nin", vol.ninSize, err);
        if (vol.nin == nullptr) return false;
        const uint8_t *p = vol.nin, *end = vol.nin + vol.ninSize;
        auto need = [&](size_t k) { return static_cast<size_t>(end - p) >= k; };
        if (!need(8)) { err = v + ".nin: truncated"; return false; }
        const uint32_t version = be32(p), type = be32(p + 4);
        p += 8;
        if (version != 4 && version != 5) { err = v + ".nin: format version " + std::to_string(version); return false; }
        if (type != 0) { err = v + ".nin: not a nucleotide database"; return false; }
        auto skipString = [&]() {
            if (!need(4)) return false;
            const uint32_t n = be32(p);
            p += 4;
            if (!need(n)) return false;
            p += n;
            return true;
        };
        if (version == 5) {                                                          // volume number
            if (!need(4)) { err = v + ".nin: truncated"; return false; }
            p += 4;
        }
        if (!skipString()) { err = v + ".nin: truncated title"; return false; }
        if (version == 5 && !skipString()) { err = v + ".nin: truncated LMDB name"; return false; }
        if (!skipString()) { err = v + ".nin: truncated date"; return false; }
        if (!need(16)) { err = v + ".nin: truncated counts"; return false; }
        vol.n = be32(p);
        p += 4 + 8 + 4;                                                              // OIDs, total length, max length
        if (!need(3 * 4 * (vol.n + 1))) { err = v + ".nin: truncated offsets"; return false; }
        vol.seqOff = p + 4 * (vol.n + 1);
        vol.ambOff = p + 8 * (vol.n + 1);
        vol.nsq = mapFile(v + ".nsq", vol.nsqSize, err);
        if (vol.nsq == nullptr) return false;
        if (be32(vol.seqOff + 4 * vol.n) > vol.nsqSize) { err = v + ".nsq: shorter than its .nin says"; return false; }
        return true;
    }
};

#endif
