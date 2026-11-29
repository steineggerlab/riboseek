#ifndef RIBOSEEK_REDKMERS_H
#define RIBOSEEK_REDKMERS_H
// redkmermatcher's k-mer extraction, shared with storekmers (64-bit store ids): the reduced alphabets, canonical
// k-mers of both strands, strobe keys, and linclust's per-sequence selection (identity k-mer + kmer-per-seq + scale x
// length lowest-hash k-mers) with the adjacent letters of a selected k-mer. Both matchers pick the same k-mers from
// the same nucleotides.

#include "BaseMatrix.h"
#include "Debug.h"
#include "Util.h"
#include "kmermatcher.h"
#include "xxhash.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// vendored kmermatcher.cpp
uint64_t hashUInt64(uint64_t in, uint64_t seed);

namespace redkmers {

__extension__ typedef unsigned __int128 u128;
const unsigned char NT_UNK = 4;
const uint64_t MASK63 = (uint64_t(1) << 63) - 1;

struct RedAlphabet {
    std::string name;
    int letters = 0;          // classes; the X letter is index 'letters'
    bool dinuc = false;       // letter of position p from nucleotides p, p + 1
    unsigned char cls[16];    // dinucleotide (4 x first + second) or nucleotide -> class
    unsigned char first[256]; // dinucleotide-db letter -> first nucleotide (0..3) or NT_UNK
};

// dinucleotide letters by (first, second) nucleotide, A C G U order (igrtool encode / dinuc.out)
const char *const DI = "CGLQ" "DFRK" "MAPI" "ENHS";
const char *const HEAD = "TVWY";   // first nucleotide known, second missing

inline bool setupAlphabet(const std::string &name, bool nucleotideInput, RedAlphabet &a) {
    a.name = name;
    for (int i = 0; i < 256; i++) a.first[i] = NT_UNK;
    if (nucleotideInput) {
        const char *NT = "ACGU";
        for (int f = 0; f < 4; f++) {
            a.first[(unsigned char) NT[f]] = f;
            a.first[(unsigned char) tolower(NT[f])] = f;
        }
        a.first[(unsigned char) 'T'] = 3;
        a.first[(unsigned char) 't'] = 3;
    }
    for (int f = 0; f < 4 && nucleotideInput == false; f++) {
        for (int s = 0; s < 4; s++) {
            a.first[(unsigned char) DI[4 * f + s]] = f;
            a.first[(unsigned char) tolower(DI[4 * f + s])] = f;
        }
        a.first[(unsigned char) HEAD[f]] = f;
        a.first[(unsigned char) tolower(HEAD[f])] = f;
    }
    // classes as groups of dinucleotide letters (mi_reduce.py)
    std::vector<std::string> groups;
    if (name == "n4") {
        a.dinuc = false; a.letters = 4;
        for (int i = 0; i < 4; i++) a.cls[i] = i;
        return true;
    } else if (name == "d16") {
        for (int i = 0; i < 16; i++) groups.push_back(std::string(1, DI[i]));
    } else if (name == "d12") {
        groups = {"C", "L", "K", "M", "P", "E", "H", "S", "DR", "AI", "GQ", "FN"};
    } else if (name == "d8") {
        groups = {"H", "AI", "GQ", "FN", "KS", "EDR", "MP", "CL"};
    } else {
        return false;
    }
    a.dinuc = true; a.letters = groups.size();
    for (size_t g = 0; g < groups.size(); g++) {
        for (char c : groups[g]) {
            a.cls[strchr(DI, c) - DI] = g;
        }
    }
    return true;
}

// a minimal matrix over the class letters for assignGroup's adjacency scores (+1 / -2, X -1)
class ClassMatrix : public BaseMatrix {
public:
    explicit ClassMatrix(int letters) {
        alphabetSize = letters + 1;
        initMatrixMemory(alphabetSize);
        for (int i = 0; i < alphabetSize; i++) {
            num2aa[i] = (i == letters) ? 'X' : static_cast<char>('A' + i);
            for (int j = 0; j < alphabetSize; j++) {
                subMatrix[i][j] = (i == letters || j == letters) ? -1 : (i == j ? 1 : -2);
            }
        }
    }
};

// per-thread k-mer extraction state of one sequence
struct SeqKmers {
    std::vector<unsigned char> nt, sym, rsym;
    std::vector<u128> fwd, rev;
    std::vector<char> valid;
    size_t L = 0, S = 0;      // sequence length, letters
};

inline void computeKmers(const char *data, size_t L, const RedAlphabet &a, int k, SeqKmers &s) {
    s.L = L;
    s.nt.resize(L + 1);
    for (size_t p = 0; p < L; p++) s.nt[p] = a.first[(unsigned char) data[p]];
    const unsigned char X = a.letters;
    s.S = a.dinuc ? (L > 0 ? L - 1 : 0) : L;
    const size_t S = s.S;
    s.sym.resize(S + 1); s.rsym.resize(S + 1);
    for (size_t p = 0; p < S; p++) {
        if (a.dinuc) {
            unsigned char f = s.nt[p], n = s.nt[p + 1];
            s.sym[p] = (f < 4 && n < 4) ? a.cls[4 * f + n] : X;
            // reverse-complement strand letter q covers nucleotides L-1-q, L-2-q
            unsigned char rf = s.nt[L - 1 - p], rn = s.nt[L - 2 - p];
            s.rsym[p] = (rf < 4 && rn < 4) ? a.cls[4 * (3 - rf) + (3 - rn)] : X;
        } else {
            unsigned char f = s.nt[p], r = s.nt[L - 1 - p];
            s.sym[p] = (f < 4) ? a.cls[f] : X;
            s.rsym[p] = (r < 4) ? a.cls[3 - r] : X;
        }
    }
    s.fwd.resize(S + 1); s.rev.resize(S + 1); s.valid.assign(S + 1, 0);
    if (S < static_cast<size_t>(k)) return;
    u128 top = 1;
    for (int i = 0; i < k - 1; i++) top *= a.letters;
    for (int strand = 0; strand < 2; strand++) {
        const std::vector<unsigned char> &sy = strand ? s.rsym : s.sym;
        std::vector<u128> &out = strand ? s.rev : s.fwd;
        u128 code = 0; size_t run = 0;
        for (size_t p = 0; p < S; p++) {
            unsigned char c = sy[p];
            if (c == X) { run = 0; code = 0; continue; }
            if (run >= static_cast<size_t>(k)) code -= sy[p - k] * top;
            code = code * a.letters + c;
            run++;
            if (run >= static_cast<size_t>(k)) {
                out[p + 1 - k] = code;
                if (strand == 0) s.valid[p + 1 - k] = 1;
            }
        }
    }
}

// RIBOSEEK_KMER_STROBE=<s>:<min gap>:<max gap> (n4 only): the k-mers are replaced by pairs of k-mer anchors, so a
// key has the specificity of 2k nucleotides (chance key collisions ~ N / 4^2k instead of N / 4^k) while each half
// stays a short exact match. Anchors are canonical closed syncmers (the smallest canonical s-mer hash of the k-mer at
// its first or last s-mer), a strand-symmetric subset of the k-mer positions; every two anchors whose starts are
// <min gap>..<max gap> nt apart form a candidate key: a hash of the two canonical k-mers, unordered, so the gap
// between them may differ (indels) and both strands give the same key. Strand and position of a key are those of its
// smaller anchor; linclust's lowest-hash selection (kmer-per-seq + scale x length) then picks among the candidates.
struct Strobe {
    int s = 0, minGap = 0, maxGap = 0;
    bool on() const { return s > 0; }
};

// RIBOSEEK_KMER_MINI=<w> (storekmers only): instead of the lowest-hash kmer-per-seq + scale x length k-mers, the
// canonical k-mers that have the smallest 64-bit hash of some window of w consecutive k-mer starts (minimizers, ties
// all kept; a sequence with fewer than w k-mers: its smallest). The selection depends on the k-mer's neighbourhood only,
// so two copies sharing a w + k - 1 nt stretch share a selected k-mer, and the count scales as 2 L / (w + 1).
struct Options {
    RedAlphabet alph;
    bool fits63 = true;
    Strobe strobe;
    int mini = 0;
};
const uint64_t MINI_SEED = 0x6d696e69;

// per-thread anchor state of the strobe keys
struct StrobeAnchor {
    uint64_t canon;   // canonical k-mer code
    size_t w;         // forward start
    bool reverse;     // canonical form is the reverse complement
};

// canonical s-mer hashes of the forward positions, then the anchors (canonical closed syncmers) and their pair keys
inline void strobeKeys(const SeqKmers &sk, int k, const Strobe &st, int hashShift, std::vector<StrobeAnchor> &anchors,
                std::vector<uint64_t> &smerHash, std::vector<SequencePosition> &kmers,
                unsigned short *scoreDist, unsigned int *hierarchicalScoreDist) {
    const size_t S = sk.S;
    const int s = st.s;
    smerHash.assign(S + 1, UINT64_MAX);
    for (size_t p = 0; p + s <= S; p++) {
        uint64_t f = 0, r = 0;
        bool ok = true;
        for (int j = 0; j < s; j++) {
            const unsigned char a = sk.sym[p + j], b = sk.rsym[S - s - p + j];
            if (a >= 4 || b >= 4) { ok = false; break; }
            f = (f << 2) | a;
            r = (r << 2) | b;
        }
        if (ok) smerHash[p] = hashUInt64(std::min(f, r), 0x51ed);
    }
    anchors.clear();
    for (size_t w = 0; w + k <= S; w++) {
        if (sk.valid[w] == 0) continue;
        const size_t q = S - k - w;
        const u128 f = sk.fwd[w], r = sk.rev[q];
        if (f == r) continue;
        uint64_t mn = UINT64_MAX;
        for (int j = 0; j + s <= k; j++) mn = std::min(mn, smerHash[w + j]);
        if (mn == UINT64_MAX || (smerHash[w] != mn && smerHash[w + k - s] != mn)) continue;
        StrobeAnchor a;
        a.reverse = r < f;
        a.canon = static_cast<uint64_t>(a.reverse ? r : f);
        a.w = w;
        anchors.push_back(a);
    }
    for (size_t i = 0; i < anchors.size(); i++) {
        for (size_t j = i + 1; j < anchors.size(); j++) {
            const size_t gap = anchors[j].w - anchors[i].w;
            if (gap < static_cast<size_t>(st.minGap)) continue;
            if (gap > static_cast<size_t>(st.maxGap)) break;
            const StrobeAnchor &x = anchors[i].canon <= anchors[j].canon ? anchors[i] : anchors[j];
            const StrobeAnchor &y = anchors[i].canon <= anchors[j].canon ? anchors[j] : anchors[i];
            if (x.canon == y.canon) continue;
            const uint64_t pair[2] = {x.canon, y.canon};
            uint64_t kmerIdx = XXH64(pair, sizeof(pair), 0x5eed) & MASK63;
            if (kmerIdx == MASK63) kmerIdx--;
            const unsigned short hash = hashUInt64(kmerIdx, hashShift);
            SequencePosition sp;
            sp.kmer = x.reverse ? BIT_CLEAR(kmerIdx, 63) : BIT_SET(kmerIdx, 63);
            sp.pos = x.reverse ? (S - k - x.w) : x.w;
            sp.score = hash;
            kmers.push_back(sp);
            scoreDist[hash]++;
            hierarchicalScoreDist[hash >> 9]++;
        }
    }
}

// --kmer-alph, RIBOSEEK_KMER_STROBE, --mask-lower-case and -k (0: MMseqs2's nucleotide rule over the residues) into
// opt / kmerSize; false: an error was reported
inline bool setupOptions(const std::string &alph, bool nucleotideInput, bool maskLowerCase, size_t residues, int &kmerSize,
                         Options &opt) {
    if (setupAlphabet(alph, nucleotideInput, opt.alph) == false) {
        Debug(Debug::ERROR) << "--kmer-alph must be one of n4, d16, d12, d8\n";
        return false;
    }
    if (const char *e = getenv("RIBOSEEK_KMER_STROBE")) {
        if (*e != '\0') {
            if (sscanf(e, "%d:%d:%d", &opt.strobe.s, &opt.strobe.minGap, &opt.strobe.maxGap) != 3 || opt.strobe.s < 1
                || opt.strobe.minGap < 1 || opt.strobe.maxGap < opt.strobe.minGap || opt.alph.dinuc || opt.alph.letters != 4) {
                Debug(Debug::ERROR) << "RIBOSEEK_KMER_STROBE must be <s>:<min gap>:<max gap>, n4 k-mers only\n";
                return false;
            }
        }
    }
    if (const char *e = getenv("RIBOSEEK_KMER_MINI")) {
        if (*e != '\0' && (sscanf(e, "%d", &opt.mini) != 1 || opt.mini < 1 || opt.strobe.on())) {
            Debug(Debug::ERROR) << "RIBOSEEK_KMER_MINI must be a window of >= 1 k-mers, not with RIBOSEEK_KMER_STROBE\n";
            return false;
        }
    }
    if (maskLowerCase) {
        // --mask-lower-case: soft-masked (lowercase) letters start or extend no k-mer, as in kmermatcher
        for (int c = 'a'; c <= 'z'; c++) opt.alph.first[c] = NT_UNK;
    }
    if (kmerSize == 0) {
        // MMseqs2's nucleotide rule (one random k-mer per database) in nucleotides; a dinucleotide k-mer spans k + 1.
        // RIBOSEEK_KMER_KMARGIN=<m>: m nt more than the rule (chance matches 4^m times rarer than one per database)
        int margin = 0;
        if (const char *e = getenv("RIBOSEEK_KMER_KMARGIN")) margin = atoi(e);
        int nt = std::max(17, static_cast<int>(log(static_cast<double>(std::max<size_t>(residues, 2))) / log(4.0)) + margin);
        kmerSize = opt.alph.dinuc ? nt - 1 : nt;
    }
    const int maxK = opt.alph.dinuc ? static_cast<int>(127.0 / std::log2(static_cast<double>(opt.alph.letters))) : 63;
    if (kmerSize < 1 || kmerSize > maxK) {
        Debug(Debug::ERROR) << "-k must be in 1.." << maxK << " for --kmer-alph " << opt.alph.name << "\n";
        return false;
    }
    opt.fits63 = (kmerSize * std::log2(static_cast<double>(opt.alph.letters))) < 63.0;
    if (opt.strobe.on() && (opt.strobe.s > kmerSize || kmerSize > 31)) {
        Debug(Debug::ERROR) << "RIBOSEEK_KMER_STROBE: s must be <= k and k <= 31\n";
        return false;
    }
    return true;
}

// one selected k-mer: canonical k-mer (bit 63 set: forward strand), start on its strand, 16-bit hash (the split value)
struct Selected {
    uint64_t kmer;
    uint32_t pos;
    uint16_t hash;
};

// per-thread selection state
struct Selector {
    SeqKmers sk;
    std::vector<StrobeAnchor> anchors;
    std::vector<uint64_t> smerHash;
    std::vector<SequencePosition> kmers;
    std::vector<uint64_t> miniHash;   // RIBOSEEK_KMER_MINI: 64-bit hash per forward start (UINT64_MAX: no k-mer)
    std::vector<int> miniIdx;         // index into kmers per forward start
    std::vector<char> miniKeep;
    std::vector<unsigned short> scoreDist = std::vector<unsigned short>(65536);
    unsigned int hierarchicalScoreDist[128];

    // the k-mers linclust keeps of a sequence: out[0] the identity k-mer (hash of the whole sequence, forward, pos 0),
    // then the lowest-hash kmersPerSequence - 1 + scale x L k-mers in position order (kmermatcher's selection)
    void select(const char *data, size_t L, const Options &opt, int k, int kmersPerSequence, float scale, int hashShift,
                std::vector<Selected> &out) {
        computeKmers(data, L, opt.alph, k, sk);
        const size_t S = sk.S;
        memset(scoreDist.data(), 0, sizeof(unsigned short) * 65536);
        memset(hierarchicalScoreDist, 0, sizeof(unsigned int) * 128);
        out.clear();

        size_t seqHash = hashUInt64(Util::hash(sk.nt.data(), L), hashShift);
        seqHash = BIT_SET(seqHash, 63);
        if (seqHash == SIZE_MAX) seqHash--;
        out.push_back(Selected{seqHash, 0, static_cast<unsigned short>(seqHash)});

        kmers.clear();
        if (opt.strobe.on() && S >= static_cast<size_t>(k)) {
            strobeKeys(sk, k, opt.strobe, hashShift, anchors, smerHash, kmers, scoreDist.data(), hierarchicalScoreDist);
        } else if (S >= static_cast<size_t>(k)) {
            if (opt.mini > 0) {
                miniHash.assign(S - k + 1, UINT64_MAX);
                miniIdx.assign(S - k + 1, -1);
            }
            for (size_t w = 0; w + k <= S; w++) {
                if (sk.valid[w] == 0) continue;
                const size_t q = S - k - w;
                const u128 f = sk.fwd[w], r = sk.rev[q];
                // forward and reverse identical: the strand of a match is undefined
                if (f == r) continue;
                const bool pickReverse = r < f;
                const u128 c = pickReverse ? r : f;
                uint64_t kmerIdx;
                if (opt.fits63) {
                    kmerIdx = static_cast<uint64_t>(c);
                } else {
                    kmerIdx = XXH64(&c, sizeof(c), 0x5eed) & MASK63;
                    if (kmerIdx == MASK63) kmerIdx--;
                }
                const unsigned short hash = hashUInt64(kmerIdx, hashShift);
                SequencePosition sp;
                sp.kmer = pickReverse ? BIT_CLEAR(kmerIdx, 63) : BIT_SET(kmerIdx, 63);
                sp.pos = pickReverse ? q : w;
                sp.score = hash;
                if (opt.mini > 0) {
                    miniHash[w] = hashUInt64(kmerIdx, MINI_SEED);
                    if (miniHash[w] == UINT64_MAX) miniHash[w]--;
                    miniIdx[w] = static_cast<int>(kmers.size());
                }
                kmers.push_back(sp);
                scoreDist[hash]++;
                hierarchicalScoreDist[hash >> 9]++;
            }
            if (opt.mini > 0) {
                // robust winnowing: every k-mer that is the minimum of a window of wl consecutive starts
                const size_t n = S - k + 1, wl = std::min<size_t>(opt.mini, n);
                miniKeep.assign(n, 0);
                for (size_t i = 0; i + wl <= n; i++) {
                    uint64_t m = UINT64_MAX;
                    for (size_t j = i; j < i + wl; j++) m = std::min(m, miniHash[j]);
                    if (m == UINT64_MAX) continue;
                    for (size_t j = i; j < i + wl; j++) {
                        if (miniHash[j] == m) miniKeep[j] = 1;
                    }
                }
                for (size_t w = 0; w < n; w++) {
                    if (miniKeep[w]) {
                        const SequencePosition &sp = kmers[miniIdx[w]];
                        out.push_back(Selected{sp.kmer, sp.pos, sp.score});
                    }
                }
                return;
            }
        }
        const size_t seqKmerCount = kmers.size();
        size_t kmerConsidered = std::min(static_cast<size_t>(kmersPerSequence - 1 + (scale * L)), seqKmerCount);
        if (opt.strobe.on()) {
            // strobe candidates can outnumber the k-mer positions: keep within the per-sequence count the k-mer
            // array was sized for
            kmerConsidered = std::min(kmerConsidered, static_cast<size_t>(std::max(0, static_cast<int>(L) - k + 1)));
        }
        unsigned int threshold = 0;
        size_t kmerInBins = 0;
        if (seqKmerCount > 0) {
            size_t hierarchicaThreshold = 0;
            for (hierarchicaThreshold = 0; hierarchicaThreshold < 128 && kmerInBins < kmerConsidered; hierarchicaThreshold++) {
                kmerInBins += hierarchicalScoreDist[hierarchicaThreshold];
            }
            hierarchicaThreshold -= (hierarchicaThreshold > 0) ? 1 : 0;
            kmerInBins -= hierarchicalScoreDist[hierarchicaThreshold];
            for (threshold = hierarchicaThreshold * 512; threshold <= USHRT_MAX && kmerInBins < kmerConsidered; threshold++) {
                kmerInBins += scoreDist[threshold];
            }
        }
        int tooMuchElemInLastBin = (kmerInBins - kmerConsidered);
        size_t selectedKmer = 0;
        for (size_t kmerIdx = 0; kmerIdx < seqKmerCount && selectedKmer < kmerConsidered; kmerIdx++) {
            SequencePosition &sp = kmers[kmerIdx];
            if (sp.score < threshold) {
                if (sp.score == (threshold - 1) && tooMuchElemInLastBin) {
                    tooMuchElemInLastBin--;
                    threshold -= (tooMuchElemInLastBin == 0) ? 1 : 0;
                }
                selectedKmer++;
                out.push_back(Selected{sp.kmer, sp.pos, sp.score});
            }
        }
    }

    // the three class letters on each side of a selected k-mer on the strand it was taken from (xIndex outside)
    void adjacent(const Selected &s, int k, unsigned char xIndex, unsigned char adj[6]) const {
        const size_t S = sk.S;
        const bool isRev = BIT_CHECK(s.kmer, 63) == false;
        const std::vector<unsigned char> &sy = isRev ? sk.rsym : sk.sym;
        const long start = s.pos, end = static_cast<long>(s.pos) + k - 1;
        for (int j = 0; j < 3; j++) {
            long before = start - 3 + j, after = end + 1 + j;
            adj[j] = before >= 0 ? sy[before] : xIndex;
            adj[3 + j] = after < static_cast<long>(S) ? sy[after] : xIndex;
        }
    }
};

}  // namespace redkmers

#endif
