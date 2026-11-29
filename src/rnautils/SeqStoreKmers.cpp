// riboseek storekmers storeDir unitFile pairFile: redkmermatcher (linclust k-mer matching on a reduced alphabet, both
// strands, align2clust's center-keyed pairs) over a sequence store, with 64-bit ids and every stage bounded by a memory
// budget, the rest on disk:
//   unitFile        the round's units: uint64 store ids in increasing order, or the store directory itself for every id
//   pairFile        pair records (SeqStorePairs.cpp's: center, member | 1 << 63 for the reverse complement, diagonal of
//                   the forward center vs the member's strand, k-mer hits), sorted by center and member: one record per
//                   (center, member, strand, diagonal) with that diagonal's hits, so the seed-diagonal filter can test
//                   every diagonal and pairfilter / pairdecide reduce the survivors to the pair kmermatcher's merge
//                   would make of them (as redkmermatcher's filter on its per-mode pairs); RIBOSEEK_KMER_ONEDIAG=1:
//                   one record per pair, the merge done here
// The k-mers are those of redkmermatcher (RedKmers.h: same alphabets, selection, identity k-mer, adjacent letters), and
// a k-mer group is handled by assignGroup's modes as there: longest center, --num-adjacency adjacent-sequence centers,
// --num-count-table count-table centers, the center swaps and adjacency marks of one mode kept for the next. Stages:
//   1 histogram     (count table only) the selected k-mers' 16-bit hashes: the count table is set up from the
//                   k-mers of the hashes below the point where linclust's count-table share (--count-table-scale of the
//                   estimated k-mers) is reached, as kmermatcher's count-table splits
//   2 count table   those k-mers to buckets by k-mer (a bucket holds whole k-mer groups), each bucket sorted and set
//                   up as assignGroup does (every covered member of a group counts); the counted ids to buckets by id
//                   range, summed into a count file of (id, count) sorted by id
//   3 records       every unit's k-mers with its count (read alongside, both in id order) and adjacent letters to
//                   buckets by k-mer; per bucket: sort (k-mer, length desc, id, position), the modes per group, the
//                   pairs of a group merged per (center, member, strand, diagonal) and written to buckets by center
//   4 pairs         per center bucket: sorted, the hits summed per (center, member, strand, diagonal); with
//                   RIBOSEEK_KMER_ONEDIAG=1 one record per (center, member) as kmermatcher's merge: the diagonal with
//                   the most k-mer hits (ties: the larger), the hits summed, the strand of the best diagonal (majority);
//                   an opposite-strand diagonal moved to the forward-center frame (strandPairs)
// Differences to redkmermatcher: ids are 64-bit store ids and the diagonal is 32-bit (no 16-bit wrap); the strand of
// the best diagonal is its majority strand (redkmermatcher's merge takes the last of equal-diagonal entries, in
// arbitrary order); hit counts are not wrapped at 255; lower case is not kept by the store, so --mask-lower-case has no
// effect.
// RIBOSEEK_KMER_MAXCENTERS=<M> (0: off): only each member's M centers with the most k-mer hits kept (a prefilter's
// best hits: at most M pairs per sequence).
// RIBOSEEK_KMER_GPU=1: a k-mer bucket is sorted and run through the modes on the GPU (KmerGpu, 64-bit keys; the
// count-table setup too), buckets cut to the device capacity, a bucket over it on the CPU; both give the same pairs
// (byte-identical output). Off by default: on GB10 the CPU path is faster (S10 cascade 2: 22 s vs 30 s).
// RIBOSEEK_KMER_MEM (--split-memory-limit, else 8G): the memory budget; buckets of up to a quarter of it and at most
// RIBOSEEK_KMER_BUCKET (2G) each (larger buckets sort slower), kept in memory while they fit the budget less three
// buckets' working memory (RecordBuckets' BucketMemory; RIBOSEEK_KMER_INMEM=0: always on disk), the rest on disk;
// RIBOSEEK_KMER_TMP: bucket directory (default pairFile + "_kmers"), RIBOSEEK_KMER_BUCKETS_KEEP=1 keeps it;
// RIBOSEEK_GPU_MEM (8G): device budget.
#include "LocalParameters.h"
#include "Debug.h"
#include "FileUtil.h"
#include "Timer.h"
#include "Util.h"
#include "FastSort.h"
#include "SeqStore.h"
#include "RecordBuckets.h"
#include "StoreUnits.h"
#include "RedKmers.h"
#include "KmerGpu.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef OPENMP
#include <omp.h>
#endif

// vendored kmermatcher.cpp
void setLinearFilterDefault(Parameters *p);

namespace {

using namespace redkmers;

const uint64_t TOP = uint64_t(1) << 63;
const unsigned char NO_ADJ = 0xFF;   // assignGroup's UCHAR_MAX mark on adjacent letter 0

// a k-mer occurrence: canonical k-mer (bit 63 set: forward), store id, position on the k-mer's strand, sequence length,
// adjacent letters (bytes 0..5) and the sequence's count-table value (int16, bytes 6..7)
struct KRec {
    uint64_t kmer, id;
    int32_t pos;
    uint32_t len;
    uint64_t adj;
};

// the pairs of a group: center, member (| TOP: the center's reverse complement is aligned), diagonal (queryPos -
// targetPos as assignGroup computes it), hits, center length - member length
struct Hit {
    uint64_t center, member;
    int32_t diag, count, lenDiff, pad;
};

// SeqStorePairs.cpp's pair record
struct PairRec {
    uint64_t center, member;
    int32_t diag, score;
};

struct IdCount {
    uint64_t id;
    int64_t count;
};

size_t envBytes(const char *name, size_t def) {
    const char *e = getenv(name);
    if (e == NULL || *e == '\0') return def;
    char *end = NULL;
    double v = strtod(e, &end);
    if (end != NULL && (*end == 'G' || *end == 'g')) v *= 1024.0 * 1024 * 1024;
    if (end != NULL && (*end == 'M' || *end == 'm')) v *= 1024.0 * 1024;
    return v > 0 ? static_cast<size_t>(v) : def;
}

int threadNum() {
#ifdef OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

void die(const std::string &msg) {
    Debug(Debug::ERROR) << msg << "\n";
    EXIT(EXIT_FAILURE);
}

FILE *openOut(const std::string &name, const char *mode) {
    if (FileUtil::fileExists(name.c_str())) FileUtil::remove(name.c_str());
    return FileUtil::openFileOrDie(name.c_str(), mode, false);
}

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

// bucket of a k-mer group (all strands of a k-mer together) among n
inline size_t kmerBucket(uint64_t kmer, size_t n) {
    __extension__ typedef unsigned __int128 u128;
    return static_cast<size_t>((static_cast<u128>(mix64(kmer | TOP)) * n) >> 64);
}

inline bool kmerOrder(const KRec &a, const KRec &b) {
    const uint64_t ka = a.kmer | TOP, kb = b.kmer | TOP;
    if (ka != kb) return ka < kb;
    if (a.len != b.len) return a.len > b.len;
    if (a.id != b.id) return a.id < b.id;
    if (a.pos != b.pos) return a.pos < b.pos;
    // one sequence's k-mer at one position on both strands (an inverted repeat): reverse first, so the order is
    // total (kmermatcher leaves it to the sort)
    return a.kmer < b.kmer;
}

inline unsigned char adjAt(uint64_t a, int j) { return static_cast<unsigned char>(a >> (8 * j)); }
inline int16_t countOf(const KRec &r) { return static_cast<int16_t>(r.adj >> 48); }

enum Mode { LONGEST, ADJACENT, COUNT_TABLE };

struct GroupParams {
    float covThr = 0;
    int covMode = 0;
    bool includeOnlyExtendable = false;
    bool includeAdjacency = false;
    const BaseMatrix *subMat = nullptr;
};

// assignGroup's pair of the group's center r[s] and member r[i]: false if it is not kept (coverage / extendable)
inline bool pairOf(const KRec *r, size_t s, size_t i, const GroupParams &gp, int64_t &diag, bool &reverse) {
    const bool repIsReverse = (r[s].kmer & TOP) == 0, targetIsReverse = (r[i].kmer & TOP) == 0;
    const int64_t queryLen = r[s].len, targetLen = r[i].len, repPos = r[s].pos, tPos = r[i].pos;
    int64_t queryPos, targetPos;
    if (repIsReverse == targetIsReverse) {
        queryPos = repIsReverse ? (queryLen - 1) - repPos : repPos;
        targetPos = repIsReverse ? (targetLen - 1) - tPos : tPos;
        reverse = false;
    } else if (repIsReverse) {
        queryPos = repPos;
        targetPos = tPos;
        reverse = true;
    } else {
        queryPos = (queryLen - 1) - repPos;
        targetPos = (targetLen - 1) - tPos;
        reverse = true;
    }
    diag = queryPos - targetPos;
    const bool canBeExtended = (diag < 0) || (diag > (queryLen - targetLen));
    const bool cover = Util::canBeCovered(gp.covThr, gp.covMode, static_cast<float>(queryLen), static_cast<float>(targetLen));
    return (gp.includeOnlyExtendable == false && cover) || (canBeExtended && gp.includeOnlyExtendable);
}

// one mode of assignGroup on the group r[s, e): the mode's center swapped to r[s]; false: the group pairs nothing
bool chooseCenter(KRec *r, size_t s, size_t e, Mode mode, const GroupParams &gp) {
    const uint64_t repKey = r[s].id;
    if (mode == ADJACENT && gp.includeAdjacency) {
        const uint64_t a0 = r[s].adj;
        if (adjAt(a0, 0) == NO_ADJ) return false;
        size_t best = s;
        int minScore = INT_MAX;
        for (size_t i = s; i < e; i++) {
            if (r[i].id == repKey) r[i].adj |= NO_ADJ;
            const uint64_t a = r[i].adj;
            if (adjAt(a, 0) != NO_ADJ) {
                int sc = 0;
                for (int j = 0; j < 6; j++) sc += gp.subMat->subMatrix[adjAt(a0, j)][adjAt(a, j)];
                if (sc <= minScore) {
                    minScore = sc;
                    best = i;
                }
            }
        }
        if (best != s && adjAt(r[best].adj, 0) != NO_ADJ) std::swap(r[best], r[s]);
        return adjAt(r[s].adj, 0) != NO_ADJ;
    }
    if (mode == COUNT_TABLE) {
        size_t best = s;
        int maxCount = -1;
        for (size_t i = s + 1; i < e; i++) {
            if (r[i].id != repKey) {
                const int c = countOf(r[i]);
                if (c >= maxCount && (gp.includeAdjacency == false || adjAt(r[i].adj, 0) != NO_ADJ)) {
                    maxCount = c;
                    best = i;
                }
            }
        }
        if (best != s && (gp.includeAdjacency == false || adjAt(r[best].adj, 0) != NO_ADJ)) std::swap(r[best], r[s]);
    }
    return true;
}

// [first, last) group starts of a sorted bucket cut into one piece per thread at k-mer group boundaries
std::vector<size_t> threadCuts(const std::vector<KRec> &r, int threads) {
    std::vector<size_t> cut(threads + 1, r.size());
    cut[0] = 0;
    for (int t = 1; t < threads; t++) {
        size_t p = std::max(cut[t - 1], r.size() * t / threads);
        while (p > cut[t - 1] && p < r.size() && (r[p].kmer | TOP) == (r[p - 1].kmer | TOP)) p++;
        cut[t] = p;
    }
    return cut;
}

// k-mers of the units through fn(thread, unit index, id, length, selected, selector), in parallel over unit chunks
// (each chunk in increasing unit order: fn may keep a cursor per chunk through chunkStart(thread, first unit index))
template <typename F, typename G>
void extract(const SeqStore &store, const Units &units, const Options &opt, const Parameters &par, int k, F &&fn,
             G &&chunkStart) {
    const size_t CHUNK = 4096;
    const size_t n = units.size();
    const size_t chunks = (n + CHUNK - 1) / CHUNK;
#pragma omp parallel num_threads(par.threads)
    {
        const int t = threadNum();
        Selector sel;
        std::vector<Selected> selected;
        std::string seq;
#pragma omp for schedule(dynamic, 1)
        for (size_t c = 0; c < chunks; c++) {
            const size_t lo = c * CHUNK, hi = std::min(n, lo + CHUNK);
            chunkStart(t, lo);
            for (size_t u = lo; u < hi; u++) {
                const uint64_t id = units[u];
                store.decode(id, seq);
                sel.select(seq.data(), seq.size(), opt, k, par.kmersPerSequence, par.kmersPerSequenceScale.values.nucleotide(),
                           par.hashShift, selected);
                fn(t, u, id, seq.size(), selected, sel);
            }
        }
    }
}

std::string countFileName(const std::string &dir) { return dir + "/counts"; }

// a bucket's records as KmerGpu's columns, loaded (sorted and grouped on the device)
struct GpuBucket {
    KmerGpu gpu;
    size_t cap = 0, buckets = 0;
    std::vector<uint64_t> kmer, id, adj, rep, pid;
    std::vector<int32_t> pos, len, diag, ld;
    std::vector<int16_t> count;
    std::vector<uint8_t> inc;

    bool load(const std::vector<KRec> &r, int threads, std::string &err) {
        const size_t n = r.size();
        kmer.resize(n); id.resize(n); adj.resize(n); pos.resize(n); len.resize(n); count.resize(n);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (size_t i = 0; i < n; i++) {
            kmer[i] = r[i].kmer;
            id[i] = r[i].id;
            pos[i] = r[i].pos;
            len[i] = static_cast<int32_t>(r[i].len);
            count[i] = countOf(r[i]);
            adj[i] = r[i].adj & 0xFFFFFFFFFFFFull;
        }
        buckets++;
        return gpu.load(kmer.data(), id.data(), pos.data(), len.data(), count.data(), adj.data(), n, err);
    }
};

}  // namespace

int storekmers(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    setLinearFilterDefault(&par);
    par.kmerSize = 0;
    par.parseParameters(argc, argv, command, true, 0, MMseqsParameter::COMMAND_CLUSTLINEAR);
    const std::string storeDir = par.db1, unitFile = par.db2, pairFile = par.db3;
    Timer total;
    std::string err;
    SeqStore store;
    if (store.open(storeDir, err) == false) die(err);
    Units units;
    if (units.open(unitFile, store.size(), err) == false) die(err);
    const size_t nUnits = units.size();
    size_t residues = 0;
    for (size_t u = 0; u < nUnits; u++) residues += store.length(units[u]);
    Options opt;
    if (setupOptions(par.kmerAlph, true, par.maskLowerCaseMode, residues, par.kmerSize, opt) == false) return EXIT_FAILURE;
    const int k = par.kmerSize;
    if (par.includeAdjacency && par.adjIteration == 0) die("Adjacent Iteration must be greater than 0 when include Adjacent is true");
    if (par.includeCountTable && par.countTableIteration == 0) die("CountTable Iteration must be greater than 0 when include CountTable is true");
    std::vector<MMseqsParameter *> *params = command.params;
    par.printParameters(command.cmd, argc, argv, *params);

    size_t budget = static_cast<size_t>(8) << 30;
    if (par.splitMemoryLimit > 0) budget = Util::computeMemory(par.splitMemoryLimit);
    budget = envBytes("RIBOSEEK_KMER_MEM", budget);
    const char *tmpEnv = getenv("RIBOSEEK_KMER_TMP");
    const std::string dir = (tmpEnv != NULL && *tmpEnv != '\0') ? std::string(tmpEnv) : pairFile + "_kmers";
    if (FileUtil::directoryExists(dir.c_str()) == false && FileUtil::makeDir(dir.c_str()) == false) die("cannot create " + dir);

    ClassMatrix subMat(opt.alph.letters);
    GroupParams gp;
    gp.covThr = par.covThr;
    gp.covMode = par.covMode;
    gp.includeOnlyExtendable = par.includeOnlyExtendable;
    gp.includeAdjacency = par.includeAdjacency;
    gp.subMat = &subMat;
    std::vector<Mode> modes(1, LONGEST);
    for (int i = 0; par.includeAdjacency && i < par.adjIteration; i++) modes.push_back(ADJACENT);
    for (int i = 0; par.includeCountTable && i < par.countTableIteration; i++) modes.push_back(COUNT_TABLE);
    const unsigned char xIndex = opt.alph.letters;
    const int threads = par.threads;

    std::unique_ptr<GpuBucket> gpu;
    {
        const char *g = getenv("RIBOSEEK_KMER_GPU");
        std::string why;
        if (g == NULL || *g != '1') {
            why = "RIBOSEEK_KMER_GPU=1 for the GPU";
        } else if (KmerGpu::available() == false) {
            why = "no GPU";
        } else {
            gpu.reset(new GpuBucket);
            KmerGpu::Params kp;
            kp.covThr = par.covThr;
            kp.covMode = par.covMode;
            kp.includeOnlyExtendable = par.includeOnlyExtendable;
            kp.includeAdjacency = par.includeAdjacency;
            kp.alphabet = subMat.alphabetSize;
            std::vector<short> sub(static_cast<size_t>(subMat.alphabetSize) * subMat.alphabetSize);
            for (int x = 0; x < subMat.alphabetSize; x++) {
                for (int y = 0; y < subMat.alphabetSize; y++) sub[x * subMat.alphabetSize + y] = subMat.subMatrix[x][y];
            }
            kp.subMatrix = sub.data();
            if (gpu->gpu.init(kp, envBytes("RIBOSEEK_GPU_MEM", static_cast<size_t>(8) << 30), why) == false) {
                gpu.reset();
            } else {
                gpu->cap = gpu->gpu.capacity();
            }
        }
        if (gpu != nullptr) {
            Debug(Debug::INFO) << "K-mer buckets on the GPU: up to " << gpu->cap << " records each\n";
        } else {
            Debug(Debug::INFO) << "K-mer buckets on the CPU (" << why << ")\n";
        }
    }
    // buckets of up to a quarter of the budget each (sort, the modes' pairs and staging take the rest), at most
    // RIBOSEEK_KMER_BUCKET, and, with a GPU, about half its capacity (bucket sizes vary)
    const size_t bucketBytes = std::max<size_t>(1, std::min(budget / 4, envBytes("RIBOSEEK_KMER_BUCKET", static_cast<size_t>(2) << 30)));
    auto bucketsFor = [&](size_t recs) {
        size_t n = (recs * sizeof(KRec)) / bucketBytes + 1;
        if (gpu != nullptr) n = std::max(n, recs / std::max<size_t>(1, gpu->cap / 2) + 1);
        return n;
    };

    // k-mers per unit as kmermatcher estimates them (the count table's share is of this total)
    const float scale = par.kmersPerSequenceScale.values.nucleotide();
    size_t totalKmers = 0;
    for (size_t u = 0; u < nUnits; u++) {
        const int len = static_cast<int>(store.length(units[u]));
        if (opt.mini > 0) {
            // minimizers: about 2 / (w + 1) of the k-mer starts, the identity k-mer
            totalKmers += 2 + 2 * static_cast<size_t>(std::max(0, len - k + 1)) / (opt.mini + 1);
        } else {
            totalKmers += std::min(std::max(1, len - k + 2), static_cast<int>(par.kmersPerSequence + (scale * len)));
        }
    }
    const size_t kmerBuckets = bucketsFor(totalKmers);
    const size_t staging = std::min<size_t>(static_cast<size_t>(2) << 30, budget / 8);
    // the buckets in memory while they fit (a loaded bucket, its sort and its pairs aside)
    const char *inmemEnv = getenv("RIBOSEEK_KMER_INMEM");
    BucketMemory memory((inmemEnv != NULL && *inmemEnv == '0') || budget <= 3 * bucketBytes ? 0 : budget - 3 * bucketBytes);
    Debug(Debug::INFO) << "Units: " << nUnits << " of " << store.size() << " sequences, " << residues << " nt, alphabet "
                       << opt.alph.name << ", k " << k << ", about " << totalKmers << " k-mers, " << kmerBuckets
                       << " k-mer buckets of a " << (budget >> 20) << " MB budget (" << (memory.limit >> 20)
                       << " MB for buckets in memory) under " << dir << "\n";
    if (opt.mini > 0) {
        Debug(Debug::INFO) << "K-mer selection: minimizers of windows of " << opt.mini << " k-mers (RIBOSEEK_KMER_MINI)\n";
    }

    // 1 + 2: count table
    Mapped<IdCount> counts;
    const std::string countFile = countFileName(dir);
    if (par.includeCountTable) {
        Timer timer;
        std::vector<std::vector<size_t>> hist(threads, std::vector<size_t>(65536, 0));
        extract(store, units, opt, par, k,
                [&](int t, size_t, uint64_t, size_t, const std::vector<Selected> &sel, const Selector &) {
                    for (const Selected &s : sel) hist[t][s.hash]++;
                },
                [](int, size_t) {});
        std::vector<size_t> h(65536, 0);
        for (int t = 0; t < threads; t++) {
            for (size_t i = 0; i < 65536; i++) h[i] += hist[t][i];
        }
        std::vector<std::vector<size_t>>().swap(hist);
        // rangesFromHistogram's count-table cut: hashes up to the one before the running count reaches the share
        const size_t share = static_cast<size_t>(totalKmers * par.countTableScale);
        size_t hi = 65535, sum = 0, selected = 0;
        for (size_t i = 0; i < 65536; i++) {
            if (sum + h[i] >= share) {
                hi = i - 1;   // i = 0: every hash (size_t wrap, as kmermatcher)
                break;
            }
            sum += h[i];
        }
        for (size_t i = 0; i < 65536 && i <= hi; i++) selected += h[i];
        const size_t ctBuckets = bucketsFor(selected);
        Debug(Debug::INFO) << "Count table: k-mers of hashes 0.." << std::min<size_t>(hi, 65535) << ", " << selected << " of "
                           << totalKmers << " (share " << share << ") into " << ctBuckets << " buckets " << timer.lap() << "\n";
        RecordBuckets<KRec> cb;
        if (cb.open(dir + "/ct", ctBuckets, threads, staging, err, &memory, selected) == false) die(err);
        extract(store, units, opt, par, k,
                [&](int t, size_t, uint64_t id, size_t L, const std::vector<Selected> &sel, const Selector &) {
                    for (const Selected &s : sel) {
                        if (s.hash > hi) continue;
                        cb.add(t, kmerBucket(s.kmer, ctBuckets), KRec{s.kmer, id, static_cast<int32_t>(s.pos), static_cast<uint32_t>(L), 0});
                    }
                },
                [](int, size_t) {});
#pragma omp parallel num_threads(threads)
        cb.flush(threadNum());
        if (cb.finish(err) == false) die(err);
        // counted ids to id-range buckets
        const size_t idBuckets = std::max<size_t>(1, (selected * sizeof(uint64_t)) / bucketBytes + 1);
        const uint64_t idSpan = store.size() / idBuckets + 1;
        RecordBuckets<uint64_t> ib;
        if (ib.open(dir + "/ctid", idBuckets, threads, staging, err, &memory) == false) die(err);
        std::vector<KRec> r;
        for (size_t b = 0; b < cb.buckets(); b++) {
            if (cb.take(b, r, err) == false) die(err);
            if (gpu != nullptr && r.size() <= gpu->cap) {
                size_t none = 0;
                gpu->inc.resize(r.size());
                if (gpu->load(r, threads, err) && gpu->gpu.assign(KmerGpu::LONGEST, true, none, gpu->inc.data(), err)) {
#pragma omp parallel num_threads(threads)
                    {
                        const int t = threadNum();
#pragma omp for schedule(static)
                        for (size_t i = 0; i < r.size(); i++) {
                            if (gpu->inc[i]) ib.add(t, r[i].id / idSpan, r[i].id);
                        }
                        ib.flush(t);
                    }
                    continue;
                }
                die("GPU count table: " + err);
            }
            SORT_PARALLEL(r.begin(), r.end(), kmerOrder);
            const std::vector<size_t> cut = threadCuts(r, threads);
#pragma omp parallel num_threads(threads)
            {
                const int t = threadNum();
                for (size_t s = cut[t]; s < cut[t + 1];) {
                    size_t e = s + 1;
                    while (e < cut[t + 1] && (r[e].kmer | TOP) == (r[s].kmer | TOP)) e++;
                    if (e - s > 1) {
                        for (size_t i = s; i < e; i++) {
                            int64_t diag;
                            bool rev;
                            if (pairOf(r.data(), s, i, gp, diag, rev)) ib.add(t, r[i].id / idSpan, r[i].id);
                        }
                    }
                    s = e;
                }
                ib.flush(t);
            }
        }
        if (ib.finish(err) == false) die(err);
        FILE *cf = openOut(countFile, "wb");
        size_t counted = 0;
        std::vector<uint64_t> ids;
        std::vector<IdCount> out;
        for (size_t b = 0; b < ib.buckets(); b++) {
            if (ib.take(b, ids, err) == false) die(err);
            SORT_PARALLEL(ids.begin(), ids.end());
            out.clear();
            for (size_t i = 0; i < ids.size();) {
                size_t j = i;
                while (j < ids.size() && ids[j] == ids[i]) j++;
                // countTable is a short incremented per covered occurrence (wraps as there)
                out.push_back(IdCount{ids[i], static_cast<int16_t>(static_cast<uint16_t>(j - i))});
                i = j;
            }
            if (fwrite(out.data(), sizeof(IdCount), out.size(), cf) != out.size()) die("cannot write " + countFile);
            counted += out.size();
        }
        if (fclose(cf) != 0) die("cannot write " + countFile);
        if (counts.open(countFile, err) == false) die(err);
        Debug(Debug::INFO) << "Count table: " << counted << " sequences counted " << timer.lap() << "\n";
    }

    // 3: k-mer records to buckets, then each bucket's groups through the modes into center buckets
    Timer timer;
    RecordBuckets<KRec> kb;
    if (kb.open(dir + "/km", kmerBuckets, threads, staging, err, &memory, totalKmers) == false) die(err);
    std::vector<size_t> cursor(threads, 0);
    std::atomic<size_t> records(0);
    extract(store, units, opt, par, k,
            [&](int t, size_t, uint64_t id, size_t L, const std::vector<Selected> &sel, const Selector &sl) {
                int16_t cnt = 0;
                if (counts.size() > 0) {
                    size_t &c = cursor[t];
                    while (c < counts.size() && counts[c].id < id) c++;
                    if (c < counts.size() && counts[c].id == id) cnt = static_cast<int16_t>(counts[c].count);
                }
                unsigned char adj[6];
                for (size_t s = 0; s < sel.size(); s++) {
                    uint64_t a = 0;
                    if (par.includeAdjacency) {
                        if (s == 0) {
                            for (int j = 0; j < 6; j++) adj[j] = xIndex;
                        } else {
                            sl.adjacent(sel[s], k, xIndex, adj);
                        }
                        for (int j = 0; j < 6; j++) a |= static_cast<uint64_t>(adj[j]) << (8 * j);
                    }
                    a |= static_cast<uint64_t>(static_cast<uint16_t>(cnt)) << 48;
                    kb.add(t, kmerBucket(sel[s].kmer, kmerBuckets),
                           KRec{sel[s].kmer, id, static_cast<int32_t>(sel[s].pos), static_cast<uint32_t>(L), a});
                }
                records += sel.size();
            },
            [&](int t, size_t first) {
                if (counts.size() == 0) return;
                const uint64_t id = units[first];
                cursor[t] = std::lower_bound(counts.begin(), counts.end(), id,
                                             [](const IdCount &a, uint64_t v) { return a.id < v; }) - counts.begin();
            });
#pragma omp parallel num_threads(threads)
    kb.flush(threadNum());
    if (kb.finish(err) == false) die(err);
    Debug(Debug::INFO) << "K-mer records: " << records.load() << " in " << kmerBuckets << " buckets "
                       << (kb.inMemory() ? "in memory " : "on disk ") << timer.lap() << "\n";

    // center buckets: by center id range, sized like the k-mer buckets (a bucket larger than the budget is split again
    // when it is merged)
    const size_t centerBuckets = kmerBuckets;
    const uint64_t centerSpan = store.size() / centerBuckets + 1;
    RecordBuckets<Hit> hb;
    if (hb.open(dir + "/hit", centerBuckets, threads, staging, err, &memory, memory.limit / sizeof(Hit)) == false) die(err);
    size_t groups = 0, hits = 0, gpuBuckets = 0;
    double t3Load = 0, t3Sort = 0, t3Group = 0;
    {
        std::vector<KRec> r;
        for (size_t b = 0; b < kb.buckets(); b++) {
            Timer phase;
            if (kb.take(b, r, err) == false) die(err);
            t3Load += phase.getTimediff();
            phase.reset();
            if (gpu != nullptr && r.size() <= gpu->cap) {
                // the modes on the device; each mode's pairs sorted by (center, member, diagonal), equal neighbours
                // merged here (the rest in stage 4)
                if (gpu->load(r, threads, err) == false) die("GPU k-mer bucket: " + err);
                gpuBuckets++;
                for (Mode m : modes) {
                    size_t n = 0;
                    const KmerGpu::Mode gm = m == LONGEST ? KmerGpu::LONGEST : (m == ADJACENT ? KmerGpu::ADJACENT : KmerGpu::COUNT_TABLE);
                    if (gpu->gpu.assign(gm, false, n, NULL, err) == false) die("GPU assignGroup: " + err);
                    GpuBucket &g = *gpu;
                    g.rep.resize(n); g.pid.resize(n); g.diag.resize(n); g.ld.resize(n);
                    if (g.gpu.pairsToHost(g.rep.data(), g.pid.data(), g.diag.data(), g.ld.data(), err) == false) die("GPU pairs: " + err);
#pragma omp parallel num_threads(threads) reduction(+:hits)
                    {
                        const int t = threadNum();
                        const size_t lo = n * t / threads, hi = n * (t + 1) / threads;
                        Hit prev{0, 0, 0, 0, 0, 0};
                        for (size_t i = lo; i < hi; i++) {
                            const uint64_t center = g.rep[i] & ~TOP;
                            if (g.pid[i] == center) continue;
                            const Hit x{center, g.pid[i] | ((g.rep[i] & TOP) ? 0 : TOP), g.diag[i], 1, g.ld[i], 0};
                            if (prev.count > 0 && prev.center == x.center && prev.member == x.member && prev.diag == x.diag) {
                                prev.count++;
                                continue;
                            }
                            if (prev.count > 0) {
                                hb.add(t, prev.center / centerSpan, prev);
                                hits++;
                            }
                            prev = x;
                        }
                        if (prev.count > 0) {
                            hb.add(t, prev.center / centerSpan, prev);
                            hits++;
                        }
                        hb.flush(t);
                    }
                }
                continue;
            }
            SORT_PARALLEL(r.begin(), r.end(), kmerOrder);
            t3Sort += phase.getTimediff();
            phase.reset();
            const std::vector<size_t> cut = threadCuts(r, threads);
#pragma omp parallel num_threads(threads) reduction(+:groups, hits)
            {
                const int t = threadNum();
                std::vector<Hit> gh;
                for (size_t s = cut[t]; s < cut[t + 1];) {
                    size_t e = s + 1;
                    while (e < cut[t + 1] && (r[e].kmer | TOP) == (r[s].kmer | TOP)) e++;
                    groups++;
                    gh.clear();
                    for (Mode m : modes) {
                        if (chooseCenter(r.data(), s, e, m, gp) == false || e - s <= 1) continue;
                        const uint64_t center = r[s].id;
                        for (size_t i = s; i < e; i++) {
                            if (r[i].id == center) continue;
                            int64_t diag;
                            bool rev;
                            if (pairOf(r.data(), s, i, gp, diag, rev)) {
                                gh.push_back(Hit{center, r[i].id | (rev ? TOP : 0), static_cast<int32_t>(diag), 1,
                                                 static_cast<int32_t>(static_cast<int64_t>(r[s].len) - r[i].len), 0});
                            }
                        }
                    }
                    if (gh.empty() == false) {
                        std::sort(gh.begin(), gh.end(), [](const Hit &a, const Hit &b) {
                            if (a.center != b.center) return a.center < b.center;
                            if (a.member != b.member) return a.member < b.member;
                            return a.diag < b.diag;
                        });
                        size_t w = 0;
                        for (size_t i = 0; i < gh.size(); i++) {
                            if (w > 0 && gh[w - 1].center == gh[i].center && gh[w - 1].member == gh[i].member && gh[w - 1].diag == gh[i].diag) {
                                gh[w - 1].count += gh[i].count;
                            } else {
                                gh[w++] = gh[i];
                            }
                        }
                        for (size_t i = 0; i < w; i++) hb.add(t, gh[i].center / centerSpan, gh[i]);
                        hits += w;
                    }
                    s = e;
                }
                hb.flush(t);
            }
            t3Group += phase.getTimediff();
        }
    }
    if (hb.finish(err) == false) die(err);
    Debug(Debug::INFO) << "Pairing modes (" << modes.size() << "): " << hits << " pair records, " << gpuBuckets << " of "
                       << kb.buckets() << " buckets on the GPU, " << groups << " k-mer groups on the CPU, pair records "
                       << (hb.inMemory() ? "in memory " : "on disk ") << timer.lap()
                       << "; phases (s): load " << t3Load << ", sort " << t3Sort << ", groups " << t3Group << "\n";

    // 4: per center bucket, one record per (center, member)
    FILE *out = openOut(pairFile, "wb");
    const char *oneEnv = getenv("RIBOSEEK_KMER_ONEDIAG");
    const bool allDiags = (oneEnv == NULL || *oneEnv != '1');
    size_t pairs = 0, distinct = 0;
    const size_t maxHits = std::max<size_t>(1024, budget / (2 * sizeof(Hit)));
    double t4Load = 0, t4Sort = 0, t4Emit = 0, t4Write = 0, t5 = 0;
    // RIBOSEEK_KMER_MAXCENTERS=<M> (0: off): each member keeps its M centers with the most k-mer hits (ties: smaller
    // center id), as a prefilter keeps a query's best hits, so the pairs grow linearly with the units: the merged
    // records go to buckets by center bucket (in order) and each pair's (member, center, hits) to buckets by member id
    // range; then each member's M best to buckets by center bucket, and a center bucket's records are written when
    // their pair is kept
    const char *capEnv = getenv("RIBOSEEK_KMER_MAXCENTERS");
    const size_t maxCenters = (capEnv != NULL && *capEnv != '\0') ? strtoull(capEnv, NULL, 10) : 0;
    struct Rank {
        uint64_t member, center;
        int64_t hits;
    };
    struct Kept {
        uint64_t center, member;
    };
    const size_t rankBuckets = std::max<size_t>(1, hits * sizeof(Rank) / bucketBytes + 1);
    const uint64_t memberSpan = store.size() / rankBuckets + 1;
    RecordBuckets<Rank> rkb;
    RecordBuckets<PairRec> ob;
    size_t curBucket = 0;
    if (maxCenters > 0) {
        if (rkb.open(dir + "/rank", rankBuckets, threads, staging, err, &memory, hits) == false ||
            ob.open(dir + "/out", centerBuckets, 1, staging, err, &memory, hits) == false) {
            die(err);
        }
    }
    auto mergeHits = [&](std::vector<Hit> &h) {
        Timer phase;
        SORT_PARALLEL(h.begin(), h.end(), [](const Hit &a, const Hit &b) {
            if (a.center != b.center) return a.center < b.center;
            const uint64_t ma = a.member & ~TOP, mb = b.member & ~TOP;
            if (ma != mb) return ma < mb;
            if (a.diag != b.diag) return a.diag < b.diag;
            return a.member < b.member;
        });
        t4Sort += phase.getTimediff();
        phase.reset();
        // per thread a piece cut at (center, member) boundaries, written in order
        const size_t n = h.size();
        std::vector<size_t> cut(threads + 1, n);
        cut[0] = 0;
        for (int t = 1; t < threads; t++) {
            size_t p = std::max(cut[t - 1], n * t / threads);
            while (p > cut[t - 1] && p < n && h[p].center == h[p - 1].center && (h[p].member & ~TOP) == (h[p - 1].member & ~TOP)) p++;
            cut[t] = p;
        }
        std::vector<std::vector<PairRec>> part(threads);
        size_t found = 0;
#pragma omp parallel num_threads(threads) reduction(+:found)
        {
            const int t = threadNum();
            std::vector<PairRec> &recs = part[t];
            const size_t end = cut[t + 1];
            for (size_t i = cut[t]; allDiags && i < end;) {
                // one record per (center, member, strand, diagonal); an opposite-strand diagonal in the forward-center
                // frame (strandPairs)
                size_t j = i;
                int64_t sum = 0;
                while (j < end && h[j].center == h[i].center && h[j].member == h[i].member && h[j].diag == h[i].diag) {
                    sum += h[j].count;
                    j++;
                }
                const bool rev = (h[i].member & TOP) != 0;
                recs.push_back(PairRec{h[i].center, h[i].member, rev ? h[i].lenDiff - h[i].diag : h[i].diag,
                                       static_cast<int32_t>(std::min<int64_t>(sum, INT32_MAX))});
                if (i == cut[t] || h[i].center != h[i - 1].center || (h[i].member & ~TOP) != (h[i - 1].member & ~TOP)) found++;
                i = j;
            }
            for (size_t i = cut[t]; allDiags == false && i < end;) {
                const uint64_t c = h[i].center, m = h[i].member & ~TOP;
                size_t j = i;
                int64_t sum = 0, bestCount = -1;
                int32_t bestDiag = 0;
                bool bestRev = false;
                while (j < end && h[j].center == c && (h[j].member & ~TOP) == m) {
                    const int32_t d = h[j].diag;
                    int64_t onDiag = 0, rev = 0;
                    size_t q = j;
                    while (q < end && h[q].center == c && (h[q].member & ~TOP) == m && h[q].diag == d) {
                        onDiag += h[q].count;
                        if (h[q].member & TOP) rev += h[q].count;
                        q++;
                    }
                    if (onDiag >= bestCount) {
                        bestCount = onDiag;
                        bestDiag = d;
                        bestRev = rev > onDiag - rev;
                    }
                    sum += onDiag;
                    j = q;
                }
                // strandPairs: an opposite-strand diagonal (reverse center vs forward member) as forward center vs the
                // member's reverse complement
                recs.push_back(PairRec{c, m | (bestRev ? TOP : 0), bestRev ? h[i].lenDiff - bestDiag : bestDiag,
                                       static_cast<int32_t>(std::min<int64_t>(sum, INT32_MAX))});
                found++;
                i = j;
            }
            // the pairs' k-mer hits (a pair's records are together: sorted by center, member)
            for (size_t i = 0; maxCenters > 0 && i < recs.size();) {
                const uint64_t m = recs[i].member & ~TOP;
                size_t j = i;
                int64_t sum = 0;
                while (j < recs.size() && recs[j].center == recs[i].center && (recs[j].member & ~TOP) == m) sum += recs[j++].score;
                rkb.add(t, m / memberSpan, Rank{m, recs[i].center, sum});
                i = j;
            }
            if (maxCenters > 0) rkb.flush(t);
        }
        distinct += found;
        t4Emit += phase.getTimediff();
        phase.reset();
        for (const std::vector<PairRec> &recs : part) {
            if (maxCenters > 0) {
                for (const PairRec &r : recs) ob.add(0, curBucket, r);
            } else if (fwrite(recs.data(), sizeof(PairRec), recs.size(), out) != recs.size()) {
                die("cannot write " + pairFile);
            }
            pairs += recs.size();
        }
        t4Write += phase.getTimediff();
    };
    std::vector<Hit> h;
    for (size_t b = 0; b < hb.buckets(); b++) {
        curBucket = b;
        if (hb.count(b) <= maxHits) {
            Timer phase;
            if (hb.take(b, h, err) == false) die(err);
            t4Load += phase.getTimediff();
            mergeHits(h);
            continue;
        }
        // a center bucket over the budget: split by center id into pieces of about half the budget
        const size_t pieces = hb.count(b) / (maxHits / 2) + 1;
        const uint64_t lo = b * centerSpan, span = centerSpan / pieces + 1;
        RecordBuckets<Hit> sub;
        if (sub.open(dir + "/hit" + std::to_string(b) + "_", pieces, 1, staging, err, &memory) == false) die(err);
        if (hb.stream(b, maxHits / 4, [&](const Hit *x, size_t n) {
                for (size_t i = 0; i < n; i++) sub.add(0, (x[i].center - lo) / span, x[i]);
            }, err) == false) die(err);
        sub.flush(0);
        if (sub.finish(err) == false) die(err);
        hb.remove(b);
        for (size_t p = 0; p < sub.buckets(); p++) {
            if (sub.take(p, h, err) == false) die(err);
            mergeHits(h);
        }
    }
    // 5: each member's maxCenters best centers, the kept pairs' records written
    size_t keptPairs = 0, keptRecs = 0;
    if (maxCenters > 0) {
        Timer phase;
        ob.flush(0);
        if (rkb.finish(err) == false || ob.finish(err) == false) die(err);
        RecordBuckets<Kept> kb2;
        if (kb2.open(dir + "/kept", centerBuckets, 1, staging, err, &memory) == false) die(err);
        std::vector<Rank> rk;
        for (size_t b = 0; b < rkb.buckets(); b++) {
            if (rkb.take(b, rk, err) == false) die(err);
            SORT_PARALLEL(rk.begin(), rk.end(), [](const Rank &x, const Rank &y) {
                if (x.member != y.member) return x.member < y.member;
                if (x.hits != y.hits) return x.hits > y.hits;
                return x.center < y.center;
            });
            for (size_t i = 0, rank = 0; i < rk.size(); i++) {
                rank = (i > 0 && rk[i].member == rk[i - 1].member) ? rank + 1 : 0;
                if (rank < maxCenters) {
                    kb2.add(0, rk[i].center / centerSpan, Kept{rk[i].center, rk[i].member});
                    keptPairs++;
                }
            }
        }
        std::vector<Rank>().swap(rk);
        kb2.flush(0);
        if (kb2.finish(err) == false) die(err);
        std::vector<PairRec> recs, kept;
        std::vector<Kept> keep;
        for (size_t b = 0; b < ob.buckets(); b++) {
            if (ob.take(b, recs, err) == false || kb2.take(b, keep, err) == false) die(err);
            SORT_PARALLEL(keep.begin(), keep.end(), [](const Kept &x, const Kept &y) {
                return x.center != y.center ? x.center < y.center : x.member < y.member;
            });
            // both by (center, member): a merge
            kept.clear();
            size_t k = 0;
            for (size_t i = 0; i < recs.size(); i++) {
                const uint64_t c = recs[i].center, m = recs[i].member & ~TOP;
                while (k < keep.size() && (keep[k].center < c || (keep[k].center == c && keep[k].member < m))) k++;
                if (k < keep.size() && keep[k].center == c && keep[k].member == m) kept.push_back(recs[i]);
            }
            if (fwrite(kept.data(), sizeof(PairRec), kept.size(), out) != kept.size()) die("cannot write " + pairFile);
            keptRecs += kept.size();
        }
        t5 = phase.getTimediff();
        Debug(Debug::INFO) << "Pairs: " << keptPairs << " of " << distinct << " pairs (" << keptRecs << " records) among their member's "
                           << maxCenters << " centers with the most k-mer hits " << t5 << " s\n";
    }
    if (fclose(out) != 0) die("cannot write " + pairFile);
    if (counts.size() > 0 || par.includeCountTable) FileUtil::remove(countFile.c_str());
    const char *keep = getenv("RIBOSEEK_KMER_BUCKETS_KEEP");
    if (tmpEnv == NULL && (keep == NULL || *keep != '1')) rmdir(dir.c_str());
    Debug(Debug::INFO) << "Pairs: " << distinct << " (center, member) pairs in " << pairs << " records ("
                       << (allDiags ? "one per strand and diagonal" : "one per pair") << ") " << timer.lap() << ", total "
                       << total.lap() << "; phases (s): load " << t4Load << ", sort " << t4Sort << ", merge " << t4Emit
                       << ", write " << t4Write << "\n";
    return EXIT_SUCCESS;
}
