// Pairs over a sequence store (SeqStore.h), disk-bounded: the sequences of every candidate pair brought to the pair
// without random reads of the store, then the pairs decided chunk by chunk.
//   pairsfromdb prefDB pairFile          a center-keyed pair db (redkmermatcher's: per center, lines member, +-count
//                                        (negative = reverse), diagonal) to pair records, ids = db keys
//   pairjoin storeDir pairFile joinDir   the join: pairs bucketed by member id range, each bucket sorted by member,
//                                        member sequences read from the store in id order (sequential), the pair +
//                                        member sequence written to the bucket of its center id range (a chunk); a
//                                        store within a quarter of RIBOSEEK_PAIR_MEM is read in place instead (direct:
//                                        the pairs only bucketed by center id range; RIBOSEEK_PAIR_DIRECT=0/1 forces)
//   pairfilter storeDir joinDir pairFile the seed-diagonal filter per chunk: centers read from the store as one id range,
//                                        a local 2-bit set of distinct centers + members, SeedDiagFilter (CPU + GPU); the passing
//                                        records reduced to one per pair (reducePairs) to pairFile
//   pairdecide storeDir joinDir edgeFile align2clust's pair decisions per chunk (PairDecide.h; align2clust's options):
//                                        the accepted pairs (cluster edges) to edgeFile; RIBOSEEK_PAIR_MINSCORE > 0 runs
//                                        the seed-diagonal filter first (default 0: off), the records left reduced to
//                                        one per pair (reducePairs) before the decisions; E-values from the store's
//                                        residue total and GC statistic (RIBOSEEK_PAIR_GCSTAT=<file>: that statistic,
//                                        RIBOSEEK_PAIR_DBRES=<n>: that total; RIBOSEEK_PAIR_UNITS=<unit file>: over
//                                        those units, default the whole store); RIBOSEEK_PAIR_DECISIONS=<file>: every
//                                        pair's (center, member, accepted) as uint64, uint64, uint64;
//                                        RIBOSEEK_PAIR_LEVEL2=1: linclust's second level (align2clust with filter-clu):
//                                        the GPU's banded accepts re-decided on the CPU, an edge's score is how it was
//                                        accepted (1 ungapped, 2 banded) for cluelements (SeqStoreClust.cpp)
//                                        RIBOSEEK_PAIR_TOPN=<N>: only each member's N best pairs by the ungapped
//                                        alignment's E-value decided (at most N decisions per sequence, two passes)
//   pairelements storeDir joinDir failFile  the second level's member check on cluelements' element pairs (joined by
//                                        pairjoin; align2clust's options and E-value statistics as pairdecide): the
//                                        failing (center, element) pairs to failFile, for cluprune;
//                                        RIBOSEEK_PAIR_CLU=<level-1 cluster file>: only up to an edge's first failure
// Pair record: center id, member id (| 1 << 63: reverse-complemented member), diagonal (center[i] vs member[i - d],
// strandPairs' convention), score (the k-mer count). Joined record (8-byte aligned): its pair, the member's length and
// run count, its code words and ambiguity runs.
// RIBOSEEK_PAIR_MEM (8G): memory for one bucket / chunk; RIBOSEEK_PAIR_MINSCORE (24): the filter's minimum score.
#include "LocalParameters.h"
#include "Debug.h"
#include "DBReader.h"
#include "FileUtil.h"
#include "QueryMatcher.h"
#include "Timer.h"
#include "Util.h"
#include "FastSort.h"
#include "SeqStore.h"
#include "RecordBuckets.h"
#include "SeedDiagFilter.h"
#include "PairDecide.h"
#include "TargetGcStat.h"
#include "StoreUnits.h"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef OPENMP
#include <omp.h>
#endif

namespace {

const uint64_t TOP = uint64_t(1) << 63;

struct PairRec {
    uint64_t center, member;
    int32_t diag, score;
};

// SeqStoreClust.cpp's cluster record: member, representative (| 1 << 63: the member reverse-complemented)
struct CluRec {
    uint64_t member, rep;
};

struct JoinHdr {
    uint64_t center, member;
    int32_t diag, score;
    uint32_t len, runs;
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

// an output file, replacing one left from an earlier run (FileUtil::openFileOrDie refuses an existing file)
FILE *openOut(const std::string &name, const char *mode) {
    if (FileUtil::fileExists(name.c_str())) FileUtil::remove(name.c_str());
    return FileUtil::openFileOrDie(name.c_str(), mode, false);
}

int bitsFor(uint64_t n) { return n == 0 ? 0 : 64 - __builtin_clzll(n); }

// variable-size records (whole 64-bit words) to n bucket files: per-thread staging grouped by bucket, appended under the
// bucket's lock; the record count per bucket is kept
class WordBuckets {
public:
    bool open(const std::string &p, size_t n, int threads, std::string &err) {
        prefix = p;
        files.assign(n, nullptr);
        counts.assign(n, 0);
        words.assign(n, 0);
        locks.reset(new std::mutex[n]);
        for (size_t b = 0; b < n; b++) {
            files[b] = fopen(name(b).c_str(), "wb");
            if (files[b] == nullptr) { err = "cannot create " + name(b); return false; }
        }
        stage.assign(threads, Stage());
        return true;
    }
    size_t buckets() const { return files.size(); }
    uint64_t count(size_t b) const { return counts[b]; }
    uint64_t wordCount(size_t b) const { return words[b]; }

    uint64_t *add(int thread, size_t bucket, size_t nWords) {
        Stage &s = stage[thread];
        s.refs.push_back(Ref{static_cast<uint32_t>(bucket), s.buf.size(), nWords});
        s.buf.resize(s.buf.size() + nWords);
        return s.buf.data() + s.buf.size() - nWords;
    }
    void maybeFlush(int thread) {
        if (stage[thread].buf.size() >= STAGE_WORDS) flush(thread);
    }
    void flush(int thread) {
        Stage &s = stage[thread];
        if (s.refs.empty()) return;
        std::stable_sort(s.refs.begin(), s.refs.end(), [](const Ref &a, const Ref &b) { return a.bucket < b.bucket; });
        for (size_t i = 0; i < s.refs.size();) {
            size_t j = i;
            while (j < s.refs.size() && s.refs[j].bucket == s.refs[i].bucket) j++;
            const uint32_t b = s.refs[i].bucket;
            std::lock_guard<std::mutex> lock(locks[b]);
            for (size_t k = i; k < j; k++) {
                if (fwrite(s.buf.data() + s.refs[k].off, sizeof(uint64_t), s.refs[k].n, files[b]) != s.refs[k].n) failed = true;
                words[b] += s.refs[k].n;
            }
            counts[b] += j - i;
            i = j;
        }
        s.refs.clear();
        s.buf.clear();
    }
    bool finish(std::string &err) {
        for (FILE *&f : files) {
            if (f != nullptr && fclose(f) != 0) failed = true;
            f = nullptr;
        }
        if (failed) err = "cannot write " + prefix + ".*";
        return failed == false;
    }
    std::string name(size_t b) const { return prefix + "." + std::to_string(b); }

private:
    static const size_t STAGE_WORDS = 1 << 22;
    struct Ref {
        uint32_t bucket;
        size_t off, n;
    };
    struct Stage {
        std::vector<uint64_t> buf;
        std::vector<Ref> refs;
    };
    std::string prefix;
    std::vector<FILE *> files;
    std::vector<uint64_t> counts, words;
    std::unique_ptr<std::mutex[]> locks;
    std::vector<Stage> stage;
    bool failed = false;
};

const size_t HDR_WORDS = sizeof(JoinHdr) / sizeof(uint64_t);

// the chunk layout of a join: center id ranges of 1 << shift ids; direct: the chunks hold pair records only, the
// member sequences read from the store (it fits the memory budget)
struct JoinMeta {
    uint64_t chunks = 0, shift = 0;
    bool direct = false;
    std::vector<uint64_t> count, words;

    bool write(const std::string &dir) const {
        FILE *f = fopen((dir + "/meta").c_str(), "w");
        if (f == nullptr) return false;
        fprintf(f, "riboseek pairjoin%s 1\n%llu %llu\n", direct ? " direct" : "", static_cast<unsigned long long>(chunks),
                static_cast<unsigned long long>(shift));
        for (size_t c = 0; c < chunks; c++) fprintf(f, "%llu %llu\n", static_cast<unsigned long long>(count[c]), static_cast<unsigned long long>(words[c]));
        return fclose(f) == 0;
    }
    bool read(const std::string &dir) {
        FILE *f = fopen((dir + "/meta").c_str(), "r");
        if (f == nullptr) return false;
        char head[64];
        unsigned long long a, b;
        bool ok = fgets(head, sizeof head, f) != NULL && fscanf(f, "%llu %llu", &a, &b) == 2;
        direct = ok && strstr(head, " direct ") != NULL;
        chunks = a;
        shift = b;
        count.assign(chunks, 0);
        words.assign(chunks, 0);
        for (size_t c = 0; ok && c < chunks; c++) {
            ok = fscanf(f, "%llu %llu", &a, &b) == 2;
            count[c] = a;
            words[c] = b;
        }
        fclose(f);
        return ok;
    }
};

// one chunk of a join, loaded: its records sorted by (center, member, diagonal) and the pair arrays over a 2-bit set
// (seqs, also the lengths): the chunk's own (its distinct centers from the store, then its distinct members, each
// once) or, direct, the whole store's (ids = store ids)
struct Chunk {
    std::unique_ptr<JoinHdr[]> recs;   // not zero-filled: every record is written
    size_t n = 0;
    std::vector<uint64_t> centers;
    PackedNt local;
    const PackedNt *seqs = nullptr;
    std::vector<uint32_t> q, t;
    std::vector<int16_t> d;
    const JoinHdr *hdr(size_t k) const { return &recs[k]; }
    size_t size() const { return n; }
    size_t centerLength(size_t k) const { return seqs->lengths()[q[k]]; }
    size_t memberLength(size_t k) const { return seqs->lengths()[t[k] & ~SeedDiagGpu::REVERSE]; }
};

// phase seconds of loadChunk: read, sort, local set
struct LoadTimes {
    double read = 0, sort = 0, local = 0;
};

bool recLess(const JoinHdr &x, const JoinHdr &y) {
    if (x.center != y.center) return x.center < y.center;
    if ((x.member & ~TOP) != (y.member & ~TOP)) return (x.member & ~TOP) < (y.member & ~TOP);
    return x.diag < y.diag;
}

// a direct join's set: every store sequence once, ids = store ids
void storeSet(const SeqStore &st, PackedNt &all, int threads) {
    all.assemble(st.size(), [&](size_t i) { return st.length(i); },
                 [&](size_t i) {
                     thread_local std::vector<uint64_t> bad;
                     return st.view(i, bad);
                 }, threads);
}

// a direct join's store fits the 32-bit pair arrays (ids below SeedDiagGpu::REVERSE)
bool directIds(const SeqStore &st) { return st.size() < static_cast<uint64_t>(SeedDiagGpu::REVERSE); }

// n bytes of a file into p, in parallel pieces
void readParallel(const std::string &name, void *p, size_t n, int threads) {
    const int fd = open(name.c_str(), O_RDONLY);
    if (fd < 0) die("cannot read " + name);
    const size_t PIECE = static_cast<size_t>(64) << 20;
    const size_t pieces = (n + PIECE - 1) / PIECE;
    size_t bad = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+:bad)
    for (size_t i = 0; i < pieces; i++) {
        size_t off = i * PIECE;
        const size_t end = std::min(n, off + PIECE);
        while (off < end) {
            const ssize_t r = pread(fd, static_cast<char *>(p) + off, end - off, static_cast<off_t>(off));
            if (r <= 0) {
                bad++;
                break;
            }
            off += static_cast<size_t>(r);
        }
    }
    close(fd);
    if (bad > 0) die("cannot read " + name);
}

void loadChunk(const SeqStore &st, const std::string &joinDir, const JoinMeta &jm, size_t c, Chunk &ch, int threads,
               const PackedNt *all, LoadTimes *lt = nullptr) {
    Timer phase;
    const std::string name = joinDir + "/chunk." + std::to_string(c);
    const size_t np = jm.count[c];
    if (jm.direct) {
        if (all == nullptr) die("a direct join is read with the store's 2-bit set");
        std::unique_ptr<PairRec[]> pr(new PairRec[np]);
        readParallel(name, pr.get(), np * sizeof(PairRec), threads);
        ch.recs.reset(new JoinHdr[np]);
        ch.n = np;
#pragma omp parallel for schedule(static) num_threads(threads)
        for (size_t k = 0; k < np; k++) {
            const PairRec &r = pr[k];
            ch.recs[k] = JoinHdr{r.center, r.member, r.diag, r.score, 0, 0};
        }
        pr.reset();
        if (lt != nullptr) lt->read += phase.getTimediff();
        phase.reset();
        SORT_PARALLEL(ch.recs.get(), ch.recs.get() + np, recLess);
        ch.centers.clear();
        ch.seqs = all;
        ch.q.resize(np);
        ch.t.resize(np);
        ch.d.resize(np);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (size_t k = 0; k < np; k++) {
            ch.q[k] = static_cast<uint32_t>(ch.recs[k].center);
            ch.t[k] = static_cast<uint32_t>(ch.recs[k].member & ~TOP) | ((ch.recs[k].member & TOP) ? SeedDiagGpu::REVERSE : 0);
            ch.d[k] = static_cast<int16_t>(ch.recs[k].diag);
        }
        if (lt != nullptr) lt->sort += phase.getTimediff();
        return;
    }
    // a record with where its member's sequence is (word offset in buf)
    struct Item {
        JoinHdr h;
        uint64_t off;
    };
    std::vector<Item> items(np);
    std::vector<uint64_t> buf(jm.words[c]);
    readParallel(name, buf.data(), buf.size() * sizeof(uint64_t), threads);
    size_t k = 0;
    for (size_t p = 0; p < buf.size(); k++) {
        const JoinHdr *h = reinterpret_cast<const JoinHdr *>(buf.data() + p);
        if (k < np) items[k] = Item{*h, p};
        p += HDR_WORDS + (h->len + 31) / 32 + h->runs;
    }
    if (k != np) die(name + ": record count differs from the meta");
    if (lt != nullptr) lt->read += phase.getTimediff();
    phase.reset();
    SORT_PARALLEL(items.begin(), items.end(), [](const Item &a, const Item &b) { return recLess(a.h, b.h); });
    ch.recs.reset(new JoinHdr[np]);
    ch.n = np;
    // distinct members (id, where its sequence is), in id order
    std::vector<std::pair<uint64_t, uint64_t>> mem(np);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t k = 0; k < np; k++) {
        ch.recs[k] = items[k].h;
        mem[k] = std::make_pair(items[k].h.member & ~TOP, items[k].off);
    }
    std::vector<Item>().swap(items);
    SORT_PARALLEL(mem.begin(), mem.end());
    mem.erase(std::unique(mem.begin(), mem.end(), [](const std::pair<uint64_t, uint64_t> &a, const std::pair<uint64_t, uint64_t> &b) {
        return a.first == b.first;
    }), mem.end());
    ch.centers.clear();
    std::vector<uint32_t> centerOf(np);
    for (size_t k = 0; k < np; k++) {
        if (ch.centers.empty() || ch.centers.back() != ch.recs[k].center) ch.centers.push_back(ch.recs[k].center);
        centerOf[k] = static_cast<uint32_t>(ch.centers.size() - 1);
    }
    const size_t nc = ch.centers.size(), nm = mem.size();
    if (lt != nullptr) lt->sort += phase.getTimediff();
    phase.reset();
    ch.local.assemble(nc + nm,
        [&](size_t i) {
            if (i < nc) return st.length(ch.centers[i]);
            return static_cast<size_t>(reinterpret_cast<const JoinHdr *>(buf.data() + mem[i - nc].second)->len);
        },
        [&](size_t i) {
            thread_local std::vector<uint64_t> bad;
            if (i < nc) return st.view(ch.centers[i], bad);
            const JoinHdr *h = reinterpret_cast<const JoinHdr *>(buf.data() + mem[i - nc].second);
            const uint64_t *w = reinterpret_cast<const uint64_t *>(h) + HDR_WORDS;
            const size_t nw = (h->len + 31) / 32;
            bad.assign((h->len + 63) / 64, 0);
            for (uint32_t r = 0; r < h->runs; r++) {
                const uint64_t run = w[nw + r];
                for (uint32_t p = SeqStore::runStart(run); p < SeqStore::runStart(run) + SeqStore::runLen(run) && p < h->len; p++) {
                    bad[p >> 6] |= uint64_t(1) << (p & 63);
                }
            }
            return PackedNt::View{w, bad.data(), h->len};
        }, threads);
    std::vector<uint64_t>().swap(buf);
    ch.seqs = &ch.local;
    ch.q.resize(np);
    ch.t.resize(np);
    ch.d.resize(np);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t k = 0; k < np; k++) {
        const uint64_t m = ch.recs[k].member & ~TOP;
        const size_t j = std::lower_bound(mem.begin(), mem.end(), m, [](const std::pair<uint64_t, uint64_t> &a, uint64_t v) {
            return a.first < v;
        }) - mem.begin();
        ch.q[k] = centerOf[k];
        ch.t[k] = static_cast<uint32_t>(nc + j) | ((ch.recs[k].member & TOP) ? SeedDiagGpu::REVERSE : 0);
        ch.d[k] = static_cast<int16_t>(ch.recs[k].diag);
    }
    if (lt != nullptr) lt->local += phase.getTimediff();
}

// The surviving records of a chunk (indices in chunk order) reduced to one per (center, member), as kmermatcher's merge
// over the pairs that pass the filter (redkmermatcher filters its per-mode pairs before the merge): per diagonal in
// the frame the k-mers were counted in (reverse center vs forward member for the opposite strand) the hits of both
// strands summed, the diagonal with the most (ties: the larger), its majority strand (ties: forward), the pair's
// score all surviving hits. A pair with one record keeps it (pair files with one record per pair pass unchanged).
struct Reduced {
    size_t k;
    int32_t score;
};

void reducePairs(const Chunk &ch, const std::vector<size_t> &sel, std::vector<Reduced> &out) {
    out.clear();
    struct Cand { int64_t raw; size_t k; };
    std::vector<Cand> run;
    for (size_t i = 0; i < sel.size();) {
        const JoinHdr *h = ch.hdr(sel[i]);
        size_t j = i + 1;
        while (j < sel.size() && ch.hdr(sel[j])->center == h->center && (ch.hdr(sel[j])->member & ~TOP) == (h->member & ~TOP)) j++;
        if (j == i + 1) {
            out.push_back(Reduced{sel[i], h->score});
            i = j;
            continue;
        }
        const int64_t lenDiff = static_cast<int64_t>(ch.centerLength(sel[i])) - static_cast<int64_t>(ch.memberLength(sel[i]));
        run.clear();
        int64_t total = 0;
        for (size_t x = i; x < j; x++) {
            const JoinHdr *r = ch.hdr(sel[x]);
            run.push_back(Cand{(r->member & TOP) ? lenDiff - r->diag : r->diag, sel[x]});
            total += r->score;
        }
        std::sort(run.begin(), run.end(), [](const Cand &a, const Cand &b) { return a.raw < b.raw; });
        int64_t best = -1;
        size_t bestK = run[0].k;
        for (size_t a = 0; a < run.size();) {
            size_t b = a;
            int64_t onDiag = 0, rev = 0;
            size_t fwdK = SIZE_MAX, revK = SIZE_MAX;
            while (b < run.size() && run[b].raw == run[a].raw) {
                const JoinHdr *r = ch.hdr(run[b].k);
                onDiag += r->score;
                if (r->member & TOP) {
                    rev += r->score;
                    revK = run[b].k;
                } else {
                    fwdK = run[b].k;
                }
                b++;
            }
            if (onDiag >= best) {
                best = onDiag;
                bestK = (rev > onDiag - rev || fwdK == SIZE_MAX) ? revK : fwdK;
            }
            a = b;
        }
        out.push_back(Reduced{bestK, static_cast<int32_t>(std::min<int64_t>(total, INT32_MAX))});
        i = j;
    }
}

// the E-value model's db statistics: residue total and GC statistic of the round's sequences (the store, or the units
// of RIBOSEEK_PAIR_UNITS), RIBOSEEK_PAIR_GCSTAT / RIBOSEEK_PAIR_DBRES instead when given
void dbStats(const SeqStore &st, const std::string &storeDir, int threads, double &dbRes, TargetGcStat &gc) {
    const char *gcEnv = getenv("RIBOSEEK_PAIR_GCSTAT");
    const char *unitEnv = getenv("RIBOSEEK_PAIR_UNITS");
    Units units;
    std::string err;
    if (units.open((unitEnv != NULL && *unitEnv != '\0') ? std::string(unitEnv) : storeDir, st.size(), err) == false) die(err);
    dbRes = 0;
    std::vector<TargetGcStat> part(threads);
#pragma omp parallel num_threads(threads) reduction(+:dbRes)
    {
        const int t = threadNum();
        std::string s;
#pragma omp for schedule(dynamic, 10000)
        for (size_t u = 0; u < units.size(); u++) {
            const uint64_t id = units[u];
            dbRes += static_cast<double>(st.length(id));
            if (gcEnv != NULL && *gcEnv != '\0') continue;
            st.decode(id, s);
            double g, n, dn[TargetGcStat::NSTATE];
            if (TargetGcStat::seqGc(s.data(), s.size(), g, n)) {
                TargetGcStat::seqDinuc(s.data(), s.size(), dn);
                part[t].add(g, n, dn);
            }
        }
    }
    if (gcEnv != NULL && *gcEnv != '\0') {
        if (gc.load(gcEnv) == false) die(std::string("cannot read ") + gcEnv);
    } else {
        for (const TargetGcStat &p : part) gc.merge(p);
    }
    const char *resEnv = getenv("RIBOSEEK_PAIR_DBRES");
    if (resEnv != NULL && *resEnv != '\0') dbRes = strtod(resEnv, NULL);
}

}  // namespace

int pairsfromdb(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    DBReader<unsigned int> pref(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA);
    pref.open(DBReader<unsigned int>::LINEAR_ACCCESS);
    FILE *out = openOut(par.db2.c_str(), "wb");
    std::mutex lock;
    size_t total = 0;
#pragma omp parallel num_threads(par.threads) reduction(+:total)
    {
        const int t = threadNum();
        std::vector<PairRec> recs;
#pragma omp for schedule(dynamic, 10000)
        for (size_t i = 0; i < pref.getSize(); i++) {
            const unsigned int center = pref.getDbKey(i);
            char *data = pref.getData(i, t);
            while (*data != '\0') {
                const hit_t h = QueryMatcher::parsePrefilterHit(data);
                data = Util::skipLine(data);
                if (h.seqId == center) continue;
                recs.push_back(PairRec{center, h.seqId | (h.prefScore < 0 ? TOP : 0), static_cast<short>(h.diagonal), std::abs(h.prefScore)});
            }
            if (recs.size() >= (1 << 20)) {
                std::lock_guard<std::mutex> g(lock);
                if (fwrite(recs.data(), sizeof(PairRec), recs.size(), out) != recs.size()) die("cannot write " + par.db2);
                total += recs.size();
                recs.clear();
            }
        }
        std::lock_guard<std::mutex> g(lock);
        if (fwrite(recs.data(), sizeof(PairRec), recs.size(), out) != recs.size()) die("cannot write " + par.db2);
        total += recs.size();
    }
    if (fclose(out) != 0) die("cannot close " + par.db2);
    pref.close();
    Debug(Debug::INFO) << total << " pairs\n";
    return EXIT_SUCCESS;
}

int pairjoin(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const std::string storeDir = par.filenames[0], pairFile = par.filenames[1], out = par.filenames[2];
    if (FileUtil::directoryExists(out.c_str()) == false) FileUtil::makeDir(out.c_str());
    SeqStore st;
    std::string err;
    if (st.open(storeDir, err) == false) die(err);
    const uint64_t nSeq = st.size();
    const size_t mem = envBytes("RIBOSEEK_PAIR_MEM", static_cast<size_t>(8) << 30);
    Timer timer;
    struct stat sb;
    if (stat(pairFile.c_str(), &sb) != 0) die("cannot read " + pairFile);
    const uint64_t nPairs = static_cast<uint64_t>(sb.st_size) / sizeof(PairRec);
    // per record in loadChunk beside the member sequences: its sort item and record, the member list, the pair arrays
    const size_t chunkRecBytes = sizeof(JoinHdr) + 8 + sizeof(JoinHdr) + 16 + 4 + 10;

    // the store within a quarter of the budget: no join, the pairs to center chunks (records only) and loadChunk reads
    // the member sequences from the store (RIBOSEEK_PAIR_DIRECT=0 / 1: never / always)
    const char *dirEnv = getenv("RIBOSEEK_PAIR_DIRECT");
    const bool direct = directIds(st) && ((dirEnv != NULL && *dirEnv != '\0') ? (*dirEnv != '0') : st.bytes() <= mem / 4);
    if (direct) {
        const size_t perRec = chunkRecBytes + sizeof(PairRec);
        int cBits = 0;
        while (cBits < 16 && (nPairs >> cBits) * perRec > mem / 2) cBits++;
        JoinMeta jm;
        jm.direct = true;
        jm.chunks = static_cast<uint64_t>(1) << cBits;
        jm.shift = static_cast<uint64_t>(std::max(0, bitsFor(nSeq) - cBits));
        RecordBuckets<PairRec> cb;
        if (cb.open(out + "/chunk", jm.chunks, par.threads, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false) die(err);
        FILE *in = FileUtil::openFileOrDie(pairFile.c_str(), "rb", true);
        std::vector<PairRec> buf(1 << 20);
        size_t r;
        while ((r = fread(buf.data(), sizeof(PairRec), buf.size(), in)) > 0) {
#pragma omp parallel for schedule(static) num_threads(par.threads)
            for (size_t i = 0; i < r; i++) cb.add(threadNum(), static_cast<size_t>(buf[i].center >> jm.shift), buf[i]);
        }
        fclose(in);
#pragma omp parallel num_threads(par.threads)
        cb.flush(threadNum());
        if (cb.finish(err) == false) die(err);
        for (size_t c = 0; c < jm.chunks; c++) {
            jm.count.push_back(cb.count(c));
            jm.words.push_back(0);
        }
        if (jm.write(out) == false) die("cannot write " + out + "/meta");
        Debug(Debug::INFO) << "Pair join: " << nPairs << " pairs into " << jm.chunks << " center chunks, the member sequences "
                           << "read from the store (" << (st.bytes() >> 20) << " MB, within the budget) " << timer.lap() << "\n";
        return EXIT_SUCCESS;
    }

    // pass 1: pairs to member-id-range buckets (each at most half the memory)
    int mBits = 0;
    while (mBits < 16 && (nPairs >> mBits) * sizeof(PairRec) > mem / 2) mBits++;
    const int mShift = std::max(0, bitsFor(nSeq) - mBits);
    RecordBuckets<PairRec> mb;
    if (mb.open(out + "/bymember", static_cast<size_t>(1) << mBits, par.threads, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false) die(err);
    {
        FILE *in = FileUtil::openFileOrDie(pairFile.c_str(), "rb", true);
        std::vector<PairRec> buf(1 << 20);
        size_t r;
        while ((r = fread(buf.data(), sizeof(PairRec), buf.size(), in)) > 0) {
#pragma omp parallel for schedule(static) num_threads(par.threads)
            for (size_t i = 0; i < r; i++) {
                const int t = threadNum();
                mb.add(t, static_cast<size_t>((buf[i].member & ~TOP) >> mShift), buf[i]);
            }
        }
        fclose(in);
#pragma omp parallel num_threads(par.threads)
        mb.flush(threadNum());
        if (mb.finish(err) == false) die(err);
    }
    Debug(Debug::INFO) << "Pair join: " << nPairs << " pairs into " << mb.buckets() << " member buckets " << timer.lap() << "\n";

    // pass 2: per member bucket, sorted by member; each member's sequence read once (ids increasing) and copied to
    // every pair of it, the joined records to the center chunks (chunk = center id range, sized like the buckets)
    // joined bytes per pair ~ header + the member's words: chunks of about half the memory
    uint64_t joinedWords = 0;
    {
        // the joined size: pairs x (header + member words + runs), from the member counts
        std::vector<uint64_t> wordsPerBucket(mb.buckets(), 0);
        std::vector<PairRec> v;
        for (size_t b = 0; b < mb.buckets(); b++) {
            if (mb.load(b, v, err) == false) die(err);
            uint64_t w = 0;
#pragma omp parallel for schedule(static) num_threads(par.threads) reduction(+:w)
            for (size_t i = 0; i < v.size(); i++) {
                const uint64_t m = v[i].member & ~TOP;
                w += HDR_WORDS + (st.length(m) + 31) / 32 + st.runCount(m);
            }
            joinedWords += w;
        }
    }
    int cBits = 0;
    while (cBits < 16 && ((joinedWords * sizeof(uint64_t) + nPairs * chunkRecBytes) >> cBits) > mem / 2) cBits++;
    JoinMeta jm;
    jm.chunks = static_cast<uint64_t>(1) << cBits;
    jm.shift = static_cast<uint64_t>(std::max(0, bitsFor(nSeq) - cBits));
    WordBuckets cb;
    if (cb.open(out + "/chunk", jm.chunks, par.threads, err) == false) die(err);
    std::vector<PairRec> v;
    for (size_t b = 0; b < mb.buckets(); b++) {
        if (mb.load(b, v, err) == false) die(err);
        mb.remove(b);
        SORT_PARALLEL(v.begin(), v.end(), [](const PairRec &x, const PairRec &y) { return (x.member & ~TOP) < (y.member & ~TOP); });
        // runs of one member split across threads at member boundaries
        const size_t n = v.size();
        std::vector<size_t> bound(par.threads + 1, n);
        bound[0] = 0;
        for (int t = 1; t < par.threads; t++) {
            size_t p = std::max(bound[t - 1], n * t / par.threads);
            while (p > 0 && p < n && (v[p].member & ~TOP) == (v[p - 1].member & ~TOP)) p++;
            bound[t] = p;
        }
#pragma omp parallel num_threads(par.threads)
        {
            const int t = threadNum();
            std::vector<uint64_t> bad;
            for (size_t i = bound[t]; i < bound[t + 1];) {
                const uint64_t m = v[i].member & ~TOP;
                size_t j = i;
                while (j < bound[t + 1] && (v[j].member & ~TOP) == m) j++;
                const SeqStore::IdxRec &r = st.rec(m);
                const PackedNt::View view = st.view(m, bad);
                const size_t nw = (r.len + 31) / 32;
                // the runs as stored (letters kept), straight from the store's view of them
                std::vector<uint64_t> runs;
                if (r.runs > 0) {
                    std::string s;
                    st.decode(m, s);
                    for (size_t p = 0; p < s.size();) {
                        const char c = s[p];
                        if (c == 'A' || c == 'C' || c == 'G' || c == 'T') { p++; continue; }
                        size_t q = p + 1;
                        while (q < s.size() && s[q] == c && q - p < SeqStore::MAX_RUN) q++;
                        runs.push_back(SeqStore::packRun(static_cast<uint32_t>(p), static_cast<uint32_t>(q - p), c));
                        p = q;
                    }
                }
                for (size_t k = i; k < j; k++) {
                    uint64_t *w = cb.add(t, static_cast<size_t>(v[k].center >> jm.shift), HDR_WORDS + nw + runs.size());
                    JoinHdr h{v[k].center, v[k].member, v[k].diag, v[k].score, r.len, static_cast<uint32_t>(runs.size())};
                    memcpy(w, &h, sizeof(h));
                    std::copy(view.code, view.code + nw, w + HDR_WORDS);
                    std::copy(runs.begin(), runs.end(), w + HDR_WORDS + nw);
                }
                cb.maybeFlush(t);
                i = j;
            }
            cb.flush(t);
        }
    }
    if (cb.finish(err) == false) die(err);
    for (size_t c = 0; c < jm.chunks; c++) {
        jm.count.push_back(cb.count(c));
        jm.words.push_back(cb.wordCount(c));
    }
    if (jm.write(out) == false) die("cannot write " + out + "/meta");
    Debug(Debug::INFO) << "Pair join: " << nPairs << " pairs with their member sequences in " << jm.chunks << " chunks, "
                       << ((joinedWords * 8) >> 20) << " MB " << timer.lap() << "\n";
    return EXIT_SUCCESS;
}

int pairfilter(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const std::string storeDir = par.filenames[0], joinDir = par.filenames[1], outFile = par.filenames[2];
    SeqStore st;
    std::string err;
    if (st.open(storeDir, err) == false) die(err);
    JoinMeta jm;
    if (jm.read(joinDir) == false) die("cannot read " + joinDir + "/meta");
    PackedNt all;
    if (jm.direct) storeSet(st, all, par.threads);
    const char *msEnv = getenv("RIBOSEEK_PAIR_MINSCORE");
    const int minScore = (msEnv != NULL && *msEnv != '\0') ? atoi(msEnv) : 24;
    FILE *out = openOut(outFile.c_str(), "wb");
    Timer timer;
    uint64_t pairs = 0, kept = 0, gpuPairs = 0, passed = 0;
    double filterSeconds = 0;
    for (size_t c = 0; c < jm.chunks; c++) {
        if (jm.count[c] == 0) continue;
        Chunk ch;
        loadChunk(st, joinDir, jm, c, ch, par.threads, jm.direct ? &all : nullptr);
        const size_t np = ch.size();
        std::vector<uint8_t> pass(np);
        SeedDiagFilter f;
        const std::string setup = f.init(*ch.seqs, par.threads, minScore);
        if (c == 0 || pairs == 0) Debug(Debug::INFO) << "Pair filter: " << setup << "\n";
        f.run(ch.q.data(), ch.t.data(), ch.d.data(), np, pass.data());
        std::vector<size_t> sel;
        for (size_t k = 0; k < np; k++) if (pass[k]) sel.push_back(k);
        std::vector<Reduced> red;
        reducePairs(ch, sel, red);
        std::vector<PairRec> keep;
        for (const Reduced &r : red) keep.push_back(PairRec{ch.hdr(r.k)->center, ch.hdr(r.k)->member, ch.hdr(r.k)->diag, r.score});
        passed += sel.size();
        if (fwrite(keep.data(), sizeof(PairRec), keep.size(), out) != keep.size()) die("cannot write " + outFile);
        pairs += np;
        kept += keep.size();
        gpuPairs += f.gpuPairs;
        filterSeconds += f.seconds;
    }
    if (fclose(out) != 0) die("cannot close " + outFile);
    Debug(Debug::INFO) << "Pair filter (ungapped +1/-1 score >= " << minScore << "): " << passed << " of " << pairs
                       << " records pass, " << kept << " pairs kept, "
                       << gpuPairs << " on the GPU, filter " << filterSeconds << " s, total " << timer.lap() << "\n";
    return EXIT_SUCCESS;
}

int pairdecide(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const std::string storeDir = par.filenames[0], joinDir = par.filenames[1], outFile = par.filenames[2];
    SeqStore st;
    std::string err;
    if (st.open(storeDir, err) == false) die(err);
    JoinMeta jm;
    if (jm.read(joinDir) == false) die("cannot read " + joinDir + "/meta");
    PackedNt all;
    if (jm.direct) storeSet(st, all, par.threads);
    Timer timer;
    double dbRes = 0;
    TargetGcStat gc;
    dbStats(st, storeDir, par.threads, dbRes, gc);
    pairdec::Decider decider;
    if (decider.init(par, dbRes, gc, err) == false) die(err);
    if (decider.gated()) Debug(Debug::INFO) << "Pair decisions: banded alignment gated on the ungapped alignment (RIBOSEEK_A2C_GATE_*)\n";
    // RIBOSEEK_PAIR_BOUND=1: the E-value bound (Decider::bound: records whose center and member cannot reach the
    // center's passing score are dropped before everything else; exact, but off by default: on S40 cascade 3 it drops
    // 3% of the records and costs more than it saves)
    const char *boundEnv = getenv("RIBOSEEK_PAIR_BOUND");
    const bool useBound = boundEnv != NULL && *boundEnv == '1';
    Debug(Debug::INFO) << "Pair decisions: residues " << static_cast<size_t>(dbRes) << ", score per column threshold "
                       << decider.scorePerColumn() << ", db statistics " << timer.lap() << "\n";
    const char *msEnv = getenv("RIBOSEEK_PAIR_MINSCORE");
    const int minScore = (msEnv != NULL && *msEnv != '\0') ? atoi(msEnv) : 0;
    const char *decEnv = getenv("RIBOSEEK_PAIR_DECISIONS");
    FILE *dec = (decEnv != NULL && *decEnv != '\0') ? openOut(decEnv, "wb") : NULL;
    FILE *out = openOut(outFile.c_str(), "wb");
    // RIBOSEEK_PAIR_HIST=<file>: per decided pair the best +1/-1 segment over its diagonals (at most 255), the decision
        // and both lengths, the ungapped alignment's log10 E-value and raw score, the k-mer hits, center and member ids
    // (calibrating the filter)
    const char *histEnv = getenv("RIBOSEEK_PAIR_HIST");
    FILE *hist = (histEnv != NULL && *histEnv != '\0') ? openOut(histEnv, "wb") : NULL;
    const char *l2Env = getenv("RIBOSEEK_PAIR_LEVEL2");
    const bool level2 = l2Env != NULL && *l2Env != '\0' && *l2Env != '0';
    if (level2) Debug(Debug::INFO) << "Pair decisions: second level (the GPU's banded accepts re-decided on the CPU, edge score = accept kind)\n";
    pairdec::Decider::Stats stats;
    uint64_t filtered = 0, unbound = 0;
    LoadTimes lt;
    std::unique_ptr<SeedDiagFilter> filter;
    double tFilter = 0, tReduce = 0, tDecide = 0, tWrite = 0, tRank = 0, tBound = 0;
    // a loaded chunk's pairs: the seed-diagonal filter, then one record per pair (sel: its record, red: its k-mer
    // score) and the pair arrays the decisions take
    auto filterReduce = [&](Chunk &ch, std::vector<size_t> &sel, std::vector<Reduced> &red, std::vector<uint32_t> &q,
                            std::vector<uint32_t> &t, std::vector<uint16_t> &d) {
        Timer phase;
        const size_t np = ch.size();
        sel.resize(np);
        for (size_t k = 0; k < np; k++) sel[k] = k;
        if (useBound) {
            std::vector<uint8_t> keep(np);
            decider.bound(*ch.seqs, ch.q.data(), ch.t.data(), np, keep.data());
            sel.clear();
            for (size_t k = 0; k < np; k++) if (keep[k]) sel.push_back(k);
            unbound += np - sel.size();
        }
        tBound += phase.getTimediff();
        phase.reset();
        if (minScore > 0 && sel.empty() == false) {
            const size_t nb = sel.size();
            std::vector<uint32_t> bq(nb), bt(nb);
            std::vector<int16_t> bd(nb);
            for (size_t i = 0; i < nb; i++) {
                bq[i] = ch.q[sel[i]];
                bt[i] = ch.t[sel[i]];
                bd[i] = ch.d[sel[i]];
            }
            std::vector<uint8_t> pass(nb);
            // one filter for every chunk over the store's set (its sequences on the device once)
            if (filter == nullptr || jm.direct == false) {
                filter.reset(new SeedDiagFilter());
                filter->init(*ch.seqs, par.threads, minScore);
            }
            SeedDiagFilter &f = *filter;
            f.run(bq.data(), bt.data(), bd.data(), nb, pass.data());
            size_t w = 0;
            for (size_t i = 0; i < nb; i++) if (pass[i]) sel[w++] = sel[i];
            sel.resize(w);
            filtered += nb - w;
        }
        tFilter += phase.getTimediff();
        phase.reset();
        reducePairs(ch, sel, red);
        sel.resize(red.size());
        for (size_t i = 0; i < red.size(); i++) sel[i] = red[i].k;
        q.resize(sel.size());
        t.resize(sel.size());
        d.resize(sel.size());
        for (size_t i = 0; i < sel.size(); i++) {
            q[i] = ch.q[sel[i]];
            t[i] = ch.t[sel[i]];
            d[i] = static_cast<uint16_t>(ch.d[sel[i]]);
        }
        tReduce += phase.getTimediff();
    };
    // RIBOSEEK_PAIR_TOPN=<N>: only each member's N best pairs (by the E-value of the ungapped alignment on the pair's
    // diagonal) are decided, as a prefilter keeps a query's best hits: at most N decisions per sequence. Pass 1 ranks:
    // per chunk the pairs (as the decisions would take them) to <edgeFile>_topn/cand.<chunk> and (member, E-value,
    // center, where) to buckets by member id range; each bucket's members keep their N best (ties: smaller center
    // id), as (chunk, index) to buckets by chunk; pass 2 decides the kept pairs chunk by chunk.
    const char *topEnv = getenv("RIBOSEEK_PAIR_TOPN");
    const size_t topN = (topEnv != NULL && *topEnv != '\0') ? strtoull(topEnv, NULL, 10) : 0;
    if (topN > 0 && hist != NULL) die("RIBOSEEK_PAIR_HIST and RIBOSEEK_PAIR_TOPN cannot be combined");
    // a decided pair's edge (and decision record)
    auto emit = [&](uint64_t center, uint64_t member, int32_t diag, int32_t score, uint8_t acc, std::vector<PairRec> &edges,
                    std::vector<uint64_t> &decRecs) {
        if (acc) edges.push_back(PairRec{center, member, diag, level2 ? acc : score});
        if (dec != NULL) {
            decRecs.push_back(center);
            decRecs.push_back(member);
            decRecs.push_back(acc != 0);
        }
    };
    auto writeOut = [&](const std::vector<PairRec> &edges, const std::vector<uint64_t> &decRecs) {
        if (fwrite(edges.data(), sizeof(PairRec), edges.size(), out) != edges.size()) die("cannot write " + outFile);
        if (dec != NULL && fwrite(decRecs.data(), sizeof(uint64_t), decRecs.size(), dec) != decRecs.size()) die("cannot write the decisions");
    };
    if (topN > 0) {
        struct Cand {
            uint64_t center, member;
            int32_t diag, score;
            uint32_t q, t;
            uint16_t d, pad;
        };
        struct Rank {
            uint64_t member, center;
            float log10E;
            uint32_t chunk, idx, pad;
        };
        const size_t mem = envBytes("RIBOSEEK_PAIR_MEM", static_cast<size_t>(8) << 30);
        const std::string candDir = outFile + "_topn";
        if (FileUtil::directoryExists(candDir.c_str()) == false && FileUtil::makeDir(candDir.c_str()) == false) die("cannot create " + candDir);
        uint64_t nRecs = 0;
        for (size_t c = 0; c < jm.chunks; c++) nRecs += jm.count[c];
        int mBits = 0;
        while (mBits < 16 && (nRecs >> mBits) * sizeof(Rank) > mem / 4) mBits++;
        const int mShift = std::max(0, bitsFor(st.size()) - mBits);
        const size_t staging = std::min(mem / 8, static_cast<size_t>(1) << 30);
        BucketMemory pool(mem / 2);
        RecordBuckets<Rank> rb;
        if (rb.open(candDir + "/rank", static_cast<size_t>(1) << mBits, par.threads, staging, err, &pool, nRecs) == false) die(err);
        std::vector<uint64_t> nCand(jm.chunks, 0);
        uint64_t ranked = 0;
        for (size_t c = 0; c < jm.chunks; c++) {
            if (jm.count[c] == 0) continue;
            Chunk ch;
            loadChunk(st, joinDir, jm, c, ch, par.threads, jm.direct ? &all : nullptr, &lt);
            std::vector<size_t> sel;
            std::vector<Reduced> red;
            std::vector<uint32_t> q, t;
            std::vector<uint16_t> d;
            filterReduce(ch, sel, red, q, t, d);
            Timer phase;
            std::vector<float> le(sel.size());
            std::vector<int32_t> us(sel.size());
            decider.ungapped(*ch.seqs, q.data(), t.data(), d.data(), sel.size(), le.data(), us.data());
            std::vector<Cand> cand(sel.size());
#pragma omp parallel for schedule(static) num_threads(par.threads)
            for (size_t i = 0; i < sel.size(); i++) {
                const JoinHdr *h = ch.hdr(sel[i]);
                cand[i] = Cand{h->center, h->member, h->diag, red[i].score, q[i], t[i], d[i], 0};
                rb.add(threadNum(), static_cast<size_t>((h->member & ~TOP) >> mShift),
                       Rank{h->member & ~TOP, h->center, le[i], static_cast<uint32_t>(c), static_cast<uint32_t>(i), 0});
            }
            const std::string name = candDir + "/cand." + std::to_string(c);
            FILE *f = openOut(name, "wb");
            if (fwrite(cand.data(), sizeof(Cand), cand.size(), f) != cand.size() || fclose(f) != 0) die("cannot write " + name);
            nCand[c] = cand.size();
            ranked += cand.size();
            tRank += phase.getTimediff();
        }
#pragma omp parallel num_threads(par.threads)
        rb.flush(threadNum());
        if (rb.finish(err) == false) die(err);
        // each member's N best, as (chunk, index) by chunk
        Timer phase;
        RecordBuckets<uint32_t> kb;
        if (kb.open(candDir + "/keep", jm.chunks, 1, staging, err, &pool) == false) die(err);
        uint64_t kept = 0;
        std::vector<Rank> r;
        for (size_t b = 0; b < rb.buckets(); b++) {
            if (rb.take(b, r, err) == false) die(err);
            SORT_PARALLEL(r.begin(), r.end(), [](const Rank &x, const Rank &y) {
                if (x.member != y.member) return x.member < y.member;
                if (x.log10E != y.log10E) return x.log10E < y.log10E;
                if (x.center != y.center) return x.center < y.center;
                if (x.chunk != y.chunk) return x.chunk < y.chunk;
                return x.idx < y.idx;
            });
            for (size_t i = 0, rank = 0; i < r.size(); i++) {
                rank = (i > 0 && r[i].member == r[i - 1].member) ? rank + 1 : 0;
                if (rank < topN) {
                    kb.add(0, r[i].chunk, r[i].idx);
                    kept++;
                }
            }
        }
        std::vector<Rank>().swap(r);
        kb.flush(0);
        if (kb.finish(err) == false) die(err);
        tRank += phase.getTimediff();
        Debug(Debug::INFO) << "Pair decisions: " << kept << " of " << ranked << " pairs among their member's " << topN
                           << " best by the ungapped E-value " << timer.lap() << "\n";
        // pass 2: the kept pairs decided
        for (size_t c = 0; c < jm.chunks; c++) {
            if (nCand[c] == 0) continue;
            phase.reset();
            const std::string name = candDir + "/cand." + std::to_string(c);
            std::vector<Cand> cand(nCand[c]);
            FILE *f = FileUtil::openFileOrDie(name.c_str(), "rb", true);
            if (fread(cand.data(), sizeof(Cand), cand.size(), f) != cand.size()) die("cannot read " + name);
            fclose(f);
            unlink(name.c_str());
            std::vector<uint32_t> keep;
            if (kb.take(c, keep, err) == false) die(err);
            std::sort(keep.begin(), keep.end());
            std::vector<uint32_t> q(keep.size()), t(keep.size());
            std::vector<uint16_t> d(keep.size());
            for (size_t i = 0; i < keep.size(); i++) {
                const Cand &x = cand[keep[i]];
                q[i] = x.q;
                t[i] = x.t;
                d[i] = x.d;
            }
            tRank += phase.getTimediff();
            // the chunk's sequences: the store's set, or its local set again
            Chunk ch;
            if (jm.direct == false) loadChunk(st, joinDir, jm, c, ch, par.threads, nullptr, &lt);
            const PackedNt &seqs = jm.direct ? all : *ch.seqs;
            phase.reset();
            std::vector<uint8_t> acc(keep.size());
            decider.decide(seqs, q.data(), t.data(), d.data(), keep.size(), acc.data(), stats, level2);
            tDecide += phase.getTimediff();
            phase.reset();
            std::vector<PairRec> edges;
            std::vector<uint64_t> decRecs;
            for (size_t i = 0; i < keep.size(); i++) {
                const Cand &x = cand[keep[i]];
                emit(x.center, x.member, x.diag, x.score, acc[i], edges, decRecs);
            }
            writeOut(edges, decRecs);
            tWrite += phase.getTimediff();
        }
        rmdir(candDir.c_str());
    }
    for (size_t c = 0; topN == 0 && c < jm.chunks; c++) {
        if (jm.count[c] == 0) continue;
        Chunk ch;
        loadChunk(st, joinDir, jm, c, ch, par.threads, jm.direct ? &all : nullptr, &lt);
        const size_t np = ch.size();
        std::vector<uint8_t> pairBest;
        if (hist != NULL) {
            pairBest.resize(np);
            const PackedNt &p = *ch.seqs;
#pragma omp parallel num_threads(par.threads)
            {
                DiagonalScore ds;
                std::vector<uint64_t> rc, rb;
#pragma omp for schedule(dynamic, 4096)
                for (size_t k = 0; k < np; k++) {
                    PackedNt::View m = p.get(ch.t[k] & ~SeedDiagGpu::REVERSE);
                    if (ch.t[k] & SeedDiagGpu::REVERSE) m = PackedNt::reverseComplement(m, rc, rb);
                    pairBest[k] = static_cast<uint8_t>(ds.best(p.get(ch.q[k]), m, ch.d[k], 255));
                }
            }
            for (size_t i = 0; i < np;) {
                size_t j = i + 1;
                uint8_t b = pairBest[i];
                while (j < np && ch.hdr(j)->center == ch.hdr(i)->center && (ch.hdr(j)->member & ~TOP) == (ch.hdr(i)->member & ~TOP)) b = std::max(b, pairBest[j++]);
                for (size_t x = i; x < j; x++) pairBest[x] = b;
                i = j;
            }
        }
        std::vector<size_t> sel;
        std::vector<Reduced> red;
        std::vector<uint32_t> q, t;
        std::vector<uint16_t> d;
        filterReduce(ch, sel, red, q, t, d);
        Timer phase;
        std::vector<uint8_t> acc(sel.size());
        decider.decide(*ch.seqs, q.data(), t.data(), d.data(), sel.size(), acc.data(), stats, level2);
        tDecide += phase.getTimediff();
        phase.reset();
        std::vector<PairRec> edges;
        std::vector<uint64_t> decRecs;
        for (size_t i = 0; i < sel.size(); i++) {
            const JoinHdr *h = ch.hdr(sel[i]);
            emit(h->center, h->member, h->diag, red[i].score, acc[i], edges, decRecs);
        }
        writeOut(edges, decRecs);
        if (hist != NULL) {
            struct HistRec { uint8_t best, acc; uint16_t pad; uint32_t qlen, tlen; float log10E; int32_t score, kmerScore; uint64_t center, member; };
            std::vector<float> le(sel.size());
            std::vector<int32_t> us(sel.size());
            decider.ungapped(*ch.seqs, q.data(), t.data(), d.data(), sel.size(), le.data(), us.data());
            std::vector<HistRec> hr(sel.size());
            for (size_t i = 0; i < sel.size(); i++) {
                hr[i] = HistRec{pairBest[sel[i]], acc[i], 0, static_cast<uint32_t>(ch.centerLength(sel[i])), static_cast<uint32_t>(ch.memberLength(sel[i])),
                                le[i], us[i], red[i].score, ch.hdr(sel[i])->center, ch.hdr(sel[i])->member & ~TOP};
            }
            if (fwrite(hr.data(), sizeof(HistRec), hr.size(), hist) != hr.size()) die("cannot write the histogram records");
        }
        tWrite += phase.getTimediff();
    }
    if (fclose(out) != 0 || (dec != NULL && fclose(dec) != 0) || (hist != NULL && fclose(hist) != 0)) die("cannot close the outputs");
    Debug(Debug::INFO) << "Pair decisions: " << stats.accepted << " of " << stats.pairs << " pairs accepted ("
                       << unbound << " records below the E-value bound and " << filtered << " filtered before), " << stats.gpuDecided << " decided on the GPU, " << stats.cpuDecided
                       << " on the CPU; GPU stage " << stats.gpuSeconds << " s, CPU " << stats.cpuSeconds << " s, total "
                       << timer.lap() << "\n";
    Debug(Debug::INFO) << "Pair decisions, phases (s): read " << lt.read << ", sort " << lt.sort << ", local set " << lt.local
                       << ", bound " << tBound << ", filter " << tFilter << ", reduce " << tReduce << ", rank " << tRank << ", decide " << tDecide
                       << " (query E-value setup " << stats.setupSeconds << "), write " << tWrite << "\n";
    return EXIT_SUCCESS;
}

int pairelements(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const std::string storeDir = par.filenames[0], joinDir = par.filenames[1], outFile = par.filenames[2];
    SeqStore st;
    std::string err;
    if (st.open(storeDir, err) == false) die(err);
    JoinMeta jm;
    if (jm.read(joinDir) == false) die("cannot read " + joinDir + "/meta");
    PackedNt all;
    if (jm.direct) storeSet(st, all, par.threads);
    Timer timer;
    double dbRes = 0;
    TargetGcStat gc;
    dbStats(st, storeDir, par.threads, dbRes, gc);
    pairdec::Decider decider;
    if (decider.init(par, dbRes, gc, err) == false) die(err);
    Debug(Debug::INFO) << "Element checks: residues " << static_cast<size_t>(dbRes) << ", db statistics " << timer.lap() << "\n";
    const char *cluFile = getenv("RIBOSEEK_PAIR_CLU");
    if (cluFile != NULL && *cluFile == '\0') cluFile = NULL;
    Mapped<CluRec> clu;
    if (cluFile != NULL && clu.open(cluFile, err) == false) die(err);
    FILE *out = openOut(outFile.c_str(), "wb");
    pairdec::Decider::Stats stats;
    for (size_t c = 0; c < jm.chunks; c++) {
        if (jm.count[c] == 0) continue;
        Chunk ch;
        loadChunk(st, joinDir, jm, c, ch, par.threads, jm.direct ? &all : nullptr);
        const size_t np = ch.size();
        // with the clusters: the pairs of one edge (center, the element's representative) together, checked up to the
        // first failure (one failing element removes the edge)
        std::vector<size_t> order(np), group;
        for (size_t k = 0; k < np; k++) order[k] = k;
        if (cluFile != NULL) {
            std::vector<uint64_t> repOf(np);
            size_t missing = 0;
#pragma omp parallel for schedule(static) num_threads(par.threads) reduction(+:missing)
            for (size_t k = 0; k < np; k++) {
                const uint64_t m = ch.hdr(k)->member & ~TOP;
                size_t lo = 0, hi = clu.size();
                while (lo < hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    if (clu[mid].member < m) lo = mid + 1; else hi = mid;
                }
                if (lo < clu.size() && clu[lo].member == m) {
                    repOf[k] = clu[lo].rep & ~TOP;
                } else {
                    missing++;
                }
            }
            if (missing > 0) die(std::to_string(missing) + " elements not in " + cluFile);
            SORT_PARALLEL(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (ch.q[a] != ch.q[b]) return ch.q[a] < ch.q[b];
                if (repOf[a] != repOf[b]) return repOf[a] < repOf[b];
                return a < b;
            });
            for (size_t i = 0; i < np; i++) {
                if (i == 0 || ch.q[order[i]] != ch.q[order[i - 1]] || repOf[order[i]] != repOf[order[i - 1]]) group.push_back(i);
            }
            group.push_back(np);
        }
        std::vector<uint32_t> q(np), t(np);
        std::vector<uint16_t> d(np);
        for (size_t i = 0; i < np; i++) {
            q[i] = ch.q[order[i]];
            t[i] = ch.t[order[i]];
            d[i] = static_cast<uint16_t>(ch.d[order[i]]);
        }
        std::vector<uint8_t> ordered(np), pass(np);
        decider.decideElements(*ch.seqs, q.data(), t.data(), d.data(), np, ordered.data(), stats,
                               group.empty() ? nullptr : group.data(), group.empty() ? 0 : group.size() - 1);
        for (size_t i = 0; i < np; i++) pass[order[i]] = ordered[i];
        std::vector<PairRec> fails;
        for (size_t k = 0; k < np; k++) {
            if (pass[k] == 0) fails.push_back(PairRec{ch.hdr(k)->center, ch.hdr(k)->member, ch.hdr(k)->diag, 0});
        }
        if (fwrite(fails.data(), sizeof(PairRec), fails.size(), out) != fails.size()) die("cannot write " + outFile);
    }
    if (fclose(out) != 0) die("cannot close " + outFile);
    Debug(Debug::INFO) << "Element checks: " << stats.accepted << " of " << stats.pairs << " element pairs pass, "
                       << stats.pairs - stats.accepted << " fail, " << stats.smithWaterman << " by Smith-Waterman, "
                       << stats.skipped << " not checked (their edge already failed); CPU "
                       << stats.cpuSeconds << " s, total " << timer.lap() << "\n";
    return EXIT_SUCCESS;
}
