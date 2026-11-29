// Clustering over a sequence store (SeqStore.h), disk-bounded, on the edge files of pairdecide (SeqStorePairs.cpp):
//   storeclust storeDir unitFile edgeFile cluFile
//        align2clust's set cover (--cluster-mode 0) over the accepted edges (center, member): a center's set is itself
//        and its accepted members; the largest set whose members are all unassigned is taken, a set that lost members
//        to earlier ones put back with its new size (lazy greedy), ties to the shorter center, then the larger id
//        (align2clust's larger local id under its length sort); units in no set are singletons. Streamed: the edges
//        bucketed by center (sets counted), the sets externally sorted by (size desc, length, id desc), read in that
//        order beside a queue of the sets put back (in memory up to the budget, then sorted runs on disk), one bit
//        per store id for the assigned units, the assignments bucketed by member and written in member order.
//   clumerge cluA cluB cluFile
//        mergeclusters of two steps: cluB clusters the representatives of cluA; a unit goes to the cluB
//        representative of its cluA representative, the strands composed
//   cluelements cluFile edgeFile pairFile
//        linclust's second level, the filter-clu members: for every accepted representative pair (center C, target T;
//        the edges of pairdecide with RIBOSEEK_PAIR_LEVEL2=1, score = 1: ungapped accept, 2: banded) a pair (C,
//        element) for every other member of T's cluster in cluFile, its strand to C composed, on the pair's diagonal
//        (ungapped) or diagonal 0 (banded), as align2clust checks them; decided by pairelements
//   cluprune cluFile edgeFile failFile edgeOut
//        the edges with an element in failFile (pairelements' failing (C, element) pairs) removed
//   storeunits storeDir idFile unitFile   a list of sequence names (one per line) to a unit file of their store ids
//   storetsv storeDir cluFile tsvFile      a cluster file as igr_cluster.sh's round.tsv: "rep\tmember\t+|-" by rep
//        (both hold every name in memory: a bridge to the name-keyed script, not part of the 100 TB path)
// Cluster file: records (member, representative | 1 << 63 when the member is the representative's reverse
// complement), sorted by member, one per unit; cluFile.reps: the representatives (uint64, increasing), the units of the
// next level or round. Edge and pair files: SeqStorePairs.cpp's pair records.
// RIBOSEEK_CLU_MEM (8G): the memory budget (buckets, sort runs, queue); RIBOSEEK_CLU_TMP: the bucket and run directory
// (default: output + "_tmp"). The assigned bits (store size / 8 bytes) come on top.
#include "LocalParameters.h"
#include "Debug.h"
#include "FileUtil.h"
#include "Timer.h"
#include "Util.h"
#include "FastSort.h"
#include "SeqStore.h"
#include "RecordBuckets.h"
#include "StoreUnits.h"
#include "ExtSort.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <unordered_map>
#include <memory>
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

struct CluRec {
    uint64_t member, rep;
};

struct Edge {
    uint64_t center, member;
};

// a set's member (the center's own record: member = center), keyed by the set's order
struct SetRec {
    uint32_t count, len;
    uint64_t center, member;
};

// align2clust's set-cover heap: the largest set first; ties: the larger local id under its length sort (length desc,
// id asc), i.e. the shorter, then the larger id
struct SetOrder {
    bool operator()(const SetRec &a, const SetRec &b) const {
        if (a.count != b.count) return a.count > b.count;
        if (a.len != b.len) return a.len < b.len;
        if (a.center != b.center) return a.center > b.center;
        return a.member < b.member;
    }
};

bool sameSet(const SetRec &a, const SetRec &b) { return a.center == b.center && a.count == b.count; }

size_t envBytes(const char *name, size_t def) {
    const char *e = getenv(name);
    if (e == NULL || *e == '\0') return def;
    char *end = NULL;
    double v = strtod(e, &end);
    if (end != NULL && (*end == 'G' || *end == 'g')) v *= 1024.0 * 1024 * 1024;
    if (end != NULL && (*end == 'M' || *end == 'm')) v *= 1024.0 * 1024;
    return v > 0 ? static_cast<size_t>(v) : def;
}

void die(const std::string &msg) {
    Debug(Debug::ERROR) << msg << "\n";
    EXIT(EXIT_FAILURE);
}

FILE *openOut(const std::string &name, const char *mode) {
    if (FileUtil::fileExists(name.c_str())) FileUtil::remove(name.c_str());
    return FileUtil::openFileOrDie(name.c_str(), mode, false);
}

bool madeTmp = false;

int bitsFor(uint64_t n) { return n == 0 ? 0 : 64 - __builtin_clzll(n); }

int threadNum() {
#ifdef OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

uint64_t recordsIn(const std::string &f, size_t recSize) {
    struct stat sb;
    if (stat(f.c_str(), &sb) != 0) die("cannot read " + f);
    return static_cast<uint64_t>(sb.st_size) / recSize;
}

// id-range buckets for `bytes` of records over ids < idLimit: the shift giving buckets of at most a quarter of mem
int rangeShift(uint64_t bytes, uint64_t idLimit, size_t mem) {
    int b = 0;
    while (b < 20 && (bytes >> b) > mem / 4) b++;
    return std::max(0, bitsFor(idLimit) - b);
}

size_t bucketCount(uint64_t idLimit, int shift) { return static_cast<size_t>((idLimit >> shift) + 1); }

// every record of a file, in blocks, to fn(thread, record) on several threads
template <typename R, typename F>
void forBlocks(const std::string &f, int threads, F &&fn) {
    FILE *in = FileUtil::openFileOrDie(f.c_str(), "rb", true);
    std::vector<R> buf(1 << 20);
    size_t r;
    while ((r = fread(buf.data(), sizeof(R), buf.size(), in)) > 0) {
#pragma omp parallel num_threads(threads)
        {
            const int t = threadNum();
#pragma omp for schedule(static)
            for (size_t i = 0; i < r; i++) fn(t, buf[i]);
        }
    }
    fclose(in);
}

// the bucket and run directory; removeTmp drops it again when this run made it (its files are removed as used)
std::string tmpDir(const std::string &out) {
    const char *e = getenv("RIBOSEEK_CLU_TMP");
    const std::string d = (e != NULL && *e != '\0') ? std::string(e) : out + "_tmp";
    if (FileUtil::directoryExists(d.c_str()) == false) {
        FileUtil::makeDir(d.c_str());
        madeTmp = true;
    }
    return d;
}

void removeTmp(const std::string &d) {
    if (madeTmp) rmdir(d.c_str());
}

// a cluster file written in member order, with its .reps
class CluWriter {
public:
    void open(const std::string &f) {
        name = f;
        out = openOut(f, "wb");
        reps = openOut(f + ".reps", "wb");
    }
    void add(const CluRec &r) {
        buf.push_back(r);
        if (r.member == (r.rep & ~TOP)) repBuf.push_back(r.member);
        if (buf.size() >= (1 << 20)) flush();
    }
    void close() {
        flush();
        if (fclose(out) != 0 || fclose(reps) != 0) die("cannot write " + name);
    }
    uint64_t units = 0, clusters = 0;

private:
    void flush() {
        if (writeRecords(out, buf.data(), buf.size()) == false || writeRecords(reps, repBuf.data(), repBuf.size()) == false) {
            die("cannot write " + name);
        }
        units += buf.size();
        clusters += repBuf.size();
        buf.clear();
        repBuf.clear();
    }
    std::string name;
    FILE *out = nullptr, *reps = nullptr;
    std::vector<CluRec> buf;
    std::vector<uint64_t> repBuf;
};

// the sets put back with fewer members, served in SetOrder: whole sets in memory up to the budget, then sorted runs
// on disk (all keys put back lie behind the set being processed, so a run never has to take an earlier set)
class Requeue {
public:
    void open(const std::string &p, size_t memBytes) {
        prefix = p;
        cap = std::max<size_t>(1024, memBytes / sizeof(SetRec));
    }
    ~Requeue() {
        runs.clear();
        for (const std::string &n : names) unlink(n.c_str());
    }

    void put(const std::vector<SetRec> &set) {
        heap.push_back(Ent{set[0], pool.size(), set.size()});
        std::push_heap(heap.begin(), heap.end(), EntOrder());
        pool.insert(pool.end(), set.begin(), set.end());
        live += set.size();
        if (pool.size() > cap) spill();
    }

    const SetRec *peek() const {
        const SetRec *best = heap.empty() ? nullptr : &heap.front().key;
        for (const std::unique_ptr<RunReader<SetRec>> &r : runs) {
            const SetRec *h = r->peek();
            if (h != nullptr && (best == nullptr || SetOrder()(*h, *best))) best = h;
        }
        return best;
    }

    // the first set (peek()'s)
    void take(std::vector<SetRec> &out) {
        out.clear();
        const SetRec *best = peek();
        if (heap.empty() == false && best == &heap.front().key) {
            const Ent e = heap.front();
            std::pop_heap(heap.begin(), heap.end(), EntOrder());
            heap.pop_back();
            out.assign(pool.begin() + e.off, pool.begin() + e.off + e.n);
            live -= e.n;
            if (heap.empty()) pool.clear();
            return;
        }
        for (std::unique_ptr<RunReader<SetRec>> &r : runs) {
            if (r->peek() != best) continue;
            const SetRec first = *best;
            while (r->peek() != nullptr && sameSet(*r->peek(), first)) {
                out.push_back(*r->peek());
                r->pop();
            }
            if (r->failed()) die("cannot read the set-cover queue runs " + prefix + ".*");
            return;
        }
    }

    uint64_t spilled = 0;

private:
    struct Ent {
        SetRec key;
        size_t off, n;
    };
    struct EntOrder {
        bool operator()(const Ent &a, const Ent &b) const { return SetOrder()(b.key, a.key); }
    };

    void spill() {
        std::vector<SetRec> all;
        all.reserve(live);
        for (const Ent &e : heap) all.insert(all.end(), pool.begin() + e.off, pool.begin() + e.off + e.n);
        heap.clear();
        pool.clear();
        live = 0;
        SORT_PARALLEL(all.begin(), all.end(), SetOrder());
        writeRun(all);
        spilled += all.size();
        if (runs.size() > 32) {
            // the runs' remaining records merged into one
            std::vector<SetRec> buf;
            const std::string n = prefix + ".q" + std::to_string(nextRun++);
            FILE *f = fopen(n.c_str(), "wb");
            if (f == nullptr) die("cannot write " + n);
            uint64_t count = 0;
            while (true) {
                RunReader<SetRec> *best = nullptr;
                for (std::unique_ptr<RunReader<SetRec>> &r : runs) {
                    if (r->peek() != nullptr && (best == nullptr || SetOrder()(*r->peek(), *best->peek()))) best = r.get();
                }
                if (best == nullptr) break;
                buf.push_back(*best->peek());
                best->pop();
                if (buf.size() >= (1 << 16)) {
                    if (writeRecords(f, buf.data(), buf.size()) == false) die("cannot write " + n);
                    count += buf.size();
                    buf.clear();
                }
            }
            for (std::unique_ptr<RunReader<SetRec>> &r : runs) {
                if (r->failed()) die("cannot read the set-cover queue runs " + prefix + ".*");
            }
            if (writeRecords(f, buf.data(), buf.size()) == false || fclose(f) != 0) die("cannot write " + n);
            count += buf.size();
            runs.clear();
            for (const std::string &old : names) unlink(old.c_str());
            names.assign(1, n);
            runs.emplace_back(new RunReader<SetRec>());
            if (runs.back()->open(n, count, std::max<size_t>(1024, cap / 4)) == false) die("cannot read " + n);
        }
    }

    void writeRun(const std::vector<SetRec> &all) {
        const std::string n = prefix + ".q" + std::to_string(nextRun++);
        FILE *f = fopen(n.c_str(), "wb");
        if (f == nullptr || writeRecords(f, all.data(), all.size()) == false || fclose(f) != 0) die("cannot write " + n);
        names.push_back(n);
        runs.emplace_back(new RunReader<SetRec>());
        if (runs.back()->open(n, all.size(), std::max<size_t>(1024, cap / 64)) == false) die("cannot read " + n);
    }

    std::string prefix;
    size_t cap = 1024, live = 0, nextRun = 0;
    std::vector<SetRec> pool;
    std::vector<Ent> heap;
    std::vector<std::unique_ptr<RunReader<SetRec>>> runs;
    std::vector<std::string> names;
};

void checkSorted(const Mapped<CluRec> &c, const std::string &name) {
    for (size_t i = 1; i < c.size(); i++) {
        if (c[i].member <= c[i - 1].member) die(name + ": not a cluster file (members must increase)");
    }
}

// the records of a mapped cluster file with member ids in [lo, hi)
std::pair<size_t, size_t> memberRange(const Mapped<CluRec> &c, uint64_t lo, uint64_t hi) {
    auto less = [](const CluRec &r, uint64_t id) { return r.member < id; };
    const size_t a = std::lower_bound(c.begin(), c.end(), lo, less) - c.begin();
    const size_t b = std::lower_bound(c.begin() + a, c.end(), hi, less) - c.begin();
    return std::make_pair(a, b);
}

}  // namespace

int storeclust(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const std::string storeDir = par.filenames[0], unitFile = par.filenames[1], edgeFile = par.filenames[2],
                      outFile = par.filenames[3];
    SeqStore st;
    std::string err;
    if (st.open(storeDir, err) == false) die(err);
    Units units;
    if (units.open(unitFile, st.size(), err) == false) die(err);
    const uint64_t nSeq = st.size();
    const size_t mem = envBytes("RIBOSEEK_CLU_MEM", static_cast<size_t>(8) << 30);
    const std::string tmp = tmpDir(outFile);
    Timer timer;

    // 1. the edges to center-range buckets
    const uint64_t nEdges = recordsIn(edgeFile, sizeof(PairRec));
    const int cShift = rangeShift(nEdges * sizeof(Edge), nSeq, mem);
    RecordBuckets<Edge> eb;
    if (eb.open(tmp + "/edges", bucketCount(nSeq, cShift), par.threads, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false) die(err);
    std::atomic<uint64_t> bad(0);
    forBlocks<PairRec>(edgeFile, par.threads, [&](int t, const PairRec &p) {
        const uint64_t m = p.member & ~TOP;
        if (p.center >= nSeq || m >= nSeq) {
            bad++;
            return;
        }
        if (m != p.center) eb.add(t, static_cast<size_t>(p.center >> cShift), Edge{p.center, p.member});
    });
#pragma omp parallel num_threads(par.threads)
    eb.flush(threadNum());
    if (eb.finish(err) == false) die(err);
    if (bad > 0) die(edgeFile + ": " + std::to_string(bad.load()) + " edges with ids outside the store");

    // 2. per bucket: the sets counted (one per (center, member); a duplicate pair counts once) and sorted
    ExtSort<SetRec, SetOrder> sets;
    sets.open(tmp + "/sets", mem / 2);
    uint64_t nSets = 0, nMembers = 0;
    {
        std::vector<Edge> v;
        std::vector<SetRec> recs;
        for (size_t b = 0; b < eb.buckets(); b++) {
            if (eb.load(b, v, err) == false) die(err);
            eb.remove(b);
            SORT_PARALLEL(v.begin(), v.end(), [](const Edge &x, const Edge &y) {
                if (x.center != y.center) return x.center < y.center;
                if ((x.member & ~TOP) != (y.member & ~TOP)) return (x.member & ~TOP) < (y.member & ~TOP);
                return x.member < y.member;
            });
            recs.clear();
            for (size_t i = 0; i < v.size();) {
                size_t j = i;
                const size_t first = recs.size();
                recs.push_back(SetRec{0, static_cast<uint32_t>(st.length(v[i].center)), v[i].center, v[i].center});
                while (j < v.size() && v[j].center == v[i].center) {
                    if (j == i || (v[j].member & ~TOP) != (v[j - 1].member & ~TOP)) {
                        recs.push_back(SetRec{0, recs[first].len, v[i].center, v[j].member});
                    }
                    j++;
                }
                const uint32_t count = static_cast<uint32_t>(std::min<size_t>(recs.size() - first, UINT32_MAX));
                for (size_t k = first; k < recs.size(); k++) recs[k].count = count;
                nSets++;
                nMembers += recs.size() - first - 1;
                i = j;
            }
            if (sets.add(recs.data(), recs.size(), err) == false) die(err);
        }
        std::vector<Edge>().swap(v);
        if (sets.finish(err) == false) die(err);
    }
    Debug(Debug::INFO) << "Set cover: " << nEdges << " edges, " << nSets << " sets of " << nMembers << " members ("
                       << sets.runCount() << " sorted runs on disk) " << timer.lap() << "\n";

    // 3. the lazy greedy cover
    std::vector<uint64_t> assigned((nSeq + 63) / 64, 0);
    auto isAssigned = [&](uint64_t id) { return (assigned[id >> 6] >> (id & 63)) & 1; };
    auto assign = [&](uint64_t id) { assigned[id >> 6] |= uint64_t(1) << (id & 63); };
    const int oShift = rangeShift(units.size() * sizeof(CluRec), nSeq, mem);
    RecordBuckets<CluRec> ob;
    if (ob.open(tmp + "/assigned", bucketCount(nSeq, oShift), 1, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false) die(err);
    Requeue queue;
    queue.open(tmp + "/queue", mem / 4);
    uint64_t taken = 0, putBack = 0, dropped = 0, covered = 0;
    std::vector<SetRec> set, keep;
    while (true) {
        const SetRec *a = sets.peek(), *q = queue.peek();
        if (a == nullptr && q == nullptr) break;
        set.clear();
        if (q == nullptr || (a != nullptr && SetOrder()(*a, *q))) {
            const SetRec first = *a;
            while (sets.peek() != nullptr && sameSet(*sets.peek(), first)) {
                set.push_back(*sets.peek());
                sets.pop();
            }
        } else {
            queue.take(set);
        }
        keep.clear();
        for (const SetRec &r : set) {
            if (isAssigned(r.member & ~TOP) == false) keep.push_back(r);
        }
        if (isAssigned(set[0].center) || keep.size() <= 1) {
            dropped++;
            continue;
        }
        if (keep.size() != set[0].count) {
            for (SetRec &r : keep) r.count = static_cast<uint32_t>(keep.size());
            queue.put(keep);
            putBack++;
            continue;
        }
        for (const SetRec &r : keep) {
            const uint64_t m = r.member & ~TOP;
            assign(m);
            ob.add(0, static_cast<size_t>(m >> oShift), CluRec{m, r.center | (r.member & TOP)});
        }
        taken++;
        covered += keep.size();
    }
    if (sets.failed()) die("cannot read the sorted sets under " + tmp);
    sets.removeRuns();
    ob.flush(0);
    if (ob.finish(err) == false) die(err);
    Debug(Debug::INFO) << "Set cover: " << taken << " sets taken (" << covered << " units), " << putBack
                       << " put back with fewer members (" << queue.spilled << " records queued on disk), " << dropped
                       << " dropped; " << (assigned.size() * 8 >> 20) << " MB of assigned bits " << timer.lap() << "\n";
    std::vector<uint64_t>().swap(assigned);

    // 4. one record per unit in member order: its set's representative, or itself
    CluWriter w;
    w.open(outFile);
    uint64_t stray = 0;
    {
        size_t u = 0;
        std::vector<CluRec> v;
        for (size_t b = 0; b < ob.buckets(); b++) {
            if (ob.load(b, v, err) == false) die(err);
            ob.remove(b);
            SORT_PARALLEL(v.begin(), v.end(), [](const CluRec &x, const CluRec &y) { return x.member < y.member; });
            const uint64_t hi = static_cast<uint64_t>(b + 1) << oShift;
            size_t i = 0;
            while (u < units.size() && units[u] < hi) {
                const uint64_t id = units[u++];
                while (i < v.size() && v[i].member < id) {
                    stray++;
                    i++;
                }
                if (i < v.size() && v[i].member == id) {
                    w.add(v[i++]);
                } else {
                    w.add(CluRec{id, id});
                }
            }
            stray += v.size() - i;
        }
    }
    w.close();
    if (stray > 0) die(edgeFile + ": " + std::to_string(stray) + " assigned sequences are not units of " + unitFile);
    removeTmp(tmp);
    Debug(Debug::INFO) << "Set cover: " << w.units << " units in " << w.clusters << " clusters to " << outFile << " "
                       << timer.lap() << "\n";
    return EXIT_SUCCESS;
}

int clumerge(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const std::string aFile = par.filenames[0], bFile = par.filenames[1], outFile = par.filenames[2];
    std::string err;
    Mapped<CluRec> a, b;
    if (a.open(aFile, err) == false || b.open(bFile, err) == false) die(err);
    checkSorted(a, aFile);
    checkSorted(b, bFile);
    const size_t mem = envBytes("RIBOSEEK_CLU_MEM", static_cast<size_t>(8) << 30);
    const std::string tmp = tmpDir(outFile);
    Timer timer;
    const uint64_t idLimit = a.size() > 0 ? a[a.size() - 1].member + 1 : 1;
    const int shift = rangeShift(a.size() * sizeof(CluRec), idLimit, mem);
    // the units of cluA by representative, joined to cluB's record of it (cluB in member order: one range per bucket)
    RecordBuckets<CluRec> byRep, out;
    if (byRep.open(tmp + "/byrep", bucketCount(idLimit, shift), par.threads, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false ||
        out.open(tmp + "/out", bucketCount(idLimit, shift), par.threads, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false) {
        die(err);
    }
#pragma omp parallel num_threads(par.threads)
    {
        const int t = threadNum();
#pragma omp for schedule(static)
        for (size_t i = 0; i < a.size(); i++) byRep.add(t, static_cast<size_t>((a[i].rep & ~TOP) >> shift), a[i]);
        byRep.flush(t);
    }
    if (byRep.finish(err) == false) die(err);
    uint64_t missing = 0;
    std::vector<CluRec> v;
    for (size_t k = 0; k < byRep.buckets(); k++) {
        if (byRep.load(k, v, err) == false) die(err);
        byRep.remove(k);
        SORT_PARALLEL(v.begin(), v.end(), [](const CluRec &x, const CluRec &y) { return (x.rep & ~TOP) < (y.rep & ~TOP); });
        const std::pair<size_t, size_t> r = memberRange(b, static_cast<uint64_t>(k) << shift, static_cast<uint64_t>(k + 1) << shift);
        size_t j = r.first;
        for (const CluRec &c : v) {
            const uint64_t rep = c.rep & ~TOP;
            while (j < r.second && b[j].member < rep) j++;
            if (j == r.second || b[j].member != rep) {
                missing++;
                continue;
            }
            out.add(0, static_cast<size_t>(c.member >> shift), CluRec{c.member, (b[j].rep & ~TOP) | ((c.rep ^ b[j].rep) & TOP)});
        }
    }
    out.flush(0);
    if (out.finish(err) == false) die(err);
    if (missing > 0) die(bFile + " has no record for " + std::to_string(missing) + " units' representatives in " + aFile);
    CluWriter w;
    w.open(outFile);
    for (size_t k = 0; k < out.buckets(); k++) {
        if (out.load(k, v, err) == false) die(err);
        out.remove(k);
        SORT_PARALLEL(v.begin(), v.end(), [](const CluRec &x, const CluRec &y) { return x.member < y.member; });
        for (const CluRec &c : v) w.add(c);
    }
    w.close();
    removeTmp(tmp);
    Debug(Debug::INFO) << "Cluster merge: " << w.units << " units in " << w.clusters << " clusters " << timer.lap() << "\n";
    return EXIT_SUCCESS;
}

int cluelements(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const std::string cluFile = par.filenames[0], edgeFile = par.filenames[1], outFile = par.filenames[2];
    std::string err;
    Mapped<CluRec> clu;
    if (clu.open(cluFile, err) == false) die(err);
    checkSorted(clu, cluFile);
    const size_t mem = envBytes("RIBOSEEK_CLU_MEM", static_cast<size_t>(8) << 30);
    const std::string tmp = tmpDir(outFile);
    Timer timer;
    const uint64_t idLimit = clu.size() > 0 ? clu[clu.size() - 1].member + 1 : 1;
    const uint64_t nEdges = recordsIn(edgeFile, sizeof(PairRec));
    const int shift = rangeShift(std::max<uint64_t>(clu.size() * sizeof(CluRec), nEdges * sizeof(PairRec)), idLimit, mem);
    // the members of multi-member clusters and the edges, both by representative (= the edge's target)
    RecordBuckets<CluRec> mb;
    RecordBuckets<PairRec> eb;
    if (mb.open(tmp + "/members", bucketCount(idLimit, shift), par.threads, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false ||
        eb.open(tmp + "/edges", bucketCount(idLimit, shift), par.threads, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false) {
        die(err);
    }
#pragma omp parallel num_threads(par.threads)
    {
        const int t = threadNum();
#pragma omp for schedule(static)
        for (size_t i = 0; i < clu.size(); i++) {
            if (clu[i].member != (clu[i].rep & ~TOP)) mb.add(t, static_cast<size_t>((clu[i].rep & ~TOP) >> shift), clu[i]);
        }
        mb.flush(t);
    }
    std::atomic<uint64_t> bad(0);
    forBlocks<PairRec>(edgeFile, par.threads, [&](int t, const PairRec &p) {
        if ((p.score != 1 && p.score != 2) || (p.member & ~TOP) >= idLimit) {
            bad++;
            return;
        }
        eb.add(t, static_cast<size_t>((p.member & ~TOP) >> shift), p);
    });
#pragma omp parallel num_threads(par.threads)
    eb.flush(threadNum());
    if (mb.finish(err) == false || eb.finish(err) == false) die(err);
    if (bad > 0) {
        die(edgeFile + ": " + std::to_string(bad.load()) + " edges not from pairdecide with RIBOSEEK_PAIR_LEVEL2=1 "
            "(score 1 / 2) or with a target outside " + cluFile);
    }
    FILE *out = openOut(outFile, "wb");
    uint64_t pairs = 0, edgesWith = 0;
    std::vector<CluRec> m;
    std::vector<PairRec> e, o;
    for (size_t k = 0; k < mb.buckets(); k++) {
        if (mb.load(k, m, err) == false || eb.load(k, e, err) == false) die(err);
        mb.remove(k);
        eb.remove(k);
        SORT_PARALLEL(m.begin(), m.end(), [](const CluRec &x, const CluRec &y) {
            if ((x.rep & ~TOP) != (y.rep & ~TOP)) return (x.rep & ~TOP) < (y.rep & ~TOP);
            return x.member < y.member;
        });
        SORT_PARALLEL(e.begin(), e.end(), [](const PairRec &x, const PairRec &y) {
            if ((x.member & ~TOP) != (y.member & ~TOP)) return (x.member & ~TOP) < (y.member & ~TOP);
            return x.center < y.center;
        });
        size_t j = 0;
        for (const PairRec &p : e) {
            const uint64_t target = p.member & ~TOP;
            while (j < m.size() && (m[j].rep & ~TOP) < target) j++;
            bool any = false;
            for (size_t x = j; x < m.size() && (m[x].rep & ~TOP) == target; x++) {
                o.push_back(PairRec{p.center, m[x].member | ((m[x].rep ^ p.member) & TOP), p.score == 1 ? p.diag : 0, 0});
                any = true;
            }
            edgesWith += any;
            if (o.size() >= (1 << 20)) {
                if (writeRecords(out, o.data(), o.size()) == false) die("cannot write " + outFile);
                pairs += o.size();
                o.clear();
            }
        }
    }
    if (writeRecords(out, o.data(), o.size()) == false || fclose(out) != 0) die("cannot write " + outFile);
    pairs += o.size();
    removeTmp(tmp);
    Debug(Debug::INFO) << "Cluster elements: " << nEdges << " edges, " << edgesWith << " to multi-member clusters, "
                       << pairs << " element pairs " << timer.lap() << "\n";
    return EXIT_SUCCESS;
}

int cluprune(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const std::string cluFile = par.filenames[0], edgeFile = par.filenames[1], failFile = par.filenames[2],
                      outFile = par.filenames[3];
    std::string err;
    Mapped<CluRec> clu;
    if (clu.open(cluFile, err) == false) die(err);
    checkSorted(clu, cluFile);
    const size_t mem = envBytes("RIBOSEEK_CLU_MEM", static_cast<size_t>(8) << 30);
    const std::string tmp = tmpDir(outFile);
    Timer timer;
    const uint64_t idLimit = clu.size() > 0 ? clu[clu.size() - 1].member + 1 : 1;
    const uint64_t nEdges = recordsIn(edgeFile, sizeof(PairRec)), nFails = recordsIn(failFile, sizeof(PairRec));
    const int shift = rangeShift(std::max(nEdges, nFails) * sizeof(PairRec), idLimit, mem);
    // the failing elements by element id, mapped to their representative (= the edge's target), then by center
    RecordBuckets<Edge> fe, fc;
    RecordBuckets<PairRec> eb;
    const size_t stage = std::min(mem / 8, static_cast<size_t>(1) << 30);
    if (fe.open(tmp + "/fails", bucketCount(idLimit, shift), par.threads, stage, err) == false ||
        fc.open(tmp + "/failc", bucketCount(idLimit, shift), par.threads, stage, err) == false ||
        eb.open(tmp + "/edges", bucketCount(idLimit, shift), par.threads, stage, err) == false) {
        die(err);
    }
    std::atomic<uint64_t> bad(0);
    forBlocks<PairRec>(failFile, par.threads, [&](int t, const PairRec &p) {
        if ((p.member & ~TOP) >= idLimit || p.center >= idLimit) {
            bad++;
            return;
        }
        fe.add(t, static_cast<size_t>((p.member & ~TOP) >> shift), Edge{p.center, p.member & ~TOP});
    });
#pragma omp parallel num_threads(par.threads)
    fe.flush(threadNum());
    forBlocks<PairRec>(edgeFile, par.threads, [&](int t, const PairRec &p) {
        if (p.center >= idLimit) {
            bad++;
            return;
        }
        eb.add(t, static_cast<size_t>(p.center >> shift), p);
    });
#pragma omp parallel num_threads(par.threads)
    eb.flush(threadNum());
    if (fe.finish(err) == false || eb.finish(err) == false) die(err);
    if (bad > 0) die(std::to_string(bad.load()) + " records with ids outside " + cluFile);
    std::vector<Edge> v;
    uint64_t unknown = 0;
    for (size_t k = 0; k < fe.buckets(); k++) {
        if (fe.load(k, v, err) == false) die(err);
        fe.remove(k);
        SORT_PARALLEL(v.begin(), v.end(), [](const Edge &x, const Edge &y) { return x.member < y.member; });
        const std::pair<size_t, size_t> r = memberRange(clu, static_cast<uint64_t>(k) << shift, static_cast<uint64_t>(k + 1) << shift);
        size_t j = r.first;
        for (const Edge &f : v) {
            while (j < r.second && clu[j].member < f.member) j++;
            if (j == r.second || clu[j].member != f.member) {
                unknown++;
                continue;
            }
            fc.add(0, static_cast<size_t>(f.center >> shift), Edge{f.center, clu[j].rep & ~TOP});
        }
    }
    fc.flush(0);
    if (fc.finish(err) == false) die(err);
    if (unknown > 0) die(failFile + ": " + std::to_string(unknown) + " elements not in " + cluFile);
    FILE *out = openOut(outFile, "wb");
    uint64_t kept = 0, removed = 0;
    std::vector<PairRec> e, o;
    for (size_t k = 0; k < eb.buckets(); k++) {
        if (eb.load(k, e, err) == false || fc.load(k, v, err) == false) die(err);
        eb.remove(k);
        fc.remove(k);
        SORT_PARALLEL(v.begin(), v.end(), [](const Edge &x, const Edge &y) {
            if (x.center != y.center) return x.center < y.center;
            return x.member < y.member;
        });
        SORT_PARALLEL(e.begin(), e.end(), [](const PairRec &x, const PairRec &y) {
            if (x.center != y.center) return x.center < y.center;
            return (x.member & ~TOP) < (y.member & ~TOP);
        });
        size_t j = 0;
        o.clear();
        for (const PairRec &p : e) {
            const uint64_t t = p.member & ~TOP;
            while (j < v.size() && (v[j].center < p.center || (v[j].center == p.center && v[j].member < t))) j++;
            if (j < v.size() && v[j].center == p.center && v[j].member == t) {
                removed++;
                continue;
            }
            o.push_back(p);
        }
        if (writeRecords(out, o.data(), o.size()) == false) die("cannot write " + outFile);
        kept += o.size();
    }
    if (fclose(out) != 0) die("cannot write " + outFile);
    removeTmp(tmp);
    Debug(Debug::INFO) << "Cluster prune: " << nFails << " failing elements, " << removed << " of " << nEdges
                       << " edges removed, " << kept << " kept " << timer.lap() << "\n";
    return EXIT_SUCCESS;
}

namespace {

// the store's names in id order
void storeNames(const SeqStore &st, std::vector<std::string> &names) {
    names.clear();
    names.reserve(st.size());
    for (size_t k = 0; k < st.shardCount(); k++) {
        std::ifstream in(st.shardNames(k));
        if (!in) die("cannot read " + st.shardNames(k));
        std::string line;
        while (std::getline(in, line)) names.push_back(line);
    }
    if (names.size() != st.size()) die("the store's names do not match its size");
}

}  // namespace

int storeunits(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    SeqStore st;
    std::string err;
    if (st.open(par.filenames[0], err) == false) die(err);
    std::vector<std::string> names;
    storeNames(st, names);
    std::unordered_map<std::string, uint64_t> idOf;
    idOf.reserve(names.size());
    for (uint64_t i = 0; i < names.size(); i++) idOf.emplace(names[i], i);
    std::vector<std::string>().swap(names);
    std::ifstream in(par.filenames[1]);
    if (!in) die("cannot read " + par.filenames[1]);
    std::vector<uint64_t> ids;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto it = idOf.find(line);
        if (it == idOf.end()) die(par.filenames[1] + ": " + line + " is not in the store");
        ids.push_back(it->second);
    }
    SORT_PARALLEL(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    FILE *out = openOut(par.filenames[2], "wb");
    if (writeRecords(out, ids.data(), ids.size()) == false || fclose(out) != 0) die("cannot write " + par.filenames[2]);
    Debug(Debug::INFO) << "Units: " << ids.size() << " of " << st.size() << " store sequences\n";
    return EXIT_SUCCESS;
}

int storetsv(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    SeqStore st;
    std::string err;
    if (st.open(par.filenames[0], err) == false) die(err);
    Mapped<CluRec> clu;
    if (clu.open(par.filenames[1], err) == false) die(err);
    std::vector<std::string> names;
    storeNames(st, names);
    std::vector<CluRec> v(clu.begin(), clu.end());
    for (const CluRec &c : v) {
        if (c.member >= names.size() || (c.rep & ~TOP) >= names.size()) die(par.filenames[1] + ": ids outside the store");
    }
    SORT_PARALLEL(v.begin(), v.end(), [](const CluRec &x, const CluRec &y) {
        if ((x.rep & ~TOP) != (y.rep & ~TOP)) return (x.rep & ~TOP) < (y.rep & ~TOP);
        const bool xr = x.member == (x.rep & ~TOP), yr = y.member == (y.rep & ~TOP);
        if (xr != yr) return xr;
        return x.member < y.member;
    });
    FILE *out = openOut(par.filenames[2], "w");
    std::string buf;
    for (const CluRec &c : v) {
        buf += names[c.rep & ~TOP];
        buf += '\t';
        buf += names[c.member];
        buf += (c.rep & TOP) ? "\t-\n" : "\t+\n";
        if (buf.size() >= (1 << 22)) {
            if (fwrite(buf.data(), 1, buf.size(), out) != buf.size()) die("cannot write " + par.filenames[2]);
            buf.clear();
        }
    }
    if (fwrite(buf.data(), 1, buf.size(), out) != buf.size() || fclose(out) != 0) die("cannot write " + par.filenames[2]);
    return EXIT_SUCCESS;
}
