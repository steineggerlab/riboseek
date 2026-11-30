// redkmermatcher: linclust k-mer matching on a reduced alphabet built from the nucleotides of a dinucleotide db, both
// strands at once.
//
// Input, either
//   a nucleotide db (riboseek createdb; one entry per sequence): the pairs are written for rnaalign, query db =
//     splitstrand --strand 2 of the input (key 2i forward, 2i + 1 reverse complement of the i-th entry by key),
//     target db = the input; same-strand members under the forward query, opposite-strand ones under the reverse one
//   a dinucleotide-encoded db (amino acid typed, e.g. igr_cluster.sh's subdb "+-") with both strands as entries
//     (lookup names ending in '+' / '-'): only the '+' entries are read (first nucleotide of each dinucleotide letter;
//     sentinels / X = unknown) and the pairs are written over the input keys for align / gpupairfilter on the input
// The nucleotides are turned into k-mers over a reduced alphabet (--kmer-alph):
//   n4   one letter per nucleotide (A C G U), k nucleotides per k-mer
//   d16  one letter per dinucleotide (the 16 letters of the dinucleotide alphabet), k + 1 nucleotides per k-mer
//   d12  d16 with CA=CG, GC=GU, AC=AU, CC=UC merged (MI-greedy reduction of dinuc.out), k + 1 nucleotides
//   d8   further merged to 8 classes, k + 1 nucleotides
// Every k-mer is compared with the k-mer of the reverse-complement strand over the same nucleotides and the smaller one
// is kept (canonical k-mer, MMseqs2's nucleotide linclust convention: forward k-mers carry bit 63, reverse ones do
// not). Words wider than 63 bits (d12 / d16 k > 17, d8 k > 21) are replaced by a 63-bit hash of the exact word, so k is
// not limited by the 64-bit k-mer index. Selection (kmer-per-seq + scale x length lowest-hash k-mers), grouping, center
// choice (longest, adjacency, count table) and the merge are those of kmermatcher (linclust 2): only the k-mer
// extraction is replaced, the rest calls the vendored MMseqs2 code.
//
// A nucleotide db whose dbtype carries DBTYPE_EXTENDED_DINUCLEOTIDE (riboseek linclust on nucleotides, converted to
// dinucleotides on the fly) gets the pairs for align2clust instead: keyed by the center's input key, members by their
// input key, an opposite-strand member with a negative score and the diagonal of the forward center against the
// member's reverse complement (DBTYPE_PREFILTER_REV_RES, MMseqs2's convention for reverse-strand prefilter hits).
//
// Each pair is written once (canonical strands). Dinucleotide input: keyed by the '+' entry of the center, a same-strand
// member as its '+' entry, an opposite-strand member as its '-' entry (diagonal moved to the '+' query / '-' target
// frame), a plain prefilter db over the input keys. Nucleotide input: keyed by the center's forward (same-strand
// members) or reverse (opposite-strand members) splitstrand query, targets are input keys.
#include "LocalParameters.h"
#include "Debug.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "FastSort.h"
#include "FileUtil.h"
#include "QueryMatcher.h"
#include "SequenceWeights.h"
#include "Timer.h"
#include "Util.h"
#include "kmermatcher.h"
#include "PackedNt.h"
#include "BlastNtDb.h"
#include "SeedDiagFilter.h"
#include "KmerGpu.h"
#include "RedKmers.h"
#include "CommandDeclarations.h"
#include "LocalCommandDeclarations.h"
#include "xxhash.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <fstream>
#include <memory>
#include <mutex>
#include <unistd.h>
#include <string>
#include <vector>

#ifdef OPENMP
#include <omp.h>
#endif

#ifndef SIZE_T_MAX
#define SIZE_T_MAX ((size_t) -1)
#endif

// vendored kmermatcher.cpp (explicitly instantiated there)
template <int TYPE, typename T, bool includeAdjacency, bool IncludeSeqLen>
size_t assignGroup(KmerPosition<T, includeAdjacency, IncludeSeqLen> *hashSeqPair, KmerPosition<T, false, IncludeSeqLen> *writeSeqPair,
                   bool includeOnlyExtendable, int covMode, float covThr,
                   SequenceWeights *sequenceWeights, float weightThr, int threads,
                   std::vector<size_t> &threadOffsets, BaseMatrix *subMat,
                   AssignGroupMask assignGroupMask, ComputationPhase phase, short *countTable);
template <typename T, bool includeAdjacency, bool IncludeSeqLen>
KmerPosition<T, includeAdjacency, IncludeSeqLen> *initKmerPositionMemory(size_t size);
uint64_t hashUInt64(uint64_t in, uint64_t seed);
void setLinearFilterDefault(Parameters *p);

namespace {

using namespace redkmers;

struct StrandInfo {
    std::vector<size_t> plusIds;           // reader ids of the '+' entries
    std::vector<unsigned int> partner;     // key -> key of the other strand (UINT_MAX: none)
    bool stranded = false;
    bool nucleotide = false;               // nucleotide input: output for splitstrand queries / rnaalign
    bool clusterPairs = false;             // nucleotide input flagged dinucleotide: center-keyed pairs for align2clust
    std::vector<unsigned int> rank;        // nucleotide input: key -> index by key (splitstrand query 2 x rank)
};

StrandInfo nucleotideStrands(DBReader<unsigned int> &seqDbr) {
    StrandInfo s;
    s.nucleotide = true;
    std::vector<unsigned int> keys(seqDbr.getSize());
    for (size_t id = 0; id < seqDbr.getSize(); id++) {
        keys[id] = seqDbr.getDbKey(id);
        s.plusIds.push_back(id);
    }
    std::sort(keys.begin(), keys.end());
    s.rank.assign(size_t(seqDbr.getLastKey()) + 1, UINT_MAX);
    for (size_t i = 0; i < keys.size(); i++) s.rank[keys[i]] = i;
    return s;
}

// '+' / '-' entries from the lookup (names ending in '+' / '-'); without strand suffixes every entry is '+'
StrandInfo readStrands(DBReader<unsigned int> &seqDbr, const std::string &lookupFile) {
    StrandInfo s;
    unsigned int lastKey = seqDbr.getLastKey();
    s.partner.assign(size_t(lastKey) + 1, UINT_MAX);
    std::vector<char> isPlus(size_t(lastKey) + 1, 1);
    struct NameKey { uint64_t h; unsigned int key; char strand; };
    std::vector<NameKey> names;
    if (FileUtil::fileExists(lookupFile.c_str())) {
        std::ifstream in(lookupFile);
        std::string line;
        while (std::getline(in, line)) {
            size_t t1 = line.find('\t');
            if (t1 == std::string::npos) continue;
            size_t t2 = line.find('\t', t1 + 1);
            std::string name = line.substr(t1 + 1, (t2 == std::string::npos ? line.size() : t2) - t1 - 1);
            unsigned int key = strtoul(line.c_str(), NULL, 10);
            if (name.empty() || key > lastKey) continue;
            char st = name.back();
            if (st != '+' && st != '-') continue;
            names.push_back({XXH64(name.data(), name.size() - 1, 0), key, st});
        }
    }
    if (names.empty() == false) {
        s.stranded = true;
        SORT_PARALLEL(names.begin(), names.end(), [](const NameKey &a, const NameKey &b) {
            return a.h < b.h || (a.h == b.h && a.strand < b.strand);
        });
        for (size_t i = 0; i < names.size(); i++) {
            isPlus[names[i].key] = (names[i].strand == '+');
            if (i + 1 < names.size() && names[i].h == names[i + 1].h && names[i].strand != names[i + 1].strand) {
                s.partner[names[i].key] = names[i + 1].key;
                s.partner[names[i + 1].key] = names[i].key;
            }
        }
    }
    for (size_t id = 0; id < seqDbr.getSize(); id++) {
        if (isPlus[seqDbr.getDbKey(id)]) s.plusIds.push_back(id);
    }
    return s;
}


// Hash-bucket files (RIBOSEEK_KMER_BUCKETS): one extraction pass writes every k-mer record to the bucket of its 16-bit
// hash (the value the k-mer splits are cut on, so all occurrences of a k-mer share it), on disk. A bucket file is a
// sequence of blocks [count n][n 16-bit hashes][n records]; records are staged per bucket (staging memory bounded in
// total, whatever the bucket count) so blocks stay large. A per-hash histogram comes with it. Any hash range is then
// loaded from the buckets that cover it (whole buckets straight into place, in parallel; a bucket cut by the range
// through a buffer, filtered on the hashes), so the work proceeds range by range with memory bounded by the range,
// whatever the db size, and the sequences are read once instead of once per memory split.
template <typename T, bool includeAdjacency>
class KmerBuckets {
public:
    typedef KmerPosition<T, includeAdjacency> Rec;

    ~KmerBuckets() { close(); }

    void open(const std::string &directory, int hashBits, int threads, size_t stagingBytes) {
        dir = directory;
        bits = hashBits;
        shift = 16 - bits;
        const size_t n = static_cast<size_t>(1) << bits;
        if (FileUtil::directoryExists(dir.c_str()) == false) FileUtil::makeDir(dir.c_str());
        files.assign(n, NULL);
        locks.reset(new std::mutex[n]);
        bucketRecs.assign(n, std::vector<Rec>());
        bucketHash.assign(n, std::vector<uint16_t>());
        perBucket = std::max<size_t>(4096, std::min<size_t>(1 << 20, stagingBytes / (n * (sizeof(Rec) + 2))));
        for (size_t b = 0; b < n; b++) {
            files[b] = FileUtil::openFileOrDie(name(b).c_str(), "wb", false);
        }
        stages.assign(threads, Stage());
        histogram.assign(65536, 0);
        bytes = 0;
    }

    size_t buckets() const { return files.size(); }
    int hashBits() const { return bits; }

    void add(int thread, const Rec &r, unsigned short hash) {
        Stage &st = stages[thread];
        st.recs.push_back(r);
        st.hash.push_back(hash);
        if (st.recs.size() >= STAGE) flush(thread);
    }

    // a thread's staged records, grouped by bucket (counting sort), appended to the buckets' staging; a full bucket
    // stage becomes a block on disk
    void flush(int thread) {
        Stage &st = stages[thread];
        const size_t n = st.recs.size();
        if (n == 0) return;
        const size_t nb = files.size();
        st.count.assign(nb + 1, 0);
        for (size_t i = 0; i < n; i++) st.count[(st.hash[i] >> shift) + 1]++;
        for (size_t b = 0; b < nb; b++) st.count[b + 1] += st.count[b];
        st.sorted.resize(n);
        st.sortedHash.resize(n);
        std::vector<size_t> pos(st.count.begin(), st.count.end() - 1);
        for (size_t i = 0; i < n; i++) {
            const size_t k = pos[st.hash[i] >> shift]++;
            st.sorted[k] = st.recs[i];
            st.sortedHash[k] = st.hash[i];
            st.hist[st.hash[i]]++;
        }
        for (size_t b = 0; b < nb; b++) {
            const size_t s0 = st.count[b], s1 = st.count[b + 1];
            if (s0 == s1) continue;
            std::lock_guard<std::mutex> lock(locks[b]);
            bucketRecs[b].insert(bucketRecs[b].end(), st.sorted.begin() + s0, st.sorted.begin() + s1);
            bucketHash[b].insert(bucketHash[b].end(), st.sortedHash.begin() + s0, st.sortedHash.begin() + s1);
            if (bucketRecs[b].size() >= perBucket) writeBlock(b);
        }
        st.recs.clear();
        st.hash.clear();
    }

    // after extraction (every thread flushed): the staged rest, the files closed, the histogram summed
    void finish() {
        for (size_t b = 0; b < files.size(); b++) {
            writeBlock(b);
            if (fclose(files[b]) != 0) {
                Debug(Debug::ERROR) << "Cannot close k-mer bucket " << name(b) << "\n";
                EXIT(EXIT_FAILURE);
            }
            files[b] = NULL;
            std::vector<Rec>().swap(bucketRecs[b]);
            std::vector<uint16_t>().swap(bucketHash[b]);
        }
        for (const Stage &st : stages) {
            for (size_t h = 0; h < 65536; h++) histogram[h] += st.hist[h];
        }
        stages.clear();
    }

    size_t countIn(size_t lo, size_t hi) const {
        size_t c = 0;
        for (size_t h = lo; h <= std::min(hi, static_cast<size_t>(USHRT_MAX)); h++) c += histogram[h];
        return c;
    }

    // ranges of whole buckets with up to cap records each; a bucket over cap alone is cut on its hashes
    std::vector<std::pair<size_t, size_t>> ranges(size_t cap) const {
        std::vector<std::pair<size_t, size_t>> out;
        const size_t nb = static_cast<size_t>(1) << bits;
        size_t start = 0, acc = 0;
        for (size_t b = 0; b < nb; b++) {
            const size_t lo = b << shift, hi = ((b + 1) << shift) - 1, c = countIn(lo, hi);
            if (c > cap) {
                if (acc > 0) out.emplace_back(start, lo - 1);
                size_t s0 = lo, a = 0;
                for (size_t h = lo; h <= hi; h++) {
                    if (a + histogram[h] > cap && a > 0) { out.emplace_back(s0, h - 1); s0 = h; a = 0; }
                    a += histogram[h];
                }
                out.emplace_back(s0, hi);
                start = hi + 1;
                acc = 0;
                continue;
            }
            if (acc + c > cap && acc > 0) {
                out.emplace_back(start, lo - 1);
                start = lo;
                acc = 0;
            }
            acc += c;
        }
        if (acc > 0 || out.empty()) out.emplace_back(start, nb << shift);
        return out;
    }

    // records with hash in [lo, hi] into out (capacity: the caller sized it from the histogram)
    size_t load(size_t lo, size_t hi, Rec *out, size_t capacity, int threads) {
        hi = std::min(hi, static_cast<size_t>(USHRT_MAX));   // the last range ends past the last hash value
        const size_t b0 = lo >> shift, b1 = hi >> shift;
        std::vector<size_t> off(b1 - b0 + 2, 0);
        for (size_t b = b0; b <= b1; b++) {
            off[b - b0 + 1] = off[b - b0] + countIn(std::max(lo, b << shift), std::min(hi, ((b + 1) << shift) - 1));
        }
        const size_t total = off.back();
        if (total > capacity) {
            Debug(Debug::ERROR) << "k-mer range " << lo << ".." << hi << " holds " << total << " records, room for " << capacity << "\n";
            EXIT(EXIT_FAILURE);
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t b = b0; b <= b1; b++) {
            const bool whole = lo <= (b << shift) && hi >= ((b + 1) << shift) - 1;
            FILE *f = FileUtil::openFileOrDie(name(b).c_str(), "rb", true);
            setvbuf(f, NULL, _IOFBF, 1 << 22);
            size_t w = off[b - b0];
            const size_t wEnd = off[b - b0 + 1];
            std::vector<uint16_t> hs;
            std::vector<Rec> tmp;
            uint32_t n;
            while (fread(&n, sizeof(n), 1, f) == 1) {
                hs.resize(n);
                bool ok = fread(hs.data(), sizeof(uint16_t), n, f) == n;
                if (whole) {
                    ok = ok && w + n <= wEnd && fread(out + w, sizeof(Rec), n, f) == n;
                    w += n;
                } else {
                    tmp.resize(n);
                    ok = ok && fread(tmp.data(), sizeof(Rec), n, f) == n;
                    for (uint32_t i = 0; ok && i < n; i++) {
                        if (hs[i] >= lo && hs[i] <= hi) out[w++] = tmp[i];
                    }
                }
                if (!ok) {
                    Debug(Debug::ERROR) << "Truncated k-mer bucket " << name(b) << "\n";
                    EXIT(EXIT_FAILURE);
                }
            }
            fclose(f);
            if (w != wEnd) {
                Debug(Debug::ERROR) << "k-mer bucket " << name(b) << ": " << (w - off[b - b0]) << " records read, "
                                    << (wEnd - off[b - b0]) << " expected\n";
                EXIT(EXIT_FAILURE);
            }
        }
        return total;
    }

    void close() {
        for (FILE *f : files) if (f != NULL) fclose(f);
        files.clear();
    }

    void remove() {
        close();
        for (size_t b = 0; b < (static_cast<size_t>(1) << bits); b++) FileUtil::remove(name(b).c_str());
        rmdir(dir.c_str());
    }

    std::vector<size_t> histogram;   // records per hash value
    size_t bytes = 0;

private:
    static const size_t STAGE = 1 << 20;
    struct Stage {
        std::vector<Rec> recs, sorted;
        std::vector<unsigned short> hash;
        std::vector<uint16_t> sortedHash;
        std::vector<size_t> count;
        std::vector<size_t> hist = std::vector<size_t>(65536, 0);
    };
    // one bucket's staged records as a block (caller holds the bucket's lock, or extraction is over)
    void writeBlock(size_t b) {
        const uint32_t n = static_cast<uint32_t>(bucketRecs[b].size());
        if (n == 0) return;
        if (fwrite(&n, sizeof(n), 1, files[b]) != 1 || fwrite(bucketHash[b].data(), sizeof(uint16_t), n, files[b]) != n ||
            fwrite(bucketRecs[b].data(), sizeof(Rec), n, files[b]) != n) {
            Debug(Debug::ERROR) << "Cannot write k-mer bucket " << name(b) << "\n";
            EXIT(EXIT_FAILURE);
        }
        __sync_fetch_and_add(&bytes, sizeof(n) + (sizeof(uint16_t) + sizeof(Rec)) * static_cast<size_t>(n));
        bucketRecs[b].clear();
        bucketHash[b].clear();
    }
    std::string name(size_t b) const { return dir + "/bucket_" + SSTR(b); }
    std::string dir;
    int bits = 0, shift = 16;
    size_t perBucket = 4096;
    std::vector<FILE *> files;
    std::unique_ptr<std::mutex[]> locks;
    std::vector<std::vector<Rec>> bucketRecs;
    std::vector<std::vector<uint16_t>> bucketHash;
    std::vector<Stage> stages;
};

// kmermatcher's fillKmerPositionArray (nucleotide branch) with the reduced canonical k-mers of the '+' entries; with
// buckets, every record goes to its hash bucket file instead of kmerArray
template <typename T, bool includeAdjacency>
std::pair<size_t, size_t> fillKmerPositionArray(KmerPosition<T, includeAdjacency> *kmerArray, size_t kmerArraySize,
                                                DBReader<unsigned int> &seqDbr, const StrandInfo &strands,
                                                Parameters &par, const Options &opt,
                                                size_t hashStartRange, size_t hashEndRange, size_t *hashDistribution,
                                                KmerBuckets<T, includeAdjacency> *buckets = NULL) {
    size_t offset = 0;
    const int k = par.kmerSize;
    const unsigned char xIndex = opt.alph.letters;
    const size_t nSeq = strands.plusIds.size();
    Debug::Progress progress(nSeq);
#pragma omp parallel num_threads(par.threads)
    {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
        const unsigned int BUFFER_SIZE = 1048576;
        size_t bufferPos = 0;
        KmerPosition<T, includeAdjacency> *threadKmerBuffer = new KmerPosition<T, includeAdjacency>[BUFFER_SIZE];
        Selector sel;
        std::vector<Selected> selected;
        unsigned char adj[6];

        auto flush = [&]() {
            size_t writeOffset = __sync_fetch_and_add(&offset, bufferPos);
            if (writeOffset + bufferPos < kmerArraySize) {
                if (kmerArray != NULL) {
                    memcpy(kmerArray + writeOffset, threadKmerBuffer, sizeof(KmerPosition<T, includeAdjacency>) * bufferPos);
                }
            } else {
                Debug(Debug::ERROR) << "Kmer array overflow. currKmerArrayOffset=" << writeOffset
                                    << ", kmerBufferPos=" << bufferPos << ", kmerArraySize=" << kmerArraySize << ".\n";
                EXIT(EXIT_FAILURE);
            }
            bufferPos = 0;
        };

#pragma omp for schedule(dynamic, 100)
        for (size_t i = 0; i < nSeq; i++) {
            progress.updateProgress();
            const size_t id = strands.plusIds[i];
            const unsigned int seqId = seqDbr.getDbKey(id);
            const size_t L = seqDbr.getSeqLen(id);
            sel.select(seqDbr.getData(id, thread_idx), L, opt, k, par.kmersPerSequence,
                       par.kmersPerSequenceScale.values.nucleotide(), par.hashShift, selected);
            for (size_t s = 0; s < selected.size(); s++) {
                const Selected &sp = selected[s];
                if (sp.hash < hashStartRange || sp.hash > hashEndRange) continue;
                if (hashDistribution != NULL) {
                    __sync_fetch_and_add(&hashDistribution[sp.hash], 1);
                    continue;
                }
                threadKmerBuffer[bufferPos].kmer = sp.kmer;
                threadKmerBuffer[bufferPos].id = seqId;
                threadKmerBuffer[bufferPos].pos = sp.pos;
                threadKmerBuffer[bufferPos].sl.setSeqLen(static_cast<T>(L));
                if (includeAdjacency) {
                    // the identity k-mer (s = 0) has no neighbours; a k-mer three letters on each side, on its strand
                    if (s == 0) {
                        for (size_t j = 0; j < 6; j++) threadKmerBuffer[bufferPos].setAdjacentSeq(j, xIndex);
                    } else {
                        sel.adjacent(sp, k, xIndex, adj);
                        for (size_t j = 0; j < 6; j++) threadKmerBuffer[bufferPos].setAdjacentSeq(j, adj[j]);
                    }
                }
                if (buckets != NULL) {
                    buckets->add(thread_idx, threadKmerBuffer[bufferPos], sp.hash);
                } else {
                    bufferPos++;
                    if (bufferPos >= BUFFER_SIZE) flush();
                }
            }
        }
        if (buckets != NULL) buckets->flush(thread_idx);
        if (bufferPos > 0) {
            size_t writeOffset = __sync_fetch_and_add(&offset, bufferPos);
            if (kmerArray != NULL) {
                memcpy(kmerArray + writeOffset, threadKmerBuffer, sizeof(KmerPosition<T, includeAdjacency>) * bufferPos);
            }
        }
        delete[] threadKmerBuffer;
    }
    return std::make_pair(offset, static_cast<size_t>(par.kmerSize));
}

// seed-diagonal filter (RIBOSEEK_KMER_TWOHIT=u<min>) on the binary pairs of each pairing mode, before they are written:
// the input packed once per call (or read from RIBOSEEK_KMER_BLASTDB), key -> packed id, and the CPU + GPU engine
struct SeedDiagContext {
    PackedNt packed;
    std::vector<uint32_t> idByKey;
    SeedDiagFilter filter;
    int minScore = 0;
};

// the input as a reader for PackedNt::build, decoded from a BLAST database (OID = key)
struct BlastDbAsReader {
    const BlastNtDb &blast;
    DBReader<unsigned int> &seqDbr;
    std::vector<std::string> buf;
    size_t getSize() const { return seqDbr.getSize(); }
    size_t getSeqLen(size_t id) const { return blast.length(seqDbr.getDbKey(id)); }
    const char *getData(size_t id, int thread) {
        const BlastNtDb::Seq s = blast.get(seqDbr.getDbKey(id));
        buf[thread].resize(s.len);
        BlastNtDb::decode(s, &buf[thread][0]);
        return buf[thread].data();
    }
};

// Keep the pairs of a rep-sorted pair array [0, n) whose best ungapped segment on their diagonal reaches the minimum
// score; returns the new count (the array is compacted, the entry after the last carries the end mark). One check per
// run of equal (rep, member, diagonal) entries (the writer merges such a run into one pair, reverse when most of its
// entries are), self entries always stay. A reverse pair's stored diagonal is reverse rep vs forward member; checked as
// forward rep vs reverse-complement member on (len rep - len member) - diagonal, as strandPairs writes it.
template <typename T>
size_t seedDiagonalFilter(KmerPosition<T, false> *a, size_t n, SeedDiagContext &sd, int threads) {
    while (n > 0 && a[n - 1].kmer == SIZE_T_MAX) n--;
    if (n == 0) return 0;
    auto sameRun = [&](size_t i, size_t j) {
        return BIT_CLEAR(a[i].kmer, 63) == BIT_CLEAR(a[j].kmer, 63) && a[i].id == a[j].id && a[i].pos == a[j].pos;
    };
    // chunks start on run starts
    std::vector<size_t> bound(threads + 1, n);
    bound[0] = 0;
    for (int t = 1; t < threads; t++) {
        size_t b = std::max(bound[t - 1], n * t / threads);
        while (b > 0 && b < n && sameRun(b - 1, b)) b++;
        bound[t] = b;
    }
    // runs of a chunk: [start, end), checked unless a self entry
    auto forRuns = [&](int t, auto f) {
        for (size_t s = bound[t]; s < bound[t + 1];) {
            size_t e = s + 1;
            size_t reverse = (BIT_CHECK(a[s].kmer, 63) == false);
            while (e < bound[t + 1] && sameRun(s, e)) { reverse += (BIT_CHECK(a[e].kmer, 63) == false); e++; }
            f(s, e, 2 * reverse > e - s);
            s = e;
        }
    };
    std::vector<size_t> nCheck(threads + 1, 0);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
    for (int t = 0; t < threads; t++) {
        size_t c = 0;
        forRuns(t, [&](size_t s, size_t, bool) { c += (BIT_CLEAR(a[s].kmer, 63) != a[s].id); });
        nCheck[t + 1] = c;
    }
    for (int t = 0; t < threads; t++) nCheck[t + 1] += nCheck[t];
    const size_t m = nCheck[threads];
    std::vector<uint32_t> center(m), member(m);
    std::vector<int16_t> diag(m);
    std::vector<uint8_t> pass(m);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
    for (int t = 0; t < threads; t++) {
        size_t k = nCheck[t];
        forRuns(t, [&](size_t s, size_t, bool rev) {
            const size_t rep = BIT_CLEAR(a[s].kmer, 63);
            if (rep == a[s].id) return;
            const uint32_t c = sd.idByKey[rep], mm = sd.idByKey[a[s].id];
            short d = static_cast<short>(a[s].pos);
            if (rev) {
                d = static_cast<short>(static_cast<int>(sd.packed.lengths()[c]) - static_cast<int>(sd.packed.lengths()[mm]) - d);
            }
            center[k] = c;
            member[k] = mm | (rev ? SeedDiagGpu::REVERSE : 0);
            diag[k] = d;
            k++;
        });
    }
    sd.filter.run(center.data(), member.data(), diag.data(), m, pass.data());
    // compact each chunk in place, then close the gaps between chunks
    std::vector<size_t> keptIn(threads, 0);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
    for (int t = 0; t < threads; t++) {
        size_t k = nCheck[t], w = bound[t];
        forRuns(t, [&](size_t s, size_t e, bool) {
            bool keep = true;
            if (BIT_CLEAR(a[s].kmer, 63) != a[s].id) keep = pass[k++] != 0;
            if (keep) {
                if (w != s) memmove(a + w, a + s, (e - s) * sizeof(KmerPosition<T, false>));
                w += e - s;
            }
        });
        keptIn[t] = w - bound[t];
    }
    size_t w = keptIn[0];
    for (int t = 1; t < threads; t++) {
        if (w != bound[t] && keptIn[t] > 0) memmove(a + w, a + bound[t], keptIn[t] * sizeof(KmerPosition<T, false>));
        w += keptIn[t];
    }
    a[w].kmer = SIZE_T_MAX;
    return w;
}

// kmermatcher.cpp's runIteration, nucleotide branch
template <typename T, bool includeAdjacency>
void runIteration(AssignGroupMask mask, int &iteration, size_t &writePos, size_t hashEndRange, const std::string &splitFile,
                  KmerPosition<T, includeAdjacency> *hashSeqPair, KmerPosition<T, false> *writeSeqPair,
                  size_t nSeqForThreads, Parameters &par, BaseMatrix *subMat, short *countTable,
                  std::vector<size_t> &threadOffsets, Timer &timer, SeedDiagContext *sd, bool assigned = false) {
    // assigned: writeSeqPair[0, writePos) already holds this mode's pairs sorted by center (the GPU's)
    if (assigned == false) {
        timer.reset();
        writePos = assignGroup<Parameters::DBTYPE_NUCLEOTIDES, T, includeAdjacency, false>(
            hashSeqPair, writeSeqPair, par.includeOnlyExtendable, par.covMode, par.covThr, NULL, par.weightThr,
            par.threads, threadOffsets, subMat, mask, ComputationPhase::Main, countTable);
        Debug(Debug::INFO) << "Time for assign: " << timer.lap() << "\n";
        Debug(Debug::INFO) << "Sort by rep. sequence ";
        timer.reset();
        if (par.needWriteBuffer) {
            SORT_PARALLEL(writeSeqPair, writeSeqPair + writePos, KmerPosition<T, false>::compareRepSequenceAndIdAndDiagReverse);
        } else {
            SORT_PARALLEL(hashSeqPair, hashSeqPair + writePos, KmerPosition<T, includeAdjacency>::compareRepSequenceAndIdAndDiagReverse);
        }
        Debug(Debug::INFO) << timer.lap() << "\n";
    }
    if (sd != NULL && par.needWriteBuffer) {
        // writeSeqPair is this mode's own output (hashSeqPair stays intact for the next mode), so it can shrink here
        timer.reset();
        const size_t before = sd->filter.pairs, keptBefore = sd->filter.kept;
        writePos = seedDiagonalFilter(writeSeqPair, writePos, *sd, par.threads);
        Debug(Debug::INFO) << "Seed-diagonal filter: " << (sd->filter.kept - keptBefore) << " of " << (sd->filter.pairs - before)
                           << " pairs kept " << timer.lap() << "\n";
    }
    if (hashEndRange != SIZE_T_MAX || par.needWriteBuffer) {
        std::vector<size_t> threadQueryOffsets(par.threads + 1);
        size_t qSplitSize = nSeqForThreads / par.threads;
        threadQueryOffsets[0] = 0;
        // split the written pairs on rep key = thread x (key range / threads); the rep keys carry the strand in bit
        // 63, so compare without it (kmermatcher's plain comparison can cut a rep's pairs across two threads)
#pragma omp parallel for schedule(dynamic, 1) num_threads(par.threads)
        for (int thread = 1; thread < par.threads; thread++) {
            size_t startqid = qSplitSize * thread;
            if (par.needWriteBuffer) {
                KmerPosition<T, false> *it = std::lower_bound(writeSeqPair, writeSeqPair + writePos, startqid,
                    [](const KmerPosition<T, false> &elem, size_t key) { return (elem.kmer & MASK63) < key; });
                threadQueryOffsets[thread] = it - writeSeqPair;
            } else {
                KmerPosition<T, includeAdjacency> *it = std::lower_bound(hashSeqPair, hashSeqPair + writePos, startqid,
                    [](const KmerPosition<T, includeAdjacency> &elem, size_t key) { return (elem.kmer & MASK63) < key; });
                threadQueryOffsets[thread] = it - hashSeqPair;
            }
        }
        threadQueryOffsets[par.threads] = writePos;
        timer.reset();
        if (par.needWriteBuffer) {
            writeKmersToDisk<Parameters::DBTYPE_NUCLEOTIDES, KmerEntryRev, T, false, false>(
                splitFile, writeSeqPair, writePos + 1, par.threads, &threadQueryOffsets, iteration);
        } else {
            writeKmersToDisk<Parameters::DBTYPE_NUCLEOTIDES, KmerEntryRev, T, includeAdjacency, false>(
                splitFile, hashSeqPair, writePos + 1, par.threads, &threadQueryOffsets, iteration);
        }
        Debug(Debug::INFO) << "Time for write: " << timer.lap() << "\n";
    }
    iteration++;
}

// kmermatcher.cpp's doComputation, nucleotide branch
// RIBOSEEK_KMER_GPU (bucketed mode): a range's sort, assignGroup modes and pair sorts on the GPU (KmerGpu); the host
// keeps the column arrays it uploads from and the pairs it gets back
struct KmerGpuContext {
    KmerGpu gpu;
    std::vector<uint64_t> kmer, adj, rep;
    std::vector<uint64_t> id, pid;
    std::vector<int32_t> pos, len, diag;
    std::vector<int16_t> count;
    std::vector<uint8_t> inc;
    double seconds = 0;
    size_t ranges = 0, fallbacks = 0;
};

template <typename T, bool includeAdjacency>
void processKmers(KmerPosition<T, includeAdjacency> *hashSeqPair, KmerPosition<T, false> *writeSeqPair, size_t elementsToSort,
                  size_t hashEndRange, const std::string &splitFile, AssignGroupMask assignGroupMask, ComputationPhase phase,
                  DBReader<unsigned int> &seqDbr, Parameters &par, BaseMatrix *subMat, short *countTable, SeedDiagContext *sd,
                  KmerGpuContext *kg = NULL);

// the GPU path of processKmers; false: the GPU failed (nothing written yet), the CPU takes the range
template <typename T, bool includeAdjacency>
bool processKmersGpu(KmerPosition<T, includeAdjacency> *hashSeqPair, KmerPosition<T, false> *writeSeqPair, size_t n,
                     size_t hashEndRange, const std::string &splitFile, AssignGroupMask assignGroupMask, ComputationPhase phase,
                     DBReader<unsigned int> &seqDbr, Parameters &par, BaseMatrix *subMat, short *countTable, SeedDiagContext *sd,
                     KmerGpuContext &kg) {
    Timer timer, rangeTimer;
    kg.kmer.resize(n); kg.id.resize(n); kg.pos.resize(n); kg.len.resize(n); kg.count.resize(n); kg.adj.resize(n);
    const T *seqLen = SeqLenData<T, false>::seqkey_to_len;
#pragma omp parallel for schedule(static) num_threads(par.threads)
    for (size_t i = 0; i < n; i++) {
        const KmerPosition<T, includeAdjacency> &h = hashSeqPair[i];
        kg.kmer[i] = h.kmer;
        kg.id[i] = h.id;
        kg.pos[i] = static_cast<int32_t>(h.pos);
        kg.len[i] = static_cast<int32_t>(seqLen[h.id]);
        kg.count[i] = countTable != NULL ? countTable[h.id] : 0;
        uint64_t a = 0;
        if (includeAdjacency) {
            KmerPosition<T, includeAdjacency> &hm = hashSeqPair[i];
            for (int j = 0; j < 6; j++) a |= static_cast<uint64_t>(hm.getAdjacentSeq(j)) << (8 * j);
        }
        kg.adj[i] = a;
    }
    std::string err;
    if (kg.gpu.load(kg.kmer.data(), kg.id.data(), kg.pos.data(), kg.len.data(), kg.count.data(), kg.adj.data(), n, err) == false) {
        Debug(Debug::WARNING) << "GPU k-mer range failed (" << err << "): the CPU takes it\n";
        return false;
    }
    Debug(Debug::INFO) << "GPU sort of " << n << " k-mers " << timer.lap() << "\n";
    size_t pairs = 0;
    if (phase == ComputationPhase::SetupCountTable) {
        kg.inc.resize(n);
        if (kg.gpu.assign(KmerGpu::LONGEST, true, pairs, kg.inc.data(), err) == false) {
            Debug(Debug::WARNING) << "GPU count table failed (" << err << "): the CPU takes the range\n";
            return false;
        }
#pragma omp parallel for schedule(static) num_threads(par.threads)
        for (size_t i = 0; i < n; i++) {
            if (kg.inc[i]) __sync_fetch_and_add(&countTable[kg.id[i]], static_cast<short>(1));
        }
        kg.seconds += rangeTimer.getTimediff();
        kg.ranges++;
        return true;
    }
    // the pairing modes, as doComputation runs them; each mode's pairs go through runIteration's filter and writer
    std::vector<std::pair<KmerGpu::Mode, AssignGroupMask>> modes;
    modes.emplace_back(KmerGpu::LONGEST, static_cast<AssignGroupMask>(AssignGroupFeature::Default));
    if (hasFeature(assignGroupMask, AssignGroupFeature::AdjacentSeq)) {
        for (int iter = 0; iter < par.adjIteration; iter++) modes.emplace_back(KmerGpu::ADJACENT, static_cast<AssignGroupMask>(AssignGroupFeature::AdjacentSeq));
    }
    if (hasFeature(assignGroupMask, AssignGroupFeature::CountTable)) {
        for (int iter = 0; iter < par.countTableIteration; iter++) modes.emplace_back(KmerGpu::COUNT_TABLE, static_cast<AssignGroupMask>(AssignGroupFeature::CountTable));
    }
    const size_t nSeqForThreads = seqDbr.getLastKey() + 1;
    std::vector<size_t> threadOffsets;
    int iteration = 0;
    size_t writePos = 0;
    for (const auto &md : modes) {
        timer.reset();
        if (kg.gpu.assign(md.first, false, pairs, NULL, err) == false) {
            // earlier modes are written already: no clean fallback for this range
            Debug(Debug::ERROR) << "GPU assignGroup failed (" << err << ")\n";
            EXIT(EXIT_FAILURE);
        }
        kg.rep.resize(pairs); kg.pid.resize(pairs); kg.diag.resize(pairs);
        if (kg.gpu.pairsToHost(kg.rep.data(), kg.pid.data(), kg.diag.data(), nullptr, err) == false) {
            Debug(Debug::ERROR) << "GPU pairs failed (" << err << ")\n";
            EXIT(EXIT_FAILURE);
        }
#pragma omp parallel for schedule(static) num_threads(par.threads)
        for (size_t i = 0; i < pairs; i++) {
            writeSeqPair[i].kmer = kg.rep[i];
            writeSeqPair[i].id = static_cast<DBKeyType>(kg.pid[i]);
            writeSeqPair[i].pos = static_cast<T>(kg.diag[i]);
        }
        writeSeqPair[pairs].kmer = SIZE_T_MAX;
        writePos = pairs;
        Debug(Debug::INFO) << "GPU assign + pair sort: " << pairs << " pairs " << timer.lap() << "\n";
        runIteration<T, includeAdjacency>(md.second, iteration, writePos, hashEndRange, splitFile, hashSeqPair, writeSeqPair,
                                          nSeqForThreads, par, subMat, countTable, threadOffsets, timer, sd, true);
    }
    std::string splitDone = splitFile + ".done";
    FILE *done = FileUtil::openFileOrDie(splitDone.c_str(), "w", false);
    if (fclose(done) != 0) {
        Debug(Debug::ERROR) << "Cannot close file " << splitDone << "\n";
        EXIT(EXIT_FAILURE);
    }
    kg.seconds += rangeTimer.getTimediff();
    kg.ranges++;
    return true;
}

template <typename T, bool includeAdjacency>
void doComputation(size_t totalKmers, size_t hashStartRange, size_t hashEndRange, const std::string &splitFile,
                   AssignGroupMask assignGroupMask, ComputationPhase phase, DBReader<unsigned int> &seqDbr,
                   const StrandInfo &strands, Parameters &par, const Options &opt, BaseMatrix *subMat, short *countTable,
                   SeedDiagContext *sd) {
    KmerPosition<T, includeAdjacency> *hashSeqPair = initKmerPositionMemory<T, includeAdjacency, false>(totalKmers);
    KmerPosition<T, false> *writeSeqPair = NULL;
    if (phase == ComputationPhase::Main && par.needWriteBuffer) {
        writeSeqPair = initKmerPositionMemory<T, false, false>(totalKmers);
    }
    std::pair<size_t, size_t> ret = fillKmerPositionArray<T, includeAdjacency>(
        hashSeqPair, totalKmers, seqDbr, strands, par, opt, hashStartRange, hashEndRange, NULL);
    processKmers<T, includeAdjacency>(hashSeqPair, writeSeqPair, ret.first, hashEndRange, splitFile, assignGroupMask, phase,
                                      seqDbr, par, subMat, countTable, sd);
    delete[] hashSeqPair;
    delete[] writeSeqPair;
}

// the k-mers of one hash range in hashSeqPair[0, elementsToSort): sort, then the count-table setup or the pairing
// modes (each writing its split files under splitFile); hashSeqPair is reordered, not freed
template <typename T, bool includeAdjacency>
void processKmers(KmerPosition<T, includeAdjacency> *hashSeqPair, KmerPosition<T, false> *writeSeqPair, size_t elementsToSort,
                  size_t hashEndRange, const std::string &splitFile, AssignGroupMask assignGroupMask, ComputationPhase phase,
                  DBReader<unsigned int> &seqDbr, Parameters &par, BaseMatrix *subMat, short *countTable, SeedDiagContext *sd,
                  KmerGpuContext *kg) {
    if (kg != NULL && elementsToSort > 0 && (phase == ComputationPhase::SetupCountTable || writeSeqPair != NULL)) {
        if (processKmersGpu<T, includeAdjacency>(hashSeqPair, writeSeqPair, elementsToSort, hashEndRange, splitFile,
                                                 assignGroupMask, phase, seqDbr, par, subMat, countTable, sd, *kg)) {
            return;
        }
        kg->fallbacks++;
    }
    Debug(Debug::INFO) << "\nSort kmer ";
    Timer timer;
    SORT_PARALLEL(hashSeqPair, hashSeqPair + elementsToSort, KmerPosition<T, includeAdjacency>::compareRepSequenceAndIdAndPosReverse);
    Debug(Debug::INFO) << timer.lap() << "\n";

    std::vector<size_t> threadOffsets;
    size_t splitSize = elementsToSort / par.threads;
    threadOffsets.push_back(0);
    for (int thread = 1; thread < par.threads; thread++) {
        if (!par.useParallelism) {
            threadOffsets.push_back(elementsToSort);
            continue;
        }
        size_t prevHash = hashSeqPair[thread * splitSize].kmer;
        if (prevHash == SIZE_T_MAX) {
            for (int i = thread; i < par.threads; i++) threadOffsets.push_back(elementsToSort);
            break;
        }
        prevHash = BIT_SET(prevHash, 63);
        bool wasSet = false;
        for (size_t pos = thread * splitSize; pos < elementsToSort; pos++) {
            size_t currKmer = BIT_SET(hashSeqPair[pos].kmer, 63);
            if (prevHash != currKmer) {
                wasSet = true;
                threadOffsets.push_back(pos);
                break;
            }
        }
        if (wasSet == false) {
            for (int i = thread; i < par.threads; i++) threadOffsets.push_back(elementsToSort);
            break;
        }
    }
    threadOffsets.push_back(elementsToSort);

    if (phase == ComputationPhase::SetupCountTable) {
        assignGroup<Parameters::DBTYPE_NUCLEOTIDES, T, includeAdjacency, false>(
            hashSeqPair, NULL, par.includeOnlyExtendable, par.covMode, par.covThr, NULL, par.weightThr,
            par.threads, threadOffsets, subMat, AssignGroupFeature::Default, ComputationPhase::SetupCountTable, countTable);
        return;
    }
    const size_t nSeqForThreads = seqDbr.getLastKey() + 1;
    int iteration = 0;
    size_t writePos = 0;
    runIteration<T, includeAdjacency>(AssignGroupFeature::Default, iteration, writePos, hashEndRange, splitFile,
                                      hashSeqPair, writeSeqPair, nSeqForThreads, par, subMat, countTable, threadOffsets, timer, sd);
    if (hasFeature(assignGroupMask, AssignGroupFeature::AdjacentSeq)) {
        for (int iter = 0; iter < par.adjIteration; iter++) {
            runIteration<T, includeAdjacency>(AssignGroupFeature::AdjacentSeq, iteration, writePos, hashEndRange, splitFile,
                                              hashSeqPair, writeSeqPair, nSeqForThreads, par, subMat, countTable, threadOffsets, timer, sd);
        }
    }
    if (hasFeature(assignGroupMask, AssignGroupFeature::CountTable)) {
        for (int iter = 0; iter < par.countTableIteration; iter++) {
            runIteration<T, includeAdjacency>(AssignGroupFeature::CountTable, iteration, writePos, hashEndRange, splitFile,
                                              hashSeqPair, writeSeqPair, nSeqForThreads, par, subMat, countTable, threadOffsets, timer, sd);
        }
    }
    std::string splitDone = splitFile + ".done";
    FILE *done = FileUtil::openFileOrDie(splitDone.c_str(), "w", false);
    if (fclose(done) != 0) {
        Debug(Debug::ERROR) << "Cannot close file " << splitDone << "\n";
        EXIT(EXIT_FAILURE);
    }
}

// The pairs of every range in bucketed mode, as runs in one file per center-key slice (the slices writeKmersToDisk
// cuts by thread): after a range, its per-mode, per-thread files are appended to the slice files and removed, so the
// file count stays at the thread count however many ranges there are; mergeKmerRunsAndOutput merges the runs.
struct PairRuns {
    std::string prefix;
    std::vector<FILE *> slice;
    std::vector<std::vector<std::pair<size_t, size_t>>> runs;   // per slice: (byte offset, bytes)
    std::vector<size_t> size;

    void open(const std::string &p, int threads) {
        prefix = p;
        slice.assign(threads, NULL);
        runs.assign(threads, std::vector<std::pair<size_t, size_t>>());
        size.assign(threads, 0);
        for (int t = 0; t < threads; t++) slice[t] = FileUtil::openFileOrDie(name(t).c_str(), "wb", false);
    }
    std::string name(int t) const { return prefix + "_slice_" + SSTR(t); }

    // splitFile's files of modes 0 .. maxIter - 1, into the slices (in parallel over slices)
    void append(const std::string &splitFile, int maxIter, int threads) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int t = 0; t < static_cast<int>(slice.size()); t++) {
            std::vector<char> buf(1 << 22);
            for (int iter = 0; iter < maxIter; iter++) {
                const std::string f = splitFile + "_iter_" + std::to_string(iter) + "_thread_" + std::to_string(t);
                if (FileUtil::fileExists(f.c_str()) == false) continue;
                FILE *in = FileUtil::openFileOrDie(f.c_str(), "rb", true);
                size_t bytes = 0, r;
                while ((r = fread(buf.data(), 1, buf.size(), in)) > 0) {
                    if (fwrite(buf.data(), 1, r, slice[t]) != r) {
                        Debug(Debug::ERROR) << "Cannot write " << name(t) << "\n";
                        EXIT(EXIT_FAILURE);
                    }
                    bytes += r;
                }
                fclose(in);
                FileUtil::remove(f.c_str());
                if (bytes > 0) runs[t].emplace_back(size[t], bytes);
                size[t] += bytes;
            }
        }
        for (int iter = 0; iter < maxIter; iter++) {
            const std::string d = splitFile + "_iter_" + std::to_string(iter) + ".done";
            if (FileUtil::fileExists(d.c_str())) FileUtil::remove(d.c_str());
        }
        const std::string d = splitFile + ".done";
        if (FileUtil::fileExists(d.c_str())) FileUtil::remove(d.c_str());
    }

    void close() {
        for (FILE *f : slice) {
            if (f != NULL && fclose(f) != 0) {
                Debug(Debug::ERROR) << "Cannot close a pair slice of " << prefix << "\n";
                EXIT(EXIT_FAILURE);
            }
        }
        slice.assign(slice.size(), static_cast<FILE *>(NULL));
    }

    void remove() {
        for (size_t t = 0; t < slice.size(); t++) FileUtil::remove(name(static_cast<int>(t)).c_str());
    }
};

// kmermatcher.cpp's queueNextEntryStreaming (nucleotide branch)
static bool queueNextRunEntry(KmerPositionQueue &queue, int run, size_t &offsetPos, const KmerEntryRev *entries,
                              size_t entrySize, DBKeyType &repSeqId) {
    while (offsetPos < entrySize) {
        if (entries[offsetPos].seqId == DB_KEY_INVALID) {
            repSeqId = DB_KEY_INVALID;
            offsetPos++;
            continue;
        }
        if (repSeqId == DB_KEY_INVALID) {
            repSeqId = entries[offsetPos].seqId;
            offsetPos++;
            continue;
        }
        KmerEntryRev e = entries[offsetPos];
        queue.push(FileKmerPosition(repSeqId, e.seqId, e.diagonal, e.score, e.getRev(), run));
        offsetPos++;
        return true;
    }
    return false;
}

// kmermatcher.cpp's mergeKmerFilesAndOutput over the runs of each slice (the slice file mapped once): the same
// per-center records (best diagonal, summed score, strand of the best diagonal) into dbw
void mergeKmerRunsAndOutput(DBWriter &dbw, PairRuns &pr, std::vector<char> &repSequence, int numThreads) {
    Debug(Debug::INFO) << "Merge runs ... ";
#pragma omp parallel for schedule(dynamic, 1) num_threads(numThreads)
    for (int threadIdx = 0; threadIdx < static_cast<int>(pr.slice.size()); threadIdx++) {
        const std::vector<std::pair<size_t, size_t>> &rs = pr.runs[threadIdx];
        if (rs.empty()) continue;
        FILE *f = FileUtil::openFileOrDie(pr.name(threadIdx).c_str(), "r", true);
        size_t dataSize = 0;
        char *base = static_cast<char *>(FileUtil::mmapFile(f, &dataSize));
        const int runCnt = static_cast<int>(rs.size());
        std::vector<const KmerEntryRev *> entries(runCnt);
        std::vector<size_t> entrySizes(runCnt), offsetPos(runCnt, 0);
        std::vector<DBKeyType> repSeqIds(runCnt, DB_KEY_INVALID);
        for (int r = 0; r < runCnt; r++) {
            entries[r] = reinterpret_cast<const KmerEntryRev *>(base + rs[r].first);
            entrySizes[r] = rs[r].second / sizeof(KmerEntryRev);
        }
        KmerPositionQueue queue;
        for (int r = 0; r < runCnt; r++) queueNextRunEntry(queue, r, offsetPos[r], entries[r], entrySizes[r], repSeqIds[r]);
        std::string out;
        out.reserve(100000000);
        char buffer[1024];
        const bool hasRepSeq = (repSequence.size() > 0);
        DBKeyType currRepSeq = DB_KEY_INVALID, prevHitId = DB_KEY_INVALID;
        short prevDiagonal = 0, bestDiagonal = 0;
        int diagonalScore = 0, bestDiagonalCnt = 0, bestRevertMask = 0, topScore = 0;
        bool hasHit = false;
        auto flushHit = [&]() {
            if (hasHit == false) return;
            if (diagonalScore >= bestDiagonalCnt) {
                bestDiagonalCnt = diagonalScore;
                bestDiagonal = prevDiagonal;
            }
            hit_t h;
            h.seqId = prevHitId;
            h.prefScore = bestRevertMask ? -topScore : topScore;
            h.diagonal = bestDiagonal;
            out.append(buffer, QueryMatcher::prefilterHitToBuffer(buffer, h));
            prevHitId = DB_KEY_INVALID;
            prevDiagonal = 0;
            diagonalScore = 0;
            bestDiagonalCnt = 0;
            bestRevertMask = 0;
            bestDiagonal = 0;
            topScore = 0;
            hasHit = false;
        };
        auto flushRepSeq = [&]() {
            if (currRepSeq == DB_KEY_INVALID) return;
            flushHit();
            dbw.writeData(out.c_str(), out.length(), currRepSeq, threadIdx);
            if (hasRepSeq) repSequence[currRepSeq] = true;
            out.clear();
        };
        while (queue.empty() == false) {
            FileKmerPosition res = queue.top();
            queue.pop();
            if (currRepSeq != res.repSeq) {
                flushRepSeq();
                currRepSeq = res.repSeq;
                if (hasRepSeq) {
                    hit_t h;
                    h.seqId = currRepSeq;
                    h.prefScore = 0;
                    h.diagonal = 0;
                    out.append(buffer, QueryMatcher::prefilterHitToBuffer(buffer, h));
                }
            }
            if (currRepSeq != res.id) {
                if (hasHit == false || prevHitId != res.id) {
                    flushHit();
                    hasHit = true;
                    prevHitId = res.id;
                    prevDiagonal = res.pos;
                    diagonalScore = 0;
                } else if (prevDiagonal != res.pos) {
                    if (diagonalScore >= bestDiagonalCnt) {
                        bestDiagonalCnt = diagonalScore;
                        bestDiagonal = prevDiagonal;
                    }
                    prevDiagonal = res.pos;
                    diagonalScore = 0;
                }
                diagonalScore += res.score;
                if (diagonalScore >= bestDiagonalCnt) {
                    bestDiagonalCnt = diagonalScore;
                    bestDiagonal = res.pos;
                    bestRevertMask = res.reverse;
                }
                topScore += res.score;
            }
            queueNextRunEntry(queue, res.file, offsetPos[res.file], entries[res.file], entrySizes[res.file], repSeqIds[res.file]);
        }
        flushRepSeq();
        if (dataSize > 0) munmap(base, dataSize);
        fclose(f);
    }
}

// hash ranges [first, second] over a per-hash histogram, as hashRangesFor cuts them: a range closes before the hash
// that would take it to perSplit records; with a total (count table), the ranges end before the hash at which the
// running count reaches it
static std::vector<std::pair<size_t, size_t>> rangesFromHistogram(const std::vector<size_t> &hashDist, size_t perSplit,
                                                                   size_t countTableTotal, bool countTable) {
    std::vector<std::pair<size_t, size_t>> hashRanges;
    size_t currBucketSize = 0, currBucketStart = 0, totalBucketSize = 0;
    for (size_t i = 0; i < (USHRT_MAX + 1); i++) {
        if (countTable && totalBucketSize + hashDist[i] >= countTableTotal) {
            hashRanges.emplace_back(currBucketStart, i - 1);
            return hashRanges;
        }
        if (currBucketSize + hashDist[i] >= perSplit) {
            hashRanges.emplace_back(currBucketStart, i - 1);
            currBucketSize = 0;
            currBucketStart = i;
        }
        currBucketSize += hashDist[i];
        totalBucketSize += hashDist[i];
    }
    if (countTable == false) hashRanges.emplace_back(currBucketStart, (USHRT_MAX + 1));
    return hashRanges;
}

// hash-range splits (kmermatcher.cpp's setupKmerSplits / setupCountTable over the '+' entries)
template <typename T, bool includeAdjacency>
std::vector<std::pair<size_t, size_t>> hashRangesFor(DBReader<unsigned int> &seqDbr, const StrandInfo &strands,
                                                     Parameters &par, const Options &opt, size_t perSplit,
                                                     size_t countTableTotal, bool countTable) {
    std::vector<std::pair<size_t, size_t>> hashRanges;
    size_t *hashDist = new size_t[USHRT_MAX + 1];
    memset(hashDist, 0, sizeof(size_t) * (USHRT_MAX + 1));
    fillKmerPositionArray<T, includeAdjacency>(NULL, SIZE_T_MAX, seqDbr, strands, par, opt, 0, SIZE_T_MAX, hashDist);
    size_t maxBucketSize = 0;
    for (size_t i = 0; i < (USHRT_MAX + 1); i++) maxBucketSize = std::max(maxBucketSize, hashDist[i]);
    if (maxBucketSize > perSplit) {
        Debug(Debug::ERROR) << "Not enough memory to run redkmermatcher. Minimum is at least "
                            << maxBucketSize * sizeof(KmerPosition<T, includeAdjacency>) << " bytes\n";
        EXIT(EXIT_FAILURE);
    }
    size_t currBucketSize = 0, currBucketStart = 0, totalBucketSize = 0;
    for (size_t i = 0; i < (USHRT_MAX + 1); i++) {
        if (countTable && totalBucketSize + hashDist[i] >= countTableTotal) {
            hashRanges.emplace_back(currBucketStart, i - 1);
            delete[] hashDist;
            return hashRanges;
        }
        if (currBucketSize + hashDist[i] >= perSplit) {
            hashRanges.emplace_back(currBucketStart, i - 1);
            currBucketSize = 0;
            currBucketStart = i;
        }
        currBucketSize += hashDist[i];
        totalBucketSize += hashDist[i];
    }
    if (countTable == false) hashRanges.emplace_back(currBucketStart, (USHRT_MAX + 1));
    delete[] hashDist;
    return hashRanges;
}

// RIBOSEEK_KMER_TWOHIT=<w>:<min>[:<band>] (center-keyed pairs for align2clust only): keep a pair only when the
// diagonals d - band .. d + band (default 8) of the center against the member (its reverse complement for a negative
// score) hold maximal exact runs of >= w nt adding up to >= min nt. A chance collision of one k-mer is a single run of
// about k nt (no second hit nearby), a homolog has several runs or a long one; the seed run itself counts.
// RIBOSEEK_KMER_TWOHIT=u<min>: keep a pair when the best ungapped segment of the seed diagonal (match +1, mismatch -1)
// scores >= min (a lone k-mer scores k).
// RIBOSEEK_KMER_BLASTDB=<path>: the seed-diagonal filter reads the sequences from this BLAST nucleotide database
// (makeblastdb, OID = key of the input db) instead of packing the input db; every key's length must match its OID's.
struct TwoHit {
    int w = 0, min = 0, band = 8;
    bool ungapped = false;
    bool on() const { return min > 0; }
};

TwoHit twoHitFromEnv() {
    TwoHit t;
    const char *e = getenv("RIBOSEEK_KMER_TWOHIT");
    if (e == NULL || *e == '\0') return t;
    if (*e == 'u') {
        t.ungapped = true;
        t.band = 0;
        if (sscanf(e + 1, "%d", &t.min) != 1 || t.min < 1) {
            Debug(Debug::ERROR) << "RIBOSEEK_KMER_TWOHIT=u<min> needs a positive score\n";
            EXIT(EXIT_FAILURE);
        }
        return t;
    }
    if (sscanf(e, "%d:%d:%d", &t.w, &t.min, &t.band) < 2 || t.w < 1 || t.min < 1 || t.band < 0) {
        Debug(Debug::ERROR) << "RIBOSEEK_KMER_TWOHIT must be <w>:<min>[:<band>]\n";
        EXIT(EXIT_FAILURE);
    }
    return t;
}

// upper-case ACGT, anything else N (never matches)
void twoHitSeq(const char *data, size_t len, bool revComp, std::string &out) {
    out.resize(len);
    for (size_t i = 0; i < len; i++) {
        char c = static_cast<char>(toupper(static_cast<unsigned char>(data[i])));
        if (c == 'U') c = 'T';
        if (c != 'A' && c != 'C' && c != 'G' && c != 'T') c = 'N';
        if (revComp) c = (c == 'A') ? 'T' : (c == 'C') ? 'G' : (c == 'G') ? 'C' : (c == 'T') ? 'A' : 'N';
        out[revComp ? len - 1 - i : i] = c;
    }
}

// sum of the exact runs >= w on the band around diag (center[i] == member[i - diag]), stops once >= min
bool twoHitPass(const std::string &a, const std::string &b, int diag, const TwoHit &t) {
    const int la = static_cast<int>(a.size()), lb = static_cast<int>(b.size());
    if (t.ungapped) {
        const int i0 = std::max(0, diag), i1 = std::min(la, lb + diag);
        int cur = 0;
        for (int i = i0; i < i1; i++) {
            cur += (a[i] == b[i - diag] && a[i] != 'N') ? 1 : -1;
            if (cur < 0) cur = 0;
            if (cur >= t.min) return true;
        }
        return false;
    }
    int sum = 0;
    for (int o = 0; o <= 2 * t.band; o++) {
        const int d = diag + ((o & 1) ? -(o + 1) / 2 : o / 2);  // diag, diag - 1, diag + 1, ...
        const int i0 = std::max(0, d), i1 = std::min(la, lb + d);
        int cur = 0;
        for (int i = i0; i < i1; i++) {
            if (a[i] == b[i - d] && a[i] != 'N') {
                cur++;
            } else {
                if (cur >= t.w) sum += cur;
                cur = 0;
            }
        }
        if (cur >= t.w) sum += cur;
        if (sum >= t.min) return true;
    }
    return false;
}

// center-keyed pairs with a reverse flag (negative score) -> plain prefilter pairs (see the header for the two layouts)
void strandPairs(const std::string &tmpDb, DBReader<unsigned int> &seqDbr, const StrandInfo &strands, Parameters &par) {
    std::string tmpIndex = tmpDb + ".index";
    DBReader<unsigned int> pref(tmpDb.c_str(), tmpIndex.c_str(), par.threads, DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA);
    pref.open(DBReader<unsigned int>::LINEAR_ACCCESS);
    DBWriter dbw(par.db2.c_str(), par.db2Index.c_str(), par.threads, par.compressed,
                 strands.clusterPairs ? Parameters::DBTYPE_PREFILTER_REV_RES : Parameters::DBTYPE_PREFILTER_RES);
    dbw.open();
    std::vector<int> lenByKey(size_t(seqDbr.getLastKey()) + 1, 0);
    std::vector<size_t> idByKey(size_t(seqDbr.getLastKey()) + 1, SIZE_T_MAX);
    for (size_t id = 0; id < seqDbr.getSize(); id++) {
        lenByKey[seqDbr.getDbKey(id)] = seqDbr.getSeqLen(id);
        idByKey[seqDbr.getDbKey(id)] = id;
    }
    size_t dropped = 0;
    // the seed-diagonal variant (u<min>) runs earlier, on the binary pairs (seedDiagonalFilter)
    TwoHit twoHit = strands.clusterPairs ? twoHitFromEnv() : TwoHit();
    if (twoHit.ungapped) twoHit = TwoHit();
    size_t twoHitIn = 0, twoHitOut = 0;
    // RIBOSEEK_KMER_PAIRONCE=1 (both-strand dinucleotide db): each unit pair once.  The k-mer groups list most pairs
    // under both units (A+ -> B+ with B+ -> A+, A+ -> B- with B+ -> A-: the same pair mirrored); the copy under the higher
    // unit number is dropped when the one under the lower is there, units numbered by the db's .lookup names
    // ('<prefix><number><strand>'), self pairs kept -- the lines igrtool pairdedup keeps.  The canonical pairs
    // (lower unit, higher unit, relative strand) of the forward copies are collected per hash bucket of the lower unit,
    // buckets sized to RIBOSEEK_KMER_PAIRONCE_MEM GB (16), and each reverse copy found among them is marked.
    std::vector<uint64_t> dropLine;
    std::vector<size_t> lineStart;
    size_t pairOnceDropped = 0;
    const char *onceEnv = getenv("RIBOSEEK_KMER_PAIRONCE");
    // RIBOSEEK_KMER_PAIRONCE=2: check mode -- every pair written, the ones mode 1 drops listed in <out>.paironce_dropped
    // ('query key <tab> the written line'), to compare with igrtool pairdedup on the same output
    const int onceMode = (onceEnv != NULL && (*onceEnv == '1' || *onceEnv == '2')) ? *onceEnv - '0' : 0;
    const bool pairOnce = onceMode > 0 && strands.clusterPairs == false && strands.nucleotide == false;
    std::vector<std::string> onceDroppedText(pairOnce && onceMode == 2 ? par.threads : 0);
    if (pairOnce) {
        Timer onceTimer;
        std::vector<uint32_t> unitOfKey(size_t(seqDbr.getLastKey()) + 1, UINT32_MAX);
        {
            const std::string lookupFile = par.db1 + ".lookup";
            FILE *lf = fopen(lookupFile.c_str(), "r");
            if (lf == NULL) {
                Debug(Debug::ERROR) << "RIBOSEEK_KMER_PAIRONCE: cannot open " << lookupFile << "\n";
                EXIT(EXIT_FAILURE);
            }
            char *line = NULL;
            size_t cap = 0;
            ssize_t n;
            while ((n = getline(&line, &cap, lf)) > 0) {
                char *tab = strchr(line, '\t');
                if (tab == NULL) continue;
                const unsigned long key = strtoul(line, NULL, 10);
                char *name = tab + 1, *e = strchr(name, '\t');
                if (e == NULL) e = name + strlen(name);
                while (e > name && (e[-1] == '\n' || e[-1] == '\r')) e--;
                if (e - name < 2 || (e[-1] != '+' && e[-1] != '-')) {
                    Debug(Debug::ERROR) << "RIBOSEEK_KMER_PAIRONCE: lookup name without strand: " << std::string(name, e) << "\n";
                    EXIT(EXIT_FAILURE);
                }
                char *d = e - 1;
                while (d > name && d[-1] >= '0' && d[-1] <= '9') d--;
                if (d == e - 1) {
                    Debug(Debug::ERROR) << "RIBOSEEK_KMER_PAIRONCE: lookup name without a number: " << std::string(name, e) << "\n";
                    EXIT(EXIT_FAILURE);
                }
                const unsigned long u = strtoul(d, NULL, 10);
                if (u >= (1UL << 31)) {
                    Debug(Debug::ERROR) << "RIBOSEEK_KMER_PAIRONCE: unit number >= 2^31: " << std::string(name, e) << "\n";
                    EXIT(EXIT_FAILURE);
                }
                if (key < unitOfKey.size()) unitOfKey[key] = static_cast<uint32_t>(u);
            }
            free(line);
            fclose(lf);
        }
        const size_t nEnt = pref.getSize();
        lineStart.assign(nEnt + 1, 0);
        size_t nLines = 0;
        for (size_t i = 0; i < nEnt; i++) nLines += pref.getEntryLen(i) / 12;  // estimate (>= 12 bytes per line) for B
        const char *memEnv = getenv("RIBOSEEK_KMER_PAIRONCE_MEM");
        const double memGb = (memEnv != NULL && *memEnv != '\0') ? atof(memEnv) : 16.0;
        const size_t B = std::max<size_t>(1, static_cast<size_t>(double(nLines) / 2 * 8 * 1.5 / (memGb * 1e9)) + 1);
        uint32_t maxUnit = 0;
        for (uint32_t u : unitOfKey) if (u != UINT32_MAX) maxUnit = std::max(maxUnit, u);
        // per bucket: the forward pairs of each lower unit lo are F[first[lo], first[lo] + count[lo])
        std::vector<uint64_t> first(size_t(maxUnit) + 1, 0);
        std::vector<uint32_t> count(size_t(maxUnit) + 1, 0);
        auto bucketOf = [B](uint64_t lo) { return size_t(((lo + 1) * 0x9E3779B97F4A7C15ULL) >> 33) % B; };
        auto unitOf = [&](unsigned int key) -> uint64_t {
            if (key >= unitOfKey.size() || unitOfKey[key] == UINT32_MAX) {
                Debug(Debug::ERROR) << "RIBOSEEK_KMER_PAIRONCE: key " << key << " not in the lookup\n";
                EXIT(EXIT_FAILURE);
            }
            return unitOfKey[key];
        };
        for (size_t b = 0; b < B; b++) {
            std::vector<std::vector<uint64_t>> part(par.threads);
#pragma omp parallel for schedule(dynamic, 1000) num_threads(par.threads)
            for (size_t i = 0; i < nEnt; i++) {
                unsigned int thread_idx = 0;
#ifdef OPENMP
                thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
                const unsigned int qKey = pref.getDbKey(i);
                const uint64_t uq = unitOf(qKey);
                char *data = pref.getData(i, thread_idx);
                size_t n = 0;
                while (*data != '\0') {
                    hit_t h = QueryMatcher::parsePrefilterHit(data);
                    data = Util::skipLine(data);
                    n++;
                    const uint64_t ut = unitOf(h.seqId);
                    // a reverse copy with no '-' entry for the member is not written (below), so it does not count
                    if (h.prefScore < 0 && strands.partner[h.seqId] == UINT_MAX) continue;
                    if (uq < ut && bucketOf(uq) == b) part[thread_idx].push_back((uq << 32) | (ut << 1) | (h.prefScore < 0 ? 1 : 0));
                }
                if (b == 0) lineStart[i + 1] = n;
            }
            if (b == 0) {
                for (size_t i = 0; i < nEnt; i++) lineStart[i + 1] += lineStart[i];
                dropLine.assign((lineStart[nEnt] + 63) / 64, 0);
            }
            std::vector<uint64_t> F;
            {
                size_t n = 0;
                for (auto &v : part) n += v.size();
                F.reserve(n);
                for (auto &v : part) { F.insert(F.end(), v.begin(), v.end()); std::vector<uint64_t>().swap(v); }
            }
            SORT_PARALLEL(F.begin(), F.end());
            F.erase(std::unique(F.begin(), F.end()), F.end());
            std::fill(count.begin(), count.end(), 0);
            for (size_t j = 0; j < F.size(); j++) {
                const uint64_t lo = F[j] >> 32;
                if (count[lo]++ == 0) first[lo] = j;
            }
#pragma omp parallel for schedule(dynamic, 1000) num_threads(par.threads) reduction(+:pairOnceDropped)
            for (size_t i = 0; i < nEnt; i++) {
                unsigned int thread_idx = 0;
#ifdef OPENMP
                thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
                const unsigned int qKey = pref.getDbKey(i);
                const uint64_t uq = unitOf(qKey);
                char *data = pref.getData(i, thread_idx);
                size_t line = lineStart[i];
                while (*data != '\0') {
                    hit_t h = QueryMatcher::parsePrefilterHit(data);
                    data = Util::skipLine(data);
                    const uint64_t ut = unitOf(h.seqId);
                    if (uq > ut && bucketOf(ut) == b && count[ut] > 0 &&
                        std::binary_search(F.begin() + first[ut], F.begin() + first[ut] + count[ut],
                                           (ut << 32) | (uq << 1) | (h.prefScore < 0 ? 1 : 0))) {
                        __atomic_fetch_or(&dropLine[line >> 6], uint64_t(1) << (line & 63), __ATOMIC_RELAXED);
                        pairOnceDropped++;
                    }
                    line++;
                }
            }
        }
        Debug(Debug::INFO) << "Pair once: " << pairOnceDropped << " mirrored copies of " << lineStart[nEnt] << " pairs marked ("
                           << B << " bucket" << (B > 1 ? "s" : "") << ") " << onceTimer.lap() << "\n";
    }
    Debug::Progress progress(pref.getSize());
#pragma omp parallel num_threads(par.threads) reduction(+:dropped, twoHitIn, twoHitOut)
    {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
        std::string out;
        char buffer[100];
        std::string centerSeq, memberSeq;
#pragma omp for schedule(dynamic, 1000)
        for (size_t i = 0; i < pref.getSize(); i++) {
            progress.updateProgress();
            const unsigned int qKey = pref.getDbKey(i);
            const int qLen = lenByKey[qKey];
            char *data = pref.getData(i, thread_idx);
            out.clear();
            if (strands.clusterPairs) {
                // center key, member keys; reverse: the stored diagonal is reverse center vs forward member, written
                // as forward center vs reverse-complement member, the score stays negative
                if (twoHit.on()) {
                    const size_t cId = idByKey[qKey];
                    twoHitSeq(seqDbr.getData(cId, thread_idx), seqDbr.getSeqLen(cId), false, centerSeq);
                }
                while (*data != '\0') {
                    hit_t h = QueryMatcher::parsePrefilterHit(data);
                    data = Util::skipLine(data);
                    if (h.prefScore < 0) {
                        if (h.seqId == qKey) continue;
                        const int diag = (qLen - lenByKey[h.seqId]) - static_cast<short>(h.diagonal);
                        h.diagonal = static_cast<unsigned short>(static_cast<short>(diag));
                    }
                    if (twoHit.on() && h.seqId != qKey) {
                        twoHitIn++;
                        const size_t mId = idByKey[h.seqId];
                        twoHitSeq(seqDbr.getData(mId, thread_idx), seqDbr.getSeqLen(mId), h.prefScore < 0, memberSeq);
                        if (twoHitPass(centerSeq, memberSeq, static_cast<short>(h.diagonal), twoHit) == false) continue;
                        twoHitOut++;
                    }
                    size_t len = QueryMatcher::prefilterHitToBuffer(buffer, h);
                    out.append(buffer, len);
                }
                dbw.writeData(out.c_str(), out.size(), qKey, thread_idx);
                continue;
            }
            if (strands.nucleotide) {
                // forward query 2r: same-strand members; reverse query 2r + 1: opposite-strand members (the stored
                // diagonal already is reverse query vs forward target; rnaalign takes the strand from the query key)
                std::string outRev;
                while (*data != '\0') {
                    hit_t h = QueryMatcher::parsePrefilterHit(data);
                    data = Util::skipLine(data);
                    bool rev = h.prefScore < 0;
                    if (rev && h.seqId == qKey) continue;
                    h.prefScore = std::abs(h.prefScore);
                    size_t len = QueryMatcher::prefilterHitToBuffer(buffer, h);
                    (rev ? outRev : out).append(buffer, len);
                }
                const unsigned int r = strands.rank[qKey];
                if (out.empty() == false) dbw.writeData(out.c_str(), out.size(), 2 * r, thread_idx);
                if (outRev.empty() == false) dbw.writeData(outRev.c_str(), outRev.size(), 2 * r + 1, thread_idx);
                continue;
            }
            size_t line = pairOnce ? lineStart[i] : 0;
            while (*data != '\0') {
                hit_t h = QueryMatcher::parsePrefilterHit(data);
                data = Util::skipLine(data);
                bool onceDrop = false;
                if (pairOnce) {
                    const size_t l = line++;
                    onceDrop = dropLine[l >> 6] >> (l & 63) & 1;
                    if (onceDrop && onceMode == 1) continue;
                }
                if (h.prefScore < 0) {
                    // reverse: the stored diagonal is query '-' vs target '+'; write query '+' vs target '-'
                    const unsigned int tMinus = strands.partner[h.seqId];
                    if (tMinus == UINT_MAX) { dropped++; continue; }
                    // an inverted repeat inside one entry pairs it with its own reverse complement
                    if (h.seqId == qKey) continue;
                    const int tLen = lenByKey[h.seqId];
                    const int diag = (qLen - tLen) - static_cast<short>(h.diagonal);
                    h.seqId = tMinus;
                    h.prefScore = -h.prefScore;
                    h.diagonal = static_cast<unsigned short>(static_cast<short>(diag));
                }
                size_t len = QueryMatcher::prefilterHitToBuffer(buffer, h);
                out.append(buffer, len);
                if (onceDrop) {
                    std::string &d = onceDroppedText[thread_idx];
                    d += SSTR(qKey); d += '\t'; d.append(buffer, len);
                }
            }
            dbw.writeData(out.c_str(), out.size(), qKey, thread_idx);
        }
    }
    dbw.close();
    if (pairOnce && onceMode == 2) {
        const std::string fn = par.db2 + ".paironce_dropped";
        FILE *f = fopen(fn.c_str(), "w");
        if (f == NULL) { Debug(Debug::ERROR) << "cannot write " << fn << "\n"; EXIT(EXIT_FAILURE); }
        for (const std::string &d : onceDroppedText) fwrite(d.data(), 1, d.size(), f);
        fclose(f);
    }
    pref.close();
    if (dropped > 0) {
        Debug(Debug::WARNING) << dropped << " opposite-strand pairs dropped: no '-' entry for the member\n";
    }
    if (twoHit.on()) {
        Debug(Debug::INFO) << "Two-hit filter (runs >= " << twoHit.w << " nt adding up to >= " << twoHit.min
                           << " nt, band " << twoHit.band << "): " << twoHitOut << " of " << twoHitIn << " pairs kept\n";
    }
}

template <typename T, bool includeAdjacency>
int redKmerMatcherInner(Parameters &par, DBReader<unsigned int> &seqDbr, const StrandInfo &strands, const Options &opt) {
    const size_t dbKeySize = seqDbr.getLastKey() + 1;
    ClassMatrix subMat(opt.alph.letters);
    size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);

    // k-mers kept per '+' entry (computeKmerCount)
    const float scale = par.kmersPerSequenceScale.values.nucleotide();
    size_t totalKmers = 0;
    for (size_t id : strands.plusIds) {
        int seqLen = static_cast<int>(seqDbr.getSeqLen(id));
        int kmerAdjustedSeqLen = std::max(1, seqLen - static_cast<int>(par.kmerSize) + 2);
        totalKmers += std::min(kmerAdjustedSeqLen, static_cast<int>(par.kmersPerSequence + (scale * seqLen)));
    }
    const size_t perKmer = sizeof(KmerPosition<T, includeAdjacency>) + (par.needWriteBuffer ? sizeof(KmerPosition<T, false>) : 0);
    size_t totalSizeNeeded = totalKmers * perKmer;
    size_t splits = static_cast<size_t>(std::ceil(static_cast<float>(totalSizeNeeded) / memoryLimit));
    size_t totalKmersPerSplit = std::max(static_cast<size_t>(1024 + 1), static_cast<size_t>(std::min(totalSizeNeeded, memoryLimit) / perKmer) + 1);
    Debug(Debug::INFO) << strands.plusIds.size() << " '+' entries, " << totalKmers << " k-mers\n";

    T *seqkey_to_len = new (std::nothrow) T[dbKeySize + 1];
    Util::checkAllocation(seqkey_to_len, "Can not allocate seqkey_to_len memory");
    memset(seqkey_to_len, 0, sizeof(T) * (dbKeySize + 1));
    for (size_t id = 0; id < seqDbr.getSize(); id++) {
        seqkey_to_len[seqDbr.getDbKey(id)] = static_cast<T>(seqDbr.getSeqLen(id));
    }
    SeqLenData<T, false>::seqkey_to_len = seqkey_to_len;

    // RIBOSEEK_KMER_BUCKETS=<dir> (1: next to the output): one extraction pass to hash-bucket files on disk (KmerBuckets),
    // then the count table and the pairing modes range by range from them, each range at most a memory split; the
    // bucket count (RIBOSEEK_KMER_BUCKET_BITS: 0..16) keeps the expected bucket at half a split
    const char *bucketEnv = getenv("RIBOSEEK_KMER_BUCKETS");
    const bool bucketed = bucketEnv != NULL && *bucketEnv != '\0' && strcmp(bucketEnv, "0") != 0;
    std::unique_ptr<KmerBuckets<T, includeAdjacency>> buckets;
    // RIBOSEEK_KMER_GPU=0 keeps the ranges on the CPU; otherwise, in bucketed mode with a GPU, every range is sorted and
    // assigned there (RIBOSEEK_GPU_MEM: device budget, default 8 GB), and ranges are cut to its capacity too
    std::unique_ptr<KmerGpuContext> kmerGpu;
    if (bucketed) {
        const char *gpuEnv = getenv("RIBOSEEK_KMER_GPU");
        std::string why;
        if (gpuEnv != NULL && *gpuEnv == '0') {
            why = "RIBOSEEK_KMER_GPU=0";
        } else if (KmerGpu::available() == false) {
            why = "no GPU";
        } else {
            kmerGpu.reset(new KmerGpuContext);
            KmerGpu::Params kp;
            kp.covThr = par.covThr;
            kp.covMode = par.covMode;
            kp.includeOnlyExtendable = par.includeOnlyExtendable;
            kp.includeAdjacency = includeAdjacency;
            kp.alphabet = subMat.alphabetSize;
            std::vector<short> sub(static_cast<size_t>(subMat.alphabetSize) * subMat.alphabetSize);
            for (int x = 0; x < subMat.alphabetSize; x++) {
                for (int y = 0; y < subMat.alphabetSize; y++) sub[x * subMat.alphabetSize + y] = subMat.subMatrix[x][y];
            }
            kp.subMatrix = sub.data();
            size_t budget = static_cast<size_t>(8) << 30;
            const char *memEnv = getenv("RIBOSEEK_GPU_MEM");
            if (memEnv != NULL && *memEnv != '\0') {
                char *end = NULL;
                double v = strtod(memEnv, &end);
                if (end != NULL && (*end == 'G' || *end == 'g')) v *= 1024.0 * 1024 * 1024;
                if (end != NULL && (*end == 'M' || *end == 'm')) v *= 1024.0 * 1024;
                if (v > 0) budget = static_cast<size_t>(v);
            }
            if (includeAdjacency && opt.alph.letters >= subMat.alphabetSize) {
                why = "adjacency letters beyond the matrix";
                kmerGpu.reset();
            } else if (kmerGpu->gpu.init(kp, budget, why) == false) {
                kmerGpu.reset();
            } else {
                totalKmersPerSplit = std::min(totalKmersPerSplit, kmerGpu->gpu.capacity());
                Debug(Debug::INFO) << "K-mer ranges on the GPU: up to " << kmerGpu->gpu.capacity() << " k-mers each\n";
            }
        }
        if (kmerGpu == nullptr) Debug(Debug::INFO) << "K-mer ranges on the CPU (" << why << ")\n";
        // RIBOSEEK_KMER_RANGE=<records>: cap the ranges (tests; the GPU and CPU paths cut the same ranges with it)
        const char *rangeEnv = getenv("RIBOSEEK_KMER_RANGE");
        if (rangeEnv != NULL && *rangeEnv != '\0') totalKmersPerSplit = std::min(totalKmersPerSplit, static_cast<size_t>(strtoull(rangeEnv, NULL, 10)));
    }
    if (bucketed) {
        // buckets of about an eighth of a range (whole buckets make a range, read in parallel); staging for the
        // buckets' blocks: an eighth of the memory limit, up to 2 GB
        Timer bucketTimer;
        const std::string dir = (strcmp(bucketEnv, "1") == 0) ? par.db2 + "_kmerbuckets"
                                : std::string(bucketEnv) + "/" + FileUtil::baseName(par.db2) + "_kmerbuckets";
        int bits = 0;
        while (bits < 16 && (totalKmers >> bits) > std::max<size_t>(1, totalKmersPerSplit / 8)) bits++;
        const char *bitsEnv = getenv("RIBOSEEK_KMER_BUCKET_BITS");
        if (bitsEnv != NULL && *bitsEnv != '\0') bits = std::max(0, std::min(16, atoi(bitsEnv)));
        buckets.reset(new KmerBuckets<T, includeAdjacency>);
        buckets->open(dir, bits, par.threads, std::min<size_t>(static_cast<size_t>(2) << 30, memoryLimit / 8));
        fillKmerPositionArray<T, includeAdjacency>(NULL, SIZE_T_MAX, seqDbr, strands, par, opt, 0, SIZE_T_MAX, NULL, buckets.get());
        buckets->finish();
        size_t records = 0;
        for (size_t c : buckets->histogram) records += c;
        Debug(Debug::INFO) << "K-mer buckets: " << records << " records, " << (buckets->bytes >> 20) << " MB in "
                           << buckets->buckets() << " files under " << dir << " " << bucketTimer.lap() << "\n";
    }
    auto rangeSize = [&](const std::pair<size_t, size_t> &r) { return buckets->countIn(r.first, r.second); };

    std::vector<short> countTable;
    if (par.includeCountTable && bucketed) {
        countTable.assign(dbKeySize, 0);
        const size_t countTableTotalKmers = static_cast<size_t>(totalKmers * par.countTableScale);
        std::vector<std::pair<size_t, size_t>> ranges = rangesFromHistogram(buckets->histogram, totalKmersPerSplit,
                                                                            countTableTotalKmers, true);
        size_t cap = 1;
        for (const auto &r : ranges) cap = std::max(cap, rangeSize(r) + 1);
        KmerPosition<T, includeAdjacency> *arr = initKmerPositionMemory<T, includeAdjacency, false>(cap);
        Debug(Debug::INFO) << "Initiating count table from the buckets, " << ranges.size() << " ranges\n";
        for (const auto &r : ranges) {
            const size_t n = buckets->load(r.first, r.second, arr, cap - 1, par.threads);
            arr[n].kmer = SIZE_T_MAX;
            processKmers<T, includeAdjacency>(arr, NULL, n, r.second, "COUNT_TABLE", AssignGroupFeature::Default,
                                              ComputationPhase::SetupCountTable, seqDbr, par, &subMat, countTable.data(), NULL,
                                              kmerGpu.get());
        }
        delete[] arr;
    } else if (par.includeCountTable) {
        countTable.assign(dbKeySize, 0);
        size_t countTableTotalKmers = static_cast<size_t>(totalKmers * par.countTableScale);
        size_t countTableTotalSizeNeeded = sizeof(KmerPosition<T, false>) * countTableTotalKmers * 2;
        size_t availableMemory = memoryLimit - countTable.size() * sizeof(short);
        size_t countTableKmersPerSplit = std::max(static_cast<size_t>(1024 + 1),
            static_cast<size_t>(std::min(countTableTotalSizeNeeded, availableMemory) / (sizeof(KmerPosition<T, false>) * 2)) + 1);
        Debug(Debug::INFO) << "Initiating count table\n";
        std::vector<std::pair<size_t, size_t>> ranges = hashRangesFor<T, false>(
            seqDbr, strands, par, opt, countTableKmersPerSplit, countTableTotalKmers, true);
        for (size_t split = 0; split < ranges.size(); split++) {
            Debug(Debug::INFO) << "Fill count table for " << (split + 1) << " split\n";
            doComputation<T, false>(countTableKmersPerSplit, ranges[split].first, ranges[split].second, "COUNT_TABLE",
                                    AssignGroupFeature::Default, ComputationPhase::SetupCountTable,
                                    seqDbr, strands, par, opt, &subMat, countTable.data(), NULL);
        }
    }
    std::unique_ptr<SeedDiagContext> seedDiag;
    const TwoHit twoHit = strands.clusterPairs ? twoHitFromEnv() : TwoHit();
    if (twoHit.on() && twoHit.ungapped) {
        Timer packTimer;
        seedDiag.reset(new SeedDiagContext);
        // the 2-bit copy in a mapped scratch file next to the output (bounded by the page cache, not by the db size) in
        // bucketed mode or with RIBOSEEK_PACKED_ON_DISK=1; on the heap otherwise
        const char *diskEnv = getenv("RIBOSEEK_PACKED_ON_DISK");
        const bool packedOnDisk = bucketed ? !(diskEnv != NULL && *diskEnv == '0') : (diskEnv != NULL && *diskEnv == '1');
        const std::string packedPath = packedOnDisk ? par.db2 + "_packed.tmp" : std::string();
        std::string packErr;
        seedDiag->minScore = twoHit.min;
        const char *blastPath = getenv("RIBOSEEK_KMER_BLASTDB");
        if (blastPath != NULL && *blastPath != '\0') {
            BlastNtDb blast;
            std::string err;
            if (blast.open(blastPath, err) == false) {
                Debug(Debug::ERROR) << "RIBOSEEK_KMER_BLASTDB: " << err << "\n";
                EXIT(EXIT_FAILURE);
            }
            size_t wrong = 0;
#pragma omp parallel for schedule(static) num_threads(par.threads) reduction(+:wrong)
            for (size_t id = 0; id < seqDbr.getSize(); id++) {
                const size_t key = seqDbr.getDbKey(id);
                if (key >= blast.size() || blast.length(key) != seqDbr.getSeqLen(id)) wrong++;
            }
            if (wrong > 0) {
                Debug(Debug::ERROR) << "RIBOSEEK_KMER_BLASTDB " << blastPath << ": " << wrong << " of " << seqDbr.getSize()
                                    << " keys have no OID of the same length\n";
                EXIT(EXIT_FAILURE);
            }
            BlastDbAsReader reader{blast, seqDbr, std::vector<std::string>(par.threads)};
            if (seedDiag->packed.build(reader, par.threads, packedPath, packErr) == false) {
                Debug(Debug::ERROR) << "Seed-diagonal filter: " << packErr << "\n";
                EXIT(EXIT_FAILURE);
            }
            Debug(Debug::INFO) << "Seed-diagonal filter: sequences from BLAST database " << blastPath << "\n";
        } else if (seedDiag->packed.build(seqDbr, par.threads, packedPath, packErr) == false) {
            Debug(Debug::ERROR) << "Seed-diagonal filter: " << packErr << "\n";
            EXIT(EXIT_FAILURE);
        }
        seedDiag->idByKey.assign(dbKeySize, UINT32_MAX);
        for (size_t id = 0; id < seqDbr.getSize(); id++) seedDiag->idByKey[seqDbr.getDbKey(id)] = static_cast<uint32_t>(id);
        Debug(Debug::INFO) << "Seed-diagonal filter (ungapped +1/-1 score >= " << twoHit.min << "): packed "
                           << seqDbr.getSize() << " sequences into " << (seedDiag->packed.bytes() >> 20) << " MB "
                           << (seedDiag->packed.mapped() ? "(mapped scratch file) " : "")
                           << packTimer.lap() << "; " << seedDiag->filter.init(seedDiag->packed, par.threads, twoHit.min) << "\n";
    }
    AssignGroupMask assignGroupMask = AssignGroupFeature::Default;
    if (par.includeAdjacency) assignGroupMask |= AssignGroupFeature::AdjacentSeq;
    if (par.includeCountTable) assignGroupMask |= AssignGroupFeature::CountTable;

    std::vector<std::pair<size_t, size_t>> hashRanges;
    if (bucketed) {
        hashRanges = buckets->ranges(totalKmersPerSplit);
        Debug(Debug::INFO) << "Process the buckets in " << hashRanges.size() << " ranges\n";
    } else if (splits > 1) {
        Debug(Debug::INFO) << "Not enough memory to process at once need to split\n";
        hashRanges = hashRangesFor<T, includeAdjacency>(seqDbr, strands, par, opt, totalKmersPerSplit, 0, false);
        Debug(Debug::INFO) << "Process file into " << hashRanges.size() << " parts\n";
    } else {
        hashRanges.emplace_back(0, SIZE_T_MAX);
    }
    // the pairs go to a '+'-keyed temporary db first (strandPairs writes the result)
    const std::string tmpDb = par.db2 + "_strand";
    std::vector<std::string> splitFiles;
    PairRuns pairRuns;
    if (bucketed) {
        size_t cap = 1;
        for (const auto &r : hashRanges) cap = std::max(cap, rangeSize(r) + 1);
        KmerPosition<T, includeAdjacency> *hashSeqPair = initKmerPositionMemory<T, includeAdjacency, false>(cap);
        KmerPosition<T, false> *writeSeqPair = par.needWriteBuffer ? initKmerPositionMemory<T, false, false>(cap) : NULL;
        int maxIter = 1;
        if (par.includeAdjacency) maxIter += par.adjIteration;
        if (par.includeCountTable) maxIter += par.countTableIteration;
        pairRuns.open(par.db2 + "_pairs", par.threads);
        for (size_t split = 0; split < hashRanges.size(); split++) {
            const std::string splitFileName = par.db2 + "_split_" + SSTR(split);
            Timer loadTimer;
            const size_t n = buckets->load(hashRanges[split].first, hashRanges[split].second, hashSeqPair, cap - 1, par.threads);
            hashSeqPair[n].kmer = SIZE_T_MAX;
            Debug(Debug::INFO) << "Range " << (split + 1) << ": " << n << " k-mers loaded " << loadTimer.lap() << "\n";
            processKmers<T, includeAdjacency>(hashSeqPair, writeSeqPair, n, hashRanges[split].second, splitFileName,
                                              assignGroupMask, ComputationPhase::Main, seqDbr, par, &subMat,
                                              countTable.empty() ? NULL : countTable.data(), seedDiag.get(), kmerGpu.get());
            pairRuns.append(splitFileName, maxIter, par.threads);
        }
        delete[] hashSeqPair;
        delete[] writeSeqPair;
        pairRuns.close();
        const char *keepEnv = getenv("RIBOSEEK_KMER_BUCKETS_KEEP");
        if (keepEnv == NULL || *keepEnv == '\0' || *keepEnv == '0') buckets->remove();
        buckets.reset();
        if (kmerGpu) {
            Debug(Debug::INFO) << "K-mer ranges on the GPU: " << kmerGpu->ranges << " ranges, " << kmerGpu->seconds << " s, "
                               << kmerGpu->fallbacks << " fell back to the CPU\n";
            kmerGpu.reset();
        }
    }
    for (size_t split = 0; bucketed == false && split < hashRanges.size(); split++) {
        std::string splitFileName = par.db2 + "_split_" + SSTR(split);
        Debug(Debug::INFO) << "Generate k-mers list for " << (split + 1) << " split\n";
        std::string splitFileNameDone = splitFileName + ".done";
        if (FileUtil::fileExists(splitFileNameDone.c_str()) == false) {
            doComputation<T, includeAdjacency>(totalKmersPerSplit, hashRanges[split].first, hashRanges[split].second,
                                               splitFileName, assignGroupMask, ComputationPhase::Main,
                                               seqDbr, strands, par, opt, &subMat, countTable.empty() ? NULL : countTable.data(),
                                               seedDiag.get());
        }
        splitFiles.push_back(splitFileName);
    }
    if (bucketed == false && splits <= 1 && par.needWriteBuffer == false) {
        Debug(Debug::ERROR) << "redkmermatcher needs the merge path (linclust 2 with adjacency or count table)\n";
        EXIT(EXIT_FAILURE);
    }
    std::vector<char> repSequence(dbKeySize, false);
    {
        std::string tmpIndex = tmpDb + ".index";
        DBWriter dbw(tmpDb.c_str(), tmpIndex.c_str(), par.threads, par.compressed, Parameters::DBTYPE_PREFILTER_REV_RES);
        dbw.open();
        Timer timer;
        int maxIter = 1;
        if (par.includeAdjacency) maxIter += par.adjIteration;
        if (par.includeCountTable) maxIter += par.countTableIteration;
        if (bucketed) {
            mergeKmerRunsAndOutput(dbw, pairRuns, repSequence, par.threads);
            pairRuns.remove();
        } else {
            mergeKmerFilesAndOutput<Parameters::DBTYPE_NUCLEOTIDES, KmerEntryRev, includeAdjacency>(dbw, splitFiles, repSequence, par.threads, maxIter);
        }
        for (int iter = 0; iter < maxIter; ++iter) {
            for (size_t i = 0; i < splitFiles.size(); ++i) {
                std::string doneFilePath = splitFiles[i] + "_iter_" + std::to_string(iter) + ".done";
                if (FileUtil::fileExists(doneFilePath.c_str())) FileUtil::remove(doneFilePath.c_str());
            }
        }
        for (size_t i = 0; i < splitFiles.size(); ++i) {
            std::string splitDone = splitFiles[i] + ".done";
            if (FileUtil::fileExists(splitDone.c_str())) FileUtil::remove(splitDone.c_str());
        }
        Debug(Debug::INFO) << "Time for fill: " << timer.lap() << "\n";
        // '+' entries that are in no group: self hit only
        char buffer[100];
        for (size_t id : strands.plusIds) {
            unsigned int dbKey = seqDbr.getDbKey(id);
            if (repSequence[dbKey] == false) {
                hit_t h;
                h.prefScore = 0;
                h.diagonal = 0;
                h.seqId = dbKey;
                int len = QueryMatcher::prefilterHitToBuffer(buffer, h);
                dbw.writeData(buffer, len, dbKey, 0);
            }
        }
        dbw.close(false, false);
    }
    delete[] seqkey_to_len;
    SeqLenData<T, false>::seqkey_to_len = NULL;
    if (seedDiag) {
        const SeedDiagFilter &f = seedDiag->filter;
        Debug(Debug::INFO) << "Seed-diagonal filter (ungapped +1/-1 score >= " << seedDiag->minScore << "): " << f.kept << " of "
                           << f.pairs << " pairs kept over all pairing modes, " << f.gpuPairs << " on the GPU, " << f.seconds << " s\n";
        if (f.check) Debug(Debug::INFO) << "Seed-diagonal filter GPU vs CPU: " << f.checkDisagree << " disagreements\n";
        seedDiag.reset();
    }

    Debug(Debug::INFO) << "Write both-strand pairs\n";
    Timer strandTimer;
    strandPairs(tmpDb, seqDbr, strands, par);
    Debug(Debug::INFO) << "Time for both-strand pairs: " << strandTimer.lap() << "\n";
    DBReader<unsigned int>::removeDb(tmpDb);
    return EXIT_SUCCESS;
}

}  // namespace

int redkmermatcher(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    setLinearFilterDefault(&par);
    par.kmerSize = 0;
    par.parseParameters(argc, argv, command, true, 0, MMseqsParameter::COMMAND_CLUSTLINEAR);

    DBReader<unsigned int> seqDbr(par.db1.c_str(), par.db1Index.c_str(), par.threads,
                                  DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA);
    seqDbr.open(DBReader<unsigned int>::NOSORT);
    const bool nucleotideInput = Parameters::isEqualDbtype(seqDbr.getDbtype(), Parameters::DBTYPE_NUCLEOTIDES);
    if (nucleotideInput == false && Parameters::isEqualDbtype(seqDbr.getDbtype(), Parameters::DBTYPE_AMINO_ACIDS) == false) {
        Debug(Debug::ERROR) << "redkmermatcher needs a nucleotide or a dinucleotide-encoded (amino acid typed) database\n";
        return EXIT_FAILURE;
    }
    StrandInfo strands = nucleotideInput ? nucleotideStrands(seqDbr) : readStrands(seqDbr, par.db1 + ".lookup");
    strands.clusterPairs = nucleotideInput && (DBReader<unsigned int>::getExtendedDbtype(seqDbr.getDbtype())
                                               & LocalParameters::DBTYPE_EXTENDED_DINUCLEOTIDE) != 0;
    if (nucleotideInput == false && strands.stranded == false) {
        Debug(Debug::WARNING) << "no '+' / '-' names in the lookup: every entry is read as '+', opposite-strand pairs are dropped\n";
    }
    size_t residues = 0;
    for (size_t id : strands.plusIds) residues += seqDbr.getSeqLen(id);
    Options opt;
    if (setupOptions(par.kmerAlph, nucleotideInput, par.maskLowerCaseMode, residues, par.kmerSize, opt) == false) {
        return EXIT_FAILURE;
    }
    if (opt.mini > 0) {
        // the k-mer array is sized by the kmer-per-seq + scale x length count, which minimizers can exceed
        Debug(Debug::ERROR) << "RIBOSEEK_KMER_MINI is for storekmers only\n";
        return EXIT_FAILURE;
    }

    std::vector<MMseqsParameter *> *params = command.params;
    par.printParameters(command.cmd, argc, argv, *params);
    Debug(Debug::INFO) << "Database size: " << seqDbr.getSize() << ", alphabet " << opt.alph.name << " (" << opt.alph.letters
                       << " letters), k " << par.kmerSize << (opt.fits63 ? "" : " (hashed words)") << "\n";
    if (opt.strobe.on()) {
        Debug(Debug::INFO) << "Strobe keys: pairs of canonical closed-syncmer " << par.kmerSize << "-mer anchors (s "
                           << opt.strobe.s << "), starts " << opt.strobe.minGap << ".." << opt.strobe.maxGap << " nt apart\n";
    }

    if (par.includeCountTable || par.includeAdjacency) {
        par.needWriteBuffer = true;
        par.useParallelism = true;
    } else {
        par.needWriteBuffer = par.useParallelism;
    }
    if (par.includeAdjacency && par.adjIteration == 0) {
        Debug(Debug::ERROR) << "Adjacent Iteration must be greater than 0 when include Adjacent is true\n";
        return EXIT_FAILURE;
    }
    if (par.includeCountTable && par.countTableIteration == 0) {
        Debug(Debug::ERROR) << "CountTable Iteration must be greater than 0 when include CountTable is true\n";
        return EXIT_FAILURE;
    }
    int ret;
    if (seqDbr.getMaxSeqLen() < SHRT_MAX) {
        ret = par.includeAdjacency ? redKmerMatcherInner<short, true>(par, seqDbr, strands, opt)
                                   : redKmerMatcherInner<short, false>(par, seqDbr, strands, opt);
    } else {
        ret = par.includeAdjacency ? redKmerMatcherInner<int, true>(par, seqDbr, strands, opt)
                                   : redKmerMatcherInner<int, false>(par, seqDbr, strands, opt);
    }
    seqDbr.close();
    return ret;
}

// kmermatcher as riboseek linclust calls it (both levels of linclust 2) runs redkmermatcher when
//   the input is a nucleotide db flagged DBTYPE_EXTENDED_DINUCLEOTIDE (n4 k-mers, -k in nucleotides, pairs for
//     align2clust over both strands), or
//   RIBOSEEK_KMER_ALPH is set (riboseek linclust --kmer-alph: that alphabet, also on a dinucleotide-encoded db);
// otherwise the MMseqs2 kmermatcher, unchanged ("base:kmermatcher" always reaches it)
int riboseekKmermatcher(int argc, const char **argv, const Command &command) {
    const char *alph = getenv("RIBOSEEK_KMER_ALPH");
    bool flagged = false;
    if (argc > 0) {
        const std::string dbtypeFile = std::string(argv[0]) + ".dbtype";
        if (FileUtil::fileExists(dbtypeFile.c_str())) {
            const int dbtype = FileUtil::parseDbType(argv[0]);
            flagged = Parameters::isEqualDbtype(dbtype, Parameters::DBTYPE_NUCLEOTIDES)
                      && (DBReader<unsigned int>::getExtendedDbtype(dbtype) & LocalParameters::DBTYPE_EXTENDED_DINUCLEOTIDE) != 0;
        }
    }
    const bool alphSet = (alph != NULL && *alph != '\0');
    if (flagged == false && alphSet == false) {
        return kmermatcher(argc, argv, command);
    }
    std::vector<const char *> args(argv, argv + argc);
    if (alphSet) {
        args.push_back("--kmer-alph");
        args.push_back(alph);
    }
    return redkmermatcher(static_cast<int>(args.size()), args.data(), command);
}
