// riboseek storecreate / storededup: the sequence store (SeqStore.h) for databases of any size.
//   storecreate fasta... storeDir   FASTA (plain or gz), in the given order, to a store: ids 0, 1, .. in input order
//   storededup storeDir outDir      exact duplicates on either strand (igr_cluster.py prep's rule: upper case, the
//                                   canonical strand is the lexicographically smaller of the sequence and its reverse
//                                   complement, the representative is the first copy in id order, a copy's strand is
//                                   '+' when it lies like its representative), disk-bounded: canonical 128-bit hashes
//                                   bucketed on disk (RecordBuckets), each bucket sorted in memory and every hash group
//                                   checked letter by letter (a hash collision never merges different sequences)
// Outputs of storededup (outDir):
//   reps            uint64 pairs (representative id, copies incl. itself), sorted by id: the distinct sequences
//   members         uint64 pairs (copy id, representative id | 1 << 63 when on the opposite strand), copies only
//   exact.tsv       (RIBOSEEK_DEDUP_TSV=1) "u<rep>\tu<id>\t<strand>" for every id, as igr_cluster.py prep writes it
// RIBOSEEK_STORE_SHARD_GB (32): code bytes per shard; RIBOSEEK_DEDUP_MEM (8G): memory for one bucket.
#include "LocalParameters.h"
#include "Debug.h"
#include "FileUtil.h"
#include "KSeqWrapper.h"
#include "Timer.h"
#include "Util.h"
#include "FastSort.h"
#include "SeqStore.h"
#include "RecordBuckets.h"
#define XXH_INLINE_ALL
#include "xxhash.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef OPENMP
#include <omp.h>
#endif

namespace {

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

// one shard being written
struct ShardWriter {
    std::string dir;
    size_t k = 0;
    uint64_t first = 0, n = 0, words = 0, runs = 0;
    FILE *seq = nullptr, *idx = nullptr, *amb = nullptr, *names = nullptr;

    void open(const std::string &d, size_t shard, uint64_t firstId) {
        dir = d;
        k = shard;
        first = firstId;
        n = words = runs = 0;
        const std::string p = dir + "/" + std::to_string(k);
        seq = openOut((p + ".seq").c_str(), "wb");
        idx = openOut((p + ".idx").c_str(), "wb");
        amb = openOut((p + ".amb").c_str(), "wb");
        names = openOut((p + ".names").c_str(), "wb");
    }
    void close() {
        for (FILE *f : {seq, idx, amb, names}) {
            if (f != nullptr && fclose(f) != 0) die("cannot close shard " + std::to_string(k) + " of " + dir);
        }
        seq = idx = amb = names = nullptr;
    }
    std::string metaLine() const {
        return "shard " + std::to_string(k) + " " + std::to_string(first) + " " + std::to_string(n) + " " +
               std::to_string(words) + " " + std::to_string(runs) + "\n";
    }
};

// a batch of sequences packed in parallel: words and runs of sequence i at wordOff[i] / runOff[i]
struct PackedBatch {
    std::vector<std::string> names, seqs;
    std::vector<uint64_t> wordOff, runOff, words, runs;

    void pack(int threads) {
        const size_t n = seqs.size();
        wordOff.assign(n + 1, 0);
        runOff.assign(n + 1, 0);
        static uint8_t map[256];
        static bool init = false;
        if (!init) {
            for (int c = 0; c < 256; c++) map[c] = 4;
            map['A'] = map['a'] = 0; map['C'] = map['c'] = 1; map['G'] = map['g'] = 2;
            map['T'] = map['t'] = map['U'] = map['u'] = 3;
            init = true;
        }
        // run counts: maximal stretches of one ambiguous letter (upper case), split at SeqStore::MAX_RUN
#pragma omp parallel for schedule(dynamic, 1000) num_threads(threads)
        for (size_t i = 0; i < n; i++) {
            const std::string &s = seqs[i];
            uint64_t r = 0;
            for (size_t p = 0; p < s.size();) {
                if (map[static_cast<unsigned char>(s[p])] < 4) { p++; continue; }
                const char c = static_cast<char>(toupper(static_cast<unsigned char>(s[p])));
                size_t q = p + 1;
                while (q < s.size() && q - p < SeqStore::MAX_RUN && map[static_cast<unsigned char>(s[q])] == 4 &&
                       toupper(static_cast<unsigned char>(s[q])) == c) q++;
                r++;
                p = q;
            }
            wordOff[i + 1] = (s.size() + 31) / 32;
            runOff[i + 1] = r;
        }
        for (size_t i = 0; i < n; i++) {
            wordOff[i + 1] += wordOff[i];
            runOff[i + 1] += runOff[i];
        }
        words.assign(wordOff[n], 0);
        runs.assign(runOff[n], 0);
#pragma omp parallel for schedule(dynamic, 1000) num_threads(threads)
        for (size_t i = 0; i < n; i++) {
            const std::string &s = seqs[i];
            uint64_t *w = words.data() + wordOff[i];
            uint64_t *rr = runs.data() + runOff[i];
            for (size_t p = 0; p < s.size(); p++) {
                const uint8_t v = map[static_cast<unsigned char>(s[p])];
                if (v < 4) w[p >> 5] |= static_cast<uint64_t>(v) << (2 * (p & 31));
            }
            for (size_t p = 0; p < s.size();) {
                if (map[static_cast<unsigned char>(s[p])] < 4) { p++; continue; }
                const char c = static_cast<char>(toupper(static_cast<unsigned char>(s[p])));
                size_t q = p + 1;
                while (q < s.size() && q - p < SeqStore::MAX_RUN && map[static_cast<unsigned char>(s[q])] == 4 &&
                       toupper(static_cast<unsigned char>(s[q])) == c) q++;
                *rr++ = SeqStore::packRun(static_cast<uint32_t>(p), static_cast<uint32_t>(q - p), c);
                p = q;
            }
        }
    }
};

// igr_cluster.py COMP over upper-case letters
char complement(char c) {
    switch (c) {
        case 'A': return 'T'; case 'C': return 'G'; case 'G': return 'C'; case 'T': return 'A'; case 'U': return 'A';
        case 'N': return 'N'; case 'R': return 'Y'; case 'Y': return 'R'; case 'K': return 'M'; case 'M': return 'K';
        case 'S': return 'S'; case 'W': return 'W'; case 'B': return 'V'; case 'D': return 'H'; case 'H': return 'D';
        case 'V': return 'B';
        default: return c;
    }
}

// a sequence's canonical form (the smaller strand) for the exact dedup: 2-bit words for an A/C/G/T sequence, letters
// otherwise; reverse = the canonical form is the reverse complement
struct Canonical {
    std::vector<uint64_t> words, rc, bad;
    std::string fwd, rev;
    bool letters = false, reverse = false;
    size_t len = 0;

    void of(const SeqStore &st, uint64_t id) {
        len = st.length(id);
        letters = st.runCount(id) > 0;
        if (letters) {
            st.decode(id, fwd);
            rev.resize(len);
            for (size_t i = 0; i < len; i++) rev[i] = complement(fwd[len - 1 - i]);
            reverse = rev < fwd;
            return;
        }
        const PackedNt::View v = st.view(id, bad);
        const size_t nw = (len + 31) / 32;
        words.assign(v.code, v.code + nw);
        std::vector<uint64_t> rb;
        PackedNt::reverseComplement(v, rc, rb);
        if (len & 31) {
            const uint64_t m = (uint64_t(1) << (2 * (len & 31))) - 1;
            words[nw - 1] &= m;
            rc[nw - 1] &= m;
        }
        // the first differing nucleotide decides (codes A < C < G < T order the letters)
        reverse = false;
        for (size_t w = 0; w < nw; w++) {
            const uint64_t x = words[w] ^ rc[w];
            if (x == 0) continue;
            const int sh = __builtin_ctzll(x) & ~1;
            reverse = ((rc[w] >> sh) & 3) < ((words[w] >> sh) & 3);
            break;
        }
    }

    // the length (and the form: letters or codes) is hashed with the content, not used as the seed: XXH3 xors seed and
    // short inputs, so lengths and last words differing in the same bit collided (S10: two such pairs)
    XXH128_hash_t hash() const {
        XXH3_state_t state;
        XXH3_128bits_reset(&state);
        const uint64_t head[2] = {static_cast<uint64_t>(len), letters ? 1u : 0u};
        XXH3_128bits_update(&state, head, sizeof(head));
        if (letters) {
            const std::string &c = reverse ? rev : fwd;
            XXH3_128bits_update(&state, c.data(), c.size());
        } else {
            const std::vector<uint64_t> &c = reverse ? rc : words;
            XXH3_128bits_update(&state, c.data(), c.size() * sizeof(uint64_t));
        }
        return XXH3_128bits_digest(&state);
    }

    bool same(const Canonical &o) const {
        if (len != o.len || letters != o.letters) return false;
        if (letters) return (reverse ? rev : fwd) == (o.reverse ? o.rev : o.fwd);
        const std::vector<uint64_t> &a = reverse ? rc : words, &b = o.reverse ? o.rc : o.words;
        return a == b;
    }
};

struct DedupRec {
    uint64_t hi, lo;
    uint64_t id;   // | 1 << 63: canonical on the reverse strand
};

struct IdPair {
    uint64_t a, b;
};

const uint64_t TOP = uint64_t(1) << 63;

}  // namespace

int storecreate(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, Parameters::PARSE_VARIADIC, 0);
    std::vector<std::string> inputs(par.filenames.begin(), par.filenames.end() - 1);
    const std::string out = par.filenames.back();
    if (FileUtil::directoryExists(out.c_str()) == false) FileUtil::makeDir(out.c_str());
    const char *shardEnv = getenv("RIBOSEEK_STORE_SHARD_GB");
    const size_t shardBytes = std::max<size_t>(1, (shardEnv != NULL && *shardEnv != '\0') ? strtoull(shardEnv, NULL, 10) : 32) << 30;
    Timer timer;
    std::string meta = "riboseek seqstore 1\n";
    ShardWriter sw;
    sw.open(out, 0, 0);
    uint64_t id = 0, nt = 0;
    PackedBatch batch;
    const size_t batchSeqs = 1 << 20, batchBytes = static_cast<size_t>(256) << 20;
    auto writeBatch = [&]() {
        if (batch.seqs.empty()) return;
        batch.pack(par.threads);
        if (sw.n > 0 && (sw.words + batch.words.size()) * sizeof(uint64_t) > shardBytes) {
            sw.close();
            meta += sw.metaLine();
            sw.open(out, sw.k + 1, id);
        }
        std::vector<SeqStore::IdxRec> idx(batch.seqs.size());
        std::string names;
        for (size_t i = 0; i < batch.seqs.size(); i++) {
            idx[i].word = sw.words + batch.wordOff[i];
            idx[i].len = static_cast<uint32_t>(batch.seqs[i].size());
            idx[i].runs = static_cast<uint32_t>(batch.runOff[i + 1] - batch.runOff[i]);
            idx[i].run = sw.runs + batch.runOff[i];
            names += batch.names[i];
            names += '\n';
            nt += batch.seqs[i].size();
        }
        if (fwrite(batch.words.data(), sizeof(uint64_t), batch.words.size(), sw.seq) != batch.words.size() ||
            fwrite(batch.runs.data(), sizeof(uint64_t), batch.runs.size(), sw.amb) != batch.runs.size() ||
            fwrite(idx.data(), sizeof(SeqStore::IdxRec), idx.size(), sw.idx) != idx.size() ||
            fwrite(names.data(), 1, names.size(), sw.names) != names.size()) {
            die("cannot write shard " + std::to_string(sw.k) + " of " + out);
        }
        sw.n += batch.seqs.size();
        sw.words += batch.words.size();
        sw.runs += batch.runs.size();
        id += batch.seqs.size();
        batch.names.clear();
        batch.seqs.clear();
    };
    for (const std::string &in : inputs) {
        KSeqWrapper *kseq = KSeqFactory(in.c_str());
        size_t bytes = 0;
        while (kseq->ReadEntry()) {
            const KSeqWrapper::KSeqEntry &e = kseq->entry;
            if (e.sequence.l > UINT32_MAX) die(in + ": a sequence longer than 4 Gnt");
            batch.names.emplace_back(e.name.s, e.name.l);
            batch.seqs.emplace_back(e.sequence.s, e.sequence.l);
            bytes += e.sequence.l;
            if (batch.seqs.size() >= batchSeqs || bytes >= batchBytes) {
                writeBatch();
                bytes = 0;
            }
        }
        delete kseq;
    }
    writeBatch();
    sw.close();
    meta += sw.metaLine();
    FILE *m = openOut((out + "/meta").c_str(), "w");
    if (fwrite(meta.data(), 1, meta.size(), m) != meta.size() || fclose(m) != 0) die("cannot write " + out + "/meta");
    Debug(Debug::INFO) << "Store " << out << ": " << id << " sequences, " << nt << " nt, " << (sw.k + 1) << " shards "
                       << timer.lap() << "\n";
    return EXIT_SUCCESS;
}

int storededup(int argc, const char **argv, const Command &command) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    const std::string storeDir = par.filenames[0], out = par.filenames[1];
    if (FileUtil::directoryExists(out.c_str()) == false) FileUtil::makeDir(out.c_str());
    SeqStore st;
    std::string err;
    if (st.open(storeDir, err) == false) die(err);
    const uint64_t n = st.size();
    const size_t mem = envBytes("RIBOSEEK_DEDUP_MEM", static_cast<size_t>(8) << 30);
    // hash buckets of at most half the memory each
    int bits = 0;
    while (bits < 16 && (n >> bits) * sizeof(DedupRec) > mem / 2) bits++;
    const size_t nb = static_cast<size_t>(1) << bits;
    Timer timer;

    // pass 1: canonical hashes to the buckets
    RecordBuckets<DedupRec> hb;
    if (hb.open(out + "/hash", nb, par.threads, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false) die(err);
#pragma omp parallel num_threads(par.threads)
    {
        const int t = threadNum();
        Canonical c;
#pragma omp for schedule(dynamic, 10000)
        for (uint64_t id = 0; id < n; id++) {
            c.of(st, id);
            const XXH128_hash_t h = c.hash();
            hb.add(t, bits == 0 ? 0 : static_cast<size_t>(h.high64 >> (64 - bits)), DedupRec{h.high64, h.low64, id | (c.reverse ? TOP : 0)});
        }
        hb.flush(t);
    }
    if (hb.finish(err) == false) die(err);
    if (getenv("RIBOSEEK_DEDUP_DEBUG") != NULL) {
        // RIBOSEEK_DEDUP_DEBUG=id,id,..: canonical form and hash of these ids
        std::string list = getenv("RIBOSEEK_DEDUP_DEBUG");
        for (size_t p = 0; p < list.size();) {
            size_t q = list.find(',', p);
            if (q == std::string::npos) q = list.size();
            const uint64_t id = strtoull(list.substr(p, q - p).c_str(), NULL, 10);
            Canonical c;
            c.of(st, id);
            const XXH128_hash_t h = c.hash();
            Debug(Debug::INFO) << "id " << id << " len " << c.len << " letters " << c.letters << " reverse " << c.reverse
                               << " hash " << h.high64 << " " << h.low64 << " words";
            for (uint64_t w : (c.reverse ? c.rc : c.words)) Debug(Debug::INFO) << " " << w;
            Debug(Debug::INFO) << "\n";
            p = q + 1;
        }
    }
    Debug(Debug::INFO) << "Exact dedup: " << n << " sequences hashed into " << nb << " buckets " << timer.lap() << "\n";

    // pass 2: per bucket, sort by (hash, id); in each hash group the first copy of every distinct canonical form is a
    // representative, the others its copies
    int idBits = 0;
    while (idBits < 16 && (n >> idBits) * sizeof(IdPair) > mem / 2) idBits++;
    const uint64_t idShift = (n == 0) ? 0 : static_cast<uint64_t>(std::max(0, 64 - __builtin_clzll(std::max<uint64_t>(n, 1)) - idBits));
    RecordBuckets<IdPair> rb;
    if (rb.open(out + "/repsbyid", static_cast<size_t>(1) << idBits, par.threads, std::min(mem / 8, static_cast<size_t>(1) << 30), err) == false) die(err);
    FILE *members = openOut((out + "/members").c_str(), "wb");
    const char *tsvEnv = getenv("RIBOSEEK_DEDUP_TSV");
    FILE *tsv = (tsvEnv != NULL && *tsvEnv == '1') ? openOut((out + "/exact.tsv").c_str(), "w") : NULL;
    std::mutex outLock;
    uint64_t nReps = 0, nCopies = 0, collisions = 0;
    std::vector<DedupRec> recs;
    for (size_t b = 0; b < nb; b++) {
        if (hb.load(b, recs, err) == false) die(err);
        hb.remove(b);
        SORT_PARALLEL(recs.begin(), recs.end(), [](const DedupRec &x, const DedupRec &y) {
            if (x.hi != y.hi) return x.hi < y.hi;
            if (x.lo != y.lo) return x.lo < y.lo;
            return (x.id & ~TOP) < (y.id & ~TOP);
        });
        // hash groups split across threads
        const size_t m = recs.size();
        std::vector<size_t> bound(par.threads + 1, m);
        bound[0] = 0;
        for (int t = 1; t < par.threads; t++) {
            size_t p = std::max(bound[t - 1], m * t / par.threads);
            while (p > 0 && p < m && recs[p].hi == recs[p - 1].hi && recs[p].lo == recs[p - 1].lo) p++;
            bound[t] = p;
        }
#pragma omp parallel num_threads(par.threads) reduction(+:nReps, nCopies, collisions)
        {
            const int t = threadNum();
            std::vector<IdPair> memOut;
            std::string tsvOut;
            std::vector<Canonical> forms;
            std::vector<uint64_t> formRep;
            Canonical c;
            for (size_t s = bound[t]; s < bound[t + 1];) {
                size_t e = s + 1;
                while (e < bound[t + 1] && recs[e].hi == recs[s].hi && recs[e].lo == recs[s].lo) e++;
                forms.clear();
                formRep.clear();
                for (size_t i = s; i < e; i++) {
                    const uint64_t id = recs[i].id & ~TOP;
                    const bool rev = (recs[i].id & TOP) != 0;
                    size_t f = forms.size();
                    if (e - s > 1) {
                        c.of(st, id);
                        for (f = 0; f < forms.size() && forms[f].same(c) == false; f++) {}
                    }
                    if (f == forms.size()) {
                        // a new distinct sequence: its representative
                        if (e - s > 1) forms.push_back(c);
                        formRep.push_back(recs[i].id);
                        if (forms.size() > 1) {
                            collisions++;
                            Debug(Debug::WARNING) << "Exact dedup: sequences " << (formRep[0] & ~TOP) << " and " << id
                                                  << " share a 128-bit hash but differ\n";
                        }
                        rb.add(t, static_cast<size_t>(id >> idShift), IdPair{id, 1});
                        nReps++;
                        if (tsv != NULL) tsvOut += "u" + std::to_string(id) + "\tu" + std::to_string(id) + "\t+\n";
                    } else {
                        const uint64_t rep = formRep[f] & ~TOP;
                        const bool repRev = (formRep[f] & TOP) != 0;
                        memOut.push_back(IdPair{id, rep | (rev != repRev ? TOP : 0)});
                        rb.add(t, static_cast<size_t>(rep >> idShift), IdPair{rep, 0});   // one more copy of rep
                        nCopies++;
                        if (tsv != NULL) {
                            tsvOut += "u" + std::to_string(rep) + "\tu" + std::to_string(id) + "\t" + (rev != repRev ? "-" : "+") + "\n";
                        }
                    }
                }
                s = e;
            }
            rb.flush(t);
            std::lock_guard<std::mutex> lock(outLock);
            if (fwrite(memOut.data(), sizeof(IdPair), memOut.size(), members) != memOut.size()) die("cannot write " + out + "/members");
            if (tsv != NULL && fwrite(tsvOut.data(), 1, tsvOut.size(), tsv) != tsvOut.size()) die("cannot write " + out + "/exact.tsv");
        }
    }
    if (fclose(members) != 0 || (tsv != NULL && fclose(tsv) != 0)) die("cannot close the outputs in " + out);
    if (rb.finish(err) == false) die(err);
    Debug(Debug::INFO) << "Exact dedup: " << nReps << " distinct sequences, " << nCopies << " copies, " << collisions
                       << " hash collisions resolved " << timer.lap() << "\n";

    // pass 3: representatives with their copy counts, sorted by id (an id range per bucket)
    FILE *reps = openOut((out + "/reps").c_str(), "wb");
    std::vector<IdPair> v, merged;
    for (size_t b = 0; b < rb.buckets(); b++) {
        if (rb.load(b, v, err) == false) die(err);
        rb.remove(b);
        SORT_PARALLEL(v.begin(), v.end(), [](const IdPair &x, const IdPair &y) { return x.a != y.a ? x.a < y.a : x.b > y.b; });
        merged.clear();
        for (size_t i = 0; i < v.size();) {
            size_t j = i + 1;
            uint64_t copies = 1;
            while (j < v.size() && v[j].a == v[i].a) { copies++; j++; }
            merged.push_back(IdPair{v[i].a, copies});
            i = j;
        }
        if (fwrite(merged.data(), sizeof(IdPair), merged.size(), reps) != merged.size()) die("cannot write " + out + "/reps");
    }
    if (fclose(reps) != 0) die("cannot close " + out + "/reps");
    Debug(Debug::INFO) << "Exact dedup: representatives sorted " << timer.lap() << "\n";
    return EXIT_SUCCESS;
}
