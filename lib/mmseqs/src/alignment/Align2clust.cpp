#include "DistanceCalculator.h"
#include "Util.h"
#include "Parameters.h"
#include "Matcher.h"
#include "Debug.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "QueryMatcher.h"
#include "IndexReader.h"
#include "FastSort.h"
#include "BlockAligner.h"
#include "Alignment.h"
#include "AlignmentSymmetry.h"
#include <atomic>
#include <cstdlib>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <memory>
#include <algorithm>

#ifdef RIBOSEEK
// riboseek's per-query E-value model for dinucleotide scoring, the one rnaalign reports (header-only)
#include "../../../../src/rnautils/RnaEvalueComputation.h"
#include "../../../../src/rnautils/TargetGcStat.h"
#include "../../../../src/commons/A2cGpu.h"

// Per-thread state of the MLP E-value: the current query's features (rnaalign's sequence-query inputs: GC,
// length, within-query GC sd over HETW-nt windows; neff 0) and the model's per-query (lambda, mu) cache
struct A2cRnaEvalue {
    RnaEvalueComputation *rna;
    RnaEvalueComputation::QueryEvalueCache cache;
    double gc, len, het;
};
static double a2cRnaEvalue(void *ctx, double score, double) {
    A2cRnaEvalue *c = static_cast<A2cRnaEvalue *>(ctx);
    return c->rna->nnEvalue(score, c->len, c->gc, 0.0, &c->cache, c->het);
}
// features from the query's nucleotides (forward rep, before the dinucleotide encoding)
static void a2cQueryFeatures(A2cRnaEvalue &c, const char *seq, size_t len, std::vector<char> &isGc) {
    isGc.resize(len);
    size_t gc = 0;
    for (size_t i = 0; i < len; i++) {
        const char ch = seq[i] & static_cast<char>(~0x20);
        isGc[i] = (ch == 'G' || ch == 'C');
        gc += isGc[i];
    }
    c.gc = (len > 0) ? (double) gc / (double) len : 0.5;
    c.len = (double) len;
    c.het = RnaEvalueComputation::windowGcSd(isGc, EvalueModelSeq4::HETW);
}

// Nucleotide identities in a gapless alignment of dinucleotide-encoded sequences, working on
// the raw letters rather than on numeric codes. See Matcher::countNucIdentities for why it is
// the first nucleotide of each dinucleotide letter that gets compared.
// Returns -1 when the matrix is not the dinucleotide matrix, so the caller keeps its
// letter-wise count.
static int countNucIdentitiesUngapped(const char *qSeq, const char *tSeq, int qStart, int qEnd,
                                      int tStart, const BaseMatrix *subMat) {
    if (subMat->num2firstnuc == NULL) {
        return -1;
    }
    int ids = 0;
    for (int q = qStart; q <= qEnd; q++) {
        const unsigned char qc = (unsigned char) (qSeq[q] & ~0x20);
        const unsigned char tc = (unsigned char) (tSeq[tStart + (q - qStart)] & ~0x20);
        const unsigned char qn = subMat->num2firstnuc[subMat->aa2num[qc]];
        const unsigned char tn = subMat->num2firstnuc[subMat->aa2num[tc]];
        ids += (qn == tn && qn != subMat->firstnucAny);
    }
    return ids;
}
#endif

#ifdef RIBOSEEK
// riboseek: a nucleotide db flagged DBTYPE_EXTENDED_DINUCLEOTIDE is encoded into dinucleotide letters on the fly, per
// sequence as it is read (encodeDinuc, the encoding of igrtool encode / riboseek dinucdb), since BlockAligner and the
// identity counts score the raw characters; its sequences are single-stranded, so a member found on the opposite
// strand (prefilter score < 0 in a DBTYPE_PREFILTER_REV_RES db) is reverse complemented before it is encoded. memberIds carry that strand in bit 31, it is
// kept per assigned member and written as a second column of the cluster db (0 same strand, 1 reverse complement
// of the representative).
static const unsigned int MEMBER_REV = 0x80000000u;
static unsigned char *assignedReverse = nullptr;

static void reverseComplementRaw(const char *seq, size_t len, std::string &out) {
    static unsigned char comp[256];
    static bool init = false;
    if (init == false) {
        for (int i = 0; i < 256; i++) comp[i] = (unsigned char) i;
        const char *from = "ACGTUacgtuRYKMrykmBDHVbdhv";
        const char *to   = "TGCAAtgcaaYRMKyrmkVHDBvhdb";
        for (int i = 0; from[i] != '\0'; i++) comp[(unsigned char) from[i]] = (unsigned char) to[i];
        init = true;
    }
    out.resize(len);
    for (size_t i = 0; i < len; i++) out[i] = (char) comp[(unsigned char) seq[len - 1 - i]];
}

// dinucleotide letter of nucleotides i, i + 1 (A C G U order); first only: HEAD, second only: TAIL, neither: X;
// lowercase when either nucleotide is (soft mask)
static void encodeDinuc(const char *seq, size_t len, std::string &out) {
    static const char DI[4][4] = {{'C', 'G', 'L', 'Q'}, {'D', 'F', 'R', 'K'}, {'M', 'A', 'P', 'I'}, {'E', 'N', 'H', 'S'}};
    static const char HEAD[4] = {'T', 'V', 'W', 'Y'}, TAIL[4] = {'B', 'J', 'O', 'U'};
    static signed char can[256];
    static bool init = false;
    if (init == false) {
        for (int i = 0; i < 256; i++) can[i] = -1;
        can[(unsigned char) 'A'] = can[(unsigned char) 'a'] = 0;
        can[(unsigned char) 'C'] = can[(unsigned char) 'c'] = 1;
        can[(unsigned char) 'G'] = can[(unsigned char) 'g'] = 2;
        can[(unsigned char) 'T'] = can[(unsigned char) 't'] = 3;
        can[(unsigned char) 'U'] = can[(unsigned char) 'u'] = 3;
        init = true;
    }
    out.resize(len);
    for (size_t i = 0; i < len; i++) {
        const int a = can[(unsigned char) seq[i]];
        const int b = (i + 1 < len) ? can[(unsigned char) seq[i + 1]] : -1;
        char x = (a >= 0 && b >= 0) ? DI[a][b] : (a >= 0 ? HEAD[a] : (b >= 0 ? TAIL[b] : 'X'));
        if (islower((unsigned char) seq[i]) || (i + 1 < len && islower((unsigned char) seq[i + 1]))) {
            x = (char) tolower(x);
        }
        out[i] = x;
    }
}

// strand column of a cluster db line ("key\t1": reverse complement of the representative)
static bool lineIsReverse(const char *line) {
    while (*line != '\0' && *line != '\t' && *line != '\n') line++;
    return *line == '\t' && line[1] == '1';
}
#endif

#ifdef OPENMP
#include <omp.h>
#endif

#ifdef RIBOSEEK
// First-level pair decisions on the GPU (A2cGpu.h), streamed beside the alignment loop: every pair of the prefilter
// db, laid out in the loop's query order (query at loop position i: pairs start[i] .. start[i + 1], in line order),
// gets REJECT / ACCEPT / BANDED (/ BANDED_ACCEPT / BANDED_REJECT). A thread classifies them chunk by chunk and
// publishes how far it got (done); the loop waits for a query's pairs only when it gets ahead. Pairs not classified
// (the GPU failed) stay BANDED, the CPU path. The dinucleotide letter states, their scores (the ASCII matrix the
// ungapped alignment reads) and identities come from encodeDinuc and the matrix here; the E-value test becomes a
// per-query minimum score, searched with the same E-value function (it falls with the score).
struct A2cGpuRun {
    std::vector<size_t> start;
    std::vector<uint8_t> cls;
    std::vector<uint32_t> q, t;
    std::vector<uint16_t> d;
    std::vector<int32_t> minScore;
    std::vector<int32_t> *dbg = NULL;
    PackedNt packed;
    A2cGpu gpu;
    std::thread worker;
    std::atomic<size_t> done{0};
    std::string err;
    double prepare = 0, pack = 0, init = 0;

    // waits until the pairs of loop position i are classified
    void wait(size_t i) const {
        const size_t need = start[i + 1];
        while (done.load(std::memory_order_acquire) < need) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
    void join() {
        if (worker.joinable()) worker.join();
    }
};

// order: the alnDbr id of each loop position. Returns why it is off, or "" once the classification runs.
static std::string a2cGpuStage(DBReader<unsigned int> *seqDbr, DBReader<unsigned int> &alnDbr, bool reversePref,
                               BaseMatrix *subMat, const SubstitutionMatrix::FastMatrix &fastMatrix,
                               EvalueComputation &evaluer, RnaEvalueComputation *rnaEvaluer, Parameters &par,
                               float scorePerColThreshold, bool ungappedOnly, int32_t xDrop,
                               const std::vector<size_t> &order, A2cGpuRun &run) {
    std::vector<size_t> &start = run.start;
    std::vector<uint8_t> &cls = run.cls;
    Timer timer;
    const int threads = par.threads;
    const size_t nSeq = seqDbr->getSize();
    // soft-masked (lowercase) letters encode into lowercase dinucleotide letters: those stay on the CPU
    size_t lower = 0;
#pragma omp parallel for schedule(dynamic, 10000) num_threads(threads) reduction(+:lower)
    for (size_t id = 0; id < nSeq; id++) {
        int thread = 0;
#ifdef OPENMP
        thread = omp_get_thread_num();
#endif
        const char *seq = seqDbr->getData(id, thread);
        const size_t len = seqDbr->getSeqLen(id);
        for (size_t i = 0; i < len; i++) lower += islower(static_cast<unsigned char>(seq[i])) != 0;
    }
    if (lower > 0) return "soft-masked (lowercase) letters in the input";
    // letter of each state (first nucleotide * 5 + second, 4 = none), through encodeDinuc itself
    const int S = A2cGpu::STATES;
    char letter[A2cGpu::STATES];
    const char *acgt = "ACGT";
    for (int a = 0; a < 5; a++) {
        for (int b = 0; b < 5; b++) {
            std::string raw(1, a < 4 ? acgt[a] : 'N'), enc;
            if (b < 4) raw += acgt[b];
            encodeDinuc(raw.c_str(), raw.size(), enc);
            letter[a * 5 + b] = enc[0];
        }
    }
    for (int x = 0; x < S; x++) {
        for (int y = x + 1; y < S; y++) {
            if (letter[x] == letter[y]) return "dinucleotide letters not distinct";
        }
    }
    std::vector<int> score(S * S);
    std::vector<uint8_t> ident(S * S);
    for (int x = 0; x < S; x++) {
        for (int y = 0; y < S; y++) {
            const unsigned char lx = static_cast<unsigned char>(letter[x]), ly = static_cast<unsigned char>(letter[y]);
            score[x * S + y] = fastMatrix.matrix[lx][ly];
            const unsigned char ux = lx & static_cast<unsigned char>(~0x20), uy = ly & static_cast<unsigned char>(~0x20);
            if (subMat->num2firstnuc != NULL) {
                const unsigned char qn = subMat->num2firstnuc[subMat->aa2num[ux]], tn = subMat->num2firstnuc[subMat->aa2num[uy]];
                ident[x * S + y] = (qn == tn && qn != subMat->firstnucAny);
            } else {
                ident[x * S + y] = (ux == uy);
            }
        }
    }
    // the pairs, in loop order
    const size_t nAln = order.size();
    start.assign(nAln + 1, 0);
#pragma omp parallel for schedule(dynamic, 10000) num_threads(threads)
    for (size_t i = 0; i < nAln; i++) {
        int thread = 0;
#ifdef OPENMP
        thread = omp_get_thread_num();
#endif
        char *data = alnDbr.getData(order[i], thread);
        size_t c = 0;
        while (*data != '\0') {
            c++;
            data = Util::skipLine(data);
        }
        start[i + 1] = c;
    }
    for (size_t i = 0; i < nAln; i++) start[i + 1] += start[i];
    const size_t n = start[nAln];
    std::vector<uint32_t> &q = run.q, &t = run.t;
    std::vector<uint16_t> &d = run.d;
    std::vector<int32_t> &minScore = run.minScore;
    q.resize(n);
    t.resize(n);
    d.resize(n);
    minScore.assign(nSeq, INT32_MAX);
    size_t badKeys = 0;
#pragma omp parallel num_threads(threads) reduction(+:badKeys)
    {
        int thread = 0;
#ifdef OPENMP
        thread = omp_get_thread_num();
#endif
        EvalueComputation te(evaluer);
        A2cRnaEvalue ctx;
        ctx.rna = rnaEvaluer; ctx.gc = 0.5; ctx.len = 1; ctx.het = 0;
        std::vector<char> isGc;
        if (rnaEvaluer != NULL) te.setEvalueHook(a2cRnaEvalue, &ctx);
#pragma omp for schedule(dynamic, 1000)
        for (size_t i = 0; i < nAln; i++) {
            const DBKeyType qKey = alnDbr.getDbKey(order[i]);
            const size_t qId = seqDbr->getId(qKey);
            if (qId == UINT_MAX) { badKeys++; continue; }
            char *data = alnDbr.getData(order[i], thread);
            size_t k = start[i];
            bool other = false;
            while (*data != '\0') {
                const hit_t hit = QueryMatcher::parsePrefilterHit(data);
                const size_t tId = seqDbr->getId(hit.seqId);
                if (tId == UINT_MAX) badKeys++;
                q[k] = static_cast<uint32_t>(qId);
                t[k] = static_cast<uint32_t>(tId == UINT_MAX ? qId : tId) | ((reversePref && hit.prefScore < 0) ? A2cGpu::REVERSE : 0);
                d[k] = hit.diagonal;
                other = other || (hit.seqId != qKey);
                k++;
                data = Util::skipLine(data);
            }
            if (other == false) continue;
            // smallest ungapped score whose E-value passes (BlockAligner::ungappedAlign: computeEvalue(score, query L))
            const char *qSeq = seqDbr->getData(qId, thread);
            const size_t qLen = seqDbr->getSeqLen(qId);
            if (rnaEvaluer != NULL) a2cQueryFeatures(ctx, qSeq, qLen, isGc);
            const double qL = static_cast<double>(static_cast<int>(qLen));
            auto passes = [&](unsigned int sc) { return te.computeEvalue(sc, qL) <= par.evalThr; };
            int32_t ms = INT32_MAX;
            if (passes(0)) {
                ms = 0;
            } else {
                unsigned int lo = 0, hi = 1;
                while (hi < (1u << 24) && passes(hi) == false) { lo = hi; hi *= 2; }
                if (hi < (1u << 24)) {
                    while (hi - lo > 1) {
                        const unsigned int mid = lo + (hi - lo) / 2;
                        if (passes(mid)) hi = mid; else lo = mid;
                    }
                    ms = static_cast<int32_t>(hi);
                }
            }
            minScore[qId] = ms;
        }
    }
    if (badKeys > 0) return SSTR(badKeys) + " prefilter keys not in the sequence db";
    const double prepare = timer.getTimediff();
    PackedNt &packed = run.packed;
    packed.build(*seqDbr, threads);
    const double packTime = timer.getTimediff() - prepare;
    A2cGpu &gpu = run.gpu;
    A2cGpu::Criteria cr;
    cr.covThr = par.covThr;
    cr.covMode = par.covMode;
    cr.seqIdThr = par.seqIdThr;
    cr.seqIdMode = par.seqIdMode;
    cr.alnLenThr = par.alnLenThr;
    cr.scorePerColThr = scorePerColThreshold;
    cr.ungappedOnly = ungappedOnly;
    // the banded alignment too (RIBOSEEK_A2C_GPU_BANDED=0: the CPU's block aligner): BlockAligner's gaps and X-drop,
    // the query bias from the numeric matrix
    A2cGpu::Banded bd;
    const char *bandedEnv = getenv("RIBOSEEK_A2C_GPU_BANDED");
    bd.on = !(bandedEnv != NULL && *bandedEnv == '0');
    bd.gapOpen = static_cast<int8_t>(-par.gapOpen.values.aminoacid());
    bd.gapExtend = static_cast<int8_t>(-par.gapExtend.values.aminoacid());
    bd.xDrop = xDrop;
    const char *xIterEnv = getenv("RIBOSEEK_A2C_GPU_XITER");
    if (xIterEnv != NULL && *xIterEnv != '\0') bd.xDropIter = atoi(xIterEnv);
    bd.compBias = par.compBiasCorrection;
    bd.compBiasScale = par.compBiasCorrectionScale;
    bd.alphabetSize = subMat->alphabetSize;
    uint8_t numOfState[A2cGpu::STATES];
    for (int x = 0; x < S; x++) numOfState[x] = static_cast<uint8_t>(subMat->aa2num[static_cast<unsigned char>(letter[x])]);
    std::vector<short> sub(subMat->alphabetSize * subMat->alphabetSize);
    for (int a = 0; a < subMat->alphabetSize; a++) {
        for (int b = 0; b < subMat->alphabetSize; b++) sub[a * subMat->alphabetSize + b] = subMat->subMatrix[a][b];
    }
    bd.numOfState = numOfState;
    bd.subMatrix = sub.data();
    bd.pBack = subMat->pBack;
    size_t budget = static_cast<size_t>(8) << 30;
    const char *memEnv = getenv("RIBOSEEK_GPU_MEM");
    if (memEnv != NULL && *memEnv != '\0') {
        char *end = NULL;
        double v = strtod(memEnv, &end);
        if (end != NULL && (*end == 'G' || *end == 'g')) v *= 1024.0 * 1024 * 1024;
        if (end != NULL && (*end == 'M' || *end == 'm')) v *= 1024.0 * 1024;
        if (v > 0) budget = static_cast<size_t>(v);
    }
    std::string err;
    if (gpu.init(packed, score.data(), ident.data(), minScore.data(), cr, bd, budget, static_cast<size_t>(8) << 20, err) == false) {
        return "GPU: " + err;
    }
    run.prepare = prepare;
    run.pack = packTime;
    run.init = timer.getTimediff() - prepare - packTime;
    cls.assign(n, A2cGpu::BANDED);
    if (run.dbg != NULL) run.dbg->assign(n * A2cGpu::DEBUG_INTS, 0);
    run.done.store(0);
    run.worker = std::thread([&run, n]() {
        Timer classifyTimer;
        const size_t chunk = static_cast<size_t>(2) << 20;
        for (size_t off = 0; off < n; off += chunk) {
            const size_t len = std::min(chunk, n - off);
            int32_t *dbgOut = run.dbg != NULL ? run.dbg->data() + off * A2cGpu::DEBUG_INTS : nullptr;
            if (run.gpu.classify(run.q.data() + off, run.t.data() + off, run.d.data() + off, len, run.cls.data() + off,
                                 run.err, dbgOut) == false) {
                Debug(Debug::WARNING) << "Align2clust GPU pair decisions failed (" << run.err << "): the CPU decides the rest\n";
                // a chunk the GPU did not finish keeps BANDED where it was not written: the CPU path
                break;
            }
            run.done.store(off + len, std::memory_order_release);
        }
        run.done.store(n, std::memory_order_release);
        size_t c[5] = {0, 0, 0, 0, 0};
        for (size_t k = 0; k < n; k++) c[run.cls[k]]++;
        Debug(Debug::INFO) << "Align2clust GPU pair decisions: " << n << " pairs, " << c[A2cGpu::ACCEPT] << " accepted ungapped, "
                           << c[A2cGpu::REJECT] << " rejected; banded alignment: " << c[A2cGpu::BANDED_ACCEPT] << " accepted, "
                           << c[A2cGpu::BANDED_REJECT] << " rejected on the GPU, " << c[A2cGpu::BANDED] << " left to the CPU; "
                           << (run.gpu.deviceBytes() >> 20) << " MB on the device; " << run.prepare
                           << " s parse + E-value thresholds, " << run.pack << " s pack, " << run.init << " s GPU setup, "
                           << classifyTimer.getTimediff() << " s classify (beside the loop)\n";
    });
    return "";
}
#endif

#ifdef OPENMP
#include <omp.h>
#endif

#define MIN_SIZE 32

struct ClusterResult {
    size_t sequenceIdx;
    DBLocalId representativeId;
    size_t prefSize;
    std::vector<DBLocalId> memberIds;
};

struct PrefInfo {
    DBLocalId id;
    size_t size;

    static bool compareBySizeAndId(const PrefInfo &first, const PrefInfo &second){
        if(first.size > second.size)
            return true;
        if(second.size > first.size)
            return false;
        if(first.id < second.id)
            return true;
        if(second.id < first.id)
            return false;
        return false;
    }
};

// Lightweight entry stored in the set-cover ready queue. Instead of carrying the
// member id vector (as ClusterResult does) it only references the members, which
// are kept in a single shared pool (setCoverMemberPool), by offset and count.
struct SetCoverCandidate {
    DBLocalId representativeId;
    size_t memberCount;
    size_t memberOffset;
};

struct SetCoverComparator {
    bool operator()(const SetCoverCandidate& a, const SetCoverCandidate& b) const {
        if (a.memberCount < b.memberCount) {
            return true;
        }
        if (b.memberCount < a.memberCount) {
            return false;
        }
        if (a.representativeId < b.representativeId) {
            return true;
        }
        if (b.representativeId < a.representativeId) {
            return false;
        }
        return false;
    }
};

static std::mutex clusterMutex;
static std::condition_variable clusterCondition;
static std::condition_variable reorderSpaceCondition;
// Reorders out-of-order worker results back to sequenceIdx order for the consumer,
// indexed by sequenceIdx % reorderCapacity. The next-in-order slot is always free,
// so producers never deadlock.
static std::vector<ClusterResult> reorderSlots;    // slot storage, size == reorderCapacity
static std::vector<unsigned char> reorderFilled;   // 1 == slot holds an unconsumed result
static size_t reorderCapacity = 0;                 // max out-of-order window
static size_t reorderBufferedCount = 0;            // number of filled slots
// Max-heap of candidates by member count (plain vector so the pool stays compactable).
static std::vector<SetCoverCandidate> setCoverCandidates;
static SetCoverComparator setCoverComparator;
// Shared backing store for all member ids referenced by setCoverCandidates.
static std::vector<DBLocalId> setCoverMemberPool;
static size_t setCoverLiveMemberCount = 0;

static size_t currentProcessPosition = 0;
static size_t currentPrefSize = 0;
static bool allCalculationsDone = false;

typedef std::atomic<DBLocalId> ClusterAssignment;

static DBLocalId loadAssignedCluster(const ClusterAssignment *assignedCluster, size_t sequenceId) {
    return assignedCluster[sequenceId].load(std::memory_order_relaxed);
}

static void storeAssignedCluster(ClusterAssignment *assignedCluster, size_t sequenceId, DBLocalId representativeId) {
    assignedCluster[sequenceId].store(representativeId, std::memory_order_relaxed);
}

#ifdef RIBOSEEK
// member ids carry the strand in MEMBER_REV; the cluster thread alone assigns, so assignedReverse needs no atomics
#define MEMBER_ID(m) ((m) & ~static_cast<DBLocalId>(MEMBER_REV))
static void assignMember(ClusterAssignment *assignedCluster, DBLocalId member, DBLocalId representativeId) {
    storeAssignedCluster(assignedCluster, MEMBER_ID(member), representativeId);
    if (assignedReverse != nullptr) {
        assignedReverse[MEMBER_ID(member)] = (member & MEMBER_REV) != 0;
    }
}
#else
#define MEMBER_ID(m) (m)
static void assignMember(ClusterAssignment *assignedCluster, DBLocalId member, DBLocalId representativeId) {
    storeAssignedCluster(assignedCluster, member, representativeId);
}
#endif

// Serialize a single alignment record and append it to the per-representative buffer.
static void appendAlignmentResult(std::string &alnResultBuffer, char *lineBuffer, const Matcher::result_t &result, bool addBacktrace) {
    size_t len = Matcher::resultToBuffer(lineBuffer, result, addBacktrace);
    alnResultBuffer.append(lineBuffer, len);
}

// Compact setCoverMemberPool when over half is dead. Only offsets change, so heap order holds.
static const size_t ALIGN2CLUST_MIN_COMPACTION_DEAD_MEMBERS = 16 * 1024 * 1024 / sizeof(DBLocalId);

static void compactSetCoverMemberPool() {
    const size_t deadMemberCount = setCoverMemberPool.size() - setCoverLiveMemberCount;
    if (setCoverMemberPool.empty() ||
        deadMemberCount < ALIGN2CLUST_MIN_COMPACTION_DEAD_MEMBERS ||
        deadMemberCount * 2 <= setCoverMemberPool.size()) {
        return;
    }
    std::vector<DBLocalId> compactedPool;
    compactedPool.reserve(setCoverLiveMemberCount);
    for (SetCoverCandidate &candidate : setCoverCandidates) {
        const size_t newOffset = compactedPool.size();
        compactedPool.insert(compactedPool.end(),
                             setCoverMemberPool.begin() + candidate.memberOffset,
                             setCoverMemberPool.begin() + candidate.memberOffset + candidate.memberCount);
        candidate.memberOffset = newOffset;
    }
    setCoverMemberPool.swap(compactedPool);
}

// Env override for the reorder-buffer size; 0 (unset/invalid) means size from memory.
static size_t getReorderBufferLimitFromEnv() {
    const char *envValue = getenv("MMSEQS_ALIGN2CLUST_REORDER_LIMIT");
    if (envValue == nullptr || *envValue == '\0') {
        return 0;
    }

    char *end = nullptr;
    unsigned long long parsedValue = strtoull(envValue, &end, 10);
    if (end == envValue || *end != '\0' || parsedValue == 0) {
        Debug(Debug::WARNING) << "Ignoring invalid MMSEQS_ALIGN2CLUST_REORDER_LIMIT=" << envValue
                              << "; sizing the reorder buffer automatically\n";
        return 0;
    }
    return static_cast<size_t>(parsedValue);
}

// Size the reorder buffer from free memory: subtract the resident per-sequence arrays,
// keep 10% headroom, divide by the worst-case result size. Capped by
// MMSEQS_ALIGN2CLUST_REORDER_LIMIT and by the number of results produced.
static size_t computeReorderCapacity(const Parameters &par, size_t dbSize, int mode, size_t resultCount) {
    const size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);

    size_t fixedMemory = dbSize * sizeof(ClusterAssignment);
    if (mode == Parameters::SET_COVER) {
        fixedMemory += dbSize * sizeof(PrefInfo);
    }

    const size_t budget = (memoryLimit > fixedMemory)
        ? static_cast<size_t>(static_cast<double>(memoryLimit - fixedMemory) * 0.9)
        : 0;
    const size_t bytesPerResult = sizeof(ClusterResult) + (par.maxResListLen + 1) * sizeof(DBLocalId);

    size_t capacity = std::min(resultCount, std::max<size_t>(1, budget / bytesPerResult));
    const size_t userCap = getReorderBufferLimitFromEnv();  // 0 == auto
    if (userCap != 0) {
        capacity = std::min(capacity, userCap);
    }
    capacity = std::max<size_t>(1, capacity);

    Debug(Debug::INFO) << "Reorder buffer sizing: memory limit " << memoryLimit << " byte, reserved (fixed) "
                       << fixedMemory << " byte, budget " << budget << " byte, " << bytesPerResult
                       << " byte/result\n";
    Debug(Debug::INFO) << "Reorder buffer capacity: " << capacity << " results ("
                       << capacity * sizeof(ClusterResult) << " byte pre-allocated slots)\n";
    return capacity;
}

static void pushClusterResult(ClusterResult &&clusterResult) {
    const size_t idx = clusterResult.sequenceIdx;
    bool shouldNotifyClusterThread = false;
    {
        std::unique_lock<std::mutex> lock(clusterMutex);
        // Wait for this result's slot to free up. The next-in-order slot is always
        // free, so the producer the consumer is waiting on never blocks (deadlock-free).
        reorderSpaceCondition.wait(lock, [&] {
            return allCalculationsDone || idx < currentProcessPosition + reorderCapacity;
        });
        const size_t slot = idx % reorderCapacity;
        reorderSlots[slot] = std::move(clusterResult);   // O(1) vector move, no heap sift
        reorderFilled[slot] = 1;
        reorderBufferedCount++;
        shouldNotifyClusterThread = (idx == currentProcessPosition);
    }
    if (shouldNotifyClusterThread) {
        clusterCondition.notify_one();
    }
}

#ifdef RIBOSEEK
// a worker's results for a run of consecutive queries, under one lock (per-query locking became the bottleneck once
// the GPU decides the pairs and a query takes microseconds). Deadlock-free while the batch fits the reorder ring: the
// results are placed in increasing order, and the one the consumer waits for is never behind one waiting for space.
static void pushClusterResults(std::vector<ClusterResult> &results) {
    if (results.empty()) {
        return;
    }
    bool shouldNotifyClusterThread = false;
    {
        std::unique_lock<std::mutex> lock(clusterMutex);
        for (ClusterResult &r : results) {
            const size_t idx = r.sequenceIdx;
            reorderSpaceCondition.wait(lock, [&] {
                return allCalculationsDone || idx < currentProcessPosition + reorderCapacity;
            });
            const size_t slot = idx % reorderCapacity;
            reorderSlots[slot] = std::move(r);
            reorderFilled[slot] = 1;
            reorderBufferedCount++;
            shouldNotifyClusterThread = shouldNotifyClusterThread || (idx == currentProcessPosition);
        }
    }
    results.clear();
    if (shouldNotifyClusterThread) {
        clusterCondition.notify_one();
    }
}
#endif

static float parsePrecisionLib(const std::string &scoreFile, double targetSeqid, double targetCov, double targetPrecision) {
    std::stringstream in(scoreFile);
    std::string line;
    int intTargetSeqid = static_cast<int>((targetSeqid + 0.0001) * 100);
    int seqIdRest = (intTargetSeqid % 5);
    targetSeqid = static_cast<float>(intTargetSeqid - seqIdRest) / 100;
    targetCov = static_cast<float>(static_cast<int>((targetCov + 0.0001) * 10)) / 10;
    
    while (std::getline(in, line)) {
        std::vector<std::string> values = Util::split(line, " ");
        float cov = strtod(values[0].c_str(), NULL);
        float seqid = strtod(values[1].c_str(), NULL);
        float scorePerCol = strtod(values[2].c_str(), NULL);
        float precision = strtod(values[3].c_str(), NULL);
        if (MathUtil::AreSame(cov, targetCov) && MathUtil::AreSame(seqid, targetSeqid) && precision >= targetPrecision) {
            return scorePerCol;
        }
    }
    
    Debug(Debug::WARNING) << "Can not find any score per column for coverage "
                          << targetCov << " and sequence identity " << targetSeqid 
                          << ". No hit will be filtered.\n";
    return 0;
}

static void writeClustering(DBWriter *dbWriter, const std::pair<DBKeyType, DBKeyType> * results, size_t dbSize) {
    std::string resultString;
    resultString.reserve(1024 * 1024 * 1024);
    char buffer[32];
    DBKeyType previousRepresentativeKey = DB_KEY_INVALID;
    
    for (size_t i = 0; i < dbSize; i++) {
        DBKeyType currentRepresentativeKey = results[i].first;
        
        if (previousRepresentativeKey != currentRepresentativeKey) {
            if (previousRepresentativeKey != DB_KEY_INVALID) {
                dbWriter->writeData(resultString.c_str(), resultString.length(), previousRepresentativeKey);
            }
            resultString.clear();
            char *outPos = Itoa::u64toa_sse2(static_cast<uint64_t>(currentRepresentativeKey), buffer);
            resultString.append(buffer, (outPos - buffer - 1));
#ifdef RIBOSEEK
            if (assignedReverse != nullptr) {
                resultString.append("\t0");
            }
#endif
            resultString.push_back('\n');
        }
        
        DBKeyType memberKey = results[i].second;
#ifdef RIBOSEEK
        const bool memberRev = (memberKey & MEMBER_REV) != 0;
        memberKey &= ~static_cast<DBKeyType>(MEMBER_REV);
#endif
        if (memberKey != currentRepresentativeKey) {
            char *outPos = Itoa::u64toa_sse2(static_cast<uint64_t>(memberKey), buffer);
            resultString.append(buffer, (outPos - buffer - 1));
#ifdef RIBOSEEK
            if (assignedReverse != nullptr) {
                resultString.push_back('\t');
                resultString.push_back(memberRev ? '1' : '0');
            }
#endif
            resultString.push_back('\n');
        }
        
        previousRepresentativeKey = currentRepresentativeKey;
    }
    
    if (previousRepresentativeKey != DB_KEY_INVALID) {
        dbWriter->writeData(resultString.c_str(), resultString.length(), previousRepresentativeKey);
    }
}

static void (*clusterThreadFunc)(ClusterAssignment*) = nullptr;

void clusterThreadFuncSetcover(ClusterAssignment* assignedCluster) {
    while (true) {
        std::unique_lock<std::mutex> lock(clusterMutex);
        
        clusterCondition.wait(lock, [] {
            return reorderFilled[currentProcessPosition % reorderCapacity] != 0 ||
                   allCalculationsDone;
        });

        // 1) reorder buffer → setCoverCandidates
        while (reorderFilled[currentProcessPosition % reorderCapacity] != 0) {
            const size_t slot = currentProcessPosition % reorderCapacity;
            ClusterResult result = std::move(reorderSlots[slot]);
            reorderFilled[slot] = 0;
            reorderBufferedCount--;
            currentProcessPosition++;
            reorderSpaceCondition.notify_all();
            currentPrefSize = result.prefSize;

            if (result.memberIds.size() > 1) {
                SetCoverCandidate candidate;
                candidate.representativeId = result.representativeId;
                candidate.memberCount = result.memberIds.size();
                candidate.memberOffset = setCoverMemberPool.size();
                setCoverMemberPool.insert(setCoverMemberPool.end(),
                                          result.memberIds.begin(), result.memberIds.end());
                setCoverLiveMemberCount += candidate.memberCount;
                setCoverCandidates.push_back(candidate);
                std::push_heap(setCoverCandidates.begin(), setCoverCandidates.end(), setCoverComparator);
            }
        }

        // 2) assign candidates guaranteed to be the currently largest set
        while (setCoverCandidates.empty() == false &&
               (allCalculationsDone ||
                setCoverCandidates.front().memberCount > currentPrefSize)) {

            std::pop_heap(setCoverCandidates.begin(), setCoverCandidates.end(), setCoverComparator);
            SetCoverCandidate candidate = setCoverCandidates.back();
            setCoverCandidates.pop_back();
            setCoverLiveMemberCount -= candidate.memberCount;

            if (loadAssignedCluster(assignedCluster, candidate.representativeId) != DB_LOCAL_ID_INVALID) {
                continue;
            }

            // Drop already-assigned members, compacting the survivors in place
            // within the pool region [memberOffset, memberOffset + memberCount).
            DBLocalId *members = setCoverMemberPool.data() + candidate.memberOffset;
            size_t validCount = 0;
            for (size_t i = 0; i < candidate.memberCount; i++) {
                if (loadAssignedCluster(assignedCluster, MEMBER_ID(members[i])) == DB_LOCAL_ID_INVALID) {
                    members[validCount++] = members[i];
                }
            }

            if (validCount <= 1) {
                continue;
            }

            if (validCount != candidate.memberCount) {
                candidate.memberCount = validCount;
                setCoverLiveMemberCount += validCount;
                setCoverCandidates.push_back(candidate);
                std::push_heap(setCoverCandidates.begin(), setCoverCandidates.end(), setCoverComparator);
                continue;
            }

            for (size_t i = 0; i < candidate.memberCount; i++) {
                assignMember(assignedCluster, members[i], candidate.representativeId);
            }
        }

        // Compaction only touches consumer-private structures (setCoverCandidates,
        // setCoverMemberPool, setCoverLiveMemberCount), never shared state, so release
        // the mutex during the copy so worker threads can keep pushing results.
        lock.unlock();
        compactSetCoverMemberPool();
        lock.lock();

        if (allCalculationsDone &&
            reorderBufferedCount == 0 &&
            setCoverCandidates.empty()) {
            break;
        }
    }
}

void clusterThreadFuncGreedy(ClusterAssignment* assignedCluster) {
    while (true) {
        std::unique_lock<std::mutex> lock(clusterMutex);
        
        clusterCondition.wait(lock, [] {
            return reorderFilled[currentProcessPosition % reorderCapacity] != 0 ||
                   allCalculationsDone;
        });

        if (allCalculationsDone && reorderBufferedCount == 0) {
            break;
        }

        while (reorderFilled[currentProcessPosition % reorderCapacity] != 0) {
            const size_t slot = currentProcessPosition % reorderCapacity;
            ClusterResult result = std::move(reorderSlots[slot]);
            reorderFilled[slot] = 0;
            reorderBufferedCount--;
            currentProcessPosition++;
            reorderSpaceCondition.notify_all();

            if (loadAssignedCluster(assignedCluster, result.representativeId) != DB_LOCAL_ID_INVALID) {
                continue;
            }

            std::vector<DBLocalId> validMemberIds;
            validMemberIds.reserve(result.memberIds.size());
            for (DBLocalId memberId : result.memberIds) {
                if (loadAssignedCluster(assignedCluster, MEMBER_ID(memberId)) == DB_LOCAL_ID_INVALID) {
                    validMemberIds.push_back(memberId);
                }
            }

            if (validMemberIds.size() <= 1) {
                continue;
            }

            for (DBLocalId memberId : validMemberIds) {
                assignMember(assignedCluster, memberId, result.representativeId);
            }
        }
    }
}

int doAlign2clust(Parameters &par, DBWriter &resultWriter, DBReader<DBKeyType> &alnDbr, DBWriter *alnWriter) {
    DBReader<DBKeyType> *seqDbr = new DBReader<DBKeyType>(
        par.db1.c_str(), par.db1Index.c_str(), par.threads, 
        DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX
    );
    seqDbr->open(DBReader<DBKeyType>::SORT_BY_LENGTH);
 
    DBReader<DBKeyType> *cluDbr = nullptr;
    DBReader<DBKeyType> *cluSeqDbr = nullptr;
    if (par.filterCluDBFile.empty()== false && par.filterSeqDBFile.empty()== false) {
        std::string cluIndex = par.filterCluDBFile + ".index";
        cluDbr = new DBReader<DBKeyType>(
            par.filterCluDBFile.c_str(), cluIndex.c_str(), par.threads, 
            DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX
        );
        cluDbr->open(DBReader<DBKeyType>::LINEAR_ACCCESS);

        std::string cluSeqIndex = par.filterSeqDBFile + ".index";
        cluSeqDbr = new DBReader<DBKeyType>(
            par.filterSeqDBFile.c_str(), cluSeqIndex.c_str(), par.threads, 
            DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX
        );
            
        cluSeqDbr->open(DBReader<DBKeyType>::LINEAR_ACCCESS);
    } else if (par.filterCluDBFile.empty() != par.filterSeqDBFile.empty()) {
        Debug(Debug::ERROR)<< "Error: Both filterCluDBFile and filterSeqDBFile should be provided together.\n";
        EXIT(EXIT_FAILURE);
    }


    const size_t dbSize = seqDbr->getSize();
#ifdef RIBOSEEK
    const bool onTheFly = Parameters::isEqualDbtype(seqDbr->getDbtype(), Parameters::DBTYPE_NUCLEOTIDES)
                          && (DBReader<DBKeyType>::getExtendedDbtype(seqDbr->getDbtype()) & Parameters::DBTYPE_EXTENDED_DINUCLEOTIDE) != 0;
    const bool reversePref = Parameters::isEqualDbtype(alnDbr.getDbtype(), Parameters::DBTYPE_PREFILTER_REV_RES);
    if (onTheFly) {
        if (dbSize >= MEMBER_REV || seqDbr->getLastKey() >= MEMBER_REV) {
            Debug(Debug::ERROR) << "align2clust: too many sequences for the strand bit\n";
            EXIT(EXIT_FAILURE);
        }
        assignedReverse = new unsigned char[dbSize]();
        Debug(Debug::INFO) << "Nucleotide input: dinucleotide letters on the fly, both strands\n";
    }
#endif

    BaseMatrix *subMat = new SubstitutionMatrix(
        par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, 0.0
    );
    SubstitutionMatrix::FastMatrix fastMatrix = SubstitutionMatrix::createAsciiSubMat(*subMat);

    std::string libraryString = (par.covMode == Parameters::COV_MODE_BIDIRECTIONAL)
                                    ? getCovSeqidQscPercMinDiag()
                                    : getCovSeqidQscPercMinDiagTargetCov();
                                    
    float scorePerColThreshold = parsePrecisionLib(libraryString, par.seqIdThr, par.covThr, 0.99);
    Debug(Debug::INFO) << "Score per column threshold for filtering: " << scorePerColThreshold << "\n";
#ifdef RIBOSEEK
    // calibration: RIBOSEEK_A2C_SPC overrides the score-per-column gate; RIBOSEEK_A2C_DUMP=<prefix> writes one line
    // per pair that passes ungapped or reaches the gate to <prefix>.<1|2 (level)>.<thread>
    const char *spcEnv = getenv("RIBOSEEK_A2C_SPC");
    if (spcEnv != NULL) {
        scorePerColThreshold = strtof(spcEnv, NULL);
        Debug(Debug::INFO) << "Score per column threshold override: " << scorePerColThreshold << "\n";
    }
    // RIBOSEEK_A2C_GATE_EVAL=<E> / RIBOSEEK_A2C_GATE_BITS=<bits>: gate the banded alignment on the ungapped
    // alignment's E-value (<= E) and / or bit score (>= bits) instead of the score per column, which is calibrated on
    // proteins and dilutes local nucleotide hits by the full diagonal length
    const char *gateEvalEnv = getenv("RIBOSEEK_A2C_GATE_EVAL");
    const char *gateBitsEnv = getenv("RIBOSEEK_A2C_GATE_BITS");
    const double gateEval = (gateEvalEnv != NULL && *gateEvalEnv != '\0') ? strtod(gateEvalEnv, NULL) : -1.0;
    const int gateBits = (gateBitsEnv != NULL && *gateBitsEnv != '\0') ? atoi(gateBitsEnv) : -1;
    // RIBOSEEK_A2C_UNGAPPED_ONLY=1: accept a pair only on its ungapped alignment on the k-mer diagonal; no banded
    // alignment (level 1) and no Smith-Waterman of the filter-clu members (level 2)
    const char *ungappedOnlyEnv = getenv("RIBOSEEK_A2C_UNGAPPED_ONLY");
    const bool ungappedOnly = ungappedOnlyEnv != NULL && *ungappedOnlyEnv != '\0' && *ungappedOnlyEnv != '0';
    if (ungappedOnly) {
        Debug(Debug::INFO) << "Ungapped alignment only: no banded or Smith-Waterman alignment\n";
    }
    const bool ungappedGate = (gateEval >= 0 || gateBits >= 0);
    if (ungappedGate) {
        Debug(Debug::INFO) << "Banded alignment gate: ungapped";
        if (gateEval >= 0) Debug(Debug::INFO) << " E-value <= " << gateEval;
        if (gateBits >= 0) Debug(Debug::INFO) << " bit score >= " << gateBits;
        Debug(Debug::INFO) << " (score per column not used)\n";
    }
    const char *dumpEnv = getenv("RIBOSEEK_A2C_DUMP");
    const std::string dumpPrefix = (dumpEnv != NULL && *dumpEnv != '\0')
        ? std::string(dumpEnv) + (par.filterCluDBFile.empty() ? ".1" : ".2") : std::string();
#endif
    
    EvalueComputation evaluer(seqDbr->getAminoAcidDBSize(), subMat);
#ifdef RIBOSEEK
    // Nucleotide input (dinucleotides encoded on the fly): every E-value -- ungapped, banded, Smith-Waterman, and so
    // the -e check and the ungapped gate -- from riboseek's per-query MLP, as rnaalign computes it (same matrix, bit
    // factor 2 and gap costs; both strands searched; target GC histogram of this db). RIBOSEEK_A2C_KA=1 keeps the
    // ungapped Karlin-Altschul statistics of the base class.
    RnaEvalueComputation *rnaEvaluer = NULL;
    {
        const char *kaEnv = getenv("RIBOSEEK_A2C_KA");
        if (onTheFly && !(kaEnv != NULL && kaEnv[0] == '1')) {
            const double dbRes = (double) seqDbr->getAminoAcidDBSize();
            rnaEvaluer = new RnaEvalueComputation(seqDbr->getAminoAcidDBSize(), subMat, par.gapOpen.values.aminoacid(),
                                                  par.gapExtend.values.aminoacid(), true, false);
            bool precomputed = false;
            TargetGcStat st = TargetGcStat::forTarget(par.db1, seqDbr, dbRes, precomputed);
            if (st.empty()) {
                Debug(Debug::ERROR) << "align2clust: no A/C/G/U residues in " << par.db1 << " for the E-value model\n";
                EXIT(EXIT_FAILURE);
            }
            rnaEvaluer->setTargetGcHistogram(st.deriveHistogram(4, EvalueModel::R0_TARGET_LEN, dbRes));
            Debug(Debug::INFO) << "E-value: riboseek per-query sequence model, both strands, target GC "
                               << (precomputed ? "precomputed" : "sampled") << "\n";
        } else {
            Debug(Debug::INFO) << "E-value: ungapped Karlin-Altschul\n";
        }
    }
#endif
    int32_t xDrop = (MIN_SIZE * par.gapExtend.values.aminoacid() + par.gapOpen.values.aminoacid());
    
    ClusterAssignment *assignedCluster = new(std::nothrow) ClusterAssignment[dbSize];
    Util::checkAllocation(assignedCluster, "Can not allocate assignedCluster memory in Align2Clust");
    for (size_t i = 0; i < dbSize; ++i) {
        storeAssignedCluster(assignedCluster, i, DB_LOCAL_ID_INVALID);
    }

    int mode = par.clusteringMode;
    
    if (mode == Parameters::SET_COVER) {
        clusterThreadFunc = clusterThreadFuncSetcover;
        Debug(Debug::INFO) << "Using SET_COVER clustering mode\n";
    } else if (mode == Parameters::GREEDY || mode == Parameters::GREEDY_MEM) {
        clusterThreadFunc = clusterThreadFuncGreedy;
        Debug(Debug::INFO) << "Using GREEDY clustering mode\n";
    } else {
        Debug(Debug::ERROR) << "MMseqs2 align2clust doesn't support clustering mode: " << mode << "\n";
        delete[] assignedCluster;
        delete[] fastMatrix.matrix;
        delete[] fastMatrix.matrixData;
        delete subMat;
        seqDbr->close();
        delete seqDbr;
        return EXIT_FAILURE;
    }

    // Ring size = out-of-order window, sized from the memory budget (OOM-aware) and
    // capped by the result count. sequenceIdx runs over [0, endRange); every index
    // publishes exactly one result.
    const size_t align2clustResultCount = (mode == Parameters::SET_COVER) ? dbSize : alnDbr.getSize();
    const size_t reorderCapacityChosen = computeReorderCapacity(par, dbSize, mode, align2clustResultCount);
    {
        std::lock_guard<std::mutex> lock(clusterMutex);
        reorderCapacity = reorderCapacityChosen;
        reorderSlots.clear();
        reorderSlots.resize(reorderCapacity);
        reorderFilled.assign(reorderCapacity, 0);
        reorderBufferedCount = 0;
        setCoverCandidates.clear();
        setCoverCandidates.shrink_to_fit();
        setCoverMemberPool.clear();
        setCoverMemberPool.shrink_to_fit();
        setCoverLiveMemberCount = 0;
        currentProcessPosition = 0;
        currentPrefSize = 0;
        allCalculationsDone = false;
    }

    std::thread clusterThread(clusterThreadFunc, assignedCluster);
    
    Timer timer;
    timer.reset();
    PrefInfo *prefRepSizePair = nullptr;
    
    if (mode == Parameters::SET_COVER) {
        prefRepSizePair = new(std::nothrow) PrefInfo[dbSize];
        Util::checkAllocation(prefRepSizePair, "Can not allocate prefRepSizePair memory in ClusteringAlgorithms::execute");
        
#pragma omp parallel
        {
            int thread_idx = 0;
#ifdef OPENMP
            thread_idx = omp_get_thread_num();
#endif
#pragma omp for schedule(dynamic, 1000)
            for (size_t i = 0; i < seqDbr->getSize(); i++) {
                const DBKeyType clusterId = seqDbr->getDbKey(i);
                const size_t alnId = alnDbr.getId(clusterId);
                const char *data = alnDbr.getData(alnId, thread_idx);
                const size_t dataSize = alnDbr.getEntryLen(alnId);
                prefRepSizePair[i].id = seqDbr->getId(clusterId);
                prefRepSizePair[i].size = (*data == '\0') ? 1 : Util::countLines(data, dataSize);
            }
        }
        SORT_PARALLEL(prefRepSizePair, prefRepSizePair + dbSize, PrefInfo::compareBySizeAndId);
    }

#ifdef RIBOSEEK
    // profiling: phase times (db load = the Align2Clust total minus the phases) and alignment counts
    Debug(Debug::INFO) << "Align2clust phase set-cover order: " << timer.lap() << "\n";
#endif
    timer.reset();

#ifdef RIBOSEEK
    // RIBOSEEK_A2C_GPU=0 turns it off: with a GPU, every first-level pair is decided before the loop (a2cGpuStage);
    // the loop then skips the rejected pairs, takes the accepted ones and aligns only the banded ones (and checks
    // filter-clu members) on the CPU. Same decisions as the CPU path.
    std::unique_ptr<A2cGpuRun> a2cRun;
    std::vector<int32_t> a2cGpuDbg;
    const char *gpuCheckDumpEnv = getenv("RIBOSEEK_A2C_GPU_CHECK_DUMP");
    {
        const char *gpuEnv = getenv("RIBOSEEK_A2C_GPU");
        std::string why;
        if (gpuEnv != NULL && *gpuEnv == '0') why = "RIBOSEEK_A2C_GPU=0";
        else if (A2cGpu::available() == false) why = "no GPU";
        else if (onTheFly == false) why = "not a dinucleotide on-the-fly input";
        else if (mode != Parameters::SET_COVER) why = "greedy clustering";
        else if (alnWriter != nullptr) why = "alignment output";
        else if (dumpPrefix.empty() == false) why = "RIBOSEEK_A2C_DUMP";
        else if (ungappedGate) why = "ungapped E-value / bit gate";
        else {
            std::vector<size_t> order(dbSize);
            for (size_t i = 0; i < dbSize; i++) order[i] = alnDbr.getId(seqDbr->getDbKey(prefRepSizePair[i].id));
            a2cRun.reset(new A2cGpuRun);
            a2cRun->dbg = (gpuCheckDumpEnv != NULL && *gpuCheckDumpEnv != '\0') ? &a2cGpuDbg : NULL;
            why = a2cGpuStage(seqDbr, alnDbr, reversePref, subMat, fastMatrix, evaluer, rnaEvaluer, par,
                              scorePerColThreshold, ungappedOnly, xDrop, order, *a2cRun);
        }
        if (why.empty() == false) {
            if (a2cRun) a2cRun->join();
            a2cRun.reset();
            Debug(Debug::INFO) << "Align2clust GPU pair decisions: off (" << why << ")\n";
        }
        timer.reset();
    }
    const bool cluFilter = par.filterCluDBFile.empty() == false && par.filterSeqDBFile.empty() == false;
    // RIBOSEEK_A2C_GPU_CHECK=1: every pair whose banded alignment the GPU decided is aligned on the CPU too (without
    // the assigned-target shortcuts) and the two verdicts tallied
    const char *gpuCheckEnv = getenv("RIBOSEEK_A2C_GPU_CHECK");
    const bool gpuCheck = gpuCheckEnv != NULL && *gpuCheckEnv != '\0' && *gpuCheckEnv != '0' && a2cRun;
    std::atomic<size_t> chkBoth(0), chkGpuOnly(0), chkCpuOnly(0), chkNeither(0);
    FILE *gpuCheckDump = (gpuCheck && gpuCheckDumpEnv != NULL && *gpuCheckDumpEnv != '\0') ? fopen(gpuCheckDumpEnv, "w") : NULL;
    std::mutex gpuCheckDumpMutex;
    std::atomic<size_t> a2cPairs(0), a2cBanded(0), a2cElemUng(0), a2cElemSW(0);
#define A2C_COUNT(c) (++(c))
#else
#define A2C_COUNT(c)
#endif
    size_t endRange = (mode == Parameters::SET_COVER) ? dbSize : alnDbr.getSize();
    unsigned int swMode = Alignment::initSWMode(par.alignmentMode, par.covThr, par.seqIdThr);
    Debug::Progress progress(endRange);
    size_t db_maxseqlen = (cluSeqDbr != nullptr)
        ? std::max(seqDbr->getMaxSeqLen(), cluSeqDbr->getMaxSeqLen())
        : seqDbr->getMaxSeqLen();
#pragma omp parallel
    {
        unsigned int threadIdx = 0;
#ifdef OPENMP
        threadIdx = (unsigned int) omp_get_thread_num();
#endif
#ifdef RIBOSEEK
        // per-thread copy carrying the current query's MLP features (no-op hook when rnaEvaluer is NULL)
        EvalueComputation threadEvaluer(evaluer);
        A2cRnaEvalue rnaCtx;
        rnaCtx.rna = rnaEvaluer; rnaCtx.gc = 0.5; rnaCtx.len = 1; rnaCtx.het = 0;
        std::vector<char> isGcBuf;
        if (rnaEvaluer != NULL) {
            threadEvaluer.setEvalueHook(a2cRnaEvalue, &rnaCtx);
        }
#define A2C_EVALUER (&threadEvaluer)
        size_t cntPairs = 0, cntBanded = 0, cntElemUng = 0, cntElemSW = 0;
#else
#define A2C_EVALUER (&evaluer)
#endif
        Matcher matcher(Parameters::DBTYPE_AMINO_ACIDS, db_maxseqlen, subMat, A2C_EVALUER, 
                       par.compBiasCorrection, par.compBiasCorrectionScale, 
                       par.gapOpen.values.aminoacid(), par.gapExtend.values.aminoacid(), 
                       0.0, par.zdrop);
        Sequence query(db_maxseqlen, Parameters::DBTYPE_AMINO_ACIDS, subMat, 0, false, par.compBiasCorrection);
        Sequence target(db_maxseqlen, Parameters::DBTYPE_AMINO_ACIDS, subMat, 0, false, par.compBiasCorrection);
        Sequence element(db_maxseqlen, Parameters::DBTYPE_AMINO_ACIDS, subMat, 0, false, par.compBiasCorrection);
        BlockAligner blockAligner(Parameters::DBTYPE_AMINO_ACIDS, db_maxseqlen, subMat, &fastMatrix, 
                                 A2C_EVALUER, par.compBiasCorrection, par.compBiasCorrectionScale, 
                                 -par.gapOpen.values.aminoacid(), -par.gapExtend.values.aminoacid());
        std::vector<std::pair<DBKeyType, unsigned short>> targetsWithDiagonal;
        targetsWithDiagonal.reserve(1000);
#ifdef RIBOSEEK
        std::vector<char> targetsReverse;
        std::string rcTarget, rcElement, encQuery, encTarget, encElement;
#endif

        const bool includeAlignFiles = (alnWriter != nullptr);
        std::string alnResultBuffer;
        // Staged member alignments; flushed only if the allpass-gate fully passes.
        std::string pendingMemberAln;
        std::vector<char> alnLineBuffer;
        if (includeAlignFiles) {
            alnLineBuffer.resize(1024 + 32768 * 4);
        }
#ifdef RIBOSEEK
        // outcome: U ungapped pass, g below the gate, x no ungapped hit, n no 3-match anchor, f banded failed,
        // P / R gapped passes / fails the criteria
        FILE *dumpFile = NULL;
        std::string dumpBuf;
        if (dumpPrefix.empty() == false) {
            const std::string dumpName = dumpPrefix + "." + SSTR(threadIdx);
            dumpFile = fopen(dumpName.c_str(), "w");
            if (dumpFile == NULL) {
                Debug(Debug::ERROR) << "Can not open " << dumpName << "\n";
                EXIT(EXIT_FAILURE);
            }
        }
        auto dumpPair = [&](char outcome, const BlockAligner::UngappedAln_res &u, size_t qL, size_t tL,
                            double gEval, float gId, float gQcov, float gTcov) {
            char line[256];
            int n = snprintf(line, sizeof(line), "%c\t%zu\t%zu\t%d\t%d\t%d\t%.3g\t%.3f\t%.3f\t%.3g\t%.3f\t%.3f\t%.3f\n",
                             outcome, qL, tL, u.score, u.diagonalLen, u.alnLen, u.eval, u.qcov, u.tcov,
                             gEval, gId, gQcov, gTcov);
            dumpBuf.append(line, n);
            if (dumpBuf.size() > (1 << 20)) {
                fwrite(dumpBuf.data(), 1, dumpBuf.size(), dumpFile);
                dumpBuf.clear();
            }
        };
#endif

#ifdef RIBOSEEK
        // runs of consecutive queries per worker, their results handed over together (pushClusterResults)
        std::vector<ClusterResult> pendingResults;
        const size_t pushBatch = (reorderCapacity >= static_cast<size_t>(64) * 1024) ? 64 : 1;
#define A2C_PUSH(r) pendingResults.push_back(r)
#pragma omp for schedule(dynamic, 1) nowait
        for (size_t c = 0; c < (endRange + pushBatch - 1) / pushBatch; c++) {
        for (size_t i = c * pushBatch; i < std::min(endRange, (c + 1) * pushBatch); i++) {
#else
#define A2C_PUSH(r) pushClusterResult(r)
#pragma omp for schedule(dynamic, 1) nowait
        for (size_t i = 0; i < endRange; i++) {
#endif
            progress.updateProgress();
            ClusterResult clusterResult;
            clusterResult.sequenceIdx = i;
            targetsWithDiagonal.clear();
#ifdef RIBOSEEK
            targetsReverse.clear();
#endif
            if (includeAlignFiles) {
                alnResultBuffer.clear();
            }

            size_t representativeId;
            DBKeyType queryKey;

            if (mode == Parameters::SET_COVER) {
                representativeId = prefRepSizePair[i].id;
                queryKey = seqDbr->getDbKey(representativeId);
                clusterResult.prefSize = prefRepSizePair[i].size;   // precomputed in the prefix pass
            } else { // GREEDY || GREEDY_MEM
                queryKey = seqDbr->getDbKey(i);
                representativeId = seqDbr->getId(queryKey);
                clusterResult.prefSize = 0;                         // greedy has no currentPrefSize gate
            }
            clusterResult.representativeId = representativeId;

            // Representative already assigned to another cluster: this cluster is discarded
            // by the cluster thread anyway, so skip parsing and aligning it entirely. prefSize
            // is already set (precomputed for set-cover), so the currentPrefSize gate stays
            // correct.
            if (loadAssignedCluster(assignedCluster, representativeId) != DB_LOCAL_ID_INVALID) {
                A2C_PUSH(std::move(clusterResult));
                continue;
            }

            const size_t alignmentId = alnDbr.getId(queryKey);
            char *alignmentData = alnDbr.getData(alignmentId, threadIdx);
#ifdef RIBOSEEK
            // this query's GPU decisions, one per prefilter line (set-cover keeps every line), once classified
            const uint8_t *gpuCls = NULL;
            if (a2cRun) {
                a2cRun->wait(i);
                gpuCls = a2cRun->cls.data() + a2cRun->start[i];
            }
#endif
            size_t queryId = representativeId;
            char *querySequence = seqDbr->getData(queryId, threadIdx);
            size_t queryLength = seqDbr->getSeqLen(queryId);
#ifdef RIBOSEEK
            if (onTheFly) {
                if (rnaEvaluer != NULL) {
                    a2cQueryFeatures(rnaCtx, querySequence, queryLength, isGcBuf);
                }
                encodeDinuc(querySequence, queryLength, encQuery);
                querySequence = &encQuery[0];
            }
#endif
            query.mapSequence(queryId, queryKey, querySequence, queryLength);
#ifdef RIBOSEEK
            // the aligners are set up for a query only once one of its targets needs them: after a filtered prefilter
            // most queries have no target besides themselves, and the per-query setup (query profiles with their
            // composition-bias correction) took ~40% of the alignment loop when done for every query
            bool blockReady = false, matcherReady = false;
#else
            blockAligner.initQuery(&query);
            matcher.initQuery(&query);
#endif

            size_t prefSize = 0;
            while (*alignmentData != '\0') {
                hit_t hit = QueryMatcher::parsePrefilterHit(alignmentData);
                if (mode == Parameters::SET_COVER) {
                    targetsWithDiagonal.push_back(std::make_pair(hit.seqId, hit.diagonal));
#ifdef RIBOSEEK
                    targetsReverse.push_back(reversePref && hit.prefScore < 0);
#endif
                } else {
                    const size_t targetId = seqDbr->getId(hit.seqId);
                    if (loadAssignedCluster(assignedCluster, targetId) == DB_LOCAL_ID_INVALID) {
                            targetsWithDiagonal.push_back(std::make_pair(hit.seqId, hit.diagonal));
#ifdef RIBOSEEK
                            targetsReverse.push_back(reversePref && hit.prefScore < 0);
#endif
                    }
                }
                alignmentData = Util::skipLine(alignmentData);
                prefSize++;
            }
            clusterResult.prefSize = prefSize;   // exact parsed count for the aligned path

            for (size_t targetIdx = 0; targetIdx < targetsWithDiagonal.size(); targetIdx++) {
                // Representative assigned meanwhile: the cluster thread discards clusters
                // whose representative is assigned, so this result (partial or empty) is
                // never used; stop aligning the rest. Safe in set-cover too: prefSize is
                // already fully counted, so this is just the k-th-target form of the
                // (k=0) rep-skip above.
                if (loadAssignedCluster(assignedCluster, representativeId) != DB_LOCAL_ID_INVALID) {
                    break;
                }

                const DBKeyType targetKey = targetsWithDiagonal[targetIdx].first;
                const unsigned short diagonal = targetsWithDiagonal[targetIdx].second;
                const size_t targetId = seqDbr->getId(targetKey);

                const bool isIdentity = (queryKey == targetKey);
                if (isIdentity) {
                    clusterResult.memberIds.push_back(queryId);
                    if (includeAlignFiles) {
                        // Identity hit: no alignment needed. mmseqs forces coverage/seqId to
                        // 1.0 for identity (see Alignment.cpp), so emit a full-length self
                        // record directly instead of running Smith-Waterman.
                        std::string backtrace = par.addBacktrace ? std::string(query.L, 'M') : std::string();
                        Matcher::result_t selfResult(queryKey, query.L, 1.0f, 1.0f, 1.0f, 0.0,
                            query.L, 0, query.L - 1, query.L, 0, query.L - 1, query.L, backtrace);
                        appendAlignmentResult(alnResultBuffer, alnLineBuffer.data(), selfResult, par.addBacktrace);
                    }
                    continue;
                }

                // Skip the (expensive) alignment if the target was assigned meanwhile.
                // Safe in set-cover too: an assigned target is monotonic, so it would be
                // dropped by the cluster thread's re-evaluation anyway.
                if (loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID) {
                    continue;
                }
#ifdef RIBOSEEK
                if (gpuCls != NULL) {
                    const uint8_t decision = gpuCls[targetIdx];
                    if (gpuCheck && (decision == A2cGpu::BANDED_ACCEPT || decision == A2cGpu::BANDED_REJECT)) {
                        // the CPU's verdict on the same pair: ungapped alignment, 3-match seed, banded alignment
                        char *tSeq = seqDbr->getData(targetId, threadIdx);
                        size_t tLen = seqDbr->getSeqLen(targetId);
                        if (targetsReverse[targetIdx] != 0) {
                            reverseComplementRaw(tSeq, tLen, rcTarget);
                            tSeq = &rcTarget[0];
                        }
                        encodeDinuc(tSeq, tLen, encTarget);
                        tSeq = &encTarget[0];
                        target.mapSequence(targetId, targetKey, tSeq, tLen);
                        if (blockReady == false) {
                            blockAligner.initQuery(&query);
                            blockReady = true;
                        }
                        const BlockAligner::UngappedAln_res u = blockAligner.ungappedAlign(&target, diagonal);
                        bool cpuAccept = false;
                        for (int b = 0; b <= u.alnLen - 3; ++b) {
                            const int qp = u.qStart + b, tp = u.tStart + b;
                            if (querySequence[qp] == tSeq[tp] && querySequence[qp + 1] == tSeq[tp + 1] && querySequence[qp + 2] == tSeq[tp + 2]) {
                                std::string bt;
                                s_align g = blockAligner.bandedalign(&target, qp + 1, tp + 1, bt, xDrop, par.covThr, par.covMode);
                                if (g.evalue >= 0 && bt.empty() == false) {
                                    const unsigned int ids = Matcher::countNucIdentities(query.numSequence, target.numSequence,
                                        g.qStartPos1, g.dbStartPos1, bt, subMat->num2firstnuc, subMat->firstnucAny);
                                    Matcher::result_t r(targetKey, g.score1, g.qCov, g.tCov,
                                        Util::computeSeqId(par.seqIdMode, ids, query.L, tLen, bt.size()), g.evalue, bt.size(),
                                        g.qStartPos1, g.qEndPos1, query.L, g.dbStartPos1, g.dbEndPos1, tLen, bt);
                                    cpuAccept = Alignment::checkCriteria(r, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr);
                                }
                                break;
                            }
                        }
                        const bool gpuAccept = decision == A2cGpu::BANDED_ACCEPT;
                        (gpuAccept ? (cpuAccept ? chkBoth : chkGpuOnly) : (cpuAccept ? chkCpuOnly : chkNeither))++;
                        if (gpuAccept != cpuAccept && gpuCheckDump != NULL) {
                            // the CPU alignment of a disagreement: its path's largest distance from the seed diagonal
                            std::string bt;
                            int qp = -1, tp = -1;
                            for (int b = 0; b <= u.alnLen - 3; ++b) {
                                if (querySequence[u.qStart + b] == tSeq[u.tStart + b] && querySequence[u.qStart + b + 1] == tSeq[u.tStart + b + 1] &&
                                    querySequence[u.qStart + b + 2] == tSeq[u.tStart + b + 2]) { qp = u.qStart + b + 1; tp = u.tStart + b + 1; break; }
                            }
                            s_align g = blockAligner.bandedalign(&target, qp, tp, bt, xDrop, par.covThr, par.covMode);
                            int off = 0, maxOff = 0, minOff = 0, nI = 0, nD = 0;
                            for (char op : bt) {
                                if (op == 'I') { off--; nI++; } else if (op == 'D') { off++; nD++; }
                                maxOff = std::max(maxOff, off); minOff = std::min(minOff, off);
                            }
                            // the CPU's forward and backward extensions separately, beside the GPU's
                            std::string btF, btB;
                            s_align gf = blockAligner.bandedalignForward(&target, qp, tp, btF, xDrop);
                            s_align gb = (qp > 0 && tp > 0) ? blockAligner.bandedalignBackward(&target, qp, tp, btB, xDrop) : s_align();
                            const int32_t *gd = a2cGpuDbg.empty() ? NULL : a2cGpuDbg.data() + (a2cRun->start[i] + targetIdx) * A2cGpu::DEBUG_INTS;
                            char line[768];
                            int len = snprintf(line, sizeof line, "%c\t%zu\t%zu\t%d\t%d\t%d\t%d\t%d\t%d\t%zu\t%d\t%d\t%d\t%d\t%.3g\t%.3f\t%.3f"
                                               "\tCPU fw %d %d %d bw %d %d %d\tGPU seed %d %d fw %d %d %d bw %d %d %d raw %d len %d ids %d\t%u\t%u\n",
                                               gpuAccept ? 'G' : 'C', (size_t) query.L, tLen, qp, tp, g.qStartPos1, g.qEndPos1,
                                               g.dbStartPos1, g.dbEndPos1, bt.size(), nI, nD, minOff, maxOff, g.evalue, g.qCov, g.tCov,
                                               (int) gf.score1, gf.qEndPos1 - qp + 1, gf.dbEndPos1 - tp + 1,
                                               (int) gb.score1, (qp + 1) - gb.qStartPos1, (tp + 1) - gb.dbStartPos1,
                                               gd ? gd[0] : -1, gd ? gd[1] : -1, gd ? gd[2] : 0, gd ? gd[3] : 0, gd ? gd[4] : 0,
                                               gd ? gd[5] : 0, gd ? gd[6] : 0, gd ? gd[7] : 0, gd ? gd[8] : 0, gd ? gd[9] : 0, gd ? gd[10] : 0,
                                               (unsigned) queryKey, (unsigned) targetKey);
                            std::lock_guard<std::mutex> lock(gpuCheckDumpMutex);
                            fwrite(line, 1, len, gpuCheckDump);
                        }
                    }
                    if (decision == A2cGpu::REJECT || decision == A2cGpu::BANDED_REJECT) {
                        continue;
                    }
                    if ((decision == A2cGpu::ACCEPT || decision == A2cGpu::BANDED_ACCEPT) && cluFilter == false) {
                        A2C_COUNT(cntPairs);
                        clusterResult.memberIds.push_back(targetId | (targetsReverse[targetIdx] ? MEMBER_REV : 0));
                        continue;
                    }
                    // BANDED (left to the CPU), or accepted with filter-clu members to check: the CPU path below
                }
#endif

                char *targetSequence = seqDbr->getData(targetId, threadIdx);
                size_t targetLength = seqDbr->getSeqLen(targetId);
#ifdef RIBOSEEK
                const bool targetRev = targetsReverse[targetIdx] != 0;
                const DBLocalId memberStrand = targetRev ? MEMBER_REV : 0;
                if (targetRev) {
                    reverseComplementRaw(targetSequence, targetLength, rcTarget);
                    targetSequence = &rcTarget[0];
                }
                if (onTheFly) {
                    encodeDinuc(targetSequence, targetLength, encTarget);
                    targetSequence = &encTarget[0];
                }
#endif
                target.mapSequence(targetId, targetKey, targetSequence, targetLength);

                if (Util::canBeCovered(par.covThr, par.covMode, query.L, target.L) == false) {
                    continue;
                }
#ifdef RIBOSEEK
                if (blockReady == false) {
                    blockAligner.initQuery(&query);
                    blockReady = true;
                }
#endif

                A2C_COUNT(cntPairs);
                BlockAligner::UngappedAln_res ungappedAlignment = blockAligner.ungappedAlign(&target, diagonal); 
                
                bool hasEvalue = (ungappedAlignment.eval <= par.evalThr);
                bool hasAlnLen = (ungappedAlignment.alnLen >= par.alnLenThr);
                bool hasCoverage = Util::hasCoverage(par.covThr, par.covMode, ungappedAlignment.qcov, ungappedAlignment.tcov);
                float seqId = 0;
                
                if (hasEvalue) {    
                    int identicalCount = 0;
                    for (int q = ungappedAlignment.qStart; q <= ungappedAlignment.qEnd; q++) {
                        char queryLetter = querySequence[q] & static_cast<unsigned char>(~0x20);
                        char targetLetter = targetSequence[ungappedAlignment.tStart + (q - ungappedAlignment.qStart)] & static_cast<unsigned char>(~0x20);
                        identicalCount += (queryLetter == targetLetter) ? 1 : 0;
                    }
#ifdef RIBOSEEK
                    // dinucleotide alphabet: count nucleotide identities instead
                    int ntIds = countNucIdentitiesUngapped(querySequence, targetSequence,
                                                           ungappedAlignment.qStart, ungappedAlignment.qEnd,
                                                           ungappedAlignment.tStart, subMat);
                    if (ntIds >= 0) {
                        identicalCount = ntIds;
                    }
#endif
                    seqId = Util::computeSeqId(par.seqIdMode, identicalCount, query.L, target.L, ungappedAlignment.alnLen);
                }
                
                bool hasSeqId = seqId >= (par.seqIdThr - std::numeric_limits<float>::epsilon());
                if (loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID) continue;

                if (hasAlnLen && hasCoverage && hasSeqId && hasEvalue) {
                    if (loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID) continue;
#ifdef RIBOSEEK
                    if (dumpFile != NULL) {
                        dumpPair('U', ungappedAlignment, query.L, target.L, ungappedAlignment.eval, seqId,
                                 ungappedAlignment.qcov, ungappedAlignment.tcov);
                    }
#endif
                    if (par.filterCluDBFile.empty()== false && par.filterSeqDBFile.empty()== false){
                        // check all the member from filtering file
                        const size_t cluId = cluDbr->getId(targetKey);
                        char *cluData = cluDbr->getData(cluId, threadIdx);
                        const size_t cluDataSize = cluDbr->getEntryLen(cluId);
                        size_t numClu = Util::countLines(cluData, cluDataSize);
                        bool allpass = true;
                        char buffer[1024];
                        if (includeAlignFiles) {
                            pendingMemberAln.clear();
                        }
                        if (numClu > 1) { // if not singleton
                            while (*cluData != '\0') {
                                Util::parseKey(cluData, buffer);

                                const DBKeyType elementKey = Util::fast_atoi<DBKeyType>(buffer);
                                if (elementKey == targetKey) {
                                    cluData = Util::skipLine(cluData);
                                    continue;
                                }
                                const size_t elementId = cluSeqDbr->getId(elementKey);
                                char *elementSequence = cluSeqDbr->getData(elementId, threadIdx);
                                size_t elementLength = cluSeqDbr->getSeqLen(elementId);
#ifdef RIBOSEEK
                                // the element's strand to the query: its strand to the target (level-1 column) and the target's to the query
                                if (lineIsReverse(cluData) != targetRev) {
                                    reverseComplementRaw(elementSequence, elementLength, rcElement);
                                    elementSequence = &rcElement[0];
                                }
                                if (onTheFly) {
                                    encodeDinuc(elementSequence, elementLength, encElement);
                                    elementSequence = &encElement[0];
                                }
#endif
                                short elementDiagonal = diagonal;
                                
                                // 1. ungapped alignment
                                element.mapSequence(elementId, elementKey, elementSequence, elementLength);
                                if (Util::canBeCovered(par.covThr, par.covMode, query.L, element.L) == false) {
                                    allpass = false;
                                    break;
                                }
                                A2C_COUNT(cntElemUng);
                                BlockAligner::UngappedAln_res elementUngappedAlignment = blockAligner.ungappedAlign(&element, elementDiagonal);
                                
                                // 2. check the criteria
                                bool elementHasEvalue = (elementUngappedAlignment.eval <= par.evalThr);
                                bool elementHasAlnLen = (elementUngappedAlignment.alnLen >= par.alnLenThr);
                                bool elementHasCoverage = Util::hasCoverage(par.covThr, par.covMode, elementUngappedAlignment.qcov, elementUngappedAlignment.tcov);
                                int elementIdenticalCount = 0;
                                for (int q = elementUngappedAlignment.qStart; q <= elementUngappedAlignment.qEnd; q++) {
                                    char queryLetter = querySequence[q] & static_cast<unsigned char>(~0x20);
                                    char elementLetter = elementSequence[elementUngappedAlignment.tStart + (q - elementUngappedAlignment.qStart)] & static_cast<unsigned char>(~0x20);
                                    elementIdenticalCount += (queryLetter == elementLetter) ? 1 : 0;
                                }
#ifdef RIBOSEEK
                                // dinucleotide alphabet: count nucleotide identities instead
                                int elementNtIds = countNucIdentitiesUngapped(querySequence, elementSequence,
                                                                             elementUngappedAlignment.qStart,
                                                                             elementUngappedAlignment.qEnd,
                                                                             elementUngappedAlignment.tStart, subMat);
                                if (elementNtIds >= 0) {
                                    elementIdenticalCount = elementNtIds;
                                }
#endif
                                float elementSeqId = Util::computeSeqId(par.seqIdMode, elementIdenticalCount, query.L, elementLength, elementUngappedAlignment.alnLen);
                                bool elementHasSeqId = elementSeqId >= (par.seqIdThr - std::numeric_limits<float>::epsilon());
                                
                                if (!(elementHasAlnLen && elementHasCoverage && elementHasSeqId && elementHasEvalue)) {
#ifdef RIBOSEEK
                                    if (ungappedOnly) {
                                        allpass = false;
                                        break;
                                    }
#endif
                                    // 3. gapped alignment
                                    A2C_COUNT(cntElemSW);
#ifdef RIBOSEEK
                                    if (matcherReady == false) {
                                        matcher.initQuery(&query);
                                        matcherReady = true;
                                    }
#endif
                                    Matcher::result_t res_element = matcher.getSWResult(&element, static_cast<int>(elementDiagonal), false, par.covMode, par.covThr, par.evalThr,
                                                                        swMode, par.seqIdMode, false);
                                    if (Alignment::checkCriteria(res_element, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr) == false) {
                                        allpass = false;
                                        break;
                                    }
                                    // stage member alignment (flushed only if allpass holds)
                                    if (includeAlignFiles) {
                                        appendAlignmentResult(pendingMemberAln, alnLineBuffer.data(), res_element, par.addBacktrace);
                                    }
                                } else if (includeAlignFiles) {
                                    // member passed ungapped: gap-free (all 'M') record
                                    std::string elementBacktrace = par.addBacktrace ? std::string(elementUngappedAlignment.alnLen, 'M') : std::string();
                                    Matcher::result_t elementResult(elementKey, elementUngappedAlignment.score, elementUngappedAlignment.qcov,
                                        elementUngappedAlignment.tcov, elementSeqId, elementUngappedAlignment.eval, elementUngappedAlignment.alnLen,
                                        elementUngappedAlignment.qStart, elementUngappedAlignment.qEnd, query.L,
                                        elementUngappedAlignment.tStart, elementUngappedAlignment.tEnd, elementLength, elementBacktrace);
                                    appendAlignmentResult(pendingMemberAln, alnLineBuffer.data(), elementResult, par.addBacktrace);
                                }
                                cluData = Util::skipLine(cluData);
                            }
                        }
                        if (allpass == false) {
                            continue;
                        }
                    }
                    if (includeAlignFiles) {
                        std::string backtrace = par.addBacktrace ? std::string(ungappedAlignment.alnLen, 'M') : std::string();
                        Matcher::result_t ungappedResult(targetKey, ungappedAlignment.score, ungappedAlignment.qcov,
                            ungappedAlignment.tcov, seqId, ungappedAlignment.eval, ungappedAlignment.alnLen,
                            ungappedAlignment.qStart, ungappedAlignment.qEnd, query.L,
                            ungappedAlignment.tStart, ungappedAlignment.tEnd, targetLength, backtrace);
                        appendAlignmentResult(alnResultBuffer, alnLineBuffer.data(), ungappedResult, par.addBacktrace);
                        // flush staged member alignments (empty unless filter gate ran)
                        alnResultBuffer += pendingMemberAln;
                    }
#ifdef RIBOSEEK
                    clusterResult.memberIds.push_back(targetId | memberStrand);
#else
                    clusterResult.memberIds.push_back(targetId);
#endif
                    continue;
                }

                float currentScorePerCol = static_cast<float>(ungappedAlignment.score) / static_cast<float>(ungappedAlignment.diagonalLen);
#ifdef RIBOSEEK
                const bool belowGate = ungappedOnly || (ungappedGate
                    ? ((gateEval >= 0 && ungappedAlignment.eval > gateEval) || (gateBits >= 0 && ungappedAlignment.bitScore < gateBits))
                    : (currentScorePerCol < scorePerColThreshold));
                if (belowGate) {
#else
                if (currentScorePerCol < scorePerColThreshold) {
#endif
#ifdef RIBOSEEK
                    if (dumpFile != NULL) dumpPair('g', ungappedAlignment, query.L, target.L, -1, 0, 0, 0);
#endif
                    continue;
                }
                
                int alignmentLength = ungappedAlignment.alnLen;
                int queryStartPos = ungappedAlignment.qStart;
                int targetStartPos = ungappedAlignment.tStart;
                int newQueryStartPos = queryStartPos;
                int newTargetStartPos = targetStartPos;
                
                if (queryStartPos == -1 || targetStartPos == -1 || alignmentLength < 3) {
#ifdef RIBOSEEK
                    if (dumpFile != NULL) dumpPair('x', ungappedAlignment, query.L, target.L, -1, 0, 0, 0);
#endif
                    continue;
                }

                if (loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID) continue;

                bool foundConsecutiveMatchSeed = false;
                for (int blockIdx = 0; blockIdx <= alignmentLength - 3; ++blockIdx) {
                    int queryPos = queryStartPos + blockIdx;
                    int targetPos = targetStartPos + blockIdx;
                    
                    if (querySequence[queryPos] == targetSequence[targetPos] &&
                        querySequence[queryPos + 1] == targetSequence[targetPos + 1] &&
                        querySequence[queryPos + 2] == targetSequence[targetPos + 2]) {
                        newQueryStartPos = queryPos + 1; 
                        newTargetStartPos = targetPos + 1;
                        foundConsecutiveMatchSeed = true;
                        break;
                    }
                }
                
                if (foundConsecutiveMatchSeed) {
                    std::string gappedBacktrace;

                    A2C_COUNT(cntBanded);
                    s_align gappedAlignment = blockAligner.bandedalign(&target, newQueryStartPos, newTargetStartPos,
                                                                       gappedBacktrace, xDrop, par.covThr, par.covMode);
                    // bandedalign reports failure as evalue < 0 with an empty backtrace, and the
                    // default seq-id mode divides by the alignment length
                    if (gappedAlignment.evalue < 0 || gappedBacktrace.empty()) {
#ifdef RIBOSEEK
                        if (dumpFile != NULL) dumpPair('f', ungappedAlignment, query.L, target.L, -1, 0, 0, 0);
#endif
                        continue;
                    }
                    unsigned int gappedAlnLength = gappedBacktrace.size();
                    unsigned int gappedIdCnt = gappedAlignment.identicalAACnt;
#ifdef RIBOSEEK
                    // dinucleotide alphabet: count nucleotide identities instead
                    if (subMat->num2firstnuc != NULL) {
                        gappedIdCnt = Matcher::countNucIdentities(query.numSequence, target.numSequence,
                                                                 gappedAlignment.qStartPos1,
                                                                 gappedAlignment.dbStartPos1,
                                                                 gappedBacktrace, subMat->num2firstnuc,
                                                                 subMat->firstnucAny);
                    }
#endif
                    double gappedSeqId = Util::computeSeqId(par.seqIdMode, gappedIdCnt, 
                                                           query.L, targetLength, gappedAlnLength);
                    Matcher::result_t result = Matcher::result_t(
                        targetKey, gappedAlignment.score1, gappedAlignment.qCov, gappedAlignment.tCov, 
                        gappedSeqId, gappedAlignment.evalue, gappedAlnLength,
                        gappedAlignment.qStartPos1, gappedAlignment.qEndPos1, query.L, 
                        gappedAlignment.dbStartPos1, gappedAlignment.dbEndPos1, targetLength, gappedBacktrace
                    );
#ifdef RIBOSEEK
                    if (dumpFile != NULL) {
                        const bool gappedPass = Alignment::checkCriteria(result, isIdentity, par.evalThr, par.seqIdThr,
                                                                         par.alnLenThr, par.covMode, par.covThr);
                        dumpPair(gappedPass ? 'P' : 'R', ungappedAlignment, query.L, target.L, result.eval,
                                 result.seqId, result.qcov, result.dbcov);
                    }
#endif
                    if (Alignment::checkCriteria(result, isIdentity, par.evalThr, par.seqIdThr, 
                                                par.alnLenThr, par.covMode, par.covThr)) {
                        if (loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID) continue;
                        if (par.filterCluDBFile.empty()== false && par.filterSeqDBFile.empty()== false){
                            // check all the member from filtering file
                            const size_t cluId = cluDbr->getId(targetKey);
                            char *cluData = cluDbr->getData(cluId, threadIdx);
                            const size_t cluDataSize = cluDbr->getEntryLen(cluId);
                            size_t numClu = Util::countLines(cluData, cluDataSize);
                            bool allpass = true;
                            char buffer[1024];
                            if (includeAlignFiles) {
                                pendingMemberAln.clear();
                            }
                            if (numClu > 1) { // if not singleton
                                while (*cluData != '\0') {
                                    Util::parseKey(cluData, buffer);
                                    const DBKeyType elementKey = Util::fast_atoi<DBKeyType>(buffer);
                                    if (elementKey == targetKey) {
                                        cluData = Util::skipLine(cluData);
                                        continue;
                                    }
                                    const size_t elementId = cluSeqDbr->getId(elementKey);
                                    char *elementSequence = cluSeqDbr->getData(elementId, threadIdx);
                                    size_t elementLength = cluSeqDbr->getSeqLen(elementId);
#ifdef RIBOSEEK
                                    // the element's strand to the query: its strand to the target (level-1 column) and the target's to the query
                                    if (lineIsReverse(cluData) != targetRev) {
                                        reverseComplementRaw(elementSequence, elementLength, rcElement);
                                        elementSequence = &rcElement[0];
                                    }
                                    if (onTheFly) {
                                        encodeDinuc(elementSequence, elementLength, encElement);
                                        elementSequence = &encElement[0];
                                    }
#endif
                                    short elementDiagonal = 0;
                                    
                                    // 1. ungapped alignment
                                    element.mapSequence(elementId, elementKey, elementSequence, elementLength);
                                    if (Util::canBeCovered(par.covThr, par.covMode, query.L, element.L) == false) {
                                        allpass = false;
                                        break;
                                    }
                                    A2C_COUNT(cntElemUng);
                                    BlockAligner::UngappedAln_res elementUngappedAlignment = blockAligner.ungappedAlign(&element, elementDiagonal);
                                    
                                    // 2. check the criteria
                                    bool elementHasEvalue = (elementUngappedAlignment.eval <= par.evalThr);
                                    bool elementHasAlnLen = (elementUngappedAlignment.alnLen >= par.alnLenThr);
                                    bool elementHasCoverage = Util::hasCoverage(par.covThr, par.covMode, elementUngappedAlignment.qcov, elementUngappedAlignment.tcov);
                                    int elementIdenticalCount = 0;
                                    for (int q = elementUngappedAlignment.qStart; q <= elementUngappedAlignment.qEnd; q++) {
                                        char queryLetter = querySequence[q] & static_cast<unsigned char>(~0x20);
                                        char elementLetter = elementSequence[elementUngappedAlignment.tStart + (q - elementUngappedAlignment.qStart)] & static_cast<unsigned char>(~0x20);
                                        elementIdenticalCount += (queryLetter == elementLetter) ? 1 : 0;
                                    }
#ifdef RIBOSEEK
                                    // dinucleotide alphabet: count nucleotide identities instead
                                    int elementNtIds = countNucIdentitiesUngapped(querySequence, elementSequence,
                                                                                 elementUngappedAlignment.qStart,
                                                                                 elementUngappedAlignment.qEnd,
                                                                                 elementUngappedAlignment.tStart, subMat);
                                    if (elementNtIds >= 0) {
                                        elementIdenticalCount = elementNtIds;
                                    }
#endif
                                    float elementSeqId = Util::computeSeqId(par.seqIdMode, elementIdenticalCount, query.L, elementLength, elementUngappedAlignment.alnLen);
                                    bool elementHasSeqId = elementSeqId >= (par.seqIdThr - std::numeric_limits<float>::epsilon());
                                    
                                    if (!(elementHasAlnLen && elementHasCoverage && elementHasSeqId && elementHasEvalue)) {
#ifdef RIBOSEEK
                                        if (ungappedOnly) {
                                            allpass = false;
                                            break;
                                        }
#endif
                                        // 3. gapped alignment
                                        A2C_COUNT(cntElemSW);
#ifdef RIBOSEEK
                                        if (matcherReady == false) {
                                            matcher.initQuery(&query);
                                            matcherReady = true;
                                        }
#endif
                                        Matcher::result_t res_element = matcher.getSWResult(&element, static_cast<int>(elementDiagonal), false, par.covMode, par.covThr, par.evalThr,
                                                                            swMode, par.seqIdMode, false);
                                        if (Alignment::checkCriteria(res_element, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr) == false) {
                                            allpass = false;
                                            break;
                                        }
                                        // stage member alignment (flushed only if allpass holds)
                                        if (includeAlignFiles) {
                                            appendAlignmentResult(pendingMemberAln, alnLineBuffer.data(), res_element, par.addBacktrace);
                                        }
                                    } else if (includeAlignFiles) {
                                        // member passed ungapped: gap-free (all 'M') record
                                        std::string elementBacktrace = par.addBacktrace ? std::string(elementUngappedAlignment.alnLen, 'M') : std::string();
                                        Matcher::result_t elementResult(elementKey, elementUngappedAlignment.score, elementUngappedAlignment.qcov,
                                            elementUngappedAlignment.tcov, elementSeqId, elementUngappedAlignment.eval, elementUngappedAlignment.alnLen,
                                            elementUngappedAlignment.qStart, elementUngappedAlignment.qEnd, query.L,
                                            elementUngappedAlignment.tStart, elementUngappedAlignment.tEnd, elementLength, elementBacktrace);
                                        appendAlignmentResult(pendingMemberAln, alnLineBuffer.data(), elementResult, par.addBacktrace);
                                    }
                                    cluData = Util::skipLine(cluData);
                                }
                            }
                            if (allpass == false) {
                                continue;
                            }
                        }
                        if (includeAlignFiles) {
                            appendAlignmentResult(alnResultBuffer, alnLineBuffer.data(), result, par.addBacktrace);
                            // flush staged member alignments (empty unless filter gate ran)
                            alnResultBuffer += pendingMemberAln;
                        }
#ifdef RIBOSEEK
                        clusterResult.memberIds.push_back(targetId | memberStrand);
#else
                        clusterResult.memberIds.push_back(targetId);
#endif
                    }
                }
#ifdef RIBOSEEK
                else if (dumpFile != NULL) {
                    dumpPair('n', ungappedAlignment, query.L, target.L, -1, 0, 0, 0);
                }
#endif
            }

            if (includeAlignFiles) {
                alnWriter->writeData(alnResultBuffer.c_str(), alnResultBuffer.length(), queryKey, threadIdx);
            }
            A2C_PUSH(std::move(clusterResult));
        }
#ifdef RIBOSEEK
        pushClusterResults(pendingResults);
        }
#endif
#undef A2C_PUSH
#ifdef RIBOSEEK
        if (dumpFile != NULL) {
            fwrite(dumpBuf.data(), 1, dumpBuf.size(), dumpFile);
            fclose(dumpFile);
        }
#endif
#ifdef RIBOSEEK
        a2cPairs += cntPairs; a2cBanded += cntBanded; a2cElemUng += cntElemUng; a2cElemSW += cntElemSW;
#endif
    }
#ifdef RIBOSEEK
    if (a2cRun) {
        a2cRun->join();
        // RIBOSEEK_A2C_DECISIONS=<file>: every pair's GPU decision as uint64 query key, uint64 target key (| 1 << 63:
        // reverse), uint64 decision (A2cGpu codes)
        const char *decEnv = getenv("RIBOSEEK_A2C_DECISIONS");
        if (decEnv != NULL && *decEnv != '\0') {
            FILE *f = fopen(decEnv, "wb");
            std::vector<uint64_t> recs;
            for (size_t k = 0; f != NULL && k < a2cRun->cls.size(); k++) {
                const uint32_t ti = a2cRun->t[k] & ~A2cGpu::REVERSE;
                if (a2cRun->q[k] == ti) continue;
                recs.push_back(seqDbr->getDbKey(a2cRun->q[k]));
                recs.push_back(static_cast<uint64_t>(seqDbr->getDbKey(ti)) | ((a2cRun->t[k] & A2cGpu::REVERSE) ? (uint64_t(1) << 63) : 0));
                recs.push_back(a2cRun->cls[k]);
            }
            if (f != NULL) {
                fwrite(recs.data(), sizeof(uint64_t), recs.size(), f);
                fclose(f);
            }
        }
        a2cRun.reset();
    }
    if (gpuCheckDump != NULL) fclose(gpuCheckDump);
    if (gpuCheck) {
        Debug(Debug::INFO) << "Align2clust GPU vs CPU banded verdicts: both accept " << chkBoth.load() << ", both reject "
                           << chkNeither.load() << ", GPU only accepts " << chkGpuOnly.load() << ", CPU only accepts "
                           << chkCpuOnly.load() << "\n";
    }
    Debug(Debug::INFO) << "Align2clust phase alignment loop: " << timer.lap() << "; pairs " << a2cPairs.load()
                       << ", banded " << a2cBanded.load() << ", member ungapped " << a2cElemUng.load()
                       << ", member Smith-Waterman " << a2cElemSW.load() << "\n";
#endif

    {
        std::lock_guard<std::mutex> lock(clusterMutex);
        allCalculationsDone = true;
    }
    clusterCondition.notify_one();
    reorderSpaceCondition.notify_all();
    
    if (clusterThread.joinable()) {
        clusterThread.join(); 
    }

#ifdef RIBOSEEK
    Debug(Debug::INFO) << "Align2clust phase cluster-thread drain: " << timer.lap() << "\n";
#endif
    for (size_t i = 0; i < dbSize; ++i) {
        if (loadAssignedCluster(assignedCluster, i) == DB_LOCAL_ID_INVALID) {
            storeAssignedCluster(assignedCluster, i, i);
        }
    }

    std::pair<DBKeyType, DBKeyType> *assignment = new std::pair<DBKeyType, DBKeyType>[dbSize];
    
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < dbSize; i++) {
            const DBLocalId representativeId = loadAssignedCluster(assignedCluster, i);
            if (representativeId == DB_LOCAL_ID_INVALID) {
                Debug(Debug::ERROR) << "There must be an error: " << i 
                                    << " is not assigned to a cluster\n";
                continue;
            }

            assignment[i].first = seqDbr->getDbKey(representativeId);
            assignment[i].second = seqDbr->getDbKey(i);
#ifdef RIBOSEEK
            if (assignedReverse != nullptr && assignedReverse[i] != 0) {
                assignment[i].second |= MEMBER_REV;
            }
#endif
        }
    }
    
    SORT_PARALLEL(assignment, assignment + dbSize);

    size_t clusterCount = (dbSize > 0) ? 1 : 0;
    for (size_t i = 1; i < dbSize; i++) {
        clusterCount += (assignment[i].first != assignment[i - 1].first);
    }

    Debug(Debug::INFO) << "Size of the alignment database: " << dbSize << "\n";
    Debug(Debug::INFO) << "Number of clusters: " << clusterCount << "\n";
    
    writeClustering(&resultWriter, assignment, dbSize);
#ifdef RIBOSEEK
    Debug(Debug::INFO) << "Align2clust phase assignment + write: " << timer.lap() << "\n";
#endif
    
    delete[] assignedCluster;
    delete[] assignment;
#ifdef RIBOSEEK
    delete rnaEvaluer;
#undef A2C_EVALUER
    delete[] assignedReverse;
    assignedReverse = nullptr;
#endif
    if (prefRepSizePair != nullptr) {
        delete[] prefRepSizePair;
    }
    delete[] fastMatrix.matrix;
    delete[] fastMatrix.matrixData;
    delete subMat;
    seqDbr->close();
    delete seqDbr;

    if (cluDbr != nullptr) {
        cluDbr->close();
        delete cluDbr;
    }
    if (cluSeqDbr != nullptr) {
        cluSeqDbr->close();
        delete cluSeqDbr;
    }
    return 0;
}

int align2clust(int argc, const char **argv, const Command &command) {
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    
    Timer timer;
    timer.reset();
    
    DBReader<DBKeyType> alnDbr(par.db2.c_str(), par.db2Index.c_str(), par.threads,
                                  DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA);
    alnDbr.open(DBReader<DBKeyType>::LINEAR_ACCCESS);
    int dbtype =  Parameters::DBTYPE_CLUSTER_RES;

    DBWriter resultWriter(par.db3.c_str(), par.db3Index.c_str(), 1, par.compressed, dbtype);
    resultWriter.open();

    // Optional alignment-result output; path derived from the cluster DB (db3 + "_aln").
    // Alignment output needs a backtrace (-a) and score+cov+seqid so member records carry a CIGAR.
    if (par.includeAlignFiles) {
        const unsigned int effectiveSwMode = Alignment::initSWMode(par.alignmentMode, par.covThr, par.seqIdThr);
        if (par.addBacktrace == false || effectiveSwMode != Matcher::SCORE_COV_SEQID) {
            Debug(Debug::ERROR) << "Writing alignment files requires backtrace and score+cov+seqid alignment.\n"
                                << "Please re-run with '-a 1' and '--alignment-mode "
                                << Parameters::ALIGNMENT_MODE_SCORE_COV_SEQID << "'.\n";
            EXIT(EXIT_FAILURE);
        }
    }
    DBWriter *alnWriter = nullptr;
    if (par.includeAlignFiles) {
        std::string alnDb = par.db3 + "_aln";
        std::string alnDbIndex = alnDb + ".index";
        alnWriter = new DBWriter(alnDb.c_str(), alnDbIndex.c_str(), par.threads, par.compressed, Parameters::DBTYPE_ALIGNMENT_RES);
        alnWriter->open();
    }

    int status = doAlign2clust(par, resultWriter, alnDbr, alnWriter);

    Debug(Debug::INFO) << "Time for run Align2Clust: " << timer.lap() << " sec\n";

    resultWriter.close();
    if (alnWriter != nullptr) {
        alnWriter->close();
        delete alnWriter;
    }
    alnDbr.close();

    return status;
}
