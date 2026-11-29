#ifndef RIBOSEEK_PAIRDECIDE_H
#define RIBOSEEK_PAIRDECIDE_H
// align2clust's first-level pair decision, usable on its own (header-only): is pair (center, member, k-mer diagonal;
// the member reverse-complemented for a reverse pair) an accepted cluster edge under align2clust's criteria? The same
// steps as align2clust on nucleotide input encoded into dinucleotide letters on the fly: the ungapped alignment on the
// diagonal with its per-query MLP E-value, coverage, length and nucleotide identity; below that the score-per-column
// gate, the 3-match seed and the banded alignment (BlockAligner) with the same criteria. On a GPU the decisions come
// from A2cGpu (ungapped exact, banded in a 64-diagonal band) and the CPU takes the rest; without one the CPU decides
// every pair. No clustering state: every pair is decided (align2clust skips pairs whose target is already assigned).
// The E-values need the round's residue total and target GC statistic, as align2clust takes them from its db.
// Second level (linclust's align2clust with --filter-clu-db): an accepted pair is re-decided on the CPU when the GPU
// accepted it by its banded alignment (align2clust takes the filter-clu path on the CPU then), and decideElements
// checks the target's cluster members against the center as align2clust does: the ungapped alignment on the pair's
// diagonal (ungapped accept) or diagonal 0 (banded accept), else Smith-Waterman (Matcher), with the same criteria.

#include "A2cGpu.h"
#include "PackedNt.h"
#include "RnaEvalueComputation.h"
#include "TargetGcStat.h"

#include "Alignment.h"
#include "BlockAligner.h"
#include "Debug.h"
#include "MathUtil.h"
#include "Matcher.h"
#include "Parameters.h"
#include "Sequence.h"
#include "SubstitutionMatrix.h"
#include "Timer.h"
#include "Util.h"

#include <algorithm>
#include <climits>
#include <functional>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef OPENMP
#include <omp.h>
#endif

namespace pairdec {

// dinucleotide letter of nucleotides i, i + 1 (Align2clust's encodeDinuc)
inline void encodeDinuc(const char *seq, size_t len, std::string &out) {
    static const char DI[4][4] = {{'C', 'G', 'L', 'Q'}, {'D', 'F', 'R', 'K'}, {'M', 'A', 'P', 'I'}, {'E', 'N', 'H', 'S'}};
    static const char HEAD[4] = {'T', 'V', 'W', 'Y'}, TAIL[4] = {'B', 'J', 'O', 'U'};
    auto can = [](char c) {
        switch (c) {
            case 'A': case 'a': return 0;
            case 'C': case 'c': return 1;
            case 'G': case 'g': return 2;
            case 'T': case 't': case 'U': case 'u': return 3;
            default: return -1;
        }
    };
    out.resize(len);
    for (size_t i = 0; i < len; i++) {
        const int a = can(seq[i]);
        const int b = (i + 1 < len) ? can(seq[i + 1]) : -1;
        char x = (a >= 0 && b >= 0) ? DI[a][b] : (a >= 0 ? HEAD[a] : (b >= 0 ? TAIL[b] : 'X'));
        if (islower(static_cast<unsigned char>(seq[i])) || (i + 1 < len && islower(static_cast<unsigned char>(seq[i + 1])))) {
            x = static_cast<char>(tolower(x));
        }
        out[i] = x;
    }
}

// a 2-bit sequence as letters, bad positions as N
inline void decode(const PackedNt::View &v, std::string &out) {
    static const char nt[4] = {'A', 'C', 'G', 'T'};
    out.resize(v.len);
    for (size_t i = 0; i < v.len; i++) {
        out[i] = ((v.bad[i >> 6] >> (i & 63)) & 1) ? 'N' : nt[(v.code[i >> 5] >> (2 * (i & 31))) & 3];
    }
}

// Align2clust's reverseComplementRaw
inline void reverseComplement(const std::string &s, std::string &out) {
    static unsigned char comp[256];
    static bool init = false;
    if (init == false) {
        for (int i = 0; i < 256; i++) comp[i] = static_cast<unsigned char>(i);
        const char *from = "ACGTUacgtuRYKMrykmBDHVbdhv";
        const char *to = "TGCAAtgcaaYRMKyrmkVHDBvhdb";
        for (int i = 0; from[i] != '\0'; i++) comp[static_cast<unsigned char>(from[i])] = static_cast<unsigned char>(to[i]);
        init = true;
    }
    const size_t len = s.size();
    out.resize(len);
    for (size_t i = 0; i < len; i++) out[i] = static_cast<char>(comp[static_cast<unsigned char>(s[len - 1 - i])]);
}

// the MLP E-value of the current query (Align2clust's A2cRnaEvalue)
struct RnaCtx {
    RnaEvalueComputation *rna = nullptr;
    RnaEvalueComputation::QueryEvalueCache cache;
    double gc = 0.5, len = 1, het = 0;
};
inline double rnaHook(void *ctx, double score, double) {
    RnaCtx *c = static_cast<RnaCtx *>(ctx);
    return c->rna->nnEvalue(score, c->len, c->gc, 0.0, &c->cache, c->het);
}
inline void queryFeatures(RnaCtx &c, const char *seq, size_t len, std::vector<char> &isGc) {
    isGc.resize(len);
    size_t gc = 0;
    for (size_t i = 0; i < len; i++) {
        const char ch = seq[i] & static_cast<char>(~0x20);
        isGc[i] = (ch == 'G' || ch == 'C');
        gc += isGc[i];
    }
    c.gc = (len > 0) ? static_cast<double>(gc) / static_cast<double>(len) : 0.5;
    c.len = static_cast<double>(len);
    c.het = RnaEvalueComputation::windowGcSd(isGc, EvalueModelSeq4::HETW);
}

// Align2clust's countNucIdentitiesUngapped
inline int nucIdentitiesUngapped(const char *qSeq, const char *tSeq, int qStart, int qEnd, int tStart, const BaseMatrix *m) {
    if (m->num2firstnuc == NULL) return -1;
    int ids = 0;
    for (int q = qStart; q <= qEnd; q++) {
        const unsigned char qc = static_cast<unsigned char>(qSeq[q] & ~0x20);
        const unsigned char tc = static_cast<unsigned char>(tSeq[tStart + (q - qStart)] & ~0x20);
        const unsigned char qn = m->num2firstnuc[m->aa2num[qc]], tn = m->num2firstnuc[m->aa2num[tc]];
        ids += (qn == tn && qn != m->firstnucAny);
    }
    return ids;
}

// Align2clust's parsePrecisionLib
inline float precisionLibThreshold(const std::string &lib, double targetSeqid, double targetCov, double targetPrecision) {
    std::stringstream in(lib);
    std::string line;
    const int intTargetSeqid = static_cast<int>((targetSeqid + 0.0001) * 100);
    targetSeqid = static_cast<float>(intTargetSeqid - intTargetSeqid % 5) / 100;
    targetCov = static_cast<float>(static_cast<int>((targetCov + 0.0001) * 10)) / 10;
    while (std::getline(in, line)) {
        std::vector<std::string> v = Util::split(line, " ");
        const float cov = strtod(v[0].c_str(), NULL), seqid = strtod(v[1].c_str(), NULL);
        const float spc = strtod(v[2].c_str(), NULL), precision = strtod(v[3].c_str(), NULL);
        if (MathUtil::AreSame(cov, targetCov) && MathUtil::AreSame(seqid, targetSeqid) && precision >= targetPrecision) return spc;
    }
    return 0;
}

class Decider {
public:
    struct Stats {
        size_t pairs = 0, accepted = 0, gpuDecided = 0, cpuDecided = 0, smithWaterman = 0, skipped = 0;
        double gpuSeconds = 0, cpuSeconds = 0, setupSeconds = 0;
    };

    ~Decider() {
        delete rnaEvaluer;
        delete evaluer;
        if (fastMatrix != nullptr) {
            delete[] fastMatrix->matrix;
            delete[] fastMatrix->matrixData;
            delete fastMatrix;
        }
        delete subMat;
    }

    // par: align2clust's parameters (matrix, gaps, -e, --min-seq-id, -c, --cov-mode, comp. bias); dbResidues and gc: the
    // round's residue total and target GC statistic (align2clust: its db's)
    bool init(Parameters &p, double dbResidues, const TargetGcStat &gc, std::string &err) {
        par = &p;
        threads = p.threads;
        subMat = new SubstitutionMatrix(p.scoringMatrixFile.values.aminoacid().c_str(), 2.0, 0.0);
        fastMatrix = new SubstitutionMatrix::FastMatrix(SubstitutionMatrix::createAsciiSubMat(*subMat));
        const std::string lib = (p.covMode == Parameters::COV_MODE_BIDIRECTIONAL) ? getCovSeqidQscPercMinDiag()
                                                                                  : getCovSeqidQscPercMinDiagTargetCov();
        scorePerColThr = precisionLibThreshold(lib, p.seqIdThr, p.covThr, 0.99);
        const char *spcEnv = getenv("RIBOSEEK_A2C_SPC");
        if (spcEnv != NULL) scorePerColThr = strtof(spcEnv, NULL);
        const char *uoEnv = getenv("RIBOSEEK_A2C_UNGAPPED_ONLY");
        ungappedOnly = uoEnv != NULL && *uoEnv != '\0' && *uoEnv != '0';
        // align2clust's gate of the banded alignment on the ungapped E-value / bit score instead of the score per
        // column (RIBOSEEK_A2C_GATE_EVAL / _BITS); align2clust leaves such rounds to the CPU, so does this
        const char *geEnv = getenv("RIBOSEEK_A2C_GATE_EVAL");
        const char *gbEnv = getenv("RIBOSEEK_A2C_GATE_BITS");
        gateEval = (geEnv != NULL && *geEnv != '\0') ? strtod(geEnv, NULL) : -1.0;
        gateBits = (gbEnv != NULL && *gbEnv != '\0') ? atoi(gbEnv) : -1;
        evaluer = new EvalueComputation(static_cast<size_t>(dbResidues), subMat);
        rnaEvaluer = new RnaEvalueComputation(static_cast<size_t>(dbResidues), subMat, p.gapOpen.values.aminoacid(),
                                              p.gapExtend.values.aminoacid(), true, false);
        if (gc.empty()) { err = "no A/C/G/U residues for the E-value model"; return false; }
        rnaEvaluer->setTargetGcHistogram(gc.deriveHistogram(4, EvalueModel::R0_TARGET_LEN, dbResidues));
        xDrop = 32 * p.gapExtend.values.aminoacid() + p.gapOpen.values.aminoacid();   // Align2clust: MIN_SIZE 32
        // the 25 letter states, their scores and identities (as a2cGpuStage builds them)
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
            for (int y = 0; y < S; y++) {
                const unsigned char lx = static_cast<unsigned char>(letter[x]), ly = static_cast<unsigned char>(letter[y]);
                score[x * S + y] = fastMatrix->matrix[lx][ly];
                const unsigned char ux = lx & static_cast<unsigned char>(~0x20), uy = ly & static_cast<unsigned char>(~0x20);
                if (subMat->num2firstnuc != NULL) {
                    const unsigned char qn = subMat->num2firstnuc[subMat->aa2num[ux]], tn = subMat->num2firstnuc[subMat->aa2num[uy]];
                    ident[x * S + y] = (qn == tn && qn != subMat->firstnucAny);
                } else {
                    ident[x * S + y] = (ux == uy);
                }
            }
        }
        for (int x = 0; x < S; x++) numOfState[x] = static_cast<uint8_t>(subMat->aa2num[static_cast<unsigned char>(letter[x])]);
        sub.assign(static_cast<size_t>(subMat->alphabetSize) * subMat->alphabetSize, 0);
        for (int a = 0; a < subMat->alphabetSize; a++) {
            for (int b = 0; b < subMat->alphabetSize; b++) sub[a * subMat->alphabetSize + b] = subMat->subMatrix[a][b];
        }
        return true;
    }

    // accept[k] for pairs (q[k], t[k] | A2cGpu::REVERSE, d[k]) over seqs (local ids); pairs of one query best together.
    // accept: 0 rejected, 1 accepted by the ungapped alignment, 2 by the banded alignment; cpuBanded: the GPU's banded
    // accepts re-decided on the CPU (align2clust's second level)
    void decide(const PackedNt &seqs, const uint32_t *q, const uint32_t *t, const uint16_t *d, size_t n, uint8_t *accept,
                Stats &stats, bool cpuBanded = false) {
        Timer timer;
        // the per-query minimum ungapped score whose E-value passes (the GPU's E-value test) and, in a gated round, the
        // minimum ungapped score that passes the gate (the GPU's gate test)
        std::vector<uint8_t> isQuery(seqs.size(), 0);
        for (size_t k = 0; k < n; k++) isQuery[q[k]] = 1;
        std::vector<int32_t> minScore, gateScore;
        queryMinScores(seqs, isQuery, minScore, gated() ? &gateScore : nullptr);
        const double setup = timer.getTimediff();
        stats.setupSeconds += setup;
        // the GPU's decisions (RIBOSEEK_A2C_GPU=0: none), the CPU for the rest
        std::vector<uint8_t> cls(n, A2cGpu::BANDED);
        const char *gpuEnv = getenv("RIBOSEEK_A2C_GPU");
        if (!(gpuEnv != NULL && *gpuEnv == '0') && A2cGpu::available()) {
            A2cGpu gpu;
            std::string err;
            if (gpuInit(gpu, seqs, minScore.data(), gated() ? gateScore.data() : nullptr, err) == false ||
                gpu.classify(q, t, d, n, cls.data(), err) == false) {
                Debug(Debug::WARNING) << "Pair decisions: GPU off (" << err << "), the CPU decides\n";
                std::fill(cls.begin(), cls.end(), A2cGpu::BANDED);
            }
            if (cpuBanded) std::replace(cls.begin(), cls.end(), static_cast<uint8_t>(A2cGpu::BANDED_ACCEPT), static_cast<uint8_t>(A2cGpu::BANDED));
        }
        stats.gpuSeconds += timer.getTimediff() - setup;
        Timer cpuTimer;
        size_t onCpu = 0;
#pragma omp parallel num_threads(threads) reduction(+:onCpu)
        {
            EvalueComputation te(*evaluer);
            RnaCtx ctx;
            ctx.rna = rnaEvaluer;
            te.setEvalueHook(rnaHook, &ctx);
            const size_t maxLen = maxLength(seqs);
            Sequence query(maxLen, Parameters::DBTYPE_AMINO_ACIDS, subMat, 0, false, par->compBiasCorrection);
            Sequence target(maxLen, Parameters::DBTYPE_AMINO_ACIDS, subMat, 0, false, par->compBiasCorrection);
            BlockAligner aligner(Parameters::DBTYPE_AMINO_ACIDS, maxLen, subMat, fastMatrix, &te, par->compBiasCorrection,
                                 par->compBiasCorrectionScale, -par->gapOpen.values.aminoacid(), -par->gapExtend.values.aminoacid());
            std::string qRaw, qEnc, tRaw, tRc, tEnc;
            std::vector<char> isGc;
            uint32_t curQ = UINT32_MAX;
#pragma omp for schedule(dynamic, 64)
            for (size_t k = 0; k < n; k++) {
                if (cls[k] == A2cGpu::ACCEPT || cls[k] == A2cGpu::BANDED_ACCEPT) { accept[k] = cls[k] == A2cGpu::ACCEPT ? 1 : 2; continue; }
                if (cls[k] != A2cGpu::BANDED) { accept[k] = 0; continue; }
                onCpu++;
                if (q[k] != curQ) {
                    curQ = q[k];
                    decode(seqs.get(curQ), qRaw);
                    queryFeatures(ctx, qRaw.data(), qRaw.size(), isGc);
                    encodeDinuc(qRaw.data(), qRaw.size(), qEnc);
                    query.mapSequence(curQ, curQ, qEnc.data(), static_cast<unsigned int>(qEnc.size()));
                    aligner.initQuery(&query);
                }
                const uint32_t ti = t[k] & ~A2cGpu::REVERSE;
                decode(seqs.get(ti), tRaw);
                if (t[k] & A2cGpu::REVERSE) {
                    reverseComplement(tRaw, tRc);
                    tRaw.swap(tRc);
                }
                encodeDinuc(tRaw.data(), tRaw.size(), tEnc);
                target.mapSequence(ti, ti, tEnc.data(), static_cast<unsigned int>(tEnc.size()));
                accept[k] = static_cast<uint8_t>(cpuDecide(aligner, query, target, qEnc.data(), tEnc.data(), d[k]));
            }
        }
        stats.cpuSeconds += cpuTimer.getTimediff();
        size_t acc = 0;
        for (size_t k = 0; k < n; k++) acc += accept[k] != 0;
        stats.pairs += n;
        stats.accepted += acc;
        stats.cpuDecided += onCpu;
        stats.gpuDecided += n - onCpu;
    }

    // the ungapped alignment on the diagonal of every pair: log10 of its E-value and its raw score (calibration)
    void ungapped(const PackedNt &seqs, const uint32_t *q, const uint32_t *t, const uint16_t *d, size_t n, float *log10E,
                  int32_t *rawScore) {
        // the GPU's scores (RIBOSEEK_A2C_GPU=0 or none: the CPU's ungapped alignment); the E-value per query on the CPU
        const char *gpuEnv = getenv("RIBOSEEK_A2C_GPU");
        if (!(gpuEnv != NULL && *gpuEnv == '0') && A2cGpu::available()) {
            A2cGpu gpu;
            std::string err;
            std::vector<int32_t> none(seqs.size(), INT32_MAX);
            if (gpuInit(gpu, seqs, none.data(), nullptr, err) && gpu.ungappedScores(q, t, d, n, rawScore, err)) {
#pragma omp parallel num_threads(threads)
                {
                    EvalueComputation te(*evaluer);
                    RnaCtx ctx;
                    ctx.rna = rnaEvaluer;
                    te.setEvalueHook(rnaHook, &ctx);
                    std::string s;
                    std::vector<char> isGc;
                    // pairs of one query together: each thread a range cut at query boundaries
                    int nt = 1, me = 0;
#ifdef OPENMP
                    nt = omp_get_num_threads();
                    me = omp_get_thread_num();
#endif
                    size_t lo = n * me / nt, hi = n * (me + 1) / nt;
                    while (lo > 0 && lo < n && q[lo] == q[lo - 1]) lo++;
                    while (hi > 0 && hi < n && q[hi] == q[hi - 1]) hi++;
                    uint32_t curQ = UINT32_MAX;
                    double qL = 0;
                    for (size_t k = lo; k < hi; k++) {
                        if (q[k] != curQ) {
                            curQ = q[k];
                            decode(seqs.get(curQ), s);
                            queryFeatures(ctx, s.data(), s.size(), isGc);
                            qL = static_cast<double>(static_cast<int>(s.size()));
                        }
                        const double e = te.computeEvalue(static_cast<unsigned int>(rawScore[k]), qL);
                        log10E[k] = e > 0 ? static_cast<float>(std::log10(e)) : -400.0f;
                    }
                }
                return;
            }
            Debug(Debug::WARNING) << "Pair ranking: GPU off (" << err << "), the CPU aligns\n";
        }
#pragma omp parallel num_threads(threads)
        {
            EvalueComputation te(*evaluer);
            RnaCtx ctx;
            ctx.rna = rnaEvaluer;
            te.setEvalueHook(rnaHook, &ctx);
            const size_t maxLen = maxLength(seqs);
            Sequence query(maxLen, Parameters::DBTYPE_AMINO_ACIDS, subMat, 0, false, par->compBiasCorrection);
            Sequence target(maxLen, Parameters::DBTYPE_AMINO_ACIDS, subMat, 0, false, par->compBiasCorrection);
            BlockAligner aligner(Parameters::DBTYPE_AMINO_ACIDS, maxLen, subMat, fastMatrix, &te, par->compBiasCorrection,
                                 par->compBiasCorrectionScale, -par->gapOpen.values.aminoacid(), -par->gapExtend.values.aminoacid());
            std::string qRaw, qEnc, tRaw, tRc, tEnc;
            std::vector<char> isGc;
            uint32_t curQ = UINT32_MAX;
#pragma omp for schedule(dynamic, 64)
            for (size_t k = 0; k < n; k++) {
                if (q[k] != curQ) {
                    curQ = q[k];
                    decode(seqs.get(curQ), qRaw);
                    queryFeatures(ctx, qRaw.data(), qRaw.size(), isGc);
                    encodeDinuc(qRaw.data(), qRaw.size(), qEnc);
                    query.mapSequence(curQ, curQ, qEnc.data(), static_cast<unsigned int>(qEnc.size()));
                    aligner.initQuery(&query);
                }
                const uint32_t ti = t[k] & ~A2cGpu::REVERSE;
                decode(seqs.get(ti), tRaw);
                if (t[k] & A2cGpu::REVERSE) {
                    reverseComplement(tRaw, tRc);
                    tRaw.swap(tRc);
                }
                encodeDinuc(tRaw.data(), tRaw.size(), tEnc);
                target.mapSequence(ti, ti, tEnc.data(), static_cast<unsigned int>(tEnc.size()));
                const BlockAligner::UngappedAln_res u = aligner.ungappedAlign(&target, d[k]);
                log10E[k] = u.eval > 0 ? static_cast<float>(std::log10(u.eval)) : -400.0f;
                rawScore[k] = u.score;
            }
        }
    }

    // pass[k]: element t[k] (| A2cGpu::REVERSE: reverse-complemented) passes against center q[k] on diagonal d[k]
    // (align2clust's filter-clu member check: canBeCovered, the ungapped alignment, else Smith-Waterman); CPU only.
    // group (nGroups + 1 starts, pairs of one group contiguous, one center): a group is checked in order up to its first
    // failure, the pairs after it are not checked (pass 1, counted in stats.skipped); none: every pair its own group
    void decideElements(const PackedNt &seqs, const uint32_t *q, const uint32_t *t, const uint16_t *d, size_t n,
                        uint8_t *pass, Stats &stats, const size_t *group = nullptr, size_t nGroups = 0) {
        Timer timer;
        const unsigned int swMode = Alignment::initSWMode(par->alignmentMode, par->covThr, par->seqIdThr);
        if (group == nullptr) nGroups = n;
        size_t sw = 0, skipped = 0;
#pragma omp parallel num_threads(threads) reduction(+:sw, skipped)
        {
            EvalueComputation te(*evaluer);
            RnaCtx ctx;
            ctx.rna = rnaEvaluer;
            te.setEvalueHook(rnaHook, &ctx);
            const size_t maxLen = maxLength(seqs);
            Sequence query(maxLen, Parameters::DBTYPE_AMINO_ACIDS, subMat, 0, false, par->compBiasCorrection);
            Sequence element(maxLen, Parameters::DBTYPE_AMINO_ACIDS, subMat, 0, false, par->compBiasCorrection);
            BlockAligner aligner(Parameters::DBTYPE_AMINO_ACIDS, maxLen, subMat, fastMatrix, &te, par->compBiasCorrection,
                                 par->compBiasCorrectionScale, -par->gapOpen.values.aminoacid(), -par->gapExtend.values.aminoacid());
            Matcher matcher(Parameters::DBTYPE_AMINO_ACIDS, static_cast<int>(maxLen), subMat, &te, par->compBiasCorrection,
                            par->compBiasCorrectionScale, par->gapOpen.values.aminoacid(), par->gapExtend.values.aminoacid(),
                            0.0, par->zdrop);
            std::string qRaw, qEnc, eRaw, eRc, eEnc;
            std::vector<char> isGc;
            uint32_t curQ = UINT32_MAX;
            bool matcherReady = false;
            auto check = [&](size_t k) -> uint8_t {
                if (q[k] != curQ) {
                    curQ = q[k];
                    decode(seqs.get(curQ), qRaw);
                    queryFeatures(ctx, qRaw.data(), qRaw.size(), isGc);
                    encodeDinuc(qRaw.data(), qRaw.size(), qEnc);
                    query.mapSequence(curQ, curQ, qEnc.data(), static_cast<unsigned int>(qEnc.size()));
                    aligner.initQuery(&query);
                    matcherReady = false;
                }
                const uint32_t ei = t[k] & ~A2cGpu::REVERSE;
                decode(seqs.get(ei), eRaw);
                if (t[k] & A2cGpu::REVERSE) {
                    reverseComplement(eRaw, eRc);
                    eRaw.swap(eRc);
                }
                encodeDinuc(eRaw.data(), eRaw.size(), eEnc);
                element.mapSequence(ei, ei, eEnc.data(), static_cast<unsigned int>(eEnc.size()));
                if (Util::canBeCovered(par->covThr, par->covMode, query.L, element.L) == false) return 0;
                if (ungappedPasses(aligner, query, element, qEnc.data(), eEnc.data(), d[k], nullptr)) return 1;
                if (ungappedOnly) return 0;
                if (matcherReady == false) {
                    matcher.initQuery(&query);
                    matcherReady = true;
                }
                sw++;
                Matcher::result_t r = matcher.getSWResult(&element, static_cast<int>(static_cast<short>(d[k])), false, par->covMode,
                                                          par->covThr, par->evalThr, swMode, par->seqIdMode, false);
                return Alignment::checkCriteria(r, false, par->evalThr, par->seqIdThr, par->alnLenThr, par->covMode, par->covThr) ? 1 : 0;
            };
#pragma omp for schedule(dynamic, 16)
            for (size_t g = 0; g < nGroups; g++) {
                const size_t lo = group != nullptr ? group[g] : g, hi = group != nullptr ? group[g + 1] : g + 1;
                for (size_t k = lo; k < hi; k++) {
                    pass[k] = check(k);
                    if (pass[k] == 0) {
                        for (size_t x = k + 1; x < hi; x++) pass[x] = 1;
                        skipped += hi - k - 1;
                        break;
                    }
                }
            }
        }
        size_t ok = 0;
        for (size_t k = 0; k < n; k++) ok += pass[k];
        stats.pairs += n;
        stats.accepted += ok;
        stats.cpuDecided += n;
        stats.smithWaterman += sw;
        stats.skipped += skipped;
        stats.cpuSeconds += timer.getTimediff();
    }

    // E-value bound (exact): keep[k] = 0 when no local alignment of member t[k] (| A2cGpu::REVERSE: reverse-complemented)
    // to center q[k] can reach the score whose E-value passes -e for that center (the ungapped and the banded accept
    // both need it; the E-value depends on the center only). A column scores at most the best matrix entry of either
    // letter plus the center position's composition-bias correction (BlockAligner's, truncated; the ungapped alignment
    // has none), gaps only subtract, so an alignment scores at most
    //   min(sum_i max(0, rowmax(center_i) + bias_i), sum_j max(0, colmax(member_j)) + len(member) * max(0, max_i bias_i)).
    // Returns the pairs kept.
    size_t bound(const PackedNt &seqs, const uint32_t *q, const uint32_t *t, size_t n, uint8_t *keep) {
        std::vector<uint8_t> isQuery(seqs.size(), 0), isTarget(seqs.size(), 0);
        for (size_t k = 0; k < n; k++) {
            isQuery[q[k]] = 1;
            isTarget[t[k] & ~A2cGpu::REVERSE] |= (t[k] & A2cGpu::REVERSE) ? 2 : 1;
        }
        std::vector<int32_t> minScore;
        queryMinScores(seqs, isQuery, minScore, nullptr);
        const int A = subMat->alphabetSize;
        std::vector<int> rowMax(A, INT_MIN), colMax(A, INT_MIN);
        for (int a = 0; a < A; a++) {
            for (int b = 0; b < A; b++) {
                rowMax[a] = std::max(rowMax[a], static_cast<int>(subMat->subMatrix[a][b]));
                colMax[b] = std::max(colMax[b], static_cast<int>(subMat->subMatrix[a][b]));
            }
        }
        std::vector<int64_t> ubQ(seqs.size(), 0), ubT(2 * seqs.size(), 0);
        std::vector<int32_t> maxBias(seqs.size(), 0);
#pragma omp parallel num_threads(threads)
        {
            std::string raw, rc;
            std::vector<unsigned char> num;
            std::vector<float> bias;
#pragma omp for schedule(dynamic, 1000)
            for (size_t id = 0; id < seqs.size(); id++) {
                if (isQuery[id] == 0 && isTarget[id] == 0) continue;
                decode(seqs.get(id), raw);
                if (isQuery[id]) {
                    states(raw, num);
                    const int L = static_cast<int>(num.size());
                    bias.assign(L, 0.0f);
                    if (par->compBiasCorrection) {
                        SubstitutionMatrix::calcLocalAaBiasCorrection(subMat, num.data(), L, bias.data(), par->compBiasCorrectionScale);
                    }
                    int64_t ub = 0;
                    int32_t mb = 0;
                    for (int i = 0; i < L; i++) {
                        const int b = static_cast<int16_t>(bias[i]);   // BlockAligner's truncation
                        ub += std::max(0, rowMax[num[i]] + std::max(0, b));
                        mb = std::max(mb, b);
                    }
                    ubQ[id] = ub;
                    maxBias[id] = mb;
                }
                for (int strand = 0; strand < 2; strand++) {
                    if ((isTarget[id] & (1 << strand)) == 0) continue;
                    if (strand == 1) {
                        reverseComplement(raw, rc);
                        states(rc, num);
                    } else {
                        states(raw, num);
                    }
                    int64_t ub = 0;
                    for (size_t j = 0; j < num.size(); j++) ub += std::max(0, colMax[num[j]]);
                    ubT[2 * id + strand] = ub;
                }
            }
        }
        size_t kept = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:kept)
        for (size_t k = 0; k < n; k++) {
            const uint32_t c = q[k], m = t[k] & ~A2cGpu::REVERSE;
            const int64_t ubMember = ubT[2 * m + ((t[k] & A2cGpu::REVERSE) ? 1 : 0)] +
                                     static_cast<int64_t>(seqs.lengths()[m]) * maxBias[c];
            const int64_t ub = std::min(ubQ[c], ubMember);
            keep[k] = minScore[c] != INT32_MAX && ub >= minScore[c];
            kept += keep[k];
        }
        return kept;
    }

    float scorePerColumn() const { return scorePerColThr; }
    bool gated() const { return gateEval >= 0 || gateBits >= 0; }

private:
    static const int S = A2cGpu::STATES;

    // the residue numbers of a nucleotide string's dinucleotide letters (encodeDinuc, then the matrix's aa2num)
    void states(const std::string &nt, std::vector<unsigned char> &num) const {
        std::string enc;
        encodeDinuc(nt.data(), nt.size(), enc);
        num.resize(enc.size());
        for (size_t i = 0; i < enc.size(); i++) num[i] = subMat->aa2num[static_cast<unsigned char>(enc[i])];
    }

    // per sequence flagged in isQuery: minScore = the smallest raw score whose E-value passes -e (INT32_MAX: none);
    // gateScore (when given) = the smallest ungapped raw score that passes the gate (E-value <= RIBOSEEK_A2C_GATE_EVAL
    // and bit score >= RIBOSEEK_A2C_GATE_BITS, as BlockAligner::ungappedAlign computes them). Both tests are monotone
    // in the score (binary search).
    void queryMinScores(const PackedNt &seqs, const std::vector<uint8_t> &isQuery, std::vector<int32_t> &minScore,
                        std::vector<int32_t> *gateScore) {
        minScore.assign(seqs.size(), INT32_MAX);
        if (gateScore != nullptr) gateScore->assign(seqs.size(), INT32_MAX);
#pragma omp parallel num_threads(threads)
        {
            EvalueComputation te(*evaluer);
            RnaCtx ctx;
            ctx.rna = rnaEvaluer;
            te.setEvalueHook(rnaHook, &ctx);
            std::string s;
            std::vector<char> isGc;
            auto smallest = [](const std::function<bool(unsigned int)> &passes) -> int32_t {
                if (passes(0)) return 0;
                unsigned int lo = 0, hi = 1;
                while (hi < (1u << 24) && passes(hi) == false) { lo = hi; hi *= 2; }
                if (hi >= (1u << 24)) return INT32_MAX;
                while (hi - lo > 1) {
                    const unsigned int mid = lo + (hi - lo) / 2;
                    if (passes(mid)) hi = mid; else lo = mid;
                }
                return static_cast<int32_t>(hi);
            };
#pragma omp for schedule(dynamic, 1000)
            for (size_t id = 0; id < seqs.size(); id++) {
                if (isQuery[id] == 0) continue;
                decode(seqs.get(id), s);
                queryFeatures(ctx, s.data(), s.size(), isGc);
                const double qL = static_cast<double>(static_cast<int>(s.size()));
                minScore[id] = smallest([&](unsigned int sc) { return te.computeEvalue(sc, qL) <= par->evalThr; });
                if (gateScore != nullptr) {
                    (*gateScore)[id] = smallest([&](unsigned int sc) {
                        if (gateEval >= 0 && te.computeEvalue(sc, qL) > gateEval) return false;
                        if (gateBits >= 0 && static_cast<int>(te.computeBitScore(sc) + 0.5) < gateBits) return false;
                        return true;
                    });
                }
            }
        }
    }

    static size_t maxLength(const PackedNt &seqs) {
        size_t m = 1;
        for (size_t id = 0; id < seqs.size(); id++) m = std::max<size_t>(m, seqs.lengths()[id]);
        return m + 1;
    }

    // the GPU stage over seqs with align2clust's criteria (minScore: the per-query E-value score)
    bool gpuInit(A2cGpu &gpu, const PackedNt &seqs, const int32_t *minScore, const int32_t *gateScore, std::string &err) {
        A2cGpu::Criteria cr;
        cr.gateScore = gateScore;
        cr.covThr = par->covThr;
        cr.covMode = par->covMode;
        cr.seqIdThr = par->seqIdThr;
        cr.seqIdMode = par->seqIdMode;
        cr.alnLenThr = par->alnLenThr;
        cr.scorePerColThr = scorePerColThr;
        cr.ungappedOnly = ungappedOnly;
        A2cGpu::Banded bd;
        // RIBOSEEK_A2C_GPU_BANDED=0: no banded stage on the GPU; =1: also in gated rounds, where it is off by default
        // (S40 cascade 3, gate e100: the 64-diagonal band misses 3.6% of the accepted edges; the ungapped decisions
        // and the gate stay exact on the GPU)
        const char *bandedEnv = getenv("RIBOSEEK_A2C_GPU_BANDED");
        bd.on = gateScore == nullptr ? !(bandedEnv != NULL && *bandedEnv == '0') : (bandedEnv != NULL && *bandedEnv == '1');
        bd.gapOpen = static_cast<int8_t>(-par->gapOpen.values.aminoacid());
        bd.gapExtend = static_cast<int8_t>(-par->gapExtend.values.aminoacid());
        bd.xDrop = xDrop;
        bd.compBias = par->compBiasCorrection;
        bd.compBiasScale = par->compBiasCorrectionScale;
        bd.alphabetSize = subMat->alphabetSize;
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
        return gpu.init(seqs, score, ident, minScore, cr, bd, budget, static_cast<size_t>(8) << 20, err);
    }

    // Align2clust's ungapped criteria on the diagonal (its alignment to *out)
    bool ungappedPasses(BlockAligner &aligner, Sequence &query, Sequence &target, const char *qSeq, const char *tSeq,
                        uint16_t diagonal, BlockAligner::UngappedAln_res *out) {
        const BlockAligner::UngappedAln_res u = aligner.ungappedAlign(&target, diagonal);
        if (out != nullptr) *out = u;
        const bool hasEvalue = u.eval <= par->evalThr;
        const bool hasAlnLen = u.alnLen >= par->alnLenThr;
        const bool hasCoverage = Util::hasCoverage(par->covThr, par->covMode, u.qcov, u.tcov);
        float seqId = 0;
        if (hasEvalue) {
            int ids = 0;
            for (int p = u.qStart; p <= u.qEnd; p++) {
                ids += ((qSeq[p] & static_cast<unsigned char>(~0x20)) == (tSeq[u.tStart + (p - u.qStart)] & static_cast<unsigned char>(~0x20))) ? 1 : 0;
            }
            const int ntIds = nucIdentitiesUngapped(qSeq, tSeq, u.qStart, u.qEnd, u.tStart, subMat);
            if (ntIds >= 0) ids = ntIds;
            seqId = Util::computeSeqId(par->seqIdMode, ids, query.L, target.L, u.alnLen);
        }
        const bool hasSeqId = seqId >= (par->seqIdThr - std::numeric_limits<float>::epsilon());
        return hasAlnLen && hasCoverage && hasSeqId && hasEvalue;
    }

    // Align2clust's per-pair path without the assigned-target shortcuts and filter-clu members: 0 rejected, 1 accepted
    // by the ungapped alignment, 2 by the banded alignment
    int cpuDecide(BlockAligner &aligner, Sequence &query, Sequence &target, const char *qSeq, const char *tSeq, uint16_t diagonal) {
        if (Util::canBeCovered(par->covThr, par->covMode, query.L, target.L) == false) return 0;
        BlockAligner::UngappedAln_res u;
        if (ungappedPasses(aligner, query, target, qSeq, tSeq, diagonal, &u)) return 1;
        const float perCol = static_cast<float>(u.score) / static_cast<float>(u.diagonalLen);
        const bool belowGate = ungappedOnly || (gated() ? ((gateEval >= 0 && u.eval > gateEval) || (gateBits >= 0 && u.bitScore < gateBits))
                                                        : perCol < scorePerColThr);
        if (belowGate) return 0;
        if (u.qStart == -1 || u.tStart == -1 || u.alnLen < 3) return 0;
        for (int b = 0; b <= u.alnLen - 3; ++b) {
            const int qp = u.qStart + b, tp = u.tStart + b;
            if (qSeq[qp] == tSeq[tp] && qSeq[qp + 1] == tSeq[tp + 1] && qSeq[qp + 2] == tSeq[tp + 2]) {
                std::string bt;
                s_align g = aligner.bandedalign(&target, qp + 1, tp + 1, bt, xDrop, par->covThr, par->covMode);
                if (g.evalue < 0 || bt.empty()) return 0;
                unsigned int ids = g.identicalAACnt;
                if (subMat->num2firstnuc != NULL) {
                    ids = Matcher::countNucIdentities(query.numSequence, target.numSequence, g.qStartPos1, g.dbStartPos1, bt,
                                                      subMat->num2firstnuc, subMat->firstnucAny);
                }
                Matcher::result_t r(0, g.score1, g.qCov, g.tCov, Util::computeSeqId(par->seqIdMode, ids, query.L, target.L, bt.size()),
                                    g.evalue, bt.size(), g.qStartPos1, g.qEndPos1, query.L, g.dbStartPos1, g.dbEndPos1, target.L, bt);
                return Alignment::checkCriteria(r, false, par->evalThr, par->seqIdThr, par->alnLenThr, par->covMode, par->covThr) ? 2 : 0;
            }
        }
        return 0;
    }

    Parameters *par = nullptr;
    int threads = 1;
    BaseMatrix *subMat = nullptr;
    SubstitutionMatrix::FastMatrix *fastMatrix = nullptr;
    EvalueComputation *evaluer = nullptr;
    RnaEvalueComputation *rnaEvaluer = nullptr;
    float scorePerColThr = 0;
    bool ungappedOnly = false;
    double gateEval = -1.0;
    int gateBits = -1;
    int32_t xDrop = 0;
    char letter[S] = {};
    int score[S * S] = {};
    uint8_t ident[S * S] = {};
    uint8_t numOfState[S] = {};
    std::vector<short> sub;
};

}  // namespace pairdec

#endif
