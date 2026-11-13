#include "MsaFilter.h"
#include "Parameters.h"
#include "PSSMCalculator.h"
#include "IndexReader.h"
#include "DBWriter.h"
#include "Debug.h"
#include "Util.h"
#include "DBConcat.h"
#include "HeaderSummarizer.h"
#include "CompressedA3M.h"
#include "Sequence.h"
#include "Orf.h"
#include "WindowRealigner.h"

#include <algorithm>

#ifdef OPENMP
#include <omp.h>
#endif

int result2msa(int argc, const char **argv, const Command &command) {
    MMseqsMPI::init(argc, argv);

    Parameters &par = Parameters::getInstance();
    // do not filter by default
    par.filterMsa = 0;
    par.parseParameters(argc, argv, command, true, 0, 0);

    std::vector<std::string> qid_str_vec = Util::split(par.qid, ",");
    std::vector<int> qid_vec;
    for (size_t qid_idx = 0; qid_idx < qid_str_vec.size(); qid_idx++) {
        float qid_float = strtod(qid_str_vec[qid_idx].c_str(), NULL);
        qid_vec.push_back(static_cast<int>(qid_float*100));
    }
    std::sort(qid_vec.begin(), qid_vec.end());

    const bool isCA3M = par.msaFormatMode == Parameters::FORMAT_MSA_CA3M || par.msaFormatMode == Parameters::FORMAT_MSA_CA3M_CONSENSUS;
    const bool shouldWriteNullByte = par.msaFormatMode != Parameters::FORMAT_MSA_STOCKHOLM_FLAT;

    DBReader<DBKeyType> *tDbr = NULL;
    IndexReader *tDbrIdx = NULL;
    DBReader<DBKeyType> *targetHeaderReader = NULL;
    IndexReader *targetHeaderReaderIdx = NULL;
    const bool sameDatabase = (par.db1.compare(par.db2) == 0) ? true : false;

    if (isCA3M == true) {
        Debug(Debug::ERROR) << "Cannot use result2msa with indexed target database for CA3M output\n";
        return EXIT_FAILURE;
    }
    uint16_t extended = DBReader<DBKeyType>::getExtendedDbtype(FileUtil::parseDbType(par.db3.c_str()));
    bool touch = (par.preloadMode != Parameters::PRELOAD_MODE_MMAP);
    tDbrIdx = new IndexReader(par.db2, par.threads,
                              extended & Parameters::DBTYPE_EXTENDED_INDEX_NEED_SRC ? IndexReader::SRC_SEQUENCES : IndexReader::SEQUENCES,
                              (touch) ? (IndexReader::PRELOAD_INDEX | IndexReader::PRELOAD_DATA) : 0);
    tDbr = tDbrIdx->sequenceReader;
    targetHeaderReaderIdx = new IndexReader(par.db2, par.threads,
                                            extended & Parameters::DBTYPE_EXTENDED_INDEX_NEED_SRC ? IndexReader::SRC_HEADERS : IndexReader::HEADERS,
                                            (touch) ? (IndexReader::PRELOAD_INDEX | IndexReader::PRELOAD_DATA) : 0);
    targetHeaderReader = targetHeaderReaderIdx->sequenceReader;

    DBReader<DBKeyType> *qDbr = NULL;
    DBReader<DBKeyType> *queryHeaderReader = NULL;
    if (!sameDatabase) {
        qDbr = new DBReader<DBKeyType>(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA);
        qDbr->open(DBReader<DBKeyType>::NOSORT);
        if (par.preloadMode != Parameters::PRELOAD_MODE_MMAP) {
            qDbr->readMmapedDataInMemory();
        }
        queryHeaderReader = new DBReader<DBKeyType>(par.hdr1.c_str(), par.hdr1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA);
        queryHeaderReader->open(DBReader<DBKeyType>::NOSORT);
        if (par.preloadMode != Parameters::PRELOAD_MODE_MMAP) {
            queryHeaderReader->readMmapedDataInMemory();
        }
    } else {
        qDbr = tDbr;
        queryHeaderReader = targetHeaderReader;
    }
    const unsigned int maxSequenceLength = std::max(tDbr->getMaxSeqLen(), qDbr->getMaxSeqLen());
    // Without deletions the MSA spans the query only, so the per-thread buffers need the longest
    // query, not the longest target: a target database with whole chromosomes would otherwise cost
    // hundreds of bytes per base of its longest entry in every thread. Targets are mapped into
    // buffers that grow on demand, and each hit keeps only its aligned window.
    const unsigned int msaLength = par.allowDeletion ? maxSequenceLength : std::max(qDbr->getMaxSeqLen(), 2u);
    const bool targetIsProfile = Parameters::isEqualDbtype(tDbr->getDbtype(), Parameters::DBTYPE_HMM_PROFILE);

    DBConcat *seqConcat = NULL;
    DBReader<DBKeyType> *refReader = NULL;
    std::string outDb = par.db4;
    std::string outIndex = par.db4Index;
    if (isCA3M == true) {
        std::string refData = outDb + "_sequence.ffdata";
        std::string refIndex = outDb + "_sequence.ffindex";
        // Use only 1 thread for concat to ensure the same order
        seqConcat = new DBConcat(par.db1, par.db1Index, par.db2, par.db2Index, refData, refIndex, 1, MMseqsMPI::isMaster());
        DBConcat hdrConcat(par.hdr1, par.hdr1Index, par.hdr2, par.hdr2Index, outDb + "_header.ffdata", outDb + "_header.ffindex", 1, MMseqsMPI::isMaster(), false, false, false, 2);

#ifdef HAVE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        // When exporting in ca3m, we need to access with SORT_BY_LINE
        // mode in order to keep track of the original line number in the index file.
        refReader = new DBReader<DBKeyType>(refData.c_str(), refIndex.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX);
        refReader->open(DBReader<DBKeyType>::SORT_BY_LINE);

        outDb = par.db4 + "_ca3m.ffdata";
        outIndex = par.db4 + "_ca3m.ffindex";
    }

    DBReader<DBKeyType> resultReader(par.db3.c_str(), par.db3Index.c_str(), par.threads, DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX);
    resultReader.open(DBReader<DBKeyType>::LINEAR_ACCCESS);
    size_t dbFrom = 0;
    size_t dbSize = 0;
#ifdef HAVE_MPI
    resultReader.decomposeDomainByAminoAcid(MMseqsMPI::rank, MMseqsMPI::numProc, &dbFrom, &dbSize);
    Debug(Debug::INFO) << "Compute split from " << dbFrom << " to " << dbFrom + dbSize << "\n";
    std::pair<std::string, std::string> tmpOutput = Util::createTmpFileNames(outDb, outIndex, MMseqsMPI::rank);
#else
    dbSize = resultReader.getSize();
    std::pair<std::string, std::string> tmpOutput = std::make_pair(outDb, outIndex);
#endif

    size_t localThreads = 1;
#ifdef OPENMP
    localThreads = std::max(std::min((size_t)par.threads, resultReader.getSize()), (size_t)1);
#endif

    size_t mode = par.compressed;
    int type = Parameters::DBTYPE_MSA_DB;
    if (isCA3M == true) {
        mode |= Parameters::WRITER_LEXICOGRAPHIC_MODE;
        type = Parameters::DBTYPE_CA3M_DB;
    } else if (par.msaFormatMode == Parameters::FORMAT_MSA_STOCKHOLM_FLAT) {
        type = Parameters::DBTYPE_OMIT_FILE;
    }
    DBWriter resultWriter(tmpOutput.first.c_str(), tmpOutput.second.c_str(), localThreads, mode, type);
    resultWriter.open();

    // + 1 for query
    size_t maxSetSize = resultReader.maxCount('\n') + 1;

    // adjust score of each match state by -0.2 to trim alignment
    SubstitutionMatrix subMat(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0f, -0.2f);
    EvalueComputation evalueComputation(tDbr->getAminoAcidDBSize(), &subMat, par.gapOpen.values.aminoacid(), par.gapExtend.values.aminoacid());
    if (qDbr->getDbtype() == -1 || tDbr->getDbtype() == -1) {
        Debug(Debug::ERROR) << "Please recreate your database or add a .dbtype file to your sequence/profile database\n";
        return EXIT_FAILURE;
    }
    if (Parameters::isEqualDbtype(qDbr->getDbtype(), Parameters::DBTYPE_HMM_PROFILE) && Parameters::isEqualDbtype(tDbr->getDbtype(), Parameters::DBTYPE_HMM_PROFILE)) {
        Debug(Debug::ERROR) << "Only the query OR the target database can be a profile database\n";
        return EXIT_FAILURE;
    }
    Debug(Debug::INFO) << "Query database size: " << qDbr->getSize() << " type: " << qDbr->getDbTypeName() << "\n";
    Debug(Debug::INFO) << "Target database size: " << tDbr->getSize() << " type: " << tDbr->getDbTypeName() << "\n";

    const Sequence::SeqAuxInfo *auxInfo = Sequence::getAuxInfo(qDbr->getDbtype());
    const bool hasReverseMap = (auxInfo != NULL && auxInfo->mapSequenceReverseFn != NULL);
    const unsigned char *num2outputnum = (auxInfo != NULL) ? auxInfo->num2outputnum : NULL;

    const bool isFiltering = par.filterMsa != 0;
    Debug::Progress progress(dbSize - dbFrom);
#pragma omp parallel num_threads(localThreads)
    {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = (unsigned int) omp_get_thread_num();
#endif

        // only needed to realign hits without a backtrace, so only built then
        WindowRealigner *realigner = NULL;
        MultipleAlignment aligner(msaLength, &subMat);
        PSSMCalculator calculator(
            &subMat, msaLength, maxSetSize, par.pcmode, par.pca, par.pcb
#ifdef GAP_POS_SCORING
            , par.gapOpen.values.aminoacid()
            , par.gapPseudoCount
#endif
        );
        MsaFilter filter(msaLength, maxSetSize, &subMat, par.gapOpen.values.aminoacid(), par.gapExtend.values.aminoacid());
        UniprotHeaderSummarizer summarizer;
        Sequence centerSequence(msaLength, qDbr->getDbtype(), &subMat, 0, false, par.compBiasCorrection);
        Sequence edgeSequence(targetIsProfile ? maxSequenceLength : msaLength, tDbr->getDbtype(), &subMat, 0, false, false);

        // which sequences where kept after filtering
        bool *kept = new bool[maxSetSize];
        for (size_t i = 0; i < maxSetSize; ++i) {
            kept[i] = 1;
        }

        char dbKey[255];
        const char *entry[255];
        std::string accession;

        std::vector<std::string> headers;
        headers.reserve(300);

        std::vector<Matcher::result_t> alnResults;
        alnResults.reserve(300);

        std::vector<std::vector<unsigned char>> seqSet;
        seqSet.reserve(300);

        std::vector<DBKeyType> seqKeys;
        seqKeys.reserve(300);

        // where each kept window starts in its target
        std::vector<int> seqOffsets;
        seqOffsets.reserve(300);

        std::string result;
        result.reserve(300 * 1024);
        char buffer[1024 + 32768*4];

#pragma omp for schedule(dynamic, 10)
        for (size_t id = dbFrom; id < (dbFrom + dbSize); id++) {
            progress.updateProgress();
            DBKeyType queryKey = resultReader.getDbKey(id);
            size_t queryId = qDbr->getId(queryKey);
            if (queryId == DB_ENTRY_NOT_FOUND) {
                Debug(Debug::WARNING) << "Invalid query sequence " << queryKey << "\n";
                continue;
            }
            centerSequence.mapSequence(queryId, queryKey, qDbr->getData(queryId, thread_idx), qDbr->getSeqLen(queryId));
            // TODO: Do we still need this?
//            if (centerSequence.L) {
//                // remove last in it is a *
//                if(centerSequence.numSequence[centerSequence.L-1] == 20) {
//                    centerSequence.L--;
//                }
//            }

            size_t centerHeaderId = queryHeaderReader->getId(queryKey);
            if (centerHeaderId == DB_ENTRY_NOT_FOUND) {
                Debug(Debug::WARNING) << "Invalid query header " << queryKey << "\n";
                continue;
            }

            char *centerSequenceHeader = queryHeaderReader->getData(centerHeaderId, thread_idx);
            size_t centerHeaderLength = queryHeaderReader->getEntryLen(centerHeaderId) - 1;

            if (par.msaFormatMode == Parameters::FORMAT_MSA_STOCKHOLM_FLAT) {
                accession = Util::parseFastaHeader(centerSequenceHeader);
            }

            bool isQueryInit = false;
            char *data = resultReader.getData(id, thread_idx);
            while (*data != '\0') {
                Util::parseKey(data, dbKey);

                const DBKeyType key = Util::fast_atoi<DBKeyType>(dbKey);
                // in the same database case, we have the query repeated
                if (key == queryKey && sameDatabase == true) {
                    data = Util::skipLine(data);
                    continue;
                }

                const size_t columns = Util::getWordsOfLine(data, entry, 255);
                const size_t edgeId = tDbr->getId(key);
                if (edgeId == DB_ENTRY_NOT_FOUND) {
                    Debug(Debug::ERROR) << "Sequence " << key << " does not exist in target sequence database\n";
                    EXIT(EXIT_FAILURE);
                }

                const bool hasPositions = columns >= Matcher::ALN_RES_WITHOUT_BT_COL_CNT;
                const bool hasBacktrace = columns > Matcher::ALN_RES_WITHOUT_BT_COL_CNT;
                Matcher::result_t record;
                bool reverseHit = false;
                if (hasPositions) {
                    record = Matcher::parseAlignmentRecord(data);
                    reverseHit = record.qStartPos > record.qEndPos;
                }
                const bool isReverse = hasReverseMap && reverseHit;

                const unsigned int tLen = tDbr->getSeqLen(edgeId);
                int lo = 0, hi = static_cast<int>(tLen) - 1;
                if (hasPositions && targetIsProfile == false) {
                    if (record.dbStartPos >= 0 && record.dbEndPos >= 0) {
                        lo = std::min(record.dbStartPos, record.dbEndPos);
                        hi = std::min(std::max(record.dbStartPos, record.dbEndPos), hi);
                    } else {
                        hi = -1;
                    }
                }
                if (hasPositions && hi < lo) {
                    // no alignment (dbStartPos -1): computeMSA fills the row with gaps
                    alnResults.emplace_back(record);
                    seqSet.emplace_back();
                    seqOffsets.emplace_back(0);
                    seqKeys.emplace_back(key);
                    data = Util::skipLine(data);
                    continue;
                }
                const unsigned int ctxStart = (lo > 0) ? lo - 1 : 0;
                const unsigned int ctxLen = std::min(tLen, static_cast<unsigned int>(hi) + 2) - ctxStart;
                const char *window = tDbr->getDataRange(edgeId, thread_idx, ctxStart, ctxLen);
                if (isReverse) {
                    edgeSequence.mapSequenceReverse(edgeId, key, window, ctxLen);
                } else {
                    edgeSequence.mapSequence(edgeId, key, window, ctxLen);
                }
                #ifdef RIBOSEEK
                // Remap sequence if the database is from GPU
                if (DBReader<unsigned int>::getExtendedDbtype(tDbr->getDbtype()) & Parameters::DBTYPE_EXTENDED_GPU) {
                    char *dbSeqData = tDbr->getDataUncompressed(edgeId) + ctxStart;
                    memcpy(edgeSequence.numSequence, dbSeqData, edgeSequence.L);
                    if (reverseHit) {
                        unsigned char *numSequence = edgeSequence.numSequence;
                        unsigned int i = edgeSequence.L - 1;
                        for (; i >= 4; i -= 4) {
                            numSequence[i] = numSequence[i - 1];
                            numSequence[i - 1] = numSequence[i - 2];
                            numSequence[i - 2] = numSequence[i - 3];
                            numSequence[i - 3] = numSequence[i - 4];
                        }
                        for (; i >= 1; i--) {
                            numSequence[i] = numSequence[i - 1];
                        }
                        // Process for the first position
                        unsigned char *aa2num = subMat.aa2num;
                        switch (numSequence[0]) {
                            case 1:
                            case 5:
                            case 9:
                            case 13:
                            case 16:
                                numSequence[0] = aa2num[(int)'B']; // XA
                                break;
                            case 2:
                            case 4:
                            case 8:
                            case 14:
                            case 17:
                                numSequence[0] = aa2num[(int)'J']; // XC
                                break;
                            case 0:
                            case 7:
                            case 10:
                            case 12:
                            case 18:
                                numSequence[0] = aa2num[(int)'O']; // XG
                                break;
                            case 3:
                            case 6:
                            case 11:
                            case 15:
                            case 19:
                                numSequence[0] = aa2num[(int)'U']; // XU/XT
                                break;
                            default:
                                numSequence[0] = aa2num[(int)'X']; // XX
                                break;
                        }
                    }
                }
                #endif
                // keep the window and shift the hit onto it until the MSA is built
                const unsigned char *win = edgeSequence.numSequence + (lo - ctxStart);
                const unsigned int winLen = hi - lo + 1;
                seqSet.emplace_back(std::vector<unsigned char>(win, win + winLen));
                seqOffsets.emplace_back(lo);
                seqKeys.emplace_back(key);
                if (hasBacktrace) {
                    record.dbStartPos -= lo;
                    record.dbEndPos -= lo;
                    alnResults.emplace_back(record);
                } else {
                    // Recompute if not all the backtraces are present: inside the window, on the
                    // record's strand (a profile target is mapped forward only)
                    if (realigner == NULL) {
                        realigner = new WindowRealigner(qDbr->getDbtype(), &subMat, &evalueComputation,
                                                        par.compBiasCorrection, par.compBiasCorrectionScale,
                                                        par.gapOpen.values.aminoacid(), par.gapExtend.values.aminoacid(), par.zdrop);
                    }
                    if (isQueryInit == false) {
                        realigner->newQuery(&centerSequence, queryId, queryKey, qDbr->getData(queryId, thread_idx), qDbr->getSeqLen(queryId));
                        isQueryInit = true;
                    }
                    alnResults.emplace_back(realigner->align(win, winLen, isReverse && targetIsProfile == false, key, tLen));
                }

                data = Util::skipLine(data);
            }

            MultipleAlignment::MSAResult res = aligner.computeMSA(&centerSequence, seqSet, alnResults, !par.allowDeletion);
            // back to target coordinates for everything written out
            for (size_t i = 0; i < alnResults.size(); i++) {
                if (alnResults[i].dbStartPos >= 0 && alnResults[i].dbEndPos >= 0) {
                    alnResults[i].dbStartPos += seqOffsets[i];
                    alnResults[i].dbEndPos += seqOffsets[i];
                }
            }
            //MultipleAlignment::print(res, &subMat);

            // Remap internal encoding to output encoding (e.g. dinucleotide -> nucleotide)
            if (num2outputnum != NULL) {
                for (size_t k = 0; k < res.setSize; k++) {
                    for (size_t pos = 0; pos < res.centerLength; pos++) {
                        char aa = res.msaSequence[k][pos];
                        if (aa < MultipleAlignment::GAP) {
                            res.msaSequence[k][pos] = num2outputnum[(unsigned char)aa];
                        }
                    }
                }
            }

            if (par.msaFormatMode == Parameters::FORMAT_MSA_FASTADB || par.msaFormatMode == Parameters::FORMAT_MSA_FASTADB_SUMMARY) {
                if (isFiltering) {
                    filter.filter(res.setSize, res.centerLength, static_cast<int>(par.covMSAThr * 100), qid_vec, par.qsc, static_cast<int>(par.filterMaxSeqId * 100), par.Ndiff, par.filterMinEnable, (const char **) res.msaSequence, false);
                    filter.getKept(kept, res.setSize);
                }
                if (par.msaFormatMode == Parameters::FORMAT_MSA_FASTADB_SUMMARY) {
                    // gather headers for summary
                    for (size_t i = 0; i < res.setSize; i++) {
                        if (i == 0) {
                            headers.emplace_back(centerSequenceHeader, centerHeaderLength);
                        } else if (kept[i] == true) {
                            DBKeyType key = seqKeys[i - 1];
                            size_t id = targetHeaderReader->getId(key);
                            char *header = targetHeaderReader->getData(id, thread_idx);
                            size_t length = targetHeaderReader->getEntryLen(id) - 1;
                            headers.emplace_back(header, length);
                        }
                    }
                    result.append(1, '#');
                    result.append(par.summaryPrefix);
                    result.append(1, '-');
                    result.append(SSTR(queryKey));
                    result.append(1, '|');
                    result.append(summarizer.summarize(headers));
                    result.append(1, '\n');
                    headers.clear();
                }

                size_t start = 0;
                if (par.skipQuery == true) {
                    start = 1;
                }
                for (size_t i = start; i < res.setSize; i++) {
                    if (kept[i] == false) {
                        continue;
                    }

                    char *header;
                    size_t length;
                    if (i == 0) {
                        header = centerSequenceHeader;
                        length = centerHeaderLength;
                    } else {
                        DBKeyType key = seqKeys[i - 1];
                        size_t id = targetHeaderReader->getId(key);
                        header = targetHeaderReader->getData(id, thread_idx);
                        length = targetHeaderReader->getEntryLen(id) - 1;
                    }
                    bool isOnlyGap = true;
                    for (size_t pos = 0; pos < res.centerLength; pos++) {
                        char aa = res.msaSequence[i][pos];
                        if (aa != MultipleAlignment::GAP) {
                            isOnlyGap = false;
                            break;
                        }
                    }

                    result.append(1, '>');
                    if(isOnlyGap) {
                        result.append("DUMMY\n");
                    }else{
                        result.append(header, length);
                    }
                    // need to allow insertion in the centerSequence
                    for (size_t pos = 0; pos < res.centerLength; pos++) {
                        char aa = res.msaSequence[i][pos];
                        result.append(1, ((aa < MultipleAlignment::GAP) ? subMat.num2aa[(int) aa] : '-'));
                    }
                    result.append(1, '\n');
                }
            } else if (par.msaFormatMode == Parameters::FORMAT_MSA_STOCKHOLM_FLAT) {
                if (isFiltering) {
                    filter.filter(res.setSize, res.centerLength, static_cast<int>(par.covMSAThr * 100), qid_vec, par.qsc, static_cast<int>(par.filterMaxSeqId * 100), par.Ndiff, par.filterMinEnable, (const char **) res.msaSequence, false);
                    filter.getKept(kept, res.setSize);
                }

                result.append("# STOCKHOLM 1.0\n");
                size_t start = 0;
                if (par.skipQuery == true) {
                    start = 1;
                    result.append("#=GF ID ");
                    result.append(Util::parseFastaHeader(centerSequenceHeader));
                    result.append(1, '\n');
                }
                for (size_t i = start; i < res.setSize; i++) {
                    if (kept[i] == false) {
                        continue;
                    }

                    const char *header;
                    bool isOnlyGap = true;
                    for (size_t pos = 0; pos < res.centerLength; pos++) {
                        char aa = res.msaSequence[i][pos];
                        if (aa != MultipleAlignment::GAP) {
                            isOnlyGap = false;
                            break;
                        }
                    }


                    if (i == 0) {
                        if(isOnlyGap) {
                            header = "DUMMY";
                        }else{
                            header = centerSequenceHeader;
                        }
                    } else {
                        if(isOnlyGap) {
                            header = "DUMMY";
                        }else {
                            DBKeyType key = seqKeys[i - 1];
                            size_t id = targetHeaderReader->getId(key);
                            header = targetHeaderReader->getData(id, thread_idx);
                        }
                    }
                    accession = Util::parseFastaHeader(header);

                    result.append(accession);
                    result.append(1, ' ');
                    // need to allow insertion in the centerSequence
                    for (size_t pos = 0; pos < res.centerLength; pos++) {
                        char aa = res.msaSequence[i][pos];
                        result.append(1, ((aa < MultipleAlignment::GAP) ? subMat.num2aa[(int) aa] : '-'));
                    }
                    result.append(1, '\n');
                }
                result.append("//\n");
            } else if (par.msaFormatMode == Parameters::FORMAT_MSA_A3M || par.msaFormatMode == Parameters::FORMAT_MSA_A3M_ALN_INFO) {
                if (isFiltering) {
                    filter.filter(res.setSize, res.centerLength, static_cast<int>(par.covMSAThr * 100), qid_vec, par.qsc, static_cast<int>(par.filterMaxSeqId * 100), par.Ndiff, par.filterMinEnable, (const char **) res.msaSequence, false);
                    filter.getKept(kept, res.setSize);
                }

                size_t start = (par.skipQuery == true) ? 1 : 0;
                for (size_t i = start; i < res.setSize; i++) {
                    if (kept[i] == false) {
                        continue;
                    }

                    result.push_back('>');
                    bool isOnlyGap = true;
                    for (size_t pos = 0; pos < res.centerLength; pos++) {
                        char aa = res.msaSequence[i][pos];
                        if (aa != MultipleAlignment::GAP) {
                            isOnlyGap = false;
                            break;
                        }
                    }


                    if (i == 0) {
                        if(isOnlyGap){
                            result.append("DUMMY");
                        }else{
                            result.append(Util::parseFastaHeader(centerSequenceHeader));
                        }
                    } else {
                        DBKeyType key = seqKeys[i - 1];
                        size_t id = targetHeaderReader->getId(key);
                        if(isOnlyGap){
                            result.append("DUMMY");
                        }else {
                            result.append(Util::parseFastaHeader(targetHeaderReader->getData(id, thread_idx)));
                        }
                        if (par.msaFormatMode == Parameters::FORMAT_MSA_A3M_ALN_INFO) {
                            size_t len = Matcher::resultToBuffer(buffer, alnResults[i - 1], false);
                            char* data = buffer;
                            data += Util::skipNoneWhitespace(data);
                            result.append(data, len - (data - buffer) - 1);
                        }
                    }
                    result.push_back('\n');

                    // need to allow insertion in the centerSequence
                    if(i == 0){
                        for (size_t pos = 0; pos < res.centerLength; pos++) {
                            char aa = res.msaSequence[i][pos];
                            result.append(1, ((aa < MultipleAlignment::GAP) ? subMat.num2aa[(int) aa] : '-'));
                        }
                        result.append(1, '\n');
                    }else{
                        const std::vector<unsigned char> & seq = seqSet[i-1];
                        // a reverse hit's backtrace runs from qStartPos down against the reverse
                        // complement: walk it backwards in query order and the target from dbEndPos
                        // down, complementing, as computeMSA does
                        const bool reverse = alnResults[i-1].qStartPos > alnResults[i-1].qEndPos;
                        std::string bt = alnResults[i-1].backtrace;
                        if (reverse) {
                            std::reverse(bt.begin(), bt.end());
                        }
                        int seqPos = (reverse ? alnResults[i-1].dbEndPos : alnResults[i-1].dbStartPos) - static_cast<int>(seqOffsets[i-1]);
                        const int seqStep = reverse ? -1 : 1;
                        size_t btPos = 0;

                        for (size_t pos = 0; pos < res.centerLength; pos++) {
                            char aa = res.msaSequence[i][pos];

                            if(aa>=MultipleAlignment::GAP){
                                result.push_back('-');
                            }else if(aa<MultipleAlignment::GAP){
                                result.push_back( subMat.num2aa[(int) aa]);
                                btPos++;
                                seqPos += seqStep;
                            }
                            // skip insert
                            while(btPos < bt.size() && bt[btPos] == 'I') { btPos++;}

                            // add lower case deletions
                            while(btPos < bt.size() && bt[btPos] == 'D') {
                                unsigned char aa = seq[seqPos];
#ifdef RIBOSEEK
                                if (reverse) {
                                    aa = subMat.num2revcompnum[aa];
                                }
                                char letter = subMat.num2aa[num2outputnum ? num2outputnum[aa] : aa];
#else
                                char letter = reverse ? Orf::complement(subMat.num2aa[aa]) : subMat.num2aa[aa];
#endif
                                result.push_back(tolower(letter));
                                btPos++;
                                seqPos += seqStep;
                            }
                        }
                        result.append(1, '\n');
                    }
                }
            } else if (isCA3M == true) {
                size_t filteredSetSize = res.setSize;
                if (isFiltering) {
                    filteredSetSize = filter.filter(res, alnResults, static_cast<int>(par.covMSAThr * 100), qid_vec, par.qsc, static_cast<int>(par.filterMaxSeqId * 100), par.Ndiff, par.filterMinEnable);
                }
                if (par.formatAlignmentMode == Parameters::FORMAT_MSA_CA3M_CONSENSUS) {
                    for (size_t pos = 0; pos < res.centerLength; pos++) {
                        if (res.msaSequence[0][pos] == MultipleAlignment::GAP) {
                            Debug(Debug::ERROR) << "Error in computePSSMFromMSA. First sequence of MSA is not allowed to contain gaps.\n";
                            EXIT(EXIT_FAILURE);
                        }
                    }

                    PSSMCalculator::Profile pssmRes = calculator.computePSSMFromMSA(
                        filteredSetSize, res.centerLength, (const char **) res.msaSequence,
#ifdef GAP_POS_SCORING
                        alnResults,
#endif
                        par.wg, 0.0);
                    result.append(">consensus_");
                    result.append(centerSequenceHeader, centerHeaderLength);
                    for (int pos = 0; pos < centerSequence.L; pos++) {
                        result.push_back(subMat.num2aa[pssmRes.consensus[pos]]);
                    }
                    result.append("\n;");
                } else {
                    result.append(1, '>');
                    result.append(centerSequenceHeader, centerHeaderLength);
                    // Retrieve the master sequence
                    for (int pos = 0; pos < centerSequence.L; pos++) {
                        result.push_back(subMat.num2aa[centerSequence.numSequence[pos]]);
                    }
                    result.append("\n;");
                }
                Matcher::result_t queryAln;
                DBKeyType newQueryKey = seqConcat->dbAKeyMap(queryKey);
                queryAln.qStartPos = 0;
                queryAln.dbStartPos = 0;
                queryAln.backtrace = std::string(centerSequence.L, 'M'); // only matches
                size_t newQueryId = refReader->getId(newQueryKey);
                if (newQueryId == DB_ENTRY_NOT_FOUND) {
                    Debug(Debug::ERROR) << "Compressed A3M target key " << newQueryKey << " cannot be found.\n";
                    EXIT(EXIT_FAILURE);
                }
                CompressedA3M::hitToBuffer(newQueryId, queryAln, result);
                for (size_t i = 0; i < alnResults.size(); ++i) {
                    DBKeyType key = alnResults[i].dbKey;
                    DBKeyType targetKey = seqConcat->dbBKeyMap(key);
                    size_t targetId = refReader->getId(targetKey);
                    if (targetId == DB_ENTRY_NOT_FOUND) {
                        Debug(Debug::ERROR) << "Compressed A3M target key " << targetKey << " cannot be found.\n";
                        EXIT(EXIT_FAILURE);
                    }
                    CompressedA3M::hitToBuffer(targetId, alnResults[i], result);
                }
            }
            resultWriter.writeData(result.c_str(), result.length(), queryKey, thread_idx, shouldWriteNullByte);
            result.clear();

            MultipleAlignment::deleteMSA(&res);
            seqSet.clear();
            seqKeys.clear();
            seqOffsets.clear();
            alnResults.clear();
        }

        delete[] kept;
        delete realigner;
    }
    resultWriter.close(true);
    if (shouldWriteNullByte == false) {
        FileUtil::remove(resultWriter.getIndexFileName());
    }
    resultReader.close();

    if (!sameDatabase) {
        qDbr->close();
        delete qDbr;
        queryHeaderReader->close();
        delete queryHeaderReader;
    }
    if (tDbrIdx == NULL) {
        tDbr->close();
        delete tDbr;
        if (targetHeaderReader != NULL) {
            targetHeaderReader->close();
            delete targetHeaderReader;
        }
    } else {
        delete tDbrIdx;
        delete targetHeaderReaderIdx;
    }

    if (refReader != NULL) {
        refReader->close();
        delete refReader;
    }
    if (seqConcat != NULL) {
        delete seqConcat;
    }

#ifdef HAVE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
    // master reduces results
    if (MMseqsMPI::isMaster()) {
        std::vector<std::pair<std::string, std::string>> splitFiles;
        for (int procs = 0; procs < MMseqsMPI::numProc; procs++) {
            std::pair<std::string, std::string> tmpFile = Util::createTmpFileNames(outDb, outIndex, procs);
            splitFiles.push_back(std::make_pair(tmpFile.first, tmpFile.second));

        }
        DBWriter::mergeResults(outDb, outIndex, splitFiles, isCA3M);
    }
#endif
    return EXIT_SUCCESS;
}
