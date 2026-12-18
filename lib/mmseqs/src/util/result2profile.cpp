#include "MsaFilter.h"
#include "Parameters.h"
#include "PSSMCalculator.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "Debug.h"
#include "Util.h"
#include "FileUtil.h"
#include "tantan.h"
#include "IndexReader.h"
#include "Masker.h"
#include "Sequence.h"
#include "WindowRealigner.h"

#ifdef OPENMP
#include <omp.h>
#endif

int result2profile(int argc, const char **argv, const Command &command, bool returnAlnRes) {
    MMseqsMPI::init(argc, argv);

    Parameters &par = Parameters::getInstance();
    // default for result2profile to filter MSA
    par.filterMsa = 1;
    if (returnAlnRes) {
        par.PARAM_INCLUDE_IDENTITY.description = "keep the query (representative) sequence";
        par.PARAM_INCLUDE_IDENTITY.removeCategory(MMseqsParameter::COMMAND_EXPERT);
        par.PARAM_FILTER_MAX_SEQ_ID.removeCategory(MMseqsParameter::COMMAND_EXPERT);
        par.PARAM_FILTER_QID.removeCategory(MMseqsParameter::COMMAND_EXPERT);
        par.PARAM_FILTER_QSC.removeCategory(MMseqsParameter::COMMAND_EXPERT);
        par.PARAM_FILTER_COV.removeCategory(MMseqsParameter::COMMAND_EXPERT);
        par.PARAM_FILTER_NDIFF.removeCategory(MMseqsParameter::COMMAND_EXPERT);
    }
    par.parseParameters(argc, argv, command, false, 0, 0);
    par.evalProfile = (par.evalThr < par.evalProfile || returnAlnRes) ? par.evalThr : par.evalProfile;
    par.printParameters(command.cmd, argc, argv, *command.params);

    std::vector<std::string> qid_str_vec = Util::split(par.qid, ",");
    std::vector<int> qid_vec;
    for (size_t qid_idx = 0; qid_idx < qid_str_vec.size(); qid_idx++) {
        float qid_float = strtod(qid_str_vec[qid_idx].c_str(), NULL);
        qid_vec.push_back(static_cast<int>(qid_float*100));
    }
    std::sort(qid_vec.begin(), qid_vec.end());

    DBReader<unsigned int> resultReader(par.db3.c_str(), par.db3Index.c_str(), par.threads, DBReader<unsigned int>::USE_DATA | DBReader<unsigned int>::USE_INDEX);
    resultReader.open(DBReader<unsigned int>::LINEAR_ACCCESS);
    size_t dbFrom = 0;
    size_t dbSize = 0;
#ifdef HAVE_MPI
    resultReader.decomposeDomainByAminoAcid(MMseqsMPI::rank, MMseqsMPI::numProc, &dbFrom, &dbSize);
    Debug(Debug::INFO) << "Compute split from " << dbFrom << " to " << dbFrom + dbSize << "\n";
    std::pair<std::string, std::string> tmpOutput = Util::createTmpFileNames(par.db4, par.db4Index, MMseqsMPI::rank);
#else
    dbSize = resultReader.getSize();
    std::pair<std::string, std::string> tmpOutput = std::make_pair(par.db4, par.db4Index);
#endif

    size_t localThreads = 1;
#ifdef OPENMP
    localThreads = std::max(std::min((size_t)par.threads, resultReader.getSize()), (size_t)1);
#endif

    DBReader<unsigned int> *tDbr = NULL;
    IndexReader *tDbrIdx = NULL;
    bool templateDBIsIndex = false;
    bool needSrcIndex = false;
    int targetSeqType = -1;
    int targetDbtype = FileUtil::parseDbType(par.db2.c_str());
    if (Parameters::isEqualDbtype(targetDbtype, Parameters::DBTYPE_INDEX_DB)) {
        uint16_t extended = DBReader<unsigned int>::getExtendedDbtype(FileUtil::parseDbType(par.db3.c_str()));
        needSrcIndex = extended & Parameters::DBTYPE_EXTENDED_INDEX_NEED_SRC;
        bool touch = (par.preloadMode != Parameters::PRELOAD_MODE_MMAP);
        tDbrIdx = new IndexReader(par.db2, par.threads,
                                  needSrcIndex ? IndexReader::SRC_SEQUENCES : IndexReader::SEQUENCES,
                                  (touch) ? (IndexReader::PRELOAD_INDEX | IndexReader::PRELOAD_DATA) : 0);
        tDbr = tDbrIdx->sequenceReader;
        templateDBIsIndex = true;
        targetSeqType = tDbr->getDbtype();
    }

    if (templateDBIsIndex == false) {
        tDbr = new DBReader<unsigned int>(par.db2.c_str(), par.db2Index.c_str(), par.threads, DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA);
        tDbr->open(DBReader<unsigned int>::NOSORT);
        targetSeqType = tDbr->getDbtype();
    }

    DBReader<unsigned int> *qDbr = NULL;
    const bool sameDatabase = (par.db1.compare(par.db2) == 0) ? true : false;
    if (!sameDatabase) {
        qDbr = new DBReader<unsigned int>(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA);
        qDbr->open(DBReader<unsigned int>::NOSORT);
        if (par.preloadMode != Parameters::PRELOAD_MODE_MMAP) {
            qDbr->readMmapedDataInMemory();
        }
    } else {
        qDbr = tDbr;
    }
    const unsigned int maxSequenceLength = std::max(tDbr->getMaxSeqLen(), qDbr->getMaxSeqLen());
    const unsigned int msaLength = std::max(qDbr->getMaxSeqLen(), 2u);
    const bool targetIsProfile = Parameters::isEqualDbtype(targetSeqType, Parameters::DBTYPE_HMM_PROFILE);

    // qDbr->readMmapedDataInMemory();
    // make sure to touch target after query, so if there is not enough memory for the query, at least the targets
    // might have had enough space left to be residung in the page cache
    if (sameDatabase == false && templateDBIsIndex == false && par.preloadMode != Parameters::PRELOAD_MODE_MMAP) {
        tDbr->readMmapedDataInMemory();
    }

    int type = Parameters::DBTYPE_HMM_PROFILE;
    const int writePlain = par.profileOutputMode == 1;
    if (par.profileOutputMode == 1) {
        type = Parameters::DBTYPE_OMIT_FILE;
        par.compressed = false;
    } else if (returnAlnRes) {
        type = Parameters::DBTYPE_ALIGNMENT_RES;
        if (needSrcIndex) {
            type = DBReader<unsigned int>::setExtendedDbtype(type, Parameters::DBTYPE_EXTENDED_INDEX_NEED_SRC);
        }
    } else if (par.pcmode == Parameters::PCMODE_CONTEXT_SPECIFIC) {
        type = DBReader<unsigned int>::setExtendedDbtype(type, Parameters::DBTYPE_EXTENDED_CONTEXT_PSEUDO_COUNTS);
    }
    DBWriter resultWriter(tmpOutput.first.c_str(), tmpOutput.second.c_str(), localThreads, par.compressed, type);
    resultWriter.open();

    // + 1 for query
    size_t maxSetSize = resultReader.maxCount('\n') + 1;

    // adjust score of each match state by -0.2 to trim alignment
    SubstitutionMatrix subMat(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0f, -0.2f);
    const bool isDinuc = (DBReader<unsigned int>::getExtendedDbtype(targetDbtype) & Parameters::DBTYPE_EXTENDED_DINUCLEOTIDE) != 0;
    EvalueComputation evalueComputation(tDbr->getAminoAcidDBSize(), &subMat,
                                        par.gapOpen.values.aminoacid(), par.gapExtend.values.aminoacid(),
                                        isDinuc && (par.strand == 2), isDinuc);

    if (qDbr->getDbtype() == -1 || targetSeqType == -1) {
        Debug(Debug::ERROR) << "Please recreate your database or add a .dbtype file to your sequence/profile database\n";
        return EXIT_FAILURE;
    }
    if (Parameters::isEqualDbtype(qDbr->getDbtype(), Parameters::DBTYPE_HMM_PROFILE) && Parameters::isEqualDbtype(targetSeqType, Parameters::DBTYPE_HMM_PROFILE)) {
        Debug(Debug::ERROR) << "Only the query OR the target database can be a profile database\n";
        return EXIT_FAILURE;
    }

    Debug(Debug::INFO) << "Query database size: " << qDbr->getSize() << " type: " << qDbr->getDbTypeName() << "\n";
    Debug(Debug::INFO) << "Target database size: " << tDbr->getSize() << " type: " << Parameters::getDbTypeName(targetSeqType) << "\n";

    const Sequence::SeqAuxInfo *auxInfo = Sequence::getAuxInfo(targetSeqType);
    const bool hasReverseMap = (auxInfo != NULL && auxInfo->mapSequenceReverseFn != NULL);

    const bool isFiltering = par.filterMsa != 0 || returnAlnRes;
    Debug::Progress progress(dbSize - dbFrom);
#pragma omp parallel num_threads(localThreads)
    {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = (unsigned int) omp_get_thread_num();
#endif

        // only needed to realign hits without a backtrace, so only built then
        WindowRealigner *realigner = NULL;
        Masker masker(subMat);
        MultipleAlignment aligner(msaLength, &subMat);
        PSSMCalculator calculator(
            &subMat, msaLength, maxSetSize, par.pcmode, par.pca, par.pcb
#ifdef GAP_POS_SCORING
            , par.gapOpen.values.aminoacid()
            , par.gapPseudoCount
#endif
        );
        MsaFilter filter(msaLength, maxSetSize, &subMat, par.gapOpen.values.aminoacid(), par.gapExtend.values.aminoacid());
        Sequence centerSequence(msaLength, qDbr->getDbtype(), &subMat, 0, false, par.compBiasCorrection);
        Sequence edgeSequence(targetIsProfile ? maxSequenceLength : msaLength,
                              targetSeqType, &subMat, 0, false, false);

        char dbKey[255];
        const char *entry[255];
        char buffer[1024 + 32768*4];
        float * pNullBuffer = new float[msaLength + 1];

        std::vector<Matcher::result_t> alnResults;
        alnResults.reserve(300);

        std::vector<std::vector<unsigned char>> seqSet;
        seqSet.reserve(300);

        // where each kept window starts in its target
        std::vector<int> seqOffsets;
        seqOffsets.reserve(300);

        std::string result;
        result.reserve((msaLength + 1) * Sequence::PROFILE_READIN_SIZE);

#pragma omp for schedule(dynamic, 10)
        for (size_t id = dbFrom; id < (dbFrom + dbSize); id++) {
            progress.updateProgress();

            unsigned int queryKey = resultReader.getDbKey(id);
            size_t queryId = qDbr->getId(queryKey);
            if (queryId == UINT_MAX) {
                Debug(Debug::WARNING) << "Invalid query sequence " << queryKey << "\n";
                continue;
            }
            centerSequence.mapSequence(queryId, queryKey, qDbr->getData(queryId, thread_idx), qDbr->getSeqLen(queryId));

            bool isQueryInit = false;
            char *data = resultReader.getData(id, thread_idx);
            while (*data != '\0') {
                Util::parseKey(data, dbKey);
                const unsigned int key = (unsigned int) strtoul(dbKey, NULL, 10);
                // in the same database case, we have the query repeated
                if (key == queryKey && sameDatabase == true) {
                    if(returnAlnRes && par.includeIdentity){
                        Matcher::result_t res = Matcher::parseAlignmentRecord(data);
                        size_t len = Matcher::resultToBuffer(buffer, res, true);
                        result.append(buffer, len);
                    }

                    data = Util::skipLine(data);
                    continue;
                }

                const size_t columns = Util::getWordsOfLine(data, entry, 255);
                float evalue = 0.0;
                if (returnAlnRes == false && columns >= 4) {
                    evalue = strtod(entry[3], NULL);
                }

                if (returnAlnRes == true || evalue < par.evalProfile) {
                    const size_t edgeId = tDbr->getId(key);
                    if (edgeId == UINT_MAX) {
                        Debug(Debug::ERROR) << "Sequence " << key << " does not exist in target sequence database\n";
                        EXIT(EXIT_FAILURE);
                    }

                    // A record has the hit's positions in its first ALN_RES_WITHOUT_BT_COL_CNT columns and
                    // the backtrace after them. The positions give the strand (reverse if qStartPos > qEndPos)
                    // and the target window, also for a hit that has to be realigned.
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
                        // masked residues (lowercase input, --mask, --mask-lower-case) are stored as code + 32:
                        // unmask them as Sequence::mapSequence does
                        for (int pos = 0; pos < edgeSequence.L; pos++) {
                            if (edgeSequence.numSequence[pos] >= 32) {
                                edgeSequence.numSequence[pos] -= 32;
                            }
                        }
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
                }
                data = Util::skipLine(data);
            }

            // Recompute if not all the backtraces are present
            MultipleAlignment::MSAResult res = aligner.computeMSA(&centerSequence, seqSet, alnResults, true);
            // back to target coordinates before the filter reorders the hits and they are written out
            for (size_t i = 0; i < alnResults.size(); i++) {
                if (alnResults[i].dbStartPos >= 0 && alnResults[i].dbEndPos >= 0) {
                    alnResults[i].dbStartPos += seqOffsets[i];
                    alnResults[i].dbEndPos += seqOffsets[i];
                }
            }
            #ifdef RIBOSEEK
            // If the res[k][pos] is non-canonical letters, change it to ANY
            for (size_t k = 0; k < res.setSize; k++) {
                for (size_t pos = 0; pos < res.centerLength; pos++) {
                    if (res.msaSequence[k][pos] > 15 && res.msaSequence[k][pos] < MultipleAlignment::GAP) {
                        res.msaSequence[k][pos] = MultipleAlignment::ANY;
                    }
                }
            }
            #endif

            // do not count query
            size_t filteredSetSize = (isFiltering == true)  ?
                                     filter.filter(res, alnResults, (int)(par.covMSAThr * 100), qid_vec, par.qsc, (int)(par.filterMaxSeqId * 100), par.Ndiff, par.filterMinEnable)
                                     :
                                     res.setSize;
            if (returnAlnRes) {
                for (size_t i = 0; i < (filteredSetSize - 1); ++i) {
                    size_t len = Matcher::resultToBuffer(buffer, alnResults[i], true);
                    result.append(buffer, len);
                }
            } else {
                for (size_t pos = 0; pos < res.centerLength; pos++) {
                    if (res.msaSequence[0][pos] == MultipleAlignment::GAP) {
                        Debug(Debug::ERROR) << "Error in computePSSMFromMSA. First sequence of MSA is not allowed to contain gaps.\n";
                        EXIT(EXIT_FAILURE);
                    }
                }

                PSSMCalculator::Profile pssmRes = calculator.computePSSMFromMSA(filteredSetSize, res.centerLength,
                                                                                (const char **) res.msaSequence,
#ifdef GAP_POS_SCORING
                                                                                alnResults,
#endif
                                                                                par.wg, 0.0);
                if (writePlain) {
                    result.clear();
                    result.append("Query profile of sequence ");
                    result.append(SSTR(queryKey));
                    result.push_back('\n');
                    calculator.profileToString(result, res.centerLength);
                } else {                                                                
                    if (par.compBiasCorrection == true){
                        SubstitutionMatrix::calcGlobalAaBiasCorrection(&subMat, pssmRes.pssm, pNullBuffer,
                                                                    Sequence::PROFILE_AA_SIZE,
                                                                    res.centerLength);
                    }
                    if (par.maskProfile == true) {
                        masker.maskPssm(centerSequence, par.maskProb, pssmRes);
                    }
                    pssmRes.toBuffer(centerSequence, subMat, result);
                }
            }
            resultWriter.writeData(result.c_str(), result.length(), queryKey, thread_idx, writePlain == false);
            result.clear();
            alnResults.clear();

            MultipleAlignment::deleteMSA(&res);
            seqSet.clear();
            seqOffsets.clear();
        }
        delete[] pNullBuffer;
        delete realigner;
    }
    resultWriter.close(returnAlnRes == false || writePlain == true);
    if (writePlain) {
        FileUtil::remove(par.db4Index.c_str());
    }
    resultReader.close();

    if (!sameDatabase) {
        qDbr->close();
        delete qDbr;
    }
    if (tDbrIdx == NULL) {
        tDbr->close();
        delete tDbr;
    } else {
        delete tDbrIdx;
    }

#ifdef HAVE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
    // master reduces results
    if (MMseqsMPI::isMaster()) {
        std::vector<std::pair<std::string, std::string>> splitFiles;
        for (int procs = 0; procs < MMseqsMPI::numProc; procs++) {
            std::pair<std::string, std::string> tmpFile = Util::createTmpFileNames(par.db4, par.db4Index, procs);
            splitFiles.push_back(std::make_pair(tmpFile.first, tmpFile.second));

        }
        DBWriter::mergeResults(par.db4, par.db4Index, splitFiles);
    }
#endif

    if (MMseqsMPI::isMaster() && returnAlnRes == false) {
        DBReader<unsigned int>::softlinkDb(par.db1, par.db4, DBFiles::SEQUENCE_ANCILLARY);
    }

    return EXIT_SUCCESS;
}

int result2profile(int argc, const char **argv, const Command &command) {
    return result2profile(argc, argv, command, false);
}

int filterresult(int argc, const char **argv, const Command &command) {
    return result2profile(argc, argv, command, true);
}

