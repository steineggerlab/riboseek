#ifndef RIBOSEEK_LOCALPARAMETERS_H
#define RIBOSEEK_LOCALPARAMETERS_H

#include "Parameters.h"

class LocalParameters : public Parameters {
public:
    static LocalParameters& getLocalInstance() {
        if (instance == NULL) {
            initParameterSingleton();
        }
        return static_cast<LocalParameters&>(LocalParameters::getInstance());
    }

    LocalParameters();

    static void initInstance() {
        new LocalParameters;
    }

    static const unsigned int DBTYPE_EXTENDED_DINUCLEOTIDE = 64;
    static const unsigned int DBTYPE_EXTENDED_STRAND_SPLIT = 128;
    static const int CM_MODE_INSIDE = 1;

    float cmRegionFlanking;
    float cmScanCutoff;
    int cmMode;
    int cmAlign;
    int cmAlignBanded;
    int cmLocal;
    int swipe;           // rnaalign forward pass: 0 striped, 1 SWIPE
    int gpuSw;           // rnaalign forward pass on the GPU: 0 off (on the CPU, see swipe), 1 on
    int gpuSwMem;        // --gpu-sw: MB of GPU memory for target sequences, 0 = all free
    std::string dbSize;  // string: the parser reads size_t options with atoi, which wraps above 2^32
    double cmliteMsaEvalThr;
    double cmbuildEre;
    double cmbuildSymfrac;
    int cmbuildNoss;
    int cmCalibrate;
    float cmCalibrateLen;
    float cmbuildMinRowCov;
    int cmbuildSsMode;
    int cmbuildFirstIteration;
    int cmbuildMaxSeeds;
    int cmbuildFilterLadder;
    int cmZMode;
    int cmHitDedup;
    int cmMaxHits;
    std::string rscapeBin;
    std::string rscapeArgs;
    std::string targetSplitDb;
    std::string realignQueryDb;

    PARAMETER(PARAM_CM_REGION)
    PARAMETER(PARAM_CM_SCAN_CUTOFF)
    PARAMETER(PARAM_CM_MODE)
    PARAMETER(PARAM_CM_ALIGN)
    PARAMETER(PARAM_CM_ALIGN_BANDED)
    PARAMETER(PARAM_CM_LOCAL)
    PARAMETER(PARAM_DB_SIZE)
    PARAMETER(PARAM_SWIPE)
    PARAMETER(PARAM_GPU_SW)
    PARAMETER(PARAM_GPU_SW_MEM)
    PARAMETER(PARAM_CMLITE_MSA_EVAL)
    PARAMETER(PARAM_CMBUILD_ERE)
    PARAMETER(PARAM_CMBUILD_SYMFRAC)
    PARAMETER(PARAM_CMBUILD_NOSS)
    PARAMETER(PARAM_CM_CALIBRATE)
    PARAMETER(PARAM_CM_CALIBRATE_LEN)
    PARAMETER(PARAM_CMBUILD_MIN_ROW_COV)
    PARAMETER(PARAM_CMBUILD_SS_MODE)
    PARAMETER(PARAM_CMBUILD_FIRST_ITERATION)
    PARAMETER(PARAM_CMBUILD_MAX_SEEDS)
    PARAMETER(PARAM_CMBUILD_FILTER_LADDER)
    PARAMETER(PARAM_CM_Z_MODE)
    PARAMETER(PARAM_CM_HIT_DEDUP)
    PARAMETER(PARAM_CM_MAX_HITS)
    PARAMETER(PARAM_RSCAPE_BIN)
    PARAMETER(PARAM_RSCAPE_ARGS)
    PARAMETER(PARAM_TARGET_SPLIT_DB)
    PARAMETER(PARAM_REALIGN_QUERY_DB)

    std::vector<MMseqsParameter*> splitstrand;
    std::vector<MMseqsParameter*> rnagcstat;
    std::vector<MMseqsParameter*> rnaalign;
    std::vector<MMseqsParameter*> cmbuild;
    std::vector<MMseqsParameter*> cmscan;
};

#endif
