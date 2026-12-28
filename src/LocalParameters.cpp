#include "LocalParameters.h"
#include "dinuc.out.h"

#include <cfloat>

LocalParameters::LocalParameters() : Parameters(),
    PARAM_CM_REGION(PARAM_CM_REGION_ID, "--cm-region", "CM alignment window",
        "CM alignment window: flanking pad on each side of the prefilter region, as a fraction of the\n"
        "model max hit length W.\n 1.0: full W (default, safest); smaller tightens the window (faster on\n"
        "long/genomic targets, may clip hits near the prefilter edge)\n 0: full target (no windowing)",
        typeid(float), (void *) &cmRegionFlanking,
        "^[0-9]*(\\.[0-9]+)?$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_CM_SCAN_CUTOFF(PARAM_CM_SCAN_CUTOFF_ID, "--cm-scan-cutoff", "CM scan score cutoff",
        "Minimum bit score a window must reach in the CM scan to be considered for alignment",
        typeid(float), (void *) &cmScanCutoff,
        "^-?[0-9]*(\\.[0-9]+)?([eE][-+]?[0-9]+)?$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_CM_MODE(PARAM_CM_MODE_ID, "--cm-mode", "CM scan scoring",
        "CM detection scoring: 0 = CYK (max, faster), 1 = Inside (sum, more sensitive)",
        typeid(int), (void *) &cmMode,
        "^[0-1]$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_CM_ALIGN(PARAM_CM_ALIGN_ID, "--cm-align", "CM alignment method",
        "CM hit alignment:\n0: CYK (max-likelihood parse)\n1: Optimal Accuracy (posterior decoding, higher quality)",
        typeid(int), (void *) &cmAlign,
        "^[0-1]$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_CM_ALIGN_BANDED(PARAM_CM_ALIGN_BANDED_ID, "--cm-align-banded", "CM alignment banding",
        "CM alignment banding:\n0: nonbanded (exact, fails >8GB on large models)\n1: HMM-banded",
        typeid(int), (void *) &cmAlignBanded,
        "^[0-1]$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_CM_LOCAL(PARAM_CM_LOCAL_ID, "--cm-local", "CM alignment mode",
        "CM configuration:\n0: glocal (whole model must align; best for full-length rRNA)\n"
        "1: local (partial model matches via local begins/ends; better for fragmentary/divergent hits)",
        typeid(int), (void *) &cmLocal,
        "^[0-1]$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_SWIPE(PARAM_SWIPE_ID, "--swipe", "SWIPE Smith-Waterman",
        "Forward pass (score and end positions) of the gapped alignment\n"
        "0: striped kernel, one target at a time\n"
        "1: SWIPE kernel, several targets per SIMD register (same results)",
        typeid(int), (void *) &swipe,
        "^[0-1]$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_GPU_SW(PARAM_GPU_SW_ID, "--gpu-sw", "GPU Smith-Waterman",
        "Forward pass (score and end positions) of the gapped alignment on the GPU (CUDA or Metal build)\n"
        "0: on the CPU (see --swipe)\n"
        "1: on the GPU, all hits of a query in one batch",
        typeid(int), (void *) &gpuSw,
        "^[0-1]$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_GPU_SW_MEM(PARAM_GPU_SW_MEM_ID, "--gpu-sw-mem", "GPU Smith-Waterman memory",
        "GPU memory in MB that --gpu-sw may use for target sequences (0: all free GPU memory).\n"
        "Hit lists that need more (or more than the free GPU memory) are aligned on the CPU",
        typeid(int), (void *) &gpuSwMem,
        "^[0-9]+$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_DB_SIZE(PARAM_DB_SIZE_ID, "--db-size", "Database size",
        "Effective database size (0: use actual size)",
        typeid(std::string), (void *) &dbSize,
        "^[0-9]{1,19}$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_CMLITE_MSA_EVAL(PARAM_CMLITE_MSA_EVAL_ID, "--cmlite-msa-eval", "CmLite MSA E-value",
        "Include only hits with <= this E-value when building the cmbuild seed CM (inf: all).\n"
        "All hits from resultDB are still searched afterward; this only filters the CM-building subset.",
        typeid(double), (void *) &cmliteMsaEvalThr,
        "^([0-9eE+.-]+|[iI][nN][fF])$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_CMBUILD_ERE(PARAM_CMBUILD_ERE_ID, "--cmbuild-ere", "cmbuild target relative entropy",
        "cmbuild: target mean match-state relative entropy in bits.\n"
        "Lower: more permissive/sensitive\nhigher: more specific\n<0: Infernal default (0.59 struct / 0.38 no-ss).",
        typeid(double), (void *) &cmbuildEre,
        "^-?[0-9]*(\\.[0-9]+)?$", MMseqsParameter::COMMAND_PROFILE),
    PARAM_CMBUILD_SYMFRAC(PARAM_CMBUILD_SYMFRAC_ID, "--cmbuild-symfrac", "cmbuild match-column fraction",
        "cmbuild: fraction of non-gap residues for an MSA column to become a consensus/match column.\n<0: keep ALL columns (query-centric)\n[0,1]: occupancy-based.",
        typeid(double), (void *) &cmbuildSymfrac,
        "^-?[0-9]*(\\.[0-9]+)?$", MMseqsParameter::COMMAND_PROFILE),
    PARAM_CMBUILD_NOSS(PARAM_CMBUILD_NOSS_ID, "--cmbuild-noss", "cmbuild without secondary structure",
        "cmbuild:\n0: use SS_cons base pairs\n1: build a sequence-only CM (ignore/require-no structure).",
        typeid(int), (void *) &cmbuildNoss,
        "^[0-1]$", MMseqsParameter::COMMAND_PROFILE),
    PARAM_CM_CALIBRATE(PARAM_CM_CALIBRATE_ID, "--cm-calibrate", "Calibrate CM E-values",
        "Run Infernal cmcalibrate on each built CM so cmsearch reports E-values (slow: ~10-90 CPU-min per CM)\n"
        "0: off\n1: Infernal default background (genome-like HMM)\n2: iid background from the CM null model (cmcalibrate --random)\n"
        "3: glocal Inside mode only (~1/4 of the time), written as a COM line; cmsearch uses it in its default\n"
        "   glocal Inside mode (--cm-local 0 --cm-mode 1) and reports E = 1 in other modes",
        typeid(int), (void *) &cmCalibrate,
        "^[0-3]$", MMseqsParameter::COMMAND_PROFILE),
    PARAM_CM_CALIBRATE_LEN(PARAM_CM_CALIBRATE_LEN_ID, "--cm-calibrate-len", "cmcalibrate random length",
        "Random sequence length in Mb searched per CM (cmcalibrate -L)",
        typeid(float), (void *) &cmCalibrateLen,
        "^[0-9]*(\\.[0-9]+)?$", MMseqsParameter::COMMAND_PROFILE | MMseqsParameter::COMMAND_EXPERT),
    PARAM_CMBUILD_MIN_ROW_COV(PARAM_CMBUILD_MIN_ROW_COV_ID, "--cmbuild-min-row-cov", "cmbuild minimum row coverage",
        "Drop MSA rows with non-gap coverage below this fraction",
        typeid(float), (void *) &cmbuildMinRowCov,
        "^[0-9]*(\\.[0-9]+)?$", MMseqsParameter::COMMAND_PROFILE),
    PARAM_CMBUILD_SS_MODE(PARAM_CMBUILD_SS_MODE_ID, "--cmbuild-ss-mode", "cmbuild structure source",
        "Consensus structure (SS_cons) given to cmbuild:\n"
        "0: single-sequence MFE fold of the first (query) row; an MSA DB entry with its own SS_cons keeps it\n"
        "1: R-scape CaCoFold on the final MSA, exact duplicate rows removed (falls back to 0 if R-scape fails)",
        typeid(int), (void *) &cmbuildSsMode,
        "^[0-1]$", MMseqsParameter::COMMAND_PROFILE),
    PARAM_CMBUILD_FIRST_ITERATION(PARAM_CMBUILD_FIRST_ITERATION_ID, "--cmbuild-first-iteration", "cmbuild seed from first iteration",
        "Hits used as the cmbuild seed:\n0: all hits in resultDB\n"
        "1: only the first block of each result list, i.e. the iteration-1 hits of a multi-iteration search\n"
        "   (rows before the first E-value decrease). Later iterations can teach the CM their alignment drift\n"
        "2: as 1, but with comma-separated target/result lists only the first pair's iteration-1 hits seed the CM\n"
        "   (cmsearch still gets every row of every pair through <outputCMDB>_result_merged); one pair: same as 1",
        typeid(int), (void *) &cmbuildFirstIteration,
        "^[0-2]$", MMseqsParameter::COMMAND_PROFILE),
    PARAM_CMBUILD_MAX_SEEDS(PARAM_CMBUILD_MAX_SEEDS_ID, "--cmbuild-max-seeds", "cmbuild maximum seed hits",
        "Use only the N best-scoring seed hits per query (after --cmlite-msa-eval and --cmbuild-first-iteration;\n"
        "rMSA reads 65535). 0: all. With this or --cmbuild-first-iteration 1/2 the seed rows are ordered by score",
        typeid(int), (void *) &cmbuildMaxSeeds,
        "^[0-9]+$", MMseqsParameter::COMMAND_PROFILE),
    PARAM_CMBUILD_FILTER_LADDER(PARAM_CMBUILD_FILTER_LADDER_ID, "--cmbuild-filter-ladder", "cmbuild MSA filter ladder",
        "With --filter-msa 1: if more than N rows (query included) pass the filter at --max-seq-id, filter the seed\n"
        "again at --max-seq-id 0.9 (rMSA's hhfilter -id 99 -> 90 step). 0: off",
        typeid(int), (void *) &cmbuildFilterLadder,
        "^[0-9]+$", MMseqsParameter::COMMAND_PROFILE),
    PARAM_CM_Z_MODE(PARAM_CM_Z_MODE_ID, "--cm-z-mode", "CM E-value search space",
        "Database size Z of CM E-values (--db-size N overrides both with Z = 2N):\n"
        "0: residues rescanned for the query, i.e. its candidate windows (hit +- W) once per strand scanned (rMSA)\n"
        "1: full length of every candidate target, both strands",
        typeid(int), (void *) &cmZMode,
        "^[0-1]$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_CM_HIT_DEDUP(PARAM_CM_HIT_DEDUP_ID, "--cm-hit-dedup", "Drop duplicate CM hits",
        "0: report every hit\n1: drop a hit whose target sequence (aligned span, hit strand) is identical to a\n"
        "   higher-scoring hit, as rMSA's cd-hit-est -c 1 on its pool. Output is then ordered by score",
        typeid(int), (void *) &cmHitDedup,
        "^[0-1]$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_CM_MAX_HITS(PARAM_CM_MAX_HITS_ID, "--cm-max-hits", "Maximum CM hits per query",
        "Keep the N best-scoring hits per query after -e and --cm-hit-dedup (rMSA reads 65535). 0: all.\n"
        "Output is then ordered by score",
        typeid(int), (void *) &cmMaxHits,
        "^[0-9]+$", MMseqsParameter::COMMAND_ALIGN),
    PARAM_RSCAPE_BIN(PARAM_RSCAPE_BIN_ID, "--rscape-bin", "R-scape executable",
        "R-scape executable used by --cmbuild-ss-mode 1 (name in PATH or path)",
        typeid(std::string), (void *) &rscapeBin,
        "^.*$", MMseqsParameter::COMMAND_PROFILE | MMseqsParameter::COMMAND_EXPERT),
    PARAM_RSCAPE_ARGS(PARAM_RSCAPE_ARGS_ID, "--rscape-args", "R-scape arguments",
        "Arguments passed to R-scape by --cmbuild-ss-mode 1; --outdir and --outname are added by cmbuild",
        typeid(std::string), (void *) &rscapeArgs,
        "^.*$", MMseqsParameter::COMMAND_PROFILE | MMseqsParameter::COMMAND_EXPERT),
    PARAM_TARGET_SPLIT_DB(PARAM_TARGET_SPLIT_DB_ID, "--target-split-db", "Pre-split target DB",
        "Pre-computed splitsequence output of the target DB. When given, search reuses it instead of\n"
        "splitting the target again, which saves the splitsequence pass and its temporary copy.\n"
        "Build it with something like: riboseek splitsequence <targetDB> <splitDB> --max-seq-len N --sequence-overlap 0\n"
        "The original target DB must still be passed as the target argument: coordinates are mapped\n"
        "back through it and fragmented hits are re-aligned against it.\n",
        typeid(std::string), (void *) &targetSplitDb,
        "^.*$", MMseqsParameter::COMMAND_PREFILTER),
    PARAM_REALIGN_QUERY_DB(PARAM_REALIGN_QUERY_DB_ID, "--realign-query-db", "Query DB for fragment re-alignment",
        "Strand-split query DB of the current search iteration,\n"
        "set by the search workflow. offsetalignment re-aligns target-split fragments with exactly the\n"
        "query the aligner used: the sequence in the first iteration, the profile in later ones.",
        typeid(std::string), (void *) &realignQueryDb,
        "^.*$", MMseqsParameter::COMMAND_EXPERT)
{
    cmRegionFlanking = 1.0f;  // 1.0 => pad by full W (prior hardcoded behavior)
    cmScanCutoff = 0.0f;
    cmMode = 1;
    cmAlign = 0;
    cmAlignBanded = 1;
    cmLocal = 0;        // config: glocal (current shipped default)
    dbSize = "0";
    swipe = 1;
    gpuSw = 0;
    gpuSwMem = 0;
    cmliteMsaEvalThr = 0.1;       // cmbuild seed: iteration-1 hits with E <= 0.1 (rMSA-equivalent on large DBs)
    cmbuildEre = -1.0;      // <0 => Infernal default target rel-entropy
    cmbuildSymfrac = -1.0;  // <0 => keep all columns (current default)
    cmCalibrate = 0;        // off: cmcalibrate costs ~10-90 CPU-min per CM
    cmCalibrateLen = 1.6f;  // cmcalibrate -L default (Mb)
    cmbuildNoss = 0;        // use SS_cons (current default)
    cmbuildMinRowCov = 0.30f;
    cmbuildSsMode = 0;      // 0: MFE fold of the query row (current default)
    cmbuildFirstIteration = 1;    // seed from the iteration-1 hits only
    cmbuildMaxSeeds = 65535;      // rMSA reads 65,535 rows
    cmbuildFilterLadder = 5000;   // > 5,000 rows at --max-seq-id 0.99 -> refilter at 0.9 (rMSA)
    cmZMode = 0;                  // scanned windows (rMSA)
    cmHitDedup = 1;               // rMSA cd-hit-est -c 1
    cmMaxHits = 65535;            // rMSA reads 65,535 hits
    rscapeBin = "R-scape";
    rscapeArgs = "--cacofold --nofigures --rna";
    targetSplitDb = "";
    realignQueryDb = "";

    // Register dinuc.out as compiled-in matrix and set as default
    scoringMatrixFile = MultiParam<NuclAA<std::string>>(NuclAA<std::string>("dinuc.out", "dinuc.out"));
    seedScoringMatrixFile = MultiParam<NuclAA<std::string>>(NuclAA<std::string>("dinuc.out", "dinuc.out"));
    substitutionMatrices.emplace_back("dinuc.out", dinuc_out, dinuc_out_len);

    // Match reference defaults for dinucleotide search
    alphabetSize = MultiParam<NuclAA<int>>(NuclAA<int>(25, 5));
    maskMode = 0;

    // Search both query strands unless asked otherwise; the E-value covers the strands searched
    strand = 2;
    overrideParameterDescription(PARAM_STRAND,
        "Query strand(s) to search; E-values cover only the strands searched\n0: reverse complement\n1: forward\n2: both");

    cmscan = align;
    cmscan.push_back(&PARAM_CM_REGION);
    cmscan.push_back(&PARAM_CM_SCAN_CUTOFF);
    cmscan.push_back(&PARAM_CM_MODE);
    cmscan.push_back(&PARAM_CM_ALIGN);
    cmscan.push_back(&PARAM_CM_ALIGN_BANDED);
    cmscan.push_back(&PARAM_CM_LOCAL);
    cmscan.push_back(&PARAM_DB_SIZE);
    cmscan.push_back(&PARAM_CM_Z_MODE);
    cmscan.push_back(&PARAM_CM_HIT_DEDUP);
    cmscan.push_back(&PARAM_CM_MAX_HITS);

    rnaalign = align;
    rnaalign.push_back(&PARAM_DB_SIZE);
    rnaalign.push_back(&PARAM_SWIPE);
    rnaalign.push_back(&PARAM_GPU_SW);
    rnaalign.push_back(&PARAM_GPU_SW_MEM);
    rnaalign.push_back(&PARAM_STRAND);

    rnagcstat.push_back(&PARAM_THREADS);
    rnagcstat.push_back(&PARAM_V);

    splitstrand.push_back(&PARAM_STRAND);
    splitstrand.push_back(&PARAM_THREADS);
    splitstrand.push_back(&PARAM_COMPRESSED);
    splitstrand.push_back(&PARAM_V);

    // hhfilter/rMSA-style row filter on the cmbuild input MSA (off by default)
    cmbuild.push_back(&PARAM_FILTER_MSA);
    cmbuild.push_back(&PARAM_FILTER_MAX_SEQ_ID);
    cmbuild.push_back(&PARAM_FILTER_QID);
    cmbuild.push_back(&PARAM_FILTER_QSC);
    cmbuild.push_back(&PARAM_FILTER_COV);
    cmbuild.push_back(&PARAM_FILTER_NDIFF);
    cmbuild.push_back(&PARAM_FILTER_MIN_ENABLE);
    cmbuild.push_back(&PARAM_CMLITE_MSA_EVAL);
    cmbuild.push_back(&PARAM_CMBUILD_FIRST_ITERATION);
    cmbuild.push_back(&PARAM_CMBUILD_MAX_SEEDS);
    cmbuild.push_back(&PARAM_CMBUILD_FILTER_LADDER);
    cmbuild.push_back(&PARAM_CMBUILD_ERE);
    cmbuild.push_back(&PARAM_CMBUILD_SYMFRAC);
    cmbuild.push_back(&PARAM_CMBUILD_NOSS);
    cmbuild.push_back(&PARAM_CMBUILD_MIN_ROW_COV);
    cmbuild.push_back(&PARAM_CMBUILD_SS_MODE);
    cmbuild.push_back(&PARAM_RSCAPE_BIN);
    cmbuild.push_back(&PARAM_RSCAPE_ARGS);
    cmbuild.push_back(&PARAM_CM_CALIBRATE);
    cmbuild.push_back(&PARAM_CM_CALIBRATE_LEN);
    cmbuild.push_back(&PARAM_THREADS);
    cmbuild.push_back(&PARAM_COMPRESSED);
    cmbuild.push_back(&PARAM_V);

    // result2profile needs --strand so the RNA-corrected E-value gets the
    // both-strands doubling (matches MMseqs2 RNA fork behavior)
    result2profile.push_back(&PARAM_STRAND);

    // Top-level search option only: the sub-modules never see it, so it is not
    // added to any list that feeds createParameterString for prefilter/align.
    offsetalignment.push_back(&PARAM_REALIGN_QUERY_DB);
    // the fragment re-aligner computes E-values for the strands searched
    offsetalignment.push_back(&PARAM_STRAND);
    // the fragment re-aligner's E-values use the same database size as rnaalign
    offsetalignment.push_back(&PARAM_DB_SIZE);
    searchworkflow.push_back(&PARAM_TARGET_SPLIT_DB);
    searchworkflow.push_back(&PARAM_DB_SIZE);
    searchworkflow.push_back(&PARAM_SWIPE);
    searchworkflow.push_back(&PARAM_GPU_SW);
    searchworkflow.push_back(&PARAM_GPU_SW_MEM);
    // easy-search was built from searchworkflow before the line above; it hands set options on to search
    easysearchworkflow.push_back(&PARAM_DB_SIZE);
    easysearchworkflow.push_back(&PARAM_SWIPE);
    easysearchworkflow.push_back(&PARAM_GPU_SW);
    easysearchworkflow.push_back(&PARAM_GPU_SW_MEM);
}
