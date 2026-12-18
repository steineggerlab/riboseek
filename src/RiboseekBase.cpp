#include "LocalParameters.h"
#include "LocalCommandDeclarations.h"
#include "DownloadDatabase.h"
#include "Prefiltering.h"

LocalParameters& localPar = LocalParameters::getLocalInstance();

void updateValidation() {}
void (*validatorUpdate)(void) = updateValidation;

std::vector<KmerThreshold> externalThreshold = {};
std::vector<DatabaseDownload> externalDownloads = {};

std::vector<Command> riboseekCommands = {
    {"splitstrand", splitstrand, &localPar.splitstrand, COMMAND_SEQUENCE,
            "Split database into forward and reverse complement strand entries",
            NULL,
            "Martin Steinegger <martin.steinegger@snu.ac.kr>",
            "<i:queryDB> <o:strandDB>",
            CITATION_MMSEQS2, {{"queryDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"strandDB", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::sequenceDb }}},
    {"createdb", riboseekCreatedb, &localPar.createdb, COMMAND_DATABASE_CREATION,
            "Convert FASTA/Q file(s) to a sequence DB (and, for nucleotides, its GC statistic)",
            "# Create a sequence database from multiple FASTA files\n"
            "riboseek createdb file1.fa file2.fa.gz file3.fa sequenceDB\n\n"
            "# Create a seqDB from stdin\n"
            "cat seq.fasta | riboseek createdb stdin sequenceDB\n\n"
            "# A nucleotide DB also gets sequenceDB.gcstat (as `riboseek rnagcstat sequenceDB`),\n"
            "# which search uses instead of sampling the target at every run.\n"
            "# `riboseek base:createdb` runs plain MMseqs createdb without it.\n",
            "Martin Steinegger <martin.steinegger@snu.ac.kr>",
            "<i:fastaFile1[.gz|.bz2]> ... <i:fastaFileN[.gz|.bz2]>|<i:stdin> <o:sequenceDB>",
            CITATION_MMSEQS2, {{"fast[a|q]File[.gz|bz2]|stdin", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA | DbType::VARIADIC, &DbValidator::flatfileStdinAndGeneric },
                                      {"sequenceDB", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::flatfile }}},
    {"makepaddedseqdb", riboseekMakepaddedseqdb, &localPar.makepaddedseqdb, COMMAND_HIDDEN,
            "Generate a padded sequence DB (and copy its GC statistic)",
            "Generate a padded sequence DB for GPU search; sequenceIndexDB.gcstat is copied from\n"
            "sequenceDB.gcstat, or computed from sequenceDB when it has none.\n"
            "`riboseek base:makepaddedseqdb` runs the plain MMseqs module.\n",
            "Milot Mirdita <milot@mirdita.de> & Martin Steinegger <martin.steinegger@snu.ac.kr>",
            "<i:sequenceDB> <o:sequenceDB>",
            CITATION_GPU, {{"sequenceDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA|DbType::NEED_HEADER, &DbValidator::sequenceDb },
                                      {"sequenceIndexDB", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::sequenceDb }}},
    {"rnagcstat", rnagcstat, &localPar.rnagcstat, COMMAND_SEQUENCE,
            "Precompute a target database's GC statistic for E-value calibration",
            "# Pay the database scan once, instead of sampling it on every search\n"
            "riboseek rnagcstat targetDB\n",
            "Sukhwan Park <sukhwan.park@snu.ac.kr>",
            "<i:targetDB>",
            CITATION_MMSEQS2, {{"targetDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb }}},
    {"rnaalign", rnaalign, &localPar.rnaalign, COMMAND_ALIGNMENT,
            "RNA-aware gapped local alignment with dinucleotide scoring",
            NULL,
            "Martin Steinegger <martin.steinegger@snu.ac.kr>",
            "<i:queryDB> <i:targetDB> <i:resultDB> <o:alignmentDB>",
            CITATION_MMSEQS2, {{"queryDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"targetDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"resultDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::resultDb },
                                      {"alignmentDB", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::alignmentDb }}},
    {"search", riboseekSearch, &localPar.searchworkflow, COMMAND_MAIN,
            "RNA homology search with dinucleotide profiles",
            "# Search RNA query against RNA target database\n"
            "riboseek search queryDB targetDB resultDB tmp\n\n"
            "# Iterative profile search\n"
            "riboseek search queryDB targetDB resultDB tmp --num-iterations 3\n",
            "Martin Steinegger <martin.steinegger@snu.ac.kr>",
            "<i:queryDB> <i:targetDB> <o:resultDB> <tmpDir>",
            CITATION_MMSEQS2, {{"queryDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"targetDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"resultDB", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::alignmentDb },
                                      {"tmpDir", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::directory }}},
    {"cmsearch", cmsearch, &localPar.cmscan, COMMAND_ALIGNMENT,
            "CM search with in-tree CYK/Inside dynamic programming",
            "riboseek cmsearch queryCMDB targetDB resultDB alignmentDB\n"
            "CMs calibrated with Infernal cmcalibrate (cmbuild --cm-calibrate 1/2, or 3 for the default glocal\n"
            "Inside mode only) get Infernal E-values (-e applies) with the database size Z = residues rescanned\n"
            "for that query (its windows, per strand scanned), as rMSA; --cm-z-mode 1 uses the full candidate\n"
            "targets, --db-size N sets Z = 2N (whole database). Uncalibrated CMs report E = 1.\n"
            "Defaults give rMSA's hit list: -e 0.01 --cm-hit-dedup 1 --cm-max-hits 65535.\n"
            "Old behaviour (all hits, target order): -e inf --cm-hit-dedup 0 --cm-max-hits 0\n",
            "Martin Steinegger <martin.steinegger@snu.ac.kr>",
            "<i:queryCMDB> <i:targetDB> <i:resultDB> <o:alignmentDB>",
            CITATION_MMSEQS2, {{"queryCMDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::genericDb },
                                      {"targetDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"resultDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::resultDb },
                                      {"alignmentDB", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::alignmentDb }}},
    {"cmscan", cmscan, &localPar.cmscan, COMMAND_HIDDEN,
            "Compatibility alias for cmsearch",
            "riboseek cmscan queryCMDB targetDB resultDB alignmentDB\n",
            "Martin Steinegger <martin.steinegger@snu.ac.kr>",
            "<i:queryCMDB> <i:targetDB> <i:resultDB> <o:alignmentDB>",
            CITATION_MMSEQS2, {{"queryCMDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::genericDb },
                                      {"targetDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"resultDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::resultDb },
                                      {"alignmentDB", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::alignmentDb }}},
    {"generatecm", generatecm, &localPar.result2profile, COMMAND_PROFILE,
            "Generate CM-like profile DB from query/target/result DBs",
            "riboseek generatecm queryDB targetDB resultDB queryCM\n",
            "Martin Steinegger <martin.steinegger@snu.ac.kr>",
            "<i:queryDB> <i:targetDB> <i:resultDB> <o:queryCM>",
            CITATION_MMSEQS2, {{"queryDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"targetDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"resultDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::resultDb },
                                      {"queryCM", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::profileDb }}},
    {"cmbuild", cmbuild, &localPar.cmbuild, COMMAND_PROFILE,
            "Build CMs from search results or from an MSA DB",
            "riboseek cmbuild queryDB targetDB resultDB outputCMDB\n"
            "targetDB and resultDB may be comma-separated lists of equal length. cmbuild then writes\n"
            "<outputCMDB>_target_merged and <outputCMDB>_result_merged (all rows, keys renumbered); pass these\n"
            "to cmsearch and result2msa. The iteration-1 seed rows go to <outputCMDB>_seed_merged\n"
            "(--cmbuild-first-iteration 2: from the first target/result pair only).\n"
            "Default seed (rMSA-like): iteration-1 hits of a multi-iteration search with E <= 0.1, the 65,535\n"
            "best by score, filtered --max-seq-id 0.99 --cov 0.5 --diff 0 (0.9 above 5,000 rows).\n"
            "Add --cm-calibrate 3 so cmsearch reports E-values.\n"
            "Old behaviour (all hits as seed, no filter): --cmbuild-first-iteration 0 --cmlite-msa-eval inf\n"
            "  --cmbuild-max-seeds 0 --filter-msa 0 --diff 128\n"
            "riboseek cmbuild msaDB outputCMDB\n"
            "msaDB entries: Stockholm (convertmsa), aligned FASTA or A3M (result2msa --msa-format-mode 2-6);\n"
            "the first row is the reference row.\n"
            "--cmbuild-ss-mode 1 takes SS_cons from R-scape CaCoFold (R-scape --cacofold) on each MSA:\n"
            "riboseek cmbuild msaDB outputCMDB --cmbuild-ss-mode 1 --rscape-bin /path/to/R-scape\n",
            "Martin Steinegger <martin.steinegger@snu.ac.kr>",
            "<i:queryDB> <i:targetDB> <i:resultDB> <o:outputCMDB>",
            CITATION_MMSEQS2, {{"queryDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"targetDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::sequenceDb },
                                      {"resultDB", DbType::ACCESS_MODE_INPUT, DbType::NEED_DATA, &DbValidator::resultDb },
                                      {"outputCMDB", DbType::ACCESS_MODE_OUTPUT, DbType::NEED_DATA, &DbValidator::genericDb }}},
};
