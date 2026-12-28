#ifndef RIBOSEEK_CMCALIBRATE_H
#define RIBOSEEK_CMCALIBRATE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* In-memory, reentrant Infernal cmcalibrate for one CM (ASCII INFERNAL1/a text).
 *
 * Runs the same exponential-tail calibration as `cmcalibrate` (serial path,
 * default options, --seed 181) and returns the input text with the four ECM
 * lines inserted before the "CM" line, i.e. what `cmcalibrate` writes minus
 * its COM line. Nothing is printed and no files are touched, so several
 * threads may calibrate different CMs at once.
 *
 *   L_mb        random sequence length in Mb (cmcalibrate -L, default 1.6)
 *   use_random  0: Infernal default background (genome-like HMM),
 *               1: iid sequence from the CM's null model (cmcalibrate --random)
 *   only_mode   -1: all four modes (normal calibration, ECM lines).
 *               0..3: only that Infernal EXP_CM_* mode (GC 0, GI 1, LC 2, LI 3), for training data:
 *               the fit is written as one "COM" line ("COM    [riboseek one-mode calibration] ECMGI ...")
 *               and NO ECM lines (Infernal needs all four); riboseek cmsearch reads the COM line
 *               when it searches in that mode.
 *   ret_text    malloc'ed calibrated CM text, caller frees
 *   errbuf      at least 128 bytes; set on failure
 *
 * Returns 0 on success.
 */
int riboseek_cmcalibrate(const char *cmtext, size_t len, double L_mb, int use_random, int only_mode,
                         char **ret_text, size_t *ret_len, char *errbuf);

#ifdef __cplusplus
}
#endif

#endif
