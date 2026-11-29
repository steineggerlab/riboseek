#ifndef RIBOSEEK_LOCALCOMMANDDECLARATIONS_H
#define RIBOSEEK_LOCALCOMMANDDECLARATIONS_H

#include "Command.h"

extern int splitstrand(int argc, const char **argv, const Command& command);
extern int rnaalign(int argc, const char **argv, const Command& command);
extern int rnagcstat(int argc, const char **argv, const Command& command);
extern int riboseekCreatedb(int argc, const char **argv, const Command& command);
extern int riboseekMakepaddedseqdb(int argc, const char **argv, const Command& command);
extern int riboseekSearch(int argc, const char **argv, const Command& command);
extern int riboseekCluster(int argc, const char **argv, const Command& command);
extern int riboseekLinclust(int argc, const char **argv, const Command& command);
extern int envalign(int argc, const char **argv, const Command& command);
extern int xdropalign(int argc, const char **argv, const Command &command);
extern int chainalign(int argc, const char **argv, const Command &command);
extern int redkmermatcher(int argc, const char **argv, const Command& command);
extern int storecreate(int argc, const char **argv, const Command& command);
extern int storededup(int argc, const char **argv, const Command& command);
extern int pairsfromdb(int argc, const char **argv, const Command& command);
extern int pairjoin(int argc, const char **argv, const Command& command);
extern int pairfilter(int argc, const char **argv, const Command& command);
extern int pairdecide(int argc, const char **argv, const Command& command);
extern int storekmers(int argc, const char **argv, const Command& command);
extern int pairelements(int argc, const char **argv, const Command& command);
extern int storeclust(int argc, const char **argv, const Command& command);
extern int clumerge(int argc, const char **argv, const Command& command);
extern int cluelements(int argc, const char **argv, const Command& command);
extern int cluprune(int argc, const char **argv, const Command& command);
extern int storeunits(int argc, const char **argv, const Command& command);
extern int storetsv(int argc, const char **argv, const Command& command);
extern int riboseekKmermatcher(int argc, const char **argv, const Command& command);
extern int dinucdb(int argc, const char **argv, const Command& command);
extern int mergestrandaln(int argc, const char **argv, const Command& command);
extern int addclustrand(int argc, const char **argv, const Command& command);
extern int splitclustrand(int argc, const char **argv, const Command& command);
extern int generatecm(int argc, const char **argv, const Command& command);
extern int cmbuild(int argc, const char **argv, const Command& command);
extern int cmsearch(int argc, const char **argv, const Command& command);
extern int cmscan(int argc, const char **argv, const Command& command);

#endif
