// Exactness test of the Smith-Waterman search with end positions through the public Marv API: scores and both end
// positions of every subject are compared with the scalar reference (metal/marv_sw_endpos_core.h).
#include "marv.h"
#include "metal/marv_sw_endpos_core.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

// the end position search reads PSSMs of exactly MARV_PSSM_ROWS rows (as types.hpp; riboseek builds use 25)
#ifndef MARV_PSSM_ROWS
#define MARV_PSSM_ROWS 21
#endif
static const int kAlphabet = MARV_PSSM_ROWS;

static long checked = 0, failures = 0;

struct Case {
    const char* name;
    std::vector<int> queryLengths;
    int numSubjects, minLength, maxLength, letters; // letters: size of the alphabet the sequences use
    int match, mismatchLow, mismatchHigh; // PSSM: match for the query letter, uniform in [low, high] otherwise
    int gapOpen, gapExtend;
    bool plant;                           // add mutated copies of the query as subjects
    bool subset, sorted;
};

static void runCase(const Case& c) {
    std::mt19937 rng(4711);
    auto uniform = [&](int lo, int hi) { return lo + (int) (rng() % (unsigned) (hi - lo + 1)); };
    for (int L : c.queryLengths) {
        std::vector<char> query(L);
        for (char& q : query) q = (char) uniform(0, c.letters - 1);
        std::vector<int8_t> pssm((size_t) kAlphabet * L);
        for (int8_t& v : pssm) v = (int8_t) uniform(c.mismatchLow, c.mismatchHigh);
        for (int i = 0; i < L; i++) pssm[(size_t) query[i] * L + i] = (int8_t) c.match;

        std::vector<std::vector<char>> subjects;
        for (int s = 0; s < c.numSubjects; s++) {
            std::vector<char> seq(uniform(c.minLength, c.maxLength));
            for (char& x : seq) x = (char) uniform(0, c.letters - 1);
            subjects.push_back(seq);
        }
        if (c.plant) {
            subjects.push_back(query);
            for (int s = 0; s < 12; s++) { // substitutions, insertions and deletions, some of them long
                std::vector<char> seq;
                for (int i = 0; i < L; i++) {
                    const int event = uniform(0, 199);
                    if (event < 6) seq.push_back((char) uniform(0, c.letters - 1));
                    else if (event == 6) i += uniform(0, 40);
                    else if (event == 7) for (int k = uniform(1, 40); k > 0; k--) seq.push_back((char) uniform(0, c.letters - 1));
                    else seq.push_back(query[i]);
                }
                subjects.push_back(seq);
            }
        }
        if (c.sorted) std::stable_sort(subjects.begin(), subjects.end(), [](const std::vector<char>& a, const std::vector<char>& b) { return a.size() < b.size(); });

        std::vector<char> data;
        std::vector<size_t> offsets;
        std::vector<int32_t> lengths;
        for (const std::vector<char>& seq : subjects) {
            offsets.push_back(data.size());
            lengths.push_back((int32_t) seq.size());
            data.insert(data.end(), seq.begin(), seq.end());
            while (data.size() % 4) data.push_back((char) (kAlphabet - 1));
        }
        offsets.push_back(data.size());
        data.resize(data.size() + 16, (char) (kAlphabet - 1));
        const size_t dataSize = offsets.back();

        std::vector<int32_t> ids;
        for (size_t s = 0; s < subjects.size(); s++) if (!c.subset || uniform(0, 2) == 0) ids.push_back((int32_t) s);
        std::vector<Marv::Result> results(ids.size(), Marv::Result(0, 0, -1, -1));
        {
            Marv marv(subjects.size(), kAlphabet);
            void* handle = marv.loadDb(data.data(), offsets.data(), lengths.data(), dataSize);
            marv.setDb(handle);
            const Marv::Stats stats = marv.search_scoreEndpos(results.data(), query.data(), L, pssm.data(), (int) ids.size(),
                Marv::SMITH_WATERMAN_ENDPOS, c.gapOpen, c.gapExtend, true, true, c.subset ? &ids : nullptr);
            if (stats.results != ids.size()) { failures++; fprintf(stderr, "FAIL: %s L=%d: %zu of %zu results\n", c.name, L, stats.results, ids.size()); continue; }
        }
        std::vector<char> seen(subjects.size(), 0);
        std::vector<int> H(L), F(L);
        for (const Marv::Result& r : results) {
            if (r.id >= subjects.size() || seen[r.id]) { failures++; fprintf(stderr, "FAIL: %s L=%d: invalid or repeated id %u\n", c.name, L, r.id); continue; }
            seen[r.id] = 1;
            const MarvSwEndposResult e = marvSwEndposOne(data.data() + offsets[r.id], lengths[r.id], pssm.data(), L, L, kAlphabet,
                nullptr, false, c.gapOpen, c.gapExtend, H.data(), F.data());
            checked++;
            if (r.score != e.score || (e.score > 0 && (r.dbEndPos != e.subjectEndExcl - 1 || r.qEndPos != e.queryEndExcl - 1))) {
                if (failures++ < 20) fprintf(stderr, "FAIL: %s L=%d subject %u (length %d): score %d ends %d/%d, expected %d %d/%d\n", c.name, L, r.id,
                    lengths[r.id], r.score, r.dbEndPos, r.qEndPos, e.score, e.subjectEndExcl - 1, e.queryEndExcl - 1);
            }
        }
    }
}

int main() {
    if (Marv::getDeviceIds().empty()) { fprintf(stderr, "no device\n"); return 2; }
    std::vector<int> everyLength;
    for (int L = 1; L <= 800; L += L < 70 ? 1 : 13) everyLength.push_back(L);
    const std::vector<int> kernelBorders{31, 32, 33, 255, 256, 257, 320, 321, 640, 641, 767, 768, 769, 770, 1536, 1537, 2304, 2305, 4021};
    const Case cases[] = {
        // name, queries, subjects, lengths, letters, match, mismatches, gaps, plant, subset, ascii, sorted
        {"every length", everyLength, 60, 0, 300, kAlphabet, 11, -8, 2, -23, -1, true, false, true},
        {"kernel borders", kernelBorders, 150, 1, 900, kAlphabet, 11, -8, 2, -23, -1, true, false, true},
        // few score values: many ties between subject ends, query ends, lanes and tiles
        {"ties", kernelBorders, 100, 1, 600, 4, 1, -1, -1, -1, -1, false, false, true},
        {"ties, cheap gaps", {40, 300, 800, 1600}, 100, 1, 600, 4, 2, -3, 0, -2, -1, true, false, true},
        {"no positive score", {20, 900}, 50, 1, 100, kAlphabet, -1, -8, -1, -23, -1, false, false, true},
        // scores above 16 bits
        {"int32", {300, 760, 1000, 3000}, 40, 1, 500, kAlphabet, 127, -20, 5, -23, -1, true, false, true},
        {"subset", {75, 130, 1000}, 600, 1, 900, kAlphabet, 11, -8, 2, -23, -1, true, true, true},
        {"unsorted", {75, 1000}, 300, 0, 900, kAlphabet, 11, -8, 2, -11, -1, true, false, false},
        {"long subjects", {100, 4000}, 10, 8000, 20000, kAlphabet, 11, -8, 2, -23, -1, true, false, true},
    };
    for (const Case& c : cases) {
        const long before = failures, checkedBefore = checked;
        runCase(c);
        printf("%-18s %6ld alignments, %ld failures\n", c.name, checked - checkedBefore, failures - before);
    }
    printf("libmarv Smith-Waterman test: %ld alignments, %ld failures\n", checked, failures);
    return failures ? 1 : 0;
}
