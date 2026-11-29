#ifndef RIBOSEEK_EXTSORT_H
#define RIBOSEEK_EXTSORT_H
// External sort of fixed-size records within a memory budget: added records fill an in-memory run, which is sorted
// (in parallel) and written to a run file when full; the runs are read back merged (a RunReader per run, a heap of
// their heads). Records that fit the budget are never written. More than MAX_FANIN runs are first merged into fewer,
// so the read buffers stay within the budget too. Records equal under the order may come back in any order.

#include "FastSort.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

// sequential reader of a file of records, buffered; peek() is null at the end (or after a read error: failed())
template <typename R>
class RunReader {
public:
    ~RunReader() {
        if (f != nullptr) fclose(f);
    }
    bool open(const std::string &name, uint64_t records, size_t bufRecords) {
        f = fopen(name.c_str(), "rb");
        if (f == nullptr) {
            bad = true;
            return false;
        }
        left = records;
        buf.resize(static_cast<size_t>(std::max<uint64_t>(1, std::min<uint64_t>(bufRecords, records))));
        return fill();
    }
    const R *peek() const { return pos < end ? &buf[pos] : nullptr; }
    void pop() {
        if (++pos >= end) fill();
    }
    bool failed() const { return bad; }

private:
    bool fill() {
        pos = end = 0;
        if (left == 0) return true;
        const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), left));
        if (fread(buf.data(), sizeof(R), n, f) != n) {
            bad = true;
            left = 0;
            return false;
        }
        left -= n;
        end = n;
        return true;
    }
    FILE *f = nullptr;
    std::vector<R> buf;
    size_t pos = 0, end = 0;
    uint64_t left = 0;
    bool bad = false;
};

template <typename R>
bool writeRecords(FILE *f, const R *r, size_t n) {
    return n == 0 || fwrite(r, sizeof(R), n, f) == n;
}

template <typename R, typename Less>
class ExtSort {
public:
    static const size_t MAX_FANIN = 64;

    explicit ExtSort(Less l = Less()) : less(l) {}
    ~ExtSort() { removeRuns(); }

    // runs as <prefix>.run<k>; memBytes: the in-memory run (and later the read buffers)
    void open(const std::string &filePrefix, size_t memBytes) {
        prefix = filePrefix;
        mem = std::max<size_t>(memBytes, static_cast<size_t>(1) << 20);
        cap = std::max<size_t>(1, mem / sizeof(R));
    }

    bool add(const R *r, size_t n, std::string &err) {
        total += n;
        while (n > 0) {
            const size_t take = std::min(n, cap - run.size());
            run.insert(run.end(), r, r + take);
            r += take;
            n -= take;
            if (run.size() >= cap && spill(err) == false) return false;
        }
        return true;
    }

    // no more records: the last run sorted (written too when there are others), the runs merged down to MAX_FANIN,
    // the readers opened
    bool finish(std::string &err) {
        if (runs.empty()) {
            SORT_PARALLEL(run.begin(), run.end(), less);
            inMemory = true;
            memPos = 0;
            return true;
        }
        if (run.empty() == false && spill(err) == false) return false;
        std::vector<R>().swap(run);
        while (runs.size() > MAX_FANIN) {
            std::vector<Run> group(runs.begin(), runs.begin() + MAX_FANIN);
            runs.erase(runs.begin(), runs.begin() + MAX_FANIN);
            Run merged{prefix + ".run" + std::to_string(nextRun++), 0};
            if (mergeRuns(group, merged, err) == false) return false;
            runs.push_back(merged);
        }
        const size_t perRun = std::max<size_t>(1024, mem / sizeof(R) / runs.size());
        readers.clear();
        heap.clear();
        for (size_t i = 0; i < runs.size(); i++) {
            readers.emplace_back(new RunReader<R>());
            if (readers.back()->open(runs[i].name, runs[i].n, perRun) == false) {
                err = "cannot read " + runs[i].name;
                return false;
            }
            if (readers.back()->peek() != nullptr) heap.push_back(i);
        }
        std::make_heap(heap.begin(), heap.end(), HeadOrder{this});
        return true;
    }

    // the records in order: peek() is null at the end
    const R *peek() const {
        if (inMemory) return memPos < run.size() ? &run[memPos] : nullptr;
        return heap.empty() ? nullptr : readers[heap.front()]->peek();
    }
    void pop() {
        if (inMemory) {
            memPos++;
            return;
        }
        std::pop_heap(heap.begin(), heap.end(), HeadOrder{this});
        RunReader<R> &r = *readers[heap.back()];
        r.pop();
        if (r.peek() != nullptr) {
            std::push_heap(heap.begin(), heap.end(), HeadOrder{this});
        } else {
            heap.pop_back();
        }
    }
    bool failed() const {
        for (const std::unique_ptr<RunReader<R>> &r : readers) {
            if (r->failed()) return true;
        }
        return false;
    }

    uint64_t size() const { return total; }
    size_t runCount() const { return inMemory ? 0 : runs.size(); }
    uint64_t spilled() const { return written; }

    void removeRuns() {
        readers.clear();
        for (const Run &r : runs) unlink(r.name.c_str());
        runs.clear();
    }

private:
    struct Run {
        std::string name;
        uint64_t n;
    };
    struct HeadOrder {
        const ExtSort *s;
        bool operator()(size_t a, size_t b) const { return s->less(*s->readers[b]->peek(), *s->readers[a]->peek()); }
    };

    bool spill(std::string &err) {
        SORT_PARALLEL(run.begin(), run.end(), less);
        Run r{prefix + ".run" + std::to_string(nextRun++), run.size()};
        FILE *f = fopen(r.name.c_str(), "wb");
        if (f == nullptr || writeRecords(f, run.data(), run.size()) == false || fclose(f) != 0) {
            err = "cannot write " + r.name;
            return false;
        }
        written += run.size();
        runs.push_back(r);
        run.clear();
        return true;
    }

    bool mergeRuns(const std::vector<Run> &in, Run &out, std::string &err) {
        const size_t perRun = std::max<size_t>(1024, mem / sizeof(R) / (in.size() + 1));
        std::vector<std::unique_ptr<RunReader<R>>> rd;
        for (const Run &r : in) {
            rd.emplace_back(new RunReader<R>());
            if (rd.back()->open(r.name, r.n, perRun) == false) {
                err = "cannot read " + r.name;
                return false;
            }
        }
        auto order = [&](size_t a, size_t b) { return less(*rd[b]->peek(), *rd[a]->peek()); };
        std::vector<size_t> h;
        for (size_t i = 0; i < rd.size(); i++) {
            if (rd[i]->peek() != nullptr) h.push_back(i);
        }
        std::make_heap(h.begin(), h.end(), order);
        FILE *f = fopen(out.name.c_str(), "wb");
        if (f == nullptr) {
            err = "cannot write " + out.name;
            return false;
        }
        std::vector<R> buf;
        buf.reserve(perRun);
        bool ok = true;
        while (h.empty() == false) {
            std::pop_heap(h.begin(), h.end(), order);
            RunReader<R> &r = *rd[h.back()];
            buf.push_back(*r.peek());
            r.pop();
            if (r.peek() != nullptr) {
                std::push_heap(h.begin(), h.end(), order);
            } else {
                h.pop_back();
            }
            if (buf.size() == perRun) {
                ok = ok && writeRecords(f, buf.data(), buf.size());
                out.n += buf.size();
                buf.clear();
            }
        }
        ok = ok && writeRecords(f, buf.data(), buf.size());
        out.n += buf.size();
        for (const std::unique_ptr<RunReader<R>> &r : rd) ok = ok && r->failed() == false;
        ok = (fclose(f) == 0) && ok;
        rd.clear();
        for (const Run &r : in) unlink(r.name.c_str());
        if (ok == false) err = "cannot merge the runs into " + out.name;
        return ok;
    }

    Less less;
    std::string prefix;
    size_t mem = 0, cap = 1, memPos = 0, nextRun = 0;
    uint64_t total = 0, written = 0;
    bool inMemory = false;
    std::vector<R> run;
    std::vector<Run> runs;
    std::vector<std::unique_ptr<RunReader<R>>> readers;
    std::vector<size_t> heap;
};

#endif
