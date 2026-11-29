#ifndef RIBOSEEK_RECORDBUCKETS_H
#define RIBOSEEK_RECORDBUCKETS_H
// External bucketing of fixed-size records: threads add records to one of n bucket files, staged in memory (per thread,
// then per bucket, the total staging bounded whatever n) and written as large appends; a bucket is later loaded whole.
// The building block of the disk-bounded shuffles (exact dedup by hash, sorting by id range, ...): pick n so that a
// bucket fits the memory budget, and everything else lives on disk.
// With a BucketMemory pool the buckets are kept in memory instead, as long as the pool (shared by several bucket sets)
// has room: the same buckets, without the write and the read back. A set that would go over the pool's limit moves to
// disk (its buckets written out as files) and stays there, so the records only bound the disk, never the memory.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// memory for in-memory buckets, shared by the bucket sets opened with it
struct BucketMemory {
    explicit BucketMemory(uint64_t bytes) : limit(bytes) {}
    const uint64_t limit;
    std::atomic<uint64_t> used{0};
};

template <typename R>
class RecordBuckets {
public:
    ~RecordBuckets() {
        if (reaper.joinable()) reaper.join();
        closeFiles();
        for (size_t b = 0; b < staged.size(); b++) {
            if (disk[b] == 0) release(b);
        }
    }

    // n buckets as <prefix>.<b>; stagingBytes: per-bucket staging in total; memory: keep the buckets in memory while
    // it has room (expected: about how many records will come, reserved up front (address space only, huge pages) so
    // that the buckets rarely grow by copying)
    bool open(const std::string &filePrefix, size_t n, int threads, size_t stagingBytes, std::string &err,
              BucketMemory *memory = nullptr, uint64_t expected = 0) {
        prefix = filePrefix;
        files.assign(n, nullptr);
        counts.assign(n, 0);
        locks.reset(new std::mutex[n]);
        staged.assign(n, std::vector<R>());
        perBucket = std::max<size_t>(1024, std::min<size_t>(1 << 20, stagingBytes / std::max<size_t>(1, n * sizeof(R))));
        pool = (memory != nullptr && memory->limit > 0) ? memory : nullptr;
        spilled = false;
        disk.assign(n, pool == nullptr ? 1 : 0);
        for (size_t b = 0; b < n; b++) {
            if (pool != nullptr) {
                if (expected > 0) reserveHuge(staged[b], std::min<uint64_t>(expected, pool->limit / sizeof(R)) * 5 / (4 * n) + 1024);
                continue;
            }
            files[b] = fopen(name(b).c_str(), "wb");
            if (files[b] == nullptr) {
                err = "cannot create " + name(b);
                return false;
            }
        }
        readers = std::max(1, std::min(threads, MAX_READERS));
        threadRecs.assign(threads, std::vector<R>());
        threadBucket.assign(threads, std::vector<uint32_t>());
        return true;
    }

    size_t buckets() const { return files.size(); }
    uint64_t count(size_t b) const { return counts[b]; }
    // the buckets stayed in memory (after finish)
    bool inMemory() const { return pool != nullptr && spilled == false; }

    void add(int thread, size_t bucket, const R &r) {
        threadRecs[thread].push_back(r);
        threadBucket[thread].push_back(static_cast<uint32_t>(bucket));
        if (threadRecs[thread].size() >= THREAD_STAGE) flush(thread);
    }

    // a thread's staged records to the buckets' staging (grouped by bucket); full bucket stages are appended to disk
    // (in memory: the buckets grow while the pool has room)
    void flush(int thread) {
        std::vector<R> &recs = threadRecs[thread];
        std::vector<uint32_t> &bk = threadBucket[thread];
        const size_t n = recs.size();
        if (n == 0) return;
        const size_t nb = files.size();
        std::vector<size_t> c(nb + 1, 0);
        for (size_t i = 0; i < n; i++) c[bk[i] + 1]++;
        for (size_t b = 0; b < nb; b++) c[b + 1] += c[b];
        std::vector<R> sorted(n);
        std::vector<size_t> pos(c.begin(), c.end() - 1);
        for (size_t i = 0; i < n; i++) sorted[pos[bk[i]]++] = recs[i];
        for (size_t b = 0; b < nb; b++) {
            if (c[b] == c[b + 1]) continue;
            std::lock_guard<std::mutex> lock(locks[b]);
            if (disk[b] == 0) {
                const uint64_t add = (c[b + 1] - c[b]) * sizeof(R);
                if (spilled == false && pool->used.fetch_add(add) + add <= pool->limit) {
                    staged[b].insert(staged[b].end(), sorted.begin() + c[b], sorted.begin() + c[b + 1]);
                    continue;
                }
                if (spilled == false) pool->used.fetch_sub(add);
                spilled = true;
                if (toDisk(b) == false) failed = true;
            }
            staged[b].insert(staged[b].end(), sorted.begin() + c[b], sorted.begin() + c[b + 1]);
            if (staged[b].size() >= perBucket && writeStaged(b) == false) failed = true;
        }
        recs.clear();
        bk.clear();
    }

    // every thread flushed: the rest to disk, files closed (in memory: the buckets as they are)
    bool finish(std::string &err) {
        for (size_t b = 0; b < files.size(); b++) {
            if (disk[b] == 0) {
                if (spilled == false) {
                    counts[b] = staged[b].size();
                    continue;
                }
                if (toDisk(b) == false) failed = true;
            }
            if (writeStaged(b) == false) failed = true;
            std::vector<R>().swap(staged[b]);
        }
        closeFiles();
        if (failed) err = "cannot write the buckets " + prefix + ".*";
        return failed == false;
    }

    bool load(size_t b, std::vector<R> &out, std::string &err) const {
        if (disk[b] == 0) {
            out = staged[b];
            return true;
        }
        out.resize(counts[b]);
        if (counts[b] == 0) return true;
        // read in parallel (a single reader stays far below the NVMe's bandwidth): pieces of READ_PIECE bytes, taken in
        // turn by up to `readers` threads
        const int fd = ::open(name(b).c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot read " + name(b);
            return false;
        }
        const uint64_t bytes = counts[b] * sizeof(R);
        char *dst = reinterpret_cast<char *>(out.data());
        std::atomic<uint64_t> next{0};
        std::atomic<bool> ok{true};
        auto reader = [&]() {
            for (uint64_t at; ok && (at = next.fetch_add(READ_PIECE)) < bytes;) {
                const uint64_t end = std::min(bytes, at + READ_PIECE);
                while (at < end) {
                    const ssize_t got = pread(fd, dst + at, end - at, static_cast<off_t>(at));
                    if (got <= 0) {
                        ok = false;
                        break;
                    }
                    at += static_cast<uint64_t>(got);
                }
            }
        };
        const int n = static_cast<int>(std::min<uint64_t>(readers, (bytes + READ_PIECE - 1) / READ_PIECE));
        std::vector<std::thread> pool;
        for (int t = 1; t < n; t++) pool.emplace_back(reader);
        reader();
        for (std::thread &t : pool) t.join();
        ::close(fd);
        if (ok == false) {
            err = "cannot read " + name(b);
            return false;
        }
        return true;
    }

    // load and remove bucket b (in memory: handed over without a copy, out's old memory freed in the background)
    bool take(size_t b, std::vector<R> &out, std::string &err) {
        if (disk[b] == 0) {
            if (reaper.joinable()) reaper.join();
            std::vector<R> old;
            old.swap(out);
            out.swap(staged[b]);
            pool->used.fetch_sub(out.size() * sizeof(R));
            reaper = std::thread([](std::vector<R> v) { std::vector<R>().swap(v); }, std::move(old));
            return true;
        }
        if (load(b, out, err) == false) return false;
        remove(b);
        return true;
    }

    // bucket b in pieces of up to chunk records (a bucket larger than the memory budget, to split further)
    template <typename F>
    bool stream(size_t b, size_t chunk, F &&fn, std::string &err) const {
        if (counts[b] == 0) return true;
        if (disk[b] == 0) {
            const std::vector<R> &s = staged[b];
            for (size_t done = 0; done < s.size(); done += chunk) fn(s.data() + done, std::min(chunk, s.size() - done));
            return true;
        }
        FILE *f = fopen(name(b).c_str(), "rb");
        if (f == nullptr) {
            err = "cannot read " + name(b);
            return false;
        }
        std::vector<R> buf(std::max<size_t>(1, std::min<size_t>(chunk, counts[b])));
        for (uint64_t done = 0; done < counts[b];) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), counts[b] - done));
            if (fread(buf.data(), sizeof(R), n, f) != n) {
                fclose(f);
                err = "cannot read " + name(b);
                return false;
            }
            fn(buf.data(), n);
            done += n;
        }
        fclose(f);
        return true;
    }

    void remove(size_t b) {
        if (disk[b] == 0) {
            release(b);
            return;
        }
        unlink(name(b).c_str());
    }
    void removeAll() {
        for (size_t b = 0; b < counts.size(); b++) remove(b);
    }

private:
    static const size_t THREAD_STAGE = 1 << 18;
    static const int MAX_READERS = 16;
    static const uint64_t READ_PIECE = uint64_t(16) << 20;

    std::string name(size_t b) const { return prefix + "." + std::to_string(b); }

    bool writeStaged(size_t b) {
        std::vector<R> &s = staged[b];
        if (s.empty()) return true;
        const bool ok = fwrite(s.data(), sizeof(R), s.size(), files[b]) == s.size();
        counts[b] += s.size();
        s.clear();
        return ok;
    }

    // an in-memory bucket to its file (the set has spilled): its records written, their memory returned to the pool
    bool toDisk(size_t b) {
        disk[b] = 1;
        const uint64_t bytes = staged[b].size() * sizeof(R);
        files[b] = fopen(name(b).c_str(), "wb");
        const bool ok = files[b] != nullptr && writeStaged(b);
        pool->used.fetch_sub(bytes);
        std::vector<R>().swap(staged[b]);
        return ok;
    }

    // capacity for n records; huge pages for the faults of a large bucket (the range they cover)
    static void reserveHuge(std::vector<R> &v, size_t n) {
        v.reserve(n);
        const uintptr_t huge = uintptr_t(2) << 20;
        const uintptr_t lo = (reinterpret_cast<uintptr_t>(v.data()) + huge - 1) & ~(huge - 1);
        const uintptr_t hi = (reinterpret_cast<uintptr_t>(v.data() + v.capacity())) & ~(huge - 1);
        if (hi > lo) madvise(reinterpret_cast<void *>(lo), hi - lo, MADV_HUGEPAGE);
    }

    // an in-memory bucket dropped
    void release(size_t b) {
        if (pool != nullptr) pool->used.fetch_sub(staged[b].size() * sizeof(R));
        std::vector<R>().swap(staged[b]);
    }

    void closeFiles() {
        for (FILE *&f : files) {
            if (f != nullptr) fclose(f);
            f = nullptr;
        }
    }

    std::string prefix;
    std::vector<FILE *> files;
    std::vector<uint64_t> counts;
    std::unique_ptr<std::mutex[]> locks;
    std::vector<std::vector<R>> staged;
    size_t perBucket = 1024;
    int readers = 1;
    std::vector<std::vector<R>> threadRecs;
    std::vector<std::vector<uint32_t>> threadBucket;
    bool failed = false;
    BucketMemory *pool = nullptr;
    // the set has moved to disk; per bucket: on disk (its file) or in memory
    std::atomic<bool> spilled{false};
    std::vector<char> disk;
    // frees taken buckets' old memory
    std::thread reaper;
};

#endif
