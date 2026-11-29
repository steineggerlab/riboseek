#ifndef RIBOSEEK_STOREUNITS_H
#define RIBOSEEK_STOREUNITS_H
// Files of fixed-size records over a sequence store (SeqStore.h): a read-only mapping (Mapped) and a round's units
// (Units: a file of increasing uint64 store ids, or the store directory itself for every id).

#include "FileUtil.h"

#include <cstdint>
#include <string>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// a read-only mapping of a file of fixed-size records
template <typename R>
class Mapped {
public:
    ~Mapped() {
        if (data != nullptr && bytes > 0) munmap(const_cast<R *>(data), bytes);
    }
    bool open(const std::string &f, std::string &err) {
        const int fd = ::open(f.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) != 0) {
            if (fd >= 0) ::close(fd);
            err = "cannot open " + f;
            return false;
        }
        bytes = st.st_size;
        n = bytes / sizeof(R);
        if (bytes > 0) {
            void *p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
            if (p == MAP_FAILED) {
                ::close(fd);
                err = "cannot map " + f;
                return false;
            }
            data = static_cast<const R *>(p);
        }
        ::close(fd);
        return true;
    }
    size_t size() const { return n; }
    const R &operator[](size_t i) const { return data[i]; }
    const R *begin() const { return data; }
    const R *end() const { return data + n; }

private:
    const R *data = nullptr;
    size_t bytes = 0, n = 0;
};

// the round's units: a mapped id file or every store id
class Units {
public:
    bool open(const std::string &f, uint64_t storeSize, std::string &err) {
        if (FileUtil::directoryExists(f.c_str())) {
            all = storeSize;
            return true;
        }
        if (ids.open(f, err) == false) return false;
        for (size_t i = 0; i < ids.size(); i++) {
            if (ids[i] >= storeSize || (i > 0 && ids[i] <= ids[i - 1])) {
                err = f + ": ids must increase and lie in the store (entry " + std::to_string(i) + ")";
                return false;
            }
        }
        return true;
    }
    size_t size() const { return all > 0 ? all : ids.size(); }
    uint64_t operator[](size_t i) const { return all > 0 ? i : ids[i]; }

private:
    Mapped<uint64_t> ids;
    uint64_t all = 0;
};
#endif
