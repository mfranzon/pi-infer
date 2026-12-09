#include "resident_weights.hpp"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace pi {

namespace {
constexpr uint64_t kPage = 4096;
constexpr size_t kChunk = 8u << 20;
uint64_t down(uint64_t v) { return v / kPage * kPage; }
uint64_t up(uint64_t v) { return (v + kPage - 1) / kPage * kPage; }
} // namespace

ResidentWeights::ResidentWeights(const ModelFile &model, const std::function<bool(const TensorInfo &)> &keep) {
    if (model.pimPath().empty()) return;
    const auto start = std::chrono::steady_clock::now();
    struct Span {
        uint64_t begin, end; // file offsets, page-aligned
        const uint8_t *mapped;
    };
    std::vector<Span> spans;
    struct Kept {
        uint64_t offset;
        const uint8_t *mapped;
        size_t length;
    };
    std::vector<Kept> kept;
    for (const TensorInfo &t : model.tensors()) {
        if (!keep(t) || t.nbytes == 0) continue;
        const uint64_t offset = model.fileOffset(t);
        kept.push_back({offset, t.data, size_t(t.nbytes)});
        // the page-aligned span; `mapped` is where its first byte is in the mapping
        spans.push_back({down(offset), up(offset + t.nbytes), t.data - (offset - down(offset))});
    }
    std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) { return a.begin < b.begin; });
    std::sort(kept.begin(), kept.end(), [](const Kept &a, const Kept &b) { return a.offset < b.offset; });
    std::vector<Span> merged;
    for (const Span &s : spans) {
        if (!merged.empty() && s.begin <= merged.back().end) merged.back().end = std::max(merged.back().end, s.end);
        else merged.push_back(s);
    }
    for (const Span &s : merged) regionBytes_ += s.end - s.begin;
    if (regionBytes_ == 0) return;
    region_ = ::mmap(nullptr, regionBytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region_ == MAP_FAILED) {
        region_ = nullptr;
        throw std::runtime_error("resident weights: cannot allocate " + std::to_string(regionBytes_) + " bytes");
    }
    locked_ = ::mlock(region_, regionBytes_) == 0; // best effort: an unprivileged limit is often 8 MB

    int fd = -1;
#ifdef O_DIRECT
    fd = ::open(model.pimPath().c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    direct_ = fd >= 0;
#endif
    if (fd < 0) fd = ::open(model.pimPath().c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("resident weights: cannot open " + model.pimPath());
    try {
        uint8_t *at = static_cast<uint8_t *>(region_);
        for (const Span &s : merged) {
            const uint64_t fileSize = model.fileSize();
            for (uint64_t pos = s.begin; pos < s.end;) {
                size_t n = size_t(std::min<uint64_t>(kChunk, s.end - pos));
                ssize_t got = ::pread(fd, at + (pos - s.begin), n, off_t(pos));
                if (got < 0 && errno == EINVAL && direct_) { // this file system refuses O_DIRECT
                    ::close(fd);
                    fd = ::open(model.pimPath().c_str(), O_RDONLY | O_CLOEXEC);
                    direct_ = false;
                    got = ::pread(fd, at + (pos - s.begin), n, off_t(pos));
                }
                // a final partial page: the file ends inside it
                if (got < 0 || (got < ssize_t(n) && pos + uint64_t(got) < fileSize))
                    throw std::runtime_error("resident weights: read failed: " + std::string(std::strerror(errno)));
                if (got == 0) break;
                pos += uint64_t(got);
            }
            bytes_ += size_t(s.end - s.begin);
            at += s.end - s.begin;
        }
        // each kept tensor, at its exact extent (a neighbour's page-rounded span may cover the start of one left out)
        uint8_t *base = static_cast<uint8_t *>(region_);
        uint64_t before = 0;
        size_t next = 0;
        for (const Span &s : merged) {
            for (; next < kept.size() && kept[next].offset < s.end; next++)
                ranges_.push_back({kept[next].mapped, base + before + (kept[next].offset - s.begin), kept[next].length});
            before += s.end - s.begin;
        }
#ifdef POSIX_FADV_DONTNEED
        if (!direct_) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); // not twice in RAM
#endif
    } catch (...) {
        ::close(fd);
        ::munmap(region_, regionBytes_);
        region_ = nullptr;
        throw;
    }
    ::close(fd);
    seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

ResidentWeights::~ResidentWeights() {
    if (region_) ::munmap(region_, regionBytes_);
}

const uint8_t *ResidentWeights::rebase(const uint8_t *mapped) const {
    // ranges_ is in file order, which is address order
    auto it = std::upper_bound(ranges_.begin(), ranges_.end(), mapped,
        [](const uint8_t *p, const Range &r) { return p < r.mapped; });
    if (it == ranges_.begin()) return mapped;
    --it;
    return mapped < it->mapped + it->length ? it->copy + (mapped - it->mapped) : mapped;
}

} // namespace pi
