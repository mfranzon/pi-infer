#include "ngram_file.hpp"
#include "quant.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace pi {

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("n-gram file: " + what);
}

// The header's fields after the magic, in file order.
struct Header {
    uint32_t version, dtype, cols, rowBytes, rowsPerPage, firstHead, headCount, reserved;
    uint64_t firstRow, rowCount;
};

void checkLayout(DType dtype, uint32_t cols) {
    require(dtype == DType::F32 || dtype == DType::BF16 || dtype == DType::Q8 || dtype == DType::Q4,
        "dtype must be f32, bf16, q8 or q4");
    require(cols > 0 && (!isQuantized(dtype) || cols % kQuantBlock == 0), "q8 and q4 need rows of a multiple of 32");
}

} // namespace

uint32_t NGramFileInfo::rowBytes() const {
    checkLayout(dtype, cols);
    const uint32_t bytes = isQuantized(dtype) ? cols / kQuantBlock * (dtype == DType::Q8 ? 34 : 18)
                                              : cols * uint32_t(dtypeSize(dtype));
    require(bytes <= kNGramPage, "rows longer than a page");
    return bytes;
}

uint64_t NGramFileInfo::fileBytes() const {
    return kNGramPage + (rowCount + rowsPerPage() - 1) / rowsPerPage() * kNGramPage;
}

uint64_t NGramFileInfo::rowOffset(uint64_t i) const {
    const uint64_t perPage = rowsPerPage();
    return kNGramPage + i / perPage * kNGramPage + i % perPage * rowBytes();
}

void encodeNGramRow(const float *row, DType dtype, uint32_t cols, uint8_t *out) {
    checkLayout(dtype, cols);
    if (dtype == DType::F32) {
        std::memcpy(out, row, 4 * size_t(cols));
        return;
    }
    if (dtype == DType::BF16) {
        for (uint32_t j = 0; j < cols; j++) {
            const uint16_t h = f32ToBf16(row[j]);
            std::memcpy(out + 2 * j, &h, 2);
        }
        return;
    }
    int8_t q[kQuantBlock];
    for (uint32_t b = 0; b < cols / kQuantBlock; b++) {
        const uint16_t scale = quantizeBlock(row + b * kQuantBlock, dtype, Q4Scale::BestFit, q);
        std::memcpy(out, &scale, 2);
        if (dtype == DType::Q8) {
            std::memcpy(out + 2, q, kQuantBlock);
            out += 34;
        } else {
            for (size_t i = 0; i < 16; i++) out[2 + i] = uint8_t((q[i] + 8) | ((q[i + 16] + 8) << 4));
            out += 18;
        }
    }
}

void decodeNGramRow(const uint8_t *row, DType dtype, uint32_t cols, float *out) {
    checkLayout(dtype, cols);
    if (dtype == DType::F32) {
        std::memcpy(out, row, 4 * size_t(cols));
        return;
    }
    if (dtype == DType::BF16) {
        for (uint32_t j = 0; j < cols; j++) {
            uint16_t h;
            std::memcpy(&h, row + 2 * j, 2);
            out[j] = bf16ToF32(h);
        }
        return;
    }
    for (uint32_t b = 0; b < cols / kQuantBlock; b++, out += kQuantBlock) {
        uint16_t h;
        std::memcpy(&h, row, 2);
        const float scale = f16ToF32(h);
        if (dtype == DType::Q8) {
            for (size_t i = 0; i < kQuantBlock; i++) out[i] = scale * float(int8_t(row[2 + i]));
            row += 34;
        } else {
            for (size_t i = 0; i < 16; i++) {
                out[i] = scale * float(int(row[2 + i] & 0x0F) - 8);
                out[i + 16] = scale * float(int(row[2 + i] >> 4) - 8);
            }
            row += 18;
        }
    }
}

void writeNGramFile(const std::string &path, const NGramFileInfo &info,
    const std::function<void(uint64_t row, float *out)> &row,
    const std::function<void(uint64_t done, uint64_t total)> &progress) {
    const uint32_t rowBytes = info.rowBytes(), perPage = info.rowsPerPage();
    std::vector<uint8_t> page(kNGramPage, 0);
    std::memcpy(page.data(), kNGramMagic, 4);
    const Header header{kNGramVersion, uint32_t(info.dtype), info.cols, rowBytes, perPage, info.firstHead,
        info.headCount, 0, info.firstRow, info.rowCount};
    std::memcpy(page.data() + 4, &header, sizeof header);

    const std::string tmpPath = path + ".tmp";
    std::unique_ptr<FILE, int (*)(FILE *)> out(std::fopen(tmpPath.c_str(), "wb"), std::fclose);
    require(out != nullptr, "cannot create " + tmpPath);
    const auto write = [&](const uint8_t *p, size_t n) {
        require(std::fwrite(p, 1, n, out.get()) == n, "cannot write " + tmpPath);
    };
    write(page.data(), page.size());

    // A chunk of pages at a time, its rows encoded in parallel.
    const uint64_t pages = (info.rowCount + perPage - 1) / perPage, chunkPages = 4096;
    std::vector<uint8_t> chunk(chunkPages * kNGramPage);
    ThreadPool &pool = ThreadPool::shared();
    for (uint64_t first = 0; first < pages; first += chunkPages) {
        const uint64_t count = std::min(chunkPages, pages - first);
        std::fill(chunk.begin(), chunk.begin() + count * kNGramPage, 0);
        pool.parallelFor(count, 1, [&](size_t begin, size_t end) {
            std::vector<float> values(info.cols);
            for (size_t p = begin; p < end; p++)
                for (uint32_t k = 0; k < perPage; k++) {
                    const uint64_t i = (first + p) * perPage + k;
                    if (i >= info.rowCount) break;
                    row(info.firstRow + i, values.data());
                    encodeNGramRow(values.data(), info.dtype, info.cols, chunk.data() + p * kNGramPage + k * rowBytes);
                }
        });
        write(chunk.data(), count * kNGramPage);
        if (progress) progress(std::min(info.rowCount, (first + count) * perPage), info.rowCount);
    }
    require(std::fflush(out.get()) == 0, "cannot write " + tmpPath);
    out.reset();
    if (std::rename(tmpPath.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + tmpPath);
}

NGramFile::NGramFile(const std::string &path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    require(fd_ >= 0, "cannot open " + path + ": " + std::strerror(errno));
    try {
        uint8_t page[64];
        require(::pread(fd_, page, sizeof page, 0) == ssize_t(sizeof page), path + ": too short");
        require(std::memcmp(page, kNGramMagic, 4) == 0, path + ": not an n-gram table file");
        Header h;
        std::memcpy(&h, page + 4, sizeof h);
        require(h.version == kNGramVersion, path + ": unsupported version " + std::to_string(h.version));
        require(isValidDType(h.dtype), path + ": bad dtype");
        info_ = NGramFileInfo{DType(h.dtype), h.cols, h.firstHead, h.headCount, h.firstRow, h.rowCount};
        require(h.rowBytes == info_.rowBytes() && h.rowsPerPage == info_.rowsPerPage(), path + ": inconsistent header");
        struct stat st;
        // Rows are whole pages: read them past the page cache (O_DIRECT), which the model's weights should not
        // share with a table of 11.7 GB. A file system that refuses it gets plain reads.
#ifdef O_DIRECT
        {
            const int direct = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (direct >= 0) {
                alignas(4096) static thread_local uint8_t probe[kNGramPage];
                if (::pread(direct, probe, kNGramPage, 0) == ssize_t(kNGramPage)) {
                    ::close(fd_);
                    fd_ = direct;
                    direct_ = true;
                } else {
                    ::close(direct);
                }
            }
        }
#endif
        require(::fstat(fd_, &st) == 0 && uint64_t(st.st_size) == info_.fileBytes(),
            path + ": size does not match its header (truncated?)");
#ifdef POSIX_FADV_RANDOM
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM); // no read-ahead: every read is one scattered row
#endif
    } catch (...) {
        ::close(fd_);
        throw;
    }
}

NGramFile::~NGramFile() {
    if (fd_ >= 0) ::close(fd_);
}

NGramFile::NGramFile(NGramFile &&other) noexcept
    : path_(std::move(other.path_)), fd_(other.fd_), info_(other.info_), direct_(other.direct_) {
    other.fd_ = -1;
}

void NGramFile::read(uint64_t row, float *out) const {
    require(info_.holds(row), path_ + ": row " + std::to_string(row) + " is not in this file");
    alignas(4096) uint8_t page[kNGramPage];
    const size_t n = info_.rowBytes();
    const uint64_t offset = info_.rowOffset(row - info_.firstRow);
    if (direct_) { // the row's page, aligned
        const uint64_t start = offset / kNGramPage * kNGramPage;
        require(::pread(fd_, page, kNGramPage, off_t(start)) == ssize_t(kNGramPage), path_ + ": read failed");
        decodeNGramRow(page + (offset - start), info_.dtype, info_.cols, out);
        return;
    }
    const ssize_t got = ::pread(fd_, page, n, off_t(offset));
    require(got == ssize_t(n), path_ + ": read failed");
    decodeNGramRow(page, info_.dtype, info_.cols, out);
}

} // namespace pi
