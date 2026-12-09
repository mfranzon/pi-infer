#pragma once

#include "dtype.hpp"

#include <cstdint>
#include <functional>
#include <string>

// Qwen4's PLE n-gram table (docs/qwen4-ngram-lookup.md) outside the model file: 41 GB in bf16, too big for any
// node's RAM, but a token needs only 16 rows of it. Each node keeps the rows of its own heads, a contiguous
// range of the table, in a file of its own, and reads a row with pread: never mapped, so the table does not
// push the weights out of the page cache.
//
//   header, 4096 bytes: "PNGT" u32 version  u32 dtype  u32 cols  u32 rowBytes  u32 rowsPerPage
//                       u32 firstHead  u32 headCount  u32 0  u64 firstRow  u64 rowCount  (then zeros)
//   pages of 4096 bytes, rowsPerPage rows each (zero-padded), so that a row never straddles two pages:
//   reading one costs one page.
//
// Table row r (firstRow <= r < firstRow + rowCount) is the file's row i = r - firstRow, at
// 4096 + (i / rowsPerPage) * 4096 + (i % rowsPerPage) * rowBytes. A row is stored as
//   f32, bf16: cols values
//   q8:   per 32 values an f16 scale, then 32 int8 (w = scale * q): 34 bytes
//   q4:   per 32 values an f16 scale, then 16 bytes; byte i holds q[i] + 8 in its low nibble and q[i + 16] + 8
//         in its high nibble (q in -8..7): 18 bytes, ggml's q4_0
// Little endian, as on every machine this runs on.
namespace pi {

inline constexpr char kNGramMagic[4] = {'P', 'N', 'G', 'T'};
inline constexpr uint32_t kNGramVersion = 1;
inline constexpr uint32_t kNGramPage = 4096;

struct NGramFileInfo {
    DType dtype = DType::BF16; // F32, BF16, Q8 or Q4
    uint32_t cols = 0;
    uint32_t firstHead = 0, headCount = 0;
    uint64_t firstRow = 0, rowCount = 0;

    uint32_t rowBytes() const;
    uint32_t rowsPerPage() const { return kNGramPage / rowBytes(); }
    uint64_t fileBytes() const;
    uint64_t rowOffset(uint64_t i) const; // of the file's row i
    bool holds(uint64_t row) const { return row >= firstRow && row - firstRow < rowCount; }
};

// One row as stored, and back.
void encodeNGramRow(const float *row, DType dtype, uint32_t cols, uint8_t *out);
void decodeNGramRow(const uint8_t *row, DType dtype, uint32_t cols, float *out);

// Writes path.tmp, then renames it. row(r, out) gives table row r (info.firstRow <= r) as cols f32; it is called
// from several threads at once. progress(done, total) counts rows.
void writeNGramFile(const std::string &path, const NGramFileInfo &info,
    const std::function<void(uint64_t row, float *out)> &row,
    const std::function<void(uint64_t done, uint64_t total)> &progress = nullptr);

class NGramFile {
public:
    explicit NGramFile(const std::string &path);
    ~NGramFile();
    NGramFile(NGramFile &&other) noexcept;
    NGramFile(const NGramFile &) = delete;
    NGramFile &operator=(const NGramFile &) = delete;
    NGramFile &operator=(NGramFile &&) = delete;

    const NGramFileInfo &info() const { return info_; }
    const std::string &path() const { return path_; }
    bool direct() const { return direct_; }
    // Table row r (info().holds(r)) as cols f32. Safe to call from several threads at once.
    void read(uint64_t row, float *out) const;

private:
    std::string path_;
    int fd_ = -1;
    NGramFileInfo info_;
    bool direct_ = false; // O_DIRECT: reads whole aligned pages
};

} // namespace pi
