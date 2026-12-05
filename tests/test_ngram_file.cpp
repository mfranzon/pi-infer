#include "ngram_file.hpp"
#include "test.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <unistd.h>

using namespace pi;

static std::string tempPath(const char *name) {
    return (std::filesystem::temp_directory_path() / (std::string("pi-infer-") + std::to_string(getpid()) + "-" + name))
        .string();
}

// Row r of a made-up table: values that differ per row and column.
static void tableRow(uint64_t r, uint32_t cols, float *out) {
    std::mt19937 rng(uint32_t(r * 2654435761u));
    std::normal_distribution<float> normal(0.0f, 0.05f);
    for (uint32_t j = 0; j < cols; j++) out[j] = normal(rng);
}

TEST(ngram_layout) {
    // Qwen4's rows: 128 values.
    CHECK((NGramFileInfo{DType::BF16, 128}.rowBytes() == 256 && NGramFileInfo{DType::BF16, 128}.rowsPerPage() == 16));
    CHECK((NGramFileInfo{DType::Q8, 128}.rowBytes() == 136 && NGramFileInfo{DType::Q8, 128}.rowsPerPage() == 30));
    CHECK((NGramFileInfo{DType::Q4, 128}.rowBytes() == 72 && NGramFileInfo{DType::Q4, 128}.rowsPerPage() == 56));
    CHECK((NGramFileInfo{DType::F32, 4}.rowBytes() == 16));
    CHECK_THROWS((NGramFileInfo{DType::Q4, 48}.rowBytes())); // not a multiple of 32
    CHECK_THROWS((NGramFileInfo{DType::F16, 128}.rowBytes()));
    CHECK_THROWS((NGramFileInfo{DType::F32, 2048}.rowBytes())); // longer than a page

    const NGramFileInfo q4{DType::Q4, 128, 4, 4, 1000, 200};
    CHECK(q4.fileBytes() == 4096 + 4 * 4096); // 200 rows at 56 per page
    for (uint64_t i = 0; i < q4.rowCount; i++) {
        const uint64_t at = q4.rowOffset(i);
        CHECK(at / 4096 == (at + 71) / 4096); // never straddles a page
    }
    CHECK(q4.rowOffset(56) == 2 * 4096);
    CHECK(q4.holds(1000) && q4.holds(1199) && !q4.holds(999) && !q4.holds(1200));
}

// Weights that are exact multiples of a power-of-two scale survive q4 and q8 exactly, which pins the byte layout.
TEST(ngram_row_formats) {
    float row[64];
    for (int j = 0; j < 64; j++) row[j] = 0.25f * float((j * 5) % 16 - 8);
    row[3] = row[40] = -2.0f; // the extreme maps to -8: scale 0.25
    uint8_t bytes[4096];

    encodeNGramRow(row, DType::Q4, 64, bytes);
    CHECK(bytes[0] == 0x00 && bytes[1] == 0x34); // f16 0.25
    for (int i = 0; i < 16; i++) {
        CHECK((bytes[2 + i] & 0x0F) == int(std::lround(row[i] / 0.25f)) + 8);
        CHECK((bytes[2 + i] >> 4) == int(std::lround(row[i + 16] / 0.25f)) + 8);
    }
    float back[64];
    decodeNGramRow(bytes, DType::Q4, 64, back);
    for (int j = 0; j < 64; j++) CHECK(back[j] == row[j]);

    encodeNGramRow(row, DType::Q8, 64, bytes); // scale 2 / 127: the extremes are -127
    CHECK(int8_t(bytes[2 + 3]) == -127 && int8_t(bytes[34 + 2 + 8]) == -127);
    decodeNGramRow(bytes, DType::Q8, 64, back);
    for (int j = 0; j < 64; j++) CHECK(std::fabs(back[j] - row[j]) < 0.01f);

    encodeNGramRow(row, DType::BF16, 64, bytes);
    decodeNGramRow(bytes, DType::BF16, 64, back);
    for (int j = 0; j < 64; j++) CHECK(back[j] == row[j]);
}

TEST(ngram_file_roundtrip) {
    const uint32_t cols = 128;
    for (DType t : {DType::F32, DType::BF16, DType::Q8, DType::Q4}) {
        const NGramFileInfo info{t, cols, 8, 4, 123456, 1000};
        const std::string path = tempPath("roundtrip.ngram");
        writeNGramFile(path, info, [&](uint64_t r, float *out) { tableRow(r, cols, out); });
        CHECK(!std::filesystem::exists(path + ".tmp"));
        const NGramFile file(path);
        CHECK(file.info().dtype == t && file.info().firstHead == 8 && file.info().headCount == 4);
        CHECK(file.info().firstRow == 123456 && file.info().rowCount == 1000);

        // every row decodes to what encoding it on its own gives
        double err = 0, norm = 0;
        std::vector<float> want(cols), got(cols), expect(cols);
        std::vector<uint8_t> bytes(info.rowBytes());
        for (uint64_t r = info.firstRow; r < info.firstRow + info.rowCount; r++) {
            tableRow(r, cols, want.data());
            encodeNGramRow(want.data(), t, cols, bytes.data());
            decodeNGramRow(bytes.data(), t, cols, expect.data());
            file.read(r, got.data());
            CHECK(got == expect);
            for (uint32_t j = 0; j < cols; j++) err += double(got[j] - want[j]) * (got[j] - want[j]), norm += double(want[j]) * want[j];
        }
        const double rel = std::sqrt(err / norm);
        CHECK(rel < (t == DType::Q4 ? 0.12 : t == DType::Q8 ? 0.006 : t == DType::BF16 ? 0.004 : 1e-9));
        CHECK_THROWS(file.read(info.firstRow - 1, got.data()));
        CHECK_THROWS(file.read(info.firstRow + info.rowCount, got.data()));
        std::filesystem::remove(path);
    }
}

TEST(ngram_file_rejects_bad_files) {
    const NGramFileInfo info{DType::Q4, 128, 0, 4, 0, 100};
    const std::string path = tempPath("bad.ngram");
    writeNGramFile(path, info, [](uint64_t r, float *out) { tableRow(r, 128, out); });
    std::filesystem::resize_file(path, info.fileBytes() - 1);
    CHECK_THROWS(NGramFile(path)); // truncated
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.write("XXXX", 4);
    }
    CHECK_THROWS(NGramFile(path)); // not an n-gram file
    std::filesystem::remove(path);
    CHECK_THROWS(NGramFile(path)); // missing
}
