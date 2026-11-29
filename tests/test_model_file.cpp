#include "dtype.hpp"
#include "model_file.hpp"
#include "strings.hpp"
#include "test.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>

using namespace pi;

static std::string tempPath(const char *name) {
    return (std::filesystem::temp_directory_path() / (std::string("pi-infer-") + std::to_string(getpid()) + "-" + name))
        .string();
}

TEST(dtype_bf16) {
    CHECK(bf16ToF32(f32ToBf16(1.0f)) == 1.0f);
    CHECK(bf16ToF32(f32ToBf16(-3.5f)) == -3.5f);
    CHECK(bf16ToF32(f32ToBf16(1.0f + 1.0f / 256.0f)) == 1.0f);          // tie: rounds to even
    CHECK(bf16ToF32(f32ToBf16(1.0f + 3.0f / 256.0f)) == 1.0f + 1.0f / 64.0f); // tie: rounds to even
    CHECK(std::isnan(bf16ToF32(f32ToBf16(NAN))));
    CHECK(std::isinf(bf16ToF32(f32ToBf16(INFINITY))));
}

TEST(dtype_f16) {
    CHECK(f16ToF32(f32ToF16(0.333251953125f)) == 0.333251953125f);
    CHECK(f16ToF32(f32ToF16(65504.0f)) == 65504.0f);
}

TEST(natural_order) {
    CHECK(naturalLess("layers.2.w", "layers.10.w"));
    CHECK(!naturalLess("layers.10.w", "layers.2.w"));
    CHECK(naturalLess("a", "b"));
    CHECK(naturalLess("a", "a.b"));
    CHECK(!naturalLess("a", "a"));
}

TEST(model_file_roundtrip) {
    const std::string path = tempPath("roundtrip.pim");
    const std::vector<float> a = {1.0f, -2.0f, 3.5f};
    const std::vector<float> b = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f};
    const std::string blob(100000, 'x'); // a tokenizer.json-sized file must not upset alignment
    writeModelFile(path, {{"config.json", R"({"model_type": "test", "hidden_size": 3})"}, {"blob.txt", blob}, {"empty", ""}},
        {
            TensorPlan{"a", DType::F32, {3}, [&](uint8_t *dst) { std::memcpy(dst, a.data(), 12); }},
            TensorPlan{"layers.0.b", DType::BF16, {2, 3},
                [&](uint8_t *dst) { convertDType(b.data(), DType::F32, dst, DType::BF16, 6); }},
        });
    {
        const ModelFile m(path);
        CHECK(m.config()["hidden_size"].asInt() == 3);
        CHECK(m.files().size() == 3);
        CHECK(m.file("blob.txt") == blob);
        CHECK(m.findFile("empty") && m.findFile("empty")->empty());
        CHECK(m.findFile("tokenizer.json") == nullptr);
        CHECK_THROWS(m.file("tokenizer.json"));
        CHECK(m.tensors().size() == 2);
        const TensorInfo &ta = m.tensor("a");
        CHECK(ta.dtype == DType::F32 && ta.shape == std::vector<uint64_t>{3});
        CHECK(reinterpret_cast<uintptr_t>(m.data(ta)) % kTensorAlignment == 0);
        CHECK(std::memcmp(m.data(ta), a.data(), 12) == 0);
        const TensorInfo &tb = m.tensor("layers.0.b");
        CHECK(reinterpret_cast<uintptr_t>(m.data(tb)) % kTensorAlignment == 0);
        const auto *raw = reinterpret_cast<const uint16_t *>(m.data(tb));
        for (size_t i = 0; i < b.size(); i++) CHECK(bf16ToF32(raw[i]) == b[i]);
        CHECK(m.find("nope") == nullptr);
        CHECK_THROWS(m.tensor("nope"));
    }

    // a truncated or foreign file is refused, never read past its end
    const auto size = std::filesystem::file_size(path);
    std::filesystem::resize_file(path, size - kTensorAlignment); // past the padding, into the last tensor
    CHECK_THROWS(ModelFile(path));
    std::filesystem::resize_file(path, 20);
    CHECK_THROWS(ModelFile(path));
    std::ofstream(path, std::ios::binary | std::ios::trunc) << "GGUF and more bytes here";
    CHECK_THROWS(ModelFile(path));
    std::filesystem::remove(path);
}

TEST(model_file_requires_config) {
    const std::string path = tempPath("noconfig.pim");
    CHECK_THROWS(writeModelFile(path, {{"tokenizer.json", "{}"}}, {}));
    CHECK(!std::filesystem::exists(path) && !std::filesystem::exists(path + ".tmp"));
}
