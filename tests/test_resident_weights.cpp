#include "model_file.hpp"
#include "resident_weights.hpp"
#include "test.hpp"

#include <cstdio>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <unistd.h>

using namespace pi;

// Every kept tensor's bytes are the file's, at the address rebase() gives; the others are left in the mapping.
TEST(resident_weights_rebase) {
    const std::string path = (std::filesystem::temp_directory_path() / ("pi-infer-" + std::to_string(getpid()) + "-resident.pim")).string();
    std::mt19937 rng(3);
    std::vector<std::vector<uint8_t>> data;
    std::vector<TensorPlan> plans;
    const size_t sizes[] = {64, 5000, 40000, 1 << 20, 192, 9000000, 128};
    for (size_t i = 0; i < 7; i++) {
        data.emplace_back(sizes[i]);
        for (uint8_t &b : data.back()) b = uint8_t(rng());
        plans.push_back({"t" + std::to_string(i), DType::F32, {sizes[i] / 4}, [&, i](uint8_t *dst) { std::memcpy(dst, data[i].data(), data[i].size()); }});
    }
    writeModelFile(path, {{"config.json", "{}"}}, plans);
    {
        const ModelFile m(path);
        const ResidentWeights r(m, [](const TensorInfo &t) { return t.name != "t3"; });
        CHECK(r.bytes() > 0);
        for (size_t i = 0; i < 7; i++) {
            const TensorInfo &t = m.tensor("t" + std::to_string(i));
            const uint8_t *p = r.rebase(m.data(t));
            if (std::memcmp(p, data[i].data(), data[i].size()) != 0) std::printf("tensor %zu differs\n", i);
            CHECK(std::memcmp(p, data[i].data(), data[i].size()) == 0);
            CHECK((p == m.data(t)) == (i == 3)); // the one left out stays mapped
        }
    }
    std::filesystem::remove(path);
}
