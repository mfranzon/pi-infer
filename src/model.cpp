#include "model.hpp"
#include "dtype.hpp"
#include "lfm3.hpp"
#include "qwen3.hpp"
#include "qwen4.hpp"

#include <stdexcept>

namespace pi {

Matrix loadMatrix(const ModelFile &model, const std::string &name, size_t rows, size_t cols) {
    const TensorInfo &t = model.tensor(name);
    if (t.shape != std::vector<uint64_t>{rows, cols}) throw std::runtime_error("unexpected shape of " + name);
    return Matrix{model.data(t), t.dtype, rows, cols};
}

std::vector<float> loadVector(const ModelFile &model, const std::string &name, size_t n) {
    const TensorInfo &t = model.tensor(name);
    if (t.numel() != n) throw std::runtime_error("unexpected size of " + name);
    std::vector<float> v(n);
    convertDType(model.data(t), t.dtype, v.data(), DType::F32, n);
    return v;
}

int configInt(const json::Value &config, const char *key, const char *model) {
    const int64_t v = config[key].asInt();
    if (v <= 0 || v >= (1 << 30)) throw std::runtime_error(std::string(model) + ": bad " + key);
    return static_cast<int>(v);
}

bool configBool(const json::Value &config, const char *key, bool fallback) {
    const json::Value *v = config.find(key);
    return v && !v->isNull() ? v->asBool() : fallback;
}

std::unique_ptr<ReferenceModel> createReference(const ModelFile &model, int maxPositions) {
    const std::string &type = model.config()["model_type"].asString();
    if (type == "lfm3") return std::make_unique<Lfm3Reference>(model, maxPositions);
    if (type == "qwen3") return std::make_unique<Qwen3Reference>(model, maxPositions);
    if (type == "qwen4_moe") return std::make_unique<Qwen4Reference>(model, maxPositions);
    throw std::runtime_error("unsupported model_type " + type);
}

} // namespace pi
