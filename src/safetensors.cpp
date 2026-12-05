#include "safetensors.hpp"

#include "json.hpp"

#include <filesystem>
#include <set>
#include <stdexcept>

namespace pi {

uint64_t SourceTensor::numel() const {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

static DType safetensorsDType(const std::string &name, const std::string &tensor) {
    if (name == "F32") return DType::F32;
    if (name == "F16") return DType::F16;
    if (name == "BF16") return DType::BF16;
    if (name == "I64") return DType::I64;
    throw std::runtime_error("safetensors: unsupported dtype " + name + " of " + tensor);
}

SafeTensorsModel::SafeTensorsModel(const std::string &folder) {
    namespace fs = std::filesystem;
    const fs::path dir(folder);
    const fs::path index = dir / "model.safetensors.index.json";
    if (fs::exists(index)) {
        const json::Value root = json::parse(readTextFile(index.string()));
        std::set<std::string> shards;
        for (const auto &[tensor, file] : root["weight_map"].asObject())
            shards.insert(file.asString());
        for (const std::string &shard : shards)
            addFile((dir / shard).string());
    } else {
        addFile((dir / "model.safetensors").string());
    }
}

void SafeTensorsModel::addFile(const std::string &path) {
    MappedFile file(path);
    if (file.size() < 8) throw std::runtime_error("safetensors: file too small: " + path);
    uint64_t headerSize = 0;
    std::memcpy(&headerSize, file.data(), 8);
    if (headerSize > file.size() - 8) throw std::runtime_error("safetensors: bad header size: " + path);
    const uint8_t *dataStart = file.data() + 8 + headerSize;
    const uint64_t dataSize = file.size() - 8 - headerSize;

    const json::Value header = json::parse(
        std::string_view(reinterpret_cast<const char *>(file.data() + 8), headerSize));
    for (const auto &[name, info] : header.asObject()) {
        if (name == "__metadata__") continue;
        if (find(name)) throw std::runtime_error("safetensors: duplicate tensor " + name);
        SourceTensor t;
        t.name = name;
        t.dtype = safetensorsDType(info["dtype"].asString(), name);
        for (const json::Value &d : info["shape"].asArray())
            t.shape.push_back(static_cast<uint64_t>(d.asInt()));
        const uint64_t begin = static_cast<uint64_t>(info["data_offsets"][0].asInt());
        const uint64_t end = static_cast<uint64_t>(info["data_offsets"][1].asInt());
        if (begin > end || end > dataSize)
            throw std::runtime_error("safetensors: bad data offsets of " + name);
        t.data = dataStart + begin;
        t.nbytes = end - begin;
        if (t.nbytes != t.numel() * dtypeSize(t.dtype))
            throw std::runtime_error("safetensors: size does not match shape of " + name);
        tensors_.push_back(std::move(t));
    }
    files_.push_back(std::move(file));
}

const SourceTensor *SafeTensorsModel::find(std::string_view name) const {
    for (const SourceTensor &t : tensors_)
        if (t.name == name) return &t;
    return nullptr;
}

} // namespace pi
