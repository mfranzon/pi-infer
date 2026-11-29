#pragma once

#include "dtype.hpp"
#include "json.hpp"
#include "mapped_file.hpp"

#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// The .pim model file: one file, mapped read-only, every tensor 64-byte aligned.
//
//   "PIMF" u32 version  u32 configLength  u32 tensorCount  u64 dataOffset
//   config: the model's HF config.json, verbatim
//   per tensor: u32 nameLength, name, u32 dtype, u32 rank, u64 shape[rank], u64 offset, u64 nbytes
//   zero padding up to dataOffset, then the tensor data (offsets are relative to dataOffset)
//
// Little endian, as on every machine this runs on.
namespace pi {

inline constexpr char kModelMagic[4] = {'P', 'I', 'M', 'F'};
inline constexpr uint32_t kModelVersion = 1;
inline constexpr uint64_t kTensorAlignment = 64;

struct TensorInfo {
    std::string name;
    DType dtype = DType::F32;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint64_t numel() const;
};

class ModelFile {
public:
    explicit ModelFile(const std::string &path);

    const std::string &configText() const { return configText_; }
    const json::Value &config() const { return config_; }
    const std::vector<TensorInfo> &tensors() const { return tensors_; }
    const TensorInfo *find(std::string_view name) const;
    const TensorInfo &tensor(std::string_view name) const; // throws if missing
    const uint8_t *data(const TensorInfo &t) const { return file_.data() + dataOffset_ + t.offset; }
    uint64_t fileSize() const { return file_.size(); }

private:
    MappedFile file_;
    std::string configText_;
    json::Value config_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> index_;
    uint64_t dataOffset_ = 0;
};

// A tensor to write: its name, dtype and shape, and a callback that fills its nbytes.
struct TensorPlan {
    std::string name;
    DType dtype;
    std::vector<uint64_t> shape;
    std::function<void(uint8_t *dst)> fill;
};

// Writes path.tmp, then renames it, so a crash never leaves a half-written model behind.
void writeModelFile(const std::string &path, const std::string &configText, const std::vector<TensorPlan> &tensors,
    const std::function<void(size_t done, size_t total)> &progress = nullptr);

} // namespace pi
