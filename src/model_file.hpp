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
//   "PIMF" u32 version  u32 fileCount  u32 tensorCount  u64 dataOffset
//   per file: u32 nameLength, name, u64 length, bytes
//   per tensor: u32 nameLength, name, u32 dtype, u32 rank, u64 shape[rank], u64 offset, u64 nbytes
//   zero padding up to dataOffset, then the tensor data (offsets are relative to dataOffset)
//
// The files are the model's HF text files, verbatim: config.json (always), tokenizer.json,
// chat_template.jinja and the like. Little endian, as on every machine this runs on.
namespace pi {

inline constexpr char kModelMagic[4] = {'P', 'I', 'M', 'F'};
inline constexpr uint32_t kModelVersion = 2;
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

    const json::Value &config() const { return config_; }
    // An embedded file's bytes, pointing into the mapped file.
    const std::vector<std::pair<std::string, std::string_view>> &files() const { return files_; }
    const std::string_view *findFile(std::string_view name) const;
    std::string_view file(std::string_view name) const; // throws if missing
    const std::vector<TensorInfo> &tensors() const { return tensors_; }
    const TensorInfo *find(std::string_view name) const;
    const TensorInfo &tensor(std::string_view name) const; // throws if missing
    const uint8_t *data(const TensorInfo &t) const { return file_.data() + dataOffset_ + t.offset; }
    uint64_t fileSize() const { return file_.size(); }

private:
    MappedFile file_;
    std::vector<std::pair<std::string, std::string_view>> files_;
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

struct EmbeddedFile {
    std::string name;
    std::string content;
};

// Writes path.tmp, then renames it, so a crash never leaves a half-written model behind.
// files must include config.json.
void writeModelFile(const std::string &path, const std::vector<EmbeddedFile> &files, const std::vector<TensorPlan> &tensors,
    const std::function<void(size_t done, size_t total)> &progress = nullptr);

} // namespace pi
