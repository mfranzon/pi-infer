#pragma once

#include "dtype.hpp"
#include "json.hpp"
#include "mapped_file.hpp"

#include <functional>
#include <memory>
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
//
// A ModelFile can also be a Hugging Face model folder, read in place: its safetensors mapped, its text files
// read (also from a tokenizer-compat/ subfolder). That is for checkpoints too big to copy into a .pim
// (Qwen4-35B-A3B's 114 GB of bf16), so the f32 reference can run on them as they are.
namespace pi {

class SafeTensorsModel;

inline constexpr char kModelMagic[4] = {'P', 'I', 'M', 'F'};
inline constexpr uint32_t kModelVersion = 2;
inline constexpr uint64_t kTensorAlignment = 64;

struct TensorInfo {
    std::string name;
    DType dtype = DType::F32;
    std::vector<uint64_t> shape;
    uint64_t offset = 0; // in a .pim, relative to its data offset
    uint64_t nbytes = 0;
    const uint8_t *data = nullptr; // where its bytes are mapped
    uint64_t numel() const;
};

class ModelFile {
public:
    explicit ModelFile(const std::string &path); // a .pim file or a Hugging Face model folder
    ~ModelFile();
    ModelFile(ModelFile &&) noexcept;

    const json::Value &config() const { return config_; }
    // An embedded file's bytes, pointing into the mapped file.
    const std::vector<std::pair<std::string, std::string_view>> &files() const { return files_; }
    const std::string_view *findFile(std::string_view name) const;
    std::string_view file(std::string_view name) const; // throws if missing
    const std::vector<TensorInfo> &tensors() const { return tensors_; }
    const TensorInfo *find(std::string_view name) const;
    const TensorInfo &tensor(std::string_view name) const; // throws if missing
    const uint8_t *data(const TensorInfo &t) const { return t.data; }
    uint64_t fileSize() const { return size_; } // a folder: its tensors' bytes
    // A .pim only (else an empty path): where the file is and where a tensor's bytes start in it, for readers
    // that bring the weights into memory of their own (src/resident_weights.hpp).
    const std::string &pimPath() const { return pimPath_; }
    uint64_t fileOffset(const TensorInfo &t) const { return dataOffset_ + t.offset; }

private:
    void openPim(const std::string &path);
    void openFolder(const std::string &path);
    void addTensor(TensorInfo t);

    MappedFile file_;
    std::string pimPath_;
    std::unique_ptr<SafeTensorsModel> folder_;
    std::vector<std::unique_ptr<std::string>> folderFiles_; // what files_ points into, for a folder
    uint64_t size_ = 0;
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
