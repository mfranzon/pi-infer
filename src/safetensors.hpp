#pragma once

#include "dtype.hpp"
#include "mapped_file.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace pi {

struct SourceTensor {
    std::string name;
    DType dtype;
    std::vector<uint64_t> shape;
    const uint8_t *data;
    uint64_t nbytes;
    uint64_t numel() const;
};

// The weights of a Hugging Face model folder: model.safetensors, or the shards listed in
// model.safetensors.index.json.
class SafeTensorsModel {
public:
    explicit SafeTensorsModel(const std::string &folder);
    const std::vector<SourceTensor> &tensors() const { return tensors_; }
    const SourceTensor *find(std::string_view name) const;

private:
    void addFile(const std::string &path);
    std::vector<MappedFile> files_;
    std::vector<SourceTensor> tensors_;
};

} // namespace pi
