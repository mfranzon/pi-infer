#include "model_file.hpp"
#include "quant.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>

namespace pi {

uint64_t TensorInfo::numel() const {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

static uint64_t alignUp(uint64_t v) {
    return (v + kTensorAlignment - 1) / kTensorAlignment * kTensorAlignment;
}

namespace {

class Reader {
public:
    Reader(const uint8_t *data, uint64_t size) : data_(data), size_(size) {}

    template <typename T> T get() {
        T v;
        std::memcpy(&v, bytes(sizeof v), sizeof v);
        return v;
    }

    std::string text(uint64_t n) { return std::string(reinterpret_cast<const char *>(bytes(n)), n); }
    uint64_t position() const { return pos_; }

    const uint8_t *bytes(uint64_t n) {
        if (n > size_ - pos_) throw std::runtime_error("model file: truncated header");
        const uint8_t *p = data_ + pos_;
        pos_ += n;
        return p;
    }

private:
    const uint8_t *data_;
    uint64_t size_;
    uint64_t pos_ = 0;
};

class Writer {
public:
    template <typename T> void put(T v) {
        const auto *p = reinterpret_cast<const uint8_t *>(&v);
        bytes_.insert(bytes_.end(), p, p + sizeof v);
    }
    void text(const std::string &s) { bytes_.insert(bytes_.end(), s.begin(), s.end()); }
    std::vector<uint8_t> &bytes() { return bytes_; }

private:
    std::vector<uint8_t> bytes_;
};

} // namespace

ModelFile::ModelFile(const std::string &path) {
    if (std::filesystem::is_directory(path)) openFolder(path);
    else openPim(path);
}

ModelFile::~ModelFile() = default;
ModelFile::ModelFile(ModelFile &&) noexcept = default;

void ModelFile::addTensor(TensorInfo t) {
    if (!index_.emplace(t.name, tensors_.size()).second)
        throw std::runtime_error("model file: duplicate tensor " + t.name);
    tensors_.push_back(std::move(t));
}

void ModelFile::openFolder(const std::string &path) {
    namespace fs = std::filesystem;
    static constexpr const char *kTextFiles[] = {"config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "generation_config.json", "chat_template.jinja"};
    for (const char *name : kTextFiles) {
        for (const fs::path &dir : {fs::path(path), fs::path(path) / "tokenizer-compat"}) {
            if (!fs::exists(dir / name)) continue;
            folderFiles_.push_back(std::make_unique<std::string>(readTextFile((dir / name).string())));
            files_.emplace_back(name, *folderFiles_.back());
            break;
        }
    }
    config_ = json::parse(file("config.json"));
    folder_ = std::make_unique<SafeTensorsModel>(path);
    for (const SourceTensor &s : folder_->tensors()) {
        TensorInfo t;
        t.name = s.name;
        t.dtype = s.dtype;
        t.shape = s.shape;
        t.nbytes = s.nbytes;
        t.data = s.data;
        size_ += t.nbytes;
        addTensor(std::move(t));
    }
}

void ModelFile::openPim(const std::string &path) {
    file_ = MappedFile(path);
    pimPath_ = path;
    size_ = file_.size();
    Reader r(file_.data(), file_.size());
    if (r.text(4) != std::string(kModelMagic, 4)) throw std::runtime_error("not a .pim model file: " + path);
    const uint32_t version = r.get<uint32_t>();
    if (version != kModelVersion)
        throw std::runtime_error("unsupported .pim version " + std::to_string(version) + " (this build reads " +
                                 std::to_string(kModelVersion) + ", convert the model again): " + path);
    const uint32_t fileCount = r.get<uint32_t>();
    const uint32_t tensorCount = r.get<uint32_t>();
    dataOffset_ = r.get<uint64_t>();
    for (uint32_t i = 0; i < fileCount; i++) {
        std::string name = r.text(r.get<uint32_t>());
        const uint64_t length = r.get<uint64_t>();
        const uint8_t *bytes = r.bytes(length);
        if (findFile(name)) throw std::runtime_error("model file: duplicate file " + name);
        files_.emplace_back(std::move(name), std::string_view(reinterpret_cast<const char *>(bytes), length));
    }
    config_ = json::parse(file("config.json"));

    if (dataOffset_ > file_.size() || dataOffset_ % kTensorAlignment != 0)
        throw std::runtime_error("model file: bad data offset");
    const uint64_t dataSize = file_.size() - dataOffset_;
    tensors_.reserve(tensorCount);
    for (uint32_t i = 0; i < tensorCount; i++) {
        TensorInfo t;
        t.name = r.text(r.get<uint32_t>());
        const uint32_t dtype = r.get<uint32_t>();
        if (!isValidDType(dtype)) throw std::runtime_error("model file: bad dtype of " + t.name);
        t.dtype = DType(dtype);
        const uint32_t rank = r.get<uint32_t>();
        if (rank > 8) throw std::runtime_error("model file: bad rank of " + t.name);
        for (uint32_t d = 0; d < rank; d++) t.shape.push_back(r.get<uint64_t>());
        t.offset = r.get<uint64_t>();
        t.nbytes = r.get<uint64_t>();
        if (t.offset % kTensorAlignment != 0 || t.offset > dataSize || t.nbytes > dataSize - t.offset)
            throw std::runtime_error("model file: bad offset of " + t.name);
        if (t.shape.size() < 2 && isQuantized(t.dtype))
            throw std::runtime_error("model file: quantized tensor is not a matrix: " + t.name);
        if ((isQuantized(t.dtype) && !canQuantize(t.dtype, t.shape[t.shape.size() - 2], t.shape.back())) || t.nbytes != tensorBytes(t.dtype, t.shape))
            throw std::runtime_error("model file: size does not match shape of " + t.name);
        t.data = file_.data() + dataOffset_ + t.offset;
        addTensor(std::move(t));
    }
    if (r.position() > dataOffset_) throw std::runtime_error("model file: header overlaps data");
}

const std::string_view *ModelFile::findFile(std::string_view name) const {
    for (const auto &[n, bytes] : files_)
        if (n == name) return &bytes;
    return nullptr;
}

std::string_view ModelFile::file(std::string_view name) const {
    const std::string_view *f = findFile(name);
    if (!f) throw std::runtime_error("model file: missing file " + std::string(name));
    return *f;
}

const TensorInfo *ModelFile::find(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo &ModelFile::tensor(std::string_view name) const {
    const TensorInfo *t = find(name);
    if (!t) throw std::runtime_error("model file: missing tensor " + std::string(name));
    return *t;
}

void writeModelFile(const std::string &path, const std::vector<EmbeddedFile> &files,
    const std::vector<TensorPlan> &tensors, const std::function<void(size_t, size_t)> &progress) {
    if (std::none_of(files.begin(), files.end(), [](const EmbeddedFile &f) { return f.name == "config.json"; }))
        throw std::runtime_error("model file: no config.json to embed");
    Writer header;
    header.text(std::string(kModelMagic, 4));
    header.put<uint32_t>(kModelVersion);
    header.put<uint32_t>(uint32_t(files.size()));
    header.put<uint32_t>(uint32_t(tensors.size()));
    const size_t dataOffsetAt = header.bytes().size();
    header.put<uint64_t>(0);
    for (const EmbeddedFile &f : files) {
        header.put<uint32_t>(uint32_t(f.name.size()));
        header.text(f.name);
        header.put<uint64_t>(f.content.size());
        header.text(f.content);
    }

    std::vector<uint64_t> sizes;
    uint64_t offset = 0;
    for (const TensorPlan &t : tensors) {
        const uint64_t nbytes = tensorBytes(t.dtype, t.shape);
        header.put<uint32_t>(uint32_t(t.name.size()));
        header.text(t.name);
        header.put<uint32_t>(uint32_t(t.dtype));
        header.put<uint32_t>(uint32_t(t.shape.size()));
        for (uint64_t d : t.shape) header.put<uint64_t>(d);
        header.put<uint64_t>(offset);
        header.put<uint64_t>(nbytes);
        sizes.push_back(nbytes);
        offset = alignUp(offset + nbytes);
    }
    const uint64_t dataOffset = alignUp(header.bytes().size());
    std::memcpy(header.bytes().data() + dataOffsetAt, &dataOffset, sizeof dataOffset);
    header.bytes().resize(dataOffset, 0);

    const std::string tmpPath = path + ".tmp";
    std::unique_ptr<FILE, int (*)(FILE *)> out(std::fopen(tmpPath.c_str(), "wb"), std::fclose);
    if (!out) throw std::runtime_error("cannot create " + tmpPath);
    const auto write = [&](const uint8_t *p, size_t n) {
        if (n > 0 && std::fwrite(p, 1, n, out.get()) != n) throw std::runtime_error("cannot write " + tmpPath);
    };
    write(header.bytes().data(), header.bytes().size());

    std::vector<uint8_t> buffer;
    const uint8_t zeros[kTensorAlignment] = {};
    for (size_t i = 0; i < tensors.size(); i++) {
        buffer.assign(sizes[i], 0);
        tensors[i].fill(buffer.data());
        write(buffer.data(), buffer.size());
        write(zeros, alignUp(sizes[i]) - sizes[i]);
        if (progress) progress(i + 1, tensors.size());
    }
    if (std::fclose(out.release()) != 0) throw std::runtime_error("cannot write " + tmpPath);
    std::filesystem::rename(tmpPath, path);
}

} // namespace pi
