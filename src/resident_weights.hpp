#pragma once

#include "model_file.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

// A model file's weights in memory of the process's own, read past the page cache. A mapped model lives in the
// page cache, which the kernel may evict: after a burst of other reads (the n-gram table's, a file copy) the
// next token faults its experts in from the SD card, 20x slower. Here the chosen tensors are read with O_DIRECT
// into anonymous memory (mlock'd if the limit allows), so the bytes are in RAM once, never in the cache, and
// stay. Where O_DIRECT is not available (macOS, some file systems) it reads normally and drops the cached pages.
//
// The tensors keep their layout: rebase(p) turns a pointer into the mapped file into the same bytes here.
namespace pi {

class ResidentWeights {
public:
    // Reads every .pim tensor for which keep(t) is true. A folder (no .pim path) keeps nothing.
    ResidentWeights(const ModelFile &model, const std::function<bool(const TensorInfo &)> &keep);
    ~ResidentWeights();
    ResidentWeights(const ResidentWeights &) = delete;
    ResidentWeights &operator=(const ResidentWeights &) = delete;

    const uint8_t *rebase(const uint8_t *mapped) const;
    size_t bytes() const { return bytes_; }   // read
    bool locked() const { return locked_; }   // mlock succeeded
    bool direct() const { return direct_; }   // O_DIRECT was used
    double seconds() const { return seconds_; }

private:
    struct Range {
        const uint8_t *mapped; // first byte, in the mapped file
        uint8_t *copy;
        size_t length;
    };
    void *region_ = nullptr;
    size_t regionBytes_ = 0, bytes_ = 0;
    bool locked_ = false, direct_ = false;
    double seconds_ = 0;
    std::vector<Range> ranges_; // sorted by mapped
};

} // namespace pi
