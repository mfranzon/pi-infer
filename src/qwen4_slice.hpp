#pragma once

#include "dtype.hpp"
#include "qwen4.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// What node `rank` of `nodes` (1, 2 or 4) holds of Qwen4's tensors (docs/PLAN.md 9.4), as one table that the engine
// and the converter (`pim-slice`: a node's own model file, 9.5) share. A slice is some rows and some columns of a
// matrix; a vector the engine splits (the DeltaNet's conv taps, A_log, dt_bias) is a matrix of `viewCols` columns.
// Anything not named here is held whole by every node.
namespace pi {

struct Range {
    size_t begin, end;
};

struct TensorSlice {
    std::vector<Range> rows; // empty: every row
    size_t c0 = 0, c1 = SIZE_MAX; // columns; c1 = SIZE_MAX: up to the last
    size_t viewCols = 0;     // a tensor taken as [numel / viewCols, viewCols]; 0: its last dimension
    bool whole() const { return rows.empty() && c0 == 0 && c1 == SIZE_MAX; }
    size_t rowCount(size_t fullRows) const;
    size_t colCount(size_t fullCols) const { return (c1 == SIZE_MAX ? fullCols : c1) - c0; }
};

// Which node holds which routed expert: node_of[layer][expert] in 0..3 (plans/placement.json); for fewer nodes the
// owner is node_of * nodes / 4.
struct ExpertPlacement {
    std::vector<std::vector<uint8_t>> nodeOf;
    static ExpertPlacement load(const std::string &path);
    bool owns(int layer, int expert, int rank, int nodes) const;
};

class Qwen4Slicer {
public:
    // The widths of this node's share.
    struct Dims {
        size_t nkL = 0, nvL = 0, keyDimL = 0, valueDimL = 0, channelsL = 0;  // DeltaNet heads, widths
        size_t headsL = 0, headBegin = 0, kvBegin = 0, kvLocal = 0, kvDimL = 0, qDimL = 0; // attention
        size_t sharedL = 0, sharedBegin = 0;                                  // shared expert width
        size_t vocabL = 0, vocabBegin = 0;                                    // head rows
        size_t pleCols = 0, pleHeadBegin = 0, pleHeadEnd = 0;                 // PLE: input columns, table heads
    };

    // Throws if the model's heads and widths do not split over `nodes`.
    Qwen4Slicer(const Qwen4Config &config, int rank, int nodes);
    const Dims &dims() const { return dims_; }
    int rank() const { return rank_; }
    int nodes() const { return nodes_; }
    TensorSlice of(const std::string &tensorName) const;

private:
    Qwen4Config c_;
    int rank_, nodes_;
    Dims dims_;
};

// The bytes of `slice` of a [rows, cols] tensor of any dtype (a quantized one by row groups of 4 rows: row ranges
// must be multiples of 4; columns only for q4, q8 and the unquantized dtypes, and multiples of 32), after the full
// tensor's `src`. sliceBytes() is how many; sliceMatrix() writes them to `dst`.
uint64_t sliceBytes(DType dtype, size_t rows, size_t cols, const TensorSlice &slice);
void sliceMatrix(DType dtype, const uint8_t *src, size_t rows, size_t cols, const TensorSlice &slice, uint8_t *dst);

} // namespace pi
