#pragma once

#include "dtype.hpp"

#include <string>
#include <utility>
#include <vector>

// A dtype for each routed expert of each layer, for the gate_up and the down matrix (docs/PLAN.md 9.2b).
// A plan file is text:
//
//   # comments
//   default q2k q2k          (gate_up dtype, down dtype; required, first)
//   <layer> <expert> <gate_up dtype> <down dtype>     (one line per expert that differs)
//
// pim-convert --experts-plan writes a model with each expert as its own tensors in these dtypes
// (model.language_model.layers.L.mlp.experts.E.gate_up_proj / .down_proj, 2-D); pim-quality
// <model>#experts=@<plan> quantizes from the checkpoint the same way as it is used.
namespace pi {

struct ExpertPlan {
    int layers = 0, experts = 0;
    std::vector<std::pair<DType, DType>> types; // [layer * experts + expert]

    std::pair<DType, DType> at(int layer, int expert) const { return types[size_t(layer) * size_t(experts) + size_t(expert)]; }
    static ExpertPlan uniform(int layers, int experts, DType gateUp, DType down);
    static ExpertPlan parse(const std::string &text, int layers, int experts);
    static ExpertPlan load(const std::string &path, int layers, int experts);
};

// Bytes of one expert (gate_up [2 * ff, d], down [d, ff]) in these dtypes.
uint64_t expertBytes(DType gateUp, DType down, size_t d, size_t ff);

} // namespace pi
