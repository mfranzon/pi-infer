#pragma once

#include "kernels.hpp"

namespace pi {

// matvecRowGroups for Q2, Q2K and Q3K; false (nothing done) for any other dtype.
bool matvecLowBit(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y);

} // namespace pi
