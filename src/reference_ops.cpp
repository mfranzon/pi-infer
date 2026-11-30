#include "reference_ops.hpp"
#include "dtype.hpp"
#include "quant.hpp"
#include "thread_pool.hpp"

#include <cmath>
#include <stdexcept>

namespace pi::ref {

void matvec(const Matrix &w, std::span<const float> x, std::span<float> y) {
    if (x.size() != w.cols || y.size() != w.rows) throw std::runtime_error("reference: matvec shape");
    const auto dot = [&](const float *row) {
        double sum = 0;
        for (size_t c = 0; c < w.cols; c++) sum += double(row[c]) * double(x[c]);
        return static_cast<float>(sum);
    };
    ThreadPool &pool = ThreadPool::shared();
    if (isQuantized(w.dtype)) {
        pool.parallelFor(w.rows / kQuantRows, 1, [&](size_t begin, size_t end) {
            std::vector<float> rows(kQuantRows * w.cols);
            for (size_t g = begin; g < end; g++) {
                dequantizeRowGroup(w.data, w.dtype, w.cols, g, rows.data());
                for (size_t r = 0; r < kQuantRows; r++) y[g * kQuantRows + r] = dot(rows.data() + r * w.cols);
            }
        });
        return;
    }
    const size_t rowBytes = w.cols * dtypeSize(w.dtype);
    pool.parallelFor(w.rows, 1, [&](size_t begin, size_t end) {
        std::vector<float> row(w.cols);
        for (size_t r = begin; r < end; r++) {
            convertDType(w.data + r * rowBytes, w.dtype, row.data(), DType::F32, w.cols);
            y[r] = dot(row.data());
        }
    });
}

void product(const Matrix &w, std::span<const float> x, std::span<float> y, bool useKernels, QuantizedActivations &scratch) {
    if (!useKernels || !isQuantized(w.dtype)) {
        matvec(w, x, y);
        return;
    }
    if (x.size() != w.cols || y.size() != w.rows) throw std::runtime_error("reference: matvec shape");
    quantizeActivations(x, scratch);
    const Product p{&w, y.data()};
    pi::matvec(ThreadPool::shared(), std::span(&p, 1), scratch);
}

void readRow(const Matrix &w, size_t row, std::span<float> out) {
    if (isQuantized(w.dtype)) dequantizeRow(w.data, w.dtype, w.cols, row, out.data());
    else convertDType(w.data + row * w.cols * dtypeSize(w.dtype), w.dtype, out.data(), DType::F32, w.cols);
}

void rmsnorm(std::span<float> x, std::span<const float> weight, float eps) {
    double sumSquares = 0;
    for (float v : x) sumSquares += double(v) * double(v);
    const float scale = static_cast<float>(1.0 / std::sqrt(sumSquares / double(x.size()) + double(eps)));
    for (size_t i = 0; i < x.size(); i++) x[i] = weight[i] * (x[i] * scale);
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

std::vector<float> invFrequencies(float theta, int rotatedPairs, int headDim) {
    std::vector<float> f(headDim / 2, 0.0f);
    for (int j = 0; j < rotatedPairs; j++)
        f[j] = 1.0f / std::pow(theta, static_cast<float>(2 * j) / static_cast<float>(headDim));
    return f;
}

void rope(std::span<float> head, int pos, const std::vector<float> &invFreq) {
    const size_t half = head.size() / 2;
    for (size_t j = 0; j < half; j++) {
        if (invFreq[j] == 0.0f) continue; // unrotated tail of partial RoPE (cos 1, sin 0)
        const float angle = static_cast<float>(pos) * invFreq[j]; // HF: float32 product
        const float c = std::cos(angle), s = std::sin(angle);
        const float a = head[j], b = head[j + half];
        head[j] = a * c - b * s;
        head[j + half] = b * c + a * s;
    }
}

void attendHead(const float *q, const float *keys, const float *values, size_t n, size_t stride, size_t headDim, float *out) {
    const double scale = 1.0 / std::sqrt(double(headDim));
    std::vector<double> scores(n);
    double maxScore = -INFINITY;
    for (size_t t = 0; t < n; t++) {
        const float *kt = keys + t * stride;
        double dot = 0;
        for (size_t j = 0; j < headDim; j++) dot += double(q[j]) * double(kt[j]);
        scores[t] = dot * scale;
        maxScore = std::max(maxScore, scores[t]);
    }
    double total = 0;
    for (double &s : scores) total += (s = std::exp(s - maxScore));
    for (size_t j = 0; j < headDim; j++) {
        double sum = 0;
        for (size_t t = 0; t < n; t++) sum += scores[t] * double(values[t * stride + j]);
        out[j] = static_cast<float>(sum / total);
    }
}

} // namespace pi::ref
