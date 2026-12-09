// pim-bench [--model <model.pim>] [--mb N] [--threads N] [--products]
// pim-bench --experts q2,q2k,q3k,q4 [--threads N] [--mb N]
//
// The machine's limits, measured (docs/PLAN.md step 5.0):
//   - streaming read bandwidth over a buffer much larger than the caches, 1..N threads, for three kernels:
//     a plain read, an int8 dot product (q8 matvec inner loop) and a nibble-unpack + dot product (q4);
//   - sdot throughput per core with the data in registers (the prefill compute ceiling);
//   - the round trip of an empty ThreadPool step, with the workers spinning and asleep.
// With --model it turns the bandwidth into a per-token floor for each weight format: every matrix,
// tied head included, is read once per decoded token. If the model's matrices are quantized, it then
// times the decode kernels over all of them, as one token would: each matrix its own parallel step, and
// all of them in a single step (what fusing products could gain at most); then the prefill kernels over
// every matrix but the head (prefill needs the logits of the last token only), for batches of tokens.
// --experts times the decode kernels on Qwen4-35B-A3B's routed experts, one format after another, without a
// model file: a pool of random experts (gate_up [1024, 2048], down [2048, 512], --mb MB of them, default 1024) and
// a token is what one node would read for its experts in 40 layers: 8 random experts per layer, the 8 gate_up
// products in one parallel step, then the 8 down products in one step. All 8 per layer is the whole
// model's work, so a node's share (a quarter of the experts) is a quarter of the time (step 9.2 in docs/PLAN.md).
// --products skips the machine measurements and runs only the model's kernels.

#include "kernels.hpp"
#include "model_file.hpp"
#include "quant.hpp"
#include "thread_pool.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

using namespace pi;
using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

static void pinToCore(int core) {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#else
    (void)core;
#endif
}

// Runs fn(thread) on `threads` fresh threads pinned to cores 0.., all starting together; returns the
// wall time from the start signal until the last one finishes.
static double runPinned(int threads, const std::function<void(int)> &fn) {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&, t] {
            pinToCore(t);
            ready++;
            while (!go.load(std::memory_order_acquire)) {}
            fn(t);
        });
    while (ready.load() < threads) {}
    const auto start = Clock::now();
    go.store(true, std::memory_order_release);
    for (std::thread &t : pool) t.join();
    return seconds(start);
}

// Kernels over bytes [p, p + n), n a multiple of 64. Each returns something derived from every byte so
// the compiler keeps the loads.
static uint64_t kernelRead(const uint8_t *p, size_t n, const int8_t *) {
    uint64x2_t a0 = vdupq_n_u64(0), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i < n; i += 64) {
        a0 = veorq_u64(a0, vreinterpretq_u64_u8(vld1q_u8(p + i)));
        a1 = veorq_u64(a1, vreinterpretq_u64_u8(vld1q_u8(p + i + 16)));
        a2 = veorq_u64(a2, vreinterpretq_u64_u8(vld1q_u8(p + i + 32)));
        a3 = veorq_u64(a3, vreinterpretq_u64_u8(vld1q_u8(p + i + 48)));
    }
    const uint64x2_t a = veorq_u64(veorq_u64(a0, a1), veorq_u64(a2, a3));
    return vgetq_lane_u64(a, 0) ^ vgetq_lane_u64(a, 1);
}

// q8: 64 weight bytes against 64 activation bytes (a 2 KB vector that stays in L1).
static constexpr size_t kActivationBytes = 2048;

static uint64_t kernelQ8(const uint8_t *p, size_t n, const int8_t *x) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i < n; i += 64) {
        const int8_t *xi = x + (i % kActivationBytes);
        a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vld1q_u8(p + i)), vld1q_s8(xi));
        a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vld1q_u8(p + i + 16)), vld1q_s8(xi + 16));
        a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vld1q_u8(p + i + 32)), vld1q_s8(xi + 32));
        a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vld1q_u8(p + i + 48)), vld1q_s8(xi + 48));
    }
    return uint64_t(vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3))));
}

// q4: 64 weight bytes hold 128 nibbles; low and high nibbles each dot against 64 activation bytes.
static uint64_t kernelQ4(const uint8_t *p, size_t n, const int8_t *x) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i < n; i += 64) {
        const int8_t *xi = x + ((2 * i) % kActivationBytes);
        for (int j = 0; j < 4; j++) {
            const uint8x16_t w = vld1q_u8(p + i + 16 * j);
            const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(w, mask)), eight);
            const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(w, 4)), eight);
            int32x4_t &acc = j == 0 ? a0 : j == 1 ? a1 : j == 2 ? a2 : a3;
            acc = vdotq_s32(acc, lo, vld1q_s8(xi + 32 * j));
            acc = vdotq_s32(acc, hi, vld1q_s8(xi + 32 * j + 16));
        }
    }
    return uint64_t(vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3))));
}

using Kernel = uint64_t (*)(const uint8_t *, size_t, const int8_t *);

static std::atomic<uint64_t> sink{0};

// Best GB/s of `reps` passes over the buffer. The buffer is a sequence of `matrix`-byte pieces, each split
// in contiguous slices across `threads`, the way a decode step walks its matrices (matrix == bytes: one
// slice per thread over the whole buffer). There is no barrier between pieces, so this is an upper bound.
static double bandwidth(const uint8_t *buf, size_t bytes, size_t matrix, int threads, Kernel kernel, const int8_t *x,
    int reps) {
    double best = 0;
    for (int r = 0; r < reps; r++) {
        const double s = runPinned(threads, [&](int t) {
            uint64_t v = 0;
            for (size_t m = 0; m < bytes; m += matrix) {
                const size_t begin = matrix * t / threads / 64 * 64, end = matrix * (t + 1) / threads / 64 * 64;
                v += kernel(buf + m + begin, end - begin, x);
            }
            sink += v;
        });
        best = std::max(best, double(bytes) / s / 1e9);
    }
    return best;
}

// sdot with operands in registers: 8 independent accumulators hide the latency.
static double sdotGmacs(int threads) {
    constexpr uint64_t iters = 50'000'000;
    const double s = runPinned(threads, [](int t) {
        int8x16_t a = vdupq_n_s8(int8_t(t + 1)), b = vdupq_n_s8(3);
        // distinct starting values, or the compiler merges identical accumulators into one
        int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(1), c2 = vdupq_n_s32(2), c3 = vdupq_n_s32(3);
        int32x4_t c4 = vdupq_n_s32(4), c5 = vdupq_n_s32(5), c6 = vdupq_n_s32(6), c7 = vdupq_n_s32(7);
        __asm__ volatile("" : "+w"(c0), "+w"(c1), "+w"(c2), "+w"(c3), "+w"(c4), "+w"(c5), "+w"(c6), "+w"(c7));
        for (uint64_t i = 0; i < iters; i++) {
            c0 = vdotq_s32(c0, a, b); c1 = vdotq_s32(c1, a, b); c2 = vdotq_s32(c2, a, b); c3 = vdotq_s32(c3, a, b);
            c4 = vdotq_s32(c4, a, b); c5 = vdotq_s32(c5, a, b); c6 = vdotq_s32(c6, a, b); c7 = vdotq_s32(c7, a, b);
            __asm__ volatile("" : "+w"(a), "+w"(b)); // keep the loop from being folded
        }
        const int32x4_t c = vaddq_s32(vaddq_s32(vaddq_s32(c0, c1), vaddq_s32(c2, c3)),
                                      vaddq_s32(vaddq_s32(c4, c5), vaddq_s32(c6, c7)));
        sink += uint64_t(vaddvq_s32(c));
    });
    return double(iters) * 8 * 16 * threads / s / 1e9;
}

// Round trip of an empty ThreadPool::run: wake the workers, wait for them. `gap` of idle time before
// each step lets workers with a short spin time fall asleep; only the run() calls are timed.
static double poolRoundTripUs(int threads, std::chrono::microseconds spin, std::chrono::microseconds gap, int steps) {
    ThreadPool pool(threads, spin);
    pool.run([](int, int) {}); // start-up
    double total = 0;
    for (int i = 0; i < steps; i++) {
        const auto idle = Clock::now() + gap;
        while (Clock::now() < idle) {}
        const auto start = Clock::now();
        pool.run([](int, int) {});
        total += seconds(start);
    }
    return total / steps * 1e6;
}

// ms per token for the products of every quantized matrix in `model`, best of `tokens`.
static void decodeProducts(const ModelFile &model, int threads, int tokens) {
    std::vector<Matrix> matrices;
    uint64_t bytes = 0;
    for (const TensorInfo &t : model.tensors())
        if (isQuantized(t.dtype)) matrices.push_back({model.data(t), t.dtype, t.shape[0], t.shape[1]}), bytes += t.nbytes;
    if (matrices.empty()) return;
    std::map<size_t, QuantizedActivations> inputs; // one random input per width
    size_t maxRows = 0;
    for (const Matrix &m : matrices) {
        maxRows = std::max(maxRows, m.rows);
        if (inputs.count(m.cols)) continue;
        std::vector<float> x(m.cols);
        for (size_t i = 0; i < x.size(); i++) x[i] = float(int(i * 2654435761u % 2001) - 1000) / 1000.0f;
        quantizeActivations(x, inputs[m.cols]);
    }
    std::vector<std::vector<float>> outputs;
    for (const Matrix &m : matrices) outputs.emplace_back(m.rows);

    ThreadPool pool(threads);
    double separate = 1e9, single = 1e9;
    for (int t = 0; t < tokens; t++) {
        auto start = Clock::now();
        for (size_t i = 0; i < matrices.size(); i++) {
            const Product p{&matrices[i], outputs[i].data()};
            matvec(pool, std::span(&p, 1), inputs[matrices[i].cols]);
        }
        separate = std::min(separate, seconds(start));
        // one step: every thread takes its share of every matrix
        start = Clock::now();
        pool.run([&](int thread, int threads) {
            for (size_t i = 0; i < matrices.size(); i++) {
                const size_t groups = matrices[i].rows / kQuantRows;
                matvecRowGroups(matrices[i], inputs[matrices[i].cols], groups * thread / threads,
                    groups * (thread + 1) / threads, outputs[i].data());
            }
        });
        single = std::min(single, seconds(start));
    }
    std::printf("\ndecode kernels over %zu matrices, %.3f GB, %d threads (best of %d tokens)\n", matrices.size(),
        double(bytes) / 1e9, pool.size(), tokens);
    std::printf("  one step per matrix:  %6.1f ms/token  %5.2f GB/s  %5.1f tok/s ceiling\n", separate * 1e3,
        double(bytes) / separate / 1e9, 1 / separate);
    std::printf("  one step in total:    %6.1f ms/token  %5.2f GB/s  %5.1f tok/s ceiling\n", single * 1e3,
        double(bytes) / single / 1e9, 1 / single);
}

// ms per prompt token for the products of every quantized matrix but the head, `count` tokens per batch.
static void prefillProducts(const ModelFile &model, int threads, size_t count, int repeats) {
    std::vector<Matrix> matrices;
    double macs = 0;
    for (const TensorInfo &t : model.tensors())
        if (isQuantized(t.dtype) && t.name != "model.embed_tokens.weight") {
            matrices.push_back({model.data(t), t.dtype, t.shape[0], t.shape[1]});
            macs += double(t.shape[0]) * double(t.shape[1]);
        }
    if (matrices.empty()) return;
    ThreadPool pool(threads);
    std::map<size_t, QuantizedActivations> inputs;
    for (const Matrix &m : matrices) {
        if (inputs.count(m.cols)) continue;
        std::vector<float> x(count * m.cols);
        for (size_t i = 0; i < x.size(); i++) x[i] = float(int(i * 2654435761u % 2001) - 1000) / 1000.0f;
        quantizeActivations(pool, x, count, inputs[m.cols]);
    }
    std::vector<std::vector<float>> outputs;
    for (const Matrix &m : matrices) outputs.emplace_back(count * m.rows);
    double best = 1e9;
    for (int r = 0; r < repeats; r++) {
        const auto start = Clock::now();
        for (size_t i = 0; i < matrices.size(); i++) {
            const Product p{&matrices[i], outputs[i].data()};
            matmul(pool, std::span(&p, 1), inputs[matrices[i].cols]);
        }
        best = std::min(best, seconds(start));
    }
    const double perToken = best / double(count);
    std::printf("  %d threads, %3zu tokens per batch: %6.2f ms/token  %6.1f tok/s ceiling  %6.1f GMAC/s\n", threads, count,
        perToken * 1e3, 1 / perToken, macs / perToken / 1e9);
}

// Random bytes for a matrix in format `t`: its quantization of random weights, so the scales are sane.
static std::vector<uint8_t> randomMatrixBytes(DType t, size_t rows, size_t cols, uint32_t seed) {
    std::vector<float> w(rows * cols);
    uint32_t state = seed;
    for (float &v : w) {
        float sum = 0;
        for (int i = 0; i < 4; i++) state = state * 1664525u + 1013904223u, sum += float(state >> 8) / float(1 << 24) - 0.5f;
        v = sum * 0.03f; // roughly normal
    }
    std::vector<uint8_t> bytes(quantizedBytes(t, rows, cols));
    quantizeMatrix(w.data(), rows, cols, t, bytes.data());
    return bytes;
}

static void expertKernels(DType t, size_t mb, int maxThreads) {
    constexpr size_t kDim = 2048, kFf = 512, kLayers = 40, kPerToken = 8;
    const std::vector<uint8_t> gateUpOne = randomMatrixBytes(t, 2 * kFf, kDim, 1), downOne = randomMatrixBytes(t, kDim, kFf, 2);
    const size_t expertBytes = gateUpOne.size() + downOne.size();
    const size_t experts = std::max<size_t>(2 * kPerToken, (mb << 20) / expertBytes);
    std::vector<uint8_t> gateUp(experts * gateUpOne.size()), down(experts * downOne.size());
    for (size_t e = 0; e < experts; e++) {
        std::memcpy(gateUp.data() + e * gateUpOne.size(), gateUpOne.data(), gateUpOne.size());
        std::memcpy(down.data() + e * downOne.size(), downOne.data(), downOne.size());
    }
    std::vector<Matrix> guMatrices, dnMatrices;
    for (size_t e = 0; e < experts; e++) {
        guMatrices.push_back({gateUp.data() + e * gateUpOne.size(), t, 2 * kFf, kDim});
        dnMatrices.push_back({down.data() + e * downOne.size(), t, kDim, kFf});
    }
    std::vector<float> x(kDim), a(kFf);
    for (size_t i = 0; i < kDim; i++) x[i] = float(int(i * 2654435761u % 2001) - 1000) / 1000.0f;
    for (size_t i = 0; i < kFf; i++) a[i] = float(int(i * 40503u % 2001) - 1000) / 1000.0f;
    QuantizedActivations qx, qa;
    quantizeActivations(x, qx);
    quantizeActivations(a, qa);
    std::vector<std::vector<float>> guOut(kPerToken, std::vector<float>(2 * kFf)), dnOut(kPerToken, std::vector<float>(kDim));

    const double weightsPerToken = double(kLayers * kPerToken) * double(3 * kDim * kFf);
    const double bytesPerToken = double(kLayers * kPerToken) * double(expertBytes);
    std::printf("%s: %.3f bits/weight, %.2f MB per expert, %zu experts in the pool (%.0f MB)\n", dtypeName(t),
        double(expertBytes) * 8 / double(3 * kDim * kFf), double(expertBytes) / 1e6, experts, double(experts * expertBytes) / 1e6);
    for (int threads = 1; threads <= maxThreads; threads++) {
        ThreadPool pool(threads);
        uint32_t state = 12345;
        double best = 1e9;
        for (int token = 0; token < 6; token++) {
            const auto start = Clock::now();
            for (size_t layer = 0; layer < kLayers; layer++) {
                std::vector<size_t> chosen;
                while (chosen.size() < kPerToken) {
                    state = state * 1664525u + 1013904223u;
                    const size_t e = (state >> 8) % experts;
                    if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e);
                }
                Product gu[kPerToken], dn[kPerToken];
                for (size_t i = 0; i < kPerToken; i++) gu[i] = {&guMatrices[chosen[i]], guOut[i].data()}, dn[i] = {&dnMatrices[chosen[i]], dnOut[i].data()};
                matvec(pool, gu, qx);
                matvec(pool, dn, qa);
            }
            if (token > 0) best = std::min(best, seconds(start)); // the first token warms the pages
        }
        std::printf("  %d thread%s: %7.1f ms per token (8 experts x 40 layers)  %5.2f GB/s  %5.2f Gweights/s  %5.1f tok/s ceiling\n",
            threads, threads > 1 ? "s" : " ", best * 1e3, bytesPerToken / best / 1e9, weightsPerToken / best / 1e9, 1 / best);
    }
}

int main(int argc, char **argv) {
    std::string modelPath;
    std::vector<DType> expertTypes;
    size_t mb = 512;
    int maxThreads = int(std::max(1u, std::thread::hardware_concurrency()));
    bool productsOnly = false;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) modelPath = argv[++i];
        else if (arg == "--products") productsOnly = true;
        else if (arg == "--experts" && i + 1 < argc) {
            std::string list = argv[++i];
            for (size_t at = 0; at <= list.size();) {
                const size_t comma = std::min(list.find(',', at), list.size());
                expertTypes.push_back(parseDType(list.substr(at, comma - at)));
                at = comma + 1;
            }
        }
        else if (arg == "--mb" && i + 1 < argc) mb = std::stoul(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) maxThreads = std::stoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: pim-bench [--model <model.pim>] [--mb N] [--threads N] [--products]\n       pim-bench --experts q2,q2k,q3k,q4 [--threads N] [--mb N]\n");
            return 2;
        }
    }
    if (!expertTypes.empty()) {
        if (mb == 512) mb = 1024; // the default of the machine measurements is too small for experts
        for (DType t : expertTypes) expertKernels(t, mb, maxThreads);
        return 0;
    }
    if (productsOnly) {
        if (modelPath.empty()) {
            std::fprintf(stderr, "error: --products needs --model\n");
            return 2;
        }
        const ModelFile model(modelPath);
        for (int t = 1; t <= maxThreads; t++) decodeProducts(model, t, 10);
        std::printf("\nprefill kernels over every matrix but the head\n");
        for (int t = 1; t <= maxThreads; t++)
            for (size_t count : {4, 16, 64, 128}) prefillProducts(model, t, count, 3);
        return 0;
    }

    const size_t bytes = mb << 20;
    uint8_t *buf = static_cast<uint8_t *>(std::aligned_alloc(64, bytes));
    if (!buf) {
        std::fprintf(stderr, "error: cannot allocate %zu MB\n", mb);
        return 1;
    }
    for (size_t i = 0; i < bytes; i++) buf[i] = uint8_t(i * 2654435761u >> 24); // touch every page
    alignas(64) int8_t x[kActivationBytes];
    for (size_t i = 0; i < kActivationBytes; i++) x[i] = int8_t(i * 37);

    std::printf("read bandwidth, GB/s (best of 5 passes over %zu MB)\n", mb);
    std::printf("  threads   slice      read   q8 dot   q4 dot\n");
    std::vector<double> best(3, 0);
    for (const size_t matrix : {bytes, size_t(16) << 20, size_t(2) << 20}) {
        for (int t = 1; t <= maxThreads; t++) {
            if (t == 1 && matrix != bytes) continue;
            const double r = bandwidth(buf, bytes, matrix, t, kernelRead, x, 5);
            const double q8 = bandwidth(buf, bytes, matrix, t, kernelQ8, x, 5);
            const double q4 = bandwidth(buf, bytes, matrix, t, kernelQ4, x, 5);
            const std::string slice = matrix == bytes ? "whole" : std::to_string(matrix >> 20) + " MB";
            std::printf("  %7d   %-6s  %6.2f   %6.2f   %6.2f\n", t, slice.c_str(), r, q8, q4);
            best = {std::max(best[0], r), std::max(best[1], q8), std::max(best[2], q4)};
        }
    }

    std::printf("\nsdot throughput, operands in registers\n");
    for (int t = 1; t <= maxThreads; t++) std::printf("  %d thread%s: %6.1f GMAC/s\n", t, t > 1 ? "s" : " ", sdotGmacs(t));

    std::printf("\nThreadPool::run with empty work, us per step\n");
    for (int t = 2; t <= maxThreads; t++)
        std::printf("  %d threads: workers spinning %.2f, asleep %.1f\n", t,
            poolRoundTripUs(t, std::chrono::seconds(1), std::chrono::microseconds(0), 200000),
            poolRoundTripUs(t, std::chrono::microseconds(0), std::chrono::microseconds(200), 5000));

    if (!modelPath.empty()) {
        const ModelFile model(modelPath);
        uint64_t weights = 0;
        size_t matrices = 0;
        for (const TensorInfo &t : model.tensors())
            if (t.shape.size() == 2 && t.numel() >= 65536) weights += t.numel(), matrices++;
        // bytes per weight: block of 32 with an f16 scale
        struct Format { const char *name; double bytesPerWeight; double gbs; };
        const Format formats[] = {{"bf16", 2.0, best[0]}, {"q8", 34.0 / 32, best[1]}, {"q4", 18.0 / 32, best[2]}};
        std::printf("\n%s: %zu matrices, %.3f G weights, all read once per decoded token\n", modelPath.c_str(), matrices,
            double(weights) / 1e9);
        std::printf("  format   GB/token   GB/s used   floor ms/token   ceiling tok/s\n");
        for (const Format &f : formats) {
            const double gb = double(weights) * f.bytesPerWeight / 1e9;
            std::printf("  %-6s   %8.3f   %9.2f   %14.1f   %13.1f\n", f.name, gb, f.gbs, gb / f.gbs * 1e3, f.gbs / gb);
        }
    }
    std::free(buf);
    if (!modelPath.empty()) {
        const ModelFile model(modelPath);
        for (int t = 1; t <= maxThreads; t++) decodeProducts(model, t, 10);
        std::printf("\nprefill kernels over every matrix but the head\n");
        for (int t = 1; t <= maxThreads; t++)
            for (size_t count : {4, 16, 64, 128}) prefillProducts(model, t, count, 3);
    }
    return sink.load() == 42 ? 3 : 0; // never true; makes the sink observable
}
