// pim-bench [--model <model.pim>] [--mb N] [--threads N]
//
// The machine's limits, measured (docs/PLAN.md step 5.0):
//   - streaming read bandwidth over a buffer much larger than the caches, 1..N threads, for three kernels:
//     a plain read, an int8 dot product (q8 matvec inner loop) and a nibble-unpack + dot product (q4);
//   - sdot throughput per core with the data in registers (the prefill compute ceiling);
//   - the round trip of waking N persistent workers and waiting for them: spinning and sleeping.
// With --model it turns the bandwidth into a per-token floor for each weight format: every matrix,
// tied head included, is read once per decoded token.

#include "model_file.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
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

// Round trip of an empty parallel step: the caller publishes a new generation, the other threads see it
// and report done, the caller waits for all of them. The caller is one of the `threads` (it works too).
static double spinRoundTripUs(int threads, int steps) {
    std::atomic<uint32_t> generation{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; t++)
        pool.emplace_back([&, t] {
            pinToCore(t);
            uint32_t seen = 0;
            for (;;) {
                uint32_t g;
                while ((g = generation.load(std::memory_order_acquire)) == seen && !stop.load(std::memory_order_relaxed)) {}
                if (stop.load()) return;
                seen = g;
                done.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    pinToCore(0);
    const auto start = Clock::now();
    for (int i = 0; i < steps; i++) {
        done.store(0, std::memory_order_relaxed);
        generation.fetch_add(1, std::memory_order_acq_rel);
        while (done.load(std::memory_order_acquire) < threads - 1) {}
    }
    const double s = seconds(start);
    stop = true;
    for (std::thread &t : pool) t.join();
    return s / steps * 1e6;
}

// The same with the workers asleep on a condition variable between steps.
static double sleepRoundTripUs(int threads, int steps) {
    std::mutex m;
    std::condition_variable wake, finished;
    uint32_t generation = 0;
    int done = 0;
    bool stop = false;
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; t++)
        pool.emplace_back([&, t] {
            pinToCore(t);
            uint32_t seen = 0;
            std::unique_lock lock(m);
            for (;;) {
                wake.wait(lock, [&] { return generation != seen || stop; });
                if (stop) return;
                seen = generation;
                if (++done == threads - 1) finished.notify_one();
            }
        });
    pinToCore(0);
    const auto start = Clock::now();
    for (int i = 0; i < steps; i++) {
        std::unique_lock lock(m);
        done = 0;
        generation++;
        wake.notify_all();
        finished.wait(lock, [&] { return done == threads - 1; });
    }
    const double s = seconds(start);
    {
        std::lock_guard lock(m);
        stop = true;
    }
    wake.notify_all();
    for (std::thread &t : pool) t.join();
    return s / steps * 1e6;
}

int main(int argc, char **argv) {
    std::string modelPath;
    size_t mb = 512;
    int maxThreads = int(std::max(1u, std::thread::hardware_concurrency()));
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) modelPath = argv[++i];
        else if (arg == "--mb" && i + 1 < argc) mb = std::stoul(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) maxThreads = std::stoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: pim-bench [--model <model.pim>] [--mb N] [--threads N]\n");
            return 2;
        }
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

    std::printf("\nwake all threads and wait for them, empty work, us per step\n");
    for (int t = 2; t <= maxThreads; t++)
        std::printf("  %d threads: spinning %.2f, sleeping %.1f\n", t, spinRoundTripUs(t, 200000), sleepRoundTripUs(t, 20000));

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
    return sink.load() == 42 ? 3 : 0; // never true; makes the sink observable
}
