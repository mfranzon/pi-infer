#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <thread>
#include <vector>

// Persistent workers for the many short parallel steps of a forward pass (~170 matrix products per token).
// run(fn) calls fn(thread, threads) on every thread, the caller being thread 0, and returns when all are
// done. Waking the workers is one atomic store when they are spinning (~0.4 us for 3 workers on a Pi 5)
// and a futex wake when they sleep (~7 us): workers spin for `spinTime` after each step, so the steps of a
// token find them awake, then sleep until the next one.
//
// run() must not be called from two threads at once, nor from inside fn; fn must not throw.
namespace pi {

class ThreadPool {
public:
    // threads <= 0: one per hardware thread. On Linux, worker i is pinned to core i (the caller is not
    // pinned).
    explicit ThreadPool(int threads = 0, std::chrono::microseconds spinTime = std::chrono::microseconds(1000));
    ~ThreadPool();
    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;

    int size() const { return threads_; }

    template <typename F> void run(F &&fn) {
        dispatch([](void *f, int thread, int threads) { (*static_cast<F *>(f))(thread, threads); }, &fn);
    }

    // fn(begin, end) over [0, n), one contiguous range per thread (possibly empty), boundaries rounded
    // to multiples of `align`. `active` > 0 uses only the first `active` threads.
    template <typename F> void parallelFor(size_t n, size_t align, F &&fn, int active = 0) {
        run([&](int thread, int threads) {
            if (active > 0 && active < threads) {
                if (thread >= active) return;
                threads = active;
            }
            const size_t units = (n + align - 1) / align;
            const size_t begin = std::min(n, units * thread / threads * align);
            const size_t end = std::min(n, units * (thread + 1) / threads * align);
            if (begin < end) fn(begin, end);
        });
    }

    // One pool for the process, sized to the machine.
    static ThreadPool &shared();

private:
    using Trampoline = void (*)(void *fn, int thread, int threads);
    void dispatch(Trampoline trampoline, void *fn);
    void worker(int index);

    int threads_;
    std::vector<std::thread> workers_;
    std::chrono::microseconds spinTime_;
    Trampoline trampoline_ = nullptr;
    void *fn_ = nullptr;
    // each on its own cache line: workers spin on generation_ while finishing threads bump pending_
    alignas(64) std::atomic<uint32_t> generation_{0};
    alignas(64) std::atomic<int> pending_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    std::atomic<bool> stop_{false};
};

} // namespace pi
