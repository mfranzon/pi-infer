#include "thread_pool.hpp"

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace pi {

namespace {

inline void cpuRelax() {
#if defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

} // namespace

ThreadPool::ThreadPool(int threads, std::chrono::microseconds spinTime)
    : threads_(threads > 0 ? threads : int(std::max(1u, std::thread::hardware_concurrency()))), spinTime_(spinTime) {
    for (int i = 1; i < threads_; i++) workers_.emplace_back([this, i] { worker(i); });
}

ThreadPool::~ThreadPool() {
    stop_.store(true);
    generation_.fetch_add(1);
    generation_.notify_all();
    for (std::thread &t : workers_) t.join();
}

ThreadPool &ThreadPool::shared() {
    static ThreadPool pool;
    return pool;
}

void ThreadPool::dispatch(Trampoline trampoline, void *fn) {
    const int threads = size();
    if (threads == 1) {
        trampoline(fn, 0, 1);
        return;
    }
    trampoline_ = trampoline;
    fn_ = fn;
    pending_.store(threads - 1, std::memory_order_relaxed);
    // seq_cst pairs with the worker's sleeping_ increment: either we see it and wake it, or its wait()
    // sees the new generation and does not block.
    generation_.fetch_add(1);
    if (sleeping_.load() > 0) generation_.notify_all();
    trampoline(fn, 0, threads);
    while (pending_.load(std::memory_order_acquire) > 0) cpuRelax();
}

void ThreadPool::worker(int index) {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(index % CPU_SETSIZE, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
    uint32_t seen = 0;
    for (;;) {
        uint32_t g = generation_.load(std::memory_order_acquire);
        if (g == seen) {
            const auto deadline = std::chrono::steady_clock::now() + spinTime_;
            for (int i = 0; (g = generation_.load(std::memory_order_acquire)) == seen; i++) {
                cpuRelax();
                if ((i & 255) == 255 && std::chrono::steady_clock::now() > deadline) {
                    sleeping_.fetch_add(1);
                    generation_.wait(seen);
                    sleeping_.fetch_sub(1);
                }
            }
        }
        seen = g;
        if (stop_.load(std::memory_order_relaxed)) return;
        trampoline_(fn_, index, threads_);
        pending_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

} // namespace pi
