#include "thread_pool.hpp"
#include "test.hpp"

#include <numeric>

using namespace pi;
using namespace std::chrono_literals;

TEST(thread_pool_runs_every_thread) {
    ThreadPool pool(4);
    CHECK(pool.size() == 4);
    std::vector<int> hits(4, 0);
    for (int step = 0; step < 10000; step++)
        pool.run([&](int thread, int threads) {
            CHECK(threads == 4);
            hits[thread]++;
        });
    CHECK(hits == std::vector<int>(4, 10000));
}

TEST(thread_pool_parallel_for) {
    ThreadPool pool(3);
    for (size_t n : {0, 1, 2, 5, 31, 32, 33, 1000}) {
        for (size_t align : {1, 4, 32}) {
            std::vector<int> seen(n, 0);
            pool.parallelFor(n, align, [&](size_t begin, size_t end) {
                CHECK(begin % align == 0);
                for (size_t i = begin; i < end; i++) seen[i]++;
            });
            CHECK(std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }));
        }
    }
}

// Workers that went to sleep (spin time 0) still wake for the next step, every time.
TEST(thread_pool_wakes_sleeping_workers) {
    ThreadPool pool(4, 0us);
    std::atomic<int> total{0};
    for (int step = 0; step < 2000; step++) {
        pool.run([&](int, int) { total++; });
        if (step % 100 == 0) std::this_thread::sleep_for(1ms);
    }
    CHECK(total == 4 * 2000);
}

TEST(thread_pool_single_thread) {
    ThreadPool pool(1);
    int calls = 0;
    pool.run([&](int thread, int threads) { calls += thread == 0 && threads == 1; });
    CHECK(calls == 1);
}
