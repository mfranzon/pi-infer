#include "net.hpp"
#include "test.hpp"

#include <unistd.h>

#include <cmath>
#include <cstring>
#include <thread>

using namespace pi;

namespace {

// One Mesh per thread on the loopback interface; fn(mesh) runs on every rank.
template <typename F> void onCluster(int nodes, Mesh::Options options, F fn) {
    const int base = 20000 + int(getpid() % 2000) * 8;
    std::vector<std::string> endpoints;
    for (int r = 0; r < nodes; r++) endpoints.push_back("127.0.0.1:" + std::to_string(base + r));
    std::vector<std::thread> threads;
    for (int r = 0; r < nodes; r++)
        threads.emplace_back([&, r] {
            Mesh mesh(endpoints, r, options);
            fn(mesh);
        });
    for (std::thread &t : threads) t.join();
}

} // namespace

TEST(net_all_reduce_sums_in_rank_order_and_every_rank_gets_the_same_bits) {
    for (const Mesh::Algo algo : {Mesh::Algo::Direct, Mesh::Algo::ScatterGather})
        for (const bool spin : {true, false})
            for (const int nodes : {2, 3, 4}) {
                Mesh::Options options;
                options.algo = algo;
                options.spin = spin;
                std::vector<std::vector<float>> result(static_cast<size_t>(nodes));
                const size_t sizes[] = {1, 3, 7, 2048, 10243};
                std::vector<std::vector<float>> expected;
                for (size_t n : sizes) {
                    std::vector<float> sum(n, 0.0f);
                    for (int r = 0; r < nodes; r++)
                        for (size_t i = 0; i < n; i++) sum[i] = (r == 0 ? 0.0f : sum[i]) + 0.1f * float(r + 1) * float(i % 17) + 1e-3f * float(i);
                    expected.push_back(sum);
                }
                onCluster(nodes, options, [&](Mesh &mesh) {
                    std::vector<float> all;
                    for (size_t n : sizes) {
                        std::vector<float> x(n);
                        for (size_t i = 0; i < n; i++) x[i] = 0.1f * float(mesh.rank() + 1) * float(i % 17) + 1e-3f * float(i);
                        mesh.allReduce(x.data(), n);
                        all.insert(all.end(), x.begin(), x.end());
                    }
                    result[size_t(mesh.rank())] = all;
                });
                // the same bits on every rank
                for (int r = 1; r < nodes; r++) CHECK(std::memcmp(result[0].data(), result[size_t(r)].data(), result[0].size() * 4) == 0);
                // and the sum, to rounding
                size_t at = 0;
                for (size_t k = 0; k < expected.size(); k++)
                    for (size_t i = 0; i < expected[k].size(); i++, at++) CHECK(std::fabs(result[0][at] - expected[k][i]) <= 1e-4f * (1 + std::fabs(expected[k][i])));
            }
}

TEST(net_broadcast_gather_and_barrier) {
    onCluster(4, Mesh::Options{}, [](Mesh &mesh) {
        int32_t cmd[4] = {0, 0, 0, 0};
        if (mesh.rank() == 0) cmd[0] = 7, cmd[3] = 9;
        mesh.broadcast(cmd, sizeof cmd);
        CHECK(cmd[0] == 7 && cmd[3] == 9);
        std::vector<float> mine(1000, float(mesh.rank() + 1)), all(mesh.rank() == 0 ? 4000 : 0);
        mesh.gather(mine.data(), mine.size() * 4, all.data());
        if (mesh.rank() == 0)
            for (int r = 0; r < 4; r++) CHECK(all[size_t(r) * 1000] == float(r + 1) && all[size_t(r) * 1000 + 999] == float(r + 1));
        mesh.barrier();
        // a big message in both directions at once does not deadlock
        std::vector<float> big(1 << 20, float(mesh.rank()));
        mesh.allReduce(big.data(), big.size());
        CHECK(big[0] == 6.0f && big.back() == 6.0f);
        CHECK(mesh.stats(Mesh::kAllReduce).calls == 1);
    });
}

TEST(net_one_node_is_a_no_op) {
    Mesh mesh({"127.0.0.1:0"}, 0);
    float x[3] = {1, 2, 3};
    mesh.allReduce(x, 3);
    mesh.barrier();
    CHECK(x[0] == 1 && x[2] == 3);
}
