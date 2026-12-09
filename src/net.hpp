#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// A full mesh of TCP connections between the nodes of a cluster, and the few collective operations tensor
// parallelism needs (docs/PLAN.md, milestone 7). Every rank calls the same operations in the same order; the
// bytes carry no framing, so a rank that falls out of step corrupts the stream instead of failing politely.
//
// Sockets are TCP with TCP_NODELAY (measured: UDP is no faster for these sizes). Every operation is one
// `exchange`: sends to and receives from all the peers at once over non-blocking sockets, so no message size can
// deadlock. Waiting is by poll() (the default) or by spinning on the sockets.
//
// allReduce adds the ranks' vectors in rank order everywhere, so every rank ends with the same bits: nodes
// that hold a replicated state (the residual stream) stay identical.
namespace pi {

class Mesh {
public:
    enum class Algo {
        Direct, // every rank sends its whole vector to every other and sums all of them
        ScatterGather // reduce-scatter then all-gather: each rank sums one slice, sends it to the others
    };
    struct Options {
        bool spin = false; // measured (4 Pis): spinning is no faster in the engine and has 10-25 ms hiccups; poll() is steady
        Algo algo = Algo::ScatterGather;
        int connectSeconds = 60;
    };

    // endpoints[k] = "host:port" where rank k listens. Rank k connects to the lower ranks and accepts the higher
    // ones. Blocks until the mesh is complete.
    Mesh(const std::vector<std::string> &endpoints, int rank, Options options);
    Mesh(const std::vector<std::string> &endpoints, int rank) : Mesh(endpoints, rank, Options{}) {}
    ~Mesh();
    Mesh(const Mesh &) = delete;
    Mesh &operator=(const Mesh &) = delete;

    int rank() const { return rank_; }
    int size() const { return size_; }

    // x[0, n) = the sum over the ranks, in rank order.
    void allReduce(float *x, size_t n);
    // Rank 0's `bytes` bytes to everyone.
    void broadcast(void *data, size_t bytes);
    // Every rank's `bytes` bytes, at out + rank * bytes on rank 0 (out unused elsewhere).
    void gather(const void *mine, size_t bytes, void *out);
    // Waits for every rank.
    void barrier();

    // Time spent inside the collectives (waiting for the slowest rank included), by kind.
    struct Stats {
        size_t calls = 0;
        size_t bytesSent = 0;
        double seconds = 0;
        std::vector<double> micros; // one entry per call, when sampling
    };
    enum Kind { kAllReduce, kBroadcast, kGather, kBarrier, kKinds };
    const Stats &stats(Kind kind) const { return stats_[kind]; }
    void resetStats();
    // Keep each call's duration, for percentiles (allocates; off by default).
    void sample(bool on) { sampling_ = on; }
    static const char *kindName(int kind);

private:
    struct Transfer {
        int peer;
        const char *send;
        size_t sendLen;
        char *recv;
        size_t recvLen;
    };
    void exchange(std::vector<Transfer> &transfers);
    void record(Kind kind, size_t bytes, std::chrono::steady_clock::time_point start);

    int rank_, size_;
    Options options_;
    std::vector<int> fd_; // per rank, -1 for itself
    std::vector<float> scratch_;
    Stats stats_[kKinds];
    bool sampling_ = false;
};

} // namespace pi
