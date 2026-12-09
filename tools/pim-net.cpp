// pim-net: the links between Pis, measured (docs/PLAN.md step 7.1).
//
//   pim-net serve [--port P]
//       Echoes TCP messages (4-byte length, then the payload) and UDP datagrams back to their sender.
//   pim-net ping <host> [--port P] [--sizes 4096,8192,16384] [--rounds N] [--spin] [--udp]
//       Round trips to a `serve`: TCP with TCP_NODELAY, UDP as one (IP-fragmented) datagram, and UDP split
//       into datagrams that fit one Ethernet frame. --spin polls the socket instead of sleeping in recv.
//   pim-net mesh <host0,host1,...> --rank K [--port P] [--floats 2048] [--rounds N] [--algo direct|rsag]
//           [--spin]
//       One process per host, rank K on host K: all-reduces a vector of f32 over TCP between all of them,
//       as tensor parallelism does twice per layer. direct: everyone sends the whole vector to everyone;
//       rsag: reduce-scatter then all-gather, each node sending 1/n of it per peer in each phase.
//       Every rank prints its own times; the result is checked against the expected sum.

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

namespace {

constexpr size_t kFramePayload = 1472; // 1500 MTU - 20 IP - 8 UDP
constexpr size_t kUdpHeader = 8;       // round, chunk index

[[noreturn]] void fail(const std::string &what) {
    throw std::runtime_error(what + ": " + std::strerror(errno));
}

double micros(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

std::vector<std::string> split(const std::string &s, char sep) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t i; (i = s.find(sep, start)) != std::string::npos; start = i + 1) out.push_back(s.substr(start, i - start));
    out.push_back(s.substr(start));
    return out;
}

sockaddr_in resolve(const std::string &host, int port) {
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) throw std::runtime_error("cannot resolve " + host);
    sockaddr_in addr = *reinterpret_cast<sockaddr_in *>(res->ai_addr);
    freeaddrinfo(res);
    addr.sin_port = htons(uint16_t(port));
    return addr;
}

void setInt(int fd, int level, int opt, int value) {
    if (setsockopt(fd, level, opt, &value, sizeof value) != 0) fail("setsockopt");
}

int listenTcp(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) fail("socket");
    setInt(fd, SOL_SOCKET, SO_REUSEADDR, 1);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(uint16_t(port));
    if (bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0) fail("bind tcp " + std::to_string(port));
    if (listen(fd, 16) != 0) fail("listen");
    return fd;
}

// Connects, retrying for up to 30 s while the peer is not listening yet.
int connectTcp(const std::string &host, int port) {
    const sockaddr_in addr = resolve(host, port);
    for (int attempt = 0;; ++attempt) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) fail("socket");
        if (connect(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof addr) == 0) {
            setInt(fd, IPPROTO_TCP, TCP_NODELAY, 1);
            return fd;
        }
        close(fd);
        if (attempt == 300) fail("connect " + host + ":" + std::to_string(port));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

void sendAll(int fd, const void *data, size_t n) {
    auto *p = static_cast<const char *>(data);
    while (n) {
        ssize_t k = send(fd, p, n, 0);
        if (k < 0) {
            if (errno == EINTR) continue;
            fail("send");
        }
        p += k, n -= size_t(k);
    }
}

// Returns false on a clean end of stream before the first byte.
bool recvAll(int fd, void *data, size_t n, bool spin) {
    auto *p = static_cast<char *>(data);
    const size_t total = n;
    while (n) {
        ssize_t k = recv(fd, p, n, spin ? MSG_DONTWAIT : 0);
        if (k == 0) {
            if (n == total) return false;
            throw std::runtime_error("connection closed mid-message");
        }
        if (k < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            fail("recv");
        }
        p += k, n -= size_t(k);
    }
    return true;
}

struct Stats {
    double min, p50, p90, p99, max, mean;
};

Stats stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * double(v.size())))]; };
    return {v.front(), at(0.5), at(0.9), at(0.99), v.back(), sum / double(v.size())};
}

void printRow(const char *what, size_t bytes, const std::vector<double> &us, size_t lost = 0) {
    const Stats s = stats(us);
    // Payload bytes each way per round trip, over the median round trip.
    const double mbps = 2.0 * double(bytes) * 8 / s.p50;
    std::printf("%-12s %6zu  %7.1f %7.1f %7.1f %7.1f %8.1f %7.1f  %6.0f", what, bytes, s.min, s.p50, s.p90, s.p99, s.max,
        s.mean, mbps);
    if (lost) std::printf("  lost %zu", lost);
    std::printf("\n");
}

// ---- serve ----

void serveTcpClient(int fd) {
    std::vector<char> buf;
    for (;;) {
        uint32_t n;
        try {
            if (!recvAll(fd, &n, 4, false)) break;
            buf.resize(n);
            recvAll(fd, buf.data(), n, false);
            sendAll(fd, buf.data(), n);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "tcp client: %s\n", e.what());
            break;
        }
    }
    close(fd);
}

int serve(int port) {
    const int tcp = listenTcp(port);
    const int udp = socket(AF_INET, SOCK_DGRAM, 0);
    if (udp < 0) fail("socket");
    setInt(udp, SOL_SOCKET, SO_RCVBUF, 4 << 20);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(uint16_t(port));
    if (bind(udp, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0) fail("bind udp");

    std::thread([udp] {
        std::vector<char> buf(65536);
        for (;;) {
            sockaddr_in from{};
            socklen_t len = sizeof from;
            ssize_t n = recvfrom(udp, buf.data(), buf.size(), 0, reinterpret_cast<sockaddr *>(&from), &len);
            if (n < 0) continue;
            sendto(udp, buf.data(), size_t(n), 0, reinterpret_cast<sockaddr *>(&from), len);
        }
    }).detach();

    std::printf("pim-net serving TCP and UDP on port %d\n", port);
    std::fflush(stdout);
    for (;;) {
        int fd = accept(tcp, nullptr, nullptr);
        if (fd < 0) continue;
        setInt(fd, IPPROTO_TCP, TCP_NODELAY, 1);
        std::thread(serveTcpClient, fd).detach();
    }
}

// ---- ping ----

std::vector<double> pingTcp(int fd, size_t bytes, int rounds, bool spin) {
    std::vector<char> out(4 + bytes), in(bytes);
    const uint32_t n = uint32_t(bytes);
    std::memcpy(out.data(), &n, 4);
    for (size_t i = 0; i < bytes; ++i) out[4 + i] = char(i * 7);
    std::vector<double> us;
    for (int r = -rounds / 10; r < rounds; ++r) { // the first 10% warm up
        auto t0 = Clock::now();
        sendAll(fd, out.data(), out.size());
        recvAll(fd, in.data(), bytes, spin);
        auto t1 = Clock::now();
        if (std::memcmp(in.data(), out.data() + 4, bytes) != 0) throw std::runtime_error("tcp echo differs");
        if (r >= 0) us.push_back(micros(t0, t1));
    }
    return us;
}

// UDP round trips: the message as datagrams of at most `chunk` bytes of payload each (plus an 8-byte header),
// all sent, then all awaited. A round that misses a datagram for 50 ms counts as lost.
std::vector<double> pingUdp(int fd, size_t bytes, size_t chunk, int rounds, bool spin, size_t &lost) {
    const size_t chunks = (bytes + chunk - 1) / chunk;
    std::vector<char> out(kUdpHeader + chunk), in(65536);
    std::vector<double> us;
    lost = 0;
    for (int r = -rounds / 10; r < rounds; ++r) {
        const uint32_t round = uint32_t(r + rounds);
        auto t0 = Clock::now();
        for (uint32_t c = 0; c < chunks; ++c) {
            const size_t len = std::min(chunk, bytes - c * chunk);
            std::memcpy(out.data(), &round, 4);
            std::memcpy(out.data() + 4, &c, 4);
            if (send(fd, out.data(), kUdpHeader + len, 0) < 0) {
                if (errno == EMSGSIZE) return {}; // larger than this OS allows in one datagram
                fail("udp send");
            }
        }
        size_t got = 0;
        bool timedOut = false;
        while (got < chunks) {
            if (!spin) {
                pollfd p{fd, POLLIN, 0};
                if (poll(&p, 1, 50) == 0) {
                    timedOut = true;
                    break;
                }
            } else if (micros(t0, Clock::now()) > 50000) {
                timedOut = true;
                break;
            }
            ssize_t n = recv(fd, in.data(), in.size(), MSG_DONTWAIT);
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR || errno == ECONNREFUSED) continue;
                fail("udp recv");
            }
            uint32_t gotRound;
            std::memcpy(&gotRound, in.data(), 4);
            if (gotRound == round) ++got; // late datagrams from lost rounds are dropped
        }
        auto t1 = Clock::now();
        if (timedOut) {
            ++lost;
            continue;
        }
        if (r >= 0) us.push_back(micros(t0, t1));
    }
    return us;
}

int ping(const std::string &host, int port, const std::vector<size_t> &sizes, int rounds, bool spin, bool udpToo) {
    const int tcp = connectTcp(host, port);
    const int udp = socket(AF_INET, SOCK_DGRAM, 0);
    if (udp < 0) fail("socket");
    setInt(udp, SOL_SOCKET, SO_RCVBUF, 4 << 20);
    const sockaddr_in addr = resolve(host, port);
    if (connect(udp, reinterpret_cast<const sockaddr *>(&addr), sizeof addr) != 0) fail("udp connect");

    std::printf("round trips to %s, %d rounds each, %s; times in us, Mbit/s = payload both ways / p50\n", host.c_str(),
        rounds, spin ? "spinning" : "blocking");
    std::printf("%-12s %6s  %7s %7s %7s %7s %8s %7s  %6s\n", "", "bytes", "min", "p50", "p90", "p99", "max", "mean",
        "Mbit/s");
    printRow("tcp", 8, pingTcp(tcp, 8, rounds, spin)); // a tiny message first: the floor
    for (size_t bytes : sizes) {
        printRow("tcp", bytes, pingTcp(tcp, bytes, rounds, spin));
        std::fflush(stdout);
    }
    if (!udpToo) return 0;
    for (size_t bytes : sizes) {
        size_t lost;
        auto us = pingUdp(udp, bytes, bytes, rounds, spin, lost);
        if (us.empty()) std::printf("%-12s %6zu  too large for one datagram here\n", "udp-1dgram", bytes);
        else printRow("udp-1dgram", bytes, us, lost);
        std::fflush(stdout);
        us = pingUdp(udp, bytes, kFramePayload - kUdpHeader, rounds, spin, lost);
        if (!us.empty()) printRow("udp-frames", bytes, us, lost);
    }
    return 0;
}

// ---- mesh ----

int mesh(const std::vector<std::string> &hosts, int rank, int port, size_t floats, int rounds, const std::string &algo,
    bool spin) {
    const int n = int(hosts.size());
    if (rank < 0 || rank >= n) throw std::runtime_error("--rank out of range");
    if (algo != "direct" && algo != "rsag") throw std::runtime_error("--algo is direct or rsag");
    // Several ranks on one host (a local test) listen on port + rank.
    auto portOf = [&](int r) {
        return port + (std::count(hosts.begin(), hosts.end(), hosts[size_t(r)]) > 1 ? r : 0);
    };

    // Rank k connects to every lower rank and accepts every higher one; each side then knows the other's rank.
    std::vector<int> peer(size_t(n), -1);
    const int lst = listenTcp(portOf(rank));
    for (int j = 0; j < rank; ++j) {
        peer[size_t(j)] = connectTcp(hosts[size_t(j)], portOf(j));
        const uint32_t me = uint32_t(rank);
        sendAll(peer[size_t(j)], &me, 4);
    }
    for (int k = rank + 1; k < n; ++k) {
        int fd = accept(lst, nullptr, nullptr);
        if (fd < 0) fail("accept");
        setInt(fd, IPPROTO_TCP, TCP_NODELAY, 1);
        uint32_t who;
        recvAll(fd, &who, 4, false);
        if (int(who) <= rank || int(who) >= n || peer[who] >= 0) throw std::runtime_error("unexpected peer rank");
        peer[who] = fd;
    }
    close(lst);

    // Rank r's vector is r+1 + i*1e-3; the all-reduced sum is known in closed form.
    std::vector<float> mine(floats), sum(floats), in(floats);
    auto fill = [&] {
        for (size_t i = 0; i < floats; ++i) mine[i] = float(rank + 1) + float(i % 1000) * 1e-3f;
    };
    std::vector<double> us;
    for (int r = -rounds / 10 - 1; r < rounds; ++r) {
        fill();
        auto t0 = Clock::now();
        if (algo == "direct") {
            for (int j = 0; j < n; ++j)
                if (j != rank) sendAll(peer[size_t(j)], mine.data(), floats * 4);
            sum = mine;
            for (int j = 0; j < n; ++j) {
                if (j == rank) continue;
                recvAll(peer[size_t(j)], in.data(), floats * 4, spin);
                for (size_t i = 0; i < floats; ++i) sum[i] += in[i];
            }
        } else {
            // Reduce-scatter: peer j gets my slice j; I sum everyone's slice `rank` (in rank order: identical everywhere).
            auto lo = [&](int j) { return floats * size_t(j) / size_t(n); };
            for (int j = 0; j < n; ++j)
                if (j != rank) sendAll(peer[size_t(j)], mine.data() + lo(j), (lo(j + 1) - lo(j)) * 4);
            const size_t len = lo(rank + 1) - lo(rank);
            float *own = mine.data() + lo(rank);
            for (int j = 0; j < n; ++j) {
                if (j == rank) continue;
                recvAll(peer[size_t(j)], in.data(), len * 4, spin);
                for (size_t i = 0; i < len; ++i) own[i] += in[i];
            }
            // All-gather: my summed slice to everyone.
            for (int j = 0; j < n; ++j)
                if (j != rank) sendAll(peer[size_t(j)], own, len * 4);
            for (int j = 0; j < n; ++j)
                if (j != rank) recvAll(peer[size_t(j)], mine.data() + lo(j), (lo(j + 1) - lo(j)) * 4, spin);
            sum = mine;
        }
        auto t1 = Clock::now();
        if (r >= 0) us.push_back(micros(t0, t1));
        const float base = float(n * (n + 1)) / 2;
        for (size_t i = 0; i < floats; ++i) {
            const float want = base + float(n) * float(i % 1000) * 1e-3f;
            if (std::fabs(sum[i] - want) > 1e-3f * std::fabs(want)) throw std::runtime_error("wrong all-reduce sum");
        }
    }
    for (int fd : peer)
        if (fd >= 0) close(fd);

    const Stats s = stats(us);
    std::printf("rank %d/%d %-6s %5zu floats %s: min %.1f p50 %.1f p90 %.1f p99 %.1f max %.1f mean %.1f us"
                " -> 48 per token: %.2f ms (p50)\n",
        rank, n, algo.c_str(), floats, spin ? "spin " : "block", s.min, s.p50, s.p90, s.p99, s.max, s.mean,
        48 * s.p50 / 1000);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    const char *usage = "usage: pim-net serve [--port P]\n"
                        "       pim-net ping <host> [--port P] [--sizes a,b,..] [--rounds N] [--spin] [--udp]\n"
                        "       pim-net mesh <host0,host1,..> --rank K [--port P] [--floats N] [--rounds N]"
                        " [--algo direct|rsag] [--spin]\n";
    if (argc < 2) {
        std::fputs(usage, stderr);
        return 2;
    }
    const std::string mode = argv[1];
    std::string target;
    int port = 9870, rounds = 2000, rank = -1;
    size_t floats = 2048;
    std::string algo = "direct";
    bool spin = false, udp = false;
    std::vector<size_t> sizes = {4096, 8192, 16384};
    try {
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            const bool value = i + 1 < argc;
            if (arg == "--port" && value) port = std::stoi(argv[++i]);
            else if (arg == "--rounds" && value) rounds = std::stoi(argv[++i]);
            else if (arg == "--rank" && value) rank = std::stoi(argv[++i]);
            else if (arg == "--floats" && value) floats = std::stoul(argv[++i]);
            else if (arg == "--algo" && value) algo = argv[++i];
            else if (arg == "--spin") spin = true;
            else if (arg == "--udp") udp = true;
            else if (arg == "--sizes" && value) {
                sizes.clear();
                for (const auto &s : split(argv[++i], ',')) sizes.push_back(std::stoul(s));
            } else if (target.empty() && arg[0] != '-') target = arg;
            else {
                std::fputs(usage, stderr);
                return 2;
            }
        }
        if (mode == "serve") return serve(port);
        if (mode == "ping" && !target.empty()) return ping(target, port, sizes, rounds, spin, udp);
        if (mode == "mesh" && !target.empty()) return mesh(split(target, ','), rank, port, floats, rounds, algo, spin);
        std::fputs(usage, stderr);
        return 2;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "pim-net: %s\n", e.what());
        return 1;
    }
}
