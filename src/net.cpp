#include "net.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace pi {

namespace {

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("net: " + what + ": " + std::strerror(errno)); }

void setInt(int fd, int level, int opt, int value) {
    if (::setsockopt(fd, level, opt, &value, sizeof value) != 0) fail("setsockopt");
}

void splitEndpoint(const std::string &endpoint, std::string &host, int &port) {
    const size_t colon = endpoint.rfind(':');
    if (colon == std::string::npos) throw std::runtime_error("net: endpoint \"" + endpoint + "\" is not host:port");
    host = endpoint.substr(0, colon);
    port = std::stoi(endpoint.substr(colon + 1));
}

sockaddr_in resolve(const std::string &host, int port) {
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    if (::getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) throw std::runtime_error("net: cannot resolve " + host);
    sockaddr_in addr = *reinterpret_cast<sockaddr_in *>(res->ai_addr);
    ::freeaddrinfo(res);
    addr.sin_port = htons(uint16_t(port));
    return addr;
}

void sendBlocking(int fd, const void *data, size_t n) {
    const char *p = static_cast<const char *>(data);
    while (n) {
        const ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
        if (k < 0) {
            if (errno == EINTR) continue;
            fail("send");
        }
        p += k, n -= size_t(k);
    }
}

void recvBlocking(int fd, void *data, size_t n) {
    char *p = static_cast<char *>(data);
    while (n) {
        const ssize_t k = ::recv(fd, p, n, 0);
        if (k == 0) throw std::runtime_error("net: peer closed the connection");
        if (k < 0) {
            if (errno == EINTR) continue;
            fail("recv");
        }
        p += k, n -= size_t(k);
    }
}

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

} // namespace

const char *Mesh::kindName(int kind) {
    static const char *names[kKinds] = {"all-reduce", "broadcast", "gather", "barrier"};
    return names[kind];
}

Mesh::Mesh(const std::vector<std::string> &endpoints, int rank, Options options)
    : rank_(rank), size_(int(endpoints.size())), options_(options), fd_(endpoints.size(), -1) {
    if (rank < 0 || rank >= size_) throw std::runtime_error("net: rank out of range");
    if (size_ == 1) return;
    std::string host;
    int port = 0;
    splitEndpoint(endpoints[size_t(rank)], host, port);
    int listener = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) fail("socket");
    setInt(listener, SOL_SOCKET, SO_REUSEADDR, 1);
    sockaddr_in me{};
    me.sin_family = AF_INET;
    me.sin_addr.s_addr = htonl(INADDR_ANY);
    me.sin_port = htons(uint16_t(port));
    if (::bind(listener, reinterpret_cast<sockaddr *>(&me), sizeof me) != 0) fail("bind port " + std::to_string(port));
    if (::listen(listener, 16) != 0) fail("listen");

    const auto tune = [](int fd) {
        setInt(fd, IPPROTO_TCP, TCP_NODELAY, 1);
        setInt(fd, SOL_SOCKET, SO_SNDBUF, 1 << 20);
        setInt(fd, SOL_SOCKET, SO_RCVBUF, 1 << 20);
    };
    try {
        for (int j = 0; j < rank; j++) {
            std::string peerHost;
            int peerPort = 0;
            splitEndpoint(endpoints[size_t(j)], peerHost, peerPort);
            const sockaddr_in addr = resolve(peerHost, peerPort);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(options.connectSeconds);
            for (;;) {
                const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
                if (fd < 0) fail("socket");
                if (::connect(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof addr) == 0) {
                    tune(fd);
                    const uint32_t hello[2] = {uint32_t(rank), uint32_t(size_)};
                    sendBlocking(fd, hello, sizeof hello);
                    fd_[size_t(j)] = fd;
                    break;
                }
                ::close(fd);
                if (std::chrono::steady_clock::now() > deadline) fail("connect to rank " + std::to_string(j) + " at " + endpoints[size_t(j)]);
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
        for (int k = rank + 1; k < size_; k++) {
            const int fd = ::accept(listener, nullptr, nullptr);
            if (fd < 0) fail("accept");
            tune(fd);
            uint32_t hello[2];
            recvBlocking(fd, hello, sizeof hello);
            if (int(hello[0]) <= rank || int(hello[0]) >= size_ || fd_[hello[0]] >= 0 || int(hello[1]) != size_)
                throw std::runtime_error("net: unexpected peer (rank " + std::to_string(hello[0]) + " of " + std::to_string(hello[1]) + ")");
            fd_[hello[0]] = fd;
        }
    } catch (...) {
        ::close(listener);
        for (int fd : fd_)
            if (fd >= 0) ::close(fd);
        throw;
    }
    ::close(listener);
}

Mesh::~Mesh() {
    for (int fd : fd_)
        if (fd >= 0) ::close(fd);
}

void Mesh::resetStats() {
    for (Stats &s : stats_) s = {};
}

void Mesh::record(Kind kind, size_t bytes, std::chrono::steady_clock::time_point start) {
    Stats &s = stats_[kind];
    const double dt = since(start);
    s.calls++;
    s.bytesSent += bytes;
    s.seconds += dt;
    if (sampling_) s.micros.push_back(dt * 1e6);
}

void Mesh::exchange(std::vector<Transfer> &transfers) {
    struct State {
        size_t sent = 0, received = 0;
    };
    std::vector<State> st(transfers.size());
    std::vector<pollfd> polls;
    size_t pending = 0;
    for (const Transfer &t : transfers) pending += (t.sendLen > 0) + (t.recvLen > 0);
    while (pending) {
        bool progress = false;
        for (size_t i = 0; i < transfers.size(); i++) {
            Transfer &t = transfers[i];
            State &s = st[i];
            const int fd = fd_[size_t(t.peer)];
            if (s.sent < t.sendLen) {
                const ssize_t k = ::send(fd, t.send + s.sent, t.sendLen - s.sent, MSG_DONTWAIT | MSG_NOSIGNAL);
                if (k > 0) {
                    s.sent += size_t(k);
                    progress = true;
                    if (s.sent == t.sendLen) pending--;
                } else if (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    fail("send to rank " + std::to_string(t.peer));
                }
            }
            if (s.received < t.recvLen) {
                const ssize_t k = ::recv(fd, t.recv + s.received, t.recvLen - s.received, MSG_DONTWAIT);
                if (k > 0) {
                    s.received += size_t(k);
                    progress = true;
                    if (s.received == t.recvLen) pending--;
                } else if (k == 0) {
                    throw std::runtime_error("net: rank " + std::to_string(t.peer) + " closed the connection");
                } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    fail("recv from rank " + std::to_string(t.peer));
                }
            }
        }
        if (progress || options_.spin || !pending) continue;
        polls.clear();
        for (size_t i = 0; i < transfers.size(); i++) {
            short events = 0;
            if (st[i].sent < transfers[i].sendLen) events |= POLLOUT;
            if (st[i].received < transfers[i].recvLen) events |= POLLIN;
            if (events) polls.push_back({fd_[size_t(transfers[i].peer)], events, 0});
        }
        if (::poll(polls.data(), polls.size(), -1) < 0 && errno != EINTR) fail("poll");
    }
}

void Mesh::allReduce(float *x, size_t n) {
    if (size_ == 1 || n == 0) return;
    const auto start = std::chrono::steady_clock::now();
    const size_t peers = size_t(size_) - 1;
    std::vector<Transfer> transfers;
    transfers.reserve(peers);
    size_t sentBytes = 0;
    if (options_.algo == Algo::Direct || n < size_t(size_) * 4) {
        scratch_.resize(peers * n);
        size_t slot = 0;
        std::vector<const float *> from(static_cast<size_t>(size_)); // rank -> its vector
        for (int j = 0; j < size_; j++) {
            if (j == rank_) {
                from[size_t(j)] = x;
                continue;
            }
            float *in = scratch_.data() + slot++ * n;
            from[size_t(j)] = in;
            transfers.push_back({j, reinterpret_cast<const char *>(x), n * 4, reinterpret_cast<char *>(in), n * 4});
        }
        sentBytes = peers * n * 4;
        exchange(transfers);
        for (size_t i = 0; i < n; i++) {
            float s = from[0][i];
            for (int j = 1; j < size_; j++) s += from[size_t(j)][i];
            x[i] = s;
        }
    } else {
        const auto lo = [&](int j) { return n * size_t(j) / size_t(size_); };
        const size_t mine = lo(rank_ + 1) - lo(rank_);
        scratch_.resize(peers * mine);
        // reduce-scatter: peer j gets my piece j and I receive everyone's piece `rank`
        size_t slot = 0;
        std::vector<const float *> from(static_cast<size_t>(size_));
        for (int j = 0; j < size_; j++) {
            if (j == rank_) {
                from[size_t(j)] = x + lo(j);
                continue;
            }
            float *in = scratch_.data() + slot++ * mine;
            from[size_t(j)] = in;
            transfers.push_back({j, reinterpret_cast<const char *>(x + lo(j)), (lo(j + 1) - lo(j)) * 4, reinterpret_cast<char *>(in), mine * 4});
            sentBytes += (lo(j + 1) - lo(j)) * 4;
        }
        exchange(transfers);
        float *own = x + lo(rank_);
        for (size_t i = 0; i < mine; i++) {
            float s = from[0][i];
            for (int j = 1; j < size_; j++) s += from[size_t(j)][i];
            own[i] = s;
        }
        // all-gather the summed pieces
        transfers.clear();
        for (int j = 0; j < size_; j++)
            if (j != rank_) transfers.push_back({j, reinterpret_cast<const char *>(own), mine * 4, reinterpret_cast<char *>(x + lo(j)), (lo(j + 1) - lo(j)) * 4});
        sentBytes += peers * mine * 4;
        exchange(transfers);
    }
    record(kAllReduce, sentBytes, start);
}

void Mesh::broadcast(void *data, size_t bytes) {
    if (size_ == 1 || bytes == 0) return;
    const auto start = std::chrono::steady_clock::now();
    std::vector<Transfer> transfers;
    if (rank_ == 0)
        for (int j = 1; j < size_; j++) transfers.push_back({j, static_cast<const char *>(data), bytes, nullptr, 0});
    else
        transfers.push_back({0, nullptr, 0, static_cast<char *>(data), bytes});
    exchange(transfers);
    record(kBroadcast, rank_ == 0 ? bytes * size_t(size_ - 1) : 0, start);
}

void Mesh::gather(const void *mine, size_t bytes, void *out) {
    if (size_ == 1 || bytes == 0) {
        if (out && size_ == 1) std::memcpy(out, mine, bytes);
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<Transfer> transfers;
    if (rank_ == 0) {
        std::memcpy(out, mine, bytes);
        for (int j = 1; j < size_; j++) transfers.push_back({j, nullptr, 0, static_cast<char *>(out) + size_t(j) * bytes, bytes});
    } else {
        transfers.push_back({0, static_cast<const char *>(mine), bytes, nullptr, 0});
    }
    exchange(transfers);
    record(kGather, rank_ == 0 ? 0 : bytes, start);
}

void Mesh::barrier() {
    if (size_ == 1) return;
    const auto start = std::chrono::steady_clock::now();
    char token = 1;
    std::vector<char> all(static_cast<size_t>(size_));
    std::vector<Transfer> transfers;
    if (rank_ == 0) {
        for (int j = 1; j < size_; j++) transfers.push_back({j, nullptr, 0, &all[size_t(j)], 1});
        exchange(transfers);
        transfers.clear();
        for (int j = 1; j < size_; j++) transfers.push_back({j, &token, 1, nullptr, 0});
        exchange(transfers);
    } else {
        transfers.push_back({0, &token, 1, nullptr, 0});
        exchange(transfers);
        transfers.clear();
        transfers.push_back({0, nullptr, 0, &all[0], 1});
        exchange(transfers);
    }
    record(kBarrier, 0, start);
}

} // namespace pi
