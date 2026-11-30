#include "http.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace pi::http {

namespace {

constexpr size_t kMaxHead = 64 * 1024;
#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0; // macOS: SO_NOSIGPIPE on the socket instead
#endif

std::string lower(std::string_view s) {
    std::string out(s);
    for (char &c : out)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return out;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

} // namespace

const char *statusText(int status) {
    switch (status) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Content Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "Unknown";
    }
}

const std::string *Request::header(std::string_view name) const {
    for (const auto &[k, v] : headers)
        if (k == name) return &v;
    return nullptr;
}

Connection::~Connection() {
    if (fd_ >= 0) {
        ::shutdown(fd_, SHUT_WR);
        ::close(fd_);
    }
}

bool Connection::read(Request &request, size_t maxBody) {
    // a slow or silent client must not hold the server forever
    timeval timeout{30, 0};
    setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
#ifdef SO_NOSIGPIPE
    const int one = 1;
    setsockopt(fd_, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    const auto fill = [&]() {
        char chunk[16384];
        for (;;) {
            const ssize_t n = ::recv(fd_, chunk, sizeof chunk, 0);
            if (n > 0) {
                buffer_.append(chunk, size_t(n));
                return true;
            }
            if (n == 0) return false;
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) throw Error(408, "timed out reading the request");
            return false;
        }
    };
    size_t end;
    while ((end = buffer_.find("\r\n\r\n")) == std::string::npos) {
        if (buffer_.size() > kMaxHead) throw Error(431, "request head too large");
        if (!fill()) {
            if (buffer_.empty()) return false;
            throw Error(400, "connection closed inside the request head");
        }
    }
    const std::string_view head(buffer_.data(), end);
    size_t lineEnd = head.find("\r\n");
    const std::string_view first = head.substr(0, lineEnd);
    const size_t a = first.find(' '), b = first.rfind(' ');
    if (a == std::string_view::npos || b == a || first.substr(b + 1).substr(0, 5) != "HTTP/")
        throw Error(400, "malformed request line");
    request.method = std::string(first.substr(0, a));
    request.target = std::string(first.substr(a + 1, b - a - 1));
    request.path = request.target.substr(0, request.target.find('?'));
    request.headers.clear();
    while (lineEnd != std::string_view::npos) {
        const size_t start = lineEnd + 2;
        lineEnd = head.find("\r\n", start);
        const std::string_view line = head.substr(start, lineEnd == std::string_view::npos ? std::string_view::npos : lineEnd - start);
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) throw Error(400, "malformed header line");
        request.headers.emplace_back(lower(line.substr(0, colon)), std::string(trim(line.substr(colon + 1))));
    }
    if (const std::string *te = request.header("transfer-encoding"); te && lower(*te) != "identity")
        throw Error(400, "chunked request bodies are not supported");
    size_t length = 0;
    if (const std::string *cl = request.header("content-length")) {
        if (cl->empty() || cl->find_first_not_of("0123456789") != std::string::npos || cl->size() > 12)
            throw Error(400, "bad Content-Length");
        length = std::stoull(*cl);
    }
    if (length > maxBody) throw Error(413, "request body too large");
    buffer_.erase(0, end + 4);
    while (buffer_.size() < length)
        if (!fill()) throw Error(400, "connection closed inside the request body");
    request.body = buffer_.substr(0, length);
    buffer_.erase(0, length);
    return true;
}

bool Connection::writeAll(std::string_view bytes) {
    while (!bytes.empty()) {
        const ssize_t n = ::send(fd_, bytes.data(), bytes.size(), kSendFlags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        bytes.remove_prefix(size_t(n));
    }
    return true;
}

static std::string head(int status, std::string_view contentType, const std::vector<std::pair<std::string, std::string>> &headers) {
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + statusText(status) + "\r\n";
    if (!contentType.empty()) h += "Content-Type: " + std::string(contentType) + "\r\n";
    for (const auto &[k, v] : headers) h += k + ": " + v + "\r\n";
    return h + "Connection: close\r\n";
}

bool Connection::send(const Response &r) {
    return writeAll(head(r.status, r.contentType, r.headers) + "Content-Length: " + std::to_string(r.body.size()) +
        "\r\n\r\n" + r.body);
}

bool Connection::beginStream(int status, std::string_view contentType, const std::vector<std::pair<std::string, std::string>> &headers) {
    const int one = 1;
    setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); // each piece out as soon as it is written
    return writeAll(head(status, contentType, headers) + "\r\n");
}

bool Connection::write(std::string_view bytes) { return writeAll(bytes); }

Server::Server(const std::string &host, int port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0) throw std::runtime_error(std::string("socket: ") + std::strerror(errno));
    const int one = 1;
    setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) throw std::runtime_error("bad listen address: " + host);
    if (::bind(fd_, reinterpret_cast<sockaddr *>(&addr), sizeof addr) < 0 || ::listen(fd_, 16) < 0) {
        const std::string why = std::strerror(errno);
        ::close(fd_);
        throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port) + ": " + why);
    }
    socklen_t len = sizeof addr;
    getsockname(fd_, reinterpret_cast<sockaddr *>(&addr), &len);
    port_ = ntohs(addr.sin_port);
}

Server::~Server() {
    if (fd_ >= 0) ::close(fd_);
}

int Server::accept() {
    for (;;) {
        const int fd = ::accept(fd_, nullptr, nullptr);
        if (fd >= 0) return fd;
        if (errno != EINTR && errno != ECONNABORTED) throw std::runtime_error(std::string("accept: ") + std::strerror(errno));
    }
}

} // namespace pi::http
