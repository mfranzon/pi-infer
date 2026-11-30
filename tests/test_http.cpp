#include "http.hpp"
#include "test.hpp"

#include <sys/socket.h>
#include <thread>
#include <unistd.h>

using namespace pi;

// A request written by `client` into one end of a socket pair, read by a Connection on the other.
static bool readFrom(const std::string &client, http::Request &request, size_t maxBody = 1000) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) throw std::runtime_error("socketpair");
    std::thread writer([&] {
        (void)!::write(fds[1], client.data(), client.size());
        ::shutdown(fds[1], SHUT_WR);
    });
    http::Connection c(fds[0]);
    bool ok = false;
    try {
        ok = c.read(request, maxBody);
    } catch (...) {
        writer.join();
        ::close(fds[1]);
        throw;
    }
    writer.join();
    ::close(fds[1]);
    return ok;
}

static int statusOf(const std::string &client) {
    http::Request r;
    try {
        readFrom(client, r);
    } catch (const http::Error &e) {
        return e.status;
    }
    return 200;
}

TEST(http_request) {
    http::Request r;
    CHECK(readFrom("POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: pi\r\nContent-Type: application/json\r\n"
                   "content-length: 7\r\n\r\n{\"a\":1}",
        r));
    CHECK(r.method == "POST" && r.path == "/v1/chat/completions" && r.target == "/v1/chat/completions?x=1");
    CHECK(r.header("content-type") && *r.header("content-type") == "application/json" && r.body == "{\"a\":1}");
    CHECK(readFrom("GET /v1/models HTTP/1.1\r\n\r\n", r) && r.body.empty() && r.headers.empty());
    CHECK(!readFrom("", r)); // closed before a request

    CHECK(statusOf("nonsense\r\n\r\n") == 400);
    CHECK(statusOf("GET / HTTP/1.1\r\nno colon\r\n\r\n") == 400);
    CHECK(statusOf("POST / HTTP/1.1\r\nContent-Length: 5000\r\n\r\n") == 413);
    CHECK(statusOf("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n") == 400);
    CHECK(statusOf("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n") == 400);
    CHECK(statusOf("POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nshort") == 400);
    CHECK(statusOf("GET / HTTP/1.1\r\nX: " + std::string(70000, 'a')) == 431);
}
