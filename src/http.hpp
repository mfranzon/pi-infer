#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// A minimal HTTP/1.1 server over POSIX sockets, for the chat API: one connection at a time, one request
// per connection (responses say Connection: close), bodies by Content-Length. Streams are written as the
// bytes come, ended by closing the connection. Writes to a client that went away fail instead of raising
// SIGPIPE, so a stream can notice and stop.
namespace pi::http {

struct Request {
    std::string method, target, path; // path: target without the query
    std::vector<std::pair<std::string, std::string>> headers; // names lower-cased
    std::string body;
    const std::string *header(std::string_view name) const; // lower-case name; nullptr if absent
};

struct Response {
    int status = 200;
    std::string contentType = "application/json";
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
};

class Connection {
public:
    explicit Connection(int fd) : fd_(fd) {}
    ~Connection();
    Connection(const Connection &) = delete;
    Connection &operator=(const Connection &) = delete;

    // Reads one request. Throws with a status (400, 408, 413, 431...) for a malformed or too large one;
    // returns false if the client closed the connection before sending anything.
    bool read(Request &request, size_t maxBody);
    bool send(const Response &response);
    // A streamed response: the head, then pieces until the connection closes. false once the client is gone.
    bool beginStream(int status, std::string_view contentType, const std::vector<std::pair<std::string, std::string>> &headers);
    bool write(std::string_view bytes);

private:
    bool writeAll(std::string_view bytes);
    int fd_;
    std::string buffer_;
};

struct Error : std::runtime_error {
    Error(int status, const std::string &what) : std::runtime_error(what), status(status) {}
    int status;
};

class Server {
public:
    Server(const std::string &host, int port); // host "0.0.0.0" for every interface
    ~Server();
    int port() const { return port_; } // the bound port (useful with port 0)
    int accept();                      // a connected socket; retries on EINTR

private:
    int fd_ = -1, port_ = 0;
};

const char *statusText(int status);

} // namespace pi::http
