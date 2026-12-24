// Linux loopback checks for the DeepSeek part server. No GPU or model needed.
#include "../src/ds4/ds4_part_net.hpp"

#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <sys/socket.h>
#include <unistd.h>

using namespace maya::ds4::part;

#define CHECK(expr)                                                      \
    do {                                                                 \
        if (!(expr)) {                                                   \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
            return 1;                                                    \
        }                                                                \
    } while (0)

static sockaddr_in address(const char* ip, int port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = inet_addr(ip);
    a.sin_port = htons(port);
    return a;
}

static int free_port() {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in a = address("0.0.0.0", 0);
    socklen_t len = sizeof a;
    bool ok = bind(fd, (sockaddr*) &a, len) == 0 && getsockname(fd, (sockaddr*) &a, &len) == 0;
    close(fd);
    return ok ? ntohs(a.sin_port) : -1;
}

static int exchange(Conn& front, Conn& part) {
    std::string err;
    CHECK(part.accept(err));
    CHECK(part.peer().rfind("127.0.0.1:", 0) == 0);
    const std::vector<uint8_t> payload{1, 0, 3, 4};
    CHECK(front.send_frame(kHello, payload.data(), payload.size()));
    uint32_t op = 0;
    std::vector<uint8_t> got;
    CHECK(part.recv_frame(op, got) && op == kHello && got == payload);
    CHECK(part.send_frame(kReply, nullptr, 0));
    CHECK(front.recv_frame(op, got) && op == kReply && got.empty());
    return 0;
}

int main() {
    alarm(10);   // a regression in accept must not hang the test
    const char* local = "127.0.0.2";
    const char* peer = "127.0.0.1";
    std::string err;
    unsetenv("MAYA_POOL_BIND");
    unsetenv("MAYA_POOL_PEER");
    {
        Conn part, front;
        int port = free_port();
        CHECK(port > 0 && part.listen(port, err));
        for (auto ip : {peer, local}) {
            CHECK(front.connect(ip, port, 1000, err));
            CHECK(exchange(front, part) == 0);
        }
    }

    setenv("MAYA_POOL_BIND", local, 1);
    setenv("MAYA_POOL_PEER", peer, 1);
    Conn part, front;
    int port = free_port();
    CHECK(port > 0 && part.listen(port, err));
    unsetenv("MAYA_POOL_BIND");   // the running listener keeps its settings
    unsetenv("MAYA_POOL_PEER");
    CHECK(!front.connect(peer, port, 1000, err));
    for (int i = 0; i < 2; ++i) {
        // Queue another source first. It must not take the front's place, even on reconnect.
        int other = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in src = address(local, 0), dst = address(local, port);
        CHECK(other >= 0 && bind(other, (sockaddr*) &src, sizeof src) == 0);
        CHECK(connect(other, (sockaddr*) &dst, sizeof dst) == 0);
        CHECK(front.connect(local, port, 1000, err));
        CHECK(exchange(front, part) == 0);
        char c;
        CHECK(recv(other, &c, 1, 0) == 0);
        close(other);
    }

    for (auto key : {"MAYA_POOL_BIND", "MAYA_POOL_PEER"}) {
        setenv("MAYA_POOL_BIND", local, 1);
        setenv("MAYA_POOL_PEER", peer, 1);
        unsetenv(key);
        Conn invalid;
        CHECK(!invalid.listen(0, err));
        for (auto value : {"", "localhost", "::1", "127.0.0.1:42", "0.0.0.0", "255.255.255.255"}) {
            setenv(key, value, 1);
            CHECK(!invalid.listen(0, err));
        }
    }
    // A missing USB4 stream device fails cleanly (no fd left open, an error message).
    {
        Conn missing;
        CHECK(!missing.connect_device("/dev/tbstream-does-not-exist", err));
        CHECK(!err.empty() && !missing.ok());
    }
    return 0;
}
