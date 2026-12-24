// src/ds4/ds4_part_net.cpp - the pool's TCP link (ds4_part_net.hpp)
#include "ds4_part_net.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
using sock_t = SOCKET;
#define PART_BAD INVALID_SOCKET
static int part_errno() { return WSAGetLastError(); }
static void part_close(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
using sock_t = int;
#define PART_BAD (-1)
static int part_errno() { return errno; }
static void part_close(sock_t s) { ::close(s); }
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace maya::ds4::part {

namespace {
bool net_init() {
#if defined(_WIN32)
    static const bool ok = [] {
        WSADATA w;
        return WSAStartup(MAKEWORD(2, 2), &w) == 0;
    }();
    return ok;
#else
    return true;
#endif
}
void tune(sock_t s) {
    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*) &one, sizeof one);
    int buf = 8 << 20;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char*) &buf, sizeof buf);
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char*) &buf, sizeof buf);
    setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, (const char*) &one, sizeof one);
}
bool specific_ipv4(const char* text, in_addr& addr) {
    // On Linux binding the limited broadcast address also listens on every interface.
    return text && inet_pton(AF_INET, text, &addr) == 1 && addr.s_addr != htonl(INADDR_ANY) &&
           addr.s_addr != htonl(INADDR_BROADCAST);
}
std::string addr_str(const sockaddr_in& a) {
    char b[64];
    const unsigned char* q = (const unsigned char*) &a.sin_addr;
    std::snprintf(b, sizeof b, "%u.%u.%u.%u:%u", q[0], q[1], q[2], q[3], (unsigned) ntohs(a.sin_port));
    return b;
}
}  // namespace

Conn::~Conn() {
    close();
    if (lfd_ >= 0) part_close((sock_t) lfd_);
}

void Conn::close() {
    if (fd_ >= 0 && !stream_) {
#if defined(_WIN32)
        shutdown((sock_t) fd_, SD_BOTH);
#else
        shutdown((sock_t) fd_, SHUT_RDWR);
#endif
    }
    if (fd_ >= 0) part_close((sock_t) fd_);
    fd_ = -1;
    stream_ = false;
    timeout_ms_ = 0;
}

bool Conn::connect_device(const std::string& path, std::string& err) {
#if defined(_WIN32)
    (void) path;
    err = "USB4 streams (/dev/tbstreamN): Linux only";
    return false;
#else
    close();
    const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open USB4 stream " + path + " (" + std::strerror(errno) + ")";
        return false;
    }
    fd_ = (long long) fd;
    stream_ = true;
    peer_ = "usb4:" + path;
    return true;
#endif
}

bool Conn::wait_ready(short events, int& left_ms) {
#if defined(_WIN32)
    (void) events;
    (void) left_ms;
    return false;
#else
    if (left_ms <= 0) return false;
    pollfd p{};
    p.fd = (int) fd_;
    p.events = events;
    const int r = ::poll(&p, 1, left_ms);
    if (r > 0) return true;
    if (r == 0) {
        left_ms = 0;
        return false;
    }
    if (errno == EINTR) return true;
    left_ms = 0;
    return false;
#endif
}

bool Conn::connect(const std::string& host, int port, int timeout_ms, std::string& err) {
    if (!net_init()) {
        err = "network start-up failed";
        return false;
    }
    close();
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || res == nullptr) {
        err = "cannot resolve " + host;
        return false;
    }
    sock_t s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == PART_BAD) {
        freeaddrinfo(res);
        err = "socket() failed";
        return false;
    }
    tune(s);
    // non-blocking connect with a timeout
#if defined(_WIN32)
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
#else
    fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) | O_NONBLOCK);
#endif
    int rc = ::connect(s, res->ai_addr, (int) res->ai_addrlen);
    freeaddrinfo(res);
    if (rc != 0) {
        fd_set w;
        FD_ZERO(&w);
        FD_SET(s, &w);
        timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        rc = select((int) s + 1, nullptr, &w, nullptr, &tv);
        int soerr = 0;
        socklen_t sl = sizeof soerr;
        if (rc <= 0 || getsockopt(s, SOL_SOCKET, SO_ERROR, (char*) &soerr, &sl) != 0 || soerr != 0) {
            part_close(s);
            err = "cannot connect to " + host + ":" + std::to_string(port) + (rc == 0 ? " (timeout)" : "");
            return false;
        }
    }
#if defined(_WIN32)
    nb = 0;
    ioctlsocket(s, FIONBIO, &nb);
#else
    fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) & ~O_NONBLOCK);
#endif
    fd_ = (long long) s;
    peer_ = host + ":" + std::to_string(port);
    return true;
}

bool Conn::listen(int port, std::string& err) {
    if (!net_init()) {
        err = "network start-up failed";
        return false;
    }
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((unsigned short) port);
    const char* local = std::getenv("MAYA_POOL_BIND");
    const char* front = std::getenv("MAYA_POOL_PEER");
    in_addr allowed{};
    if ((local || front) && (!specific_ipv4(local, a.sin_addr) || !specific_ipv4(front, allowed))) {
        err = "set MAYA_POOL_BIND and MAYA_POOL_PEER together, each to a specific IPv4 address";
        return false;
    }
    sock_t s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == PART_BAD) {
        err = "socket() failed";
        return false;
    }
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char*) &one, sizeof one);
    if (bind(s, (sockaddr*) &a, sizeof a) != 0 || ::listen(s, 4) != 0) {
        part_close(s);
        err = "cannot listen on port " + std::to_string(port);
        return false;
    }
    lfd_ = (long long) s;
    allowed_peer_ = allowed.s_addr;
    return true;
}

bool Conn::accept(std::string& err) {
    close();
    for (;;) {
        sockaddr_in a{};
        socklen_t al = sizeof a;
        sock_t s = ::accept((sock_t) lfd_, (sockaddr*) &a, &al);
        if (s == PART_BAD) {
            err = "accept() failed";
            return false;
        }
        // Only a front returned to part_serve starts a new conversation.
        if (allowed_peer_ && a.sin_addr.s_addr != allowed_peer_) {
            part_close(s);
            continue;
        }
        tune(s);
        fd_ = (long long) s;
        peer_ = addr_str(a);
        return true;
    }
}

void Conn::set_timeout(int ms) {
    timeout_ms_ = std::max(0, ms);
    if (fd_ < 0 || stream_) return;
#if defined(_WIN32)
    DWORD t = (DWORD) ms;
    setsockopt((sock_t) fd_, SOL_SOCKET, SO_RCVTIMEO, (const char*) &t, sizeof t);
    setsockopt((sock_t) fd_, SOL_SOCKET, SO_SNDTIMEO, (const char*) &t, sizeof t);
#else
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    setsockopt((sock_t) fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt((sock_t) fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

bool Conn::send_all(const void* p, size_t n) {
    const char* c = (const char*) p;
#if !defined(_WIN32)
    const auto deadline = timeout_ms_ > 0
                               ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_)
                               : std::chrono::steady_clock::time_point{};
#endif
    while (n > 0) {
        const int k = (int) std::min<size_t>(n, stream_ ? (size_t) 16384 : (size_t) 1 << 24);
#if !defined(_WIN32)
        if (stream_ && timeout_ms_ > 0) {
            int left = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
                           deadline - std::chrono::steady_clock::now()).count();
            if (!wait_ready(POLLOUT, left) && left <= 0) {
                err_ = "send timed out";
                close();
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                err_ = "send timed out";
                close();
                return false;
            }
        }
#endif
#if defined(_WIN32)
        const int r = (int) ::send((sock_t) fd_, c, k, 0);
#else
        const long long r = stream_ ? (long long) ::write((sock_t) fd_, c, (size_t) k)
                                    :
#if defined(MSG_NOSIGNAL)
                                      (long long) ::send((sock_t) fd_, c, k, MSG_NOSIGNAL)
#else
                                      (long long) ::send((sock_t) fd_, c, k, 0)
#endif
            ;
        if (r < 0 && errno == EINTR) continue;
#endif
        if (r <= 0) {
            err_ = "send failed (" + std::to_string(part_errno()) + ")";
            close();
            return false;
        }
        c += r;
        n -= (size_t) r;
    }
    return true;
}

bool Conn::recv_all(void* p, size_t n) {
    char* c = (char*) p;
#if !defined(_WIN32)
    const auto deadline = timeout_ms_ > 0
                               ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_)
                               : std::chrono::steady_clock::time_point{};
#endif
    while (n > 0) {
        const int k = (int) std::min<size_t>(n, stream_ ? (size_t) 1 << 20 : (size_t) 1 << 24);
#if !defined(_WIN32)
        if (stream_ && timeout_ms_ > 0) {
            int left = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
                           deadline - std::chrono::steady_clock::now()).count();
            if (!wait_ready(POLLIN, left) && left <= 0) {
                err_ = "receive timed out";
                close();
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                err_ = "receive timed out";
                close();
                return false;
            }
        }
#endif
#if defined(_WIN32)
        const int r = (int) ::recv((sock_t) fd_, c, k, 0);
#else
        const long long r = stream_ ? (long long) ::read((sock_t) fd_, c, (size_t) k)
                                    : (long long) ::recv((sock_t) fd_, c, k, 0);
        if (r < 0 && errno == EINTR) continue;
#endif
        if (r <= 0) {
            err_ = r == 0 ? "the link closed" : "receive failed or timed out (" + std::to_string(part_errno()) + ")";
            close();
            return false;
        }
        c += r;
        n -= (size_t) r;
    }
    return true;
}

bool Conn::send_frame(uint32_t op, const void* a, size_t na, const void* b, size_t nb, const void* c, size_t nc) {
    if (fd_ < 0) {
        err_ = "no link";
        return false;
    }
    const uint64_t len = (uint64_t) na + nb + nc;
    // the header and a small first part in one send (no packet of its own for the header)
    std::vector<uint8_t> head(16 + (na <= 65536 ? na : 0));
    const uint32_t h[2] = {op, 0};
    std::memcpy(head.data(), h, 8);
    std::memcpy(head.data() + 8, &len, 8);
    if (na <= 65536 && na) std::memcpy(head.data() + 16, a, na);
    if (!send_all(head.data(), head.size())) return false;
    if (na > 65536 && !send_all(a, na)) return false;
    if (nb && !send_all(b, nb)) return false;
    if (nc && !send_all(c, nc)) return false;
    return true;
}

bool Conn::recv_frame(uint32_t& op, std::vector<uint8_t>& out) {
    if (fd_ < 0) {
        err_ = "no link";
        return false;
    }
    uint8_t h[16];
    if (!recv_all(h, 16)) return false;
    uint64_t len = 0;
    std::memcpy(&op, h, 4);
    std::memcpy(&len, h + 8, 8);
    if (len > ((uint64_t) 8 << 30)) {
        err_ = "a frame of " + std::to_string(len) + " bytes";
        close();
        return false;
    }
    out.resize((size_t) len);
    return len == 0 || recv_all(out.data(), (size_t) len);
}

// ---- Shm
#if defined(_WIN32)
bool Shm::create(size_t, std::string& err) {
    err = "shared memory between a front and a part: not on Windows yet";
    return false;
}
bool Shm::open(const std::string&, size_t, std::string& err) {
    err = "shared memory between a front and a part: not on Windows yet";
    return false;
}
void Shm::unlink() {}
void Shm::close() {}
#else
static bool shm_map(const std::string& name, size_t bytes, bool make, uint8_t*& p, std::string& err) {
    const int fd = ::shm_open(name.c_str(), make ? O_CREAT | O_EXCL | O_RDWR : O_RDWR, 0600);
    if (fd < 0) {
        err = "shm_open " + name + ": errno " + std::to_string(errno);
        return false;
    }
    if (make && ::ftruncate(fd, (off_t) bytes) != 0) {
        err = "shared memory of " + std::to_string(bytes >> 20) + " MiB: errno " + std::to_string(errno);
        ::close(fd);
        ::shm_unlink(name.c_str());
        return false;
    }
    void* v = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | (make ? MAP_POPULATE : 0), fd, 0);
    ::close(fd);
    if (v == MAP_FAILED) {
        err = "mapping the shared memory: errno " + std::to_string(errno);
        if (make) ::shm_unlink(name.c_str());
        return false;
    }
    p = (uint8_t*) v;
    return true;
}
bool Shm::create(size_t cap, std::string& err) {
    close();
    static std::atomic<unsigned> seq{0};
    cap = (cap + 4095) & ~(size_t) 4095;
    const std::string name = "/maya-mixed-" + std::to_string((long long) ::getpid()) + "-" + std::to_string(seq.fetch_add(1));
    if (!shm_map(name, kHdr + 2 * cap, true, p_, err)) return false;
    bytes_ = kHdr + 2 * cap;
    cap_ = cap;
    name_ = name;
    owner_ = true;
    std::memset(p_, 0, kHdr);
    return true;
}
bool Shm::open(const std::string& name, size_t cap, std::string& err) {
    close();
    if (name.empty() || name[0] != '/' || name.find('/', 1) != std::string::npos || (cap & 4095) != 0) {
        err = "a bad shared-memory name or size";
        return false;
    }
    if (!shm_map(name, kHdr + 2 * cap, false, p_, err)) return false;
    bytes_ = kHdr + 2 * cap;
    cap_ = cap;
    name_ = name;
    return true;
}
void Shm::unlink() {
    if (owner_ && !name_.empty()) ::shm_unlink(name_.c_str());
    owner_ = false;
}
void Shm::close() {
    unlink();
    if (p_ != nullptr) ::munmap(p_, bytes_);
    p_ = nullptr;
    bytes_ = cap_ = 0;
    name_.clear();
}
#endif
static std::atomic<uint32_t>* shm_word(uint8_t* p, int i) { return reinterpret_cast<std::atomic<uint32_t>*>(p + (size_t) i * 64); }
bool Shm::full(int i) const { return shm_word(p_, i)->load(std::memory_order_acquire) != 0; }
void Shm::set_full(int i, bool f) { shm_word(p_, i)->store(f ? 1u : 0u, std::memory_order_release); }

}  // namespace maya::ds4::part
