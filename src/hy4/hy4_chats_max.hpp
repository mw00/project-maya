// src/hy4/hy4_chats_max.hpp - how many chats Hy4-Flash can run at once (--chats, --parallel).  Two windows are in flight, one
// on each GPU, and each chat looks its Engram rows up into a set of its own: there are two sets (HY4_PP's), so with a third
// chat two of them would write over each other's rows and answer with wrong tokens
#pragma once

#include <cstdlib>
#include <string>

namespace hy4 {

inline constexpr int kChatsMax = 2;

// the set a chat's Engram rows are in
constexpr int chat_set(int chat) { return chat % kChatsMax; }

// why so many chats cannot start here ("": they can)
inline std::string chats_refused(int chats) {
    if (chats <= kChatsMax) return "";
    return std::to_string(chats) + " chats at once (--chats, --parallel): Hy4-Flash runs " + std::to_string(kChatsMax) + " at most";
}

// HY4_CHATS_BREAK (a fault put in on purpose: ChatFault) and HY4_CHATS_HASH are for tests: `asked` is --chats-test or
// --chats-fault on the command line, and without it what the environment says (value: null, not set) counts for nothing
inline int chats_test_env(bool asked, const char* value) { return asked && value ? std::atoi(value) : 0; }

// what a start with --chats-fault says, on stderr and in the server's log, whether a fault is set or not
inline std::string chats_fault_line(int fault) {
    return "TEST START (--chats-fault): " + (fault ? "HY4_CHATS_BREAK=" + std::to_string(fault) + " puts a fault in on purpose, ANSWERS CAN BE WRONG"
                                                   : std::string("HY4_CHATS_BREAK can put faults in, none is set")) + ". Not for use";
}

}  // namespace hy4
