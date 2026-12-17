// src/hy4/hy4_chats_max.hpp - how many chats Hy4-Flash can run at once (--chats, --parallel).  Two windows are in flight, one
// on each GPU, and each chat looks its Engram rows up into a set of its own: there are two sets (HY4_PP's), so with a third
// chat two of them would write over each other's rows and answer with wrong tokens
#pragma once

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

}  // namespace hy4
