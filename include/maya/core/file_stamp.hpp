// include/maya/core/file_stamp.hpp - re-stamping a file's modification time through the data path.
//
// Some cluster filesystems (GPFS among them) silently drop a utimensat mtime set while the file's
// current mtime is still fresh: fs::last_write_time(p, now, ec) reports success, the error code
// stays 0, and the file's time does not move.  Observed on a GPFS client (kernel 5.15): a set
// within roughly a second of the file's last change is dropped - at times deterministically, at
// times not - while a set on a file that has been quiet for a second or longer always lands, and
// a set to a clearly different time (years away) always lands.  A recency mark persisted as the
// mtime therefore freezes at the file's write time exactly in the case it exists for - the file
// being used again soon after it was written.
//
// Rewriting the file's last 8 bytes unchanged re-stamps the mtime on every filesystem, data-path
// writes always take, and an interrupted write of the bytes that are already there cannot damage
// the file.  (Every caller stamps a slot's .meta, which is at least a few dozen bytes.)
#pragma once
#include <filesystem>
#include <fstream>
#include <string>

namespace maya::core {

inline bool restamp_mtime(const std::string& path) {
    std::fstream f(std::filesystem::path(path), std::ios::binary | std::ios::in | std::ios::out);
    char tail[8];
    f.seekg(-8, std::ios::end);
    if (!f.read(tail, 8)) return false;   // missing, unreadable or shorter than 8 bytes
    f.seekp(-8, std::ios::end);
    f.write(tail, 8);
    f.flush();                            // (the buffer flushes at the close: judge after it)
    return bool(f);
}

}   // namespace maya::core
