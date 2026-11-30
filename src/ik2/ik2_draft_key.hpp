// maya-ik2's --drafting auto: the key of a remembered choice (data/ik2-drafting.txt, a line a key).  The key names
// the engine build that measured it - the release and the commit - beside the PC's setup (the GPU, its driver, the
// model and drafter files, the context and the cache): a choice measured by another build is not this build's (a
// drafter path made faster since would stay switched off), so it is not read and this build measures once.  The
// other builds' lines stay as they are: each build finds its own again (--bench --compare, a step back to an older
// release).  No GPU in here: tests/ik2_tier_test.cpp.
#pragma once

#include <string>

namespace ik2::dkey {

// the build's name in a key: no '|' (the key's separator), no tab (the line's), no line end
inline std::string clean(const std::string& s) {
    std::string o;
    for (char c : s) o += (c == '|' || c == '\t' || c == '\n' || c == '\r') ? '_' : c;
    return o.empty() ? std::string("?") : o;
}

// "ik2 drafting v2|build <release> <commit>|<setup>"
inline std::string make(const std::string& release, const std::string& build, const std::string& setup) {
    return "ik2 drafting v2|build " + clean(release) + " " + clean(build) + "|" + setup;
}

// the line is `key`'s own (this build, this setup): the one a start reads and a new measurement replaces - the whole
// key, then the tab (v1.1.86's "ik2 drafting v1|<setup>" lines, with no build, are no build's own)
inline bool own(const std::string& line, const std::string& key) {
    return line.size() > key.size() && line[key.size()] == '\t' && line.compare(0, key.size(), key) == 0;
}

}  // namespace ik2::dkey
