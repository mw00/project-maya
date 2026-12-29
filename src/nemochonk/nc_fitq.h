// Project Maya - nemochonk
// FITQ is not part of this engine: the GGUF reader only needs the path check to decline.
#pragma once
#include <string>
namespace nc {
inline bool fitq_resolve_path(const std::string &, std::string &, std::string &) { return false; }
}  // namespace nc
