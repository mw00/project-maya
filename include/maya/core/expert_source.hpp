// include/maya/core/expert_source.hpp - the interface RemoteExperts::open reads expert blobs through.
#pragma once

#include <cstdint>

namespace maya::core {

class ExpertSource {
public:
    virtual ~ExpertSource() = default;

    /// The expert-layout blob for `(layer, expert)`, or nullptr if it cannot be produced.
    virtual const uint8_t* blob(int64_t layer, int64_t expert) = 0;
};

}  // namespace maya::core
