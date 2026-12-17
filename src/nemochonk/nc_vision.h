// Project Maya - nemochonk
// Text-only engine: the protocol loop keeps the GENI branches compiled but refuses pictures.
#pragma once
#include "nc_mmproj.h"
#include <cstdint>
#include <string>
#include <vector>
namespace nc {
struct rgb_image {
    int32_t              width  = 0;
    int32_t              height = 0;
    std::vector<uint8_t> rgb;
};
struct mmi1_picture {
    int64_t   start = 0;
    rgb_image image;
};
inline std::vector<mmi1_picture> vision_read_mmi1(const std::string &) { return {}; }
inline void vision_text_positions(int32_t, int32_t, int32_t, int32_t * pos4) {
    for (int i = 0; i < 4; ++i) { pos4[i] = 0; }
}
inline int32_t vision_text_advance(int32_t, int32_t) { return 0; }
struct vision_options {
    int n_threads = 1;
};
struct vision_output {
    std::vector<float>   embd;
    std::vector<int32_t> pos;
    int                  n_embd = 0;
    int                  n_pos  = 0;
    int64_t              n_rows() const { return (int64_t) pos.size() / 4; }
};
class vision_tower {
  public:
    vision_tower(const mmproj &, const vision_options &) {}
    rgb_image     prepare(const rgb_image & p) { return p; }
    vision_output encode(const rgb_image &, int32_t = 0) { return {}; }
};
}  // namespace nc
