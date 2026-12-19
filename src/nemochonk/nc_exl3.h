#pragma once

#include "nc_threads.h"

#include <cstdint>
#include <memory>
#include <string>

namespace nc {

class gguf_model_file;
struct exl3_mat;

bool exl3_is_dir(const std::string & path);
std::unique_ptr<gguf_model_file> open_exl3(const std::string & path);

void exl3_decode_row(const exl3_mat & m, int64_t row, float * dst);
void exl3_matmul(const exl3_mat & m, const int32_t * perm, const float * x, int64_t xs, int64_t T,
                 float * y, int64_t ys, thread_pool & tp);

}  // namespace nc
