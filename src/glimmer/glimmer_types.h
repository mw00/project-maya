/* SPDX-License-Identifier: MIT */
#ifndef MAYA_GLIMMER_TYPES_H
#define MAYA_GLIMMER_TYPES_H

/* Public data shapes for maya-glimmer (engine options, stats, sampling, draft-width table). */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GL_ERR_CAP 512u
#define GL_MAX_BLOCK 16u
#define GL_MAX_LANES 64u
#define GL_MAX_EOS 8u
#define GL_DRAFT_WIDTHS_MAX 4u
#define GL_MAX_THINK_SEQ 16u
#define GL_MAX_THINK_STOPS 128u
#define GL_MAX_START_SEQS 256u
#define GL_MAX_START_LEN 32u
#define GL_MAX_LOGIT_BIAS 256u
#define GL_MAX_STOP_IDS 16u

typedef enum GlKvFormat
{
  GL_KV_AUTO = 0, /* Q4_1 global KV + F16 SWA ring (1M ctx in ~4.1 GiB) */
  GL_KV_Q4_1 = 1,
  GL_KV_Q8_0 = 2,
  GL_KV_F16 = 3,
} GlKvFormat;

typedef struct GlDraftWidths
{
  uint32_t n;
  struct
  {
    uint32_t rows;
    uint32_t us;
  } w[GL_DRAFT_WIDTHS_MAX];
  uint32_t step;
  uint32_t step_us;
  uint32_t base_us;
  uint32_t lane_us;
} GlDraftWidths;

typedef struct GlSampling
{
  float temperature;
  float top_p;
  uint32_t top_k;
  float min_p;
  uint64_t seed;
  float penalty_repeat;
  float penalty_freq;
  float penalty_present;
  int32_t penalty_last_n;
} GlSampling;

typedef struct GlBiasEntry
{
  int32_t id;
  float bias;
} GlBiasEntry;

typedef struct GlEngineConfig
{
  const char *model_path;
  const char *draft_path;
  uint32_t max_context;
  uint32_t prefill_chunk;
  uint32_t parallel;
  uint32_t kv_tokens;
  double kv_gb;
  double budget_gb;
  double reserve_gb;
  int device_id;
  GlKvFormat kv_format;
  bool int4;
  bool no_w4a8;
  bool no_graphs;
  bool draft_widths;
  uint32_t draft_max;
  float draft_cum;
} GlEngineConfig;

typedef struct GlEngineStats
{
  uint32_t vocab;
  uint32_t max_context;
  uint32_t round_tokens;
  uint32_t draft_block;
  uint32_t seed_window;
  uint32_t kv_pages;
  uint32_t kv_used;
  uint32_t kv_page_tokens;
  uint64_t weights_bytes;
  uint64_t drafter_bytes;
  uint64_t kv_bytes;
  uint64_t act_bytes;
  uint64_t vram_total;
  uint64_t vram_free;
  int32_t bos_id;
  int32_t eos_ids[GL_MAX_EOS];
  uint32_t n_eos;
  int device_id;
  char pci[32];
  char device_name[128];
  char kv_name[16];
  char backend[16];
  bool discrete;
  bool w4a8;
  bool int4;
  bool has_drafter;
  GlDraftWidths draft_widths;
} GlEngineStats;

#ifdef __cplusplus
}
#endif

#endif
