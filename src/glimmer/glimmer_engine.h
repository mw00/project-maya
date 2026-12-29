/* SPDX-License-Identifier: MIT */
#ifndef MAYA_GLIMMER_ENGINE_H
#define MAYA_GLIMMER_ENGINE_H

/* High-level C engine facade for maya-glimmer (wraps core/mg_* + DFlash-2 + KV pool + ledger). */

#include "glimmer_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GlEngine GlEngine;
typedef struct GlSeq GlSeq;

GlEngine *gl_engine_create(const GlEngineConfig *cfg, char err[GL_ERR_CAP]);
void gl_engine_destroy(GlEngine *e);

void gl_engine_stats(const GlEngine *e, GlEngineStats *out);
uint64_t gl_engine_identity(const GlEngine *e);
bool gl_engine_kv_full(const GlEngine *e);

GlSeq *gl_seq_create(GlEngine *e, char err[GL_ERR_CAP]);
void gl_seq_destroy(GlSeq *s);
bool gl_seq_reset(GlSeq *s, char err[GL_ERR_CAP]);
int32_t gl_seq_position(const GlSeq *s);
uint32_t gl_seq_pages(const GlSeq *s);
uint32_t gl_seq_reach(const GlSeq *s);
bool gl_seq_prompt(GlSeq *s, uint32_t end);
bool gl_seq_rollback(GlSeq *s, uint32_t n_toks);

/* Full sequence KV + SWA ring state serialization into/from caller-owned RAM buffers (for prefix cache). */
uint64_t gl_seq_state_bytes(const GlSeq *s);
bool gl_seq_save_mem(const GlSeq *s, void *dst, uint64_t bytes, char err[GL_ERR_CAP]);
bool gl_seq_load_mem(GlSeq *s, const void *src, uint64_t bytes, char err[GL_ERR_CAP]);

/* Unified multi-run batched step (prefill, decode, or drafted verify). */
bool gl_engine_step_runs(GlEngine *e, GlSeq *const *seqs, const uint32_t *lens, uint32_t n_runs, const int32_t *toks,
                         char err[GL_ERR_CAP]);
bool gl_engine_prefill(GlEngine *e, GlSeq *s, const int32_t *toks, uint32_t n, char err[GL_ERR_CAP]);
bool gl_engine_batch(GlEngine *e, GlSeq **seqs, const int32_t *toks, uint32_t n, char err[GL_ERR_CAP]);

float gl_draw_uniform(uint64_t seed, uint64_t pos_key);
bool gl_engine_greedy(GlEngine *e, uint32_t row0, uint32_t n_rows, int32_t *out, char err[GL_ERR_CAP]);
bool gl_engine_sample_batch(GlEngine *e, uint32_t row0, uint32_t n_rows, const GlSampling *samp, uint64_t pos_base,
                            int32_t *out, char err[GL_ERR_CAP]);
bool gl_engine_logits(GlEngine *e, uint32_t row, float *out_vocab, char err[GL_ERR_CAP]);

bool gl_seq_draft_ready(const GlSeq *s);
bool gl_engine_draft_seed(GlEngine *e, GlSeq *s, int32_t from, int32_t to, char err[GL_ERR_CAP]);
bool gl_engine_draft_seed_all(GlEngine *e, GlSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                              char err[GL_ERR_CAP]);
bool gl_engine_draft_all(GlEngine *e, GlSeq *const *seqs, const int32_t *toks, uint32_t n, uint32_t max_draft,
                         float conf_min, float cum_min, int32_t (*dr)[GL_MAX_BLOCK], float (*cf)[GL_MAX_BLOCK],
                         int *cnt_out, char err[GL_ERR_CAP]);

#ifdef __cplusplus
}
#endif

#endif
