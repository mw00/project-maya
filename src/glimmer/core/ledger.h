/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_LEDGER_H
#define GLIMMER_LEDGER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "err.h"
#include "gl_rt_c.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GlLedger GlLedger;

GlLedger *ledger_create(uint64_t ram_kept, char err[GL_ERR_CAP]);
void ledger_cap(GlLedger *l, uint64_t budget_bytes);
void ledger_destroy(GlLedger *l);

bool ledger_is_discrete(const GlLedger *l);
uint64_t ledger_ram_kept(const GlLedger *l);
void ledger_read(GlLedger *l);
uint64_t ledger_left(const GlLedger *l);
uint64_t ledger_vram_left(const GlLedger *l);
uint64_t ledger_ram_left(const GlLedger *l);
uint64_t ledger_vram_taken(const GlLedger *l);
uint64_t ledger_ram_taken(const GlLedger *l);
uint64_t ledger_taken(const GlLedger *l);
const char *ledger_why(const GlLedger *l);
void ledger_clear_why(GlLedger *l);

bool ledger_malloc(GlLedger *l, void **p, size_t bytes);
bool ledger_host_malloc(GlLedger *l, void **p, size_t bytes, unsigned int flags);
void ledger_free(GlLedger *l, void *p);
void ledger_host_free(GlLedger *l, void *p);

#ifdef __cplusplus
}
#endif

#endif
