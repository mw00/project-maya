/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_GPU_STATE_PARTS_H
#define GLIMMER_GPU_STATE_PARTS_H

/* a sequence's saved state as a family lays it (glimmer/model/state_io.h's pieces): its header, then its parts - device
   ranges, in the family's order - then a 64-bit sum (StatePartsHash) of every byte before it. a family keeps its
   header and its parts' list; the moving and the sum are here (q4x's, q35's) */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ledger.h"
#include "fnv.h"
#include "state_io.h"

/* the sum: 4 lanes, each a 64-bit word a round (xxh64's: add the word times P2, rotate, times P1 - the rotate brings
   a word's top bits down, so a change in any bit reaches every bit after a few rounds; a plain (h ^ w) * prime only
   carries upward, bit 63 then one XOR of every word's bit 63), the lanes merged with the tail bytes' FNV-1a, then
   murmur3's fmix64. not a cryptographic sum: damage found, not tampering */
#define STATE_PARTS_HASH_P1 0x9e3779b185ebca87ull /* xxh64's PRIME64_1 */
#define STATE_PARTS_HASH_P2 0xc2b2ae3d27d4eb4full /* xxh64's PRIME64_2 */
#define STATE_PARTS_HASH_ROUND_ROT 31u            /* xxh64's round rotate */
#define STATE_PARTS_HASH_FMIX1 0xff51afd7ed558ccdull
#define STATE_PARTS_HASH_FMIX2 0xc4ceb9fe1a85ec53ull
#define STATE_PARTS_HASH_FMIX_SHIFT 33u
#define STATE_PARTS_HASH_LANES 4u /* the block's words, written out below: each its own lane, so the rounds overlap */
#define STATE_PARTS_HASH_BLOCK (STATE_PARTS_HASH_LANES * 8u)

/* a streamed sum: the same however the bytes are cut (the save's and load's STATE_CHUNK pieces) */
typedef struct StatePartsHash
{
  uint64_t h[STATE_PARTS_HASH_LANES];
  uint8_t tail[STATE_PARTS_HASH_BLOCK];
  uint32_t tail_n;
} StatePartsHash;

static inline uint64_t state_parts_rotl(uint64_t x, unsigned r) { return (x << r) | (x >> (64u - r)); }

static inline uint64_t state_parts_round(uint64_t acc, uint64_t w)
{
  return state_parts_rotl(acc + w * STATE_PARTS_HASH_P2, STATE_PARTS_HASH_ROUND_ROT) * STATE_PARTS_HASH_P1;
}

static inline void state_parts_hash_init(StatePartsHash *s)
{
  for (unsigned i = 0; i < STATE_PARTS_HASH_LANES; i++)
    s->h[i] = FNV_SEED + i * STATE_PARTS_HASH_P1; /* each lane its own start: equal lanes' words not interchangeable */
  s->tail_n = 0;
}

static inline void state_parts_hash_block(StatePartsHash *s, const uint8_t *p)
{
  uint64_t w0, w1, w2, w3;
  memcpy(&w0, p, 8), memcpy(&w1, p + 8, 8), memcpy(&w2, p + 16, 8), memcpy(&w3, p + 24, 8);
  s->h[0] = state_parts_round(s->h[0], w0);
  s->h[1] = state_parts_round(s->h[1], w1);
  s->h[2] = state_parts_round(s->h[2], w2);
  s->h[3] = state_parts_round(s->h[3], w3);
}

static inline void state_parts_hash_update(StatePartsHash *s, const void *buf, uint64_t n)
{
  if (!n)
    return;
  const uint8_t *b = (const uint8_t *)buf;
  if (s->tail_n > 0)
  {
    const uint32_t need = STATE_PARTS_HASH_BLOCK - s->tail_n;
    const uint32_t take = n < need ? (uint32_t)n : need;
    memcpy(s->tail + s->tail_n, b, take);
    s->tail_n += take, b += take, n -= take;
    if (s->tail_n == STATE_PARTS_HASH_BLOCK)
      state_parts_hash_block(s, s->tail), s->tail_n = 0;
  }
  uint64_t h0 = s->h[0], h1 = s->h[1], h2 = s->h[2], h3 = s->h[3]; /* in registers: b's bytes may alias s */
  for (; n >= STATE_PARTS_HASH_BLOCK; b += STATE_PARTS_HASH_BLOCK, n -= STATE_PARTS_HASH_BLOCK)
  {
    uint64_t w0, w1, w2, w3;
    memcpy(&w0, b, 8), memcpy(&w1, b + 8, 8), memcpy(&w2, b + 16, 8), memcpy(&w3, b + 24, 8);
    h0 = state_parts_round(h0, w0), h1 = state_parts_round(h1, w1);
    h2 = state_parts_round(h2, w2), h3 = state_parts_round(h3, w3);
  }
  s->h[0] = h0, s->h[1] = h1, s->h[2] = h2, s->h[3] = h3;
  if (n > 0)
    memcpy(s->tail, b, (size_t)n), s->tail_n = (uint32_t)n;
}

static inline uint64_t state_parts_hash_final(const StatePartsHash *s)
{
  uint64_t h = 0;
  for (unsigned i = 0; i < STATE_PARTS_HASH_LANES; i++)
    h = state_parts_round(h, s->h[i]);
  h = fnv(s->tail, s->tail_n, h);
  h = (h ^ (h >> STATE_PARTS_HASH_FMIX_SHIFT)) * STATE_PARTS_HASH_FMIX1;
  h = (h ^ (h >> STATE_PARTS_HASH_FMIX_SHIFT)) * STATE_PARTS_HASH_FMIX2;
  return h ^ (h >> STATE_PARTS_HASH_FMIX_SHIFT);
}

static inline uint64_t state_parts_hash(const void *buf, uint64_t n)
{
  StatePartsHash s;
  state_parts_hash_init(&s);
  state_parts_hash_update(&s, buf, n);
  return state_parts_hash_final(&s);
}

typedef struct StatePart
{
  void *dev;
  uint64_t bytes;
  /* optional paged mode (pages != NULL): dev is a physical pool slab [total_pages][page_bytes];
     bytes are streamed sequentially across logical pages 0 .. ceil(bytes / page_bytes) - 1 via pages[pg] */
  const int32_t *pages;
  uint64_t page_bytes;
  int device_id; /* GPU owning dev (-1: caller's active device) */
} StatePart;

static inline StatePart state_part_dev(void *dev, uint64_t bytes, int device_id)
{
  return (StatePart){.dev = dev, .bytes = bytes, .pages = NULL, .page_bytes = 0, .device_id = device_id};
}

static inline StatePart state_part(void *dev, uint64_t bytes) { return state_part_dev(dev, bytes, -1); }

static inline StatePart state_part_paged_dev(void *dev, uint64_t bytes, const int32_t *pages, uint64_t page_bytes,
                                             int device_id)
{
  return (StatePart){.dev = dev, .bytes = bytes, .pages = pages, .page_bytes = page_bytes, .device_id = device_id};
}

static inline StatePart state_part_paged(void *dev, uint64_t bytes, const int32_t *pages, uint64_t page_bytes)
{
  return state_part_paged_dev(dev, bytes, pages, page_bytes, -1);
}

/* the string's bytes: the header, the parts, the sum */
uint64_t state_parts_bytes(uint64_t head_bytes, const StatePart *p, int n);
/* the header, the parts (each through a STATE_CHUNK host bounce, pinned on ledger - NULL counts nothing - else
   pageable), the sum, to the sink: NULL, or which step failed. drains stream first so pending writes to the parts are
   visible */
const char *state_parts_save(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSink sink,
                             void *ctx, void *stream, GlLedger *ledger);
/* the parts and the sum from the source, after the caller read and checked its header (head: those bytes, the sum's
   start): NULL, or which step failed - a source or copy, or the sum not the bytes' (the parts then part written: the
   caller empties the sequence). drains stream first so the state is not still being read */
const char *state_parts_load(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSource src,
                             void *ctx, void *stream, GlLedger *ledger);
/* a mark: the parts copied whole into (out) or from (in) a host buffer, in order (a part of no bytes skipped) - NULL,
   or the failed copy. its header and any sum the caller's */
const char *state_parts_to_host(const StatePart *p, int n, uint8_t *out);
const char *state_parts_from_host(const StatePart *p, int n, const uint8_t *in);
/* whole-mark save/load into/from a host buffer: drains stream, copies header + parts + trailing StatePartsHash sum
   (save), or verifies trailing sum + drains stream + copies parts into device (load). NULL, or which step failed: a
   load refused for its size, its sum or its parts' pages wrote nothing; one that names "a GPU copy" may have part
   written the parts (the caller then empties the sequence) */
const char *state_parts_mark_save(const void *head, uint64_t head_bytes, const StatePart *p, int n, void *out,
                                  uint64_t bytes, void *stream);
const char *state_parts_mark_load(const void *head, uint64_t head_bytes, const StatePart *p, int n, const void *in,
                                  uint64_t bytes, void *stream);
/* like state_parts_mark_load, reporting via *wrote_device whether any GPU memory write began before a failure */
const char *state_parts_mark_load_ex(const void *head, uint64_t head_bytes, const StatePart *p, int n, const void *in,
                                     uint64_t bytes, void *stream, bool *wrote_device);

/* a loaded header's checks, every family's - each a rule and its words one place. each NULL, or why: the format and
   model (magic, version, identity); a position within the context; a history's tokens within the vocabulary (the first
   n of t). run before anything is sized from the header */
const char *state_head_check(uint64_t magic, uint64_t want_magic, uint32_t version, uint32_t want_version,
                             uint64_t identity, uint64_t want_identity);
const char *state_pos_check(int64_t pos, uint32_t max_ctx);
const char *state_tokens_check(const int32_t *t, int64_t n, uint32_t vocab);

#endif
