/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_GPU_UTIL_H
#define GLIMMER_GPU_UTIL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool gpu_alive(void);
void *gpu_event_create(void);
void gpu_event_destroy(void *ev);
bool gpu_event_wait(void *ev, bool spin);
bool gpu_stream_wait(void *ev, void *stream, bool spin);
bool gpu_stream_drain(void *stream);

#endif
