// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>

// One wave per diagonal of the request x device grid. Downstream first so every
// peer copy reads the previous residual before the producer starts its next step.
// Head downloads may block the host, so submit the rest of the wave first.
template <class Stage, class Read>
void q4_decode_pipeline(int count, int devices, Stage stage, Read read) {
    for (int wave = 0; wave < count + devices - 1; ++wave) {
        for (int d = std::min(wave, devices - 1); d >= 0 && wave - d < count; --d) {
            stage(wave - d, d);
        }
        if (wave >= devices - 1) {
            read(wave - (devices - 1));
        }
    }
}
