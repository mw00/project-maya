// include/strata/kernels/gdn_pairing.hpp - which q/k head serves value head `head` in a GatedDeltaNet layer.
//
// Default (tiled, llama.cpp / the Flash-Next GGUFs, whose converter reorders the value heads): `head % h_k`.
// -DSTRATA_GDN_PAIR_GROUPED (Qwen4: the HF checkpoint order, `repeat_interleave`): `head / (h_v / h_k)`.
// Without the define every kernel keeps the expression it always had (`head % h_k`), so the default device code is unchanged.
#pragma once

#if defined(STRATA_GDN_PAIR_GROUPED)
#define STRATA_GDN_QH(head, h_k, h_v) ((head) / ((h_v) / (h_k)))
#else
#define STRATA_GDN_QH(head, h_k, h_v) ((head) % (h_k))
#endif
