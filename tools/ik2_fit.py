"""tools/ik2_fit.py - Inkling-2-Mini on maya-ik2 : what fits on one card, for the setup
(maya.py) and the Models page (serve/models.py) alike.

maya-ik2 keeps every expert of Inkling-2-Mini in VRAM where they fit (the resident token path, docs/INKLING2.md 8);
where they do not - a card under 24 GB (NVIDIA from 8 GB, AMD from 12 GB), or a context past what one holds - it takes
the offload path: a tier of the most-used experts in VRAM, the others in pinned RAM, fetched by the GPU (or computed by
the CPU lane) as tokens pick them (docs/INKLING2.md 8; an AMD APU, whose memory is the RAM: every expert stays).  It measures that itself at
every start; worked out here: which context to write into the config, what share of the experts the card keeps, and
the PCs that cannot run it at all.  The engine's own figures (docs/INKLING2.md 8, an RTX 3090 measured) - 22.3 GiB at
a 262,144 context with an FP8 cache, of which the cache is 16 KiB a token (the 8 visits of the layers without a
window), so 18.3 GiB beside the cache, 14.7 GiB of it the experts.  Every figure scales with the card's own VRAM and
the PC's RAM: nothing here is one PC's constant but the model's sizes.  The drafter (draft_gib) takes room only where
the plan stays as it is without it, every expert in VRAM: the engine checks at its start."""
from __future__ import annotations

GIB = 1 << 30
BASE_GIB = 18.3                                     # the model's weights, the windowed layers' cache, the scratch
EXPERTS_GIB = 14.7                                  # the routed experts (UD-Q4_K_XL) - of BASE_GIB
OFF_ROOM_GIB = 1.2                                  # the offload path's room for prompts and its staging slots
HOST_GIB = 1.5                                      # the engine's RAM beside the experts (embedding rows, buffers)
OFF_HOST_GIB = 0.5                                  # the offload path's RAM beside the experts it pins (Jupiter, an 8
                                                    # GB card: 12.3 GiB anonymous with 12.1 of experts pinned)
OS_GIB = 1.5                                       # the system's and the server's RAM beside the engine ("tight" under)
KV_BYTES = {"fp8": 16384, "f16": 32768}             # the cache of a context token (IK2_KV)
MARGIN_GIB = 0.5                                    # the driver's and the desktop's share of the card
CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]   # the setup's choices, up to the trained 1,048,576 (the
                                                    # engine keeps every expert and the cache in VRAM up to 352,256
                                                    # with an FP8 cache on a 24 GB card; past it the offload path
                                                    # with the cache in VRAM, KV streaming only past that)
RECOMMEND_MAX = 262144                              # the largest context the setup recommends by itself
FULL_VISITS = 8                                     # the visits of the layers without a window: KV_BYTES / 8 each
SCRATCH_TOKEN_BYTES = 1152                          # the attention's scratch a context token past 262,144 (48 x 24 heads)
RING_OF_VISIT = 0.1                                 # the tokens' copy ring beside a full visit (V100: 2 x 2 slots of a
                                                    # twentieth of a visit's rows; more SMs, smaller slots)
STREAM_HOST_GIB = 4.0                              # the RAM the engine leaves the system beside the streamed rows
OFF_TIER_MIN_GIB = 0.5                              # an offload layout streams only where its cache leaves the tier less
                                                    # (the engine: else its cache in VRAM, as in v1.1.73)
DEFAULT_KV = "fp8"
MIN_VRAM_GB = 7.0                                   # the engine's own floor (check_hardware: 7 GiB - an "8 GB" card)
AMD_MIN_VRAM_GB = 11.0                              # AMD, a discrete card (check_hardware: 11 GiB - a "12 GB" card)
AMD_8GB_ARCHS = ("gfx1031", "gfx1200")              # Inkling 2 Mini on RX 6700 XT / RX 9060 XT: 8 GB floor (7 GiB), not validated yet
AMD_APU_MIN_GB = 22.0                               # an AMD APU: every expert in its memory (check_hardware: 22 GiB)
MIN_TOTAL_GB = 24.0                                 # RAM + VRAM that hold the model, as the refusal says it (no SSD
                                                    # tier): the floor itself is the RAM a card leaves (ram_gib)
MIN_CC = 70                                         # the engine's kernels: Volta on (V100: mma.m8n8k4; RTX 20, Ampere on)
AMD_ARCHS = ("gfx1030", "gfx1031", "gfx11", "gfx12")  # AMD: RDNA 2 (6700 XT / 6800 / 6900) and RDNA 3 / 3.5 / 4 (HIP)

# The two sizes of Inkling 2 on the one engine: every figure above is Inkling-2-Mini's ("mini", the default of every
# function here - its sums exactly as before); Inkling-2-Small's ("small") are its GGUF's own (peasantsmith/
# Inkling-2-Small-GGUF, IQ2_XXS-mix, read from its header: experts 133.78 GiB, the dense weights 5.43 GiB on the GPU,
# the embedding 0.49 GiB on the host) and its runs (Sun, every expert resident: 142.7 GiB allocated at a short context;
# the offload path holds ~3.4 GiB of RAM beside the experts it pins).  The cache a token is the same for both (8 full
# visits of 8 K/V heads of 128); the attention's scratch a token scales with the heads (24 / 48); the drafter is the
# model's own (Small: its MTP block, BF16, 3.19 GiB, and an FP16 copy of its Q6_K head, 1.73 GiB, for the fold).
SIZES = {
    "mini": {"name": "Inkling 2 Mini", "base": BASE_GIB, "experts": EXPERTS_GIB, "host": HOST_GIB,
             "off_host": OFF_HOST_GIB, "scratch": SCRATCH_TOKEN_BYTES, "min_vram": MIN_VRAM_GB,
             "amd_min_vram": AMD_MIN_VRAM_GB, "apu_min": AMD_APU_MIN_GB, "min_total": MIN_TOTAL_GB,
             "card_gb": 8, "amd_gb": 12, "apu_gb": 24, "peer_room": 0.3, "split_ram": False},
    "small": {"name": "Inkling 2 Small", "base": 142.0, "experts": 133.8, "host": 3.5, "off_host": 3.5,
              "scratch": 2304, "min_vram": 11.0, "amd_min_vram": 11.0, "apu_min": 143.0, "min_total": 150.0,
              "card_gb": 12, "amd_gb": 12, "apu_gb": 150, "peer_room": 1.5, "split_ram": True},
    # (Inkling-2-Mini as an EXL3 pack - tools/ik2/pack_exl3.py, 4.0 bpw experts: 11.4 GiB of them where the GGUF's are
    #  14.7; everything else as the GGUF's figures)
    "mini-exl3": {"name": "Inkling 2 Mini", "base": BASE_GIB - EXPERTS_GIB + 11.4, "experts": 11.4, "host": HOST_GIB,
                  "off_host": OFF_HOST_GIB, "scratch": SCRATCH_TOKEN_BYTES, "min_vram": MIN_VRAM_GB,
                  "amd_min_vram": AMD_MIN_VRAM_GB, "apu_min": AMD_APU_MIN_GB, "min_total": MIN_TOTAL_GB - 3.3,
                  "card_gb": 8, "amd_gb": 12, "apu_gb": 24, "peer_room": 0.3, "split_ram": False},
    # (Inkling-2-Small's IQ1_S-mix, 129.7 GB: its experts in fewer bits, 18.9 GiB less - the files' sizes; the dense
    #  weights, embedding, cache, scratch and drafter as the IQ2_XXS-mix's)
    "small-iq1s": {"name": "Inkling 2 Small", "base": 123.1, "experts": 114.9, "host": 3.5, "off_host": 3.5,
                   "scratch": 2304, "min_vram": 11.0, "amd_min_vram": 11.0, "apu_min": 124.1, "min_total": 130.0,
                   "card_gb": 12, "amd_gb": 12, "apu_gb": 130, "peer_room": 1.5,
                   "split_ram": True},
}
# The split (two cards or more, Linux): "peer_room" - each card after the first keeps that beside its experts (Mini:
# TWO_ROOM_GIB; Small: its prompts' scratch and its share of the misses' staging too); "split_ram" - the RAM holds only
# the experts no card holds (Small, a model without looped layers: maya-ik2's split_unpin_plan copies the other cards'
# experts to them from the files where the RAM does not hold them all; Mini's prompts read them from RAM: pinned too).
MODELS = tuple(SIZES)


def size(model: str | None = None) -> dict:
    """The figures of one size of Inkling 2 ("mini" - the default - or "small")."""
    return SIZES.get(str(model or "mini").lower(), SIZES["mini"])


def _named(line, model):
    """A line of Inkling-2-Mini's with the size's own name."""
    return line.replace(SIZES["mini"]["name"], size(model)["name"]) if line and model and model != "mini" else line


def need_gib(ctx: int, kv: str = DEFAULT_KV, model: str = "mini") -> float:
    """GiB of the card the engine takes at this context with every expert in VRAM."""
    return size(model)["base"] + ctx * KV_BYTES.get(kv, KV_BYTES["f16"]) / GIB


def plan(vram_gb: float, ctx: int, kv: str = DEFAULT_KV, apu: bool = False, model: str = "mini") -> dict:
    """What this card holds at `ctx`: {"resident": every expert in VRAM, "need_gib", "layout": "resident" or
    "offload", "tier_gib": the experts' GiB the card keeps, "ram_gib": the engine's RAM (the offload path pins the
    experts the card does not keep; KV streaming pins the cache's rows it keeps in RAM), "kv_streamed": the cache of
    some full-attention visits in RAM, "kv_ram_gib": those rows' GiB}.  Where the model and the cache do not fit
    together the experts leave the card first (a token reads the whole cache, but only ~8 experts a layer): the
    offload path with the cache in VRAM; maya-ik2 --kv-streaming auto streams the cache only where it alone does not
    fit beside the dense weights and a tier of OFF_TIER_MIN_GIB.  An AMD APU (apu: its memory is the RAM - no offload
    path there): every expert stays, the cache streams.  NVIDIA and AMD cards alike otherwise.  A card whose VRAM is not known (0): resident - the engine measures at its start."""
    Z = size(model)
    if not vram_gb:
        return {"resident": True, "need_gib": None, "layout": "resident", "tier_gib": Z["experts"], "ram_gib": Z["host"],
                "kv_streamed": False, "kv_ram_gib": 0.0}
    room = float(vram_gb) - MARGIN_GIB
    need = need_gib(ctx, kv, model)
    if room >= need:
        return {"resident": True, "need_gib": need, "layout": "resident", "tier_gib": Z["experts"], "ram_gib": Z["host"],
                "kv_streamed": False, "kv_ram_gib": 0.0}
    kv_gib = ctx * KV_BYTES.get(kv, KV_BYTES["f16"]) / GIB
    vis = kv_gib / FULL_VISITS
    base = Z["base"] + max(0, ctx - 262144) * Z["scratch"] / GIB   # (beside the full visits' cache)
    # (an AMD APU) KV streaming with every expert in memory: as many full visits in VRAM as fit beside the tokens' ring, one
    # of them (the swing visit) the prompts' staging pair - its rows in RAM too
    ring = vis * RING_OF_VISIT
    n_res = min(FULL_VISITS, int((room - base - ring) // vis)) if room >= base + ring + vis else -1
    if apu and n_res >= 1:
        kv_ram = round((FULL_VISITS - n_res + 1) * vis, 1)
        return {"resident": True, "need_gib": round(base + n_res * vis + ring, 1), "layout": "resident",
                "tier_gib": Z["experts"], "ram_gib": round(Z["host"] + kv_ram + STREAM_HOST_GIB, 1),
                "kv_streamed": True, "kv_ram_gib": kv_ram}
    # the offload path: its cache in VRAM where that leaves the tier OFF_TIER_MIN_GIB, else streamed
    dense = base - Z["experts"]
    tier = room - dense - kv_gib - OFF_ROOM_GIB
    kv_ram = 0.0
    if tier < OFF_TIER_MIN_GIB:
        n_res = max(1, min(FULL_VISITS, int((room - dense - OFF_ROOM_GIB - OFF_TIER_MIN_GIB - ring) // vis)))
        kv_ram = (FULL_VISITS - n_res + 1) * vis
        tier = room - dense - n_res * vis - ring - OFF_ROOM_GIB
    tier = round(max(0.0, min(Z["experts"], tier)), 1)
    return {"resident": False, "need_gib": need, "layout": "offload", "tier_gib": tier,
            "ram_gib": round(Z["experts"] - tier + Z["off_host"] + (kv_ram + STREAM_HOST_GIB if kv_ram else 0.0), 1),
            "kv_streamed": kv_ram > 0, "kv_ram_gib": round(kv_ram, 1)}


TWO_ROOM_GIB = 0.3                                  # the second card's room beside its experts (token buffers, slack)
MAX_GPUS = 8                                        # maya-ik2 --gpus N at most (its split: GPU 0 and 7 more)


def plan_two(vram0_gb: float, vram1_gb: float, ctx: int, kv: str = DEFAULT_KV, model: str = "mini") -> dict:
    """Two NVIDIA cards (maya-ik2 --gpus 2, the larger first): the first alone where it holds every expert (the
    resident path - faster there than the split: 2x V100 86.7 against ~74 tok/s), else the split - the first card on
    the offload path (the dense weights, the cache, every prompt, its tier), the second with the next experts, the
    rest in pinned RAM.  plan()'s keys plus "gpus" (1 or 2), "layout" "resident" / "split" (every expert on the two
    cards) / "split+ram", "gpu1_gib" (the second card's experts).  "ram_gib" as one card's offload path: the prompts
    stream every expert the first card does not hold, the second card's too."""
    p0 = plan(vram0_gb, ctx, kv, model=model)
    if p0["resident"]:
        return dict(p0, gpus=1, gpu1_gib=0.0)
    Z = size(model)
    ex = Z["experts"]
    g1 = round(max(0.0, min(ex - p0["tier_gib"], float(vram1_gb or 0) - MARGIN_GIB - Z["peer_room"])), 1)
    return dict(p0, gpus=2, gpu1_gib=g1, layout="split" if p0["tier_gib"] + g1 >= ex - 0.05 else "split+ram",
                **_split_ram(p0, g1, model))


def _split_ram(p0: dict, held: float, model: str) -> dict:
    """The split's RAM where the other cards' experts stay out of it (size()'s "split_ram": Small): one card's offload
    path's less what they hold; else nothing to change (Mini: one card's - its prompts read them from RAM)."""
    Z = size(model)
    return {"ram_gib": round(max(Z["off_host"], p0["ram_gib"] - held), 1)} if Z["split_ram"] else {}


def plan_gpus(vrams: list, ctx: int, kv: str = DEFAULT_KV, model: str = "mini") -> dict:
    """N NVIDIA cards (maya-ik2 --gpus N, the largest first): plan_two's rule carried on - the first card on the
    offload path, each next one in order with the experts the cards before it do not hold (its VRAM less MARGIN_GIB and
    TWO_ROOM_GIB), the rest pinned in RAM.  One or two cards: plan() / plan_two() exactly.  plan_two's keys plus
    "gpu_gib": the experts each card after the first holds."""
    vrams = [float(v or 0) for v in vrams] or [0.0]
    if len(vrams) == 1:
        return dict(plan(vrams[0], ctx, kv, model=model), gpus=1, gpu1_gib=0.0, gpu_gib=[])
    if len(vrams) == 2:
        p = plan_two(vrams[0], vrams[1], ctx, kv, model)
        return dict(p, gpu_gib=[p["gpu1_gib"]] if p["gpus"] == 2 else [])
    p0 = plan(vrams[0], ctx, kv, model=model)
    if p0["resident"]:
        return dict(p0, gpus=1, gpu1_gib=0.0, gpu_gib=[])
    ex = size(model)["experts"]
    left, held = ex - p0["tier_gib"], []
    for v in vrams[1:]:
        g = round(max(0.0, min(left, v - MARGIN_GIB - size(model)["peer_room"])), 1)
        held.append(g)
        left -= g
    return dict(p0, gpus=len(vrams), gpu1_gib=held[0], gpu_gib=held,
                layout="split" if p0["tier_gib"] + sum(held) >= ex - 0.05 else "split+ram",
                **_split_ram(p0, sum(held), model))


def max_gpus(backend: str = "cuda", windows: bool = False, model: str = "mini") -> int:
    """The most GPUs unsupported() lets this size run on here (its engine's own limit: MAX_GPUS on Linux NVIDIA)."""
    return next((n for n in range(8, 0, -1) if unsupported(backend, windows, n, [], model=model) is None), 1)


def verdict_gpus(vrams: list, ram_gb: float, ctx: int, kv: str = DEFAULT_KV, model: str = "mini") -> tuple:
    """verdict_two() for N cards (plan_gpus); one or two cards: verdict() / verdict_two() exactly."""
    vrams = [float(v or 0) for v in vrams] or [0.0]
    if len(vrams) <= 2:
        return verdict(vrams[0], ram_gb, ctx, kv, model=model) if len(vrams) == 1 else \
            verdict_two(vrams[0], vrams[1], ram_gb, ctx, kv, model)
    p = plan_gpus(vrams, ctx, kv, model)
    if p["gpus"] == 1:
        return verdict(vrams[0], ram_gb, ctx, kv, model=model)
    if ram_gb and ram_gb < p["ram_gib"]:
        return "does not fit", too_small_line(ram_gb, vrams[0], p["ram_gib"], model, vrams)
    ex, held = size(model)["experts"], p["tier_gib"] + sum(p["gpu_gib"])
    if p["layout"] == "split":
        word, line = "fast", f"every expert in VRAM across the {p['gpus']} cards"
    else:
        word, line = "runs", (f"about {held:.1f} of the experts' {ex:.1f} GB on the {p['gpus']} cards "
                              f"({100.0 * held / ex:.0f}%), the other {ex - held:.1f} GB pinned in RAM - slower than "
                              "with every expert in VRAM")
    if ram_gb and ram_gb < p["ram_gib"] + OS_GIB:
        return "tight", line + f"; it takes about {p['ram_gib']:.0f} GB of RAM, this PC has {ram_gb:.0f} GB"
    return word, line


def verdict_two(vram0_gb: float, vram1_gb: float, ram_gb: float, ctx: int, kv: str = DEFAULT_KV,
                model: str = "mini") -> tuple:
    """verdict() for two cards (plan_two): "fast" - every expert in VRAM (on the first alone, or across the two),
    "runs" / "tight" / "does not fit" as verdict() with the split's share."""
    p = plan_two(vram0_gb, vram1_gb, ctx, kv, model)
    if p["gpus"] == 1:
        return verdict(vram0_gb, ram_gb, ctx, kv, model=model)
    if ram_gb and ram_gb < p["ram_gib"]:
        return "does not fit", too_small_line(ram_gb, vram0_gb, p["ram_gib"], model, [vram0_gb, vram1_gb])
    EXPERTS_GIB = size(model)["experts"]
    held = p["tier_gib"] + p["gpu1_gib"]
    if p["layout"] == "split":
        line = (f"every expert in VRAM across the two cards (about {p['tier_gib']:.1f} GB on the first, "
                f"{p['gpu1_gib']:.1f} GB on the second" +
                ("" if size(model)["split_ram"] else "; the second's also pinned in RAM for prompts") + ")")
        word = "fast"
    else:
        line = (f"about {held:.1f} of the experts' {EXPERTS_GIB:.1f} GB on the two cards ({100.0 * held / EXPERTS_GIB:.0f}%"
                f"), the other {EXPERTS_GIB - held:.1f} GB pinned in RAM - slower than with every expert in VRAM")
        word = "runs"
    if ram_gb and ram_gb < p["ram_gib"] + OS_GIB:
        return "tight", line + f"; it takes about {p['ram_gib']:.0f} GB of RAM, this PC has {ram_gb:.0f} GB"
    return word, line


DRAFT_BASE_GIB = 0.86                               # the drafter (mtp.safetensors 0.59 GiB, its fold through the head,
DRAFT_TOKEN_BYTES = 4096                            # its 2 rings, its attention's partials, the taps): maya-ik2's
                                                    # draft_room; its layer without a window's context 4 KiB a token
                                                    # (its attention's logits in shared memory: no scratch a token)


PLAN_DENSE_GIB = 1.1                                # the engine's own sum for the drafter's room (maya-ik2's fit block):
PLAN_RESERVE_GIB = 1.5                              # the experts, the dense weights as blocks, the cache and its
                                                    # reserve (work buffers, room) - less than BASE_GIB's measured use
DRAFT_KEEP_GIB = 0.28125                            # + what the engine keeps free beside every expert at the drafter (256 + 32 MiB)
OFF_WIN_STAGE_GIB = 0.7                             # the offload path's verify window: 64 staging slots a slot size
DRAFT_MIN_ROWS = 65536                              # the fewest context rows the engine plans for the drafter there
# (Inkling-2-Small's: its drafter 3.19 GiB + the FP16 copy of its Q6_K head 1.73 + its 4 rings and taps; its dense
#  weights 5.43 GiB; its verify window's staging four slot sizes of 64 slots, ~7 MiB a slot)
DRAFT_SIZES = {"mini": {"base": DRAFT_BASE_GIB, "dense": PLAN_DENSE_GIB, "stage": OFF_WIN_STAGE_GIB},
               "small": {"base": 5.2, "dense": 5.43, "stage": 1.8},
               "small-iq1s": {"base": 5.2, "dense": 5.43, "stage": 1.8}}


def draft_gib(ctx: int, model: str = "mini") -> float:
    """GiB the drafter takes beside the model at `ctx` (maya-ik2's draft_room: it sees the whole context)."""
    return DRAFT_SIZES.get(model, DRAFT_SIZES["mini"])["base"] + ctx * DRAFT_TOKEN_BYTES / GIB


def draft_fits(vram_gb: float, ctx: int, kv: str = DEFAULT_KV, model: str = "mini") -> bool:
    """Whether the drafter's room fits beside the model at `ctx` on this card - where it does not, the engine leaves
    it out at its start (the plan stays as without it; the prompt lookup still drafts).  With every expert in VRAM
    the engine's own check: its plan's sum (the experts, the dense weights, the cache, its reserve) and the drafter
    with FP16 context rows, else FP8 ones - so a 24 GB card drafts at 262,144 as the engine does.  A card whose VRAM
    is not known: True (the engine measures)."""
    if not vram_gb:
        return True
    p = plan(vram_gb, ctx, kv, model=model)
    Z, D = size(model), DRAFT_SIZES.get(model, DRAFT_SIZES["mini"])
    if p["resident"]:    # (its context rows FP16, else FP8: half of them)
        # (the engine measures the free VRAM after its work buffers and the drafter: the attention's scratch grows with
        #  the context beyond the fixed reserve - SCRATCH_TOKEN_BYTES a token - and it keeps DRAFT_KEEP_GIB of room
        #  beside every expert: 256 MiB of the cache's and 32 MiB of slack.  Without both the tool said "fits" where
        #  the engine left the drafter out: 32 GB at 720,896 tokens, 0.03 GiB short.)
        used = (Z["experts"] + D["dense"] + ctx * KV_BYTES.get(kv, KV_BYTES["f16"]) / GIB + PLAN_RESERVE_GIB
                + ctx * Z["scratch"] / GIB + DRAFT_KEEP_GIB)
        return float(vram_gb) - MARGIN_GIB >= used + draft_gib(ctx, model) - ctx * DRAFT_TOKEN_BYTES / GIB / 2
    # the offload path with the whole cache in VRAM: the tier gives the drafter's room, at most half of its own - the
    # verify window's staging and at least DRAFT_MIN_ROWS of FP8 context rows (the last positions) with it
    least = D["base"] + D["stage"] + min(ctx, DRAFT_MIN_ROWS) * DRAFT_TOKEN_BYTES / GIB / 2
    return not p["kv_streamed"] and (p["tier_gib"] + OFF_ROOM_GIB + MARGIN_GIB) / 2 >= least   # (the engine measures)


def drafting_off_reason(arch, vram_gb: float, ctx: int, kv: str = DEFAULT_KV, hip: bool = False,
                        apu: bool = False, gpus2: bool = False, model: str = "mini") -> str | None:
    """Why drafting is off on this card (one line), or None.  Every NVIDIA class the engine runs on drafts - Volta
    and Turing (sm_70 / sm_75) have their own verify-window kernels since v1.1.75.  The offload path (the card does
    not hold every expert: a small card, or a long context) drafts where its whole cache stays in VRAM and the experts'
    tier has the drafter's room, on AMD and NVIDIA alike, and on two NVIDIA cards (gpus2: the split, plan_two's "gpus"
    2 - its cache is whole in VRAM): --drafting auto measures it once on the PC (on NVIDIA against plain decoding in
    the PC's own mode - lane parity where that is faster - and keeps the faster, the same at every start; on a V100
    it may well keep plain decoding).  With every expert in VRAM it is kept (an AMD APU always).  A VRAM not known
    counts as not a reason; arch is no reason any more (kept for the callers)."""
    off_cache = ("drafting off: at this context part of the cache streams from RAM, where drafting does not run - a "
                 "smaller context or a bigger card brings it back")
    off_room = ("drafting off: at this context the experts' tier has no room for the drafter - a smaller context or a "
                "bigger card brings it back")
    if hip:
        if apu or not vram_gb or plan(vram_gb, ctx, kv, model=model)["resident"]:
            return None
        if gpus2 and size(model)["split_ram"]:
            return None if draft_fits(vram_gb, ctx, kv, model) else off_room
        if plan(vram_gb, ctx, kv, model=model)["kv_streamed"]:
            return off_cache
        return None if draft_fits(vram_gb, ctx, kv, model) else off_room
    if vram_gb and not plan(vram_gb, ctx, kv, model=model)["resident"]:
        if gpus2:           # (the two-card split: its cache whole in VRAM, mode A's arithmetic already)
            return None if draft_fits(vram_gb, ctx, kv, model) else off_room
        if plan(vram_gb, ctx, kv, model=model)["kv_streamed"]:
            return off_cache
        if not draft_fits(vram_gb, ctx, kv, model):
            return off_room
    return None


def recommended_context(vram_gb: float, kv: str = DEFAULT_KV, model: str = "mini") -> int:
    """The largest of CONTEXTS whose cache leaves every expert in VRAM, else the smallest (the one that leaves the
    most experts on the card)."""
    fits = [c for c in CONTEXTS if c <= RECOMMEND_MAX and plan(vram_gb, c, kv, model=model)["resident"]
            and not plan(vram_gb, c, kv, model=model)["kv_streamed"]]
    return max(fits) if fits else CONTEXTS[0]


def _amd_min_vram(card: dict, model: str) -> tuple[float, int]:
    """Minimum VRAM (GiB floor, advertised GB) for a discrete AMD card on `model`."""
    Z = size(model)
    arch = str(card.get("arch") or "").split(":", 1)[0]
    if Z is SIZES["mini"] and arch in AMD_8GB_ARCHS:
        return MIN_VRAM_GB, Z["card_gb"]             # 7.0 GiB (8 GB) for RX 6700 XT / RX 9060 XT on Mini
    return Z["amd_min_vram"], Z["amd_gb"]            # 11.0 GiB (12 GB) for all other AMD cards and Small


def amd_unsupported(cards: list, ram_gb: float = 0.0, model: str = "mini", gpus_asked: int = 1) -> str | None:
    """The AMD half of unsupported(): maya-ik2's HIP build (Linux) runs on RDNA 2 (gfx1030 / gfx1031, portable kernels)
    and RDNA 3 / 3.5 / 4 (gfx11 / gfx12, matrix-core kernels) - a card of 12 GB or more (8 GB or more for Mini on
    gfx1031 / gfx1200, not validated yet; under 24 GB the offload path: the experts it does not hold in RAM, as on
    NVIDIA), or an APU whose memory is the RAM with every expert in it ("unified_memory": its "memory_gb", what the
    engine may take of it), or two supported cards for Inkling 2 Small (including discrete + APU).  cards:
    {"arch": "gfx1151", "vram_gb", ...}; ram_gb: the PC's RAM (0: not read yet)."""
    if not cards:
        return None
    return _named(_amd_unsupported(cards, ram_gb, model, gpus_asked), model)


def _amd_unsupported(cards: list, ram_gb: float, model: str, gpus_asked: int = 1) -> str | None:
    Z = size(model)
    rdna = [g for g in cards if str(g.get("arch") or "").startswith(AMD_ARCHS)]
    if not rdna or (gpus_asked >= 2 and len(rdna) < len(cards)):
        return ("Inkling 2 Mini on AMD needs a Radeon RX 6700 XT / 6800 / 6900, RX 7000 / 9000, a Radeon PRO "
                "V620 / W6800 / W7000 / AI PRO R9700 or a Ryzen AI Max (Strix / Gorgon Halo) GPU - RDNA 2 "
                "(gfx1030 / gfx1031) or RDNA 3, 3.5 or 4 (gfx11 / gfx12); other AMD GPUs are not supported "
                "by its engine")
    apus = [g for g in rdna if g.get("unified_memory")]
    cards_ = [g for g in rdna if not g.get("unified_memory")]
    if apus:
        apu_mem = max(float(g.get("memory_gb") or 0) for g in apus)
        if gpus_asked >= 2 and cards_:
            ok_disc = [g for g in cards_ if float(g.get("vram_gb") or 0) >= _amd_min_vram(g, model)[0]]
            if not ok_disc:
                need_gb = min(_amd_min_vram(g, model)[1] for g in cards_)
                return (f"Inkling 2 Mini needs one AMD GPU with {need_gb} GB of VRAM or more, or a Ryzen AI Max "
                        f"APU with {Z['apu_gb']} GB of memory free for it")
            disc = max(float(g.get("vram_gb") or 0) for g in ok_disc)
            if apu_mem + disc >= Z["apu_min"]:
                return None
        elif apu_mem >= Z["apu_min"]:
            return None
    ok_cards = [g for g in cards_ if float(g.get("vram_gb") or 0) >= _amd_min_vram(g, model)[0]]
    if not ok_cards:
        need_gb = min((_amd_min_vram(g, model)[1] for g in cards_), default=Z["amd_gb"])
        return (f"Inkling 2 Mini needs one AMD GPU with {need_gb} GB of VRAM or more, or a Ryzen AI Max APU with "
                f"{Z['apu_gb']} GB of memory free for it")
    vram = max(float(g.get("vram_gb") or 0) for g in ok_cards)
    if gpus_asked >= 2 and cards_ and any(float(g.get("vram_gb") or 0) < _amd_min_vram(g, model)[0] for g in cards_):
        return (f"Inkling 2 Mini on two AMD GPUs needs {Z['amd_gb']} GB of VRAM or more on each discrete card "
                "(or one GPU: --gpu N)")
    if ram_gb and vram - MARGIN_GIB < need_gib(CONTEXTS[0], model=model):
        if gpus_asked >= 2 and len(rdna) >= 2:
            vrams = [float(g.get("memory_gb") if g.get("unified_memory") else g.get("vram_gb") or 0) for g in rdna[:gpus_asked]]
            p = plan_gpus(vrams, CONTEXTS[0], model=model)
            if ram_gb < p["ram_gib"]:
                return too_small_line(ram_gb, vrams[0], p["ram_gib"], model, vrams if Z["split_ram"] else None)
        elif ram_gb < plan(vram, CONTEXTS[0], model=model)["ram_gib"]:
            return too_small_line(ram_gb, vram, None, model)
    return None


def verdict(vram_gb: float, ram_gb: float, ctx: int, kv: str = DEFAULT_KV, apu: bool = False,
            model: str = "mini") -> tuple:
    """(word, line) for the setup and the Models page: "fast" (every expert in VRAM), "runs" (the offload path),
    "tight" (the offload path, with less RAM beside what it takes than the system needs - it may not start),
    "does not fit" (RAM under what the offload path takes with this card: RAM + VRAM under the model).  ram_gb 0: not known."""
    p = plan(vram_gb, ctx, kv, apu, model)
    EXPERTS_GIB = size(model)["experts"]
    if ram_gb and ram_gb < p["ram_gib"] and p["kv_streamed"]:
        if model and size(model) is not SIZES["mini"] and                 ram_gb < p["ram_gib"] - p["kv_ram_gib"] - (STREAM_HOST_GIB if p["kv_ram_gib"] else 0.0):
            return "does not fit", too_small_line(ram_gb, vram_gb, p["ram_gib"], model)   # (short of the experts' RAM)
        return "does not fit", (f"at this context the cache keeps about {p['kv_ram_gib']:.0f} GB in RAM (KV "
                                f"streaming): about {p['ram_gib']:.0f} GB of RAM in all, this PC has {ram_gb:.0f} GB - "
                                "a smaller context")
    if p["resident"] and p["kv_streamed"]:
        return "streamed", (f"every expert in VRAM; about {p['kv_ram_gib']:.0f} GB of the cache in RAM (KV streaming), "
                            "read over the bus at every token - slower the deeper a chat goes")
    if p["resident"]:
        return "fast", "every expert in VRAM"
    if ram_gb and ram_gb < p["ram_gib"]:
        return "does not fit", too_small_line(ram_gb, vram_gb, p["ram_gib"], model)
    share = 100.0 * p["tier_gib"] / EXPERTS_GIB
    line = (f"about {p['tier_gib']:.1f} of the experts' {EXPERTS_GIB:.1f} GB on the card ({share:.0f}%), the other "
            f"{EXPERTS_GIB - p['tier_gib']:.1f} GB pinned in RAM - slower than with every expert in VRAM")
    if p["kv_streamed"]:
        line += f"; about {p['kv_ram_gib']:.0f} GB of the cache in RAM too (KV streaming)"
    else:
        line += "; the whole cache stays on the card"
    if ram_gb and ram_gb < p["ram_gib"] + OS_GIB:
        return "tight", line + f"; it takes about {p['ram_gib']:.0f} GB of RAM, this PC has {ram_gb:.0f} GB"
    return "runs", line


def too_small_line(ram_gb: float, vram_gb: float, need: float | None = None, model: str = "mini",
                   vrams: list | None = None) -> str:
    """The refusal: RAM short of what the model takes beside the cards it runs on (vrams: each of them, the largest
    first, where it runs on more than one; else the one card of vram_gb)."""
    need = plan(vram_gb, CONTEXTS[0], model=model)["ram_gib"] if need is None else need
    vs = [float(v or 0) for v in (vrams or [])]
    cards = (f"this {vram_gb:.0f} GB card" if len(vs) < 2 else
             f"these two cards ({vs[0]:.0f} + {vs[1]:.0f} GB)" if len(vs) == 2 else
             f"these {len(vs)} cards ({' + '.join(f'{v:.0f}' for v in vs)} GB)")
    return _named(f"Inkling 2 Mini needs about {size(model)['min_total']:.0f} GB of RAM and VRAM together to hold the model: about "
            f"{need:.0f} GB of RAM with {cards} (this PC has {ram_gb:.0f} GB of RAM)", model)


def cards_used(cards: list, gpus_asked: int, windows: bool, model: str = "mini") -> list:
    """The VRAM of the cards the engine runs on, the largest first: the ones --gpu / --gpus named (gpus_asked: cards
    are those), else - before the GPU question - as many of the largest new-enough ones as it takes here (one on
    Windows, two for Mini, max_gpus() for Small): what its RAM is counted beside."""
    vs = sorted((float(g.get("vram_gb") or 0) for g in cards
                 if int(g.get("arch") or 0) >= MIN_CC and float(g.get("vram_gb") or 0) >= MIN_VRAM_GB), reverse=True)
    if gpus_asked >= 1:
        return vs[:gpus_asked]
    return vs[:1 if windows else max_gpus("cuda", False, model) if size(model)["split_ram"] else 2]


def unsupported(backend: str, windows: bool, gpus_asked: int, cards: list, ram_gb: float = 0.0,
                model: str = "mini") -> str | None:
    """Why this PC cannot run Inkling 2, in one plain line, or None (said before anything is built or downloaded;
    the engine's own check_hardware says the same at its start).  backend: cuda / hip / metal; gpus_asked: how many GPUs
    --gpu / --gpus named (0: none named); cards: the GPUs the model would pick from (NVIDIA: {"arch", "vram_gb"},
    nvidia-smi's; AMD: amd_unsupported's) - empty when they are not read yet; ram_gb: the PC's RAM (0: not read yet;
    the offload path's); model: "mini" or "small" (size())."""
    return _named(_unsupported(backend, windows, gpus_asked, cards, ram_gb, model), model)


def _unsupported(backend: str, windows: bool, gpus_asked: int, cards: list, ram_gb: float, model: str) -> str | None:
    Z = size(model)
    if backend == "metal":
        return ("Inkling 2 Mini runs on NVIDIA and AMD GPUs only for now (no Mac "
                "engine yet)")
    if backend == "intel":   # (a discrete Arc card: one GPU; the card itself is the setup's check_intel_pc)
        if gpus_asked > 1:
            return "Inkling 2 Mini on Intel runs on one GPU for now: pick one (--gpu N)"
        return None
    if backend == "hip":
        if windows:
            return ("Inkling 2 Mini on AMD runs on Linux only for now (its engine is not built for AMD on Windows "
                    "yet)")
        max_hip = 2 if Z["split_ram"] else 1
        if gpus_asked > max_hip:
            if max_hip == 2:
                return "Inkling 2 Mini on AMD runs on one or two GPUs for now: pick one or two (--gpu N, --gpus N,M)"
            return "Inkling 2 Mini on AMD runs on one GPU for now: pick one (--gpu N)"
        return amd_unsupported(cards, ram_gb, model, gpus_asked)
    # (NVIDIA: Linux and Windows alike, the same card rules; two cards on Linux only - untested on Windows)
    if windows and gpus_asked > 1:
        return "Inkling 2 Mini on Windows runs on one GPU for now (two are Linux only): pick one (--gpu N)"
    if gpus_asked > MAX_GPUS:   # (maya-ik2's split: GPU 0 and up to 7 more, each a further share of the experts)
        return (f"Inkling 2 Mini runs on 1 to {MAX_GPUS} NVIDIA GPUs: pick {MAX_GPUS} or fewer (--gpu N, "
                "--gpus N,M,...)")
    if cards:
        new = [g for g in cards if int(g.get("arch") or 0) >= MIN_CC]
        if not new:
            return ("Inkling 2 Mini needs an NVIDIA V100 / RTX 20 or newer GPU (compute capability 7.0 or newer) - "
                    "older cards are not supported by its engine")
        vram = max(float(g.get("vram_gb") or 0) for g in new)
        if vram < Z["min_vram"]:
            if Z is not SIZES["mini"] and ram_gb and ram_gb + vram < Z["min_total"]:   # (RAM short too: both)
                return (f"Inkling 2 Mini needs one NVIDIA GPU with {Z['card_gb']} GB of VRAM or more and about "
                        f"{Z['min_total']:.0f} GB of RAM and VRAM together (this PC has {ram_gb:.0f} GB of RAM)")
            return f"Inkling 2 Mini needs one NVIDIA GPU with {Z['card_gb']} GB of VRAM or more"
        if gpus_asked >= 2 and min(float(g.get("vram_gb") or 0) for g in cards) < MIN_VRAM_GB:
            return (f"Inkling 2 Mini on {'two' if gpus_asked == 2 else gpus_asked} GPUs needs 8 GB of VRAM or more on "
                    "each of them (or one GPU: --gpu N)")
        if ram_gb and vram - MARGIN_GIB < need_gib(CONTEXTS[0], model=model):
            # (the RAM beside every card the engine runs on: the split's - Small's other cards' experts stay out of
            #  the RAM; Mini's figure is one card's either way)
            use = cards_used(cards, gpus_asked, windows, model) or [vram]
            p = plan_gpus(use, CONTEXTS[0], model=model)
            if ram_gb < p["ram_gib"]:
                line = too_small_line(ram_gb, use[0], p["ram_gib"], model,
                                      use if p["gpus"] > 1 and size(model)["split_ram"] else None)
                lin = cards_used(cards, 0, False, model)   # (Windows: one card - Linux splits it over the others)
                q = plan_gpus(lin, CONTEXTS[0], model=model) if windows and gpus_asked <= 1 and len(lin) > 1 else None
                if q and q["gpus"] > 1 and q["ram_gib"] < p["ram_gib"]:
                    line += (f"; on Windows it runs on one GPU for now - under Linux it splits over the {len(lin)} "
                             f"cards, with about {q['ram_gib']:.0f} GB of RAM beside them")
                return line
    return None
