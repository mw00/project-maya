# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Canonical 6-model API pricing, peak schedule, and supported quantisation table (P1-C1).

Zero-dependency shared module imported by ``maya_app.install.catalog``,
``maya_app.serve.web_api``, and ``maya_app.config_store`` so all three consumers
share one single source of truth with zero circular or HTTP/installer imports.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Mapping, Optional, Tuple

PRICES_AS_OF: str = "2026-12"
PRICING_SOURCE: str = "Official provider list prices (USD per 1M tokens), verified December 2026"

CANONICAL_MODEL_IDS: Tuple[str, ...] = (
    "qwen4moe",
    "ik2",
    "nemochonk",
    "glm53",
    "ds4",
    "hy4",
)

# Unified supported quantisation identifiers across catalog and web UI for all 6 approved families.
# Single source of truth for maya_app/install/catalog.py and maya_app/serve/web_api.py (P1-C1).
SUPPORTED_QUANT_IDS: Mapping[str, Tuple[str, ...]] = {
    "qwen4moe": ("FITQ", "UD-IQ4_XS", "Q8_0"),
    "ik2": ("Maya-L", "UD-Q4_K_XL"),
    "nemochonk": ("Maya-XS", "Maya-S", "Maya-M", "Maya-L"),
    "glm53": ("Maya-S", "Maya-M"),
    "ds4": ("Maya-XS", "Maya-S", "Maya-M"),
    "hy4": ("Maya-XS-8GB", "Maya-S", "Maya-M", "Maya-L"),
}

# Single canonical 6-model specification generating both installer catalog and web UI catalog.
CANONICAL_MODEL_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "model_id": "qwen4moe",
        "display_name": "Qwen4-35B-A3B MoE",
        "maker": "Qwen",
        "family": "qwen4moe",
        "variant_scope": "Qwen4-35B-A3B",
        "architecture_hints": ("qwen4exp", "qwen4_moe"),
        "aliases": ("qwen4moe", "qwen4", "qwen4exp", "qwen4-35b-a3b"),
        "supports_vision": True,
        "supports_tools": True,
        "supports_thinking": True,
        "drafter_kind": "mtp",
        "default_context": 32768,
        "max_context": 1048576,
        "description": "Fast 35B active-3B MoE with FITQ/GGUF support, built-in MTP drafting, and vision.",
        "quants": (
            {"quant_id": "FITQ", "display_name": "Maya FITQ (Recommended)", "format": "fitq", "weights_gb": 17.8, "drafter_gb": 0.6, "vision_gb": 1.2, "kv_per_32k_gb": 1.2, "min_vram_gb": 8.0, "min_ram_gb": 16.0, "recommended": True},
            {"quant_id": "UD-IQ4_XS", "display_name": "UD-IQ4_XS (GGUF)", "format": "gguf", "weights_gb": 19.6, "drafter_gb": 0.6, "vision_gb": 1.2, "kv_per_32k_gb": 1.2, "min_vram_gb": 8.0, "min_ram_gb": 24.0, "recommended": False},
            {"quant_id": "Q8_0", "display_name": "Q8_0 High Precision", "format": "gguf", "weights_gb": 36.8, "drafter_gb": 0.6, "vision_gb": 1.2, "kv_per_32k_gb": 1.6, "min_vram_gb": 16.0, "min_ram_gb": 48.0, "recommended": False},
        ),
    },
    {
        "model_id": "ik2",
        "display_name": "Inkling 2 Mini (26B)",
        "maker": "Thinking Machines",
        "family": "ik2",
        "variant_scope": "Mini only (24 layers, 2304 embd, 3 loops)",
        "architecture_hints": ("inkling2", "inkling2_loop"),
        "aliases": ("ik2", "ik2-mini", "inkling2-mini", "inkling-2-mini"),
        "supports_vision": True,
        "supports_tools": True,
        "supports_thinking": True,
        "drafter_kind": "dspark",
        "default_context": 32768,
        "max_context": 1048576,
        "description": "Compact 26B looped MoE with DSpark drafting and vision (Mini variant only).",
        "quants": (
            {"quant_id": "Maya-L", "display_name": "Maya-L (Recommended)", "format": "gguf", "weights_gb": 14.5, "drafter_gb": 0.9, "vision_gb": 0.9, "kv_per_32k_gb": 1.0, "min_vram_gb": 8.0, "min_ram_gb": 16.0, "recommended": True},
            {"quant_id": "UD-Q4_K_XL", "display_name": "UD-Q4_K_XL", "format": "gguf", "weights_gb": 15.8, "drafter_gb": 0.9, "vision_gb": 0.9, "kv_per_32k_gb": 1.0, "min_vram_gb": 8.0, "min_ram_gb": 24.0, "recommended": False},
        ),
    },
    {
        "model_id": "nemochonk",
        "display_name": "Mistral 5 Nano (NemoChonk 95B-A7B)",
        "maker": "Mistral",
        "family": "nemochonk",
        "variant_scope": "NemoChonk-Nano-95B-A7B",
        "architecture_hints": ("nemochonk", "mistral5"),
        "aliases": ("nemochonk", "nc", "mistral5", "mistral-5-nano", "nemochonk-nano"),
        "supports_vision": True,
        "supports_tools": True,
        "supports_thinking": True,
        "drafter_kind": "mtp",
        "default_context": 65536,
        "max_context": 1048576,
        "description": "95B-A7B sparse MoE with FP8 KV, MTP drafting, and vision.",
        "quants": (
            {
                # On-demand vision encoder mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf = 3,339,266,208 bytes (3.3 GB).
                "quant_id": "Maya-XS",
                "display_name": "Maya-XS IQ2_XXS (8 GB GPU + 24-32 GB RAM)",
                "format": "gguf",
                "quant_type": "IQ2_XXS",
                "size_bytes": 28444141024,
                "weights_gb": 28.44,
                "drafter_gb": 1.2,
                "vision_gb": 3.3,
                "kv_per_32k_gb": 1.8,
                "min_vram_gb": 8.0,
                "min_ram_gb": 24.0,
                "recommended": False,
                "sha256": "d6460f16c4a43f21182299713c6679b0d07b6a0619875cb048ae2820b4f6641d",
                "approved_shard_digests": {
                    "Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf": (
                        "d6460f16c4a43f21182299713c6679b0d07b6a0619875cb048ae2820b4f6641d",
                    ),
                },
            },
            {"quant_id": "Maya-S", "display_name": "Maya-S IQ2_M (Recommended)", "format": "gguf", "quant_type": "IQ2_M", "weights_gb": 34.5, "drafter_gb": 1.2, "vision_gb": 3.3, "kv_per_32k_gb": 1.8, "min_vram_gb": 12.0, "min_ram_gb": 48.0, "recommended": True},
            {"quant_id": "Maya-M", "display_name": "Maya-M IQ3_S", "format": "gguf", "quant_type": "IQ3_S", "weights_gb": 44.2, "drafter_gb": 1.2, "vision_gb": 3.3, "kv_per_32k_gb": 1.8, "min_vram_gb": 16.0, "min_ram_gb": 64.0, "recommended": False},
            {"quant_id": "Maya-L", "display_name": "Maya-L MXFP4", "format": "gguf", "quant_type": "MXFP4", "weights_gb": 55.8, "drafter_gb": 1.2, "vision_gb": 3.3, "kv_per_32k_gb": 1.8, "min_vram_gb": 24.0, "min_ram_gb": 64.0, "recommended": False},
        ),
    },
    {
        "model_id": "glm53",
        "display_name": "GLM-5.3-Flash",
        "maker": "Zhipu",
        "family": "glm53",
        "variant_scope": "Flash only (45 layers; 744B stays on v1.2.48)",
        "architecture_hints": ("glm53", "glm5-next", "glm5next"),
        "aliases": ("glm53", "glm", "glm53-flash", "glm-5.3-flash"),
        "supports_vision": True,
        "supports_tools": True,
        "supports_thinking": True,
        "drafter_kind": "dflash2",
        "default_context": 32768,
        "max_context": 1048576,
        "description": "GLM-5.3-Flash hybrid KDA + MLA model with DFlash2 drafting and vision.",
        "quants": (
            {"quant_id": "Maya-S", "display_name": "Maya-S (Recommended)", "format": "gguf", "weights_gb": 54.0, "drafter_gb": 1.4, "vision_gb": 1.5, "kv_per_32k_gb": 1.4, "min_vram_gb": 16.0, "min_ram_gb": 64.0, "recommended": True},
            {"quant_id": "Maya-M", "display_name": "Maya-M", "format": "gguf", "weights_gb": 86.0, "drafter_gb": 1.4, "vision_gb": 1.5, "kv_per_32k_gb": 1.4, "min_vram_gb": 24.0, "min_ram_gb": 128.0, "recommended": False},
        ),
    },
    {
        "model_id": "ds4",
        "display_name": "DeepSeek-V4.1-Flash",
        "maker": "DeepSeek",
        "family": "ds4",
        "variant_scope": "DeepSeek-V4.1-Flash",
        "architecture_hints": ("deepseek4", "deepseek41"),
        "aliases": ("ds4", "deepseek", "deepseek4", "deepseek41", "deepseek-v4.1-flash"),
        "supports_vision": True,
        "supports_tools": True,
        "supports_thinking": True,
        "drafter_kind": "dspark",
        "default_context": 65536,
        "max_context": 1048576,
        "description": "DeepSeek-V4.1-Flash with MLA FP4 KV, Engram direct I/O, DSpark, and vision.",
        "quants": (
            {"quant_id": "Maya-XS", "display_name": "Maya-XS IQ1_S", "format": "gguf", "weights_gb": 62.0, "drafter_gb": 1.6, "vision_gb": 1.5, "kv_per_32k_gb": 1.2, "min_vram_gb": 16.0, "min_ram_gb": 64.0, "recommended": True},
            {"quant_id": "Maya-S", "display_name": "Maya-S IQ2_XXS", "format": "gguf", "weights_gb": 94.0, "drafter_gb": 1.6, "vision_gb": 1.5, "kv_per_32k_gb": 1.2, "min_vram_gb": 24.0, "min_ram_gb": 128.0, "recommended": False},
            {"quant_id": "Maya-M", "display_name": "Maya-M IQ3_XXS", "format": "gguf", "quant_type": "IQ3_XXS", "weights_gb": 177.0, "drafter_gb": 4.3, "vision_gb": 1.5, "kv_per_32k_gb": 1.2, "min_vram_gb": 24.0, "min_ram_gb": 192.0, "recommended": False},
        ),
    },
    {
        "model_id": "hy4",
        "display_name": "Hy4-Flash / Hy4.1-Flash",
        "maker": "Tencent",
        "family": "hy4",
        "variant_scope": "Hy4-Flash & Hy4.1-Flash",
        "architecture_hints": ("hy4", "hy4_flash", "hy_v4_flash"),
        "aliases": ("hy4", "hy4-flash", "hy4.1", "hy4.1-flash", "hy41"),
        "supports_vision": True,
        "supports_tools": True,
        "supports_thinking": True,
        "drafter_kind": "dfly2.1",
        "default_context": 65536,
        "max_context": 1048576,
        "description": "Hy4.1-Flash with XS-8GB layout, shared Q6_K DFly2.1 drafter, and 1M native context.",
        "quants": (
            {"quant_id": "Maya-XS-8GB", "display_name": "Maya-XS-8GB (Recommended for 8 GB+ GPU)", "format": "gguf", "weights_gb": 48.0, "drafter_gb": 1.8, "vision_gb": 1.2, "kv_per_32k_gb": 1.5, "min_vram_gb": 8.0, "min_ram_gb": 64.0, "recommended": True},
            {"quant_id": "Maya-S", "display_name": "Maya-S", "format": "gguf", "weights_gb": 76.0, "drafter_gb": 1.8, "vision_gb": 1.2, "kv_per_32k_gb": 1.5, "min_vram_gb": 16.0, "min_ram_gb": 96.0, "recommended": False},
            {"quant_id": "Maya-M", "display_name": "Maya-M", "format": "gguf", "weights_gb": 112.0, "drafter_gb": 1.8, "vision_gb": 1.2, "kv_per_32k_gb": 1.5, "min_vram_gb": 24.0, "min_ram_gb": 128.0, "recommended": False},
            {"quant_id": "Maya-L", "display_name": "Maya-L IQ4_XS", "format": "gguf", "quant_type": "IQ4_XS", "weights_gb": 153.0, "drafter_gb": 1.8, "vision_gb": 1.2, "kv_per_32k_gb": 1.5, "min_vram_gb": 24.0, "min_ram_gb": 128.0, "recommended": False},
        ),
    },
)

# Official provider API list prices (USD per 1M tokens) for all 6 v2.0.0 models + fallback default.
DEFAULT_API_PRICES: Dict[str, Dict[str, Any]] = {
    "qwen4moe": {
        "provider": "Alibaba Cloud",
        "input_per_m": 0.06,
        "cached_per_m": 0.003,
        "output_per_m": 0.36,
        "peak_factor": 1.0,
    },
    "ik2": {
        "provider": "Thinking Machines",
        "input_per_m": 0.15,
        "cached_per_m": 0.015,
        "output_per_m": 0.50,
        "peak_factor": 1.0,
    },
    "nemochonk": {
        "provider": "Mistral AI",
        "input_per_m": 0.105,
        "cached_per_m": 0.0125,
        "output_per_m": 0.30,
        "peak_factor": 1.0,
    },
    "glm53": {
        "provider": "Z.ai",
        "input_per_m": 0.15,
        "cached_per_m": 0.03,
        "output_per_m": 0.50,
        "peak_factor": 1.0,
    },
    "ds4": {
        "provider": "DeepSeek",
        "input_per_m": 0.15,
        "cached_per_m": 0.003,
        "output_per_m": 0.60,
        "peak_factor": 2.0,
    },
    "hy4": {
        "provider": "Tencent",
        "input_per_m": 0.07,
        "cached_per_m": 0.003,
        "output_per_m": 0.281,
        "peak_factor": 1.0,
    },
    "default": {
        "provider": "Custom",
        "input_per_m": 0.15,
        "cached_per_m": 0.015,
        "output_per_m": 0.50,
        "peak_factor": 1.0,
    },
}

VALID_PRICE_KEYS = frozenset(DEFAULT_API_PRICES.keys())

EXACT_PRICE_ALIASES: Mapping[str, str] = {
    "default": "default",
    "qwen4moe": "qwen4moe",
    "qwen4": "qwen4moe",
    "qwen4exp": "qwen4moe",
    "qwen4-35b-a3b": "qwen4moe",
    "qwen4-35b-a3b moe": "qwen4moe",
    "ik2": "ik2",
    "ik2-mini": "ik2",
    "inkling2": "ik2",
    "inkling2-mini": "ik2",
    "inkling-2-mini": "ik2",
    "inkling 2 mini": "ik2",
    "inkling 2 mini (26b)": "ik2",
    "nemochonk": "nemochonk",
    "nc": "nemochonk",
    "mistral5": "nemochonk",
    "mistral-5-nano": "nemochonk",
    "mistral 5 nano": "nemochonk",
    "mistral 5 nano (nemochonk 95b-a7b)": "nemochonk",
    "mistral 5 nano (nemochonk-95b-a7b)": "nemochonk",
    "nemochonk-nano": "nemochonk",
    "nemochonk-nano-95b-a7b": "nemochonk",
    "glm53": "glm53",
    "glm": "glm53",
    "glm53-flash": "glm53",
    "glm-5.3-flash": "glm53",
    "glm-5.3-flash-maya-s-v2-iq2_xxs": "glm53",
    "glm-5.3-flash-maya-m-iq2_s": "glm53",
    "ds4": "ds4",
    "deepseek": "ds4",
    "deepseek4": "ds4",
    "deepseek41": "ds4",
    "deepseek-v4.1-flash": "ds4",
    "hy4": "hy4",
    "hy4-flash": "hy4",
    "hy4.1": "hy4",
    "hy4.1-flash": "hy4",
    "hy41": "hy4",
    "hy4-flash / hy4.1-flash": "hy4",
}


def resolve_price_key_strict(model: Optional[str]) -> str:
    """Resolve ONLY exact canonical IDs or listed aliases (rejects unknown strings/substrings with safe fixed error, P1-06)."""
    raw = str(model or "").strip().lower()
    if not raw:
        raise ValueError("empty model price key")
    mapped = EXACT_PRICE_ALIASES.get(raw)
    if mapped is None:
        raise ValueError("unknown model price key or alias")
    return mapped


def canonical_price_key(model: Optional[str]) -> str:
    """Map an exact canonical model ID, listed alias, or GGUF stem prefixed by a listed alias to its API price key."""
    raw = str(model or "").strip().lower()
    if not raw:
        return "default"
    exact = EXACT_PRICE_ALIASES.get(raw)
    if exact is not None:
        return exact
    stem = raw[:-5] if raw.endswith(".gguf") else raw
    exact_stem = EXACT_PRICE_ALIASES.get(stem)
    if exact_stem is not None:
        return exact_stem
    # Match known quantised GGUF filenames starting with a listed alias + delimiter (longest prefix first).
    for alias in sorted(EXACT_PRICE_ALIASES.keys(), key=len, reverse=True):
        if alias == "default":
            continue
        if stem.startswith(alias + "-") or stem.startswith(alias + "_"):
            return EXACT_PRICE_ALIASES[alias]
    return "default"


def is_deepseek_peak_utc(ts: Optional[float] = None) -> bool:
    """DeepSeek peak hours: Monday to Friday, 01:00-04:00 and 06:00-10:00 UTC."""
    g = time.gmtime(time.time() if ts is None else float(ts))
    return g.tm_wday < 5 and (1 <= g.tm_hour < 4 or 6 <= g.tm_hour < 10)


def default_api_price_for(model: Optional[str]) -> Dict[str, Any]:
    """Return a fresh copy of the default official API price dict for ``model``."""
    return dict(DEFAULT_API_PRICES[canonical_price_key(model)])


def validate_price_entry(
    val: Mapping[str, Any],
    *,
    base: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate and merge one API price override dict (rejecting NaN, Inf, negatives, booleans, bad factors)."""
    if not isinstance(val, Mapping):
        raise ValueError("price override entry must be a JSON object")
    cur = dict(base if base is not None else DEFAULT_API_PRICES["default"])
    allowed_fields = {"provider", "input_per_m", "cached_per_m", "output_per_m", "peak_factor"}
    unknown_fields = [str(k) for k in val.keys() if str(k) not in allowed_fields]
    if unknown_fields:
        raise ValueError("unsupported api_price field")
    for fld in ("input_per_m", "cached_per_m", "output_per_m"):
        if fld in val and val[fld] is not None:
            raw_v = val[fld]
            if isinstance(raw_v, bool):
                raise ValueError(f"price {fld!r} must be a non-negative finite number, not boolean")
            try:
                fval = float(raw_v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"price {fld!r} must be a non-negative finite number") from exc
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"price {fld!r} must be a non-negative finite number")
            cur[fld] = fval
    if "peak_factor" in val and val["peak_factor"] is not None:
        raw_p = val["peak_factor"]
        if isinstance(raw_p, bool):
            raise ValueError("price 'peak_factor' must be a number between 1.0 and 10.0")
        try:
            pval = float(raw_p)
        except (TypeError, ValueError) as exc:
            raise ValueError("price 'peak_factor' must be a number between 1.0 and 10.0") from exc
        if not math.isfinite(pval) or not (1.0 <= pval <= 10.0):
            raise ValueError("price 'peak_factor' must be between 1.0 and 10.0")
        cur["peak_factor"] = pval
    if "provider" in val and val["provider"] is not None:
        if not isinstance(val["provider"], str):
            raise ValueError("price 'provider' must be a string")
        cur["provider"] = val["provider"].strip()[:40]
    return cur


__all__ = [
    "CANONICAL_MODEL_IDS",
    "CANONICAL_MODEL_SPECS",
    "DEFAULT_API_PRICES",
    "EXACT_PRICE_ALIASES",
    "PRICES_AS_OF",
    "PRICING_SOURCE",
    "SUPPORTED_QUANT_IDS",
    "VALID_PRICE_KEYS",
    "canonical_price_key",
    "default_api_price_for",
    "is_deepseek_peak_utc",
    "resolve_price_key_strict",
    "validate_price_entry",
]
