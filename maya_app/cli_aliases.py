# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/CUTOVER-AND-ONBOARDING.md
"""Legacy CLI alias translation table for ``maya_app``.

Translates legacy setup and server flags (such as ``--qwen4moe-quant``,
``--ds4-quant``, ``--hy4-quant``, ``--ik2-quant``, ``--nemochonk-quant``,
``--glm53-quant``, ``--engine core``, ``--context``, ``--gpu``, ``--backend intel``)
into canonical ``maya_app`` options and argv tokens, with explicit deprecation
and mapping metadata.

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .registry import (
    IN_SCOPE_MODEL_IDS,
    OUT_OF_SCOPE_MODEL_IDS,
    ModelRegistry,
    OutOfScopeModelError,
    normalize_backend,
    normalize_model_key,
)

_OUT_OF_SCOPE_SET = frozenset(OUT_OF_SCOPE_MODEL_IDS)
_IN_SCOPE_SET = frozenset(IN_SCOPE_MODEL_IDS)


class CliAliasError(ValueError):
    """Raised when legacy CLI alias translation encounters invalid or conflicting flags."""


@dataclass(frozen=True)
class CliAliasSpec:
    """Declarative mapping from one legacy CLI flag to canonical ``maya_app`` form."""

    legacy_flag: str
    canonical_flag: Optional[str]
    canonical_key: str
    implied_model: Optional[str] = None
    takes_value: bool = True
    fixed_value: Optional[str] = None
    value_map: Mapping[str, str] = field(default_factory=dict)
    deprecated_since: str = "maya-core-cutover"
    status: str = "deprecated"  # "deprecated", "noop", "out_of_scope", "normalizer"
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "legacy_flag": self.legacy_flag,
            "canonical_flag": self.canonical_flag,
            "canonical_key": self.canonical_key,
            "implied_model": self.implied_model,
            "takes_value": self.takes_value,
            "fixed_value": self.fixed_value,
            "value_map": dict(self.value_map),
            "deprecated_since": self.deprecated_since,
            "status": self.status,
            "note": self.note,
        }


@dataclass(frozen=True)
class AliasHit:
    """Record of one legacy CLI flag translated during argument parsing."""

    legacy_flag: str
    raw_value: Optional[str]
    canonical_flag: Optional[str]
    canonical_key: str
    canonical_value: Optional[str]
    implied_model: Optional[str]
    status: str
    deprecated_since: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "legacy_flag": self.legacy_flag,
            "raw_value": self.raw_value,
            "canonical_flag": self.canonical_flag,
            "canonical_key": self.canonical_key,
            "canonical_value": self.canonical_value,
            "implied_model": self.implied_model,
            "status": self.status,
            "deprecated_since": self.deprecated_since,
            "message": self.message,
        }


@dataclass
class TranslationResult:
    """Canonicalized options, argv, and deprecation diagnostics from CLI translation."""

    canonical_argv: List[str] = field(default_factory=list)
    options: Dict[str, Any] = field(default_factory=dict)
    hits: List[AliasHit] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    passthrough: List[str] = field(default_factory=list)
    out_of_scope_models: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "canonical_argv": list(self.canonical_argv),
            "options": dict(self.options),
            "hits": [hit.to_dict() for hit in self.hits],
            "warnings": list(self.warnings),
            "passthrough": list(self.passthrough),
            "out_of_scope_models": list(self.out_of_scope_models),
        }


# Canonical flags accepted directly without deprecation warnings.
CANONICAL_VALUE_FLAGS: Mapping[str, str] = {
    "--model": "model",
    "--quant": "quant",
    "--model-path": "model_path",
    "--max-context": "ctx_max",
    "--kv": "kv",
    "--gpus": "gpus",
    "--backend": "backend",
    "--cpu-threads": "cpu_threads",
    "--prefill-chunk": "prefill_chunk",
    "--parallel": "parallel",
    "--drafting": "drafting",
    "--draft": "draft",
    "--draft-model": "draft_model",
    "--vision": "vision",
    "--engram-table": "engram_table",
    "--mtp-mode": "mtp_mode",
    "--ablate": "ablate",
    "--ablate-default": "ablate_default",
    "--vram-reserve-mib": "vram_reserve_mib",
    "--reserve-gb": "reserve_gb",
    "--layer-split": "layer_split",
    "--port": "port",
    "--host": "host",
    "--api-key": "api_key",
    "--config": "config",
}

_BACKEND_VALUE_MAP: Mapping[str, str] = {
    "intel": "sycl",
    "amd": "hip",
    "rocm": "hip",
    "nvidia": "cuda",
    "gpu": "cuda",
}

LEGACY_CLI_ALIASES: Mapping[str, CliAliasSpec] = {
    # Per-model quant selectors (6 in-scope models)
    "--qwen4moe-quant": CliAliasSpec(
        legacy_flag="--qwen4moe-quant",
        canonical_flag="--quant",
        canonical_key="quant",
        implied_model="qwen4moe",
        note="Use `--model qwen4moe --quant <QUANT>` instead.",
    ),
    "--ds4-quant": CliAliasSpec(
        legacy_flag="--ds4-quant",
        canonical_flag="--quant",
        canonical_key="quant",
        implied_model="ds4",
        note="Use `--model ds4 --quant <QUANT>` instead.",
    ),
    "--hy4-quant": CliAliasSpec(
        legacy_flag="--hy4-quant",
        canonical_flag="--quant",
        canonical_key="quant",
        implied_model="hy4",
        note="Use `--model hy4 --quant <QUANT>` instead.",
    ),
    "--ik2-quant": CliAliasSpec(
        legacy_flag="--ik2-quant",
        canonical_flag="--quant",
        canonical_key="quant",
        implied_model="ik2",
        note="Use `--model ik2 --quant <QUANT>` instead.",
    ),
    "--nemochonk-quant": CliAliasSpec(
        legacy_flag="--nemochonk-quant",
        canonical_flag="--quant",
        canonical_key="quant",
        implied_model="nemochonk",
        note="Use `--model nemochonk --quant <QUANT>` instead.",
    ),
    "--glm53-quant": CliAliasSpec(
        legacy_flag="--glm53-quant",
        canonical_flag="--quant",
        canonical_key="quant",
        implied_model="glm53",
        note="Use `--model glm53 --quant <QUANT>` instead.",
    ),
    # Per-model quant selectors for out-of-scope models (marked loudly)
    "--mm3-quant": CliAliasSpec(
        legacy_flag="--mm3-quant",
        canonical_flag="--quant",
        canonical_key="quant",
        implied_model="mm3",
        status="out_of_scope",
        note="mm3 is outside the 6-model Maya-Core cutover scope.",
    ),
    "--qwen-quant": CliAliasSpec(
        legacy_flag="--qwen-quant",
        canonical_flag="--quant",
        canonical_key="quant",
        implied_model="qwen38",
        status="out_of_scope",
        note="qwen38 is outside the 6-model Maya-Core cutover scope.",
    ),
    "--ling-quant": CliAliasSpec(
        legacy_flag="--ling-quant",
        canonical_flag="--quant",
        canonical_key="quant",
        implied_model="ling",
        status="out_of_scope",
        note="ling is outside the 6-model Maya-Core cutover scope.",
    ),
    # Model-prefixed qwen4moe legacy flags
    "--qwen4moe-kv": CliAliasSpec(
        legacy_flag="--qwen4moe-kv",
        canonical_flag="--kv",
        canonical_key="kv",
        implied_model="qwen4moe",
        value_map={"int8": "q8"},
        note="Use `--model qwen4moe --kv <FORMAT>` instead.",
    ),
    "--qwen4moe-engram": CliAliasSpec(
        legacy_flag="--qwen4moe-engram",
        canonical_flag="--engram-table",
        canonical_key="engram_table",
        implied_model="qwen4moe",
        note="Use `--model qwen4moe --engram-table <TABLE>` instead.",
    ),
    "--qwen4moe-mtp": CliAliasSpec(
        legacy_flag="--qwen4moe-mtp",
        canonical_flag="--mtp-mode",
        canonical_key="mtp_mode",
        implied_model="qwen4moe",
        note="Use `--model qwen4moe --mtp-mode <MODE>` instead.",
    ),
    "--qwen4moe-vision": CliAliasSpec(
        legacy_flag="--qwen4moe-vision",
        canonical_flag="--vision",
        canonical_key="vision",
        implied_model="qwen4moe",
        note="Use `--model qwen4moe --vision <CHOICE>` instead.",
    ),
    # Engine selector
    "--engine": CliAliasSpec(
        legacy_flag="--engine",
        canonical_flag=None,
        canonical_key="engine",
        value_map={"core": "maya-core", "maya-core": "maya-core"},
        status="noop",
        note="Maya-Core is the default and sole engine in maya_app; `--engine core` is no longer required.",
    ),
    # Setup & serve canonical flag aliases
    "--context": CliAliasSpec(
        legacy_flag="--context",
        canonical_flag="--max-context",
        canonical_key="ctx_max",
        note="Use `--max-context <TOKENS>` instead.",
    ),
    "--ctx": CliAliasSpec(
        legacy_flag="--ctx",
        canonical_flag="--max-context",
        canonical_key="ctx_max",
        note="Use `--max-context <TOKENS>` instead.",
    ),
    "--gpu": CliAliasSpec(
        legacy_flag="--gpu",
        canonical_flag="--gpus",
        canonical_key="gpus",
        note="Use `--gpus <ID>` instead.",
    ),
    "--threads": CliAliasSpec(
        legacy_flag="--threads",
        canonical_flag="--cpu-threads",
        canonical_key="cpu_threads",
        note="Use `--cpu-threads <N>` instead.",
    ),
    "--prefill": CliAliasSpec(
        legacy_flag="--prefill",
        canonical_flag="--prefill-chunk",
        canonical_key="prefill_chunk",
        note="Use `--prefill-chunk <N|auto>` instead.",
    ),
    "--draft": CliAliasSpec(
        legacy_flag="--draft",
        canonical_flag="--drafting",
        canonical_key="drafting",
        note="Use `--drafting <MODE>` instead.",
    ),
    "--no-vision": CliAliasSpec(
        legacy_flag="--no-vision",
        canonical_flag="--vision",
        canonical_key="vision",
        takes_value=False,
        fixed_value="off",
        note="Use `--vision off` instead.",
    ),
    "--no-speed-calibration": CliAliasSpec(
        legacy_flag="--no-speed-calibration",
        canonical_flag="--drafting",
        canonical_key="drafting",
        takes_value=False,
        fixed_value="on",
        note="Use `--drafting on` instead.",
    ),
    "--ablation": CliAliasSpec(
        legacy_flag="--ablation",
        canonical_flag="--ablate-default",
        canonical_key="ablate_default",
        note="Use `--ablate-default <on|off>` instead.",
    ),
    "--model-dir": CliAliasSpec(
        legacy_flag="--model-dir",
        canonical_flag="--model-path",
        canonical_key="model_path",
        note="Use `--model-path <PATH>` instead.",
    ),
    "--gguf-dir": CliAliasSpec(
        legacy_flag="--gguf-dir",
        canonical_flag="--model-path",
        canonical_key="model_path",
        note="Use `--model-path <PATH>` instead.",
    ),
    "--gguf": CliAliasSpec(
        legacy_flag="--gguf",
        canonical_flag="--model-path",
        canonical_key="model_path",
        note="Use `--model-path <PATH>` instead.",
    ),
    "--pack": CliAliasSpec(
        legacy_flag="--pack",
        canonical_flag="--model-path",
        canonical_key="model_path",
        note="Use `--model-path <PATH>` instead.",
    ),
    "--glm-pack": CliAliasSpec(
        legacy_flag="--glm-pack",
        canonical_flag="--model-path",
        canonical_key="model_path",
        note="Use `--model-path <PATH>` instead.",
    ),
    "-m": CliAliasSpec(
        legacy_flag="-m",
        canonical_flag="--model-path",
        canonical_key="model_path",
        note="Use `--model-path <PATH>` instead.",
    ),
}


def canonical_flag_for(legacy_flag: str) -> Optional[CliAliasSpec]:
    """Look up the alias specification for a legacy CLI flag, or ``None`` if not aliased."""
    return LEGACY_CLI_ALIASES.get(legacy_flag.strip())


def describe_aliases() -> List[Dict[str, Any]]:
    """Return a deterministic JSON-serializable table of all legacy CLI aliases."""
    return [LEGACY_CLI_ALIASES[key].to_dict() for key in sorted(LEGACY_CLI_ALIASES)]


def _split_flag_token(token: str) -> Tuple[str, Optional[str]]:
    if token.startswith("--") and "=" in token:
        flag, val = token.split("=", 1)
        return flag, val
    return token, None


def _resolve_model(raw: str, registry: Optional[ModelRegistry]) -> str:
    if registry is not None:
        return registry.normalize_model_id(raw)
    return normalize_model_key(raw)


def translate_cli_args(
    argv: Sequence[str],
    *,
    registry: Optional[ModelRegistry] = None,
    reject_out_of_scope: bool = False,
    reject_legacy_engine: bool = False,
) -> TranslationResult:
    """Translate legacy CLI flags in ``argv`` into canonical ``maya_app`` options and argv.

    Parameters
    ----------
    argv:
        Raw command-line tokens (excluding the executable name).
    registry:
        Optional ``ModelRegistry`` for resolving manifest-declared ``cli_aliases``.
    reject_out_of_scope:
        When ``True``, immediately raises ``OutOfScopeModelError`` if any flag
        selects or implies one of the 5 out-of-scope models.
    reject_legacy_engine:
        When ``True``, raises ``CliAliasError`` on ``--engine legacy``.
    """
    result = TranslationResult()
    explicit_keys: set[str] = set()
    ordered_pairs: List[Tuple[str, str, Optional[str]]] = []  # (key, flag, value)

    def _record_option(key: str, flag: Optional[str], value: str, *, explicit: bool) -> None:
        if not explicit and key in explicit_keys:
            result.warnings.append(
                f"canonical option for {key!r} ({result.options[key]!r}) takes precedence over legacy alias ({value!r})"
            )
            return
        if explicit and key in result.options and key not in explicit_keys:
            result.warnings.append(
                f"canonical option {flag or key} ({value!r}) overrides earlier legacy value ({result.options[key]!r})"
            )
        if explicit:
            explicit_keys.add(key)
        result.options[key] = value
        if flag is not None:
            ordered_pairs[:] = [(k, f, v) for (k, f, v) in ordered_pairs if k != key]
            ordered_pairs.append((key, flag, value))

    def _set_model(model_id: str, source_flag: str, *, explicit: bool) -> None:
        existing = result.options.get("model")
        if existing is not None and existing != model_id:
            raise CliAliasError(
                f"conflicting model selection: {existing!r} vs {model_id!r} (from {source_flag})"
            )
        if model_id in _OUT_OF_SCOPE_SET:
            if model_id not in result.out_of_scope_models:
                result.out_of_scope_models.append(model_id)
            if reject_out_of_scope:
                raise OutOfScopeModelError(model_id)
            result.warnings.append(
                f"OUT OF SCOPE: {source_flag} selects {model_id!r}, which is outside the 6-model cutover scope "
                f"({', '.join(IN_SCOPE_MODEL_IDS)})"
            )
        _record_option("model", "--model", model_id, explicit=explicit)

    idx = 0
    tokens = list(argv)
    while idx < len(tokens):
        raw_token = str(tokens[idx])
        if raw_token == "--":
            result.passthrough.extend(tokens[idx:])
            break
        flag, inline_value = _split_flag_token(raw_token)

        # Handle canonical --backend with legacy backend value normalization (e.g. intel -> sycl)
        if flag == "--backend":
            if inline_value is not None:
                raw_val = inline_value
                idx += 1
            else:
                if idx + 1 >= len(tokens):
                    raise CliAliasError("flag --backend requires a value")
                raw_val = str(tokens[idx + 1])
                idx += 2
            lower_val = raw_val.strip().lower()
            normalized = normalize_backend(raw_val) or lower_val
            if lower_val in _BACKEND_VALUE_MAP or normalized != lower_val:
                msg = f"deprecated backend alias `--backend {raw_val}` mapped to `--backend {normalized}`"
                result.hits.append(
                    AliasHit(
                        legacy_flag="--backend",
                        raw_value=raw_val,
                        canonical_flag="--backend",
                        canonical_key="backend",
                        canonical_value=normalized,
                        implied_model=None,
                        status="deprecated",
                        deprecated_since="maya-core-cutover",
                        message=msg,
                    )
                )
                result.warnings.append(msg)
            _record_option("backend", "--backend", normalized, explicit=True)
            continue

        # Handle canonical --model with manifest/family alias resolution
        if flag == "--model":
            if inline_value is not None:
                raw_val = inline_value
                idx += 1
            else:
                if idx + 1 >= len(tokens):
                    raise CliAliasError("flag --model requires a value")
                raw_val = str(tokens[idx + 1])
                idx += 2
            canonical_model = _resolve_model(raw_val, registry)
            if canonical_model != raw_val:
                msg = f"model alias `--model {raw_val}` resolved to `--model {canonical_model}`"
                result.hits.append(
                    AliasHit(
                        legacy_flag="--model",
                        raw_value=raw_val,
                        canonical_flag="--model",
                        canonical_key="model",
                        canonical_value=canonical_model,
                        implied_model=canonical_model,
                        status="out_of_scope" if canonical_model in _OUT_OF_SCOPE_SET else "deprecated",
                        deprecated_since="maya-core-cutover",
                        message=msg,
                    )
                )
                result.warnings.append(msg)
            _set_model(canonical_model, f"--model {raw_val}", explicit=True)
            continue

        # Handle --draft: `dflash2` is canonical (`--draft dflash2`), whereas legacy
        # values (`on`/`off`/`auto`/`mtp`/`lookup`) translate to `--drafting`.
        if flag == "--draft":
            if inline_value is not None:
                raw_val = inline_value
                idx += 1
            else:
                if idx + 1 >= len(tokens):
                    raise CliAliasError("flag --draft requires a value")
                raw_val = str(tokens[idx + 1])
                idx += 2
            if raw_val.strip().lower() == "dflash2":
                _record_option("draft", "--draft", "dflash2", explicit=True)
                continue
            spec = LEGACY_CLI_ALIASES["--draft"]
            mapped_val = spec.value_map.get(raw_val.strip().lower(), raw_val)
            msg = f"deprecated flag `{flag}` mapped to `{spec.canonical_flag}` ({spec.note})"
            result.hits.append(
                AliasHit(
                    legacy_flag=flag,
                    raw_value=raw_val,
                    canonical_flag=spec.canonical_flag,
                    canonical_key=spec.canonical_key,
                    canonical_value=mapped_val,
                    implied_model=spec.implied_model,
                    status=spec.status,
                    deprecated_since=spec.deprecated_since,
                    message=msg,
                )
            )
            result.warnings.append(msg)
            _record_option(spec.canonical_key, spec.canonical_flag, mapped_val, explicit=False)
            continue

        # Handle legacy CLI aliases
        spec = LEGACY_CLI_ALIASES.get(flag)
        if spec is not None:
            if spec.takes_value:
                if inline_value is not None:
                    raw_val = inline_value
                    idx += 1
                else:
                    if idx + 1 >= len(tokens):
                        raise CliAliasError(f"legacy flag {flag} requires a value")
                    raw_val = str(tokens[idx + 1])
                    idx += 2
                mapped_val = spec.value_map.get(raw_val.strip().lower(), raw_val)
            else:
                if inline_value is not None:
                    raise CliAliasError(f"legacy flag {flag} does not accept an inline value")
                raw_val = None
                mapped_val = spec.fixed_value if spec.fixed_value is not None else "true"
                idx += 1

            # Special handling for --engine core / --engine legacy
            if flag == "--engine":
                lowered = (raw_val or "").strip().lower()
                if lowered == "legacy":
                    msg = (
                        "`--engine legacy` is unsupported in maya_app; "
                        "Maya-Core (`maya-core`) is the sole runtime engine"
                    )
                    result.hits.append(
                        AliasHit(
                            legacy_flag=flag,
                            raw_value=raw_val,
                            canonical_flag=None,
                            canonical_key="engine",
                            canonical_value="legacy",
                            implied_model=None,
                            status="deprecated",
                            deprecated_since=spec.deprecated_since,
                            message=msg,
                        )
                    )
                    if reject_legacy_engine:
                        raise CliAliasError(msg)
                    result.warnings.append(msg)
                    result.options["engine"] = "legacy"
                    continue
                if lowered not in ("core", "maya-core"):
                    raise CliAliasError(f"unknown value {raw_val!r} for --engine (expected 'core')")
                msg = f"`--engine {raw_val}` is a deprecated no-op alias (maya_app always uses maya-core)"
                result.hits.append(
                    AliasHit(
                        legacy_flag=flag,
                        raw_value=raw_val,
                        canonical_flag=None,
                        canonical_key="engine",
                        canonical_value="maya-core",
                        implied_model=None,
                        status="noop",
                        deprecated_since=spec.deprecated_since,
                        message=msg,
                    )
                )
                result.warnings.append(msg)
                result.options["engine"] = "maya-core"
                continue

            if spec.implied_model is not None:
                _set_model(spec.implied_model, flag, explicit=False)

            target_desc = (
                f"{spec.canonical_flag} {mapped_val}"
                if spec.canonical_flag is not None
                else f"{spec.canonical_key}={mapped_val}"
            )
            if spec.implied_model is not None:
                target_desc = f"--model {spec.implied_model} {target_desc}"
            msg = f"legacy flag `{flag}` mapped to `{target_desc}`"
            if spec.note:
                msg = f"{msg} ({spec.note})"

            result.hits.append(
                AliasHit(
                    legacy_flag=flag,
                    raw_value=raw_val,
                    canonical_flag=spec.canonical_flag,
                    canonical_key=spec.canonical_key,
                    canonical_value=mapped_val,
                    implied_model=spec.implied_model,
                    status=spec.status,
                    deprecated_since=spec.deprecated_since,
                    message=msg,
                )
            )
            result.warnings.append(msg)
            _record_option(spec.canonical_key, spec.canonical_flag, mapped_val, explicit=False)
            continue

        # Handle canonical value flags cleanly without warnings
        if flag in CANONICAL_VALUE_FLAGS:
            key = CANONICAL_VALUE_FLAGS[flag]
            if inline_value is not None:
                val = inline_value
                idx += 1
            else:
                if idx + 1 >= len(tokens):
                    raise CliAliasError(f"flag {flag} requires a value")
                val = str(tokens[idx + 1])
                idx += 2
            _record_option(key, flag, val, explicit=True)
            continue

        # Pass through unknown or boolean flags verbatim
        result.passthrough.append(raw_token)
        idx += 1

    # Assemble deterministic canonical argv: mapped options + passthrough tokens
    canonical_argv: List[str] = []
    for _, cflag, cval in ordered_pairs:
        canonical_argv.append(cflag)
        if cval is not None:
            canonical_argv.append(cval)
    canonical_argv.extend(result.passthrough)
    result.canonical_argv = canonical_argv
    return result
