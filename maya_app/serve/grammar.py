# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/grammar.md
"""Explicit native grammar selection; legacy response-format aliases are untouched."""
from collections.abc import Mapping


def extract_grammar(body: Mapping) -> str | None:
    values = [body.get("grammar"), body.get("guided_grammar")]
    structured = body.get("structured_outputs")
    if isinstance(structured, Mapping):
        values.append(structured.get("grammar"))
    selected = [v for v in values if v is not None]
    if not selected:
        return None
    if any(not isinstance(v, str) or not v.strip() for v in selected):
        raise ValueError("native grammar must be a nonempty GBNF string")
    if any(v != selected[0] for v in selected):
        raise ValueError("conflicting native grammar fields")
    try:
        data = selected[0].encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("native grammar must be valid Unicode") from exc
    if len(data) > 65536 or b"\0" in data:
        raise ValueError("native grammar exceeds 65536 bytes or contains NUL")
    return selected[0]


def preflight_grammar(body: Mapping, engine, *, thinking: bool, tools, think_end: int | None = None) -> str | None:
    source = extract_grammar(body)
    if source is None:
        return None
    if thinking and think_end is None:
        raise ValueError("native grammar requires a reasoning-close token")
    if tools:
        raise ValueError("native grammar currently requires no tools")
    engine.validate_grammar(source)
    return source


def replay_count(original, current, *, initial_thinking: bool, think_end: int | None) -> int:
    suffix = current[len(original):]
    if initial_thinking:
        if think_end is None or think_end not in suffix:
            return 0
        return len(suffix) - 1 - max(i for i, tid in enumerate(suffix) if tid == think_end)
    return len(suffix)
