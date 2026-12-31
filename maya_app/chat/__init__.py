# SPDX-License-Identifier: MIT
"""Clean-room Maya chat template renderer and per-model dialect plugins."""
from __future__ import annotations

from .dialects import (
    ALL_DIALECTS,
    ChatDialect,
    DS4Dialect,
    GLM53Dialect,
    Hy4Dialect,
    IK2Dialect,
    NemoChonkDialect,
    ParseEvent,
    ParsedMessage,
    Qwen4MoEDialect,
    StreamParser,
    ToolCall,
    detect_dialect,
    get_dialect,
    list_dialects,
)
from .renderer import (
    HAS_JINJA2,
    ChatTemplateRenderer,
    PurePythonTemplate,
    TemplateRenderError,
    strftime_now,
    tojson_filter,
)

__all__ = [
    "HAS_JINJA2",
    "ChatTemplateRenderer",
    "PurePythonTemplate",
    "TemplateRenderError",
    "strftime_now",
    "tojson_filter",
    "ALL_DIALECTS",
    "ChatDialect",
    "Qwen4MoEDialect",
    "IK2Dialect",
    "NemoChonkDialect",
    "GLM53Dialect",
    "DS4Dialect",
    "Hy4Dialect",
    "ToolCall",
    "ParseEvent",
    "ParsedMessage",
    "StreamParser",
    "get_dialect",
    "list_dialects",
    "detect_dialect",
]
