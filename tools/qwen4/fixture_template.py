# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/model-template.md
"""Test data from the GGUF headers described in docs/maya-core/REAL_FILES.md."""

import hashlib
import json
import tempfile
from functools import lru_cache
from pathlib import Path

HEADERS = Path(__file__).resolve().parents[2] / "tests/maya-core/real_stubs/real_headers.json"
CHAT_TEMPLATE_SHA256 = "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"


@lru_cache(maxsize=1)
def model_template() -> str:
    text = json.loads(HEADERS.read_text(encoding="utf-8"))["strings"][CHAT_TEMPLATE_SHA256]
    if hashlib.sha256(text.encode()).hexdigest() != CHAT_TEMPLATE_SHA256:
        raise ValueError(f"{HEADERS} has a damaged tokenizer.chat_template")
    return text


@lru_cache(maxsize=1)
def _pack():
    folder = tempfile.TemporaryDirectory(prefix="q4-test-tokenizer-")
    (Path(folder.name) / "chat_template.jinja").write_bytes(model_template().encode())
    return folder


def template_file() -> Path:
    """A temporary tokenizer pack for tests of interfaces that take a file path."""
    return Path(_pack().name) / "chat_template.jinja"
