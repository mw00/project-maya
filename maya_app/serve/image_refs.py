# Spec: docs/maya-core/spec/model-template.md
# Image reference contract: docs/app/image-references.md
# SPDX-License-Identifier: MIT
"""Server-local, bounded storage for validated image payloads."""

from collections import OrderedDict
from threading import Lock


class ImageReferenceMiss(ValueError):
    """A UUID has no payload in this caller namespace."""


class ImageReferences:
    def __init__(self, *, capacity: int = 64, byte_limit: int = 64 * 1024 * 1024) -> None:
        self.capacity = capacity
        self.byte_limit = byte_limit
        self._entries: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def get(self, scope: str | None, image_id: str | None) -> bytes | None:
        if not scope or not image_id:
            return None
        with self._lock:
            key = (scope, image_id)
            payload = self._entries.get(key)
            if payload is not None:
                self._entries.move_to_end(key)
            return payload

    def bind(self, scope: str, image_id: str, payload: bytes) -> bytes:
        with self._lock:
            key = (scope, image_id)
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
            if self.capacity <= 0 or len(payload) > self.byte_limit:
                return payload
            while self._entries and (
                len(self._entries) >= self.capacity or self._bytes + len(payload) > self.byte_limit
            ):
                _, removed = self._entries.popitem(last=False)
                self._bytes -= len(removed)
            self._entries[key] = payload
            self._bytes += len(payload)
            return payload
