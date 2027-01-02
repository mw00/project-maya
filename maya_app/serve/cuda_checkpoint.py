# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Maya's Linux CUDA driver checkpoint adapter (host RAM, same GPU restore).

API/ABI reference: NVIDIA CUDA Driver API 13.1, CUDA Checkpointing.
No external checkpoint utility, executable, or third-party engine is used.
"""
from __future__ import annotations

import ctypes
import sys

from .engine_process import EngineError


class CheckpointError(EngineError):
    pass


class _LockArgs(ctypes.Structure):
    _fields_ = [("timeout_ms", ctypes.c_uint), ("reserved0", ctypes.c_uint),
                ("reserved1", ctypes.c_uint64 * 7)]


class CudaCheckpoint:
    RUNNING, LOCKED, CHECKPOINTED, FAILED = range(4)
    NAMES = {0: "running", 1: "locked", 2: "checkpointed", 3: "failed"}

    def __init__(self) -> None:
        if sys.platform != "linux":
            raise CheckpointError("CUDA sleep requires Linux")
        try:
            self.lib = ctypes.CDLL("libcuda.so.1")
            for name in ("cuCheckpointProcessGetState", "cuCheckpointProcessLock",
                         "cuCheckpointProcessCheckpoint", "cuCheckpointProcessRestore",
                         "cuCheckpointProcessUnlock"):
                fn = getattr(self.lib, name)
                fn.argtypes = [ctypes.c_int, ctypes.c_void_p]
                fn.restype = ctypes.c_int
            self.lib.cuInit.argtypes = [ctypes.c_uint]
            self.lib.cuInit.restype = ctypes.c_int
        except (OSError, AttributeError) as exc:
            raise CheckpointError("CUDA driver checkpoint API unavailable") from exc
        # Driver restore requires cuInit or persistence mode. Creates no CUDA context.
        self._check(self.lib.cuInit(0), "cuInit")

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if code:
            raise CheckpointError(f"{operation} failed (CUDA error {code})")

    def state(self, pid: int) -> int:
        value = ctypes.c_int(-1)
        self._check(self.lib.cuCheckpointProcessGetState(pid, ctypes.byref(value)), "get state")
        if value.value not in self.NAMES:
            raise CheckpointError("unrecognized CUDA process state")
        return value.value

    def lock(self, pid: int) -> None:
        args = _LockArgs(timeout_ms=5000)
        self._check(self.lib.cuCheckpointProcessLock(pid, ctypes.byref(args)), "lock")

    def checkpoint(self, pid: int) -> None:
        self._check(self.lib.cuCheckpointProcessCheckpoint(pid, None), "checkpoint")

    def restore(self, pid: int) -> None:
        self._check(self.lib.cuCheckpointProcessRestore(pid, None), "restore")

    def unlock(self, pid: int) -> None:
        self._check(self.lib.cuCheckpointProcessUnlock(pid, None), "unlock")
