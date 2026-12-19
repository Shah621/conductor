from __future__ import annotations

import os
import time
import uuid

_NAMESPACE = uuid.UUID("6f1b8c1e-2a5d-4e0b-9a51-3c7f0d2e9b11")


def new_run_id() -> str:
    """Time-ordered id (UUIDv7 layout): sorts by creation time, which keeps B-tree inserts local."""
    ms = int(time.time() * 1000)
    rand = int.from_bytes(os.urandom(10), "big")
    value = (
        (ms & ((1 << 48) - 1)) << 80
        | (0x7 << 76)
        | ((rand >> 64) & 0xFFF) << 64
        | (0b10 << 62)
        | (rand & ((1 << 62) - 1))
    )
    return "run_" + uuid.UUID(int=value).hex


def deterministic_id(*parts: object) -> str:
    """Stable id derived from its parts: the same inputs give the same id on every replay."""
    return uuid.uuid5(_NAMESPACE, ":".join(str(p) for p in parts)).hex


def worker_id() -> str:
    import socket

    return f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
