"""JSON serialisation helpers. Everything persisted in the event log goes through `to_jsonable`."""

from __future__ import annotations

import dataclasses
import datetime as dt
import enum
import uuid
from collections.abc import Mapping
from typing import Any

import orjson
from pydantic import BaseModel


def to_jsonable(value: Any) -> Any:
    """Convert pydantic models, dataclasses, enums, datetimes, sets and tuples to plain JSON values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_none=False)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, enum.Enum):
        return to_jsonable(value.value)
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    to_dict = getattr(value, "to_dict", None)  # anthropic SDK objects
    if callable(to_dict):
        return to_jsonable(to_dict())
    raise TypeError(f"value of type {type(value).__name__} is not JSON-serialisable for the event log")


def dumps(value: Any) -> str:
    return orjson.dumps(to_jsonable(value), option=orjson.OPT_SORT_KEYS).decode()


def dumpb(value: Any) -> bytes:
    return orjson.dumps(to_jsonable(value), option=orjson.OPT_SORT_KEYS)


def loads(data: str | bytes | None) -> Any:
    if data is None:
        return None
    return orjson.loads(data)


def stable_hash(value: Any) -> str:
    """Short content hash of a JSON-able value (sorted keys, so dict order never matters)."""
    import hashlib

    return hashlib.sha256(dumpb(value)).hexdigest()[:16]
