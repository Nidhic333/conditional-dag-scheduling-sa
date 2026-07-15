"""Common type aliases and immutable container helpers."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, TypeVar

TaskId = str
ECUId = str
MessageId = str
BranchId = str
ConditionId = str
NodeId = str

K = TypeVar("K")
V = TypeVar("V")


def frozen_mapping(values: Mapping[K, V]) -> Mapping[K, V]:
    """Return a read-only shallow copy of a mapping."""
    return MappingProxyType(dict(values))
