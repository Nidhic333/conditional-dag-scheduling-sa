"""Message-related scheduling models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from scheduler.models.common import MessageId, TaskId, frozen_mapping


@dataclass(frozen=True, slots=True)
class Message:
    """Potential or effective communication message between dependent tasks."""

    id: MessageId
    source_task: TaskId
    target_task: TaskId


@dataclass(frozen=True, slots=True)
class MessageWindow:
    """Feasible communication cycle window for an effective message."""

    earliest_cycle: int
    latest_cycle: int


@dataclass(frozen=True, slots=True)
class MessageSlot:
    """Concrete cycle and slot assignment for one message."""

    cycle: int
    slot: int


@dataclass(frozen=True, slots=True)
class ConditionalMultiplexingSet:
    """Messages from mutually exclusive branches that may share a slot."""

    id: str
    message_ids: tuple[MessageId, ...]


@dataclass(frozen=True)
class MessageSchedule:
    """Complete message-to-cycle-and-slot schedule."""

    assignments: Mapping[MessageId, MessageSlot]

    def __post_init__(self) -> None:
        object.__setattr__(self, "assignments", frozen_mapping(self.assignments))
