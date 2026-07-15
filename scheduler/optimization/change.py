"""Neighbour change categories."""

from __future__ import annotations

from enum import Enum, auto


class ScheduleChange(Enum):
    """Top-level component changed by a neighbourhood operator."""

    MAPPING_CHANGED = auto()
    PRIORITY_CHANGED = auto()
    MESSAGE_SCHEDULE_CHANGED = auto()
