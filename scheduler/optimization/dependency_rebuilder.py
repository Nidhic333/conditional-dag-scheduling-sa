"""Dependency rebuilding contract and recomputation policy."""

from __future__ import annotations

from typing import Protocol

from scheduler.models.graph import ConditionalDAG
from scheduler.models.platform import Platform
from scheduler.models.solution import Solution
from scheduler.optimization.change import ScheduleChange

REBUILD_POLICY: dict[ScheduleChange, str] = {
    ScheduleChange.MAPPING_CHANGED: (
        "Preserve the modified mapping; recompute priorities, effective messages, "
        "multiplexing sets, message windows, and the full message schedule."
    ),
    ScheduleChange.PRIORITY_CHANGED: (
        "Preserve mapping and message schedule; use only the modified priorities."
    ),
    ScheduleChange.MESSAGE_SCHEDULE_CHANGED: (
        "Preserve mapping and priorities; use only the modified message schedule."
    ),
}


class DependencyRebuilder(Protocol):
    """Reconstructs dependent scheduling components after neighbour changes."""

    def rebuild_after(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        original: Solution,
        modified: Solution,
        change: ScheduleChange,
    ) -> Solution:
        """Return a consistent solution according to the rebuild policy."""
        ...
