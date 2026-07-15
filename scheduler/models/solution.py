"""Immutable solution representation S = (M, P, Sm)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from scheduler.models.common import ECUId, TaskId, frozen_mapping
from scheduler.models.messages import MessageSchedule


@dataclass(frozen=True)
class TaskMapping:
    """Task-to-ECU mapping M."""

    task_to_ecu: Mapping[TaskId, ECUId]

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_to_ecu", frozen_mapping(self.task_to_ecu))


@dataclass(frozen=True)
class PriorityAssignment:
    """Task priority assignment P."""

    priority_by_task: Mapping[TaskId, int]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "priority_by_task",
            frozen_mapping(self.priority_by_task),
        )


@dataclass(frozen=True, slots=True)
class Solution:
    """Candidate scheduling solution containing only M, P, and Sm."""

    mapping: TaskMapping
    priorities: PriorityAssignment
    message_schedule: MessageSchedule
