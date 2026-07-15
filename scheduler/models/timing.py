"""Timing analysis result models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from scheduler.models.common import MessageId, NodeId, TaskId, frozen_mapping


@dataclass(frozen=True, slots=True)
class NodeTiming:
    """Timing values computed for one task or communication node."""

    ready: float
    start: float
    finish: float


@dataclass(frozen=True)
class TimingAnalysisResult:
    """Output of Algorithm 4."""

    wced: float
    deadline: float
    schedulable: bool
    node_timings: Mapping[NodeId, NodeTiming] = field(default_factory=dict)
    task_timings: Mapping[TaskId, NodeTiming] = field(default_factory=dict)
    message_timings: Mapping[MessageId, NodeTiming] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_timings", frozen_mapping(self.node_timings))
        object.__setattr__(self, "task_timings", frozen_mapping(self.task_timings))
        object.__setattr__(
            self,
            "message_timings",
            frozen_mapping(self.message_timings),
        )
