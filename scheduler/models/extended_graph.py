"""Extended DAG models used by dependency-aware timing propagation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Mapping

from scheduler.models.common import MessageId, NodeId, TaskId, frozen_mapping
from scheduler.models.messages import MessageSlot


class ExtendedNodeKind(Enum):
    """Type of node in the extended DAG."""

    TASK = auto()
    COMMUNICATION = auto()


@dataclass(frozen=True, slots=True)
class ExtendedNode:
    """Node in an extended DAG, either a task or inserted communication node."""

    id: NodeId
    kind: ExtendedNodeKind
    task_id: TaskId | None = None
    message_id: MessageId | None = None


@dataclass(frozen=True, slots=True)
class ExtendedEdge:
    """Directed dependency edge in the extended DAG."""

    source: NodeId
    target: NodeId


@dataclass(frozen=True)
class ExtendedDAG:
    """DAG obtained by inserting communication nodes for inter-ECU edges."""

    nodes: tuple[ExtendedNode, ...]
    edges: tuple[ExtendedEdge, ...]
    source_id: NodeId
    sink_id: NodeId
    task_wcets: Mapping[TaskId, float] = field(default_factory=dict)
    message_slots: Mapping[MessageId, MessageSlot] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_wcets", frozen_mapping(self.task_wcets))
        object.__setattr__(self, "message_slots", frozen_mapping(self.message_slots))
