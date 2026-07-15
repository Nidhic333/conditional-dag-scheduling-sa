"""Graph data models for the original conditional DAG."""

from __future__ import annotations

from dataclasses import dataclass, field

from scheduler.models.common import BranchId, ConditionId, TaskId


@dataclass(frozen=True, slots=True)
class Task:
    """Executable task in the conditional DAG."""

    id: TaskId
    wcet: float
    is_conditional: bool = False


@dataclass(frozen=True, slots=True)
class Edge:
    """Directed dependency edge between two tasks."""

    source: TaskId
    target: TaskId
    condition: ConditionId | None = None


@dataclass(frozen=True, slots=True)
class Branch:
    """Outgoing branch associated with a conditional task."""

    id: BranchId
    conditional_task: TaskId
    condition: ConditionId
    task_ids: tuple[TaskId, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ConditionalDAG:
    """Input application graph used by Algorithms 1-5."""

    tasks: tuple[Task, ...]
    edges: tuple[Edge, ...]
    source_id: TaskId
    sink_id: TaskId
    branches: tuple[Branch, ...] = field(default_factory=tuple)
