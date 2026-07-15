"""Shared critical path and critical segment analysis."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Protocol

from scheduler.models.common import BranchId, TaskId
from scheduler.models.graph import Branch, ConditionalDAG


@dataclass(frozen=True, slots=True)
class CriticalPath:
    """Source-to-sink path with its computed critical length."""

    id: str
    task_ids: tuple[TaskId, ...]
    critical_length: float
    sink_eft: float | None = None


@dataclass(frozen=True, slots=True)
class CriticalSegment:
    """Critical segment selected inside one conditional branch."""

    id: str
    branch_id: BranchId
    conditional_task: TaskId
    task_ids: tuple[TaskId, ...]
    critical_length: float


@dataclass(frozen=True, slots=True)
class CriticalAnalysisResult:
    """Reusable critical path and conditional critical segment information."""

    critical_paths: tuple[CriticalPath, ...] = field(default_factory=tuple)
    branch_critical_segments: tuple[CriticalSegment, ...] = field(
        default_factory=tuple,
    )


class CriticalSegmentAnalyzer(Protocol):
    """Computes critical paths and conditional branch critical segments."""

    def analyze(self, graph: ConditionalDAG) -> CriticalAnalysisResult:
        """Analyze the graph and return reusable critical path metadata."""
        ...


class DefaultCriticalSegmentAnalyzer:
    """Default implementation of critical path and segment analysis.

    Branch critical segments are computed independently for each immediate
    branch. ``Branch.task_ids`` is interpreted as the branch body only: it does
    not include the conditional source task or the merge/sink task.
    """

    def analyze(self, graph: ConditionalDAG) -> CriticalAnalysisResult:
        """Analyze critical source-to-sink paths and branch-local segments."""
        tasks_by_id = _tasks_by_id(graph)
        order = _topological_order(graph)
        eft_by_task = _earliest_finish_times(graph, order)

        critical_paths = tuple(
            sorted(
                _enumerate_critical_paths(graph, tasks_by_id, eft_by_task),
                key=lambda path: (
                    path.critical_length,
                    path.sink_eft if path.sink_eft is not None else float("-inf"),
                    len(path.task_ids),
                ),
                reverse=True,
            ),
        )
        branch_critical_segments = tuple(
            _critical_segment_for_branch(graph, branch, tasks_by_id)
            for branch in graph.branches
        )

        return CriticalAnalysisResult(
            critical_paths=critical_paths,
            branch_critical_segments=branch_critical_segments,
        )


def _tasks_by_id(graph: ConditionalDAG) -> dict[TaskId, float]:
    task_wcets = {task.id: task.wcet for task in graph.tasks}
    if len(task_wcets) != len(graph.tasks):
        raise ValueError("Task IDs must be unique.")
    if graph.source_id not in task_wcets:
        raise ValueError(f"Unknown source task: {graph.source_id}")
    if graph.sink_id not in task_wcets:
        raise ValueError(f"Unknown sink task: {graph.sink_id}")
    return task_wcets


def _successors(graph: ConditionalDAG) -> dict[TaskId, list[TaskId]]:
    successors: dict[TaskId, list[TaskId]] = defaultdict(list)
    for edge in graph.edges:
        successors[edge.source].append(edge.target)
    return successors


def _predecessors(graph: ConditionalDAG) -> dict[TaskId, list[TaskId]]:
    predecessors: dict[TaskId, list[TaskId]] = defaultdict(list)
    for edge in graph.edges:
        predecessors[edge.target].append(edge.source)
    return predecessors


def _topological_order(graph: ConditionalDAG) -> tuple[TaskId, ...]:
    task_ids = {task.id for task in graph.tasks}
    indegree = {task_id: 0 for task_id in task_ids}
    successors = _successors(graph)

    for edge in graph.edges:
        if edge.source not in task_ids or edge.target not in task_ids:
            raise ValueError(f"Edge references an unknown task: {edge}")
        indegree[edge.target] += 1

    ready = deque(task_id for task_id in sorted(task_ids) if indegree[task_id] == 0)
    order: list[TaskId] = []

    while ready:
        task_id = ready.popleft()
        order.append(task_id)
        for successor in sorted(successors.get(task_id, ())):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)

    if len(order) != len(task_ids):
        raise ValueError("ConditionalDAG must be acyclic.")
    return tuple(order)


def _earliest_finish_times(
    graph: ConditionalDAG,
    topological_order: tuple[TaskId, ...],
) -> dict[TaskId, float]:
    wcet_by_task = _tasks_by_id(graph)
    predecessors = _predecessors(graph)
    eft_by_task: dict[TaskId, float] = {}

    for task_id in topological_order:
        est = max(
            (eft_by_task[pred] for pred in predecessors.get(task_id, ())),
            default=0,
        )
        eft_by_task[task_id] = est + wcet_by_task[task_id]

    return eft_by_task


def _enumerate_critical_paths(
    graph: ConditionalDAG,
    wcet_by_task: dict[TaskId, float],
    eft_by_task: dict[TaskId, float],
) -> list[CriticalPath]:
    successors = _successors(graph)
    paths: list[CriticalPath] = []

    def visit(task_id: TaskId, path: list[TaskId]) -> None:
        if task_id == graph.sink_id:
            task_ids = tuple(path)
            paths.append(
                CriticalPath(
                    id=f"path_{len(paths) + 1}",
                    task_ids=task_ids,
                    critical_length=sum(wcet_by_task[task] for task in task_ids),
                    sink_eft=eft_by_task[task_id],
                ),
            )
            return

        for successor in sorted(successors.get(task_id, ())):
            visit(successor, [*path, successor])

    visit(graph.source_id, [graph.source_id])
    return paths


def _critical_segment_for_branch(
    graph: ConditionalDAG,
    branch: Branch,
    wcet_by_task: dict[TaskId, float],
) -> CriticalSegment:
    branch_tasks = set(branch.task_ids)
    for task_id in branch_tasks:
        if task_id not in wcet_by_task:
            raise ValueError(f"Branch {branch.id} references unknown task {task_id}.")

    if not branch.task_ids:
        return CriticalSegment(
            id=f"cs_{branch.id}",
            branch_id=branch.id,
            conditional_task=branch.conditional_task,
            task_ids=(),
            critical_length=0,
        )

    branch_successors: dict[TaskId, list[TaskId]] = defaultdict(list)
    branch_predecessors: dict[TaskId, list[TaskId]] = defaultdict(list)
    for edge in graph.edges:
        if edge.source in branch_tasks and edge.target in branch_tasks:
            branch_successors[edge.source].append(edge.target)
            branch_predecessors[edge.target].append(edge.source)

    sources = [
        task_id for task_id in branch.task_ids if not branch_predecessors.get(task_id)
    ]
    sinks = {
        task_id for task_id in branch.task_ids if not branch_successors.get(task_id)
    }

    best_path: tuple[TaskId, ...] = ()
    best_length = float("-inf")

    def visit(task_id: TaskId, path: list[TaskId]) -> None:
        nonlocal best_length, best_path
        if task_id in sinks:
            candidate = tuple(path)
            candidate_length = sum(wcet_by_task[task] for task in candidate)
            if (
                candidate_length > best_length
                or (
                    candidate_length == best_length
                    and len(candidate) > len(best_path)
                )
            ):
                best_length = candidate_length
                best_path = candidate
            return

        for successor in sorted(branch_successors.get(task_id, ())):
            visit(successor, [*path, successor])

    for source in sources:
        visit(source, [source])

    return CriticalSegment(
        id=f"cs_{branch.id}",
        branch_id=branch.id,
        conditional_task=branch.conditional_task,
        task_ids=best_path,
        critical_length=best_length,
    )
