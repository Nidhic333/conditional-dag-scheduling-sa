"""Algorithm 2: distance-based task priority assignment."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Protocol

from scheduler.models.common import ECUId, TaskId
from scheduler.models.graph import ConditionalDAG
from scheduler.models.solution import PriorityAssignment, TaskMapping


class PriorityAssignmentAlgorithm(Protocol):
    """Generates P, the task priority assignment."""

    def generate(
        self,
        graph: ConditionalDAG,
        mapping: TaskMapping,
    ) -> PriorityAssignment:
        """Generate priorities for all mapped tasks."""
        ...


class DistanceBasedPriorityAssignmentAlgorithm:
    """Default implementation of Algorithm 2.

    Distance-to-Exit is defined as the number of edges on the longest path from
    a task to ``graph.sink_id``. This distance is independent of WCET; WCET is
    used only as the secondary sorting key when two tasks on the same ECU have
    the same Distance-to-Exit.
    """

    def generate(
        self,
        graph: ConditionalDAG,
        mapping: TaskMapping,
    ) -> PriorityAssignment:
        """Assign unique priorities within each ECU."""
        task_wcets = _task_wcets_by_id(graph)
        _validate_mapping(mapping, task_wcets)

        tasks_by_ecu = _collect_tasks_by_ecu(mapping)
        distances = _distance_to_exit_by_task(graph)
        priorities: dict[TaskId, int] = {}

        for _ecu_id, task_ids in sorted(tasks_by_ecu.items()):
            sorted_tasks = sorted(
                task_ids,
                key=lambda task_id: (distances[task_id], task_wcets[task_id]),
                reverse=True,
            )
            for priority, task_id in enumerate(sorted_tasks, start=1):
                priorities[task_id] = priority

        return PriorityAssignment(priorities)


def _task_wcets_by_id(graph: ConditionalDAG) -> dict[TaskId, float]:
    task_wcets = {task.id: task.wcet for task in graph.tasks}
    if len(task_wcets) != len(graph.tasks):
        raise ValueError("Task IDs must be unique.")
    if graph.sink_id not in task_wcets:
        raise ValueError(f"Unknown sink task: {graph.sink_id}")
    return task_wcets


def _validate_mapping(
    mapping: TaskMapping,
    task_wcets: dict[TaskId, float],
) -> None:
    unknown_tasks = set(mapping.task_to_ecu) - set(task_wcets)
    if unknown_tasks:
        raise ValueError(f"Mapping references unknown tasks: {sorted(unknown_tasks)}")


def _collect_tasks_by_ecu(mapping: TaskMapping) -> dict[ECUId, list[TaskId]]:
    tasks_by_ecu: dict[ECUId, list[TaskId]] = defaultdict(list)
    for task_id, ecu_id in mapping.task_to_ecu.items():
        tasks_by_ecu[ecu_id].append(task_id)
    return tasks_by_ecu


def _successors(graph: ConditionalDAG) -> dict[TaskId, list[TaskId]]:
    successors: dict[TaskId, list[TaskId]] = defaultdict(list)
    for edge in graph.edges:
        successors[edge.source].append(edge.target)
    return successors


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


def _distance_to_exit_by_task(graph: ConditionalDAG) -> dict[TaskId, int]:
    successors = _successors(graph)
    distances: dict[TaskId, int] = {graph.sink_id: 0}

    for task_id in reversed(_topological_order(graph)):
        if task_id == graph.sink_id:
            continue

        successor_distances = [
            distances[successor]
            for successor in successors.get(task_id, ())
            if successor in distances
        ]
        if successor_distances:
            distances[task_id] = 1 + max(successor_distances)

    missing = {task.id for task in graph.tasks} - set(distances)
    if missing:
        raise ValueError(
            "Every task must have at least one path to the exit node; "
            f"missing tasks: {sorted(missing)}"
        )

    return distances
