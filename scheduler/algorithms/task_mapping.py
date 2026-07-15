"""Algorithm 1: critical-path and critical-segment-based task mapping."""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from scheduler.analysis.critical_segments import CriticalAnalysisResult, CriticalSegment
from scheduler.models.common import BranchId, ECUId, TaskId
from scheduler.models.graph import Branch, ConditionalDAG
from scheduler.models.platform import Platform
from scheduler.models.solution import TaskMapping


class TaskMappingAlgorithm(Protocol):
    """Generates M, the task-to-ECU mapping."""

    def generate(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        critical_analysis: CriticalAnalysisResult,
    ) -> TaskMapping:
        """Generate a task mapping for the given graph and platform."""
        ...


class CriticalPathTaskMappingAlgorithm:
    """Default implementation of Algorithm 1.

    The least-loaded ECU is the ECU with the smallest sum of WCET values of
    currently assigned tasks. Ties are resolved by platform ECU order.
    """

    def generate(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        critical_analysis: CriticalAnalysisResult,
    ) -> TaskMapping:
        """Generate a task-to-ECU mapping using Algorithm 1."""
        if not platform.ecus:
            raise ValueError("At least one ECU is required.")

        task_wcets = {task.id: task.wcet for task in graph.tasks}
        if len(task_wcets) != len(graph.tasks):
            raise ValueError("Task IDs must be unique.")

        ecu_ids = tuple(ecu.id for ecu in platform.ecus)
        assignment: dict[TaskId, ECUId] = {}
        current_ecu_index = 0

        branch_by_id = {branch.id: branch for branch in graph.branches}
        branch_ids_by_task = _branch_ids_by_task(graph)
        segments_by_branch = {
            segment.branch_id: segment
            for segment in critical_analysis.branch_critical_segments
        }

        for path in critical_analysis.critical_paths:
            current_ecu = ecu_ids[current_ecu_index]
            _assign_unassigned(path.task_ids, current_ecu, assignment)

            immediate_conditional_tasks = _conditional_tasks_on_path(
                path.task_ids,
                branch_ids_by_task,
                branch_by_id,
            )
            for conditional_task in sorted(immediate_conditional_tasks):
                for segment in _sibling_segments(
                    conditional_task,
                    graph,
                    segments_by_branch,
                ):
                    _assign_unassigned(segment.task_ids, current_ecu, assignment)

            current_ecu_index = (current_ecu_index + 1) % len(ecu_ids)

        for task_id in task_wcets:
            if task_id not in assignment:
                least_loaded_ecu = _least_loaded_ecu(ecu_ids, assignment, task_wcets)
                assignment[task_id] = least_loaded_ecu

        return TaskMapping(assignment)


def _assign_unassigned(
    task_ids: tuple[TaskId, ...],
    ecu_id: ECUId,
    assignment: dict[TaskId, ECUId],
) -> None:
    for task_id in task_ids:
        assignment.setdefault(task_id, ecu_id)


def _branch_ids_by_task(graph: ConditionalDAG) -> dict[TaskId, tuple[BranchId, ...]]:
    branch_ids: dict[TaskId, list[BranchId]] = defaultdict(list)
    for branch in graph.branches:
        for task_id in branch.task_ids:
            branch_ids[task_id].append(branch.id)
    return {task_id: tuple(ids) for task_id, ids in branch_ids.items()}


def _conditional_tasks_on_path(
    path_task_ids: tuple[TaskId, ...],
    branch_ids_by_task: dict[TaskId, tuple[BranchId, ...]],
    branch_by_id: dict[BranchId, Branch],
) -> set[TaskId]:
    conditional_tasks: set[TaskId] = set()
    for task_id in path_task_ids:
        for branch_id in branch_ids_by_task.get(task_id, ()):
            branch = branch_by_id[branch_id]
            conditional_tasks.add(branch.conditional_task)
    return conditional_tasks


def _sibling_segments(
    conditional_task: TaskId,
    graph: ConditionalDAG,
    segments_by_branch: dict[BranchId, CriticalSegment],
) -> tuple[CriticalSegment, ...]:
    return tuple(
        segments_by_branch[branch.id]
        for branch in graph.branches
        if branch.conditional_task == conditional_task
        and branch.id in segments_by_branch
    )


def _least_loaded_ecu(
    ecu_ids: tuple[ECUId, ...],
    assignment: dict[TaskId, ECUId],
    task_wcets: dict[TaskId, float],
) -> ECUId:
    loads = {ecu_id: 0.0 for ecu_id in ecu_ids}
    for task_id, ecu_id in assignment.items():
        loads[ecu_id] += task_wcets[task_id]
    return min(ecu_ids, key=lambda ecu_id: loads[ecu_id])
