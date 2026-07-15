"""Message analysis shared by Algorithm 3 and dependency rebuilding."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Mapping, Protocol

from scheduler.models.common import BranchId, MessageId, TaskId, frozen_mapping
from scheduler.models.graph import Branch, ConditionalDAG
from scheduler.models.messages import (
    ConditionalMultiplexingSet,
    Message,
    MessageWindow,
)
from scheduler.models.platform import Platform
from scheduler.models.solution import PriorityAssignment, TaskMapping


@dataclass(frozen=True)
class MessageAnalysisResult:
    """Effective message metadata required by message scheduling."""

    potential_messages: tuple[Message, ...] = field(default_factory=tuple)
    effective_messages: tuple[Message, ...] = field(default_factory=tuple)
    multiplexing_sets: tuple[ConditionalMultiplexingSet, ...] = field(
        default_factory=tuple,
    )
    windows: Mapping[MessageId, MessageWindow] = field(default_factory=dict)
    branch_by_message: Mapping[MessageId, BranchId] = field(default_factory=dict)
    conditional_source_by_message: Mapping[MessageId, TaskId] = field(
        default_factory=dict,
    )
    distance_from_conditional_source: Mapping[MessageId, int] = field(
        default_factory=dict,
    )
    source_topological_order: Mapping[MessageId, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "windows", frozen_mapping(self.windows))
        object.__setattr__(
            self,
            "branch_by_message",
            frozen_mapping(self.branch_by_message),
        )
        object.__setattr__(
            self,
            "conditional_source_by_message",
            frozen_mapping(self.conditional_source_by_message),
        )
        object.__setattr__(
            self,
            "distance_from_conditional_source",
            frozen_mapping(self.distance_from_conditional_source),
        )
        object.__setattr__(
            self,
            "source_topological_order",
            frozen_mapping(self.source_topological_order),
        )


class MessageAnalyzer(Protocol):
    """Builds effective messages, multiplexing sets, and message windows."""

    def analyze(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        mapping: TaskMapping,
        priorities: PriorityAssignment,
    ) -> MessageAnalysisResult:
        """Return message metadata used by Algorithm 3."""
        ...


class DefaultMessageAnalyzer:
    """Default message analysis for Algorithm 3.

    The paper contains an inconsistency in the potential/effective message
    wording. This implementation uses all DAG dependency edges as potential
    messages, then filters effective messages to inter-ECU edges.

    EG is computed from graph-only EFT values. LG is delegated to
    ``latest_completion_time_by_task`` so Phase 5 can replace the placeholder
    without changing Algorithm 3.
    """

    def analyze(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        mapping: TaskMapping,
        priorities: PriorityAssignment,
    ) -> MessageAnalysisResult:
        """Return effective messages, multiplexing sets, and message windows."""
        del priorities
        _validate_platform(platform)
        task_wcets = _task_wcets_by_id(graph)
        _validate_mapping(mapping, task_wcets)

        order = _topological_order(graph)
        order_index = {task_id: index for index, task_id in enumerate(order)}
        eft_by_task = _earliest_finish_times(graph, order, task_wcets)
        lft_by_task = latest_completion_time_by_task(graph, eft_by_task)

        potential_messages = tuple(
            Message(
                id=message_id(edge.source, edge.target),
                source_task=edge.source,
                target_task=edge.target,
            )
            for edge in graph.edges
        )
        effective_messages = tuple(
            message
            for message in potential_messages
            if mapping.task_to_ecu[message.source_task]
            != mapping.task_to_ecu[message.target_task]
        )
        effective_by_id = {message.id: message for message in effective_messages}

        branch_by_message = _branch_by_message(graph, effective_by_id)
        conditional_source_by_message = {
            message_id_: _branch_by_id(graph)[branch_id].conditional_task
            for message_id_, branch_id in branch_by_message.items()
        }
        distance_from_conditional_source = (
            _distance_from_conditional_source_by_message(
                graph,
                effective_by_id,
                branch_by_message,
            )
        )
        source_topological_order = {
            message.id: order_index[message.source_task]
            for message in effective_messages
        }

        multiplexing_sets = _multiplexing_sets(
            graph,
            effective_by_id,
            branch_by_message,
            order_index,
        )
        windows = {
            message.id: _message_window(
                message,
                platform.communication_cycle_length,
                eft_by_task,
                lft_by_task,
            )
            for message in effective_messages
        }

        return MessageAnalysisResult(
            potential_messages=potential_messages,
            effective_messages=effective_messages,
            multiplexing_sets=multiplexing_sets,
            windows=windows,
            branch_by_message=branch_by_message,
            conditional_source_by_message=conditional_source_by_message,
            distance_from_conditional_source=distance_from_conditional_source,
            source_topological_order=source_topological_order,
        )


def message_id(source_task: TaskId, target_task: TaskId) -> MessageId:
    """Return the descriptive message ID required for Phase 4."""
    return f"{source_task}->{target_task}"


def latest_completion_time_by_task(
    graph: ConditionalDAG,
    earliest_finish_by_task: Mapping[TaskId, float],
) -> dict[TaskId, float]:
    """Placeholder LG source for Algorithm 3.

    Phase 5 can replace this helper with values derived from timing analysis.
    The current placeholder returns graph-based EFT values unchanged while
    keeping the LG computation isolated from the scheduling algorithm.
    """
    del graph
    return dict(earliest_finish_by_task)


def _validate_platform(platform: Platform) -> None:
    if platform.communication_cycle_length <= 0:
        raise ValueError("Communication cycle length must be positive.")
    if platform.slots_per_cycle <= 0:
        raise ValueError("At least one communication slot per cycle is required.")


def _task_wcets_by_id(graph: ConditionalDAG) -> dict[TaskId, float]:
    task_wcets = {task.id: task.wcet for task in graph.tasks}
    if len(task_wcets) != len(graph.tasks):
        raise ValueError("Task IDs must be unique.")
    return task_wcets


def _validate_mapping(
    mapping: TaskMapping,
    task_wcets: dict[TaskId, float],
) -> None:
    missing_tasks = set(task_wcets) - set(mapping.task_to_ecu)
    unknown_tasks = set(mapping.task_to_ecu) - set(task_wcets)
    if missing_tasks:
        raise ValueError(f"Mapping is missing tasks: {sorted(missing_tasks)}")
    if unknown_tasks:
        raise ValueError(f"Mapping references unknown tasks: {sorted(unknown_tasks)}")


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
    task_wcets: dict[TaskId, float],
) -> dict[TaskId, float]:
    predecessors = _predecessors(graph)
    eft_by_task: dict[TaskId, float] = {}

    for task_id in topological_order:
        est = max(
            (eft_by_task[pred] for pred in predecessors.get(task_id, ())),
            default=0,
        )
        eft_by_task[task_id] = est + task_wcets[task_id]

    return eft_by_task


def _message_window(
    message: Message,
    cycle_length: float,
    earliest_finish_by_task: Mapping[TaskId, float],
    latest_finish_by_task: Mapping[TaskId, float],
) -> MessageWindow:
    earliest_cycle = math.ceil(earliest_finish_by_task[message.source_task] / cycle_length)
    latest_cycle = math.ceil(latest_finish_by_task[message.source_task] / cycle_length)
    return MessageWindow(
        earliest_cycle=earliest_cycle,
        latest_cycle=max(earliest_cycle, latest_cycle),
    )


def _branch_by_id(graph: ConditionalDAG) -> dict[BranchId, Branch]:
    return {branch.id: branch for branch in graph.branches}


def _branch_by_message(
    graph: ConditionalDAG,
    effective_by_id: Mapping[MessageId, Message],
) -> dict[MessageId, BranchId]:
    branch_for_message: dict[MessageId, BranchId] = {}
    for branch in graph.branches:
        branch_tasks = set(branch.task_ids)
        for message in effective_by_id.values():
            if (
                message.source_task in branch_tasks
                or message.target_task in branch_tasks
            ):
                branch_for_message[message.id] = branch.id
    return branch_for_message


def _distance_from_conditional_source_by_message(
    graph: ConditionalDAG,
    effective_by_id: Mapping[MessageId, Message],
    branch_by_message: Mapping[MessageId, BranchId],
) -> dict[MessageId, int]:
    branches = _branch_by_id(graph)
    result: dict[MessageId, int] = {}
    for message_id_, branch_id in branch_by_message.items():
        message = effective_by_id[message_id_]
        conditional_task = branches[branch_id].conditional_task
        result[message_id_] = _shortest_edge_distance(
            graph,
            conditional_task,
            message.source_task,
        )
    return result


def _shortest_edge_distance(
    graph: ConditionalDAG,
    source: TaskId,
    target: TaskId,
) -> int:
    if source == target:
        return 0

    successors = _successors(graph)
    queue: deque[tuple[TaskId, int]] = deque([(source, 0)])
    visited = {source}

    while queue:
        task_id, distance = queue.popleft()
        for successor in successors.get(task_id, ()):
            if successor == target:
                return distance + 1
            if successor not in visited:
                visited.add(successor)
                queue.append((successor, distance + 1))

    raise ValueError(f"No path exists from {source} to {target}.")


def _multiplexing_sets(
    graph: ConditionalDAG,
    effective_by_id: Mapping[MessageId, Message],
    branch_by_message: Mapping[MessageId, BranchId],
    order_index: Mapping[TaskId, int],
) -> tuple[ConditionalMultiplexingSet, ...]:
    mux_sets: list[ConditionalMultiplexingSet] = []

    for conditional_task in sorted({branch.conditional_task for branch in graph.branches}):
        branches = [
            branch
            for branch in graph.branches
            if branch.conditional_task == conditional_task
        ]
        branch_sequences = [
            _branch_effective_message_sequence(
                branch,
                effective_by_id,
                branch_by_message,
                order_index,
            )
            for branch in branches
        ]
        max_length = max((len(sequence) for sequence in branch_sequences), default=0)
        for position in range(max_length):
            message_ids = tuple(
                sequence[position]
                for sequence in branch_sequences
                if position < len(sequence)
            )
            if len(message_ids) > 1:
                mux_sets.append(
                    ConditionalMultiplexingSet(
                        id=f"mux_{conditional_task}_{position + 1}",
                        message_ids=message_ids,
                    )
                )

    return tuple(mux_sets)


def _branch_effective_message_sequence(
    branch: Branch,
    effective_by_id: Mapping[MessageId, Message],
    branch_by_message: Mapping[MessageId, BranchId],
    order_index: Mapping[TaskId, int],
) -> tuple[MessageId, ...]:
    message_ids = [
        message_id_
        for message_id_, mapped_branch_id in branch_by_message.items()
        if mapped_branch_id == branch.id and message_id_ in effective_by_id
    ]
    return tuple(
        sorted(
            message_ids,
            key=lambda message_id_: (
                order_index[effective_by_id[message_id_].source_task],
                order_index[effective_by_id[message_id_].target_task],
                message_id_,
            ),
        )
    )
