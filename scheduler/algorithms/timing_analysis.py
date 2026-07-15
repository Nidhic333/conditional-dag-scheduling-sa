"""Algorithm 4: dependency-aware timing propagation."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Mapping, Protocol

from scheduler.models.common import NodeId, TaskId
from scheduler.models.extended_graph import ExtendedDAG, ExtendedNode, ExtendedNodeKind
from scheduler.models.messages import MessageSlot
from scheduler.models.platform import Platform
from scheduler.models.solution import PriorityAssignment, TaskMapping
from scheduler.models.timing import NodeTiming, TimingAnalysisResult


class TimingAnalyzer(Protocol):
    """Evaluates an already constructed extended DAG."""

    def evaluate(
        self,
        extended_graph: ExtendedDAG,
        platform: Platform,
        mapping: TaskMapping,
        priorities: PriorityAssignment,
        deadline: float,
    ) -> TimingAnalysisResult:
        """Return WCED and schedulability information."""
        ...


class DependencyAwareTimingAnalyzer:
    """Default implementation of Algorithm 4."""

    def evaluate(
        self,
        extended_graph: ExtendedDAG,
        platform: Platform,
        mapping: TaskMapping,
        priorities: PriorityAssignment,
        deadline: float,
    ) -> TimingAnalysisResult:
        """Return WCED and schedulability information for an extended DAG."""
        nodes_by_id = {node.id: node for node in extended_graph.nodes}
        if len(nodes_by_id) != len(extended_graph.nodes):
            raise ValueError("Extended DAG node IDs must be unique.")
        if extended_graph.source_id not in nodes_by_id:
            raise ValueError(f"Unknown source node: {extended_graph.source_id}")
        if extended_graph.sink_id not in nodes_by_id:
            raise ValueError(f"Unknown sink node: {extended_graph.sink_id}")

        predecessors = _predecessors(extended_graph)
        order = _topological_order(extended_graph, priorities)
        node_timings: dict[NodeId, NodeTiming] = {}
        task_timings: dict[TaskId, NodeTiming] = {}
        message_timings: dict[str, NodeTiming] = {}

        for node_id in order:
            node = nodes_by_id[node_id]
            ready = max(
                (node_timings[pred].finish for pred in predecessors.get(node_id, ())),
                default=0,
            )

            if node.kind is ExtendedNodeKind.TASK:
                if node.task_id is None:
                    raise ValueError(f"Task node {node.id} has no task_id.")
                interference = compute_interference(
                    task_id=node.task_id,
                    ready_time=ready,
                    task_timings=task_timings,
                    mapping=mapping,
                    priorities=priorities,
                    task_wcets=extended_graph.task_wcets,
                )
                start = ready + interference
                finish = start + extended_graph.task_wcets[node.task_id]
                timing = NodeTiming(ready=ready, start=start, finish=finish)
                node_timings[node_id] = timing
                task_timings[node.task_id] = timing
                continue

            if node.kind is ExtendedNodeKind.COMMUNICATION:
                if node.message_id is None:
                    raise ValueError(f"Communication node {node.id} has no message_id.")
                delay = compute_communication_delay(
                    message_id=node.message_id,
                    arrival_time=ready,
                    message_slots=extended_graph.message_slots,
                    platform=platform,
                )
                finish = ready + delay
                timing = NodeTiming(ready=ready, start=ready, finish=finish)
                node_timings[node_id] = timing
                message_timings[node.message_id] = timing
                continue

            raise ValueError(f"Unsupported extended node kind: {node.kind}")

        wced = node_timings[extended_graph.sink_id].finish
        return TimingAnalysisResult(
            wced=wced,
            deadline=deadline,
            schedulable=wced <= deadline,
            node_timings=node_timings,
            task_timings=task_timings,
            message_timings=message_timings,
        )


def compute_interference(
    task_id: TaskId,
    ready_time: float,
    task_timings: dict[TaskId, NodeTiming],
    mapping: TaskMapping,
    priorities: PriorityAssignment,
    task_wcets: Mapping[TaskId, float],
) -> float:
    """Compute cumulative WCET interference from higher-priority same-ECU tasks.

    A higher-priority task is considered interfering when dependency-aware
    propagation has already evaluated it and its propagated execution interval
    overlaps this task's ready time. The helper is intentionally isolated so the
    interference model can be refined later without changing Algorithm 4.
    """
    if task_id not in mapping.task_to_ecu:
        raise ValueError(f"Mapping missing task {task_id}.")
    if task_id not in priorities.priority_by_task:
        raise ValueError(f"Priority assignment missing task {task_id}.")

    task_ecu = mapping.task_to_ecu[task_id]
    task_priority = priorities.priority_by_task[task_id]
    interference = 0.0

    for other_task, timing in task_timings.items():
        if mapping.task_to_ecu.get(other_task) != task_ecu:
            continue
        if priorities.priority_by_task.get(other_task, math.inf) >= task_priority:
            continue
        if timing.start <= ready_time < timing.finish:
            interference += task_wcets[other_task]

    return interference


def compute_communication_delay(
    message_id: str,
    arrival_time: float,
    message_slots: Mapping[str, MessageSlot],
    platform: Platform,
) -> float:
    """Compute waiting delay until the next scheduled transmission instant."""
    if platform.communication_cycle_length <= 0:
        raise ValueError("Communication cycle length must be positive.")
    if platform.slots_per_cycle <= 0:
        raise ValueError("At least one communication slot per cycle is required.")
    if message_id not in message_slots:
        raise ValueError(f"Missing message schedule for {message_id}.")

    slot = message_slots[message_id]
    if slot.slot < 1 or slot.slot > platform.slots_per_cycle:
        raise ValueError(f"Message {message_id} has invalid slot {slot.slot}.")

    cycle_length = platform.communication_cycle_length
    slot_offset = (slot.slot - 1) * (cycle_length / platform.slots_per_cycle)
    transmission_time = slot.cycle * cycle_length + slot_offset

    if arrival_time <= transmission_time:
        return transmission_time - arrival_time

    occurrences_late = math.ceil((arrival_time - transmission_time) / cycle_length)
    next_transmission_time = transmission_time + occurrences_late * cycle_length
    return next_transmission_time - arrival_time


def _predecessors(extended_graph: ExtendedDAG) -> dict[NodeId, list[NodeId]]:
    predecessors: dict[NodeId, list[NodeId]] = defaultdict(list)
    for edge in extended_graph.edges:
        predecessors[edge.target].append(edge.source)
    return predecessors


def _successors(extended_graph: ExtendedDAG) -> dict[NodeId, list[NodeId]]:
    successors: dict[NodeId, list[NodeId]] = defaultdict(list)
    for edge in extended_graph.edges:
        successors[edge.source].append(edge.target)
    return successors


def _topological_order(
    extended_graph: ExtendedDAG,
    priorities: PriorityAssignment | None = None,
) -> tuple[NodeId, ...]:
    nodes_by_id = {node.id: node for node in extended_graph.nodes}
    node_ids = {node.id for node in extended_graph.nodes}
    indegree = {node_id: 0 for node_id in node_ids}
    successors = _successors(extended_graph)

    for edge in extended_graph.edges:
        if edge.source not in node_ids or edge.target not in node_ids:
            raise ValueError(f"Extended edge references an unknown node: {edge}")
        indegree[edge.target] += 1

    ready = [node_id for node_id in node_ids if indegree[node_id] == 0]
    order: list[NodeId] = []

    while ready:
        ready.sort(key=lambda node_id: _ready_node_key(node_id, nodes_by_id, priorities))
        node_id = ready.pop(0)
        order.append(node_id)
        for successor in sorted(successors.get(node_id, ())):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)

    if len(order) != len(node_ids):
        raise ValueError("ExtendedDAG must be acyclic.")
    return tuple(order)


def _ready_node_key(
    node_id: NodeId,
    nodes_by_id: Mapping[NodeId, ExtendedNode],
    priorities: PriorityAssignment | None,
) -> tuple[int, float, NodeId]:
    node = nodes_by_id[node_id]
    if node.kind is ExtendedNodeKind.TASK and node.task_id is not None:
        priority = (
            priorities.priority_by_task.get(node.task_id, math.inf)
            if priorities is not None
            else math.inf
        )
        return (0, priority, node_id)
    return (1, math.inf, node_id)
