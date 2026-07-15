"""Extended DAG construction for Algorithm 4."""

from __future__ import annotations

from typing import Protocol

from scheduler.analysis.message_analysis import message_id
from scheduler.models.extended_graph import (
    ExtendedDAG,
    ExtendedEdge,
    ExtendedNode,
    ExtendedNodeKind,
)
from scheduler.models.graph import ConditionalDAG
from scheduler.models.messages import MessageSchedule
from scheduler.models.solution import TaskMapping


class ExtendedDAGBuilder(Protocol):
    """Constructs the extended DAG used by Algorithm 4."""

    def build(
        self,
        graph: ConditionalDAG,
        mapping: TaskMapping,
        message_schedule: MessageSchedule,
    ) -> ExtendedDAG:
        """Return an extended DAG with communication nodes inserted."""
        ...


class DefaultExtendedDAGBuilder:
    """Builds an extended DAG by inserting communication nodes for inter-ECU edges."""

    def build(
        self,
        graph: ConditionalDAG,
        mapping: TaskMapping,
        message_schedule: MessageSchedule,
    ) -> ExtendedDAG:
        """Return an extended DAG with one communication node per inter-ECU edge."""
        task_wcets = {task.id: task.wcet for task in graph.tasks}
        if len(task_wcets) != len(graph.tasks):
            raise ValueError("Task IDs must be unique.")

        missing_tasks = set(task_wcets) - set(mapping.task_to_ecu)
        if missing_tasks:
            raise ValueError(f"Mapping is missing tasks: {sorted(missing_tasks)}")

        nodes = [
            ExtendedNode(
                id=task.id,
                kind=ExtendedNodeKind.TASK,
                task_id=task.id,
            )
            for task in graph.tasks
        ]
        edges: list[ExtendedEdge] = []

        for edge in graph.edges:
            if edge.source not in task_wcets or edge.target not in task_wcets:
                raise ValueError(f"Edge references an unknown task: {edge}")

            if mapping.task_to_ecu[edge.source] == mapping.task_to_ecu[edge.target]:
                edges.append(ExtendedEdge(source=edge.source, target=edge.target))
                continue

            msg_id = message_id(edge.source, edge.target)
            if msg_id not in message_schedule.assignments:
                raise ValueError(f"Missing message schedule for inter-ECU edge {msg_id}.")

            communication_node_id = f"comm:{msg_id}"
            nodes.append(
                ExtendedNode(
                    id=communication_node_id,
                    kind=ExtendedNodeKind.COMMUNICATION,
                    message_id=msg_id,
                )
            )
            edges.append(ExtendedEdge(source=edge.source, target=communication_node_id))
            edges.append(ExtendedEdge(source=communication_node_id, target=edge.target))

        return ExtendedDAG(
            nodes=tuple(nodes),
            edges=tuple(edges),
            source_id=graph.source_id,
            sink_id=graph.sink_id,
            task_wcets=task_wcets,
            message_slots=message_schedule.assignments,
        )
