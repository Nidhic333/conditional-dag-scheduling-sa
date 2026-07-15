"""Small DAG fixtures used by Phase 2 tests and demonstrations."""

from __future__ import annotations

from scheduler.models.graph import Branch, ConditionalDAG, Edge, Task
from scheduler.models.platform import ECU, Platform


def two_path_dag() -> ConditionalDAG:
    """Return a simple source-to-sink DAG with two critical paths."""
    return ConditionalDAG(
        tasks=(
            Task("S", 1),
            Task("A", 10),
            Task("B", 5),
            Task("Z", 1),
        ),
        edges=(
            Edge("S", "A"),
            Edge("A", "Z"),
            Edge("S", "B"),
            Edge("B", "Z"),
        ),
        source_id="S",
        sink_id="Z",
    )


def conditional_branch_dag() -> ConditionalDAG:
    """Return a conditional DAG with immediate sibling branches."""
    return ConditionalDAG(
        tasks=(
            Task("S", 1),
            Task("C", 1, is_conditional=True),
            Task("A1", 5),
            Task("A2", 4),
            Task("A_extra", 1),
            Task("B1", 2),
            Task("B2", 10),
            Task("M", 1),
            Task("Z", 1),
        ),
        edges=(
            Edge("S", "C"),
            Edge("C", "A1", condition="a"),
            Edge("A1", "A2"),
            Edge("A2", "M"),
            Edge("C", "A_extra", condition="a"),
            Edge("A_extra", "M"),
            Edge("C", "B1", condition="b"),
            Edge("B1", "B2"),
            Edge("B2", "M"),
            Edge("M", "Z"),
        ),
        source_id="S",
        sink_id="Z",
        branches=(
            Branch(
                id="branch_a",
                conditional_task="C",
                condition="a",
                task_ids=("A1", "A2", "A_extra"),
            ),
            Branch(
                id="branch_b",
                conditional_task="C",
                condition="b",
                task_ids=("B1", "B2"),
            ),
        ),
    )


def two_ecu_platform() -> Platform:
    """Return a deterministic two-ECU platform."""
    return Platform(
        ecus=(ECU("ECU1"), ECU("ECU2")),
        communication_cycle_length=10,
        slots_per_cycle=4,
    )
