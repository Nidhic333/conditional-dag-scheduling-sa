"""
Figure 2 Conditional DAG from the paper.

This graph is used as the primary benchmark for the scheduling framework.
"""

from scheduler.models.graph import Task, Edge, Branch, ConditionalDAG


def build_figure2() -> ConditionalDAG:
    tasks = (
        Task("Source", 0),

        Task("T1", 3),
        Task("T2", 6),

        Task("C1", 1, is_conditional=True),

        Task("T3", 8),
        Task("T4", 8),
        Task("T5", 8),

        Task("T6", 10),
        Task("T7", 10),

        Task("J1", 0),

        Task("T8", 12),

        Task("C2", 2, is_conditional=True),

        Task("T9", 8),

        Task("T10", 4),
        Task("T11", 6),

        Task("J2", 0),

        Task("T12", 12),

        Task("Sink", 0),
    )

    edges = (

        Edge("Source", "T1"),
        Edge("Source", "T2"),

        Edge("T1", "C1"),
        Edge("T2", "C1"),

        # Branch 1
        Edge("C1", "T3", "B1"),
        Edge("T3", "T4", "B1"),
        Edge("T4", "T5", "B1"),
        Edge("T5", "J1", "B1"),

        # Branch 2
        Edge("C1", "T6", "B2"),
        Edge("T6", "T7", "B2"),
        Edge("T7", "J1", "B2"),

        Edge("J1", "T8"),
        Edge("T8", "C2"),

        # Branch 3
        Edge("C2", "T9", "B3"),
        Edge("T9", "J2", "B3"),

        # Branch 4
        Edge("C2", "T10", "B4"),
        Edge("T10", "T11", "B4"),
        Edge("T11", "J2", "B4"),

        Edge("J2", "T12"),
        Edge("T12", "Sink"),
    )

    branches = (

        Branch(
            id="B1",
            conditional_task="C1",
            condition="B1",
            task_ids=("T3", "T4", "T5"),
        ),

        Branch(
            id="B2",
            conditional_task="C1",
            condition="B2",
            task_ids=("T6", "T7"),
        ),

        Branch(
            id="B3",
            conditional_task="C2",
            condition="B3",
            task_ids=("T9",),
        ),

        Branch(
            id="B4",
            conditional_task="C2",
            condition="B4",
            task_ids=("T10", "T11"),
        ),
    )

    return ConditionalDAG(
        tasks=tasks,
        edges=edges,
        source_id="Source",
        sink_id="Sink",
        branches=branches,
    )