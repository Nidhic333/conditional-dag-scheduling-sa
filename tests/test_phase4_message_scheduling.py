"""Tests for Phase 4: conditional message scheduling."""

from __future__ import annotations

import unittest

from scheduler.algorithms.message_scheduling import ConditionalMessageSchedulingAlgorithm
from scheduler.algorithms.priority_assignment import (
    DistanceBasedPriorityAssignmentAlgorithm,
)
from scheduler.algorithms.task_mapping import CriticalPathTaskMappingAlgorithm
from scheduler.analysis.critical_segments import DefaultCriticalSegmentAnalyzer
from scheduler.analysis.message_analysis import (
    DefaultMessageAnalyzer,
    MessageAnalysisResult,
)
from scheduler.models.graph import Branch, ConditionalDAG, Edge, Task
from scheduler.models.messages import (
    ConditionalMultiplexingSet,
    Message,
    MessageSchedule,
    MessageWindow,
)
from scheduler.models.platform import ECU, Platform
from scheduler.models.solution import PriorityAssignment, Solution, TaskMapping
from scheduler.optimization.change import ScheduleChange
from scheduler.pipeline.scheduling_pipeline import DefaultSchedulingPipeline


def message_test_dag() -> ConditionalDAG:
    """Return a small DAG with mutually exclusive conditional branches."""
    return ConditionalDAG(
        tasks=(
            Task("S", 1),
            Task("C", 1, is_conditional=True),
            Task("A1", 2),
            Task("A2", 1),
            Task("B1", 2),
            Task("B2", 1),
            Task("M", 1),
            Task("Z", 1),
        ),
        edges=(
            Edge("S", "C"),
            Edge("C", "A1", condition="a"),
            Edge("A1", "A2"),
            Edge("A2", "M"),
            Edge("C", "B1", condition="b"),
            Edge("B1", "B2"),
            Edge("B2", "M"),
            Edge("M", "Z"),
        ),
        source_id="S",
        sink_id="Z",
        branches=(
            Branch("branch_a", "C", "a", ("A1", "A2")),
            Branch("branch_b", "C", "b", ("B1", "B2")),
        ),
    )


def message_test_platform(slots: int = 3) -> Platform:
    """Return a platform suitable for message scheduling tests."""
    return Platform(
        ecus=(ECU("ECU1"), ECU("ECU2"), ECU("ECU3")),
        communication_cycle_length=2,
        slots_per_cycle=slots,
    )


class Phase4MessageSchedulingTests(unittest.TestCase):
    """Unit tests for message analysis, Algorithm 3, and pipeline integration."""

    def test_message_analyzer_builds_potential_effective_messages_and_windows(self) -> None:
        graph = message_test_dag()
        platform = message_test_platform()
        mapping = TaskMapping(
            {
                "S": "ECU1",
                "C": "ECU1",
                "A1": "ECU2",
                "A2": "ECU2",
                "B1": "ECU3",
                "B2": "ECU3",
                "M": "ECU1",
                "Z": "ECU1",
            }
        )
        priorities = PriorityAssignment({task.id: 1 for task in graph.tasks})

        analysis = DefaultMessageAnalyzer().analyze(
            graph,
            platform,
            mapping,
            priorities,
        )

        self.assertEqual(
            [message.id for message in analysis.potential_messages],
            [
                "S->C",
                "C->A1",
                "A1->A2",
                "A2->M",
                "C->B1",
                "B1->B2",
                "B2->M",
                "M->Z",
            ],
        )
        self.assertEqual(
            [message.id for message in analysis.effective_messages],
            ["C->A1", "A2->M", "C->B1", "B2->M"],
        )
        self.assertEqual(analysis.windows["C->A1"], MessageWindow(1, 1))
        self.assertEqual(analysis.branch_by_message["C->A1"], "branch_a")
        self.assertEqual(analysis.distance_from_conditional_source["C->A1"], 0)

    def test_message_analyzer_constructs_conditional_multiplexing_sets(self) -> None:
        graph = message_test_dag()
        platform = message_test_platform()
        mapping = TaskMapping(
            {
                "S": "ECU1",
                "C": "ECU1",
                "A1": "ECU2",
                "A2": "ECU2",
                "B1": "ECU3",
                "B2": "ECU3",
                "M": "ECU1",
                "Z": "ECU1",
            }
        )
        priorities = PriorityAssignment({task.id: 1 for task in graph.tasks})

        analysis = DefaultMessageAnalyzer().analyze(
            graph,
            platform,
            mapping,
            priorities,
        )

        self.assertEqual(
            [mux.message_ids for mux in analysis.multiplexing_sets],
            [("C->A1", "C->B1"), ("A2->M", "B2->M")],
        )

    def test_scheduler_assigns_mux_messages_to_same_slot(self) -> None:
        analysis = MessageAnalysisResult(
            effective_messages=(
                Message("C->A1", "C", "A1"),
                Message("C->B1", "C", "B1"),
            ),
            multiplexing_sets=(
                ConditionalMultiplexingSet("mux_C_1", ("C->A1", "C->B1")),
            ),
            windows={
                "C->A1": MessageWindow(1, 1),
                "C->B1": MessageWindow(2, 2),
            },
            distance_from_conditional_source={"C->A1": 0, "C->B1": 0},
            source_topological_order={"C->A1": 1, "C->B1": 1},
        )

        schedule = ConditionalMessageSchedulingAlgorithm().generate(
            graph=message_test_dag(),
            platform=message_test_platform(slots=1),
            mapping=TaskMapping({task.id: "ECU1" for task in message_test_dag().tasks}),
            priorities=PriorityAssignment({}),
            message_analysis=analysis,
        )

        self.assertEqual(schedule.assignments["C->A1"].slot, 1)
        self.assertEqual(schedule.assignments["C->B1"].slot, 1)
        self.assertEqual(schedule.assignments["C->A1"].cycle, 1)
        self.assertEqual(schedule.assignments["C->B1"].cycle, 2)

    def test_scheduler_ranks_conditional_messages_before_non_branch_messages(self) -> None:
        analysis = MessageAnalysisResult(
            effective_messages=(
                Message("S->C", "S", "C"),
                Message("C->A1", "C", "A1"),
            ),
            windows={
                "S->C": MessageWindow(1, 1),
                "C->A1": MessageWindow(1, 1),
            },
            distance_from_conditional_source={"C->A1": 0},
            source_topological_order={"S->C": 0, "C->A1": 1},
        )

        schedule = ConditionalMessageSchedulingAlgorithm().generate(
            graph=message_test_dag(),
            platform=message_test_platform(slots=2),
            mapping=TaskMapping({task.id: "ECU1" for task in message_test_dag().tasks}),
            priorities=PriorityAssignment({}),
            message_analysis=analysis,
        )

        self.assertEqual(schedule.assignments["C->A1"].slot, 1)
        self.assertEqual(schedule.assignments["S->C"].slot, 2)

    def test_scheduler_rejects_cycle_windows_with_insufficient_capacity(self) -> None:
        analysis = MessageAnalysisResult(
            effective_messages=(
                Message("m1", "A", "B"),
                Message("m2", "C", "D"),
            ),
            windows={"m1": MessageWindow(1, 1), "m2": MessageWindow(1, 1)},
            source_topological_order={"m1": 0, "m2": 1},
        )

        with self.assertRaisesRegex(ValueError, "capacity"):
            ConditionalMessageSchedulingAlgorithm().generate(
                graph=message_test_dag(),
                platform=message_test_platform(slots=1),
                mapping=TaskMapping({task.id: "ECU1" for task in message_test_dag().tasks}),
                priorities=PriorityAssignment({}),
                message_analysis=analysis,
            )

    def test_pipeline_uses_algorithm_3_to_build_message_schedule(self) -> None:
        graph = message_test_dag()
        platform = message_test_platform()
        pipeline = DefaultSchedulingPipeline(
            critical_segment_analyzer=DefaultCriticalSegmentAnalyzer(),
            task_mapping_algorithm=CriticalPathTaskMappingAlgorithm(),
            priority_assignment_algorithm=DistanceBasedPriorityAssignmentAlgorithm(),
            message_analyzer=DefaultMessageAnalyzer(),
            message_scheduling_algorithm=ConditionalMessageSchedulingAlgorithm(),
        )

        solution = pipeline.build_initial_solution(graph, platform)

        self.assertIsInstance(solution.message_schedule, MessageSchedule)
        self.assertEqual(
            set(solution.message_schedule.assignments),
            {
                message.id
                for message in DefaultMessageAnalyzer()
                .analyze(graph, platform, solution.mapping, solution.priorities)
                .effective_messages
            },
        )

    def test_pipeline_regenerates_message_schedule_after_mapping_change(self) -> None:
        graph = message_test_dag()
        platform = message_test_platform()
        pipeline = DefaultSchedulingPipeline(
            critical_segment_analyzer=DefaultCriticalSegmentAnalyzer(),
            task_mapping_algorithm=CriticalPathTaskMappingAlgorithm(),
            priority_assignment_algorithm=DistanceBasedPriorityAssignmentAlgorithm(),
            message_analyzer=DefaultMessageAnalyzer(),
            message_scheduling_algorithm=ConditionalMessageSchedulingAlgorithm(),
        )
        original = Solution(
            mapping=TaskMapping({task.id: "ECU1" for task in graph.tasks}),
            priorities=PriorityAssignment({task.id: 1 for task in graph.tasks}),
            message_schedule=MessageSchedule({}),
        )
        modified = Solution(
            mapping=TaskMapping(
                {
                    "S": "ECU1",
                    "C": "ECU1",
                    "A1": "ECU2",
                    "A2": "ECU2",
                    "B1": "ECU3",
                    "B2": "ECU3",
                    "M": "ECU1",
                    "Z": "ECU1",
                }
            ),
            priorities=original.priorities,
            message_schedule=original.message_schedule,
        )

        rebuilt = pipeline.rebuild_after_change(
            graph,
            platform,
            original,
            modified,
            ScheduleChange.MAPPING_CHANGED,
        )

        self.assertEqual(
            set(rebuilt.message_schedule.assignments),
            {"C->A1", "A2->M", "C->B1", "B2->M"},
        )


if __name__ == "__main__":
    unittest.main()
