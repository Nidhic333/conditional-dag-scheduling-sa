"""Tests for Phase 3: distance-based task priority assignment."""

from __future__ import annotations

import unittest

from examples.phase2_dags import two_ecu_platform
from scheduler.algorithms.message_scheduling import MessageSchedulingAlgorithm
from scheduler.algorithms.priority_assignment import (
    DistanceBasedPriorityAssignmentAlgorithm,
)
from scheduler.algorithms.task_mapping import CriticalPathTaskMappingAlgorithm
from scheduler.analysis.critical_segments import DefaultCriticalSegmentAnalyzer
from scheduler.analysis.message_analysis import MessageAnalysisResult
from scheduler.models.graph import ConditionalDAG, Edge, Task
from scheduler.models.messages import MessageSchedule
from scheduler.models.platform import Platform
from scheduler.models.solution import PriorityAssignment, Solution, TaskMapping
from scheduler.optimization.change import ScheduleChange
from scheduler.pipeline.scheduling_pipeline import DefaultSchedulingPipeline


class EmptyMessageAnalyzer:
    """Phase 3 test stub for the Algorithm 3 dependency."""

    def analyze(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        mapping: TaskMapping,
        priorities: PriorityAssignment,
    ) -> MessageAnalysisResult:
        return MessageAnalysisResult()


class EmptyMessageSchedulingAlgorithm:
    """Phase 3 test stub that does not implement Algorithm 3 logic."""

    def generate(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        mapping: TaskMapping,
        priorities: PriorityAssignment,
        message_analysis: MessageAnalysisResult,
    ) -> MessageSchedule:
        return MessageSchedule({})


def priority_test_dag() -> ConditionalDAG:
    """Return a DAG where edge distance and WCET tie-breaks are observable."""
    return ConditionalDAG(
        tasks=(
            Task("S", 1),
            Task("A", 1),
            Task("X", 1),
            Task("B", 99),
            Task("Z", 1),
            Task("R", 20),
        ),
        edges=(
            Edge("S", "A"),
            Edge("A", "X"),
            Edge("X", "Z"),
            Edge("S", "B"),
            Edge("B", "Z"),
            Edge("R", "Z"),
        ),
        source_id="S",
        sink_id="Z",
    )


class Phase3PriorityAssignmentTests(unittest.TestCase):
    """Unit tests for Algorithm 2 and pipeline integration."""

    def test_priorities_use_longest_edge_distance_then_wcet(self) -> None:
        graph = priority_test_dag()
        mapping = TaskMapping(
            {
                "S": "ECU1",
                "A": "ECU1",
                "X": "ECU1",
                "B": "ECU1",
                "Z": "ECU1",
                "R": "ECU2",
            }
        )

        priorities = DistanceBasedPriorityAssignmentAlgorithm().generate(
            graph,
            mapping,
        )

        self.assertEqual(priorities.priority_by_task["S"], 1)
        self.assertEqual(priorities.priority_by_task["A"], 2)
        self.assertEqual(priorities.priority_by_task["B"], 3)
        self.assertEqual(priorities.priority_by_task["X"], 4)
        self.assertEqual(priorities.priority_by_task["Z"], 5)
        self.assertEqual(priorities.priority_by_task["R"], 1)

    def test_priorities_are_unique_within_each_ecu(self) -> None:
        graph = priority_test_dag()
        mapping = TaskMapping(
            {
                "S": "ECU1",
                "A": "ECU1",
                "X": "ECU1",
                "B": "ECU1",
                "Z": "ECU1",
                "R": "ECU2",
            }
        )

        priorities = DistanceBasedPriorityAssignmentAlgorithm().generate(
            graph,
            mapping,
        )

        ecu1_priorities = [
            priorities.priority_by_task[task_id]
            for task_id, ecu_id in mapping.task_to_ecu.items()
            if ecu_id == "ECU1"
        ]
        ecu2_priorities = [
            priorities.priority_by_task[task_id]
            for task_id, ecu_id in mapping.task_to_ecu.items()
            if ecu_id == "ECU2"
        ]

        self.assertEqual(sorted(ecu1_priorities), [1, 2, 3, 4, 5])
        self.assertEqual(sorted(ecu2_priorities), [1])

    def test_unreachable_task_to_exit_is_invalid(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 1), Task("A", 1), Task("Z", 1), Task("D", 1)),
            edges=(Edge("S", "A"), Edge("A", "Z")),
            source_id="S",
            sink_id="Z",
        )
        mapping = TaskMapping({"S": "ECU1", "A": "ECU1", "Z": "ECU1", "D": "ECU1"})

        with self.assertRaisesRegex(ValueError, "path to the exit"):
            DistanceBasedPriorityAssignmentAlgorithm().generate(graph, mapping)

    def test_pipeline_build_initial_solution_runs_algorithm_2(self) -> None:
        graph = priority_test_dag()
        platform = two_ecu_platform()
        pipeline = DefaultSchedulingPipeline(
            critical_segment_analyzer=DefaultCriticalSegmentAnalyzer(),
            task_mapping_algorithm=CriticalPathTaskMappingAlgorithm(),
            priority_assignment_algorithm=DistanceBasedPriorityAssignmentAlgorithm(),
            message_analyzer=EmptyMessageAnalyzer(),
            message_scheduling_algorithm=EmptyMessageSchedulingAlgorithm(),
        )

        solution = pipeline.build_initial_solution(graph, platform)

        self.assertEqual(set(solution.priorities.priority_by_task), {
            task.id for task in graph.tasks
        })
        self.assertEqual(solution.message_schedule.assignments, {})

    def test_pipeline_recomputes_priorities_after_mapping_change(self) -> None:
        graph = priority_test_dag()
        platform = two_ecu_platform()
        pipeline = DefaultSchedulingPipeline(
            critical_segment_analyzer=DefaultCriticalSegmentAnalyzer(),
            task_mapping_algorithm=CriticalPathTaskMappingAlgorithm(),
            priority_assignment_algorithm=DistanceBasedPriorityAssignmentAlgorithm(),
            message_analyzer=EmptyMessageAnalyzer(),
            message_scheduling_algorithm=EmptyMessageSchedulingAlgorithm(),
        )
        original = Solution(
            mapping=TaskMapping({"S": "ECU1", "A": "ECU1", "X": "ECU1"}),
            priorities=PriorityAssignment({"S": 1, "A": 2, "X": 3}),
            message_schedule=MessageSchedule({}),
        )
        modified = Solution(
            mapping=TaskMapping(
                {
                    "S": "ECU1",
                    "A": "ECU1",
                    "X": "ECU1",
                    "B": "ECU1",
                    "Z": "ECU1",
                    "R": "ECU2",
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

        self.assertEqual(rebuilt.priorities.priority_by_task["S"], 1)
        self.assertEqual(rebuilt.priorities.priority_by_task["A"], 2)
        self.assertEqual(rebuilt.priorities.priority_by_task["R"], 1)


if __name__ == "__main__":
    unittest.main()
