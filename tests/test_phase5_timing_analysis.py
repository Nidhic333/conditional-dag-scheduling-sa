"""Tests for Phase 5: dependency-aware timing propagation."""

from __future__ import annotations

import unittest

from scheduler.algorithms.message_scheduling import ConditionalMessageSchedulingAlgorithm
from scheduler.algorithms.priority_assignment import (
    DistanceBasedPriorityAssignmentAlgorithm,
)
from scheduler.algorithms.task_mapping import CriticalPathTaskMappingAlgorithm
from scheduler.algorithms.timing_analysis import (
    DependencyAwareTimingAnalyzer,
    compute_communication_delay,
)
from scheduler.analysis.critical_segments import DefaultCriticalSegmentAnalyzer
from scheduler.analysis.extended_dag_builder import DefaultExtendedDAGBuilder
from scheduler.analysis.message_analysis import DefaultMessageAnalyzer
from scheduler.models.extended_graph import ExtendedNodeKind
from scheduler.models.graph import ConditionalDAG, Edge, Task
from scheduler.models.messages import MessageSchedule, MessageSlot
from scheduler.models.platform import ECU, Platform
from scheduler.models.solution import PriorityAssignment, TaskMapping
from scheduler.pipeline.scheduling_pipeline import DefaultSchedulingPipeline


def communication_timing_dag() -> ConditionalDAG:
    """Return a small inter-ECU chain DAG."""
    return ConditionalDAG(
        tasks=(Task("S", 1), Task("A", 2)),
        edges=(Edge("S", "A"),),
        source_id="S",
        sink_id="A",
    )


def interference_timing_dag() -> ConditionalDAG:
    """Return a DAG where two ready tasks share one ECU with different priorities."""
    return ConditionalDAG(
        tasks=(Task("S", 1), Task("A", 5), Task("B", 2), Task("Z", 1)),
        edges=(Edge("S", "A"), Edge("S", "B"), Edge("A", "Z"), Edge("B", "Z")),
        source_id="S",
        sink_id="Z",
    )


def timing_platform() -> Platform:
    """Return a platform with a visible slot offset."""
    return Platform(
        ecus=(ECU("ECU1"), ECU("ECU2")),
        communication_cycle_length=10,
        slots_per_cycle=5,
    )


class Phase5TimingAnalysisTests(unittest.TestCase):
    """Unit tests for extended DAG construction, timing propagation, and pipeline use."""

    def test_extended_dag_builder_inserts_communication_nodes_for_inter_ecu_edges(self) -> None:
        graph = communication_timing_dag()
        mapping = TaskMapping({"S": "ECU1", "A": "ECU2"})
        schedule = MessageSchedule({"S->A": MessageSlot(cycle=1, slot=2)})

        extended = DefaultExtendedDAGBuilder().build(graph, mapping, schedule)

        nodes_by_id = {node.id: node for node in extended.nodes}
        self.assertEqual(nodes_by_id["comm:S->A"].kind, ExtendedNodeKind.COMMUNICATION)
        self.assertEqual(nodes_by_id["comm:S->A"].message_id, "S->A")
        self.assertIn(("S", "comm:S->A"), {(edge.source, edge.target) for edge in extended.edges})
        self.assertIn(("comm:S->A", "A"), {(edge.source, edge.target) for edge in extended.edges})

    def test_communication_delay_waits_until_next_occurrence_when_arrival_is_late(self) -> None:
        delay = compute_communication_delay(
            message_id="S->A",
            arrival_time=13,
            message_slots={"S->A": MessageSlot(cycle=1, slot=2)},
            platform=timing_platform(),
        )

        self.assertEqual(delay, 9)

    def test_timing_analyzer_computes_comm_delay_and_wced(self) -> None:
        graph = communication_timing_dag()
        platform = timing_platform()
        mapping = TaskMapping({"S": "ECU1", "A": "ECU2"})
        priorities = PriorityAssignment({"S": 1, "A": 1})
        schedule = MessageSchedule({"S->A": MessageSlot(cycle=1, slot=2)})
        extended = DefaultExtendedDAGBuilder().build(graph, mapping, schedule)

        result = DependencyAwareTimingAnalyzer().evaluate(
            extended,
            platform,
            mapping,
            priorities,
            deadline=20,
        )

        self.assertEqual(result.task_timings["S"].finish, 1)
        self.assertEqual(result.message_timings["S->A"].ready, 1)
        self.assertEqual(result.message_timings["S->A"].finish, 12)
        self.assertEqual(result.task_timings["A"].ready, 12)
        self.assertEqual(result.task_timings["A"].finish, 14)
        self.assertEqual(result.wced, 14)
        self.assertTrue(result.schedulable)

    def test_timing_analyzer_adds_higher_priority_same_ecu_interference(self) -> None:
        graph = interference_timing_dag()
        platform = timing_platform()
        mapping = TaskMapping({"S": "ECU1", "A": "ECU1", "B": "ECU1", "Z": "ECU1"})
        priorities = PriorityAssignment({"S": 1, "A": 1, "B": 2, "Z": 3})
        schedule = MessageSchedule({})
        extended = DefaultExtendedDAGBuilder().build(graph, mapping, schedule)

        result = DependencyAwareTimingAnalyzer().evaluate(
            extended,
            platform,
            mapping,
            priorities,
            deadline=20,
        )

        self.assertEqual(result.task_timings["A"].start, 1)
        self.assertEqual(result.task_timings["A"].finish, 6)
        self.assertEqual(result.task_timings["B"].ready, 1)
        self.assertEqual(result.task_timings["B"].start, 6)
        self.assertEqual(result.task_timings["B"].finish, 8)
        self.assertEqual(result.task_timings["Z"].finish, 9)

    def test_timing_analyzer_reports_unschedulable_when_wced_exceeds_deadline(self) -> None:
        graph = communication_timing_dag()
        platform = timing_platform()
        mapping = TaskMapping({"S": "ECU1", "A": "ECU2"})
        priorities = PriorityAssignment({"S": 1, "A": 1})
        schedule = MessageSchedule({"S->A": MessageSlot(cycle=1, slot=2)})
        extended = DefaultExtendedDAGBuilder().build(graph, mapping, schedule)

        result = DependencyAwareTimingAnalyzer().evaluate(
            extended,
            platform,
            mapping,
            priorities,
            deadline=10,
        )

        self.assertEqual(result.wced, 14)
        self.assertFalse(result.schedulable)

    def test_pipeline_evaluate_runs_algorithm_4(self) -> None:
        graph = communication_timing_dag()
        platform = timing_platform()
        pipeline = DefaultSchedulingPipeline(
            critical_segment_analyzer=DefaultCriticalSegmentAnalyzer(),
            task_mapping_algorithm=CriticalPathTaskMappingAlgorithm(),
            priority_assignment_algorithm=DistanceBasedPriorityAssignmentAlgorithm(),
            message_analyzer=DefaultMessageAnalyzer(),
            message_scheduling_algorithm=ConditionalMessageSchedulingAlgorithm(),
            extended_dag_builder=DefaultExtendedDAGBuilder(),
            timing_analyzer=DependencyAwareTimingAnalyzer(),
        )

        solution = pipeline.build_initial_solution(graph, platform)
        result = pipeline.evaluate(graph, platform, solution, deadline=50)

        self.assertIn("S", result.task_timings)
        self.assertIn("A", result.task_timings)
        self.assertEqual(result.wced, result.task_timings["A"].finish)


if __name__ == "__main__":
    unittest.main()
