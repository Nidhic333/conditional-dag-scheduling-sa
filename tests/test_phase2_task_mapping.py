"""Tests for Phase 2: critical analysis and Algorithm 1."""

from __future__ import annotations

import unittest

from examples.phase2_dags import (
    conditional_branch_dag,
    two_ecu_platform,
    two_path_dag,
)
from scheduler.algorithms.task_mapping import CriticalPathTaskMappingAlgorithm
from scheduler.analysis.critical_segments import DefaultCriticalSegmentAnalyzer
from scheduler.models.graph import ConditionalDAG, Edge, Task


class Phase2TaskMappingTests(unittest.TestCase):
    """Unit tests for critical analysis and Algorithm 1."""

    def test_critical_paths_are_sorted_by_length_then_tiebreakers(self) -> None:
        graph = two_path_dag()

        result = DefaultCriticalSegmentAnalyzer().analyze(graph)

        self.assertEqual(
            [path.task_ids for path in result.critical_paths],
            [("S", "A", "Z"), ("S", "B", "Z")],
        )
        self.assertEqual(
            [path.critical_length for path in result.critical_paths],
            [12, 7],
        )

    def test_branch_critical_segments_are_computed_per_immediate_branch(self) -> None:
        graph = conditional_branch_dag()

        result = DefaultCriticalSegmentAnalyzer().analyze(graph)

        segments = {
            segment.branch_id: segment
            for segment in result.branch_critical_segments
        }
        self.assertEqual(segments["branch_a"].task_ids, ("A1", "A2"))
        self.assertEqual(segments["branch_a"].critical_length, 9)
        self.assertEqual(segments["branch_b"].task_ids, ("B1", "B2"))
        self.assertEqual(segments["branch_b"].critical_length, 12)

    def test_task_mapping_round_robins_sorted_critical_paths(self) -> None:
        graph = two_path_dag()
        platform = two_ecu_platform()
        analysis = DefaultCriticalSegmentAnalyzer().analyze(graph)

        mapping = CriticalPathTaskMappingAlgorithm().generate(
            graph,
            platform,
            analysis,
        )

        self.assertEqual(mapping.task_to_ecu["S"], "ECU1")
        self.assertEqual(mapping.task_to_ecu["A"], "ECU1")
        self.assertEqual(mapping.task_to_ecu["Z"], "ECU1")
        self.assertEqual(mapping.task_to_ecu["B"], "ECU2")

    def test_task_mapping_assigns_sibling_critical_segments_to_same_ecu(self) -> None:
        graph = conditional_branch_dag()
        platform = two_ecu_platform()
        analysis = DefaultCriticalSegmentAnalyzer().analyze(graph)

        mapping = CriticalPathTaskMappingAlgorithm().generate(
            graph,
            platform,
            analysis,
        )

        self.assertEqual(mapping.task_to_ecu["B1"], "ECU1")
        self.assertEqual(mapping.task_to_ecu["B2"], "ECU1")
        self.assertEqual(mapping.task_to_ecu["A1"], "ECU1")
        self.assertEqual(mapping.task_to_ecu["A2"], "ECU1")
        self.assertEqual(mapping.task_to_ecu["A_extra"], "ECU1")

    def test_remaining_unassigned_tasks_go_to_least_loaded_ecu(self) -> None:
        graph = ConditionalDAG(
            tasks=(
                Task("S", 1),
                Task("A", 10),
                Task("B", 5),
                Task("Z", 1),
                Task("R", 2),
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
        platform = two_ecu_platform()
        analysis = DefaultCriticalSegmentAnalyzer().analyze(graph)

        mapping = CriticalPathTaskMappingAlgorithm().generate(
            graph,
            platform,
            analysis,
        )

        self.assertEqual(mapping.task_to_ecu["R"], "ECU2")

    def test_analyzer_rejects_cyclic_graphs(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 1), Task("A", 1), Task("Z", 1)),
            edges=(Edge("S", "A"), Edge("A", "S"), Edge("A", "Z")),
            source_id="S",
            sink_id="Z",
        )

        with self.assertRaisesRegex(ValueError, "acyclic"):
            DefaultCriticalSegmentAnalyzer().analyze(graph)
