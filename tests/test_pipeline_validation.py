"""End-to-end validation for the Algorithms 1-4 scheduling pipeline."""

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
from scheduler.models.graph import Branch, ConditionalDAG, Edge, Task
from scheduler.models.messages import MessageSchedule, MessageSlot
from scheduler.models.platform import ECU, Platform
from scheduler.models.solution import PriorityAssignment, TaskMapping
from scheduler.pipeline.scheduling_pipeline import DefaultSchedulingPipeline


def real_pipeline() -> DefaultSchedulingPipeline:
    """Return the production pipeline with Algorithms 1-4 configured."""
    return DefaultSchedulingPipeline(
        critical_segment_analyzer=DefaultCriticalSegmentAnalyzer(),
        task_mapping_algorithm=CriticalPathTaskMappingAlgorithm(),
        priority_assignment_algorithm=DistanceBasedPriorityAssignmentAlgorithm(),
        message_analyzer=DefaultMessageAnalyzer(),
        message_scheduling_algorithm=ConditionalMessageSchedulingAlgorithm(),
        extended_dag_builder=DefaultExtendedDAGBuilder(),
        timing_analyzer=DependencyAwareTimingAnalyzer(),
    )


def platform(ecu_count: int = 3, slots: int = 4) -> Platform:
    """Return a deterministic platform for validation scenarios."""
    return Platform(
        ecus=tuple(ECU(f"ECU{i}") for i in range(1, ecu_count + 1)),
        communication_cycle_length=10,
        slots_per_cycle=slots,
    )


class PipelineValidationTests(unittest.TestCase):
    """Cross-algorithm validation before simulated annealing implementation."""

    def test_complete_pipeline_runs_single_task_dag_schedulable(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 3),),
            edges=(),
            source_id="S",
            sink_id="S",
        )

        solution = real_pipeline().build_initial_solution(graph, platform())
        result = real_pipeline().evaluate(graph, platform(), solution, deadline=3)

        self.assertEqual(solution.mapping.task_to_ecu["S"], "ECU1")
        self.assertEqual(solution.priorities.priority_by_task["S"], 1)
        self.assertEqual(solution.message_schedule.assignments, {})
        self.assertEqual(result.wced, 3)
        self.assertTrue(result.schedulable)

    def test_complete_pipeline_runs_same_ecu_dependency_without_messages(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 1), Task("A", 2), Task("Z", 1)),
            edges=(Edge("S", "A"), Edge("A", "Z")),
            source_id="S",
            sink_id="Z",
        )

        solution = real_pipeline().build_initial_solution(graph, platform())
        result = real_pipeline().evaluate(graph, platform(), solution, deadline=10)

        self.assertEqual(solution.message_schedule.assignments, {})
        self.assertEqual(result.wced, 4)
        self.assertTrue(result.schedulable)

    def test_algorithm_outputs_chain_accepts_inter_ecu_dependency(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 1), Task("A", 2)),
            edges=(Edge("S", "A"),),
            source_id="S",
            sink_id="A",
        )
        test_platform = platform(ecu_count=2, slots=5)
        mapping = TaskMapping({"S": "ECU1", "A": "ECU2"})
        priorities = DistanceBasedPriorityAssignmentAlgorithm().generate(graph, mapping)
        message_analysis = DefaultMessageAnalyzer().analyze(
            graph,
            test_platform,
            mapping,
            priorities,
        )
        schedule = ConditionalMessageSchedulingAlgorithm().generate(
            graph,
            test_platform,
            mapping,
            priorities,
            message_analysis,
        )
        extended = DefaultExtendedDAGBuilder().build(graph, mapping, schedule)
        result = DependencyAwareTimingAnalyzer().evaluate(
            extended,
            test_platform,
            mapping,
            priorities,
            deadline=20,
        )

        self.assertEqual(set(schedule.assignments), {"S->A"})
        self.assertIn("S->A", result.message_timings)
        self.assertTrue(result.schedulable)

    def test_complete_pipeline_runs_conditional_branches(self) -> None:
        graph = ConditionalDAG(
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
        test_platform = platform(ecu_count=3, slots=4)

        solution = real_pipeline().build_initial_solution(graph, test_platform)
        analysis = DefaultMessageAnalyzer().analyze(
            graph,
            test_platform,
            solution.mapping,
            solution.priorities,
        )
        result = real_pipeline().evaluate(graph, test_platform, solution, deadline=80)

        self.assertIsNotNone(analysis)
        self.assertTrue(result.schedulable)

    def test_algorithm_outputs_chain_accepts_multiplexed_messages(self) -> None:
        graph = ConditionalDAG(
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
        test_platform = platform(ecu_count=3, slots=4)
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
        priorities = DistanceBasedPriorityAssignmentAlgorithm().generate(graph, mapping)
        analysis = DefaultMessageAnalyzer().analyze(
            graph,
            test_platform,
            mapping,
            priorities,
        )
        schedule = ConditionalMessageSchedulingAlgorithm().generate(
            graph,
            test_platform,
            mapping,
            priorities,
            analysis,
        )
        extended = DefaultExtendedDAGBuilder().build(graph, mapping, schedule)
        result = DependencyAwareTimingAnalyzer().evaluate(
            extended,
            test_platform,
            mapping,
            priorities,
            deadline=80,
        )

        self.assertGreaterEqual(len(analysis.multiplexing_sets), 1)
        for mux_set in analysis.multiplexing_sets:
            assigned = [
                schedule.assignments[message_id]
                for message_id in mux_set.message_ids
                if message_id in schedule.assignments
            ]
            if len(assigned) > 1:
                self.assertEqual(len({slot.slot for slot in assigned}), 1)
        self.assertTrue(result.schedulable)

    def test_arrival_exactly_at_transmission_instant_has_zero_delay(self) -> None:
        delay = compute_communication_delay(
            message_id="S->A",
            arrival_time=12,
            message_slots={"S->A": MessageSlot(cycle=1, slot=2)},
            platform=Platform(
                ecus=(ECU("ECU1"), ECU("ECU2")),
                communication_cycle_length=10,
                slots_per_cycle=5,
            ),
        )

        self.assertEqual(delay, 0)

    def test_communication_window_with_one_feasible_cycle_is_accepted(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 1), Task("A", 2)),
            edges=(Edge("S", "A"),),
            source_id="S",
            sink_id="A",
        )
        test_platform = platform(ecu_count=2, slots=2)
        mapping = TaskMapping({"S": "ECU1", "A": "ECU2"})
        priorities = PriorityAssignment({"S": 1, "A": 1})

        analysis = DefaultMessageAnalyzer().analyze(
            graph,
            test_platform,
            mapping,
            priorities,
        )
        self.assertEqual(analysis.windows["S->A"].earliest_cycle, 1)
        self.assertEqual(analysis.windows["S->A"].latest_cycle, 1)

        schedule = ConditionalMessageSchedulingAlgorithm().generate(
            graph,
            test_platform,
            mapping,
            priorities,
            analysis,
        )
        self.assertEqual(schedule.assignments["S->A"].cycle, 1)

    def test_complete_pipeline_reports_deadline_violation_and_schedulable_case(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 3), Task("A", 4), Task("Z", 5)),
            edges=(Edge("S", "A"), Edge("A", "Z")),
            source_id="S",
            sink_id="Z",
        )
        test_platform = platform()
        solution = real_pipeline().build_initial_solution(graph, test_platform)

        late = real_pipeline().evaluate(graph, test_platform, solution, deadline=10)
        ok = real_pipeline().evaluate(graph, test_platform, solution, deadline=12)

        self.assertEqual(late.wced, 12)
        self.assertFalse(late.schedulable)
        self.assertTrue(ok.schedulable)

    def test_priority_interference_is_not_dependent_on_node_name_order(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 1), Task("A_low", 2), Task("Z_high", 5), Task("End", 1)),
            edges=(
                Edge("S", "A_low"),
                Edge("S", "Z_high"),
                Edge("A_low", "End"),
                Edge("Z_high", "End"),
            ),
            source_id="S",
            sink_id="End",
        )
        test_platform = platform(ecu_count=1)
        mapping = TaskMapping(
            {"S": "ECU1", "A_low": "ECU1", "Z_high": "ECU1", "End": "ECU1"}
        )
        priorities = PriorityAssignment({"S": 1, "Z_high": 2, "A_low": 3, "End": 4})
        extended = DefaultExtendedDAGBuilder().build(graph, mapping, MessageSchedule({}))
        result = DependencyAwareTimingAnalyzer().evaluate(
            extended,
            test_platform,
            mapping,
            priorities,
            deadline=20,
        )

        self.assertEqual(result.task_timings["Z_high"].start, 1)
        self.assertEqual(result.task_timings["Z_high"].finish, 6)
        self.assertEqual(result.task_timings["A_low"].start, 6)
        self.assertEqual(result.task_timings["A_low"].finish, 8)


if __name__ == "__main__":
    unittest.main()
