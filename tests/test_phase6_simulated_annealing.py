"""Tests for Phase 6: simulated annealing optimization."""

from __future__ import annotations

import unittest
from random import Random

from scheduler.algorithms.message_scheduling import ConditionalMessageSchedulingAlgorithm
from scheduler.algorithms.priority_assignment import (
    DistanceBasedPriorityAssignmentAlgorithm,
)
from scheduler.algorithms.task_mapping import CriticalPathTaskMappingAlgorithm
from scheduler.algorithms.timing_analysis import DependencyAwareTimingAnalyzer
from scheduler.analysis.critical_segments import DefaultCriticalSegmentAnalyzer
from scheduler.analysis.extended_dag_builder import DefaultExtendedDAGBuilder
from scheduler.analysis.message_analysis import DefaultMessageAnalyzer
from scheduler.config import SAConfig
from scheduler.models.graph import ConditionalDAG, Edge, Task
from scheduler.models.messages import Message, MessageSchedule, MessageSlot, MessageWindow
from scheduler.models.platform import ECU, Platform
from scheduler.models.solution import PriorityAssignment, Solution, TaskMapping
from scheduler.models.timing import TimingAnalysisResult
from scheduler.optimization.acceptance import MetropolisAcceptanceCriterion
from scheduler.optimization.cost import DeadlineCostFunction
from scheduler.optimization.neighbours import RandomNeighbourGenerator
from scheduler.optimization.operators import (
    InfeasibleNeighbourError,
    MessageCycleReassignmentOperator,
    MessageSlotReassignmentOperator,
    MessageSwapOperator,
    NeighbourContext,
    NeighbourOperatorName,
    PrioritySwapOperator,
    TaskMigrationOperator,
    TaskSwapOperator,
)
from scheduler.optimization.simulated_annealing import SimulatedAnnealingOptimizer
from scheduler.pipeline.scheduling_pipeline import DefaultSchedulingPipeline


def sa_graph() -> ConditionalDAG:
    """Return a compact DAG with both task and message neighbourhoods."""
    return ConditionalDAG(
        tasks=(Task("S", 1), Task("A", 2), Task("B", 2), Task("Z", 1)),
        edges=(Edge("S", "A"), Edge("A", "B"), Edge("B", "Z")),
        source_id="S",
        sink_id="Z",
    )


def sa_platform() -> Platform:
    """Return a deterministic two-ECU platform."""
    return Platform(
        ecus=(ECU("ECU1"), ECU("ECU2")),
        communication_cycle_length=10,
        slots_per_cycle=3,
    )


def real_pipeline() -> DefaultSchedulingPipeline:
    """Return the Algorithms 1-4 pipeline used by SA."""
    return DefaultSchedulingPipeline(
        critical_segment_analyzer=DefaultCriticalSegmentAnalyzer(),
        task_mapping_algorithm=CriticalPathTaskMappingAlgorithm(),
        priority_assignment_algorithm=DistanceBasedPriorityAssignmentAlgorithm(),
        message_analyzer=DefaultMessageAnalyzer(),
        message_scheduling_algorithm=ConditionalMessageSchedulingAlgorithm(),
        extended_dag_builder=DefaultExtendedDAGBuilder(),
        timing_analyzer=DependencyAwareTimingAnalyzer(),
    )


class Phase6SimulatedAnnealingTests(unittest.TestCase):
    """Unit tests for Algorithm 5 and its neighbourhood operators."""

    def test_cost_function_computes_wced_minus_deadline(self) -> None:
        timing = TimingAnalysisResult(wced=12, deadline=10, schedulable=False)

        self.assertEqual(DeadlineCostFunction().compute(timing), 2)

    def test_metropolis_acceptance_accepts_improvement_and_temperature_probability(self) -> None:
        criterion = MetropolisAcceptanceCriterion()

        self.assertTrue(criterion.accept(5, 4, 1, Random(1)))
        self.assertFalse(criterion.accept(4, 5, 0, Random(1)))

    def test_task_migration_operator_changes_mapping(self) -> None:
        solution = Solution(
            TaskMapping({"S": "ECU1", "A": "ECU1"}),
            PriorityAssignment({"S": 1, "A": 2}),
            MessageSchedule({}),
        )
        context = NeighbourContext(sa_graph(), sa_platform(), Random(1))

        move = TaskMigrationOperator().apply(solution, context)

        self.assertEqual(move.operator_name, NeighbourOperatorName.TASK_MIGRATION)
        self.assertNotEqual(move.solution.mapping.task_to_ecu, solution.mapping.task_to_ecu)

    def test_task_swap_operator_exchanges_ecus(self) -> None:
        solution = Solution(
            TaskMapping({"S": "ECU1", "A": "ECU2"}),
            PriorityAssignment({"S": 1, "A": 1}),
            MessageSchedule({}),
        )
        context = NeighbourContext(sa_graph(), sa_platform(), Random(1))

        move = TaskSwapOperator().apply(solution, context)

        self.assertEqual(move.solution.mapping.task_to_ecu["S"], "ECU2")
        self.assertEqual(move.solution.mapping.task_to_ecu["A"], "ECU1")

    def test_priority_swap_operator_exchanges_same_ecu_priorities(self) -> None:
        solution = Solution(
            TaskMapping({"S": "ECU1", "A": "ECU1"}),
            PriorityAssignment({"S": 1, "A": 2}),
            MessageSchedule({}),
        )
        context = NeighbourContext(sa_graph(), sa_platform(), Random(2))

        move = PrioritySwapOperator().apply(solution, context)

        self.assertEqual(move.solution.priorities.priority_by_task["S"], 2)
        self.assertEqual(move.solution.priorities.priority_by_task["A"], 1)

    def test_message_slot_reassignment_operator_preserves_cycle(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 1), Task("A", 2)),
            edges=(Edge("S", "A"),),
            source_id="S",
            sink_id="A",
        )
        solution = Solution(
            TaskMapping({"S": "ECU1", "A": "ECU2"}),
            PriorityAssignment({"S": 1, "A": 1}),
            MessageSchedule({"S->A": MessageSlot(cycle=1, slot=1)}),
        )
        context = NeighbourContext(graph, sa_platform(), Random(1))

        move = MessageSlotReassignmentOperator().apply(solution, context)

        self.assertEqual(move.solution.message_schedule.assignments["S->A"].cycle, 1)
        self.assertNotEqual(move.solution.message_schedule.assignments["S->A"].slot, 1)

    def test_message_cycle_reassignment_is_infeasible_for_one_cycle_window(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 1), Task("A", 2)),
            edges=(Edge("S", "A"),),
            source_id="S",
            sink_id="A",
        )
        solution = Solution(
            TaskMapping({"S": "ECU1", "A": "ECU2"}),
            PriorityAssignment({"S": 1, "A": 1}),
            MessageSchedule({"S->A": MessageSlot(cycle=1, slot=1)}),
        )
        context = NeighbourContext(graph, sa_platform(), Random(1))

        with self.assertRaises(InfeasibleNeighbourError):
            MessageCycleReassignmentOperator().apply(solution, context)

    def test_message_swap_operator_exchanges_non_mux_assignments(self) -> None:
        graph = ConditionalDAG(
            tasks=(Task("S", 1), Task("A", 2), Task("B", 2)),
            edges=(Edge("S", "A"), Edge("A", "B")),
            source_id="S",
            sink_id="B",
        )
        solution = Solution(
            TaskMapping({"S": "ECU1", "A": "ECU2", "B": "ECU1"}),
            PriorityAssignment({"S": 1, "A": 1, "B": 1}),
            MessageSchedule(
                {
                    "S->A": MessageSlot(cycle=1, slot=1),
                    "A->B": MessageSlot(cycle=2, slot=2),
                }
            ),
        )
        context = NeighbourContext(graph, sa_platform(), Random(1))

        move = MessageSwapOperator().apply(solution, context)

        self.assertEqual(move.solution.message_schedule.assignments["S->A"], MessageSlot(2, 2))
        self.assertEqual(move.solution.message_schedule.assignments["A->B"], MessageSlot(1, 1))

    def test_random_neighbour_generator_selects_configured_operator(self) -> None:
        solution = Solution(
            TaskMapping({"S": "ECU1", "A": "ECU1"}),
            PriorityAssignment({"S": 1, "A": 2}),
            MessageSchedule({}),
        )
        generator = RandomNeighbourGenerator(operators=(TaskMigrationOperator(),))
        context = NeighbourContext(sa_graph(), sa_platform(), Random(1))

        move = generator.generate(solution, context)

        self.assertEqual(move.operator_name, NeighbourOperatorName.TASK_MIGRATION)

    def test_optimizer_runs_with_real_pipeline_and_respects_iteration_limit(self) -> None:
        optimizer = SimulatedAnnealingOptimizer(
            pipeline=real_pipeline(),
            critical_segment_analyzer=DefaultCriticalSegmentAnalyzer(),
            neighbour_generator=RandomNeighbourGenerator(
                operators=(TaskMigrationOperator(), PrioritySwapOperator()),
            ),
        )

        result = optimizer.optimize(
            graph=sa_graph(),
            platform=sa_platform(),
            deadline=50,
            config=SAConfig(
                initial_temperature=10,
                minimum_temperature=0.01,
                cooling_factor=0.8,
                max_iterations=6,
                random_seed=7,
            ),
        )

        self.assertLessEqual(result.iterations, 6)
        self.assertIn("Z", result.best_timing.task_timings)
        self.assertEqual(result.best_cost, result.best_timing.wced - result.best_timing.deadline)

    def test_optimizer_rejects_invalid_config(self) -> None:
        optimizer = SimulatedAnnealingOptimizer(
            pipeline=real_pipeline(),
            critical_segment_analyzer=DefaultCriticalSegmentAnalyzer(),
        )

        with self.assertRaisesRegex(ValueError, "Cooling factor"):
            optimizer.optimize(
                graph=sa_graph(),
                platform=sa_platform(),
                deadline=50,
                config=SAConfig(
                    initial_temperature=10,
                    minimum_temperature=0.01,
                    cooling_factor=1,
                    max_iterations=1,
                ),
            )


if __name__ == "__main__":
    unittest.main()
