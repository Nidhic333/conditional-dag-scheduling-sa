"""Scheduling pipeline interface and implementation for Algorithms 1-4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from scheduler.algorithms.message_scheduling import MessageSchedulingAlgorithm
from scheduler.algorithms.priority_assignment import PriorityAssignmentAlgorithm
from scheduler.algorithms.task_mapping import TaskMappingAlgorithm
from scheduler.algorithms.timing_analysis import TimingAnalyzer
from scheduler.analysis.critical_segments import CriticalSegmentAnalyzer
from scheduler.analysis.extended_dag_builder import ExtendedDAGBuilder
from scheduler.analysis.message_analysis import MessageAnalyzer
from scheduler.models.graph import ConditionalDAG
from scheduler.models.platform import Platform
from scheduler.models.solution import Solution
from scheduler.models.timing import TimingAnalysisResult
from scheduler.optimization.change import ScheduleChange


class SchedulingPipeline(Protocol):
    """Orchestration boundary for construction, rebuilding, and evaluation."""

    def build_initial_solution(
        self,
        graph: ConditionalDAG,
        platform: Platform,
    ) -> Solution:
        """Run Algorithms 1-3 in dependency order to produce S."""
        ...

    def rebuild_after_change(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        original: Solution,
        modified: Solution,
        change: ScheduleChange,
    ) -> Solution:
        """Reconstruct dependent scheduling components after a neighbour move."""
        ...

    def evaluate(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        solution: Solution,
        deadline: float,
    ) -> TimingAnalysisResult:
        """Build the extended DAG and run Algorithm 4."""
        ...


@dataclass(frozen=True, slots=True)
class DefaultSchedulingPipeline:
    """Default orchestration layer for the scheduling framework.

    The pipeline owns the dependency order between Algorithms 1-4.
    """

    critical_segment_analyzer: CriticalSegmentAnalyzer
    task_mapping_algorithm: TaskMappingAlgorithm
    priority_assignment_algorithm: PriorityAssignmentAlgorithm
    message_analyzer: MessageAnalyzer
    message_scheduling_algorithm: MessageSchedulingAlgorithm
    extended_dag_builder: ExtendedDAGBuilder | None = None
    timing_analyzer: TimingAnalyzer | None = None

    def build_initial_solution(
        self,
        graph: ConditionalDAG,
        platform: Platform,
    ) -> Solution:
        """Run Algorithms 1-3 in dependency order to produce S."""
        critical_analysis = self.critical_segment_analyzer.analyze(graph)
        mapping = self.task_mapping_algorithm.generate(
            graph,
            platform,
            critical_analysis,
        )
        priorities = self.priority_assignment_algorithm.generate(graph, mapping)
        message_analysis = self.message_analyzer.analyze(
            graph,
            platform,
            mapping,
            priorities,
        )
        message_schedule = self.message_scheduling_algorithm.generate(
            graph,
            platform,
            mapping,
            priorities,
            message_analysis,
        )
        return Solution(mapping, priorities, message_schedule)

    def rebuild_after_change(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        original: Solution,
        modified: Solution,
        change: ScheduleChange,
    ) -> Solution:
        """Reconstruct dependent scheduling components after a neighbour move."""
        if change is ScheduleChange.MAPPING_CHANGED:
            priorities = self.priority_assignment_algorithm.generate(
                graph,
                modified.mapping,
            )
            message_analysis = self.message_analyzer.analyze(
                graph,
                platform,
                modified.mapping,
                priorities,
            )
            message_schedule = self.message_scheduling_algorithm.generate(
                graph,
                platform,
                modified.mapping,
                priorities,
                message_analysis,
            )
            return Solution(modified.mapping, priorities, message_schedule)

        if change is ScheduleChange.PRIORITY_CHANGED:
            return Solution(
                original.mapping,
                modified.priorities,
                original.message_schedule,
            )

        if change is ScheduleChange.MESSAGE_SCHEDULE_CHANGED:
            return Solution(
                original.mapping,
                original.priorities,
                modified.message_schedule,
            )

        raise ValueError(f"Unsupported schedule change: {change}")

    def evaluate(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        solution: Solution,
        deadline: float,
    ) -> TimingAnalysisResult:
        """Build the extended DAG and run Algorithm 4."""
        if self.extended_dag_builder is None or self.timing_analyzer is None:
            raise NotImplementedError(
                "Algorithm 4 dependencies are not configured."
            )

        extended_graph = self.extended_dag_builder.build(
            graph,
            solution.mapping,
            solution.message_schedule,
        )
        return self.timing_analyzer.evaluate(
            extended_graph,
            platform,
            solution.mapping,
            solution.priorities,
            deadline,
        )
