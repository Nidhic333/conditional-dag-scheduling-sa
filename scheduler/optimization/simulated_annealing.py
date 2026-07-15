"""Algorithm 5: simulated annealing optimization."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from scheduler.config import SAConfig
from scheduler.analysis.critical_segments import CriticalSegmentAnalyzer
from scheduler.models.graph import ConditionalDAG
from scheduler.models.platform import Platform
from scheduler.models.solution import Solution
from scheduler.models.timing import TimingAnalysisResult
from scheduler.optimization.acceptance import (
    AcceptanceCriterion,
    MetropolisAcceptanceCriterion,
)
from scheduler.optimization.cost import CostFunction, DeadlineCostFunction
from scheduler.optimization.neighbours import NeighbourGenerator, RandomNeighbourGenerator
from scheduler.optimization.operators import InfeasibleNeighbourError, NeighbourContext
from scheduler.pipeline.scheduling_pipeline import SchedulingPipeline


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Final result returned by simulated annealing."""

    best_solution: Solution
    best_timing: TimingAnalysisResult
    best_cost: float
    iterations: int
    accepted_moves: int = 0


class SimulatedAnnealingOptimizer:
    """Simulated annealing optimizer using the scheduling pipeline."""

    def __init__(
        self,
        pipeline: SchedulingPipeline,
        critical_segment_analyzer: CriticalSegmentAnalyzer,
        neighbour_generator: NeighbourGenerator | None = None,
        cost_function: CostFunction | None = None,
        acceptance_criterion: AcceptanceCriterion | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.critical_segment_analyzer = critical_segment_analyzer
        self.neighbour_generator = neighbour_generator or RandomNeighbourGenerator()
        self.cost_function = cost_function or DeadlineCostFunction()
        self.acceptance_criterion = (
            acceptance_criterion or MetropolisAcceptanceCriterion()
        )

    def optimize(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        deadline: float,
        config: SAConfig,
    ) -> OptimizationResult:
        """Optimize a scheduling solution."""
        _validate_config(config)
        rng = Random(config.random_seed)

        current_solution = self.pipeline.build_initial_solution(graph, platform)
        current_timing = self.pipeline.evaluate(
            graph,
            platform,
            current_solution,
            deadline,
        )
        current_cost = self.cost_function.compute(current_timing)

        best_solution = current_solution
        best_timing = current_timing
        best_cost = current_cost
        temperature = config.initial_temperature
        iterations = 0
        accepted_moves = 0

        while temperature > config.minimum_temperature and iterations < config.max_iterations:
            context = NeighbourContext(
                graph=graph,
                platform=platform,
                rng=rng,
                timing_result=current_timing,
                critical_analysis=self.critical_segment_analyzer.analyze(graph),
            )

            try:
                move = self.neighbour_generator.generate(current_solution, context)
                candidate_solution = self.pipeline.rebuild_after_change(
                    graph,
                    platform,
                    current_solution,
                    move.solution,
                    move.change,
                )
                candidate_timing = self.pipeline.evaluate(
                    graph,
                    platform,
                    candidate_solution,
                    deadline,
                )
            except (InfeasibleNeighbourError, ValueError):
                iterations += 1
                temperature *= config.cooling_factor
                continue

            candidate_cost = self.cost_function.compute(candidate_timing)
            if self.acceptance_criterion.accept(
                current_cost,
                candidate_cost,
                temperature,
                rng,
            ):
                current_solution = candidate_solution
                current_timing = candidate_timing
                current_cost = candidate_cost
                accepted_moves += 1

            if candidate_cost < best_cost:
                best_solution = candidate_solution
                best_timing = candidate_timing
                best_cost = candidate_cost

            iterations += 1
            temperature *= config.cooling_factor

        return OptimizationResult(
            best_solution=best_solution,
            best_timing=best_timing,
            best_cost=best_cost,
            iterations=iterations,
            accepted_moves=accepted_moves,
        )


def _validate_config(config: SAConfig) -> None:
    if config.initial_temperature <= 0:
        raise ValueError("Initial temperature must be positive.")
    if config.minimum_temperature < 0:
        raise ValueError("Minimum temperature must be non-negative.")
    if not 0 < config.cooling_factor < 1:
        raise ValueError("Cooling factor must satisfy 0 < alpha < 1.")
    if config.max_iterations < 0:
        raise ValueError("Maximum iterations must be non-negative.")
