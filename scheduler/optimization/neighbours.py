"""Neighbour generation for simulated annealing."""

from __future__ import annotations

from typing import Protocol

from scheduler.models.solution import Solution
from scheduler.optimization.operators import (
    InfeasibleNeighbourError,
    NeighbourContext,
    NeighbourMove,
    NeighbourOperator,
    default_neighbour_operators,
)


class NeighbourGenerator(Protocol):
    """Selects and applies one neighbourhood operator."""

    def generate(
        self,
        solution: Solution,
        context: NeighbourContext,
    ) -> NeighbourMove:
        """Return one neighbouring solution candidate."""
        ...


class RandomNeighbourGenerator:
    """Randomly selects and applies one feasible Algorithm 5 operator."""

    def __init__(
        self,
        operators: tuple[NeighbourOperator, ...] | None = None,
        max_attempts: int = 32,
    ) -> None:
        self.operators = operators or default_neighbour_operators()
        self.max_attempts = max_attempts

    def generate(
        self,
        solution: Solution,
        context: NeighbourContext,
    ) -> NeighbourMove:
        """Return one neighbouring solution candidate."""
        if not self.operators:
            raise InfeasibleNeighbourError("No neighbourhood operators are configured.")

        last_error: InfeasibleNeighbourError | None = None
        for _ in range(self.max_attempts):
            operator = context.rng.choice(self.operators)
            try:
                return operator.apply(solution, context)
            except InfeasibleNeighbourError as exc:
                last_error = exc

        raise InfeasibleNeighbourError(
            f"No feasible neighbour found after {self.max_attempts} attempts."
        ) from last_error
