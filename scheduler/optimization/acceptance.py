"""Acceptance criterion for simulated annealing."""

from __future__ import annotations

import math
from random import Random
from typing import Protocol


class AcceptanceCriterion(Protocol):
    """Decides whether a candidate move is accepted."""

    def accept(
        self,
        current_cost: float,
        candidate_cost: float,
        temperature: float,
        rng: Random,
    ) -> bool:
        """Return True if the candidate solution should replace the current one."""
        ...


class MetropolisAcceptanceCriterion:
    """Metropolis acceptance criterion from Algorithm 5."""

    def accept(
        self,
        current_cost: float,
        candidate_cost: float,
        temperature: float,
        rng: Random,
    ) -> bool:
        """Accept improvements and probabilistically accept regressions."""
        delta = candidate_cost - current_cost
        if delta <= 0:
            return True
        if temperature <= 0:
            return False
        return rng.random() < math.exp(-delta / temperature)
