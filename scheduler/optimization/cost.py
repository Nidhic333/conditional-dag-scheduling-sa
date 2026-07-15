"""Cost function for optimization."""

from __future__ import annotations

from typing import Protocol

from scheduler.models.timing import TimingAnalysisResult


class CostFunction(Protocol):
    """Computes scalar optimization cost from timing analysis."""

    def compute(self, timing: TimingAnalysisResult) -> float:
        """Return the cost for an evaluated solution."""
        ...


class DeadlineCostFunction:
    """Computes Cost(S) = WCED - Deadline."""

    def compute(self, timing: TimingAnalysisResult) -> float:
        """Return positive values for deadline violations."""
        return timing.wced - timing.deadline
