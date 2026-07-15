"""Pipeline result containers."""

from __future__ import annotations

from dataclasses import dataclass

from scheduler.models.extended_graph import ExtendedDAG
from scheduler.models.solution import Solution
from scheduler.models.timing import TimingAnalysisResult


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Evaluation output produced by the scheduling pipeline."""

    solution: Solution
    extended_graph: ExtendedDAG
    timing: TimingAnalysisResult
