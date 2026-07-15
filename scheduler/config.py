"""Configuration dataclasses for scheduling and optimization."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SchedulingConfig:
    """Application-level scheduling configuration."""

    deadline: float


@dataclass(frozen=True, slots=True)
class SAConfig:
    """Simulated annealing configuration."""

    initial_temperature: float
    minimum_temperature: float
    cooling_factor: float
    max_iterations: int
    random_seed: int | None = None
