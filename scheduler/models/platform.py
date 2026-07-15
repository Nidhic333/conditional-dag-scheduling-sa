"""Hardware platform and communication resource models."""

from __future__ import annotations

from dataclasses import dataclass

from scheduler.models.common import ECUId


@dataclass(frozen=True, slots=True)
class ECU:
    """Electronic control unit that can execute mapped tasks."""

    id: ECUId


@dataclass(frozen=True, slots=True)
class Platform:
    """Execution and communication platform configuration."""

    ecus: tuple[ECU, ...]
    communication_cycle_length: float
    slots_per_cycle: int
