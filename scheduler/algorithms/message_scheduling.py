"""Algorithm 3: conditional message scheduling."""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from scheduler.analysis.message_analysis import MessageAnalysisResult
from scheduler.models.common import MessageId
from scheduler.models.graph import ConditionalDAG
from scheduler.models.messages import MessageSchedule, MessageSlot
from scheduler.models.platform import Platform
from scheduler.models.solution import PriorityAssignment, TaskMapping


class MessageSchedulingAlgorithm(Protocol):
    """Generates Sm, the message schedule."""

    def generate(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        mapping: TaskMapping,
        priorities: PriorityAssignment,
        message_analysis: MessageAnalysisResult,
    ) -> MessageSchedule:
        """Generate cycle and slot assignments for effective messages."""
        ...


class ConditionalMessageSchedulingAlgorithm:
    """Default implementation of Algorithm 3."""
 
    def generate(
        self,
        graph: ConditionalDAG,
        platform: Platform,
        mapping: TaskMapping,
        priorities: PriorityAssignment,
        message_analysis: MessageAnalysisResult,
    ) -> MessageSchedule:
        """Generate cycle and slot assignments for every effective message."""
        del graph, mapping, priorities
        if platform.slots_per_cycle <= 0:
            raise ValueError("At least one communication slot per cycle is required.")

        effective_messages = message_analysis.effective_messages
        if not effective_messages:
            return MessageSchedule({})

        assigned_cycles = _assign_cycles(
            effective_messages=tuple(message.id for message in effective_messages),
            message_analysis=message_analysis,
            slots_per_cycle=platform.slots_per_cycle,
        )
        assignments = _assign_slots(
            assigned_cycles=assigned_cycles,
            message_analysis=message_analysis,
            slots_per_cycle=platform.slots_per_cycle,
        )
        return MessageSchedule(assignments)


def _assign_cycles(
    effective_messages: tuple[MessageId, ...],
    message_analysis: MessageAnalysisResult,
    slots_per_cycle: int,
) -> dict[MessageId, int]:
    ranked_messages = _rank_messages(effective_messages, message_analysis)
    cycle_loads: dict[int, int] = defaultdict(int)
    assigned_cycles: dict[MessageId, int] = {}
    round_robin_offset = 0

    for message_id in ranked_messages:
        window = message_analysis.windows[message_id]
        feasible_cycles = list(range(window.earliest_cycle, window.latest_cycle + 1))
        if not feasible_cycles:
            raise ValueError(f"Message {message_id} has no feasible cycles.")

        rotated_cycles = (
            feasible_cycles[round_robin_offset % len(feasible_cycles) :]
            + feasible_cycles[: round_robin_offset % len(feasible_cycles)]
        )
        selected_cycle = next(
            (
                cycle
                for cycle in rotated_cycles
                if cycle_loads[cycle] < slots_per_cycle
            ),
            None,
        )
        if selected_cycle is None:
            raise ValueError(
                f"No slot capacity remains in the feasible cycle window for {message_id}."
            )

        assigned_cycles[message_id] = selected_cycle
        cycle_loads[selected_cycle] += 1
        round_robin_offset += 1

    return assigned_cycles


def _assign_slots(
    assigned_cycles: dict[MessageId, int],
    message_analysis: MessageAnalysisResult,
    slots_per_cycle: int,
) -> dict[MessageId, MessageSlot]:
    assignments: dict[MessageId, MessageSlot] = {}
    occupied_slots_by_cycle: dict[int, set[int]] = defaultdict(set)
    mux_slot_by_set = _assign_multiplexing_slots(
        assigned_cycles,
        message_analysis,
        slots_per_cycle,
        occupied_slots_by_cycle,
    )
    message_to_mux_slot = {
        message_id: slot
        for message_ids, slot in mux_slot_by_set.items()
        for message_id in message_ids
    }

    for message_id in _rank_messages(tuple(assigned_cycles), message_analysis):
        cycle = assigned_cycles[message_id]
        if message_id in message_to_mux_slot:
            slot = message_to_mux_slot[message_id]
        else:
            slot = _first_available_slot(
                occupied_slots_by_cycle[cycle],
                slots_per_cycle,
            )
            occupied_slots_by_cycle[cycle].add(slot)
        assignments[message_id] = MessageSlot(cycle=cycle, slot=slot)

    return assignments


def _assign_multiplexing_slots(
    assigned_cycles: dict[MessageId, int],
    message_analysis: MessageAnalysisResult,
    slots_per_cycle: int,
    occupied_slots_by_cycle: dict[int, set[int]],
) -> dict[tuple[MessageId, ...], int]:
    mux_slots: dict[tuple[MessageId, ...], int] = {}

    for mux_set in message_analysis.multiplexing_sets:
        message_ids = tuple(
            message_id
            for message_id in mux_set.message_ids
            if message_id in assigned_cycles
        )
        if not message_ids:
            continue

        cycles = {assigned_cycles[message_id] for message_id in message_ids}
        selected_slot = _first_slot_available_in_all_cycles(
            cycles,
            occupied_slots_by_cycle,
            slots_per_cycle,
        )
        for cycle in cycles:
            occupied_slots_by_cycle[cycle].add(selected_slot)
        mux_slots[message_ids] = selected_slot

    return mux_slots


def _rank_messages(
    message_ids: tuple[MessageId, ...],
    message_analysis: MessageAnalysisResult,
) -> tuple[MessageId, ...]:
    return tuple(
        sorted(
            message_ids,
            key=lambda message_id: (
                0
                if message_id in message_analysis.distance_from_conditional_source
                else 1,
                message_analysis.distance_from_conditional_source.get(message_id, 0),
                message_analysis.source_topological_order.get(message_id, 0),
                message_id,
            ),
        )
    )


def _first_available_slot(
    occupied_slots: set[int],
    slots_per_cycle: int,
) -> int:
    for slot in range(1, slots_per_cycle + 1):
        if slot not in occupied_slots:
            return slot
    raise ValueError("No communication slot is available in the selected cycle.")


def _first_slot_available_in_all_cycles(
    cycles: set[int],
    occupied_slots_by_cycle: dict[int, set[int]],
    slots_per_cycle: int,
) -> int:
    for slot in range(1, slots_per_cycle + 1):
        if all(slot not in occupied_slots_by_cycle[cycle] for cycle in cycles):
            return slot
    raise ValueError("No shared slot is available for a multiplexing set.")
