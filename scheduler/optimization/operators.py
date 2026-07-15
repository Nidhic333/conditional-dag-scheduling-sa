"""Neighbour operators for Algorithm 5."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from random import Random
from typing import Protocol

from scheduler.analysis.critical_segments import CriticalAnalysisResult
from scheduler.analysis.message_analysis import DefaultMessageAnalyzer
from scheduler.models.common import ECUId, MessageId, TaskId
from scheduler.models.graph import ConditionalDAG
from scheduler.models.messages import MessageSchedule, MessageSlot
from scheduler.models.platform import Platform
from scheduler.models.solution import PriorityAssignment, Solution, TaskMapping
from scheduler.models.timing import TimingAnalysisResult
from scheduler.optimization.change import ScheduleChange


class NeighbourOperatorName(str, Enum):
    """Supported neighbourhood operators from Algorithm 5."""

    TASK_MIGRATION = "task_migration"
    TASK_SWAP = "task_swap"
    CRITICAL_PATH_MODIFICATION = "critical_path_modification"
    CRITICAL_SEGMENT_MODIFICATION = "critical_segment_modification"
    PRIORITY_SWAP = "priority_swap"
    MESSAGE_SLOT_REASSIGNMENT = "message_slot_reassignment"
    MESSAGE_CYCLE_REASSIGNMENT = "message_cycle_reassignment"
    MESSAGE_SWAP = "message_swap"


@dataclass(frozen=True, slots=True)
class NeighbourContext:
    """Read-only context available to neighbourhood operators."""

    graph: ConditionalDAG
    platform: Platform
    rng: Random
    timing_result: TimingAnalysisResult | None = None
    critical_analysis: CriticalAnalysisResult | None = None


@dataclass(frozen=True, slots=True)
class NeighbourMove:
    """Result of applying one neighbourhood operator."""

    solution: Solution
    change: ScheduleChange
    operator_name: NeighbourOperatorName


class NeighbourOperator(Protocol):
    """Produces a modified immutable solution."""

    name: NeighbourOperatorName
    change: ScheduleChange

    def apply(
        self,
        solution: Solution,
        context: NeighbourContext,
    ) -> NeighbourMove:
        """Return a neighbour solution and describe the changed component."""
        ...


class InfeasibleNeighbourError(ValueError):
    """Raised when an operator cannot produce a feasible neighbour."""


class TaskMigrationOperator:
    """Move one task to another ECU."""

    name = NeighbourOperatorName.TASK_MIGRATION
    change = ScheduleChange.MAPPING_CHANGED

    def apply(self, solution: Solution, context: NeighbourContext) -> NeighbourMove:
        task_id = context.rng.choice(tuple(solution.mapping.task_to_ecu))
        current_ecu = solution.mapping.task_to_ecu[task_id]
        target_ecus = [
            ecu.id for ecu in context.platform.ecus if ecu.id != current_ecu
        ]
        if not target_ecus:
            raise InfeasibleNeighbourError("Task migration requires at least two ECUs.")

        mapping = dict(solution.mapping.task_to_ecu)
        mapping[task_id] = context.rng.choice(target_ecus)
        return _mapping_move(solution, mapping, self.change, self.name)


class TaskSwapOperator:
    """Exchange ECU assignments of two tasks mapped on different ECUs."""

    name = NeighbourOperatorName.TASK_SWAP
    change = ScheduleChange.MAPPING_CHANGED

    def apply(self, solution: Solution, context: NeighbourContext) -> NeighbourMove:
        tasks = tuple(solution.mapping.task_to_ecu)
        pairs = [
            (a, b)
            for index, a in enumerate(tasks)
            for b in tasks[index + 1 :]
            if solution.mapping.task_to_ecu[a] != solution.mapping.task_to_ecu[b]
        ]
        if not pairs:
            raise InfeasibleNeighbourError("Task swap requires tasks on different ECUs.")

        first, second = context.rng.choice(pairs)
        mapping = dict(solution.mapping.task_to_ecu)
        mapping[first], mapping[second] = mapping[second], mapping[first]
        return _mapping_move(solution, mapping, self.change, self.name)


class CriticalPathModificationOperator:
    """Modify the ECU assignment of one task in the current critical path."""

    name = NeighbourOperatorName.CRITICAL_PATH_MODIFICATION
    change = ScheduleChange.MAPPING_CHANGED

    def apply(self, solution: Solution, context: NeighbourContext) -> NeighbourMove:
        if context.critical_analysis is None or not context.critical_analysis.critical_paths:
            raise InfeasibleNeighbourError("Critical path analysis is unavailable.")

        path = context.critical_analysis.critical_paths[0]
        task_id = context.rng.choice(path.task_ids)
        mapping = _move_task_to_other_ecu(solution, context.platform, context.rng, task_id)
        return _mapping_move(solution, mapping, self.change, self.name)


class CriticalSegmentModificationOperator:
    """Modify the ECU assignment of one task in a critical branch segment."""

    name = NeighbourOperatorName.CRITICAL_SEGMENT_MODIFICATION
    change = ScheduleChange.MAPPING_CHANGED

    def apply(self, solution: Solution, context: NeighbourContext) -> NeighbourMove:
        if (
            context.critical_analysis is None
            or not context.critical_analysis.branch_critical_segments
        ):
            raise InfeasibleNeighbourError("Critical segment analysis is unavailable.")

        segments = [
            segment
            for segment in context.critical_analysis.branch_critical_segments
            if segment.task_ids
        ]
        if not segments:
            raise InfeasibleNeighbourError("No non-empty critical segments exist.")

        segment = context.rng.choice(tuple(segments))
        task_id = context.rng.choice(segment.task_ids)
        mapping = _move_task_to_other_ecu(solution, context.platform, context.rng, task_id)
        return _mapping_move(solution, mapping, self.change, self.name)


class PrioritySwapOperator:
    """Exchange priorities of two tasks mapped on the same ECU."""

    name = NeighbourOperatorName.PRIORITY_SWAP
    change = ScheduleChange.PRIORITY_CHANGED

    def apply(self, solution: Solution, context: NeighbourContext) -> NeighbourMove:
        tasks_by_ecu = _tasks_by_ecu(solution.mapping)
        candidate_ecus = [
            ecu_id for ecu_id, task_ids in tasks_by_ecu.items() if len(task_ids) >= 2
        ]
        if not candidate_ecus:
            raise InfeasibleNeighbourError("Priority swap requires two tasks on one ECU.")

        ecu_id = context.rng.choice(tuple(candidate_ecus))
        first, second = context.rng.sample(tasks_by_ecu[ecu_id], 2)
        priorities = dict(solution.priorities.priority_by_task)
        priorities[first], priorities[second] = priorities[second], priorities[first]
        return NeighbourMove(
            solution=Solution(
                solution.mapping,
                PriorityAssignment(priorities),
                solution.message_schedule,
            ),
            change=self.change,
            operator_name=self.name,
        )


class MessageSlotReassignmentOperator:
    """Assign an effective message to another feasible slot in its cycle."""

    name = NeighbourOperatorName.MESSAGE_SLOT_REASSIGNMENT
    change = ScheduleChange.MESSAGE_SCHEDULE_CHANGED

    def apply(self, solution: Solution, context: NeighbourContext) -> NeighbourMove:
        analysis = _message_analysis(solution, context)
        schedule = dict(solution.message_schedule.assignments)
        if not schedule:
            raise InfeasibleNeighbourError("No scheduled messages exist.")

        message_id = context.rng.choice(tuple(schedule))
        current = schedule[message_id]
        mux_group = _mux_group(message_id, analysis)
        occupied = _occupied_slots_by_cycle(schedule, exclude=mux_group)
        candidate_slots = [
            slot
            for slot in range(1, context.platform.slots_per_cycle + 1)
            if slot != current.slot
            and all(slot not in occupied[schedule[mid].cycle] for mid in mux_group)
        ]
        if not candidate_slots:
            raise InfeasibleNeighbourError("No alternate feasible slot is available.")

        new_slot = context.rng.choice(candidate_slots)
        for member_id in mux_group:
            if member_id in schedule:
                old = schedule[member_id]
                schedule[member_id] = MessageSlot(cycle=old.cycle, slot=new_slot)
        return _message_schedule_move(solution, schedule, self.change, self.name)


class MessageCycleReassignmentOperator:
    """Assign an effective message to another feasible communication cycle."""

    name = NeighbourOperatorName.MESSAGE_CYCLE_REASSIGNMENT
    change = ScheduleChange.MESSAGE_SCHEDULE_CHANGED

    def apply(self, solution: Solution, context: NeighbourContext) -> NeighbourMove:
        analysis = _message_analysis(solution, context)
        schedule = dict(solution.message_schedule.assignments)
        if not schedule:
            raise InfeasibleNeighbourError("No scheduled messages exist.")

        message_id = context.rng.choice(tuple(schedule))
        current = schedule[message_id]
        window = analysis.windows[message_id]
        mux_group = _mux_group(message_id, analysis)
        occupied = _occupied_slots_by_cycle(schedule, exclude=(message_id,))
        candidate_cycles = [
            cycle
            for cycle in range(window.earliest_cycle, window.latest_cycle + 1)
            if cycle != current.cycle
            and current.slot not in occupied[cycle]
        ]
        if not candidate_cycles:
            raise InfeasibleNeighbourError("No alternate feasible cycle is available.")

        new_cycle = context.rng.choice(candidate_cycles)
        schedule[message_id] = MessageSlot(cycle=new_cycle, slot=current.slot)
        _validate_mux_slots(schedule, analysis, mux_group)
        return _message_schedule_move(solution, schedule, self.change, self.name)


class MessageSwapOperator:
    """Exchange cycle and slot assignments of two effective messages."""

    name = NeighbourOperatorName.MESSAGE_SWAP
    change = ScheduleChange.MESSAGE_SCHEDULE_CHANGED

    def apply(self, solution: Solution, context: NeighbourContext) -> NeighbourMove:
        analysis = _message_analysis(solution, context)
        schedule = dict(solution.message_schedule.assignments)
        non_mux_messages = [
            message_id
            for message_id in schedule
            if len(_mux_group(message_id, analysis)) == 1
        ]
        if len(non_mux_messages) < 2:
            raise InfeasibleNeighbourError(
                "Message swap requires two non-multiplexed messages."
            )

        first, second = context.rng.sample(non_mux_messages, 2)
        first_slot = schedule[first]
        second_slot = schedule[second]
        if not _cycle_in_window(second_slot.cycle, analysis.windows[first]):
            raise InfeasibleNeighbourError("First swapped cycle violates its window.")
        if not _cycle_in_window(first_slot.cycle, analysis.windows[second]):
            raise InfeasibleNeighbourError("Second swapped cycle violates its window.")

        schedule[first], schedule[second] = second_slot, first_slot
        return _message_schedule_move(solution, schedule, self.change, self.name)


def default_neighbour_operators() -> tuple[NeighbourOperator, ...]:
    """Return all neighbourhood operators listed by Algorithm 5."""
    return (
        TaskMigrationOperator(),
        TaskSwapOperator(),
        CriticalPathModificationOperator(),
        CriticalSegmentModificationOperator(),
        PrioritySwapOperator(),
        MessageSlotReassignmentOperator(),
        MessageCycleReassignmentOperator(),
        MessageSwapOperator(),
    )


def _mapping_move(
    solution: Solution,
    mapping: dict[TaskId, ECUId],
    change: ScheduleChange,
    name: NeighbourOperatorName,
) -> NeighbourMove:
    return NeighbourMove(
        solution=Solution(
            TaskMapping(mapping),
            solution.priorities,
            solution.message_schedule,
        ),
        change=change,
        operator_name=name,
    )


def _message_schedule_move(
    solution: Solution,
    schedule: dict[MessageId, MessageSlot],
    change: ScheduleChange,
    name: NeighbourOperatorName,
) -> NeighbourMove:
    return NeighbourMove(
        solution=Solution(
            solution.mapping,
            solution.priorities,
            MessageSchedule(schedule),
        ),
        change=change,
        operator_name=name,
    )


def _move_task_to_other_ecu(
    solution: Solution,
    platform: Platform,
    rng: Random,
    task_id: TaskId,
) -> dict[TaskId, ECUId]:
    current_ecu = solution.mapping.task_to_ecu[task_id]
    target_ecus = [ecu.id for ecu in platform.ecus if ecu.id != current_ecu]
    if not target_ecus:
        raise InfeasibleNeighbourError("At least two ECUs are required.")
    mapping = dict(solution.mapping.task_to_ecu)
    mapping[task_id] = rng.choice(target_ecus)
    return mapping


def _tasks_by_ecu(mapping: TaskMapping) -> dict[ECUId, list[TaskId]]:
    tasks_by_ecu: dict[ECUId, list[TaskId]] = defaultdict(list)
    for task_id, ecu_id in mapping.task_to_ecu.items():
        tasks_by_ecu[ecu_id].append(task_id)
    return tasks_by_ecu


def _message_analysis(solution: Solution, context: NeighbourContext):
    return DefaultMessageAnalyzer().analyze(
        context.graph,
        context.platform,
        solution.mapping,
        solution.priorities,
    )


def _mux_group(message_id: MessageId, analysis) -> tuple[MessageId, ...]:
    for mux_set in analysis.multiplexing_sets:
        if message_id in mux_set.message_ids:
            return tuple(mux_set.message_ids)
    return (message_id,)


def _occupied_slots_by_cycle(
    schedule: dict[MessageId, MessageSlot],
    exclude: tuple[MessageId, ...] = (),
) -> dict[int, set[int]]:
    occupied: dict[int, set[int]] = defaultdict(set)
    excluded = set(exclude)
    for message_id, slot in schedule.items():
        if message_id not in excluded:
            occupied[slot.cycle].add(slot.slot)
    return occupied


def _validate_mux_slots(
    schedule: dict[MessageId, MessageSlot],
    analysis,
    message_ids: tuple[MessageId, ...],
) -> None:
    for message_id in message_ids:
        group = [
            schedule[member_id].slot
            for member_id in _mux_group(message_id, analysis)
            if member_id in schedule
        ]
        if len(set(group)) > 1:
            raise InfeasibleNeighbourError("Cycle reassignment violated mux slots.")


def _cycle_in_window(cycle: int, window) -> bool:
    return window.earliest_cycle <= cycle <= window.latest_cycle
