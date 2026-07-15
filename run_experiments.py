from examples.figure2 import build_figure2

from scheduler.analysis.critical_segments import DefaultCriticalSegmentAnalyzer
from scheduler.analysis.message_analysis import DefaultMessageAnalyzer
from scheduler.analysis.extended_dag_builder import DefaultExtendedDAGBuilder

from scheduler.algorithms.task_mapping import CriticalPathTaskMappingAlgorithm
from scheduler.algorithms.priority_assignment import (
    DistanceBasedPriorityAssignmentAlgorithm,
)
from scheduler.algorithms.message_scheduling import (
    ConditionalMessageSchedulingAlgorithm,
)
from scheduler.algorithms.timing_analysis import (
    DependencyAwareTimingAnalyzer,
)

from scheduler.pipeline.scheduling_pipeline import (
    DefaultSchedulingPipeline,
)

from scheduler.optimization.simulated_annealing import (
    SimulatedAnnealingOptimizer,
)

from scheduler.config import SAConfig
from scheduler.models.platform import ECU, Platform


def main():

    graph = build_figure2()

    platform = Platform(
        ecus=(
            ECU("ECU1"),
            ECU("ECU2"),
        ),
        communication_cycle_length=10.0,
        slots_per_cycle=4,
    )

    critical = DefaultCriticalSegmentAnalyzer()

    task_mapping = CriticalPathTaskMappingAlgorithm()

    priority = DistanceBasedPriorityAssignmentAlgorithm()

    message_analyzer = DefaultMessageAnalyzer()

    message_scheduler = ConditionalMessageSchedulingAlgorithm()

    extended_builder = DefaultExtendedDAGBuilder()

    timing = DependencyAwareTimingAnalyzer()

    pipeline = DefaultSchedulingPipeline(
        critical_segment_analyzer=critical,
        task_mapping_algorithm=task_mapping,
        priority_assignment_algorithm=priority,
        message_analyzer=message_analyzer,
        message_scheduling_algorithm=message_scheduler,
        extended_dag_builder=extended_builder,
        timing_analyzer=timing,
    )

    optimizer = SimulatedAnnealingOptimizer(
        pipeline=pipeline,
        critical_segment_analyzer=critical,
    )

    config = SAConfig(
        initial_temperature=100,
        minimum_temperature=1,
        cooling_factor=0.95,
        max_iterations=500,
        random_seed=42,
    )

    deadline = 100

    result = optimizer.optimize(
        graph=graph,
        platform=platform,
        deadline=deadline,
        config=config,
    )

    print("=" * 70)
    print("        CONDITIONAL DAG SCHEDULING USING SIMULATED ANNEALING")
    print("=" * 70)

    print("\nGENERAL INFORMATION")
    print("-" * 70)
    print(f"Number of Tasks        : {len(graph.tasks)}")
    print(f"Number of ECUs         : {len(platform.ecus)}")
    print(f"Deadline               : {deadline}")
    print(f"Cooling Factor (α)     : {config.cooling_factor}")
    print(f"Initial Temperature    : {config.initial_temperature}")
    print(f"Minimum Temperature    : {config.minimum_temperature}")
    print(f"Maximum Iterations     : {config.max_iterations}")

    print("\nOPTIMIZATION RESULT")
    print("-" * 70)
    print(f"Best WCED              : {result.best_timing.wced}")
    print(f"Deadline               : {result.best_timing.deadline}")
    print(f"Best Cost              : {result.best_cost}")
    print(f"Schedulable            : {'YES' if result.best_timing.schedulable else 'NO'}")
    print(f"Iterations Performed   : {result.iterations}")
    print(f"Accepted Moves         : {result.accepted_moves}")

    if result.iterations > 0:
        ratio = (result.accepted_moves / result.iterations) * 100
        print(f"Acceptance Ratio       : {ratio:.2f}%")

    print("\nTASK TO ECU MAPPING")
    print("-" * 70)

    mapping = dict(result.best_solution.mapping.task_to_ecu)

    for task in sorted(mapping.keys()):
        print(f"{task:<15} ---> {mapping[task]}")

    print("\nTASK PRIORITIES")
    print("-" * 70)

    priorities = dict(result.best_solution.priorities.priority_by_task)

    for task, priority in sorted(priorities.items(), key=lambda x: x[1]):
        print(f"{task:<15} Priority {priority}")

    print("\nMESSAGE SCHEDULE")
    print("-" * 70)

    schedule = dict(result.best_solution.message_schedule.assignments)

    for msg in sorted(schedule.keys()):
        slot = schedule[msg]
        print(f"{msg:<20} Cycle {slot.cycle:<3} Slot {slot.slot}")

    print("\nSUMMARY")
    print("-" * 70)
    print("✓ Initial solution generated using Algorithms 1–3")
    print("✓ Timing evaluated using Algorithm 4")
    print("✓ Schedule optimized using Simulated Annealing (Algorithm 5)")
    print("✓ Best feasible schedule returned")

    print("=" * 70)


if __name__ == "__main__":
    main()