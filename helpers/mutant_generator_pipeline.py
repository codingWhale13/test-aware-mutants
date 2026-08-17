import math
import time
from collections.abc import Callable

from helpers import (
    ExperimentLogger,
    get_base_tests_str,
    get_prompt_and_canonical_solution,
    resolve_target_ids,
    run_tests,
)


def is_equal(a, b, tol=1e-6):
    """Check equality, forgiving float precision issues."""

    # Exact equality (handles str, int, bool, None, and identical floats)
    if a == b:
        return True

    # Float forgiveness (handles float vs float, and int vs float)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # Prevent treating True/False as 1/0 for strictness
        # NOTE: bool type is subclass of int in Python
        if isinstance(a, bool) or isinstance(b, bool):
            return False

        # Handle NaN (Python treats NaN != NaN by default)
        if isinstance(a, float) and isinstance(b, float):
            if math.isnan(a) and math.isnan(b):
                return True

        try:
            return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
        except OverflowError:
            return False

    # Handle nested lists and tuples
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(is_equal(x, y, tol) for x, y in zip(a, b))

    # Handle nested dicts
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(is_equal(a[k], b[k], tol) for k in a)

    return False


def count_differences(l1: list, l2: list) -> int:
    if len(l1) != len(l2):
        raise ValueError("Output lists have different lengths, cannot compare")
    return sum(not is_equal(a, b) for a, b in zip(l1, l2))


def determine_status(
    mutant: dict,
    base_inputs: list,
    plus_inputs: list,
    base_outputs_true: list,
    plus_outputs_true: list,
    entry_point: str,
) -> dict:
    mutated_code = mutant["mutated_code"]
    base_outputs_mutant = run_tests(
        code=mutated_code, entry_point=entry_point, test_inputs=base_inputs
    )

    if isinstance(base_outputs_mutant, str):
        mutant["status"] = "INVALID"
        mutant["error_type"] = base_outputs_mutant
        return mutant

    base_diff = count_differences(base_outputs_mutant, base_outputs_true)
    mutant["base_kill_count"] = base_diff
    mutant["base_total"] = len(base_outputs_true)
    mutant["base_kill_rate"] = base_diff / mutant["base_total"]
    if base_diff > 0:
        mutant["status"] = "REJECTED"
        return mutant

    plus_outputs_mutant = run_tests(
        code=mutated_code,
        entry_point=entry_point,
        test_inputs=plus_inputs,
    )
    if isinstance(plus_outputs_mutant, str):
        mutant["status"] = "INVALID"
        mutant["error_type"] = plus_outputs_mutant
        return mutant

    plus_diff = count_differences(plus_outputs_mutant, plus_outputs_true)
    mutant["oracle_kill_count"] = plus_diff
    mutant["oracle_total"] = len(plus_outputs_true)
    if mutant["oracle_total"] > 0:
        mutant["oracle_kill_rate"] = plus_diff / mutant["oracle_total"]
    else:
        mutant["oracle_kill_rate"] = 0
    if plus_diff > 0:
        mutant["status"] = "SUCCESS"
    else:
        mutant["status"] = "UNDETECTED"
    return mutant


def run_pipeline(
    args,
    logger: ExperimentLogger,
    dataset_name: str,
    dataset: dict,
    mutant_generator_fn: Callable,
):
    """
    Common pipeline for generating mutants using LLM or mutmut.

    mutant_generator_fn(problem_statement, canonical_solution, base_tests, args) -> list[dict], with each dict having:
    - mutated_code
    - status
    - any extra fields to log
    """
    target_ids = resolve_target_ids(args, dataset)
    stats = {
        "INVALID": 0,  # A
        "REJECTED": 0,  # B
        "SUCCESS": 0,  # C
        "UNDETECTED": 0,  # D
        "mutants_generated": 0,  # = A + B + C + D
        "problems_attempted": 0,
    }

    for task_id_int in target_ids:
        task_id = f"{dataset_name}/{task_id_int}"
        if task_id not in dataset:
            print(f"[-] Warning: {task_id} not found in dataset.")
            continue

        problem = dataset[task_id]
        print(f"[.] Attempting {task_id=}...")
        stats["problems_attempted"] += 1

        prompt, canonical_solution = get_prompt_and_canonical_solution(
            problem, args.dataset
        )

        base_inputs = problem["base_input"]
        plus_inputs = problem["plus_input"]
        entry_point = problem["entry_point"]

        # Generated expected test outputs for canonical solution, to compare against mutants
        base_outputs_true = run_tests(
            code=canonical_solution, entry_point=entry_point, test_inputs=base_inputs
        )
        assert isinstance(
            base_outputs_true, list
        ), f"Error running canonical solution on base tests: {base_outputs_true}"
        plus_outputs_true = run_tests(
            code=canonical_solution, entry_point=entry_point, test_inputs=plus_inputs
        )
        assert isinstance(
            plus_outputs_true, list
        ), f"Error running canonical solution on plus tests: {plus_outputs_true}"

        # Generate mutant
        base_tests_str = get_base_tests_str(problem, dataset_name=dataset_name)
        t_start = time.perf_counter()
        mutants = mutant_generator_fn(
            problem_statement=prompt,
            canonical_solution=canonical_solution,
            base_tests=base_tests_str,
            args=args,
        )
        elapsed = time.perf_counter() - t_start
        for mutant in mutants:
            mutant["elapsed_seconds"] = round(elapsed / len(mutants), 3)

        for mutant in mutants:
            mutant = determine_status(
                mutant=mutant,
                base_inputs=base_inputs,
                plus_inputs=plus_inputs,
                base_outputs_true=base_outputs_true,
                plus_outputs_true=plus_outputs_true,
                entry_point=entry_point,
            )

            logger.log_single_mutant({"task_id": task_id, **mutant})
            stats[mutant["status"]] += 1

        stats["mutants_generated"] += len(mutants)
        print(f"  -> Generated mutants: {len(mutants)}")

    print("\n=== FINAL STATS ===")
    print("-" * 20)
    print(f"Attempted problems: {stats['problems_attempted']}")
    print(f"Generated mutants: {stats['mutants_generated']}")
    print(f"  -> INVALID: {stats['INVALID']}")
    print(f"  -> REJECTED: {stats['REJECTED']}")
    print(f"  -> SUCCESS: {stats['SUCCESS']}")
    print(f"  -> UNDETECTED: {stats['UNDETECTED']}")
    print("-" * 20)
