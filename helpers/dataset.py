import re

from evalplus.data import get_human_eval_plus, get_mbpp_plus


def load_dataset(dataset_name: str) -> tuple:
    "Returns (dataset, prefix)"
    if dataset_name == "humaneval":
        return get_human_eval_plus(), "HumanEval"
    else:
        return get_mbpp_plus(), "Mbpp"


def resolve_target_ids(args, dataset: dict) -> list[int]:
    all_ids = sorted(int(k.split("/")[1]) for k in dataset.keys())
    if args.all:
        return all_ids
    if args.limit:
        return all_ids[: args.limit]
    if args.range:
        return list(range(args.range[0], args.range[1] + 1))
    if args.task_ids:
        return sorted(args.task_ids)
    return []


def get_prompt_and_canonical_solution(problem, dataset_name) -> tuple[str, str]:
    """
    While "prompt" and "canonical_solution" keys exist in both in HumanEval and MBPP,
    their exact content and formatting differ, so we need dataset-specific parsing logic.
    """
    if dataset_name == "mbpp":
        return problem["prompt"].strip(" \n\t\"'"), problem["canonical_solution"]
    elif dataset_name == "humaneval":
        # Prompt contains (1) imports+helpers, (2) function signature, and (3) docstring
        # Edge case: Sometimes, there are more than one functions in the prompt
        prompt = problem["prompt"].replace("'''", '"""')  # Normalize for robustness
        chunks = prompt.split('"""', -2)
        helpers_and_signature, docstring = '"""'.join(chunks[:-2]), '"""'.join(
            chunks[-2:]
        )

        # Strip leading spaces + docstring end, as well as indents at line beginnings
        clean_prompt = re.sub(r"\n\s+", "\n", docstring.strip(' \n\t"'))

        # Merge what belongs together: imports + signature + solution code
        solution_code = helpers_and_signature + problem["canonical_solution"].lstrip()

        return clean_prompt, solution_code
    else:
        raise ValueError(f"Unknown {dataset_name=}")


def get_base_tests_str(problem: dict, dataset_name: str) -> str:
    if dataset_name.lower() == "mbpp":
        base_tests = problem["assertion"]
        return base_tests.strip()

    # For HumanEval, we need to clean the test string a bit to avoid confusion in the prompt.
    assert dataset_name.lower() == "humaneval", f"Unknown dataset: {dataset_name}"

    # Remove the METADATA dictionary entirely (handles multiline)
    base_tests = problem["test"]
    base_tests = re.sub(
        r"METADATA\s*=\s*\{.*?\}(?=\n|$)", "", base_tests, flags=re.DOTALL
    )

    # Remove the function definition wrapper
    base_tests = re.sub(r"def\s+check\(.*?\):", "", base_tests)

    # Clean up the remaining lines: strip leading whitespace to remove indentation
    lines = [line.strip() for line in base_tests.splitlines()]

    # Replace generic "candidate" function name with actual function name
    lines = [line.replace("candidate", problem["entry_point"], 1) for line in lines]

    # Filter out empty lines and rejoin
    base_tests = "\n".join(line for line in lines if line)

    return base_tests
