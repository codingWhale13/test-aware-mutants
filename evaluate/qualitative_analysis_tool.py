import difflib
import json
import os
import re
from pathlib import Path

from helpers import get_prompt_and_canonical_solution, load_dataset


# ANSI color codes for terminal
class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    RED = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"


def sanitize_filename_component(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_") or "unknown"


def load_metadata(input_path: Path):
    meta_path = input_path.with_name("metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_output_path(
    input_path: Path, meta: dict, output_arg: str | None, multiple_inputs: bool
):
    model_short = sanitize_filename_component(
        meta.get("model", "unknown").split("/")[-1]
    )
    prompt_id = sanitize_filename_component(meta.get("prompt_id", "unknown"))
    default_name = f"qualitative_labels_{model_short}_{prompt_id}.csv"

    if output_arg is None:
        return input_path.with_name(default_name)

    output_path = Path(output_arg)

    if multiple_inputs and output_path.suffix:
        raise ValueError(
            "When passing multiple input files, --output must be omitted or point to a directory."
        )

    if output_path.suffix.lower() == ".csv" and not multiple_inputs:
        return output_path

    output_path.mkdir(parents=True, exist_ok=True)
    return output_path / default_name


TAXONOMY = {
    "1": "Equivalent - Identical or cosmetic (spacing, renaming, comments only)",
    "2": "Equivalent - Semantic refactoring (different code, perfectly identical math/logic)",
    "3": "Equivalent - Out-of-spec bug (bug requires inputs that are explicitly forbidden by the prompt)",
    "4": "Equivalent - Dead code (bug is placed in an unreachable execution branch)",
    "5": "Non-Equivalent - High-risk fault (real edge-case bug -> true oracle gap)",
    "6": "Non-Equivalent - Contrived fault (real bug, but requires extreme/unrealistic inputs)",
    "s": "Skip for now",
    "q": "Save and quit",
}


def print_colored_diff(canonical, mutant):
    """Prints a unified diff with green/red highlighting."""
    canonical_lines = canonical.splitlines(keepends=True)
    mutant_lines = mutant.splitlines(keepends=True)

    diff = difflib.unified_diff(
        canonical_lines,
        mutant_lines,
        fromfile="Canonical Solution",
        tofile="Mutated Code",
        n=5,  # Context lines to show around changes
    )

    print(f"\n{Colors.BOLD}--- CODE DIFF ---{Colors.ENDC}")
    has_diff = False
    for line in diff:
        has_diff = True
        if line.startswith("+") and not line.startswith("+++"):
            print(f"{Colors.GREEN}{line}{Colors.ENDC}", end="")
        elif line.startswith("-") and not line.startswith("---"):
            print(f"{Colors.RED}{line}{Colors.ENDC}", end="")
        elif line.startswith("^"):
            print(f"{Colors.BLUE}{line}{Colors.ENDC}", end="")
        else:
            print(line, end="")

    if not has_diff:
        print(
            f"{Colors.BLUE}No structural differences found (exact match or spacing only).{Colors.ENDC}"
        )
    print("\n")


def extract_thinking(raw_response):
    """Extracts the <thinking> block from the LLM response."""
    if "<thinking>" in raw_response and "</thinking>" in raw_response:
        return raw_response.split("<thinking>")[1].split("</thinking>")[0].strip()
    return "No thinking block found."


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Qualitative Analysis Tool")
    parser.add_argument(
        "--input",
        type=str,
        nargs="+",
        required=True,
        help="One or more UNDETECTED.jsonl files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV file, or output directory when labeling multiple inputs",
    )
    args = parser.parse_args()

    # Pre-load datasets to grab canonical solutions
    print("Loading datasets...")
    datasets = {
        "HumanEval": load_dataset("humaneval")[0],
        "Mbpp": load_dataset("Mbpp")[0],
    }
    multiple_inputs = len(args.input) > 1

    try:
        for input_item in args.input:
            input_path = Path(input_item)
            meta = load_metadata(input_path)
            output_path = build_output_path(
                input_path, meta, args.output, multiple_inputs
            )

            # Load previously labeled tasks for this specific run
            labeled_tasks = {}
            if output_path.exists():
                with open(output_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip() and not line.startswith("task_id"):
                            parts = line.strip().split(",", 1)
                            labeled_tasks[parts[0]] = parts[1]

            # Load mutants to review
            mutants = []
            with open(input_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        mutants.append(json.loads(line.strip()))

            total_mutants = len(mutants)
            write_header = not output_path.exists()
            with open(output_path, "a", encoding="utf-8") as out_file:
                if write_header:
                    out_file.write("task_id,label_code,label_text\n")

                print(
                    f"\n{Colors.BOLD}Starting Qualitative Review.{Colors.ENDC} Found {total_mutants} mutants in {input_path}."
                )

                for index, mutant in enumerate(mutants):
                    task_id = mutant["task_id"]

                    if task_id in labeled_tasks:
                        continue

                    # Clear terminal for clean view
                    os.system("cls" if os.name == "nt" else "clear")

                    dataset_name = task_id.split("/")[0]  # e.g., "HumanEval" or "MBPP"
                    dataset = datasets.get(dataset_name)

                    if not dataset or task_id not in dataset:
                        print(
                            f"{Colors.RED}Task {task_id} not found in loaded datasets. Skipping.{Colors.ENDC}"
                        )
                        continue

                    problem = dataset[task_id]
                    prompt, canonical_solution = get_prompt_and_canonical_solution(
                        problem, dataset_name.lower()
                    )

                    # Display UI
                    print(
                        f"{Colors.HEADER}{Colors.BOLD}Progress: [{index + 1}/{total_mutants}]{Colors.ENDC} | Task: {task_id}"
                    )
                    print("=" * 80)

                    print(f"{Colors.BOLD}PROBLEM STATEMENT:{Colors.ENDC}")
                    print(prompt.strip() + "\n")

                    print(f"{Colors.BOLD}LLM THINKING:{Colors.ENDC}")
                    print(
                        f"{Colors.BLUE}{extract_thinking(mutant['raw_response'])}{Colors.ENDC}"
                    )

                    print_colored_diff(
                        canonical_solution.strip(), mutant["mutated_code"].strip()
                    )

                    # Display Options
                    print("=" * 80)
                    for key, desc in TAXONOMY.items():
                        print(f"[{key}] {desc}")

                    # Input loop
                    while True:
                        choice = (
                            input(
                                f"\n{Colors.BOLD}Select label (1-6, s to skip, q to quit): {Colors.ENDC}"
                            )
                            .strip()
                            .lower()
                        )

                        if choice in TAXONOMY:
                            if choice == "q":
                                print("Saving and exiting...")
                                return
                            elif choice == "s":
                                print("Skipping...")
                                break
                            else:
                                label_text = TAXONOMY[choice]
                                out_file.write(f'{task_id},{choice},"{label_text}"\n')
                                out_file.flush()  # Ensure it saves immediately
                                labeled_tasks[task_id] = choice
                                break
                        else:
                            print(
                                f"{Colors.RED}Invalid choice. Try again.{Colors.ENDC}"
                            )

            print(f"Labels saved to {output_path}")

    except KeyboardInterrupt:
        print("\nProcess interrupted. Saving progress...")
    finally:
        print("\nSession ended.")


if __name__ == "__main__":
    main()
