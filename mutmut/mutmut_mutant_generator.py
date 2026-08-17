import os
import subprocess
import sys
import tempfile
from pathlib import Path

from helpers import load_dataset, run_pipeline, BaseArgumentParser, ExperimentLogger

_VENV_BIN = Path(sys.executable).parent
MUTMUT = str(_VENV_BIN / "mutmut")
PYTHON = str(_VENV_BIN / "python")


def get_args():
    return (
        BaseArgumentParser(
            "Mutmut baseline: generate surviving mutants via traditional mutation testing."
        )
        .add_argument(
            "--timeout",
            type=int,
            default=300,  # 5min
            help="Per-problem timeout in seconds for mutmut run (default: 120)",
        )
        .parse()
    )


def parse_mutmut_results(output: str) -> dict[str, list[str]]:
    """
    Parse `mutmut results --all True` output into {status: [mutant_names]}.

    mutmut 3.x output format (one mutant per line):
        solution.x_add__mutmut_1: killed
        solution.x_multiply__mutmut_2: survived
        solution.x_foo__mutmut_3: not checked
    """
    buckets: dict[str, list[str]] = {
        "survived": [],
        "killed": [],
        "timeout": [],
        "suspicious": [],
        "no tests": [],
        "not checked": [],
        "skipped": [],
    }
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if ": " not in line:
            continue
        name, _, status = line.partition(": ")
        name = name.strip()
        status = status.strip().lower()
        if status in buckets:
            buckets[status].append(name)
    return buckets


def _get_mutant_diff(mutant_name: str, cwd: str) -> str:
    proc = subprocess.run(
        [MUTMUT, "show", mutant_name],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def _apply_and_read(
    mutant_name: str, src_path: str, original_code: str, cwd: str
) -> str:
    """Apply a mutant, read the modified file, then restore the original."""
    subprocess.run([MUTMUT, "apply", mutant_name], cwd=cwd, capture_output=True)
    with open(src_path) as f:
        mutant_code = f.read()
    with open(src_path, "w") as f:
        f.write(original_code)
    return mutant_code


def run_mutmut_for_problem(canonical_solution: str, timeout: int) -> list[dict]:
    """
    Spin up a temporary workspace and run mutmut.
    Return all generated mutants with their mutmut status and diffs.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "solution.py")

        with open(src_path, "w") as f:
            f.write(canonical_solution)

        # Explicitly point mutmut at the venv's pytest so it works in subprocesses
        # where the venv may not be shell-activated.
        with open(os.path.join(tmpdir, "setup.cfg"), "w") as f:
            f.write(
                f"[mutmut]\n"
                f"paths_to_mutate=solution.py\n"
                f"tests_dir=.\n"
                f"runner={PYTHON} -m pytest -x -q\n"
            )

        try:
            subprocess.run(
                [MUTMUT, "run"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            print(f"[!] mutmut run timed out after {timeout} seconds.")
            return []

        # mutmut 3.x: results --all True shows every mutant with its status
        results_proc = subprocess.run(
            [MUTMUT, "results", "--all", "True"],
            cwd=tmpdir,
            capture_output=True,
            text=True,
        )
        status_map = parse_mutmut_results(results_proc.stdout)

        # Return all mutants, regardless of mutmut status.
        # The pipeline will decide the final status for our purposes.
        mutants = []
        for status in status_map.keys():
            for mutant_name in status_map[status]:
                mutants.append(
                    {
                        "mutant_name": mutant_name,
                        "mutmut_status": status,
                        "mutated_code": _apply_and_read(
                            mutant_name, src_path, canonical_solution, tmpdir
                        ),
                        "diff": _get_mutant_diff(mutant_name, tmpdir),
                    }
                )

        return mutants


def make_generate_fn(per_problem_timeout):
    def generate_fn(problem_statement, canonical_solution, base_tests, args):
        return run_mutmut_for_problem(
            canonical_solution=canonical_solution, timeout=per_problem_timeout
        )

    return generate_fn


def main():
    args = get_args()
    args.author = os.path.basename(os.path.dirname(__file__))
    logger = ExperimentLogger(args=args)

    dataset, dataset_name = load_dataset(args.dataset)

    run_pipeline(
        args=args,
        logger=logger,
        dataset_name=dataset_name,
        dataset=dataset,
        mutant_generator_fn=make_generate_fn(args.timeout),
    )


if __name__ == "__main__":
    main()
