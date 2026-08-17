import os
from helpers import (
    get_base_tests_str,
    get_prompt_and_canonical_solution,
    load_dataset,
    resolve_target_ids,
    run_tests,
    BaseArgumentParser,
)


def get_args():
    return (
        BaseArgumentParser("Extract EvalPlus problems into human-readable text files.")
        .add_argument(
            "--out-dir", type=str, default="dataset_inspection", help="Output directory"
        )
        .add_argument(
            "--first-n",
            type=int,
            default=5,
            help="Number of extended tests to print with expected outputs",
        )
        .parse()
    )


def main():
    args = get_args()

    print(f"Loading {args.dataset} dataset...")
    dataset, prefix = load_dataset(args.dataset)
    target_ids = resolve_target_ids(args, dataset)

    out_dir = os.path.join(args.out_dir, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    count = 0
    for task_id_int in target_ids:
        full_id = f"{prefix}/{task_id_int}"

        if full_id not in dataset:
            print(f"[-] Warning: {full_id} not found in dataset.")
            continue

        problem = dataset[full_id]
        prompt, canonical_solution = get_prompt_and_canonical_solution(
            problem, args.dataset
        )

        out_file = os.path.join(out_dir, f"{args.dataset}_task_{task_id_int}.txt")
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(f"TASK ID: {full_id}\n")
            f.write("=" * 40 + "\n\n")

            f.write("PROBLEM STATEMENT:\n")
            f.write("-" * 20 + "\n")
            f.write(prompt.strip() + "\n\n")

            f.write("SAMPLE SOLUTION:\n")
            f.write("-" * 20 + "\n")
            # For display purposes, stripping is fine
            f.write(canonical_solution.strip() + "\n\n")

            f.write("BASE TESTS:\n")
            f.write("-" * 20 + "\n")

            f.write(get_base_tests_str(problem, args.dataset) + "\n\n")

            f.write("EXTENDED TESTS:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total extended test edge-cases: {len(problem['plus_input'])}\n\n")

            plus_inputs = problem["plus_input"]
            # Catch edge case in MBPP #793, which apparently has 0 extended tests.
            if len(plus_inputs) == 0:
                plus_inputs = []

            plus_inputs[: args.first_n]
            plus_outputs = run_tests(
                code=canonical_solution,
                entry_point=problem["entry_point"],
                test_inputs=plus_inputs,
            )
            if isinstance(plus_outputs, str):
                f.write(
                    f"[!] Could not execute canonical solution to determine expected outputs: {plus_outputs}\n"
                    "Here are the extended test inputs without expected outputs:\n\n"
                )
                for i, inp in enumerate(plus_inputs):
                    f.write(f"Input {i+1}: {inp}\n")
            else:
                for i, (inp, expected_out) in enumerate(zip(plus_inputs, plus_outputs)):
                    f.write(f"Input {i+1}: {inp}\n")
                    f.write(f"  => Expected: {expected_out}\n\n")

            if len(plus_inputs) < len(problem["plus_input"]):
                f.write(f"+ {len(problem['plus_input']) - len(plus_inputs)} more...\n")

        count += 1
        print(f"[+] Saved {full_id} to {out_file}")

    print(f"\nDone! Extracted {count} problems to ./{out_dir}/")


if __name__ == "__main__":
    main()
