import json

from helpers import BaseArgumentParser


def get_args():
    return (
        BaseArgumentParser(
            "Compute true oracle survival rate from evalplus.evaluate results.",
            add_dataset_arg=False,
        )
        .add_argument(
            "--run-dir",
            type=str,
            required=True,
            help="Path to the run directory (e.g. results/run_<timestamp>_mbpp_mutmut)",
        )
        .parse()
    )


def main():
    args = get_args()

    with open(f"{args.run_dir}/survivors.jsonl") as f:
        survivor_task_ids = {json.loads(l)["task_id"] for l in f}

    with open(f"{args.run_dir}/survivors_padded_eval_results.json") as f:
        eval_results = json.load(f)["eval"]

    mutant_results = {
        tid: eval_results[tid] for tid in survivor_task_ids if tid in eval_results
    }

    total = len(mutant_results)
    survived_oracle = sum(
        1 for v in mutant_results.values() if v[0]["plus_status"] == "pass"
    )

    print(f"Problems with mutants:          {total}")
    print(
        f"Survived oracle (true metric):  {survived_oracle} / {total} ({survived_oracle/total*100:.1f}%)"
    )
    print(
        f"Killed by oracle:               {total - survived_oracle} / {total} ({(total - survived_oracle)/total*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
