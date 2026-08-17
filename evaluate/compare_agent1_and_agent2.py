import json
from pathlib import Path

RESULTS_DIR = Path("results")
MODEL_NAME = "gpt-4.1-mini"  # Model to isolate for comparison


def main():
    results_data = {}  # Format: results_data[dataset][task_id][prompt_id] = status

    for attempts_path in RESULTS_DIR.rglob("all_attempts.jsonl"):
        meta_path = attempts_path.with_name("metadata.json")
        if not meta_path.exists():
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        # Isolate the specified model
        model_short = meta.get("model", "unknown").split("/")[-1]
        if model_short != MODEL_NAME:
            continue

        # Isolate the two prompts to compare
        prompt_id = meta.get("prompt_id", "unknown")
        if prompt_id not in ["AGENT1-TA", "AGENT2-TA"]:
            continue

        raw_dataset = meta.get("dataset", "unknown").lower()
        dataset_name = (
            "HumanEval"
            if "humaneval" in raw_dataset
            else "MBPP" if "mbpp" in raw_dataset else raw_dataset.capitalize()
        )

        if dataset_name not in results_data:
            results_data[dataset_name] = {}

        records = [
            json.loads(line)
            for line in attempts_path.read_text().splitlines()
            if line.strip()
        ]

        for record in records:
            task_id = record.get("task_id") or record.get("name") or record.get("id")
            if not task_id:
                continue

            status = record.get("status")

            if task_id not in results_data[dataset_name]:
                results_data[dataset_name][task_id] = {}

            results_data[dataset_name][task_id][prompt_id] = status

    # Condition: AGENT1-TA evaded base tests (SUCCESS or UNDETECTED), but
    # AGENT2-TA was killed by base tests (REJECTED)
    evaded_statuses = {"SUCCESS", "UNDETECTED"}
    total_count = 0

    print("Inspected results for model:", MODEL_NAME)
    print(
        "# of tasks where AGENT2-TA was REJECTED but AGENT1-TA evaded the base tests:"
    )
    for dataset, tasks in results_data.items():
        ds_count = 0
        for task_id, prompts in tasks.items():
            status_agent1 = prompts.get("AGENT1-TA")
            status_agent2 = prompts.get("AGENT2-TA")

            if status_agent1 in evaded_statuses and status_agent2 == "REJECTED":
                ds_count += 1

        print(f"\t{dataset}: {ds_count} tasks")
        total_count += ds_count

    print(f"\t=> Total: {total_count}")


if __name__ == "__main__":
    main()
