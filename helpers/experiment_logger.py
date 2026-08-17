import argparse
import datetime
import json
import os
from typing import Any


class ExperimentLogger:
    def __init__(self, args: argparse.Namespace):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        dir_name = f"run_{timestamp}_{args.dataset}_{args.author}"
        self.run_dir = os.path.join("results", dir_name)
        os.makedirs(self.run_dir, exist_ok=True)
        print(f"Logging to {self.run_dir}")

        self.all_attempts_path = os.path.join(self.run_dir, "all_attempts.jsonl")
        self.status_paths = {
            "INVALID": os.path.join(self.run_dir, "invalid.jsonl"),
            "REJECTED": os.path.join(self.run_dir, "rejected.jsonl"),
            "SUCCESS": os.path.join(self.run_dir, "success.jsonl"),
            "UNDETECTED": os.path.join(self.run_dir, "undetected.jsonl"),
        }

        with open(os.path.join(self.run_dir, "metadata.json"), "w") as f:
            json.dump(vars(args), f, indent=4)

    def log_single_mutant(self, record: dict[str, Any]):
        with open(self.all_attempts_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        with open(self.status_paths[record["status"]], "a") as f:
            f.write(json.dumps(record) + "\n")
