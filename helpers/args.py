import argparse


class BaseArgumentParser:
    def __init__(self, description="", add_dataset_arg=True):
        self._parser = argparse.ArgumentParser(description=description)
        if add_dataset_arg:
            self._add_dataset_arg()
        self._add_task_selection_group()

    def _add_dataset_arg(self):
        self._parser.add_argument(
            "--dataset", type=str, choices=["humaneval", "mbpp"], default="humaneval"
        )

    def _add_task_selection_group(self):
        group = self._parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--all", action="store_true", help="Run the entire dataset")
        group.add_argument(
            "--limit", type=int, help="Number of problems to run starting from ID 0"
        )
        group.add_argument(
            "--range", type=int, nargs=2, help="Range of task IDs (e.g., 0 5)"
        )
        group.add_argument(
            "--task-ids", type=int, nargs="+", help="Specific task IDs (e.g., 0 17 42)"
        )

    def add_argument(self, *args, **kwargs):
        self._parser.add_argument(*args, **kwargs)
        return self  # Enables chaining

    def parse(self):
        return self._parser.parse_args()
