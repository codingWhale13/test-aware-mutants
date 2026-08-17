import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

RESULTS_DIR = Path("results")
PLOTS_DIR = Path("evaluate/plots")


def load_mutmut_counts(results_dir: Path) -> dict:
    """Load mutmut data and count mutants per task.

    Returns a dict mapping dataset name to a dict of task_id -> count.
    """
    mutmut_counts = {}

    for attempts_path in (results_dir / "mutmut").rglob("all_attempts.jsonl"):
        meta_path = attempts_path.with_name("metadata.json")
        if not meta_path.exists():
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        raw_dataset = meta.get("dataset", "unknown").lower()
        dataset_name = (
            "HumanEval"
            if "humaneval" in raw_dataset
            else "MBPP" if "mbpp" in raw_dataset else raw_dataset.capitalize()
        )

        # Count mutants per task
        task_counts = Counter()
        for line in attempts_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                task_id = record.get("task_id", "unknown")
                task_counts[task_id] += 1

        mutmut_counts[dataset_name] = dict(task_counts)

    return mutmut_counts


def plot_mutmut_distribution(mutmut_counts: dict, no_show: bool):
    """Plot the distribution of mutmut counts per task for both datasets."""
    sns.set_theme(style="ticks", context="notebook", font_scale=1.5)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    datasets = ["HumanEval", "MBPP"]
    bar_color = "#9e9e9e"

    for ax, ds in zip(axes, datasets):
        if ds not in mutmut_counts or not mutmut_counts[ds]:
            ax.text(
                0.5, 0.5, f"No data for {ds}", ha="center", va="center", fontsize=12
            )
            ax.set_title(f"{ds} Dataset", pad=15)
            sns.despine(ax=ax)
            continue

        counts = list(mutmut_counts[ds].values())
        ax.hist(counts, bins=20, color=bar_color, edgecolor="black", alpha=0.9)

        # Add statistics
        mean_count = np.mean(counts)
        median_count = np.median(counts)
        ax.axvline(
            mean_count,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {mean_count:.1f}",
        )
        ax.axvline(
            median_count,
            color="green",
            linestyle="--",
            linewidth=2,
            label=f"Median: {median_count:.1f}",
        )

        ax.set_xlabel("Number of Mutants per Task")
        if ax == axes[0]:
            ax.set_ylabel("Frequency")
        ax.set_title(f"{ds} Dataset", fontweight="bold", pad=15)
        ax.legend(frameon=False)
        sns.despine(ax=ax)

    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOTS_DIR / "mutmut_counts_per_task.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300, format="pdf")
    print(f"\tSaved: {out_path}")
    if not no_show:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Save only")
    args = parser.parse_args()

    mutmut_counts = load_mutmut_counts(RESULTS_DIR)
    plot_mutmut_distribution(mutmut_counts, args.no_show)


if __name__ == "__main__":
    main()
