import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RESULTS_DIR = Path("results")
PLOTS_DIR = Path("evaluate/plots")

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_MAPPING = {
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "gemini-3-flash-preview": "Gemini 3 Flash",
    "gpt-4.1-mini": "GPT 4.1 Mini",
    "gpt-5.1-codex-mini": "GPT 5.1 Codex Mini",
    "qwen3-32b": "Qwen3-32B",
}

# Define visible prompts AND their left-to-right order (commented out -> exclucded)
VISIBLE_PROMPTS = [
    # "mutmut",
    "AGENT1-TA",
    "AGENT1-TB",
    "AGENT2-TA",
    "AGENT2-TB",
]

STATUS_ORDER = ["SUCCESS", "UNDETECTED", "REJECTED", "INVALID"]
STATUS_COLORS = {
    "SUCCESS": "#4caf50",  # Green
    "UNDETECTED": "#2196f3",  # Blue
    "REJECTED": "#ff9800",  # Orange
    "INVALID": "#f44336",  # Red
}
# ==========================================


def load_overview_data(results_dir: Path, show_mutmut: bool) -> pd.DataFrame:
    data = []

    for attempts_path in results_dir.rglob("all_attempts.jsonl"):
        meta_path = attempts_path.with_name("metadata.json")
        if not meta_path.exists():
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        raw_dataset = meta.get("dataset", "unknown").lower()
        if "humaneval" in raw_dataset:
            dataset_name = "HumanEval"
        elif "mbpp" in raw_dataset:
            dataset_name = "MBPP"
        else:
            dataset_name = raw_dataset.capitalize()

        is_mutmut = (
            meta.get("author") == "mutmut"
            or "mutmut" in attempts_path.parent.name.lower()
        )
        if is_mutmut and not show_mutmut:
            continue

        status_counts = {s: 0 for s in STATUS_ORDER}
        total = 0
        with open(attempts_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                status = record.get("status")
                if status in status_counts:
                    status_counts[status] += 1
                total += 1
        if total == 0:
            continue

        if is_mutmut:
            model_short = "Baseline"
            prompt_id = "mutmut"
        else:
            model_short = meta.get("model", "unknown").split("/")[-1]
            prompt_id = meta.get("prompt_id", "unknown")

        if prompt_id not in VISIBLE_PROMPTS:
            continue

        model_clean = MODEL_MAPPING.get(model_short, model_short)
        sort_idx = VISIBLE_PROMPTS.index(prompt_id)

        row = {
            "dataset": dataset_name,
            "model": model_clean,
            "prompt": prompt_id,
            "sort_idx": sort_idx,
        }

        row.update(status_counts)
        data.append(row)

    return pd.DataFrame(data)


def plot_overview(df: pd.DataFrame, no_show: bool):
    """Plot status breakdown sorted by success rate within each dataset."""
    sns.set_theme(style="ticks", context="notebook", font_scale=1.5)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    datasets = ["HumanEval", "MBPP"]

    row_order = None  # Rank models by HumanEval order; keep order for MBPP
    for ax_id, (ax, ds) in enumerate(zip(axes, datasets)):
        ds_data = df[df["dataset"] == ds].copy()
        if ds_data.empty:
            continue

        ds_data["model+prompt"] = ds_data["model"] + "/" + ds_data["prompt"]  # Helper
        if ax_id == 0:
            ds_data["suc_rate"] = ds_data["SUCCESS"] / ds_data[STATUS_ORDER].sum(axis=1)
            ds_data = ds_data.sort_values(by="suc_rate", ascending=True)

            row_order = {val: i for i, val in enumerate(ds_data["model+prompt"])}
        else:
            ds_data = ds_data.sort_values(
                by="model+prompt", key=lambda x: x.map(row_order)
            )

        labels = (ds_data["model"] + " " + ds_data["prompt"]).tolist()
        y, lefts = np.arange(len(labels)), np.zeros(len(labels))

        for status in STATUS_ORDER:
            values = ds_data[status].values
            bars = ax.barh(
                y,
                values,
                left=lefts,
                label=status,
                color=STATUS_COLORS[status],
                edgecolor="white",
                linewidth=0.5,
            )
            for bar, val, lft in zip(bars, values, lefts):
                if val > (ds_data[STATUS_ORDER].sum(axis=1).max() * 0.05):
                    ax.text(
                        lft + (val / 2),
                        bar.get_y() + bar.get_height() / 2,
                        str(int(val)),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=11,
                        fontweight="bold",
                    )
            lefts += values

        ax.set_title(f"{ds} Dataset", fontweight="bold")
        ax.set_xlabel("Total Mutant Count")
        if ax_id == 0:
            ax.set_yticks(y)
            ax.set_yticklabels(labels)
        else:
            ax.tick_params(left=False, labelleft=False)

        sns.despine(ax=ax)

    fig.align_ylabels(axes)

    handles, labels = axes[0].get_legend_handles_labels()
    labels = ["Mutant Status"] + labels
    handles = [plt.Rectangle((0, 0), 1, 1, fc="white", ec="none")] + handles
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=5,
        frameon=False,
    )

    # Use explicit margins to force identical box widths and create legend space
    plt.subplots_adjust(left=0.28, right=0.95, hspace=0.4, bottom=0.1)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOTS_DIR / "status_breakdown.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300, format="pdf")
    print(f"\tSaved: {out_path}")
    if not no_show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot Overview Status Breakdown")
    parser.add_argument("--no-show", action="store_true", help="Save only")
    parser.add_argument(
        "--show-mutmut", action="store_true", help="Show mutmut results if available"
    )
    args = parser.parse_args()

    if not RESULTS_DIR.exists():
        print(f"Directory '{RESULTS_DIR}' not found.")
        return

    df = load_overview_data(RESULTS_DIR, args.show_mutmut)

    if df.empty:
        print("No valid data found to plot.")
        return

    plot_overview(df, args.no_show)


if __name__ == "__main__":
    main()
