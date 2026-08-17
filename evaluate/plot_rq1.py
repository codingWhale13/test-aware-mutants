import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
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

VISIBLE_PROMPTS = ["AGENT1-TA", "AGENT1-TB", "AGENT2-TA", "AGENT2-TB"]

MODEL_ORDER = [
    "Gemini 3.1 Pro",
    "GPT 5.1 Codex Mini",
    "Gemini 3 Flash",
    "Qwen3-32B",
    "GPT 4.1 Mini",
]

PROMPT_COLORS = {
    "AGENT1-TA": "#1f77b4",
    "AGENT1-TB": "#aec7e8",
    "AGENT2-TA": "#d62728",
    "AGENT2-TB": "#ff9896",
}
# ==========================================


def load_rq1_data(results_dir: Path) -> tuple[pd.DataFrame, dict]:
    data = []
    baselines = {}

    for attempts_path in results_dir.rglob("all_attempts.jsonl"):
        meta_path = attempts_path.with_name("metadata.json")
        if not meta_path.exists():
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        records = [
            json.loads(line)
            for line in attempts_path.read_text().splitlines()
            if line.strip()
        ]
        if not records:
            continue

        total = len(records)
        success = sum(1 for r in records if r.get("status") == "SUCCESS")
        success_rate = (success / total) * 100 if total > 0 else 0

        raw_dataset = meta.get("dataset", "unknown").lower()
        dataset_name = (
            "HumanEval"
            if "humaneval" in raw_dataset
            else "MBPP" if "mbpp" in raw_dataset else raw_dataset.capitalize()
        )

        # Isolate baseline for horizontal line
        if (
            meta.get("author") == "mutmut"
            or "mutmut" in attempts_path.parent.name.lower()
        ):
            baselines[dataset_name] = success_rate
            continue

        prompt_id = meta.get("prompt_id", "unknown")

        if prompt_id not in VISIBLE_PROMPTS:
            continue

        model_short = meta.get("model", "unknown").split("/")[-1]
        model_clean = MODEL_MAPPING.get(model_short, model_short)

        data.append(
            {
                "dataset": dataset_name,
                "model": model_clean,
                "prompt": prompt_id,
                "success_rate": success_rate,
            }
        )

    return pd.DataFrame(data), baselines


def plot_rq1_effectiveness(
    df: pd.DataFrame, baselines: dict, no_show: bool, plot_iterative: bool
):
    sns.set_theme(style="ticks", context="notebook", font_scale=1.5)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
    datasets = ["HumanEval", "MBPP"]

    hue_order = [p for p in VISIBLE_PROMPTS if p in df["prompt"].unique()]
    palette = {p: PROMPT_COLORS.get(p, "#888888") for p in hue_order}
    model_order = [m for m in MODEL_ORDER if m in df["model"].unique()]

    for ax_id, (ax, ds) in enumerate(zip(axes, datasets)):
        ds_data = df[df["dataset"] == ds]

        if not ds_data.empty:
            sns.barplot(
                data=ds_data,
                x="model",
                y="success_rate",
                hue="prompt",
                hue_order=hue_order,
                order=model_order,
                ax=ax,
                palette=palette,
                edgecolor="white",
                linewidth=1,
            )
            for container in ax.containers:
                labels = [
                    f"{v.get_height():.1f}%" if v.get_height() > 0 else ""
                    for v in container
                ]
                ax.bar_label(container, labels=labels, padding=4, fontsize=9)

        if ds in baselines:
            ax.axhline(
                y=baselines[ds],
                color="black",
                linestyle="--",
                linewidth=1.5,
                zorder=0,
                label=f"mutmut ({baselines[ds]:.1f}%)",
            )

        ax.tick_params(axis="x", labelrotation=15)
        if plot_iterative:
            ax.legend(title="Prompt Strategy", frameon=True, loc="lower left")
        else:
            ax.legend(title="Prompt Strategy", frameon=False, loc="upper right")
        sns.despine(ax=ax)

        ax.set_title(f"{ds} Dataset", fontweight="bold", pad=15)
        ax.set_ylabel("Success Rate (%)" if ax == axes[0] else "")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)

    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    if plot_iterative:
        out_path = PLOTS_DIR / "rq1_effectiveness_iterative.pdf"
    else:
        out_path = PLOTS_DIR / "rq1_effectiveness.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300, format="pdf")
    print(f"\tSaved: {out_path}")
    if not no_show:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Save only")
    parser.add_argument(
        "--plot-iterative",
        action="store_true",
        help="Use iterative prompt variants and adjust legend accordingly",
    )
    args = parser.parse_args()

    df, baselines = load_rq1_data(RESULTS_DIR)
    if not df.empty:
        df = df.sort_values(by=["model", "prompt"])
    plot_rq1_effectiveness(df, baselines, args.no_show, args.plot_iterative)


if __name__ == "__main__":
    main()
