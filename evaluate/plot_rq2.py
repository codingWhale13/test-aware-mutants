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


def load_rq2_data(results_dir: Path) -> tuple[pd.DataFrame, dict]:
    data, baselines = [], {}

    for attempts_path in results_dir.rglob("all_attempts.jsonl"):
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

        is_mutmut = (
            meta.get("author") == "mutmut"
            or "mutmut" in attempts_path.parent.name.lower()
        )
        mutmut_temp_rates = []

        with open(attempts_path) as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("status") == "SUCCESS":
                    okr = record.get("oracle_kill_rate", 0) * 100
                    if is_mutmut:
                        mutmut_temp_rates.append(okr)
                    else:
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
                                "oracle_kill_rate": okr,
                            }
                        )

        if is_mutmut and mutmut_temp_rates:
            baselines[dataset_name] = np.median(mutmut_temp_rates)

    return pd.DataFrame(data), baselines


def plot_rq2_quality(df: pd.DataFrame, baselines: dict, no_show: bool):
    sns.set_theme(style="ticks", context="notebook", font_scale=1.5)
    fig, axes = plt.subplots(1, 2, figsize=(20, 8), sharey=True)
    datasets = ["HumanEval", "MBPP"]

    hue_order = [p for p in VISIBLE_PROMPTS if p in df["prompt"].unique()]
    palette = {p: PROMPT_COLORS.get(p, "#888888") for p in hue_order}
    model_order = [m for m in MODEL_ORDER if m in df["model"].unique()]

    for ax, ds in zip(axes, datasets):
        ds_data = df[df["dataset"] == ds]
        if not ds_data.empty:
            sns.boxplot(
                data=ds_data,
                x="model",
                y="oracle_kill_rate",
                hue="prompt",
                hue_order=hue_order,
                order=model_order,
                ax=ax,
                palette=palette,
                showfliers=False,
                width=0.6,
                boxprops={"edgecolor": "white", "linewidth": 1},
                zorder=1,
            )

            sns.stripplot(
                data=ds_data,
                x="model",
                y="oracle_kill_rate",
                hue="prompt",
                hue_order=hue_order,
                order=model_order,
                ax=ax,
                palette=palette,
                dodge=True,
                alpha=0.8,
                size=4,
                jitter=0.2,
                zorder=2,
                edgecolor="#444444",
                linewidth=0.5,
                legend=False,
            )

            # Add mean numbers centered within each floating box
            present_hues = [p for p in hue_order if p in ds_data["prompt"].unique()]
            n_hues = len(present_hues) if present_hues else 1
            width = 0.6
            for (model, prompt), grp in ds_data.groupby(["model", "prompt"]):
                try:
                    i = model_order.index(model)
                except ValueError:
                    continue
                if prompt not in present_hues:
                    continue
                j = present_hues.index(prompt)
                # horizontal offset for dodge: center boxes around integer x positions
                x_pos = i + (j - (n_hues - 1) / 2) * (width / n_hues)
                # Use median (consistent with boxplot centerline) and highlight it
                median_val = grp["oracle_kill_rate"].median()
                # Place label slightly above the median line for visibility
                ymin, ymax = ax.get_ylim()
                offset = (ymax - ymin) * 0.02 if ymax > ymin else 1.0
                y_pos = median_val + offset
                ax.text(
                    x_pos,
                    y_pos,
                    f"{median_val:.1f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    weight="bold",
                    zorder=3,
                    bbox={
                        "boxstyle": "round,pad=0.2",
                        "facecolor": "black",
                        "alpha": 0.7,
                        "edgecolor": "none",
                    },
                )

        if ds in baselines:
            ax.axhline(
                y=baselines[ds],
                color="black",
                linestyle="--",
                linewidth=1.5,
                zorder=0,
                label=f"mutmut ({baselines[ds]:.1f}%)",
            )

        ax.legend(title="Prompt Strategy", frameon=True)
        ax.tick_params(axis="x", labelrotation=15)
        ax.set_title(f"{ds} Dataset", fontweight="bold", pad=15)
        ax.set_ylabel("Oracle Kill Rate (%)" if ax == axes[0] else "")
        ax.set_xlabel("")
        ax.set_ylim(-5, 105)
        sns.despine(ax=ax)

    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOTS_DIR / "rq2_quality_subtlety.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300, format="pdf")
    print(f"\tSaved: {out_path}")
    if not no_show:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Save only")
    args = parser.parse_args()
    df, baselines = load_rq2_data(RESULTS_DIR)
    if not df.empty:
        df = df.sort_values(by=["model", "prompt"])
    plot_rq2_quality(df, baselines, args.no_show)


if __name__ == "__main__":
    main()
