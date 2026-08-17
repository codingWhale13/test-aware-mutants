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


def load_rq3_data(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    attempts_data, cost_data = [], []

    for attempts_path in results_dir.rglob("all_attempts.jsonl"):
        meta_path = attempts_path.with_name("metadata.json")
        if not meta_path.exists():
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        # Exclude mutmut from token analysis
        if (
            meta.get("author") == "mutmut"
            or "mutmut" in attempts_path.parent.name.lower()
        ):
            continue

        prompt_id = meta.get("prompt_id", "unknown")
        if prompt_id not in VISIBLE_PROMPTS:
            continue

        raw_dataset = meta.get("dataset", "unknown").lower()
        dataset_name = (
            "HumanEval"
            if "humaneval" in raw_dataset
            else "MBPP" if "mbpp" in raw_dataset else raw_dataset.capitalize()
        )
        model_short = meta.get("model", "unknown").split("/")[-1]
        model_clean = MODEL_MAPPING.get(model_short, model_short)

        run_total_tokens, success_count = 0, 0
        with open(attempts_path) as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                attempts_data.append(
                    {
                        "dataset": dataset_name,
                        "model": model_clean,
                        "prompt": prompt_id,
                        "input_tokens": record.get("input_tokens", 0),
                        "thinking_tokens": record.get("thinking_tokens", 0),
                        "output_tokens": record.get("output_tokens", 0),
                    }
                )
                run_total_tokens += record.get("total_tokens", 0)
                if record.get("status") == "SUCCESS":
                    success_count += 1

        if success_count > 0:
            cost_data.append(
                {
                    "dataset": dataset_name,
                    "model": model_clean,
                    "prompt": prompt_id,
                    "amortized_cost": run_total_tokens / success_count,
                }
            )

    return pd.DataFrame(attempts_data), pd.DataFrame(cost_data)


def plot_rq3_cost(df_attempts: pd.DataFrame, df_cost: pd.DataFrame, no_show: bool):
    sns.set_theme(style="ticks", context="notebook", font_scale=1.1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    datasets, metrics = ["HumanEval", "MBPP"], [
        ("output_tokens", "Output Tokens", "Tokens"),
        ("amortized_cost", "Amortized Cost", "Tokens per Verified Mutant"),
    ]

    hue_order = [p for p in VISIBLE_PROMPTS if p in df_attempts["prompt"].unique()]
    palette = {p: PROMPT_COLORS.get(p, "#888888") for p in hue_order}
    model_order = [m for m in MODEL_ORDER if m in df_attempts["model"].unique()]

    for row_idx, ds in enumerate(datasets):
        ds_attempts, ds_cost = (
            df_attempts[df_attempts["dataset"] == ds],
            df_cost[df_cost["dataset"] == ds],
        )
        for col_idx, (col_name, title, ylabel) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            target_df = ds_attempts if col_idx == 0 else ds_cost

            if not target_df.empty:
                sns.barplot(
                    data=target_df,
                    x="model",
                    y=col_name,
                    hue="prompt",
                    hue_order=hue_order,
                    order=model_order,
                    ax=ax,
                    palette=palette,
                    alpha=0.85,
                    edgecolor="white",
                    linewidth=1,
                )
                for p in ax.patches:
                    try:
                        val = p.get_height()
                    except Exception:
                        continue
                    if val is None or not pd.notna(val) or val <= 0:
                        continue
                    ymin, ymax = ax.get_ylim()
                    offset = (ymax - ymin) * 0.018
                    x = p.get_x() + p.get_width() / 2
                    y_top = val
                    x_tol = p.get_width() * 0.6
                    for line in ax.lines:
                        xdata = line.get_xdata()
                        ydata = line.get_ydata()
                        if len(xdata) == 0 or len(ydata) == 0:
                            continue
                        x_min, x_max = min(xdata), max(xdata)
                        if x_min - x_tol <= x <= x_max + x_tol:
                            y_top = max(y_top, max(ydata))
                    y = y_top + offset
                    if col_name in ("output_tokens", "amortized_cost"):
                        label = f"{int(round(val))}"
                    else:
                        label = f"{val:.1f}"
                    ax.text(
                        x, y, label, ha="center", va="bottom", rotation=90, fontsize=10
                    )

                if row_idx == 0 and col_idx == 1:
                    ax.margins(y=0.22)

            if not (row_idx == 0 and col_idx == 0):
                if ax.get_legend():
                    ax.get_legend().remove()
            else:
                ax.legend(title="Prompt Strategy", loc="upper left", frameon=False)

            title_pad = 30
            ax.set_title(f"{ds} - {title}", fontweight="bold", pad=title_pad)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelrotation=15)
            sns.despine(ax=ax)

    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOTS_DIR / "rq3_cost_efficiency.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300, format="pdf")
    print(f"\tSaved: {out_path}")
    if not no_show:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Save only")
    args = parser.parse_args()
    df_attempts, df_cost = load_rq3_data(RESULTS_DIR)
    if not df_attempts.empty:
        df_attempts, df_cost = df_attempts.sort_values(
            by=["model", "prompt"]
        ), df_cost.sort_values(by=["model", "prompt"])
    plot_rq3_cost(df_attempts, df_cost, args.no_show)


if __name__ == "__main__":
    main()
