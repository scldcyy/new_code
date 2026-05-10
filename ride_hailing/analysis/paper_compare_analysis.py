from __future__ import annotations

import argparse
import os
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from ride_hailing.experiments.utils import compute_statistical_tests


DISPLAY_NAMES = {
    "hypervolume": "HV",
    "best_profit": "Profit",
    "best_efficiency": "Efficiency",
    "best_fairness": "Fairness",
    "pareto_size": "ParetoSize",
    "cum_eval_time_sec": "CumTime(s)",
    "mean_eval_time_sec": "MeanTime(s)",
    "real_evals": "RealEvals",
}
LOWER_IS_BETTER = {"cum_eval_time_sec", "mean_eval_time_sec", "real_evals"}


def _ci95(std: float, n: int) -> float:
    if n <= 1:
        return 0.0
    return 1.96 * std / np.sqrt(n)


def _format_mean_std(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} +/- {std:.{digits}f}"


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(col) for col in df.columns]
    rows = [[str(v) for v in row] for row in df.to_numpy()]
    widths = [len(col) for col in cols]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        padded = [cell.ljust(widths[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    header = _fmt_row(cols)
    separator = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    body = [_fmt_row(row) for row in rows]
    return "\n".join([header, separator] + body)


def _load_final_metrics(results_root: str, algorithms: Sequence[str]) -> pd.DataFrame:
    final_path = os.path.join(results_root, "final_metrics_by_seed.csv")
    if not os.path.exists(final_path):
        raise FileNotFoundError(f"Missing final_metrics_by_seed.csv under {results_root}. Run aggregate_results first.")
    df = pd.read_csv(final_path)
    if algorithms:
        df = df[df["algorithm"].isin(list(algorithms))].copy()
    if df.empty:
        raise ValueError("No matching rows found in final_metrics_by_seed.csv.")
    return df.sort_values(["algorithm", "seed"]).reset_index(drop=True)


def _build_summary_rows(final_df: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for algo, group in final_df.groupby("algorithm", sort=False):
        row: Dict[str, object] = {
            "algorithm": algo,
            "num_seeds": int(group["seed"].nunique()),
        }
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=0))
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95"] = _ci95(std, len(values))
            row[metric] = _format_mean_std(mean, std)
        rows.append(row)
    return pd.DataFrame(rows)


def _best_algorithm_map(summary_df: pd.DataFrame, metrics: Sequence[str]) -> Dict[str, str]:
    best: Dict[str, str] = {}
    for metric in metrics:
        col = f"{metric}_mean"
        if metric in LOWER_IS_BETTER:
            idx = summary_df[col].astype(float).idxmin()
        else:
            idx = summary_df[col].astype(float).idxmax()
        best[metric] = str(summary_df.loc[idx, "algorithm"])
    return best


def _build_display_table(summary_df: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    best = _best_algorithm_map(summary_df, metrics)
    table = pd.DataFrame({"Algorithm": summary_df["algorithm"], "Seeds": summary_df["num_seeds"]})
    for metric in metrics:
        label = DISPLAY_NAMES.get(metric, metric)
        values = []
        for _, row in summary_df.iterrows():
            cell = str(row[metric])
            if str(row["algorithm"]) == best[metric]:
                cell = f"**{cell}**"
            values.append(cell)
        table[label] = values
    return table


def _to_latex_table(summary_df: pd.DataFrame, metrics: Sequence[str]) -> str:
    best = _best_algorithm_map(summary_df, metrics)
    rows: List[Dict[str, object]] = []
    for _, row in summary_df.iterrows():
        item: Dict[str, object] = {"Algorithm": row["algorithm"], "Seeds": int(row["num_seeds"])}
        for metric in metrics:
            value = str(row[metric]).replace(" +/- ", r" $\pm$ ")
            if str(row["algorithm"]) == best[metric]:
                value = r"\textbf{" + value + "}"
            item[DISPLAY_NAMES.get(metric, metric)] = value
        rows.append(item)
    return pd.DataFrame(rows).to_latex(index=False, escape=False)


def _render_report(
    results_root: str,
    summary_df: pd.DataFrame,
    display_df: pd.DataFrame,
    friedman_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    metrics: Sequence[str],
    missing_algorithms: Sequence[str],
) -> str:
    lines: List[str] = []
    lines.append(f"# Comparison Report: {results_root}")
    lines.append("")
    if missing_algorithms:
        lines.append("## Coverage Warning")
        lines.append("")
        lines.append(f"Requested but missing algorithms: {', '.join(missing_algorithms)}.")
        lines.append("")
    lines.append("## Summary Table")
    lines.append("")
    lines.append(_dataframe_to_markdown(display_df))
    lines.append("")
    if not friedman_df.empty:
        lines.append("## Friedman Tests")
        lines.append("")
        lines.append(_dataframe_to_markdown(friedman_df))
        lines.append("")
    if not pairwise_df.empty:
        sig = pairwise_df[pairwise_df["paired_t_pvalue_holm"].astype(float) < 0.05].copy()
        if sig.empty:
            lines.append("## Pairwise Significance")
            lines.append("")
            lines.append("No pair survived Holm-corrected paired t-test at alpha=0.05.")
            lines.append("")
        else:
            lines.append("## Pairwise Significance")
            lines.append("")
            cols = [
                "metric",
                "algo_a",
                "algo_b",
                "num_seeds",
                "mean_diff_a_minus_b",
                "paired_t_pvalue",
                "paired_t_pvalue_holm",
                "cohen_d_paired",
            ]
            lines.append(_dataframe_to_markdown(sig[cols].reset_index(drop=True)))
            lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(f"- Metrics summarized: {', '.join(metrics)}.")
    lines.append("- Larger values are treated as better except for cumulative time, mean time, and real evaluation count.")
    lines.append("- With very few seeds, omnibus or pairwise significance may be unstable; increase seeds before writing strong claims.")
    lines.append("")
    return "\n".join(lines)


def _save_outputs(
    summary_df: pd.DataFrame,
    display_df: pd.DataFrame,
    friedman_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    output_dir: str,
    metrics: Sequence[str],
    results_root: str,
    missing_algorithms: Sequence[str],
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    summary_df.to_csv(os.path.join(output_dir, "comparison_numeric_summary.csv"), index=False)
    display_df.to_csv(os.path.join(output_dir, "comparison_table.csv"), index=False)
    with open(os.path.join(output_dir, "comparison_table.md"), "w", encoding="utf-8") as f:
        f.write(_dataframe_to_markdown(display_df))
        f.write("\n")
    with open(os.path.join(output_dir, "comparison_table.tex"), "w", encoding="utf-8") as f:
        f.write(_to_latex_table(summary_df, metrics))
    friedman_df.to_csv(os.path.join(output_dir, "comparison_friedman.csv"), index=False)
    pairwise_df.to_csv(os.path.join(output_dir, "comparison_pairwise_significance.csv"), index=False)
    with open(os.path.join(output_dir, "comparison_report.md"), "w", encoding="utf-8") as f:
        f.write(_render_report(results_root, summary_df, display_df, friedman_df, pairwise_df, metrics, missing_algorithms))


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate paper-ready comparison tables and significance tests.")
    parser.add_argument("--results_root", type=str, required=True)
    parser.add_argument("--algorithms", nargs="+", default=["TL-SAMOGP", "TL-SAMPMOGP", "TL-SAMODE", "Upper-PPO"])
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["hypervolume", "best_profit", "best_efficiency", "best_fairness", "cum_eval_time_sec"],
    )
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--recompute_stats", action="store_true")
    return parser


if __name__ == "__main__":
    args = _build_argparser().parse_args()
    output_dir = args.output_dir or os.path.join(args.results_root, "paper_tables_compare")
    final_df = _load_final_metrics(args.results_root, args.algorithms)
    missing_algorithms = [algo for algo in args.algorithms if algo not in set(final_df["algorithm"].unique())]
    if args.recompute_stats or not (
        os.path.exists(os.path.join(args.results_root, "pairwise_significance_tests.csv"))
        and os.path.exists(os.path.join(args.results_root, "friedman_tests.csv"))
    ):
        compute_statistical_tests(args.results_root, args.algorithms, args.metrics)
    friedman_path = os.path.join(args.results_root, "friedman_tests.csv")
    pairwise_path = os.path.join(args.results_root, "pairwise_significance_tests.csv")
    friedman_df = pd.read_csv(friedman_path) if os.path.exists(friedman_path) else pd.DataFrame()
    pairwise_df = pd.read_csv(pairwise_path) if os.path.exists(pairwise_path) else pd.DataFrame()
    if not friedman_df.empty:
        friedman_df = friedman_df[friedman_df["metric"].isin(args.metrics)].reset_index(drop=True)
    if not pairwise_df.empty:
        pairwise_df = pairwise_df[pairwise_df["metric"].isin(args.metrics)].reset_index(drop=True)
    summary_df = _build_summary_rows(final_df, args.metrics)
    display_df = _build_display_table(summary_df, args.metrics)
    _save_outputs(
        summary_df,
        display_df,
        friedman_df,
        pairwise_df,
        output_dir,
        args.metrics,
        args.results_root,
        missing_algorithms,
    )
    print(f"Saved comparison tables to: {output_dir}")
