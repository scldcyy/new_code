from __future__ import annotations

import argparse
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon


DISPLAY_NAMES = {
    "hypervolume": "HV",
    "best_profit": "Profit",
    "best_efficiency": "Efficiency",
    "best_fairness": "Fairness",
    "cum_eval_time_sec": "CumTime(s)",
    "mean_eval_time_sec": "MeanTime(s)",
    "pareto_size": "ParetoSize",
    "real_evals": "RealEvals",
    "warm_start_rate": "WarmStartRate",
    "mean_warm_start_gate_score": "GateScore",
    "mean_warm_start_blend": "TransferBlend",
    "mean_warm_start_compatibility": "TransferCompat",
}
LOWER_IS_BETTER = {"cum_eval_time_sec", "mean_eval_time_sec"}


def _parse_variant_specs(specs: Sequence[str]) -> List[Tuple[str, str]]:
    variants: List[Tuple[str, str]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --variant value: {spec!r}. Use Label=results_root.")
        label, path = spec.split("=", 1)
        label = label.strip()
        path = path.strip()
        if not label or not path:
            raise ValueError(f"Invalid --variant value: {spec!r}. Use Label=results_root.")
        variants.append((label, path))
    return variants


def _load_variant_frame(results_root: str, algorithm: str | None) -> pd.DataFrame:
    final_metrics_path = os.path.join(results_root, "final_metrics_by_seed.csv")
    if not os.path.exists(final_metrics_path):
        raise FileNotFoundError(f"Missing final_metrics_by_seed.csv under {results_root}")
    df = pd.read_csv(final_metrics_path)
    if algorithm and "algorithm" in df.columns:
        df = df[df["algorithm"] == algorithm].copy()
    if "seed" not in df.columns:
        raise ValueError(f"{final_metrics_path} is missing the `seed` column.")
    if df.empty:
        suffix = f" for algorithm {algorithm}" if algorithm else ""
        raise ValueError(f"No rows found in {final_metrics_path}{suffix}.")
    return df.sort_values("seed").reset_index(drop=True)


def _format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.4f} +/- {std:.4f}"


def _ci95(std: float, n: int) -> float:
    if n <= 1:
        return 0.0
    return 1.96 * std / np.sqrt(n)


def _paired_cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if len(diff) <= 1:
        return 0.0
    std = float(np.std(diff, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.mean(diff) / std)


def _common_seed_pairs(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> pd.DataFrame:
    cols = ["seed", metric]
    left = a[cols].rename(columns={metric: "x"})
    right = b[cols].rename(columns={metric: "y"})
    merged = left.merge(right, on="seed", how="inner").dropna()
    return merged.sort_values("seed").reset_index(drop=True)


def _metric_rank_direction(metric: str) -> bool:
    return metric not in LOWER_IS_BETTER


def _build_summary_rows(variant_frames: Dict[str, pd.DataFrame], metrics: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for label, df in variant_frames.items():
        row: Dict[str, object] = {"variant": label, "num_seeds": int(df["seed"].nunique())}
        for metric in metrics:
            vals = df[metric].to_numpy(dtype=float)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=0))
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95"] = _ci95(std, len(vals))
            row[metric] = _format_mean_std(mean, std)
        rows.append(row)
    return pd.DataFrame(rows)


def _best_variant_map(summary_df: pd.DataFrame, metrics: Sequence[str]) -> Dict[str, str]:
    best: Dict[str, str] = {}
    for metric in metrics:
        col = f"{metric}_mean"
        if _metric_rank_direction(metric):
            idx = summary_df[col].astype(float).idxmax()
        else:
            idx = summary_df[col].astype(float).idxmin()
        best[metric] = str(summary_df.loc[idx, "variant"])
    return best


def _build_display_table(summary_df: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    best = _best_variant_map(summary_df, metrics)
    table = pd.DataFrame({"Variant": summary_df["variant"], "Seeds": summary_df["num_seeds"]})
    for metric in metrics:
        label = DISPLAY_NAMES.get(metric, metric)
        values = []
        for _, row in summary_df.iterrows():
            cell = str(row[metric])
            if str(row["variant"]) == best[metric]:
                cell = f"**{cell}**"
            values.append(cell)
        table[label] = values
    return table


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


def _to_latex_table(summary_df: pd.DataFrame, metrics: Sequence[str]) -> str:
    best = _best_variant_map(summary_df, metrics)
    rows: List[Dict[str, object]] = []
    for _, row in summary_df.iterrows():
        item: Dict[str, object] = {
            "Variant": row["variant"],
            "Seeds": int(row["num_seeds"]),
        }
        for metric in metrics:
            value = str(row[metric]).replace(" +/- ", r" $\pm$ ")
            if str(row["variant"]) == best[metric]:
                value = r"\textbf{" + value + "}"
            item[DISPLAY_NAMES.get(metric, metric)] = value
        rows.append(item)
    return pd.DataFrame(rows).to_latex(index=False, escape=False)


def _build_significance_rows(
    variant_frames: Dict[str, pd.DataFrame],
    metrics: Sequence[str],
    baseline: str,
) -> pd.DataFrame:
    if baseline not in variant_frames:
        raise ValueError(f"Baseline {baseline!r} was not found in the provided variants.")
    rows: List[Dict[str, object]] = []
    base_df = variant_frames[baseline]
    for label, df in variant_frames.items():
        if label == baseline:
            continue
        for metric in metrics:
            paired = _common_seed_pairs(base_df, df, metric)
            if len(paired) == 0:
                rows.append(
                    {
                        "baseline": baseline,
                        "variant": label,
                        "metric": metric,
                        "num_common_seeds": 0,
                        "baseline_mean": np.nan,
                        "variant_mean": np.nan,
                        "mean_diff_variant_minus_baseline": np.nan,
                        "paired_t_pvalue": np.nan,
                        "wilcoxon_pvalue": np.nan,
                        "cohen_d_paired": np.nan,
                    }
                )
                continue
            x = paired["x"].to_numpy(dtype=float)
            y = paired["y"].to_numpy(dtype=float)
            if len(x) >= 2:
                paired_t = float(ttest_rel(y, x).pvalue)
                try:
                    if np.allclose(x, y):
                        wilcox = 1.0
                    else:
                        wilcox = float(wilcoxon(y, x, zero_method="wilcox", alternative="two-sided").pvalue)
                except Exception:
                    wilcox = np.nan
                effect = _paired_cohen_d(y, x)
            else:
                paired_t = np.nan
                wilcox = np.nan
                effect = np.nan
            rows.append(
                {
                    "baseline": baseline,
                    "variant": label,
                    "metric": metric,
                    "num_common_seeds": int(len(paired)),
                    "baseline_mean": float(np.mean(x)),
                    "variant_mean": float(np.mean(y)),
                    "mean_diff_variant_minus_baseline": float(np.mean(y - x)),
                    "paired_t_pvalue": paired_t,
                    "wilcoxon_pvalue": wilcox,
                    "cohen_d_paired": effect,
                }
            )
    return pd.DataFrame(rows)


def _save_outputs(
    summary_df: pd.DataFrame,
    display_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    output_dir: str,
    metrics: Sequence[str],
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    summary_df.to_csv(os.path.join(output_dir, "ablation_numeric_summary.csv"), index=False)
    display_df.to_csv(os.path.join(output_dir, "ablation_table.csv"), index=False)
    with open(os.path.join(output_dir, "ablation_table.md"), "w", encoding="utf-8") as f:
        f.write(_dataframe_to_markdown(display_df))
        f.write("\n")
    with open(os.path.join(output_dir, "ablation_table.tex"), "w", encoding="utf-8") as f:
        f.write(_to_latex_table(summary_df, metrics))
    sig_df.to_csv(os.path.join(output_dir, "ablation_significance.csv"), index=False)
    with open(os.path.join(output_dir, "ablation_significance.md"), "w", encoding="utf-8") as f:
        f.write(_dataframe_to_markdown(sig_df))
        f.write("\n")


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate paper-ready ablation tables and significance tests from experiment result roots.")
    parser.add_argument(
        "--variant",
        action="append",
        required=True,
        help="Variant spec in the form Label=results_root. Repeat this argument for multiple variants.",
    )
    parser.add_argument("--algorithm", type=str, default=None, help="Optional algorithm name to filter from final_metrics_by_seed.csv, e.g. TL-SAMOGP.")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["hypervolume", "best_profit", "best_efficiency", "best_fairness", "cum_eval_time_sec"],
    )
    parser.add_argument("--baseline", type=str, default=None, help="Baseline label for paired significance tests. Defaults to the first variant.")
    parser.add_argument("--output_dir", type=str, default="paper_tables")
    return parser


if __name__ == "__main__":
    args = _build_argparser().parse_args()
    variants = _parse_variant_specs(args.variant)
    variant_frames = {label: _load_variant_frame(path, args.algorithm) for label, path in variants}
    summary_df = _build_summary_rows(variant_frames, args.metrics)
    display_df = _build_display_table(summary_df, args.metrics)
    baseline = args.baseline or variants[0][0]
    sig_df = _build_significance_rows(variant_frames, args.metrics, baseline)
    _save_outputs(summary_df, display_df, sig_df, args.output_dir, args.metrics)
    print(f"Saved ablation tables to: {args.output_dir}")
