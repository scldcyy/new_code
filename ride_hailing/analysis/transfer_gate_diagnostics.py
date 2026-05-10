from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _parse_variant_specs(specs: Sequence[str]) -> List[Tuple[str, str]]:
    variants: List[Tuple[str, str]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --variant value: {spec!r}. Use Label=results_root.")
        label, path = spec.split("=", 1)
        variants.append((label.strip(), path.strip()))
    return variants


def _json_text(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(value)


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(col) for col in df.columns]
    rows = [[str(v) for v in row] for row in df.to_numpy()]
    widths = [len(col) for col in cols]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)) + " |"

    header = _fmt_row(cols)
    separator = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    body = [_fmt_row(row) for row in rows]
    return "\n".join([header, separator] + body)


def _load_result_jsons(results_root: str, algorithm: str) -> List[Tuple[str, Dict[str, object]]]:
    algo_dir = os.path.join(results_root, algorithm)
    if not os.path.isdir(algo_dir):
        return []
    pairs: List[Tuple[str, Dict[str, object]]] = []
    for name in sorted(os.listdir(algo_dir)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(algo_dir, name)
        with open(path, "r", encoding="utf-8") as f:
            pairs.append((path, json.load(f)))
    return pairs


def _resolve_trace_path(result_path: str, result: Dict[str, object]) -> Optional[str]:
    artifacts = result.get("artifacts", {}) if isinstance(result, dict) else {}
    rel = artifacts.get("evaluation_trace") if isinstance(artifacts, dict) else None
    if rel:
        path = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(os.path.dirname(result_path), rel))
        if os.path.exists(path):
            return path
    seed = result.get("seed")
    algorithm = result.get("algorithm")
    if seed is None or algorithm is None:
        return None
    fallback = os.path.join(os.path.dirname(result_path), "artifacts", f"seed_{seed}_evaluations.json")
    return fallback if os.path.exists(fallback) else None


def _load_trace_rows(label: str, results_root: str, algorithm: str) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for result_path, result in _load_result_jsons(results_root, algorithm):
        trace_path = _resolve_trace_path(result_path, result)
        if trace_path is None:
            continue
        with open(trace_path, "r", encoding="utf-8") as f:
            trace = json.load(f)
        seed = int(trace.get("seed", result.get("seed", -1)))
        for item in trace.get("evaluations", []):
            metadata = item.get("metadata", {}) or {}
            fitness = item.get("fitness") or [None, None, None]
            rows.append(
                {
                    "variant": label,
                    "algorithm": algorithm,
                    "seed": seed,
                    "eval_index": int(item.get("eval_index", len(rows) + 1)),
                    "profit": fitness[0],
                    "efficiency": fitness[1],
                    "fairness": fitness[2],
                    "warm_start_used": bool(metadata.get("warm_start_used", False)),
                    "warm_start_distance": metadata.get("warm_start_distance"),
                    "warm_start_distance_score": metadata.get("warm_start_distance_score"),
                    "warm_start_quality_score": metadata.get("warm_start_quality_score"),
                    "warm_start_reliability": metadata.get("warm_start_reliability"),
                    "warm_start_gate_score": metadata.get("warm_start_gate_score"),
                    "warm_start_blend": metadata.get("warm_start_blend"),
                    "warm_start_compatibility": metadata.get("warm_start_compatibility"),
                    "formulas": _json_text(item.get("formulas", {})),
                    "source_descriptor": _json_text(metadata.get("warm_start_source_descriptor", {})),
                    "source_fitness": _json_text(metadata.get("warm_start_source_fitness")),
                }
            )
    return pd.DataFrame(rows)


def _build_summary(df: pd.DataFrame, compatibility_threshold: float) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for variant, group in df.groupby("variant"):
        used = group[group["warm_start_used"] == True].copy()
        compat = used["warm_start_compatibility"].dropna().to_numpy(dtype=float) if not used.empty else np.asarray([], dtype=float)
        rows.append(
            {
                "variant": variant,
                "num_evals": int(len(group)),
                "num_warm_starts": int(len(used)),
                "warm_start_rate": float(np.mean(group["warm_start_used"].astype(float))) if len(group) else 0.0,
                "mean_gate_score": float(group["warm_start_gate_score"].fillna(0.0).mean()) if len(group) else 0.0,
                "mean_transfer_blend": float(group["warm_start_blend"].fillna(0.0).mean()) if len(group) else 0.0,
                "mean_distance": float(group["warm_start_distance"].fillna(np.nan).mean()) if len(group) else np.nan,
                "mean_reliability": float(group["warm_start_reliability"].fillna(np.nan).mean()) if len(group) else np.nan,
                "mean_compatibility": float(np.mean(compat)) if compat.size else np.nan,
                "negative_transfer_rate": float(np.mean(compat < compatibility_threshold)) if compat.size else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("variant").reset_index(drop=True)


def _top_negative_cases(df: pd.DataFrame, compatibility_threshold: float, top_k: int) -> pd.DataFrame:
    used = df[df["warm_start_used"] == True].copy()
    used = used[used["warm_start_compatibility"].notna()].copy()
    if used.empty:
        return pd.DataFrame()
    used["is_negative_transfer"] = used["warm_start_compatibility"].astype(float) < compatibility_threshold
    used = used.sort_values(["is_negative_transfer", "warm_start_compatibility", "warm_start_gate_score"], ascending=[False, True, False])
    return used.head(top_k).reset_index(drop=True)


def _plot_diagnostics(df: pd.DataFrame, output_dir: str, compatibility_threshold: float) -> None:
    if df.empty:
        return
    variants = list(df["variant"].drop_duplicates())
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    for variant in variants:
        vals = df.loc[df["variant"] == variant, "warm_start_gate_score"].dropna().to_numpy(dtype=float)
        if vals.size:
            ax.hist(vals, bins=20, alpha=0.45, label=variant)
    ax.set_title("Gate Score Distribution")
    ax.set_xlabel("warm_start_gate_score")
    ax.set_ylabel("count")
    ax.legend()
    ax.grid(True, alpha=0.25)

    ax = axes[0, 1]
    box_data = []
    labels = []
    for variant in variants:
        vals = df.loc[
            (df["variant"] == variant) & (df["warm_start_used"] == True),
            "warm_start_compatibility",
        ].dropna().to_numpy(dtype=float)
        if vals.size:
            box_data.append(vals)
            labels.append(variant)
    if box_data:
        ax.boxplot(box_data, tick_labels=labels, vert=True)
        ax.axhline(compatibility_threshold, color="red", linestyle="--", linewidth=1.2)
    ax.set_title("Warm-Start Compatibility")
    ax.set_ylabel("compatibility")
    ax.grid(True, alpha=0.25)

    ax = axes[1, 0]
    for variant in variants:
        group = df[df["variant"] == variant].copy()
        if group.empty:
            continue
        line = group.groupby("eval_index")["warm_start_reliability"].mean().reset_index()
        if not line.empty:
            ax.plot(line["eval_index"], line["warm_start_reliability"], label=variant)
    ax.set_title("Reliability by Evaluation Index")
    ax.set_xlabel("eval_index")
    ax.set_ylabel("mean reliability")
    ax.legend()
    ax.grid(True, alpha=0.25)

    ax = axes[1, 1]
    used = df[(df["warm_start_used"] == True) & (df["warm_start_compatibility"].notna())].copy()
    for variant in variants:
        group = used[used["variant"] == variant]
        if group.empty:
            continue
        ax.scatter(
            group["warm_start_gate_score"],
            group["warm_start_compatibility"],
            alpha=0.55,
            label=variant,
        )
    ax.axhline(compatibility_threshold, color="red", linestyle="--", linewidth=1.2)
    ax.set_title("Gate Score vs Compatibility")
    ax.set_xlabel("warm_start_gate_score")
    ax.set_ylabel("warm_start_compatibility")
    ax.legend()
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "transfer_gate_diagnostics.png"), dpi=180)
    plt.close()


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze adaptive transfer-gate traces and export diagnostics/figures.")
    parser.add_argument("--variant", action="append", required=True, help="Variant spec in the form Label=results_root.")
    parser.add_argument("--algorithm", type=str, default="TL-SAMOGP")
    parser.add_argument("--compatibility_threshold", type=float, default=0.6)
    parser.add_argument("--top_k_cases", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default="transfer_gate_diagnostics")
    return parser


if __name__ == "__main__":
    args = _build_argparser().parse_args()
    variants = _parse_variant_specs(args.variant)
    frames = [frame for frame in (_load_trace_rows(label, root, args.algorithm) for label, root in variants) if not frame.empty]
    records: List[Dict[str, object]] = []
    for frame in frames:
        records.extend(frame.to_dict(orient="records"))
    df = pd.DataFrame.from_records(records)

    os.makedirs(args.output_dir, exist_ok=True)
    if df.empty:
        empty_msg = "No evaluation traces were found. Please rerun experiments with the updated code so evaluation trace artifacts are generated."
        with open(os.path.join(args.output_dir, "README.txt"), "w", encoding="utf-8") as f:
            f.write(empty_msg + "\n")
        print(empty_msg)
    else:
        df.to_csv(os.path.join(args.output_dir, "transfer_gate_trace.csv"), index=False)
        summary_df = _build_summary(df, args.compatibility_threshold)
        summary_df.to_csv(os.path.join(args.output_dir, "transfer_gate_summary.csv"), index=False)
        with open(os.path.join(args.output_dir, "transfer_gate_summary.md"), "w", encoding="utf-8") as f:
            f.write(_dataframe_to_markdown(summary_df))
            f.write("\n")
        cases_df = _top_negative_cases(df, args.compatibility_threshold, args.top_k_cases)
        cases_df.to_csv(os.path.join(args.output_dir, "negative_transfer_cases.csv"), index=False)
        with open(os.path.join(args.output_dir, "negative_transfer_cases.md"), "w", encoding="utf-8") as f:
            f.write(_dataframe_to_markdown(cases_df) if not cases_df.empty else "No negative transfer cases found.\n")
        _plot_diagnostics(df, args.output_dir, args.compatibility_threshold)
        print(f"Saved transfer-gate diagnostics to: {args.output_dir}")
