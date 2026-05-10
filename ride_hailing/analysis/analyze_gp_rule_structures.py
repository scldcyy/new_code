from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd


DEFAULT_ALGOS = ("TL-SAMOGP", "TL-SAMPMOGP")
DEFAULT_SEEDS = (7, 13, 23)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _tree_depth(node: Dict[str, Any]) -> int:
    children = node.get("children", [])
    if not children:
        return 0
    return 1 + max(_tree_depth(child) for child in children)


def _node_count(node: Dict[str, Any]) -> int:
    return 1 + sum(_node_count(child) for child in node.get("children", []))


def _truncate(text: str, limit: int = 96) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _representation_key(item: Dict[str, Any]) -> str:
    return json.dumps(item.get("representation", {}), sort_keys=True, ensure_ascii=False)


def _collect_rows(results_root: Path, algorithms: Sequence[str], seeds: Sequence[int]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for algorithm in algorithms:
        for seed in seeds:
            artifact_path = results_root / algorithm / "artifacts" / f"seed_{seed}_pareto.json"
            if not artifact_path.exists():
                continue
            artifact = _load_json(artifact_path)
            eval_trace_path = results_root / algorithm / "artifacts" / f"seed_{seed}_evaluations.json"
            eval_meta: Dict[str, Dict[str, Any]] = {}
            if eval_trace_path.exists():
                for item in _load_json(eval_trace_path).get("evaluations", []):
                    eval_meta[_representation_key(item)] = dict(item.get("metadata", {}))

            for index, item in enumerate(artifact.get("policies", [])):
                fit = np.asarray(item.get("fitness", []), dtype=float)
                if fit.size != 3:
                    continue
                representation = item.get("representation", {})
                if representation.get("type") != "gp_tree":
                    continue
                meta = eval_meta.get(_representation_key(item), {})
                surge_tree = representation["surge_tree"]
                subsidy_tree = representation["subsidy_tree"]
                rows.append(
                    {
                        "algorithm": algorithm,
                        "seed": int(seed),
                        "policy_index": int(index),
                        "profit": float(fit[0]),
                        "efficiency": float(fit[1]),
                        "fairness": float(fit[2]),
                        "surge_formula": str(item["formulas"]["surge"]),
                        "subsidy_formula": str(item["formulas"]["subsidy"]),
                        "surge_formula_brief": _truncate(item["formulas"]["surge"]),
                        "subsidy_formula_brief": _truncate(item["formulas"]["subsidy"]),
                        "surge_depth": int(_tree_depth(surge_tree)),
                        "subsidy_depth": int(_tree_depth(subsidy_tree)),
                        "surge_size": int(_node_count(surge_tree)),
                        "subsidy_size": int(_node_count(subsidy_tree)),
                        "structure_score": float(meta.get("structure_score", math.nan)),
                        "surge_variables": ",".join(meta.get("surge_variables", [])),
                        "subsidy_variables": ",".join(meta.get("subsidy_variables", [])),
                        "surge_unique_bins": float(meta.get("surge_spatial_unique_bins", math.nan)),
                        "subsidy_unique_bins": float(meta.get("subsidy_spatial_unique_bins", math.nan)),
                    }
                )
    return pd.DataFrame(rows)


def _norm_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for algorithm, group in result.groupby("algorithm"):
        idx = group.index
        fits = group[["profit", "efficiency", "fairness"]].to_numpy(dtype=float)
        lo = np.min(fits, axis=0)
        hi = np.max(fits, axis=0)
        span = np.where(np.abs(hi - lo) < 1e-9, 1.0, hi - lo)
        norm = (fits - lo) / span
        result.loc[idx, "profit_norm"] = norm[:, 0]
        result.loc[idx, "efficiency_norm"] = norm[:, 1]
        result.loc[idx, "fairness_norm"] = norm[:, 2]
        result.loc[idx, "balanced_score"] = np.mean(norm, axis=1)
    return result


def _pick_representatives(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    preference_map = {
        "利润偏向": "profit",
        "效率偏向": "efficiency",
        "公平偏向": "fairness",
        "均衡偏向": "balanced_score",
    }
    for algorithm, group in df.groupby("algorithm"):
        for label, metric in preference_map.items():
            chosen = group.sort_values(
                by=[metric, "structure_score", "profit_norm", "efficiency_norm", "fairness_norm"],
                ascending=[False, False, False, False, False],
            ).iloc[0]
            row = dict(chosen)
            row["preference"] = label
            rows.append(row)
    columns = [
        "algorithm",
        "preference",
        "seed",
        "policy_index",
        "profit",
        "efficiency",
        "fairness",
        "surge_depth",
        "surge_size",
        "subsidy_depth",
        "subsidy_size",
        "structure_score",
        "surge_variables",
        "subsidy_variables",
        "surge_unique_bins",
        "subsidy_unique_bins",
        "surge_formula_brief",
        "subsidy_formula_brief",
        "surge_formula",
        "subsidy_formula",
    ]
    return pd.DataFrame(rows)[columns]


def _markdown_table(df: pd.DataFrame, columns: Sequence[str]) -> str:
    view = df.loc[:, columns].copy()
    headers = [str(col) for col in view.columns]
    rows = [[str(value) for value in row] for row in view.to_numpy()]
    widths = [len(col) for col in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt(cells: Sequence[str]) -> str:
        padded = [cell.ljust(widths[idx]) for idx, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    header = _fmt(headers)
    sep = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [_fmt(row) for row in rows]
    return "\n".join([header, sep, *body])


def _save_outputs(all_rows: pd.DataFrame, representatives: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows.to_csv(output_dir / "gp_rule_catalog.csv", index=False)
    representatives.to_csv(output_dir / "gp_rule_representatives.csv", index=False)
    md_columns = [
        "algorithm",
        "preference",
        "seed",
        "policy_index",
        "profit",
        "efficiency",
        "fairness",
        "structure_score",
        "surge_variables",
        "subsidy_variables",
        "surge_formula_brief",
        "subsidy_formula_brief",
    ]
    with (output_dir / "gp_rule_representatives.md").open("w", encoding="utf-8") as f:
        f.write(_markdown_table(representatives, md_columns))
        f.write("\n")


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize representative GP rules for TL-SAMOGP and TL-SAMPMOGP.")
    parser.add_argument("--results-root", type=Path, default=Path("upper_exp_results_compare"))
    parser.add_argument("--algorithms", nargs="+", default=list(DEFAULT_ALGOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--output-dir", type=Path, default=Path("gp_rule_tables"))
    return parser


def main() -> None:
    args = _build_argparser().parse_args()
    rows = _collect_rows(args.results_root, args.algorithms, args.seeds)
    if rows.empty:
        raise ValueError("No GP rule rows were found under the requested results root.")
    rows = _norm_columns(rows)
    representatives = _pick_representatives(rows)
    _save_outputs(rows, representatives, args.output_dir)
    print(representatives.to_string(index=False))


if __name__ == "__main__":
    main()
