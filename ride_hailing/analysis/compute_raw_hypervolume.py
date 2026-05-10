from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, ttest_rel, wilcoxon
from statsmodels.stats.multitest import multipletests


EPS = 1e-12


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a >= b - EPS) and np.any(a > b + EPS))


def _filter_nondominated(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.size == 0:
        return np.empty((0, 0), dtype=float)
    keep = []
    for i, p in enumerate(pts):
        if not any(i != j and _dominates(pts[j], p) for j in range(len(pts))):
            keep.append(p)
    return np.asarray(keep, dtype=float)


def _exact_2d_hv(points: np.ndarray, ref: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if pts.size == 0:
        return 0.0
    ys = sorted(set([float(ref[0])] + [float(p[0]) for p in pts]))
    area = 0.0
    for i in range(len(ys) - 1):
        y0 = ys[i]
        y1 = ys[i + 1]
        if y1 <= y0:
            continue
        active = pts[pts[:, 0] >= y1 - EPS]
        if len(active) == 0:
            continue
        z_max = float(np.max(active[:, 1]))
        if z_max > ref[1]:
            area += (y1 - y0) * (z_max - ref[1])
    return float(area)


def _exact_3d_hv(points: np.ndarray, ref: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if pts.size == 0:
        return 0.0
    pts = pts[np.all(pts >= ref - EPS, axis=1)]
    if pts.size == 0:
        return 0.0
    pts = _filter_nondominated(pts)
    xs = sorted(set([float(ref[0])] + [float(p[0]) for p in pts]))
    volume = 0.0
    for i in range(len(xs) - 1):
        x0 = xs[i]
        x1 = xs[i + 1]
        if x1 <= x0:
            continue
        active = pts[pts[:, 0] >= x1 - EPS]
        if len(active) == 0:
            continue
        yz = active[:, 1:]
        volume += (x1 - x0) * _exact_2d_hv(yz, ref[1:])
    return float(volume)


def _load_pareto_points(results_root: str, algorithms: Sequence[str]) -> Tuple[pd.DataFrame, np.ndarray]:
    rows: List[Dict[str, object]] = []
    all_points: List[np.ndarray] = []
    for algo in algorithms:
        algo_dir = os.path.join(results_root, algo)
        if not os.path.isdir(algo_dir):
            continue
        for name in os.listdir(algo_dir):
            if not name.startswith("seed_") or not name.endswith(".json"):
                continue
            result_path = os.path.join(algo_dir, name)
            with open(result_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            seed = int(data["seed"])
            pareto = [item.get("fitness") for item in data.get("pareto", []) if item.get("fitness") is not None]
            if not pareto:
                continue
            points = _filter_nondominated(np.asarray(pareto, dtype=float))
            for point in points:
                rows.append(
                    {
                        "algorithm": algo,
                        "seed": seed,
                        "profit": float(point[0]),
                        "efficiency": float(point[1]),
                        "fairness": float(point[2]),
                    }
                )
            all_points.append(points)
    if not all_points:
        raise ValueError(f"No Pareto points found under {results_root}.")
    return pd.DataFrame(rows), np.vstack(all_points)


def _global_reference_point(points: np.ndarray, margin_ratio: float) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    span = np.maximum(hi - lo, 1.0)
    return lo - margin_ratio * span


def _compute_raw_hv_table(point_df: pd.DataFrame, ref: np.ndarray) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (algo, seed), group in point_df.groupby(["algorithm", "seed"], sort=True):
        pts = group[["profit", "efficiency", "fairness"]].to_numpy(dtype=float)
        hv = _exact_3d_hv(pts, ref)
        rows.append(
            {
                "algorithm": algo,
                "seed": int(seed),
                "raw_hv": float(hv),
                "pareto_points": int(len(pts)),
            }
        )
    return pd.DataFrame(rows)


def _summarize(raw_hv_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for algo, group in raw_hv_df.groupby("algorithm", sort=False):
        vals = group["raw_hv"].to_numpy(dtype=float)
        rows.append(
            {
                "algorithm": algo,
                "num_seeds": int(len(vals)),
                "raw_hv_mean": float(np.mean(vals)),
                "raw_hv_std": float(np.std(vals, ddof=0)),
                "raw_hv_min": float(np.min(vals)),
                "raw_hv_max": float(np.max(vals)),
            }
        )
    return pd.DataFrame(rows).sort_values("raw_hv_mean", ascending=False).reset_index(drop=True)


def _paired_cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if len(diff) <= 1:
        return 0.0
    std = float(np.std(diff, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.mean(diff) / std)


def _significance_tables(raw_hv_df: pd.DataFrame, algorithms: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pivot = raw_hv_df.pivot(index="seed", columns="algorithm", values="raw_hv")
    pivot = pivot[[algo for algo in algorithms if algo in pivot.columns]].dropna(axis=0, how="any")
    friedman_df = pd.DataFrame()
    if pivot.shape[0] >= 2 and pivot.shape[1] >= 3:
        stat, p = friedmanchisquare(*[pivot[col].to_numpy(dtype=float) for col in pivot.columns])
        friedman_df = pd.DataFrame(
            [
                {
                    "metric": "raw_hv",
                    "num_seeds": int(pivot.shape[0]),
                    "num_algorithms": int(pivot.shape[1]),
                    "friedman_stat": float(stat),
                    "friedman_pvalue": float(p),
                }
            ]
        )

    pair_rows: List[Dict[str, object]] = []
    cols = list(pivot.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            x = pivot[a].to_numpy(dtype=float)
            y = pivot[b].to_numpy(dtype=float)
            if len(x) < 2:
                continue
            t_p = float(ttest_rel(x, y).pvalue)
            try:
                if np.allclose(x, y):
                    w_p, w_stat = 1.0, 0.0
                else:
                    res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
                    w_p, w_stat = float(res.pvalue), float(res.statistic)
            except Exception:
                w_p, w_stat = np.nan, np.nan
            pair_rows.append(
                {
                    "metric": "raw_hv",
                    "algo_a": a,
                    "algo_b": b,
                    "num_seeds": int(len(x)),
                    "mean_a": float(np.mean(x)),
                    "mean_b": float(np.mean(y)),
                    "mean_diff_a_minus_b": float(np.mean(x - y)),
                    "paired_t_pvalue": t_p,
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_pvalue": w_p,
                    "cohen_d_paired": _paired_cohen_d(x, y),
                }
            )
    pair_df = pd.DataFrame(pair_rows)
    if not pair_df.empty:
        pair_df["paired_t_pvalue_holm"] = multipletests(pair_df["paired_t_pvalue"], method="holm")[1]
        valid_w = pair_df["wilcoxon_pvalue"].notna()
        pair_df["wilcoxon_pvalue_holm"] = np.nan
        if valid_w.any():
            pair_df.loc[valid_w, "wilcoxon_pvalue_holm"] = multipletests(pair_df.loc[valid_w, "wilcoxon_pvalue"], method="holm")[1]
    return pair_df, friedman_df


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute exact raw hypervolume from saved Pareto fronts.")
    parser.add_argument("--results_root", type=str, required=True)
    parser.add_argument("--algorithms", nargs="+", default=["TL-SAMOGP", "TL-SAMPMOGP", "TL-SAMODE", "Upper-PPO"])
    parser.add_argument("--margin_ratio", type=float, default=0.01, help="Reference point margin below empirical minima.")
    parser.add_argument("--output_dir", type=str, default=None)
    return parser


if __name__ == "__main__":
    args = _build_argparser().parse_args()
    output_dir = args.output_dir or args.results_root
    os.makedirs(output_dir, exist_ok=True)

    point_df, all_points = _load_pareto_points(args.results_root, args.algorithms)
    ref = _global_reference_point(all_points, args.margin_ratio)
    raw_hv_df = _compute_raw_hv_table(point_df, ref)
    summary_df = _summarize(raw_hv_df)
    pairwise_df, friedman_df = _significance_tables(raw_hv_df, args.algorithms)

    point_df.to_csv(os.path.join(output_dir, "raw_hv_points.csv"), index=False)
    raw_hv_df.to_csv(os.path.join(output_dir, "raw_hv_by_seed.csv"), index=False)
    summary_df.to_csv(os.path.join(output_dir, "raw_hv_summary.csv"), index=False)
    pairwise_df.to_csv(os.path.join(output_dir, "raw_hv_pairwise_significance.csv"), index=False)
    friedman_df.to_csv(os.path.join(output_dir, "raw_hv_friedman_tests.csv"), index=False)
    with open(os.path.join(output_dir, "raw_hv_reference_point.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "reference_point": {
                    "profit": float(ref[0]),
                    "efficiency": float(ref[1]),
                    "fairness": float(ref[2]),
                },
                "margin_ratio": float(args.margin_ratio),
                "algorithms": list(args.algorithms),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("Reference point:", ref.tolist())
    print(summary_df.to_string(index=False))
