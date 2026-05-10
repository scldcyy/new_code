from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def _interp_curve(x: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.full_like(grid, np.nan, dtype=float)
    order = np.argsort(x)
    x = np.asarray(x, dtype=float)[order]
    y = np.asarray(y, dtype=float)[order]
    x, uniq_idx = np.unique(x, return_index=True)
    y = y[uniq_idx]
    if len(x) == 1:
        return np.full_like(grid, y[0], dtype=float)
    return np.interp(grid, x, y)


def _paired_cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if len(diff) <= 1:
        return 0.0
    std = float(np.std(diff, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.mean(diff) / std)


def _load_seed_results(results_root: str, algorithms: Sequence[str]) -> Dict[Tuple[str, int], Dict[str, object]]:
    seed_results: Dict[Tuple[str, int], Dict[str, object]] = {}
    for algo in algorithms:
        algo_dir = os.path.join(results_root, algo)
        if not os.path.isdir(algo_dir):
            continue
        for name in sorted(os.listdir(algo_dir)):
            if not name.startswith("seed_") or not name.endswith(".json"):
                continue
            path = os.path.join(algo_dir, name)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            seed = int(data["seed"])
            seed_results[(algo, seed)] = data
    if not seed_results:
        raise ValueError(f"No seed JSON files found under {results_root}.")
    return seed_results


def _collect_final_pareto_points(
    seed_results: Dict[Tuple[str, int], Dict[str, object]]
) -> Tuple[pd.DataFrame, np.ndarray]:
    rows: List[Dict[str, object]] = []
    all_points: List[np.ndarray] = []
    for (algo, seed), data in seed_results.items():
        pareto = [item.get("fitness") for item in data.get("pareto", []) if item.get("fitness") is not None]
        if not pareto:
            continue
        points = _filter_nondominated(np.asarray(pareto, dtype=float))
        all_points.append(points)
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
    if not all_points:
        raise ValueError(f"No Pareto points found under {results_root}.")
    return pd.DataFrame(rows), np.vstack(all_points)


def _reference_point(points: np.ndarray, margin_ratio: float) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    span = np.maximum(hi - lo, 1.0)
    return lo - margin_ratio * span


def _raw_hv_by_seed(point_df: pd.DataFrame, ref: np.ndarray) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (algo, seed), group in point_df.groupby(["algorithm", "seed"], sort=True):
        pts = group[["profit", "efficiency", "fairness"]].to_numpy(dtype=float)
        rows.append(
            {
                "algorithm": algo,
                "seed": int(seed),
                "raw_hv": float(_exact_3d_hv(pts, ref)),
                "pareto_points": int(len(pts)),
            }
        )
    return pd.DataFrame(rows)


def _summarize_raw_hv(raw_hv_df: pd.DataFrame, algorithms: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for algo in algorithms:
        group = raw_hv_df[raw_hv_df["algorithm"] == algo]
        if group.empty:
            continue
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


def _raw_hv_significance(raw_hv_df: pd.DataFrame, algorithms: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pivot = raw_hv_df.pivot(index="seed", columns="algorithm", values="raw_hv")
    pivot = pivot[[algo for algo in algorithms if algo in pivot.columns]].dropna(axis=0, how="any")

    friedman_rows: List[Dict[str, object]] = []
    if pivot.shape[0] >= 2 and pivot.shape[1] >= 3:
        stat, p = friedmanchisquare(*[pivot[col].to_numpy(dtype=float) for col in pivot.columns])
        friedman_rows.append(
            {
                "metric": "hypervolume",
                "num_seeds": int(pivot.shape[0]),
                "num_algorithms": int(pivot.shape[1]),
                "friedman_stat": float(stat),
                "friedman_pvalue": float(p),
            }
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
                w_p, w_stat = 1.0, 0.0
            pair_rows.append(
                {
                    "metric": "hypervolume",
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
        pair_df["paired_t_pvalue_holm"] = np.nan
        pair_df["wilcoxon_pvalue_holm"] = np.nan
        pair_df["paired_t_pvalue_holm"] = multipletests(pair_df["paired_t_pvalue"], method="holm")[1]
        pair_df["wilcoxon_pvalue_holm"] = multipletests(pair_df["wilcoxon_pvalue"], method="holm")[1]
    return pair_df, pd.DataFrame(friedman_rows)


def _reconstruct_raw_hv_histories(
    seed_results: Dict[Tuple[str, int], Dict[str, object]], raw_hv_df: pd.DataFrame
) -> Dict[str, Dict[int, pd.DataFrame]]:
    raw_map = {
        (str(row.algorithm), int(row.seed)): float(row.raw_hv)
        for row in raw_hv_df.itertuples(index=False)
    }
    histories: Dict[str, Dict[int, pd.DataFrame]] = {}
    for (algo, seed), data in seed_results.items():
        hist = pd.DataFrame(data.get("history", []))
        if hist.empty or "real_evals" not in hist.columns or "hypervolume" not in hist.columns:
            continue
        norm_hist = hist[["real_evals", "hypervolume"]].copy()
        norm_final = float(norm_hist["hypervolume"].iloc[-1])
        raw_final = raw_map[(algo, seed)]
        scale = 0.0 if abs(norm_final) < EPS else raw_final / norm_final
        # Historical Pareto sets were not fully saved for all baselines, so we restore
        # raw-HV units by matching each seed's final exact raw HV and preserving its
        # recorded convergence shape.
        norm_hist["hypervolume"] = norm_hist["hypervolume"].astype(float) * scale
        histories.setdefault(algo, {})[seed] = norm_hist
    return histories


def _aggregate_curves(
    reconstructed_histories: Dict[str, Dict[int, pd.DataFrame]], algorithms: Sequence[str]
) -> Dict[str, pd.DataFrame]:
    curves: Dict[str, pd.DataFrame] = {}
    for algo in algorithms:
        seed_map = reconstructed_histories.get(algo, {})
        valid = [df for df in seed_map.values() if not df.empty]
        if not valid:
            continue
        max_x = max(int(df["real_evals"].max()) for df in valid)
        grid = np.arange(1, max_x + 1, dtype=float)
        arrs = []
        for df in valid:
            arrs.append(
                _interp_curve(
                    df["real_evals"].to_numpy(dtype=float),
                    df["hypervolume"].to_numpy(dtype=float),
                    grid,
                )
            )
        arr = np.asarray(arrs, dtype=float)
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        curves[algo] = pd.DataFrame(
            {
                "real_evals": grid.astype(int),
                "hypervolume_mean": mean,
                "hypervolume_std": std,
            }
        )
    return curves


def _write_curves(results_root: str, curves: Dict[str, pd.DataFrame], algorithms: Sequence[str]) -> None:
    plt.figure(figsize=(7, 4))
    for algo in algorithms:
        curve = curves.get(algo)
        if curve is None or curve.empty:
            continue
        algo_dir = os.path.join(results_root, algo)
        os.makedirs(algo_dir, exist_ok=True)
        csv_path = os.path.join(algo_dir, "hypervolume_curve.csv")
        png_path = os.path.join(algo_dir, "hypervolume_curve.png")
        curve.to_csv(csv_path, index=False)

        x = curve["real_evals"].to_numpy(dtype=float)
        mean = curve["hypervolume_mean"].to_numpy(dtype=float)
        std = curve["hypervolume_std"].to_numpy(dtype=float)

        plt.plot(x, mean, label=algo)
        plt.fill_between(x, mean - std, mean + std, alpha=0.15)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(x, mean, label=algo, linewidth=2.0)
        ax.fill_between(x, mean - std, mean + std, alpha=0.20)
        ax.set_xlabel("Real evaluations")
        ax.set_ylabel("raw hypervolume")
        ax.set_title(f"{algo} - raw hypervolume")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(png_path, dpi=200)
        plt.close(fig)

    plt.xlabel("Real evaluations")
    plt.ylabel("raw hypervolume")
    plt.title("Comparison curve - raw hypervolume")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_root, "comparison_hypervolume_curve.png"), dpi=200)
    plt.close()


def _write_bar_plot(summary_df: pd.DataFrame, results_root: str) -> None:
    if summary_df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(summary_df["algorithm"], summary_df["raw_hv_mean"])
    ax.set_ylabel("raw hypervolume")
    ax.set_title("Algorithm comparison - raw hypervolume")
    ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(results_root, "hypervolume_mean_bar.png"), dpi=200)
    plt.close(fig)


def _update_final_metrics(results_root: str, raw_hv_df: pd.DataFrame) -> None:
    path = os.path.join(results_root, "final_metrics_by_seed.csv")
    df = pd.read_csv(path)
    hv_map = {
        (str(row.algorithm), int(row.seed)): float(row.raw_hv)
        for row in raw_hv_df.itertuples(index=False)
    }
    df["hypervolume"] = [
        hv_map.get((str(algo), int(seed)), float(hv))
        for algo, seed, hv in zip(df["algorithm"], df["seed"], df["hypervolume"])
    ]
    df.sort_values(["algorithm", "seed"]).to_csv(path, index=False)


def _update_summary(results_root: str, raw_summary_df: pd.DataFrame) -> None:
    path = os.path.join(results_root, "comparison_summary.csv")
    df = pd.read_csv(path)
    mean_map = {
        str(row.algorithm): float(row.raw_hv_mean)
        for row in raw_summary_df.itertuples(index=False)
    }
    std_map = {
        str(row.algorithm): float(row.raw_hv_std)
        for row in raw_summary_df.itertuples(index=False)
    }
    df["hypervolume_mean"] = [mean_map.get(str(algo), float(val)) for algo, val in zip(df["algorithm"], df["hypervolume_mean"])]
    df["hypervolume_std"] = [std_map.get(str(algo), float(val)) for algo, val in zip(df["algorithm"], df["hypervolume_std"])]
    df = df.sort_values("hypervolume_mean", ascending=False).reset_index(drop=True)
    df.to_csv(path, index=False)


def _update_significance(
    results_root: str, raw_pairwise_df: pd.DataFrame, raw_friedman_df: pd.DataFrame
) -> None:
    pairwise_path = os.path.join(results_root, "pairwise_significance_tests.csv")
    friedman_path = os.path.join(results_root, "friedman_tests.csv")

    pairwise_df = pd.read_csv(pairwise_path)
    pairwise_df = pairwise_df[pairwise_df["metric"] != "hypervolume"].copy()
    pairwise_df = pd.concat([raw_pairwise_df, pairwise_df], ignore_index=True)
    pairwise_df.to_csv(pairwise_path, index=False)

    friedman_df = pd.read_csv(friedman_path)
    friedman_df = friedman_df[friedman_df["metric"] != "hypervolume"].copy()
    friedman_df = pd.concat([raw_friedman_df, friedman_df], ignore_index=True)
    friedman_df.to_csv(friedman_path, index=False)


def _write_reference(results_root: str, ref: np.ndarray, margin_ratio: float, algorithms: Sequence[str]) -> None:
    with open(os.path.join(results_root, "raw_hv_reference_point.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "reference_point": {
                    "profit": float(ref[0]),
                    "efficiency": float(ref[1]),
                    "fairness": float(ref[2]),
                },
                "margin_ratio": float(margin_ratio),
                "algorithms": list(algorithms),
                "note": "Final raw HV is exact; raw HV curves are restored from saved normalized histories by matching each seed's final exact raw HV.",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rebuild raw hypervolume summaries and convergence curves for comparison results.")
    parser.add_argument("--results_root", type=str, required=True)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["TL-SAMOGP", "TL-SAMPMOGP", "TL-SAMODE", "Upper-PPO"],
    )
    parser.add_argument(
        "--margin_ratio",
        type=float,
        default=0.0,
        help="Reference point margin below pooled empirical minima. Default keeps the raw empirical lower bound.",
    )
    return parser


def main() -> None:
    args = _build_argparser().parse_args()
    seed_results = _load_seed_results(args.results_root, args.algorithms)
    point_df, all_points = _collect_final_pareto_points(seed_results)
    ref = _reference_point(all_points, args.margin_ratio)
    raw_hv_df = _raw_hv_by_seed(point_df, ref)
    raw_summary_df = _summarize_raw_hv(raw_hv_df, args.algorithms)
    raw_pairwise_df, raw_friedman_df = _raw_hv_significance(raw_hv_df, args.algorithms)
    reconstructed_histories = _reconstruct_raw_hv_histories(seed_results, raw_hv_df)
    curves = _aggregate_curves(reconstructed_histories, args.algorithms)

    raw_hv_df.to_csv(os.path.join(args.results_root, "raw_hv_by_seed.csv"), index=False)
    raw_summary_df.to_csv(os.path.join(args.results_root, "raw_hv_summary.csv"), index=False)
    raw_pairwise_df.to_csv(os.path.join(args.results_root, "raw_hv_pairwise_significance.csv"), index=False)
    raw_friedman_df.to_csv(os.path.join(args.results_root, "raw_hv_friedman_tests.csv"), index=False)
    _write_reference(args.results_root, ref, args.margin_ratio, args.algorithms)

    _write_curves(args.results_root, curves, args.algorithms)
    _write_bar_plot(raw_summary_df, args.results_root)
    _update_final_metrics(args.results_root, raw_hv_df)
    _update_summary(args.results_root, raw_summary_df)
    _update_significance(args.results_root, raw_pairwise_df, raw_friedman_df)

    print("Reference point:", ref.tolist())
    print(raw_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
