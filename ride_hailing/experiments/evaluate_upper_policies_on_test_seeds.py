from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ride_hailing.experiments.utils import build_experiment_evaluator, compute_hv_from_fitness, set_global_seed
from ride_hailing.experiments.policy_artifacts import _load_serialized_policies, deserialize_policy


DEFAULT_ALGORITHMS = ("TL-SAMOGP", "TL-SAMPMOGP", "TL-SAMODE", "Upper-PPO")
DEFAULT_SOURCE_SEEDS = (7, 13, 23)
DEFAULT_TEST_SEEDS = (101, 202, 303)


@dataclass
class EvaluatedPolicy:
    algorithm: str
    source_seed: int
    test_seed: int
    policy_index: int
    fitness: np.ndarray
    eval_time_sec: float
    formulas: object
    representation: object


def _is_dominated(point: np.ndarray, others: np.ndarray) -> bool:
    if others.size == 0:
        return False
    ge = np.all(others >= point, axis=1)
    gt = np.any(others > point, axis=1)
    return bool(np.any(ge & gt))


def _pareto_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return np.empty((0, 3), dtype=float)
    mask = np.ones(points.shape[0], dtype=bool)
    for idx, point in enumerate(points):
        others = np.delete(points, idx, axis=0)
        mask[idx] = not _is_dominated(point, others)
    return points[mask]


def _load_policies(results_root: str, algorithm: str, source_seed: int, max_policies: int) -> List[dict]:
    result_path = os.path.join(results_root, algorithm, f"seed_{int(source_seed)}.json")
    if not os.path.exists(result_path):
        print(f"[Skip] missing result: {result_path}")
        return []
    _, policies = _load_serialized_policies(result_path)
    if max_policies > 0:
        policies = policies[:max_policies]
    return list(policies)


def _reset_env_seed(evaluator, test_seed: int, fixed_drivers: bool) -> None:
    trainer = getattr(evaluator, "trainer", None)
    env = getattr(trainer, "env", None)
    if env is None:
        return

    # RideHailingEnv.reset() uses 42 + reset_counter as the demand seed.
    # Resetting the counter before each policy keeps the test demand path identical.
    env.fixed_sim = False
    env.fixed_drivers = bool(fixed_drivers)
    env.reset_counter = int(test_seed) - 42 - 1


def _evaluate_group(
    *,
    results_root: str,
    algorithm: str,
    source_seed: int,
    test_seed: int,
    simulator_path: str,
    eval_episodes: int,
    ref_state_size: int,
    max_policies: int,
    fixed_drivers: bool,
) -> List[EvaluatedPolicy]:
    serialized = _load_policies(results_root, algorithm, source_seed, max_policies)
    if not serialized:
        return []

    evaluator = build_experiment_evaluator(
        simulator_path=simulator_path,
        eval_episodes=eval_episodes,
        use_transfer=False,
        ref_state_size=ref_state_size,
        seed=int(test_seed),
    )
    out: List[EvaluatedPolicy] = []
    for idx, item in enumerate(serialized):
        policy = deserialize_policy(item)
        _reset_env_seed(evaluator, test_seed=test_seed, fixed_drivers=fixed_drivers)
        # Keep the lower-level learner's stochastic path aligned across algorithms.
        set_global_seed(int(test_seed))
        start = time.perf_counter()
        fitness = evaluator.evaluate(
            policy,
            force_seed=int(test_seed),
            transfer_override=False,
            record_snapshot=False,
        )
        elapsed = time.perf_counter() - start
        out.append(
            EvaluatedPolicy(
                algorithm=algorithm,
                source_seed=int(source_seed),
                test_seed=int(test_seed),
                policy_index=idx,
                fitness=np.asarray(fitness, dtype=float),
                eval_time_sec=float(elapsed),
                formulas=item.get("formulas"),
                representation=item.get("representation"),
            )
        )
        print(
            f"[Eval] algo={algorithm} source_seed={source_seed} test_seed={test_seed} "
            f"policy={idx + 1}/{len(serialized)} fitness={np.round(fitness, 4).tolist()}"
        )
    return out


def _write_policy_points(records: Sequence[EvaluatedPolicy], output_root: str) -> pd.DataFrame:
    rows = []
    for rec in records:
        rows.append(
            {
                "algorithm": rec.algorithm,
                "source_seed": rec.source_seed,
                "test_seed": rec.test_seed,
                "policy_index": rec.policy_index,
                "profit": float(rec.fitness[0]),
                "efficiency": float(rec.fitness[1]),
                "fairness": float(rec.fitness[2]),
                "eval_time_sec": float(rec.eval_time_sec),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_root, "test_policy_points.csv"), index=False)
    return df


def _summarize(records: Sequence[EvaluatedPolicy], output_root: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not records:
        empty = pd.DataFrame()
        empty.to_csv(os.path.join(output_root, "test_metrics_by_seed.csv"), index=False)
        empty.to_csv(os.path.join(output_root, "test_comparison_summary.csv"), index=False)
        return empty, empty

    points_by_test_seed: Dict[int, np.ndarray] = {}
    for test_seed in sorted({rec.test_seed for rec in records}):
        points_by_test_seed[test_seed] = np.asarray(
            [rec.fitness for rec in records if rec.test_seed == test_seed],
            dtype=float,
        )

    metric_rows = []
    for key in sorted({(rec.algorithm, rec.source_seed, rec.test_seed) for rec in records}):
        algorithm, source_seed, test_seed = key
        group = [rec for rec in records if (rec.algorithm, rec.source_seed, rec.test_seed) == key]
        fits = np.asarray([rec.fitness for rec in group], dtype=float)
        pf = _pareto_points(fits)
        metric_rows.append(
            {
                "algorithm": algorithm,
                "source_seed": int(source_seed),
                "test_seed": int(test_seed),
                "num_tested_policies": int(len(group)),
                "hypervolume": compute_hv_from_fitness(
                    pf,
                    bounds_source=points_by_test_seed[int(test_seed)],
                    seed=int(test_seed),
                ),
                "pareto_size": int(len(pf)),
                "best_profit": float(np.max(fits[:, 0])),
                "best_efficiency": float(np.max(fits[:, 1])),
                "best_fairness": float(np.max(fits[:, 2])),
                "mean_eval_time_sec": float(np.mean([rec.eval_time_sec for rec in group])),
                "cum_eval_time_sec": float(np.sum([rec.eval_time_sec for rec in group])),
            }
        )

    by_seed = pd.DataFrame(metric_rows).sort_values(["algorithm", "source_seed", "test_seed"])
    by_seed.to_csv(os.path.join(output_root, "test_metrics_by_seed.csv"), index=False)

    summary_rows = []
    metrics = [
        "hypervolume",
        "pareto_size",
        "best_profit",
        "best_efficiency",
        "best_fairness",
        "mean_eval_time_sec",
        "cum_eval_time_sec",
    ]
    for algorithm, group in by_seed.groupby("algorithm", sort=True):
        row = {"algorithm": algorithm, "num_groups": int(len(group))}
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).sort_values("algorithm")
    summary.to_csv(os.path.join(output_root, "test_comparison_summary.csv"), index=False)
    return by_seed, summary


def _write_policy_artifacts(records: Sequence[EvaluatedPolicy], output_root: str) -> None:
    grouped: Dict[Tuple[str, int, int], List[EvaluatedPolicy]] = {}
    for rec in records:
        grouped.setdefault((rec.algorithm, rec.source_seed, rec.test_seed), []).append(rec)

    for (algorithm, source_seed, test_seed), group in grouped.items():
        path = os.path.join(output_root, algorithm, f"source_{source_seed}_test_{test_seed}.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "algorithm": algorithm,
            "source_seed": int(source_seed),
            "test_seed": int(test_seed),
            "policies": [
                {
                    "policy_index": int(rec.policy_index),
                    "fitness": np.asarray(rec.fitness, dtype=float).round(6).tolist(),
                    "eval_time_sec": float(rec.eval_time_sec),
                    "formulas": rec.formulas,
                    "representation": rec.representation,
                }
                for rec in group
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def _load_existing_records(output_root: str, algorithms: Sequence[str]) -> List[EvaluatedPolicy]:
    records: List[EvaluatedPolicy] = []
    for algorithm in algorithms:
        algo_dir = os.path.join(output_root, algorithm)
        if not os.path.isdir(algo_dir):
            continue
        for name in os.listdir(algo_dir):
            if not (name.startswith("source_") and name.endswith(".json")):
                continue
            path = os.path.join(algo_dir, name)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                source_seed = int(payload["source_seed"])
                test_seed = int(payload["test_seed"])
                for item in payload.get("policies", []):
                    records.append(
                        EvaluatedPolicy(
                            algorithm=str(payload["algorithm"]),
                            source_seed=source_seed,
                            test_seed=test_seed,
                            policy_index=int(item["policy_index"]),
                            fitness=np.asarray(item["fitness"], dtype=float),
                            eval_time_sec=float(item.get("eval_time_sec", 0.0)),
                            formulas=item.get("formulas"),
                            representation=item.get("representation"),
                        )
                    )
            except Exception as exc:
                print(f"[Warn] failed to load existing test artifact {path}: {exc}")
    return records


def _group_artifact_exists(output_root: str, algorithm: str, source_seed: int, test_seed: int) -> bool:
    path = os.path.join(output_root, algorithm, f"source_{int(source_seed)}_test_{int(test_seed)}.json")
    return os.path.exists(path)


def run(args: argparse.Namespace) -> None:
    os.makedirs(args.output_root, exist_ok=True)
    with open(os.path.join(args.output_root, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    tasks: List[Tuple[str, int, int]] = []
    for algorithm in args.algorithms:
        for source_seed in args.source_seeds:
            for test_seed in args.test_seeds:
                if args.skip_existing and _group_artifact_exists(args.output_root, algorithm, source_seed, test_seed):
                    print(f"[Skip] existing test artifact: algo={algorithm} source_seed={source_seed} test_seed={test_seed}")
                    continue
                tasks.append((algorithm, int(source_seed), int(test_seed)))

    records: List[EvaluatedPolicy] = []
    if args.skip_existing:
        records.extend(_load_existing_records(args.output_root, args.algorithms))

    if args.max_workers <= 1:
        for algorithm, source_seed, test_seed in tasks:
            group_records = _evaluate_group(
                results_root=args.results_root,
                algorithm=algorithm,
                source_seed=source_seed,
                test_seed=test_seed,
                simulator_path=args.simulator_path,
                eval_episodes=int(args.eval_episodes),
                ref_state_size=int(args.ref_state_size),
                max_policies=int(args.max_policies),
                fixed_drivers=bool(args.fixed_drivers),
            )
            records.extend(group_records)
            _write_policy_artifacts(group_records, args.output_root)
    else:
        with ProcessPoolExecutor(max_workers=max(1, int(args.max_workers))) as executor:
            future_map = {
                executor.submit(
                    _evaluate_group,
                    results_root=args.results_root,
                    algorithm=algorithm,
                    source_seed=source_seed,
                    test_seed=test_seed,
                    simulator_path=args.simulator_path,
                    eval_episodes=int(args.eval_episodes),
                    ref_state_size=int(args.ref_state_size),
                    max_policies=int(args.max_policies),
                    fixed_drivers=bool(args.fixed_drivers),
                ): (algorithm, source_seed, test_seed)
                for algorithm, source_seed, test_seed in tasks
            }
            for future in as_completed(future_map):
                algorithm, source_seed, test_seed = future_map[future]
                group_records = future.result()
                records.extend(group_records)
                _write_policy_artifacts(group_records, args.output_root)
                print(f"[Done] algo={algorithm} source_seed={source_seed} test_seed={test_seed} policies={len(group_records)}")

    _write_policy_artifacts(records, args.output_root)
    _write_policy_points(records, args.output_root)
    _, summary = _summarize(records, args.output_root)

    print("\n=== Held-out seed comparison summary ===")
    if summary.empty:
        print("No test records were produced.")
    else:
        print(summary.to_string(index=False))
    print(f"\nSaved outputs to: {args.output_root}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reevaluate saved upper-level Pareto policies on a common set of new demand seeds. "
            "This script compares trained algorithms without rerunning upper-level search."
        )
    )
    parser.add_argument("--results_root", default="upper_exp_results_compare")
    parser.add_argument(
        "--simulator_path",
        default="generator/simulator_driver_nums=400_hex_scaling=0.017031373249357308_weekday.pkl",
    )
    parser.add_argument("--output_root", default="upper_exp_results_compare_test_seeds")
    parser.add_argument("--algorithms", nargs="+", default=list(DEFAULT_ALGORITHMS))
    parser.add_argument("--source_seeds", nargs="+", type=int, default=list(DEFAULT_SOURCE_SEEDS))
    parser.add_argument("--test_seeds", nargs="+", type=int, default=list(DEFAULT_TEST_SEEDS))
    parser.add_argument("--eval_episodes", type=int, default=1)
    parser.add_argument("--ref_state_size", type=int, default=50)
    parser.add_argument("--max_workers", type=int, default=1)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument(
        "--max_policies",
        type=int,
        default=0,
        help="Maximum number of saved Pareto policies evaluated per source run; 0 means all.",
    )
    parser.add_argument(
        "--randomize_drivers",
        dest="fixed_drivers",
        action="store_false",
        help="Also resample initial driver locations by test seed. By default, only demand is resampled.",
    )
    parser.set_defaults(fixed_drivers=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
