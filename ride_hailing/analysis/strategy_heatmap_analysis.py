from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import h3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from ride_hailing.config import CONFIG
from ride_hailing.algorithms.lower.shared_ppo import Trainer
from ride_hailing.experiments.policy_artifacts import deserialize_policy


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _policy_formulas(policy: Any) -> Dict[str, str]:
    if hasattr(policy, 'formulas'):
        return dict(policy.formulas())
    if hasattr(policy, 'formula'):
        return dict(policy.formula())
    raise TypeError(f'Policy does not expose formulas: {type(policy)!r}')


def _platform_params(policy: Any) -> Dict[str, Any]:
    if hasattr(policy, 'platform_params'):
        return policy.platform_params()
    if hasattr(policy, 'to_platform_params'):
        return policy.to_platform_params()
    raise TypeError(f'Policy does not expose platform parameters: {type(policy)!r}')


def _parse_policy_scope(scope: str, total: int) -> List[int]:
    scope = str(scope).strip().lower()
    if scope == 'all':
        return list(range(total))
    picked = []
    for part in scope.split(','):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0 or idx >= total:
            raise ValueError(f'Policy index out of range: {idx} (total={total})')
        picked.append(idx)
    if not picked:
        raise ValueError('No policy indices selected.')
    return sorted(set(picked))


def _load_artifact(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _format_step(step: int) -> str:
    return f'{int(step):03d}'


def _hex_vertices(hex_id: str) -> List[Tuple[float, float]]:
    boundary = h3.cell_to_boundary(hex_id)
    return [(float(lng), float(lat)) for lat, lng in boundary]


def _heatmap_collection(hex_ids: Sequence[str], values: Sequence[float], cmap: str, vmin: float, vmax: float) -> PolyCollection:
    polygons = [_hex_vertices(hex_id) for hex_id in hex_ids]
    collection = PolyCollection(
        polygons,
        array=np.asarray(values, dtype=float),
        cmap=cmap,
        edgecolors=(1.0, 1.0, 1.0, 0.18),
        linewidths=0.15,
    )
    collection.set_clim(vmin, vmax)
    return collection


def _style_axis(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_aspect('equal', adjustable='box')
    ax.set_axis_off()


def _plot_single_heatmap(
    hex_ids: Sequence[str],
    values: Sequence[float],
    output_path: str,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
    colorbar_label: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    collection = _heatmap_collection(hex_ids, values, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.add_collection(collection)
    ax.autoscale_view()
    _style_axis(ax, title)
    cbar = fig.colorbar(collection, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(colorbar_label)
    plt.savefig(output_path, dpi=220, bbox_inches='tight')
    plt.close(fig)


def _plot_morning_summary(
    hex_ids: Sequence[str],
    snapshot: Dict[str, Any],
    output_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    surge_collection = _heatmap_collection(
        hex_ids,
        snapshot['surge'],
        cmap='YlOrRd',
        vmin=CONFIG['MIN_SURGE'],
        vmax=CONFIG['MAX_SURGE'],
    )
    subsidy_collection = _heatmap_collection(
        hex_ids,
        snapshot['subsidy'],
        cmap='GnBu',
        vmin=CONFIG['MIN_SUBSIDY'],
        vmax=CONFIG['MAX_SUBSIDY'],
    )

    axes[0].add_collection(surge_collection)
    axes[0].autoscale_view()
    _style_axis(axes[0], f"Morning Peak Pricing Multiplier (t={snapshot['step']:03d}, {snapshot['clock_time']})")
    cbar_left = fig.colorbar(surge_collection, ax=axes[0], fraction=0.046, pad=0.02)
    cbar_left.set_label('Surge multiplier')

    axes[1].add_collection(subsidy_collection)
    axes[1].autoscale_view()
    _style_axis(axes[1], f"Morning Peak Guidance Subsidy (t={snapshot['step']:03d}, {snapshot['clock_time']})")
    cbar_right = fig.colorbar(subsidy_collection, ax=axes[1], fraction=0.046, pad=0.02)
    cbar_right.set_label('Guidance subsidy')

    plt.savefig(output_path, dpi=240, bbox_inches='tight')
    plt.close(fig)


def _snapshot_rows(
    policy_id: str,
    policy_seed: int,
    hex_ids: Sequence[str],
    latitudes: Sequence[float],
    longitudes: Sequence[float],
    snapshot: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for idx, hex_id in enumerate(hex_ids):
        rows.append({
            'policy_id': policy_id,
            'policy_seed': int(policy_seed),
            'step': int(snapshot['step']),
            'clock_time': snapshot['clock_time'],
            'time_norm': float(snapshot['time_norm']),
            'hex_id': hex_id,
            'lat': float(latitudes[idx]),
            'lng': float(longitudes[idx]),
            'surge': float(snapshot['surge'][idx]),
            'subsidy': float(snapshot['subsidy'][idx]),
            'order_count': float(snapshot['order_counts'][idx]),
            'idle_driver_count': float(snapshot['idle_driver_counts'][idx]),
            'sd_ratio': float(snapshot['sd_ratio'][idx]),
        })
    return rows


def _write_csv(path: str, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _relative_paths(root: str, paths: Iterable[str]) -> List[str]:
    return [os.path.relpath(path, root) for path in paths]


def _export_snapshot_bundle(
    policy_dir: str,
    policy_id: str,
    policy_seed: int,
    rollout: Dict[str, Any],
    snapshot: Dict[str, Any],
) -> Dict[str, str]:
    step_tag = _format_step(snapshot['step'])
    rows = _snapshot_rows(
        policy_id=policy_id,
        policy_seed=policy_seed,
        hex_ids=rollout['hex_ids'],
        latitudes=rollout['latitudes'],
        longitudes=rollout['longitudes'],
        snapshot=snapshot,
    )
    csv_path = os.path.join(policy_dir, f'coefficients_t_{step_tag}.csv')
    pricing_png = os.path.join(policy_dir, f'pricing_t_{step_tag}.png')
    subsidy_png = os.path.join(policy_dir, f'subsidy_t_{step_tag}.png')

    _write_csv(
        csv_path,
        rows,
        fieldnames=[
            'policy_id', 'policy_seed', 'step', 'clock_time', 'time_norm',
            'hex_id', 'lat', 'lng', 'surge', 'subsidy',
            'order_count', 'idle_driver_count', 'sd_ratio',
        ],
    )
    _plot_single_heatmap(
        rollout['hex_ids'],
        snapshot['surge'],
        pricing_png,
        title=f"Pricing Multiplier Heatmap (t={step_tag}, {snapshot['clock_time']})",
        cmap='YlOrRd',
        vmin=CONFIG['MIN_SURGE'],
        vmax=CONFIG['MAX_SURGE'],
        colorbar_label='Surge multiplier',
    )
    _plot_single_heatmap(
        rollout['hex_ids'],
        snapshot['subsidy'],
        subsidy_png,
        title=f"Guidance Subsidy Heatmap (t={step_tag}, {snapshot['clock_time']})",
        cmap='GnBu',
        vmin=CONFIG['MIN_SUBSIDY'],
        vmax=CONFIG['MAX_SUBSIDY'],
        colorbar_label='Guidance subsidy',
    )
    return {
        'csv': csv_path,
        'pricing_png': pricing_png,
        'subsidy_png': subsidy_png,
    }


def analyze_policy(
    artifact_path: str,
    output_root: str,
    simulator_path: str,
    artifact_seed: int,
    eval_episodes: int,
    capture_interval: int,
    morning_window: Tuple[int, int],
    policy_index: int,
    serialized_policy: Dict[str, Any],
) -> Dict[str, Any]:
    policy = deserialize_policy(serialized_policy)
    formulas = _policy_formulas(policy)
    saved_formulas = dict(serialized_policy.get('formulas') or {})
    if saved_formulas and saved_formulas != formulas:
        raise ValueError(f'Formula mismatch after deserialization for policy index {policy_index}.')

    policy_seed = int(artifact_seed) * 1000 + int(policy_index) + 1
    policy_id = f'policy_{policy_index:02d}'
    policy_dir = os.path.join(output_root, policy_id)
    _ensure_dir(policy_dir)

    trainer = Trainer(
        simulator_path=simulator_path,
        seed=policy_seed,
        persist_artifacts=False,
        log_path=None,
        checkpoint_path=None,
    )
    platform_params = _platform_params(policy)
    retrained_fitness = trainer.train_and_evaluate(
        platform_params,
        num_episodes=int(eval_episodes),
        show_fig=False,
    )
    rollout = trainer.rollout_policy(
        platform_params,
        capture_interval=int(capture_interval),
        deterministic=True,
        morning_window=morning_window,
    )

    snapshot_outputs: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    morning_snapshot: Optional[Dict[str, Any]] = None
    output_files: List[str] = []
    for snapshot in sorted(rollout['snapshots'], key=lambda item: int(item['step'])):
        exported = _export_snapshot_bundle(
            policy_dir=policy_dir,
            policy_id=policy_id,
            policy_seed=policy_seed,
            rollout=rollout,
            snapshot=snapshot,
        )
        snapshot_rows = _snapshot_rows(
            policy_id=policy_id,
            policy_seed=policy_seed,
            hex_ids=rollout['hex_ids'],
            latitudes=rollout['latitudes'],
            longitudes=rollout['longitudes'],
            snapshot=snapshot,
        )
        all_rows.extend(snapshot_rows)
        output_files.extend(exported.values())
        snapshot_outputs.append({
            'step': int(snapshot['step']),
            'clock_time': snapshot['clock_time'],
            'files': {key: os.path.relpath(path, policy_dir) for key, path in exported.items()},
        })
        if int(snapshot['step']) == int(rollout['morning_peak_step']):
            morning_snapshot = snapshot

    if morning_snapshot is None:
        raise RuntimeError(f'Morning peak snapshot {rollout["morning_peak_step"]} was not captured for {policy_id}.')

    timeline_csv = os.path.join(policy_dir, 'time_series_coefficients.csv')
    _write_csv(
        timeline_csv,
        all_rows,
        fieldnames=[
            'policy_id', 'policy_seed', 'step', 'clock_time', 'time_norm',
            'hex_id', 'lat', 'lng', 'surge', 'subsidy',
            'order_count', 'idle_driver_count', 'sd_ratio',
        ],
    )
    output_files.append(timeline_csv)

    morning_summary_png = os.path.join(
        policy_dir,
        f'morning_peak_summary_t_{_format_step(rollout["morning_peak_step"])}.png',
    )
    _plot_morning_summary(rollout['hex_ids'], morning_snapshot, morning_summary_png)
    output_files.append(morning_summary_png)

    saved_fitness = serialized_policy.get('fitness')
    manifest_json = os.path.join(policy_dir, 'manifest.json')
    manifest_csv = os.path.join(policy_dir, 'manifest.csv')
    manifest_output_files = list(output_files) + [manifest_json, manifest_csv]

    manifest_payload = {
        'artifact_path': artifact_path,
        'policy_id': policy_id,
        'policy_index': int(policy_index),
        'policy_seed': int(policy_seed),
        'artifact_seed': int(artifact_seed),
        'simulator_path': simulator_path,
        'eval_episodes': int(eval_episodes),
        'capture_interval': int(capture_interval),
        'morning_window': [int(morning_window[0]), int(morning_window[1])],
        'morning_peak_step': int(rollout['morning_peak_step']),
        'morning_peak_clock_time': morning_snapshot['clock_time'],
        'saved_fitness': saved_fitness,
        'retrained_fitness': np.asarray(retrained_fitness, dtype=float).round(6).tolist(),
        'rollout_metrics': {
            'profit': float(rollout['metrics']['profit']),
            'completion_rate': float(rollout['metrics']['completion_rate']),
            'avg_wait_time': float(rollout['metrics']['avg_wait_time']),
            'gini': float(rollout['metrics']['gini']),
        },
        'formulas': formulas,
        'output_files': _relative_paths(policy_dir, manifest_output_files),
        'snapshot_outputs': snapshot_outputs,
    }

    _write_json(manifest_json, manifest_payload)
    _write_csv(
        manifest_csv,
        [{
            'policy_id': policy_id,
            'policy_index': int(policy_index),
            'policy_seed': int(policy_seed),
            'simulator_path': simulator_path,
            'eval_episodes': int(eval_episodes),
            'capture_interval': int(capture_interval),
            'morning_peak_step': int(rollout['morning_peak_step']),
            'morning_peak_clock_time': morning_snapshot['clock_time'],
            'saved_fitness_0': '' if saved_fitness is None else saved_fitness[0],
            'saved_fitness_1': '' if saved_fitness is None else saved_fitness[1],
            'saved_fitness_2': '' if saved_fitness is None else saved_fitness[2],
            'retrained_fitness_0': float(retrained_fitness[0]),
            'retrained_fitness_1': float(retrained_fitness[1]),
            'retrained_fitness_2': float(retrained_fitness[2]),
            'rollout_profit': float(rollout['metrics']['profit']),
            'rollout_completion_rate': float(rollout['metrics']['completion_rate']),
            'rollout_avg_wait_time': float(rollout['metrics']['avg_wait_time']),
            'rollout_gini': float(rollout['metrics']['gini']),
            'surge_formula': formulas['surge'],
            'subsidy_formula': formulas['subsidy'],
        }],
        fieldnames=[
            'policy_id', 'policy_index', 'policy_seed', 'simulator_path',
            'eval_episodes', 'capture_interval', 'morning_peak_step',
            'morning_peak_clock_time',
            'saved_fitness_0', 'saved_fitness_1', 'saved_fitness_2',
            'retrained_fitness_0', 'retrained_fitness_1', 'retrained_fitness_2',
            'rollout_profit', 'rollout_completion_rate', 'rollout_avg_wait_time', 'rollout_gini',
            'surge_formula', 'subsidy_formula',
        ],
    )
    return {
        'policy_id': policy_id,
        'policy_index': int(policy_index),
        'policy_seed': int(policy_seed),
        'simulator_path': simulator_path,
        'morning_peak_step': int(rollout['morning_peak_step']),
        'morning_peak_clock_time': morning_snapshot['clock_time'],
        'saved_fitness': saved_fitness,
        'retrained_fitness': np.asarray(retrained_fitness, dtype=float).round(6).tolist(),
        'rollout_profit': float(rollout['metrics']['profit']),
        'rollout_completion_rate': float(rollout['metrics']['completion_rate']),
        'rollout_avg_wait_time': float(rollout['metrics']['avg_wait_time']),
        'rollout_gini': float(rollout['metrics']['gini']),
        'surge_formula': formulas['surge'],
        'subsidy_formula': formulas['subsidy'],
        'policy_dir': policy_dir,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Replay saved GP policies and export chapter-4 spatial heatmaps.')
    parser.add_argument('--artifact-path', type=str, default='upper_exp_results_compare/TL-SAMOGP/artifacts/seed_13_pareto.json')
    parser.add_argument('--simulator-path', type=str, default='generator/simulator_driver_nums=400_hex_scaling=0.017031373249357308_weekday.pkl')
    parser.add_argument('--policy-scope', type=str, default='all', help='Use "all" or a comma-separated 0-based index list, e.g. 0,1,3.')
    parser.add_argument('--capture-interval', type=int, default=10)
    parser.add_argument('--output-dir', type=str, default='upper_exp_results_compare/TL-SAMOGP/seed_13_heatmaps')
    parser.add_argument('--eval-episodes', type=int, default=None)
    parser.add_argument('--morning-window', type=int, nargs=2, default=(72, 120))
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    artifact = _load_artifact(args.artifact_path)
    serialized_policies = list(artifact.get('policies', []))
    if not serialized_policies:
        raise ValueError(f'No policies found in artifact: {args.artifact_path}')

    _ensure_dir(args.output_dir)
    artifact_seed = int(artifact.get('seed', 0))
    eval_episodes = int(args.eval_episodes or artifact.get('config', {}).get('eval_episodes', 1))
    selected_indices = _parse_policy_scope(args.policy_scope, len(serialized_policies))

    summary_rows: List[Dict[str, Any]] = []
    for policy_index in selected_indices:
        result = analyze_policy(
            artifact_path=args.artifact_path,
            output_root=args.output_dir,
            simulator_path=args.simulator_path,
            artifact_seed=artifact_seed,
            eval_episodes=eval_episodes,
            capture_interval=int(args.capture_interval),
            morning_window=(int(args.morning_window[0]), int(args.morning_window[1])),
            policy_index=policy_index,
            serialized_policy=serialized_policies[policy_index],
        )
        summary_rows.append(result)
        print(
            f"[Heatmap] {result['policy_id']} morning_peak_step={result['morning_peak_step']} "
            f"profit={result['rollout_profit']:.3f} completion={result['rollout_completion_rate']:.4f}"
        )

    summary_csv = os.path.join(args.output_dir, 'policy_manifest_summary.csv')
    _write_csv(
        summary_csv,
        summary_rows,
        fieldnames=[
            'policy_id', 'policy_index', 'policy_seed', 'simulator_path',
            'morning_peak_step', 'morning_peak_clock_time',
            'saved_fitness', 'retrained_fitness',
            'rollout_profit', 'rollout_completion_rate', 'rollout_avg_wait_time', 'rollout_gini',
            'surge_formula', 'subsidy_formula', 'policy_dir',
        ],
    )
    _write_json(
        os.path.join(args.output_dir, 'analysis_manifest.json'),
        {
            'artifact_path': args.artifact_path,
            'simulator_path': args.simulator_path,
            'artifact_seed': artifact_seed,
            'eval_episodes': int(eval_episodes),
            'capture_interval': int(args.capture_interval),
            'morning_window': [int(args.morning_window[0]), int(args.morning_window[1])],
            'selected_policy_indices': selected_indices,
            'policies': summary_rows,
            'summary_csv': os.path.relpath(summary_csv, args.output_dir),
        },
    )
    print(f'[Heatmap] summary saved to {summary_csv}')


if __name__ == '__main__':
    main()
