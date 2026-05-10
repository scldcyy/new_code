from __future__ import annotations

import copy
import json
import os
import random
import time
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, ttest_rel, wilcoxon
from statsmodels.stats.multitest import multipletests
from ride_hailing.algorithms.upper.tl_samogp import DummyTrainer, ReferenceStateSampler, hypervolume_mc, pareto_front


def set_global_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _phenotype_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0:
        return float('inf')
    return float(np.linalg.norm(a - b) / np.sqrt(a.size))


def _normalize_objectives(fits: np.ndarray, bounds_source: Optional[np.ndarray] = None) -> np.ndarray:
    fits = np.asarray(fits, dtype=float)
    if fits.size == 0:
        return fits
    source = fits if bounds_source is None else np.asarray(bounds_source, dtype=float)
    lo = np.min(source, axis=0)
    hi = np.max(source, axis=0)
    span = np.where(np.abs(hi - lo) < 1e-9, 1.0, hi - lo)
    return np.clip((fits - lo) / span, 0.0, 1.0)


def _read_expected_seeds(results_root: str) -> Optional[set[int]]:
    config_path = os.path.join(results_root, 'run_config.json')
    if not os.path.exists(config_path):
        return None
    with open(config_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    seeds = data.get('seeds')
    if not seeds:
        return None
    return {int(seed) for seed in seeds}


@dataclass
class SnapshotRecord:
    phenotype: np.ndarray
    snapshot: Dict[str, Any]
    fitness: np.ndarray
    descriptor: Dict[str, Any]
    transfer_trials: int = 0
    transfer_reliability: float = 1.0
    last_gate_score: float = 0.0


class SnapshotMemory:
    def __init__(self, max_size: int = 128):
        self.max_size = max_size
        self.records: List[SnapshotRecord] = []

    def add(self, record: SnapshotRecord) -> None:
        self.records.append(record)
        if len(self.records) > self.max_size:
            self.records = self.records[-self.max_size:]

    def nearest_with_distance(self, phenotype: np.ndarray) -> Tuple[Optional[SnapshotRecord], float]:
        if not self.records:
            return None, float('inf')
        target = np.asarray(phenotype, dtype=float)
        best = min(self.records, key=lambda r: _phenotype_distance(r.phenotype, target))
        return best, _phenotype_distance(best.phenotype, target)


class FunctionalPhenotypeExtractor:
    def __init__(self, reference_states: Sequence[Dict[str, float]]):
        self.reference_states = list(reference_states)

    def extract(self, individual: Any) -> np.ndarray:
        policy = individual.platform_params() if hasattr(individual, 'platform_params') else individual.to_platform_params()
        vals: List[float] = []
        for s in self.reference_states:
            no = np.asarray([s['no']], dtype=float)
            nd = np.asarray([s['nd']], dtype=float)
            sd = np.asarray([s['sd']], dtype=float)
            t = float(s['t'])
            surge = np.asarray(policy['surge'](t, no, nd, sd), dtype=float)
            subsidy = np.asarray(policy['subsidy'](t, no, nd, sd), dtype=float)
            vals.extend([float(np.ravel(surge)[0]), float(np.ravel(subsidy)[0])])
        return np.asarray(vals, dtype=float)


class ExperimentEvaluator:
    def __init__(
        self,
        trainer: Any,
        phenotype_extractor: FunctionalPhenotypeExtractor,
        use_transfer: bool = True,
        eval_episodes: int = 3,
        memory_size: int = 128,
        similarity_threshold: float = 1.0,
        adaptive_gate: bool = True,
        gate_threshold: float = 0.55,
        quality_weight: float = 0.25,
        min_transfer_blend: float = 0.35,
        reliability_decay: float = 0.8,
    ):
        self.trainer = trainer
        self.phenotype_extractor = phenotype_extractor
        self.use_transfer = use_transfer
        self.eval_episodes = eval_episodes
        self.memory = SnapshotMemory(max_size=memory_size)
        self.similarity_threshold = similarity_threshold
        self.adaptive_gate = adaptive_gate
        self.gate_threshold = gate_threshold
        self.quality_weight = float(np.clip(quality_weight, 0.0, 1.0))
        self.min_transfer_blend = float(np.clip(min_transfer_blend, 0.0, 1.0))
        self.reliability_decay = float(np.clip(reliability_decay, 0.0, 0.999))
        self.eval_times: List[float] = []
        self.eval_fitnesses: List[np.ndarray] = []
        if hasattr(self.trainer, 'save'):
            self.trainer.save = lambda *args, **kwargs: None

    def _snapshot(self) -> Optional[Dict[str, Any]]:
        if hasattr(self.trainer, 'get_policy_snapshot'):
            return self.trainer.get_policy_snapshot()
        if hasattr(self.trainer, 'agent'):
            snap = {
                'policy': copy.deepcopy(self.trainer.agent.policy.state_dict()),
                'policy_old': copy.deepcopy(self.trainer.agent.policy_old.state_dict()),
            }
            if hasattr(self.trainer.agent, 'optimizer'):
                snap['optimizer'] = copy.deepcopy(self.trainer.agent.optimizer.state_dict())
            return snap
        return None

    @staticmethod
    def _blend_state_dicts(base_state: Dict[str, Any], transfer_state: Dict[str, Any], blend: float) -> Dict[str, Any]:
        blend = float(np.clip(blend, 0.0, 1.0))
        if blend <= 0.0:
            return copy.deepcopy(base_state)
        if blend >= 1.0:
            return copy.deepcopy(transfer_state)
        blended: Dict[str, Any] = {}
        for key, base_val in base_state.items():
            transfer_val = transfer_state.get(key, base_val)
            if hasattr(base_val, 'detach') and hasattr(transfer_val, 'detach'):
                if np.issubdtype(base_val.detach().cpu().numpy().dtype, np.floating):
                    blended[key] = base_val * (1.0 - blend) + transfer_val * blend
                else:
                    blended[key] = transfer_val.clone() if blend >= 0.5 else base_val.clone()
                continue
            if isinstance(base_val, np.ndarray) and isinstance(transfer_val, np.ndarray):
                if np.issubdtype(base_val.dtype, np.floating):
                    blended[key] = base_val * (1.0 - blend) + transfer_val * blend
                else:
                    blended[key] = transfer_val.copy() if blend >= 0.5 else base_val.copy()
                continue
            blended[key] = copy.deepcopy(transfer_val if blend >= 0.5 else base_val)
        return blended

    def _all_reference_fitness(self, extra: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
        fits = [rec.fitness for rec in self.memory.records] + list(self.eval_fitnesses)
        if extra:
            fits.extend([np.asarray(item, dtype=float) for item in extra])
        if not fits:
            return np.empty((0, 0), dtype=float)
        return np.asarray(fits, dtype=float)

    def _fitness_quality(self, fitness: np.ndarray, extra: Optional[Sequence[np.ndarray]] = None) -> float:
        refs = self._all_reference_fitness(extra=extra)
        if refs.size == 0:
            return 0.5
        score = _normalize_objectives(np.asarray([fitness], dtype=float), bounds_source=refs)[0]
        return float(np.mean(score))

    def _objective_compatibility(self, src_fitness: np.ndarray, dst_fitness: np.ndarray) -> float:
        refs = self._all_reference_fitness(extra=[src_fitness, dst_fitness])
        norm_pair = _normalize_objectives(np.asarray([src_fitness, dst_fitness], dtype=float), bounds_source=refs)
        dist = float(np.linalg.norm(norm_pair[0] - norm_pair[1]) / np.sqrt(norm_pair.shape[1]))
        return float(np.exp(-dist))

    def _transfer_decision(self, phenotype: np.ndarray) -> Dict[str, Any]:
        meta = {
            'record': None,
            'snapshot': None,
            'distance': float('inf'),
            'distance_score': 0.0,
            'source_quality': 0.0,
            'source_reliability': 0.0,
            'gate_score': 0.0,
            'transfer_blend': 0.0,
            'use_transfer': False,
        }
        if not self.use_transfer:
            return meta

        record, distance = self.memory.nearest_with_distance(phenotype)
        meta['record'] = record
        meta['distance'] = float(distance)
        if record is None:
            return meta

        if not self.adaptive_gate:
            use_transfer = distance <= self.similarity_threshold
            meta['distance_score'] = float(use_transfer)
            meta['source_quality'] = self._fitness_quality(record.fitness)
            meta['source_reliability'] = float(record.transfer_reliability)
            meta['gate_score'] = float(use_transfer)
            meta['transfer_blend'] = 1.0 if use_transfer else 0.0
            meta['snapshot'] = record.snapshot if use_transfer else None
            meta['use_transfer'] = bool(use_transfer)
            return meta

        scale = max(self.similarity_threshold, 1e-6)
        distance_score = float(np.exp(-((distance / scale) ** 2)))
        source_quality = self._fitness_quality(record.fitness)
        source_reliability = float(np.clip(record.transfer_reliability, 0.0, 1.0))
        support_score = (1.0 - self.quality_weight) * source_reliability + self.quality_weight * source_quality
        gate_score = distance_score * support_score
        use_transfer = gate_score >= self.gate_threshold
        transfer_blend = 0.0
        if use_transfer:
            transfer_blend = self.min_transfer_blend + (1.0 - self.min_transfer_blend) * gate_score

        record.last_gate_score = float(gate_score)
        meta.update({
            'snapshot': record.snapshot if use_transfer else None,
            'distance_score': distance_score,
            'source_quality': source_quality,
            'source_reliability': source_reliability,
            'gate_score': float(gate_score),
            'transfer_blend': float(np.clip(transfer_blend, 0.0, 1.0)),
            'use_transfer': bool(use_transfer),
        })
        return meta

    def _prepare(self, snapshot: Optional[Dict[str, Any]], transfer_blend: float = 1.0) -> None:
        if hasattr(self.trainer, 'prepare_for_new_policy'):
            self.trainer.prepare_for_new_policy(snapshot, transfer_blend=transfer_blend)
            return
        if hasattr(self.trainer, 'reset_to_base_weights'):
            self.trainer.reset_to_base_weights()
        if snapshot is None or not hasattr(self.trainer, 'agent'):
            return
        if transfer_blend >= 0.999:
            self.trainer.agent.policy.load_state_dict(snapshot['policy'])
            self.trainer.agent.policy_old.load_state_dict(snapshot.get('policy_old', snapshot['policy']))
        else:
            base_policy = copy.deepcopy(self.trainer.agent.policy.state_dict())
            base_old = copy.deepcopy(self.trainer.agent.policy_old.state_dict())
            self.trainer.agent.policy.load_state_dict(self._blend_state_dicts(base_policy, snapshot['policy'], transfer_blend))
            self.trainer.agent.policy_old.load_state_dict(
                self._blend_state_dicts(base_old, snapshot.get('policy_old', snapshot['policy']), transfer_blend)
            )
        if hasattr(self.trainer.agent, 'buffer'):
            self.trainer.agent.buffer.clear()
        if transfer_blend >= 0.999 and 'optimizer' in snapshot and hasattr(self.trainer.agent, 'optimizer'):
            self.trainer.agent.optimizer.load_state_dict(snapshot['optimizer'])

    def _update_transfer_feedback(self, decision: Dict[str, Any], fitness: np.ndarray) -> Optional[float]:
        record = decision.get('record')
        if record is None or not decision.get('use_transfer'):
            return None
        compatibility = self._objective_compatibility(record.fitness, fitness)
        record.transfer_trials += 1
        record.transfer_reliability = (
            self.reliability_decay * record.transfer_reliability
            + (1.0 - self.reliability_decay) * compatibility
        )
        return float(compatibility)

    def evaluate(
        self,
        individual: Any,
        *,
        force_seed: Optional[int] = None,
        transfer_override: Optional[bool] = None,
        record_snapshot: bool = True,
    ) -> np.ndarray:
        original_use_transfer = self.use_transfer
        try:
            if transfer_override is not None:
                self.use_transfer = bool(transfer_override)
            if force_seed is not None:
                set_global_seed(int(force_seed))
            phenotype = self.phenotype_extractor.extract(individual)
            decision = self._transfer_decision(phenotype)
            self._prepare(decision['snapshot'], transfer_blend=decision['transfer_blend'])
            start = time.perf_counter()
            platform_params = individual.platform_params() if hasattr(individual, 'platform_params') else individual.to_platform_params()
            fitness = np.asarray(
                self.trainer.train_and_evaluate(platform_params, num_episodes=self.eval_episodes, show_fig=False),
                dtype=float,
            )
            elapsed = time.perf_counter() - start
            compatibility = self._update_transfer_feedback(decision, fitness)
            self.eval_times.append(float(elapsed))
            self.eval_fitnesses.append(fitness.copy())
            individual.fitness = fitness.copy()
            individual.evaluated = True
            individual.metadata['phenotype'] = phenotype.copy()
            individual.metadata['eval_time_sec'] = float(elapsed)
            individual.metadata['warm_start_distance'] = float(decision['distance'])
            individual.metadata['warm_start_distance_score'] = float(decision['distance_score'])
            individual.metadata['warm_start_quality_score'] = float(decision['source_quality'])
            individual.metadata['warm_start_reliability'] = float(decision['source_reliability'])
            individual.metadata['warm_start_gate_score'] = float(decision['gate_score'])
            individual.metadata['warm_start_blend'] = float(decision['transfer_blend'])
            individual.metadata['warm_start_used'] = bool(decision['use_transfer'])
            individual.metadata['warm_start_compatibility'] = None if compatibility is None else float(compatibility)
            if decision.get('record') is not None:
                individual.metadata['warm_start_source_descriptor'] = copy.deepcopy(decision['record'].descriptor)
                individual.metadata['warm_start_source_fitness'] = np.asarray(decision['record'].fitness, dtype=float).tolist()
            if self.use_transfer and record_snapshot:
                snap = self._snapshot()
                if snap is not None:
                    descriptor = individual.formulas() if hasattr(individual, 'formulas') else individual.formula()
                    self.memory.add(
                        SnapshotRecord(
                            phenotype=phenotype.copy(),
                            snapshot=snap,
                            fitness=fitness.copy(),
                            descriptor=copy.deepcopy(descriptor),
                        )
                    )
            return fitness
        finally:
            self.use_transfer = original_use_transfer


def build_experiment_evaluator(
    simulator_path: Optional[str] = None,
    eval_episodes: int = 1,
    use_transfer: bool = True,
    ref_state_size: int = 24,
    seed: int = 7,
    similarity_threshold: float = 1.0,
    adaptive_gate: bool = True,
    gate_threshold: float = 0.55,
    quality_weight: float = 0.25,
    min_transfer_blend: float = 0.35,
    reliability_decay: float = 0.8,
) -> ExperimentEvaluator:
    set_global_seed(seed)
    refs = ReferenceStateSampler(size=ref_state_size, seed=seed).sample()
    extractor = FunctionalPhenotypeExtractor(refs)
    if simulator_path:
        from ride_hailing.algorithms.lower.shared_ppo import Trainer
        trainer = Trainer(simulator_path=simulator_path, seed=seed, persist_artifacts=False)
    else:
        trainer = DummyTrainer()
    return ExperimentEvaluator(
        trainer=trainer,
        phenotype_extractor=extractor,
        use_transfer=use_transfer,
        eval_episodes=eval_episodes,
        similarity_threshold=similarity_threshold,
        adaptive_gate=adaptive_gate,
        gate_threshold=gate_threshold,
        quality_weight=quality_weight,
        min_transfer_blend=min_transfer_blend,
        reliability_decay=reliability_decay,
    )


def compute_hv_from_fitness(fits: np.ndarray, bounds_source: Optional[np.ndarray] = None, seed: int = 7) -> float:
    fits = np.asarray(fits, dtype=float)
    if fits.size == 0:
        return 0.0
    norm_fits = _normalize_objectives(fits, bounds_source=bounds_source)
    ref = np.zeros(norm_fits.shape[1], dtype=float)
    return float(hypervolume_mc(norm_fits, ref, num_samples=1024, rng=np.random.default_rng(seed)))


def archive_metrics(archive: Sequence[Any], eval_times: Optional[Sequence[float]] = None, seed: int = 7) -> Dict[str, float]:
    fits = np.asarray([np.asarray(ind.fitness, dtype=float) for ind in archive if getattr(ind, 'fitness', None) is not None], dtype=float)
    warm_start_used = np.asarray(
        [float(bool(getattr(ind, 'metadata', {}).get('warm_start_used', False))) for ind in archive if getattr(ind, 'fitness', None) is not None],
        dtype=float,
    )
    gate_scores = np.asarray(
        [float(getattr(ind, 'metadata', {}).get('warm_start_gate_score', 0.0) or 0.0) for ind in archive if getattr(ind, 'fitness', None) is not None],
        dtype=float,
    )
    blends = np.asarray(
        [float(getattr(ind, 'metadata', {}).get('warm_start_blend', 0.0) or 0.0) for ind in archive if getattr(ind, 'fitness', None) is not None],
        dtype=float,
    )
    compat_vals = np.asarray(
        [
            float(val) for ind in archive if getattr(ind, 'fitness', None) is not None
            for val in [getattr(ind, 'metadata', {}).get('warm_start_compatibility')]
            if val is not None
        ],
        dtype=float,
    )
    if fits.size == 0:
        return {
            'hypervolume': 0.0,
            'pareto_size': 0,
            'best_profit': 0.0,
            'best_efficiency': 0.0,
            'best_fairness': 0.0,
            'real_evals': 0,
            'mean_eval_time_sec': 0.0,
            'cum_eval_time_sec': 0.0,
            'warm_start_rate': 0.0,
            'mean_warm_start_gate_score': 0.0,
            'mean_warm_start_blend': 0.0,
            'mean_warm_start_compatibility': 0.0,
        }
    pf = pareto_front(archive)
    pf_points = np.asarray([np.asarray(ind.fitness, dtype=float) for ind in pf if getattr(ind, 'fitness', None) is not None], dtype=float)
    hv = compute_hv_from_fitness(pf_points, bounds_source=fits, seed=seed) if pf_points.size else 0.0
    eval_times = list(eval_times or [])
    return {
        'hypervolume': float(hv),
        'pareto_size': int(len(pf_points)),
        'best_profit': float(np.max(fits[:, 0])),
        'best_efficiency': float(np.max(fits[:, 1])),
        'best_fairness': float(np.max(fits[:, 2])),
        'real_evals': int(len(fits)),
        'mean_eval_time_sec': float(np.mean(eval_times)) if eval_times else 0.0,
        'cum_eval_time_sec': float(np.sum(eval_times)) if eval_times else 0.0,
        'warm_start_rate': float(np.mean(warm_start_used)) if warm_start_used.size else 0.0,
        'mean_warm_start_gate_score': float(np.mean(gate_scores)) if gate_scores.size else 0.0,
        'mean_warm_start_blend': float(np.mean(blends)) if blends.size else 0.0,
        'mean_warm_start_compatibility': float(np.mean(compat_vals)) if compat_vals.size else 0.0,
    }


class RunningScalarizer:
    def __init__(self, weights: Sequence[float] = (1.0, 1.0, 1.0)):
        self.weights = np.asarray(weights, dtype=float)
        self.min_v: Optional[np.ndarray] = None
        self.max_v: Optional[np.ndarray] = None

    def update(self, fits: np.ndarray) -> None:
        fits = np.asarray(fits, dtype=float)
        cur_min = np.min(fits, axis=0)
        cur_max = np.max(fits, axis=0)
        self.min_v = cur_min if self.min_v is None else np.minimum(self.min_v, cur_min)
        self.max_v = cur_max if self.max_v is None else np.maximum(self.max_v, cur_max)

    def score(self, fits: np.ndarray) -> np.ndarray:
        fits = np.asarray(fits, dtype=float)
        self.update(fits)
        den = np.maximum(self.max_v - self.min_v, 1e-6)
        norm = (fits - self.min_v) / den
        return norm @ (self.weights / np.sum(self.weights))


def save_run_json(result: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def _interp_curve(x: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.full_like(grid, np.nan, dtype=float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    x, uniq_idx = np.unique(x, return_index=True)
    y = y[uniq_idx]
    if len(x) == 1:
        return np.full_like(grid, y[0], dtype=float)
    return np.interp(grid, x, y)


def _resolve_artifact_path(result_path: str, maybe_relative_path: Optional[str]) -> Optional[str]:
    if not maybe_relative_path:
        return None
    if os.path.isabs(maybe_relative_path):
        return maybe_relative_path
    return os.path.normpath(os.path.join(os.path.dirname(result_path), maybe_relative_path))


def _load_eval_trace_curve(result_path: str) -> pd.DataFrame:
    try:
        with open(result_path, 'r', encoding='utf-8') as f:
            result = json.load(f)
    except Exception:
        return pd.DataFrame()

    trace_path = _resolve_artifact_path(result_path, result.get('artifacts', {}).get('evaluation_trace'))
    if not trace_path:
        seed = result.get('seed')
        if seed is not None:
            candidate = os.path.join(os.path.dirname(result_path), 'artifacts', f'seed_{int(seed)}_evaluations.json')
            trace_path = candidate if os.path.exists(candidate) else None
    if not trace_path or not os.path.exists(trace_path):
        return pd.DataFrame()

    try:
        with open(trace_path, 'r', encoding='utf-8') as f:
            trace = json.load(f)
    except Exception:
        return pd.DataFrame()

    evaluations = trace.get('evaluations', [])
    if not evaluations:
        return pd.DataFrame()

    rows = []
    best_profit = -float('inf')
    best_efficiency = -float('inf')
    best_fairness = -float('inf')
    for idx, item in enumerate(evaluations, start=1):
        fitness = item.get('fitness')
        if fitness is None:
            continue
        fit = np.asarray(fitness, dtype=float)
        best_profit = max(best_profit, float(fit[0]))
        best_efficiency = max(best_efficiency, float(fit[1]))
        best_fairness = max(best_fairness, float(fit[2]))
        real_evals = int(item.get('eval_index', idx))
        rows.append(
            {
                'real_evals': real_evals,
                'best_profit': best_profit,
                'best_efficiency': best_efficiency,
                'best_fairness': best_fairness,
            }
        )
    return pd.DataFrame(rows)


def _load_all_results(results_root: str, algorithm_names: Sequence[str]) -> Tuple[List[Dict[str, Any]], Dict[str, List[pd.DataFrame]], Dict[str, List[List[float]]], Dict[str, List[str]]]:
    records: List[Dict[str, Any]] = []
    histories: Dict[str, List[pd.DataFrame]] = {}
    pareto_points: Dict[str, List[List[float]]] = {}
    result_files: Dict[str, List[str]] = {}
    expected_seeds = _read_expected_seeds(results_root)
    for algo in algorithm_names:
        algo_dir = os.path.join(results_root, algo)
        if not os.path.isdir(algo_dir):
            continue
        histories[algo] = []
        pareto_points[algo] = []
        result_files[algo] = []
        json_files = sorted([os.path.join(algo_dir, x) for x in os.listdir(algo_dir) if x.endswith('.json')])
        for fp in json_files:
            with open(fp, 'r', encoding='utf-8') as f:
                data = json.load(f)
            seed = int(data.get('seed', -1))
            if expected_seeds is not None and seed not in expected_seeds:
                continue
            summary = copy.deepcopy(data.get('summary', {}))
            summary['algorithm'] = algo
            summary['seed'] = seed
            records.append(summary)
            histories[algo].append(pd.DataFrame(data.get('history', [])))
            result_files[algo].append(fp)
            for item in data.get('pareto', []):
                if item.get('fitness') is not None:
                    pareto_points[algo].append(item['fitness'])
    return records, histories, pareto_points, result_files


def _paired_cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if len(diff) <= 1:
        return 0.0
    std = float(np.std(diff, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.mean(diff) / std)


def compute_statistical_tests(results_root: str, algorithm_names: Sequence[str], metrics: Sequence[str]) -> Dict[str, pd.DataFrame]:
    records, _, _, _ = _load_all_results(results_root, algorithm_names)
    final_df = pd.DataFrame(records)
    if final_df.empty:
        return {'pairwise': pd.DataFrame(), 'friedman': pd.DataFrame()}

    pair_rows = []
    friedman_rows = []
    for metric in metrics:
        pivot = final_df.pivot_table(index='seed', columns='algorithm', values=metric, aggfunc='mean')
        pivot = pivot[[c for c in algorithm_names if c in pivot.columns]].dropna(axis=0, how='any')
        if pivot.shape[0] >= 2 and pivot.shape[1] >= 3:
            stat, p = friedmanchisquare(*[pivot[c].to_numpy(dtype=float) for c in pivot.columns])
            friedman_rows.append({'metric': metric, 'num_seeds': int(pivot.shape[0]), 'num_algorithms': int(pivot.shape[1]), 'friedman_stat': float(stat), 'friedman_pvalue': float(p)})
        for a, b in combinations([c for c in algorithm_names if c in pivot.columns], 2):
            xy = pivot[[a, b]].dropna()
            if len(xy) < 2:
                continue
            x = xy[a].to_numpy(dtype=float)
            y = xy[b].to_numpy(dtype=float)
            t_p = float(ttest_rel(x, y).pvalue) if len(x) >= 2 else 1.0
            try:
                if np.allclose(x, y):
                    w_p, w_stat = 1.0, 0.0
                else:
                    w = wilcoxon(x, y, zero_method='wilcox', alternative='two-sided')
                    w_p, w_stat = float(w.pvalue), float(w.statistic)
            except Exception:
                w_p, w_stat = 1.0, 0.0
            pair_rows.append({'metric': metric, 'algo_a': a, 'algo_b': b, 'num_seeds': int(len(xy)), 'mean_a': float(np.mean(x)), 'mean_b': float(np.mean(y)), 'mean_diff_a_minus_b': float(np.mean(x - y)), 'paired_t_pvalue': t_p, 'wilcoxon_stat': w_stat, 'wilcoxon_pvalue': w_p, 'cohen_d_paired': _paired_cohen_d(x, y)})

    pair_df = pd.DataFrame(pair_rows)
    if not pair_df.empty:
        pair_df['paired_t_pvalue_holm'] = np.nan
        pair_df['wilcoxon_pvalue_holm'] = np.nan
        for metric in pair_df['metric'].unique():
            mask = pair_df['metric'] == metric
            pair_df.loc[mask, 'paired_t_pvalue_holm'] = multipletests(pair_df.loc[mask, 'paired_t_pvalue'], method='holm')[1]
            pair_df.loc[mask, 'wilcoxon_pvalue_holm'] = multipletests(pair_df.loc[mask, 'wilcoxon_pvalue'], method='holm')[1]
        pair_df.to_csv(os.path.join(results_root, 'pairwise_significance_tests.csv'), index=False)

    friedman_df = pd.DataFrame(friedman_rows)
    if not friedman_df.empty:
        friedman_df.to_csv(os.path.join(results_root, 'friedman_tests.csv'), index=False)
    return {'pairwise': pair_df, 'friedman': friedman_df}


def aggregate_results(results_root: str, algorithm_names: Sequence[str]) -> pd.DataFrame:
    os.makedirs(results_root, exist_ok=True)
    records, histories, pareto_points, result_files = _load_all_results(results_root, algorithm_names)
    final_df = pd.DataFrame(records)
    if not final_df.empty:
        final_df.sort_values(['algorithm', 'seed']).to_csv(os.path.join(results_root, 'final_metrics_by_seed.csv'), index=False)

    rows = []
    curve_metrics = ['hypervolume', 'best_profit', 'best_efficiency', 'best_fairness', 'pareto_size']
    overlay_curves: Dict[str, Dict[str, np.ndarray]] = {}

    for algo in algorithm_names:
        algo_dir = os.path.join(results_root, algo)
        if not os.path.isdir(algo_dir):
            continue
        algo_final = final_df[final_df['algorithm'] == algo].copy() if not final_df.empty else pd.DataFrame()
        if algo_final.empty:
            continue
        row = {'algorithm': algo}
        for col in ['hypervolume', 'pareto_size', 'best_profit', 'best_efficiency', 'best_fairness', 'mean_eval_time_sec', 'cum_eval_time_sec', 'real_evals']:
            row[f'{col}_mean'] = float(algo_final[col].mean())
            row[f'{col}_std'] = float(algo_final[col].std(ddof=0))
        rows.append(row)

        valid_histories = []
        for hist, result_path in zip(histories.get(algo, []), result_files.get(algo, [])):
            if hist.empty:
                cur = pd.DataFrame()
            else:
                cur = hist.copy()
            if 'real_evals' not in cur.columns and 'raw_eval_count' in cur.columns:
                cur['real_evals'] = cur['raw_eval_count']
            trace_curve = _load_eval_trace_curve(result_path)
            if not trace_curve.empty:
                if cur.empty or 'real_evals' not in cur.columns:
                    cur = trace_curve.copy()
                else:
                    for metric in ['best_profit', 'best_efficiency', 'best_fairness']:
                        if metric not in cur.columns and metric in trace_curve.columns:
                            cur = cur.merge(trace_curve[['real_evals', metric]], on='real_evals', how='left')
            if 'real_evals' in cur.columns:
                valid_histories.append(cur.sort_values('real_evals').reset_index(drop=True))
        max_x = max([int(h['real_evals'].max()) for h in valid_histories], default=0)
        if max_x > 0:
            grid = np.arange(1, max_x + 1)
            for metric in curve_metrics:
                curves = []
                for h in valid_histories:
                    if metric in h.columns:
                        curves.append(_interp_curve(h['real_evals'].to_numpy(dtype=float), h[metric].to_numpy(dtype=float), grid))
                if not curves:
                    continue
                arr = np.asarray(curves, dtype=float)
                mean = np.nanmean(arr, axis=0)
                std = np.nanstd(arr, axis=0)
                overlay_curves.setdefault(metric, {})[algo] = np.column_stack([grid, mean, std])
                plt.figure(figsize=(7, 4))
                plt.plot(grid, mean, label=algo)
                plt.fill_between(grid, mean - std, mean + std, alpha=0.2)
                plt.xlabel('Real evaluations')
                plt.ylabel(metric)
                plt.title(f'{algo} - {metric}')
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(os.path.join(algo_dir, f'{metric}_curve.png'), dpi=160)
                plt.close()
                pd.DataFrame({'real_evals': grid, f'{metric}_mean': mean, f'{metric}_std': std}).to_csv(os.path.join(algo_dir, f'{metric}_curve.csv'), index=False)

        if pareto_points.get(algo):
            pts = np.asarray(pareto_points[algo], dtype=float)
            fig = plt.figure(figsize=(6, 5))
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=12, alpha=0.7)
            ax.set_xlabel('Profit')
            ax.set_ylabel('Efficiency')
            ax.set_zlabel('Fairness')
            ax.set_title(f'{algo} Pareto points')
            plt.tight_layout()
            plt.savefig(os.path.join(algo_dir, 'pareto_front_3d.png'), dpi=160)
            plt.close()

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values('hypervolume_mean', ascending=False)
    summary_df.to_csv(os.path.join(results_root, 'comparison_summary.csv'), index=False)

    if not summary_df.empty:
        for metric in ['hypervolume_mean', 'best_profit_mean', 'best_efficiency_mean', 'best_fairness_mean', 'cum_eval_time_sec_mean']:
            plt.figure(figsize=(7, 4))
            plt.bar(summary_df['algorithm'], summary_df[metric])
            plt.ylabel(metric)
            plt.title(f'Algorithm comparison - {metric}')
            plt.xticks(rotation=20)
            plt.tight_layout()
            plt.savefig(os.path.join(results_root, f'{metric}_bar.png'), dpi=160)
            plt.close()

    for metric, algo_map in overlay_curves.items():
        plt.figure(figsize=(7, 4))
        for algo, arr in algo_map.items():
            grid, mean, std = arr[:, 0], arr[:, 1], arr[:, 2]
            plt.plot(grid, mean, label=algo)
            plt.fill_between(grid, mean - std, mean + std, alpha=0.15)
        plt.xlabel('Real evaluations')
        plt.ylabel(metric)
        plt.title(f'Comparison curve - {metric}')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(results_root, f'comparison_{metric}_curve.png'), dpi=160)
        plt.close()

    compute_statistical_tests(results_root, algorithm_names, metrics=['hypervolume', 'best_profit', 'best_efficiency', 'best_fairness', 'cum_eval_time_sec'])
    return summary_df
