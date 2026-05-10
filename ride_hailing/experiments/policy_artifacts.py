from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ride_hailing.algorithms.upper.tl_samode import DEPolicyIndividual
from ride_hailing.algorithms.upper.tl_samogp import GPNode, PolicyIndividual, pareto_front
from ride_hailing.experiments.utils import (
    aggregate_results,
    archive_metrics,
    build_experiment_evaluator,
    save_run_json,
    set_global_seed,
)


def _serialize_fitness(fitness: Optional[np.ndarray]) -> Optional[List[float]]:
    if fitness is None:
        return None
    return np.asarray(fitness, dtype=float).round(6).tolist()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def serialize_gp_node(node: GPNode) -> Dict[str, Any]:
    value: Any = node.value
    if node.kind == 'const':
        value = float(value)
    return {
        'kind': node.kind,
        'value': value,
        'children': [serialize_gp_node(child) for child in node.children],
    }


def deserialize_gp_node(data: Dict[str, Any]) -> GPNode:
    return GPNode(
        kind=str(data['kind']),
        value=float(data['value']) if data['kind'] == 'const' else data['value'],
        children=[deserialize_gp_node(child) for child in data.get('children', [])],
    )


def serialize_policy(individual: Any, include_metadata: bool = False) -> Dict[str, Any]:
    if hasattr(individual, 'surge_tree') and hasattr(individual, 'subsidy_tree'):
        representation = {
            'type': 'gp_tree',
            'surge_tree': serialize_gp_node(individual.surge_tree),
            'subsidy_tree': serialize_gp_node(individual.subsidy_tree),
        }
    elif hasattr(individual, 'params'):
        representation = {
            'type': 'param_vector',
            'params': np.asarray(individual.params, dtype=float).round(10).tolist(),
        }
    else:
        raise TypeError(f'Unsupported policy type for serialization: {type(individual)!r}')

    payload = {
        'fitness': _serialize_fitness(getattr(individual, 'fitness', None)),
        'formulas': individual.formulas() if hasattr(individual, 'formulas') else individual.formula(),
        'representation': representation,
    }
    if include_metadata:
        payload['metadata'] = _json_safe(getattr(individual, 'metadata', {}))
        payload['evaluated'] = bool(getattr(individual, 'evaluated', False))
    return payload


def serialize_policies(policies: Sequence[Any], include_metadata: bool = False) -> List[Dict[str, Any]]:
    return [serialize_policy(ind, include_metadata=include_metadata) for ind in policies]


def deserialize_policy(item: Dict[str, Any]) -> Any:
    representation = item.get('representation') or {}
    rep_type = representation.get('type')
    if rep_type == 'gp_tree':
        individual = PolicyIndividual(
            surge_tree=deserialize_gp_node(representation['surge_tree']),
            subsidy_tree=deserialize_gp_node(representation['subsidy_tree']),
        )
    elif rep_type == 'param_vector':
        individual = DEPolicyIndividual(params=np.asarray(representation['params'], dtype=float))
    else:
        raise ValueError('Saved policy is missing a supported representation; please rerun training with the updated code.')

    if item.get('fitness') is not None:
        individual.fitness = np.asarray(item['fitness'], dtype=float)
    return individual


def save_policy_artifact(
    algorithm: str,
    seed: int,
    config: Dict[str, Any],
    serialized_policies: Sequence[Dict[str, Any]],
    path: str,
) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        'algorithm': algorithm,
        'seed': int(seed),
        'config': config,
        'policies': list(serialized_policies),
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def save_evaluation_trace_artifact(
    algorithm: str,
    seed: int,
    config: Dict[str, Any],
    evaluations: Sequence[Any],
    path: str,
) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        'algorithm': algorithm,
        'seed': int(seed),
        'config': config,
        'evaluations': [
            {
                'eval_index': idx + 1,
                **serialize_policy(ind, include_metadata=True),
            }
            for idx, ind in enumerate(evaluations)
        ],
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def save_upper_rl_checkpoint(policy: Any, optimizer: Any, algorithm: str, seed: int, config: Dict[str, Any], path: str) -> str:
    import torch

    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            'algorithm': algorithm,
            'seed': int(seed),
            'config': config,
            'policy_state_dict': policy.state_dict(),
            'optimizer_state_dict': None if optimizer is None else optimizer.state_dict(),
        },
        path,
    )
    return path


def _resolve_artifact_path(result_path: str, maybe_relative_path: Optional[str]) -> Optional[str]:
    if not maybe_relative_path:
        return None
    if os.path.isabs(maybe_relative_path):
        return maybe_relative_path
    return os.path.normpath(os.path.join(os.path.dirname(result_path), maybe_relative_path))


def _load_serialized_policies(result_path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with open(result_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    policies = list(data.get('pareto', []))
    if policies and all(item.get('representation') for item in policies):
        return data, policies

    artifact_path = _resolve_artifact_path(result_path, data.get('artifacts', {}).get('pareto_artifact'))
    if artifact_path and os.path.exists(artifact_path):
        with open(artifact_path, 'r', encoding='utf-8') as f:
            artifact = json.load(f)
        policies = list(artifact.get('policies', []))
        if policies and all(item.get('representation') for item in policies):
            return data, policies

    raise ValueError(f'No reconstructable saved Pareto policies found in {result_path}. Please rerun the training stage with the updated code.')


def evaluate_saved_pareto_on_testset(
    results_root: str,
    algorithm_names: Sequence[str],
    seeds: Sequence[int],
    test_simulator_path: str,
    test_eval_episodes: int,
    ref_state_size: int,
    test_root: Optional[str] = None,
    max_policies: int = 0,
) -> Any:
    test_root = test_root or os.path.join(results_root, 'test_eval')
    os.makedirs(test_root, exist_ok=True)
    with open(os.path.join(test_root, 'run_config.json'), 'w', encoding='utf-8') as f:
        json.dump(
            {
                'algorithms': list(algorithm_names),
                'seeds': [int(seed) for seed in seeds],
                'test_simulator_path': test_simulator_path,
                'test_eval_episodes': int(test_eval_episodes),
                'ref_state_size': int(ref_state_size),
                'test_max_policies': int(max_policies),
                'use_transfer': False,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    for algorithm in algorithm_names:
        os.makedirs(os.path.join(test_root, algorithm), exist_ok=True)
        for seed in seeds:
            result_path = os.path.join(results_root, algorithm, f'seed_{seed}.json')
            if not os.path.exists(result_path):
                continue

            train_result, serialized_policies = _load_serialized_policies(result_path)
            if max_policies > 0:
                serialized_policies = serialized_policies[:max_policies]
            policies = [deserialize_policy(item) for item in serialized_policies]

            set_global_seed(int(seed))
            evaluator = build_experiment_evaluator(
                simulator_path=test_simulator_path,
                eval_episodes=test_eval_episodes,
                use_transfer=False,
                ref_state_size=ref_state_size,
                seed=int(seed),
            )
            for idx, policy in enumerate(policies):
                set_global_seed(int(seed) * 1000 + idx)
                evaluator.evaluate(policy)

            test_pareto = pareto_front(policies)
            test_result = {
                'algorithm': algorithm,
                'seed': int(seed),
                'config': {
                    'train_result_path': result_path,
                    'test_simulator_path': test_simulator_path,
                    'test_eval_episodes': int(test_eval_episodes),
                    'ref_state_size': int(ref_state_size),
                    'use_transfer': False,
                    'test_max_policies': int(max_policies),
                    'source_train_config': train_result.get('config', {}),
                },
                'history': [],
                'summary': archive_metrics(policies, evaluator.eval_times, seed=int(seed)),
                'pareto': serialize_policies(test_pareto),
                'num_tested_policies': int(len(policies)),
            }
            save_run_json(test_result, os.path.join(test_root, algorithm, f'seed_{seed}.json'))

    return aggregate_results(test_root, algorithm_names)
