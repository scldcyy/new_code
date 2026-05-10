from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

from ride_hailing.algorithms.upper.tl_samogp import TLConfig, TLSAMOGP
from ride_hailing.algorithms.upper.tl_sampmogp import TLMPMOConfig, TLSAMPMOGP
from ride_hailing.algorithms.upper.tl_samode import TLDEConfig, TLSAMODE
from ride_hailing.algorithms.upper.upper_rl import UpperRLConfig, UpperLevelRL
from ride_hailing.experiments.policy_artifacts import (
    evaluate_saved_pareto_on_testset,
    save_evaluation_trace_artifact,
    save_policy_artifact,
    save_upper_rl_checkpoint,
    serialize_policies,
)
from ride_hailing.experiments.utils import (
    aggregate_results,
    archive_metrics,
    build_experiment_evaluator,
    save_run_json,
    set_global_seed,
)


def _artifact_paths(results_root: str, algorithm_name: str, seed: int) -> Dict[str, str]:
    return {
        'pareto_artifact_rel': os.path.join('artifacts', f'seed_{seed}_pareto.json'),
        'pareto_artifact_abs': os.path.join(results_root, algorithm_name, 'artifacts', f'seed_{seed}_pareto.json'),
        'eval_trace_rel': os.path.join('artifacts', f'seed_{seed}_evaluations.json'),
        'eval_trace_abs': os.path.join(results_root, algorithm_name, 'artifacts', f'seed_{seed}_evaluations.json'),
        'checkpoint_rel': os.path.join('checkpoints', f'seed_{seed}_upper_rl.pt'),
        'checkpoint_abs': os.path.join(results_root, algorithm_name, 'checkpoints', f'seed_{seed}_upper_rl.pt'),
    }


def run_tl_samogp(simulator_path: str | None, seed: int, args, algorithm_name: str) -> Dict[str, Any]:
    set_global_seed(seed)
    evaluator = build_experiment_evaluator(
        simulator_path=simulator_path,
        eval_episodes=args.eval_episodes,
        use_transfer=not args.disable_transfer_gp,
        ref_state_size=args.ref_state_size,
        seed=seed,
        similarity_threshold=args.transfer_similarity_threshold,
        adaptive_gate=not args.disable_adaptive_transfer_gate,
        gate_threshold=args.transfer_gate_threshold,
        quality_weight=args.transfer_quality_weight,
        min_transfer_blend=args.transfer_min_blend,
        reliability_decay=args.transfer_reliability_decay,
    )
    algo = TLSAMOGP(
        evaluator=evaluator,
        config=TLConfig(
            population_size=args.population,
            generations=args.generations,
            real_eval_quota=args.real_eval_quota,
            crossover_rate=args.gp_crossover,
            mutation_rate=args.gp_mutation,
            tournament_size=args.gp_tournament,
            max_tree_depth=args.gp_max_depth,
            ref_state_size=args.ref_state_size,
            random_seed=seed,
            use_surrogate=not args.disable_surrogate_gp,
            use_transfer=not args.disable_transfer_gp,
            transfer_similarity_threshold=args.transfer_similarity_threshold,
        ),
    )
    pareto = algo.run()
    summary = archive_metrics(algo.archive, evaluator.eval_times, seed=seed)
    serialized_pareto = serialize_policies(pareto)
    paths = _artifact_paths(args.results_root, algorithm_name, seed)
    save_policy_artifact(algorithm_name, seed, vars(args), serialized_pareto, paths['pareto_artifact_abs'])
    save_evaluation_trace_artifact(algorithm_name, seed, vars(args), algo.archive, paths['eval_trace_abs'])
    return {
        'algorithm': algorithm_name,
        'seed': seed,
        'config': vars(args),
        'history': algo.history,
        'summary': summary,
        'pareto': serialized_pareto,
        'artifacts': {
            'pareto_artifact': paths['pareto_artifact_rel'],
            'evaluation_trace': paths['eval_trace_rel'],
        },
    }


def run_tl_samode(simulator_path: str | None, seed: int, args, algorithm_name: str) -> Dict[str, Any]:
    set_global_seed(seed)
    evaluator = build_experiment_evaluator(
        simulator_path=simulator_path,
        eval_episodes=args.eval_episodes,
        use_transfer=not args.disable_transfer_de,
        ref_state_size=args.ref_state_size,
        seed=seed,
        similarity_threshold=args.transfer_similarity_threshold,
        adaptive_gate=not args.disable_adaptive_transfer_gate,
        gate_threshold=args.transfer_gate_threshold,
        quality_weight=args.transfer_quality_weight,
        min_transfer_blend=args.transfer_min_blend,
        reliability_decay=args.transfer_reliability_decay,
    )
    algo = TLSAMODE(
        evaluator=evaluator,
        config=TLDEConfig(
            population_size=args.population,
            generations=args.generations,
            real_eval_quota=args.real_eval_quota,
            differential_weight=args.de_f,
            crossover_rate=args.de_cr,
            random_seed=seed,
            use_surrogate=not args.disable_surrogate_de,
            use_transfer=not args.disable_transfer_de,
        ),
    )
    pareto = algo.run()
    summary = archive_metrics(algo.archive, evaluator.eval_times, seed=seed)
    serialized_pareto = serialize_policies(pareto)
    paths = _artifact_paths(args.results_root, algorithm_name, seed)
    save_policy_artifact(algorithm_name, seed, vars(args), serialized_pareto, paths['pareto_artifact_abs'])
    save_evaluation_trace_artifact(algorithm_name, seed, vars(args), algo.archive, paths['eval_trace_abs'])
    return {
        'algorithm': algorithm_name,
        'seed': seed,
        'config': vars(args),
        'history': algo.history,
        'summary': summary,
        'pareto': serialized_pareto,
        'artifacts': {
            'pareto_artifact': paths['pareto_artifact_rel'],
            'evaluation_trace': paths['eval_trace_rel'],
        },
    }


def run_tl_sampmogp(simulator_path: str | None, seed: int, args, algorithm_name: str) -> Dict[str, Any]:
    set_global_seed(seed)
    evaluator = build_experiment_evaluator(
        simulator_path=simulator_path,
        eval_episodes=args.eval_episodes,
        use_transfer=not args.disable_transfer_gp,
        ref_state_size=args.ref_state_size,
        seed=seed,
        similarity_threshold=args.transfer_similarity_threshold,
        adaptive_gate=not args.disable_adaptive_transfer_gate,
        gate_threshold=args.transfer_gate_threshold,
        quality_weight=args.transfer_quality_weight,
        min_transfer_blend=args.transfer_min_blend,
        reliability_decay=args.transfer_reliability_decay,
    )
    algo = TLSAMPMOGP(
        evaluator=evaluator,
        config=TLMPMOConfig(
            population_size=args.population,
            generations=args.generations,
            real_eval_quota=args.real_eval_quota,
            crossover_rate=args.gp_crossover,
            mutation_rate=args.gp_mutation,
            shrink_mutation_rate=args.mpm_gp_shrink_mutation,
            tournament_size=args.gp_tournament,
            max_tree_depth=args.mpm_gp_max_depth,
            ref_state_size=args.ref_state_size,
            random_seed=seed,
            use_surrogate=not args.disable_surrogate_gp,
            use_transfer=not args.disable_transfer_gp,
            num_populations=args.mpm_num_populations,
            migration_interval=args.mpm_migration_interval,
            migration_size=args.mpm_migration_size,
            archive_injection_size=args.mpm_archive_injection_size,
            structure_bonus_weight=args.mpm_structure_bonus_weight,
            qd_num_cells=args.mpm_qd_num_cells,
            qd_cell_capacity=args.mpm_qd_cell_capacity,
            surrogate_ensemble_size=args.mpm_surrogate_ensemble_size,
            surrogate_bootstrap_ratio=args.mpm_surrogate_bootstrap_ratio,
            confirm_eval_quota=args.mpm_confirm_eval_quota,
            qd_gap_weight=args.mpm_qd_gap_weight,
            qd_novelty_weight=args.mpm_qd_novelty_weight,
            qd_risk_weight=args.mpm_qd_risk_weight,
            qd_complexity_weight=args.mpm_qd_complexity_weight,
            robust_std_weight=args.mpm_robust_std_weight,
            simplify_semantic_eps=args.mpm_simplify_semantic_eps,
            use_auto_concepts=args.mpm_use_auto_concepts,
            concept_refresh_interval=args.mpm_concept_refresh_interval,
        ),
    )
    pareto = algo.run()
    summary_archive = algo.summary_archive() if hasattr(algo, 'summary_archive') else algo.archive
    eval_trace_archive = algo.evaluation_trace_archive() if hasattr(algo, 'evaluation_trace_archive') else algo.archive
    summary = archive_metrics(summary_archive, evaluator.eval_times, seed=seed)
    serialized_pareto = serialize_policies(pareto)
    paths = _artifact_paths(args.results_root, algorithm_name, seed)
    save_policy_artifact(algorithm_name, seed, vars(args), serialized_pareto, paths['pareto_artifact_abs'])
    save_evaluation_trace_artifact(algorithm_name, seed, vars(args), eval_trace_archive, paths['eval_trace_abs'])
    return {
        'algorithm': algorithm_name,
        'seed': seed,
        'config': vars(args),
        'history': algo.history,
        'summary': summary,
        'pareto': serialized_pareto,
        'artifacts': {
            'pareto_artifact': paths['pareto_artifact_rel'],
            'evaluation_trace': paths['eval_trace_rel'],
        },
    }


def run_upper_ppo(simulator_path: str | None, seed: int, args, algorithm_name: str) -> Dict[str, Any]:
    set_global_seed(seed)
    rl_transfer_enabled = args.enable_transfer_rl and not args.disable_transfer_rl
    evaluator = build_experiment_evaluator(
        simulator_path=simulator_path,
        eval_episodes=args.eval_episodes,
        use_transfer=rl_transfer_enabled,
        ref_state_size=args.ref_state_size,
        seed=seed,
        similarity_threshold=args.transfer_similarity_threshold,
        adaptive_gate=not args.disable_adaptive_transfer_gate,
        gate_threshold=args.transfer_gate_threshold,
        quality_weight=args.transfer_quality_weight,
        min_transfer_blend=args.transfer_min_blend,
        reliability_decay=args.transfer_reliability_decay,
    )
    algo = UpperLevelRL(
        evaluator=evaluator,
        config=UpperRLConfig(
            iterations=args.ppo_iterations,
            episodes_per_iter=args.ppo_episodes_per_iter,
            horizon=args.ppo_horizon,
            hidden_dim=args.ppo_hidden_dim,
            actor_lr=args.ppo_actor_lr,
            critic_lr=args.ppo_critic_lr,
            gamma=args.ppo_gamma,
            gae_lambda=args.ppo_gae_lambda,
            clip_eps=args.ppo_clip_eps,
            entropy_coef=args.ppo_entropy_coef,
            value_coef=args.ppo_value_coef,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.ppo_minibatch_size,
            random_seed=seed,
            use_transfer=rl_transfer_enabled,
            preference_conditioned=not args.disable_preference_conditioned_ppo,
        ),
    )
    pareto = algo.run()
    summary = archive_metrics(algo.archive, evaluator.eval_times, seed=seed)
    serialized_pareto = serialize_policies(pareto)
    paths = _artifact_paths(args.results_root, algorithm_name, seed)
    save_policy_artifact(algorithm_name, seed, vars(args), serialized_pareto, paths['pareto_artifact_abs'])
    save_evaluation_trace_artifact(algorithm_name, seed, vars(args), algo.archive, paths['eval_trace_abs'])
    save_upper_rl_checkpoint(algo.policy, algo.optimizer, algorithm_name, seed, vars(args), paths['checkpoint_abs'])
    return {
        'algorithm': algorithm_name,
        'seed': seed,
        'config': vars(args),
        'history': algo.history,
        'summary': summary,
        'pareto': serialized_pareto,
        'artifacts': {
            'pareto_artifact': paths['pareto_artifact_rel'],
            'evaluation_trace': paths['eval_trace_rel'],
            'upper_rl_checkpoint': paths['checkpoint_rel'],
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run and compare TL-SAMOGP / TL-SAMPMOGP / TL-SAMODE / Upper-PPO.')
    parser.add_argument(
        '--simulator_path',
        type=str,
        default='generator/simulator_driver_nums=400_hex_scaling=0.017031373249357308_weekday.pkl',
        help='If omitted, uses the dummy lower-level evaluator.',
    )
    parser.add_argument('--results_root', type=str, default='upper_exp_results')
    parser.add_argument('--seeds', type=int, nargs='+', default=[7, 13, 23])
    parser.add_argument('--algorithms', type=str, nargs='+', default=['TL-SAMOGP', 'TL-SAMPMOGP', 'TL-SAMODE', 'Upper-PPO'])
    parser.add_argument('--skip_existing', action='store_true', help='Reuse existing per-seed result json files when present and only run missing tasks.')
    parser.add_argument('--eval_episodes', type=int, default=1)
    parser.add_argument('--test_simulator_path', type=str, default=None, help='Optional held-out simulator used for unified post-training reevaluation.')
    parser.add_argument('--test_eval_episodes', type=int, default=None, help='Evaluation episodes per saved upper-level policy on the held-out test simulator.')
    parser.add_argument('--test_results_root', type=str, default=None, help='Where to store held-out test-set summaries. Defaults to <results_root>/test_eval.')
    parser.add_argument('--test_max_policies', type=int, default=0, help='Optional cap on the number of saved Pareto policies reevaluated per run; 0 means all.')
    parser.add_argument('--test_only', action='store_true', help='Skip training and only reevaluate previously saved upper-level policies on the held-out test simulator.')
    parser.add_argument('--ref_state_size', type=int, default=50)
    parser.add_argument('--max_workers', type=int, default=2, help='Parallel worker processes used to isolate RNG state across runs.')
    parser.add_argument('--transfer_similarity_threshold', type=float, default=1.0, help='Phenotype-distance threshold for warm-start transfer.')
    parser.add_argument('--transfer_gate_threshold', type=float, default=0.55, help='Minimum adaptive transfer-gate score required before warm-starting.')
    parser.add_argument('--transfer_quality_weight', type=float, default=0.25, help='How much source-policy fitness quality contributes to the transfer gate.')
    parser.add_argument('--transfer_min_blend', type=float, default=0.35, help='Minimum parameter blend ratio once adaptive transfer is accepted.')
    parser.add_argument('--transfer_reliability_decay', type=float, default=0.8, help='EMA decay for transfer-source reliability feedback.')
    parser.add_argument('--disable_adaptive_transfer_gate', action='store_true', help='Fallback to the legacy hard-threshold warm start without adaptive gating or partial transfer.')

    parser.add_argument('--population', type=int, default=40)
    parser.add_argument('--generations', type=int, default=40)
    parser.add_argument('--real_eval_quota', type=int, default=5)

    parser.add_argument('--gp_crossover', type=float, default=0.9)
    parser.add_argument('--gp_mutation', type=float, default=0.1)
    parser.add_argument('--gp_tournament', type=int, default=2)
    parser.add_argument('--gp_max_depth', type=int, default=4)
    parser.add_argument('--mpm_num_populations', type=int, default=3)
    parser.add_argument('--mpm_migration_interval', type=int, default=2)
    parser.add_argument('--mpm_migration_size', type=int, default=1)
    parser.add_argument('--mpm_archive_injection_size', type=int, default=1)
    parser.add_argument('--mpm_gp_max_depth', type=int, default=5)
    parser.add_argument('--mpm_gp_shrink_mutation', type=float, default=0.08)
    parser.add_argument('--mpm_structure_bonus_weight', type=float, default=0.45)
    parser.add_argument('--mpm_qd_num_cells', type=int, default=24)
    parser.add_argument('--mpm_qd_cell_capacity', type=int, default=2)
    parser.add_argument('--mpm_surrogate_ensemble_size', type=int, default=5)
    parser.add_argument('--mpm_surrogate_bootstrap_ratio', type=float, default=0.8)
    parser.add_argument('--mpm_confirm_eval_quota', type=int, default=1)
    parser.add_argument('--mpm_qd_gap_weight', type=float, default=0.35)
    parser.add_argument('--mpm_qd_novelty_weight', type=float, default=0.15)
    parser.add_argument('--mpm_qd_risk_weight', type=float, default=0.18)
    parser.add_argument('--mpm_qd_complexity_weight', type=float, default=0.10)
    parser.add_argument('--mpm_robust_std_weight', type=float, default=0.20)
    parser.add_argument('--mpm_simplify_semantic_eps', type=float, default=0.02)
    parser.add_argument('--mpm_use_auto_concepts', action='store_true')
    parser.add_argument('--mpm_concept_refresh_interval', type=int, default=5)
    parser.add_argument('--disable_surrogate_gp', action='store_true')
    parser.add_argument('--disable_transfer_gp', action='store_true')

    parser.add_argument('--de_f', type=float, default=0.7)
    parser.add_argument('--de_cr', type=float, default=0.9)
    parser.add_argument('--disable_surrogate_de', action='store_true')
    parser.add_argument('--disable_transfer_de', action='store_true')

    parser.add_argument('--ppo_iterations', type=int, default=12)
    parser.add_argument('--ppo_episodes_per_iter', type=int, default=4)
    parser.add_argument('--ppo_horizon', type=int, default=5)
    parser.add_argument('--ppo_hidden_dim', type=int, default=64)
    parser.add_argument('--ppo_actor_lr', type=float, default=3e-4)
    parser.add_argument('--ppo_critic_lr', type=float, default=1e-3)
    parser.add_argument('--ppo_gamma', type=float, default=0.99)
    parser.add_argument('--ppo_gae_lambda', type=float, default=0.95)
    parser.add_argument('--ppo_clip_eps', type=float, default=0.2)
    parser.add_argument('--ppo_entropy_coef', type=float, default=0.01)
    parser.add_argument('--ppo_value_coef', type=float, default=0.5)
    parser.add_argument('--ppo_epochs', type=int, default=6)
    parser.add_argument('--ppo_minibatch_size', type=int, default=64)
    parser.add_argument('--enable_transfer_rl', action='store_true')
    parser.add_argument('--disable_transfer_rl', action='store_true')
    parser.add_argument('--disable_preference_conditioned_ppo', action='store_true')
    return parser


if __name__ == '__main__':
    args = _build_parser().parse_args()
    os.makedirs(args.results_root, exist_ok=True)

    runners = {
        'TL-SAMOGP': run_tl_samogp,
        'TL-SAMPMOGP': run_tl_sampmogp,
        'TL-SAMODE': run_tl_samode,
        'Upper-PPO': run_upper_ppo,
        'Upper-RL': run_upper_ppo,
        'MARL-PPO': run_upper_ppo,
    }

    tasks: List[Tuple[str, int]] = []
    for algo in args.algorithms:
        if algo not in runners:
            raise ValueError(f'Unknown algorithm: {algo}')
        os.makedirs(os.path.join(args.results_root, algo), exist_ok=True)
        for seed in args.seeds:
            if args.skip_existing:
                save_path = os.path.join(args.results_root, algo, f'seed_{seed}.json')
                if os.path.exists(save_path):
                    print(f'[Runner] skipping existing result: {save_path}')
                    continue
            tasks.append((algo, seed))

    if args.test_only and not args.test_simulator_path:
        raise ValueError('--test_only requires --test_simulator_path.')

    if not args.test_only:
        with open(os.path.join(args.results_root, 'run_config.json'), 'w', encoding='utf-8') as f:
            json.dump(vars(args), f, ensure_ascii=False, indent=2)

        print(f'[Runner] total_tasks={len(tasks)}, max_workers={args.max_workers}')
        if args.max_workers <= 1:
            for algo, seed in tasks:
                result = runners[algo](args.simulator_path, seed, args, algo)
                save_path = os.path.join(args.results_root, algo, f'seed_{seed}.json')
                save_run_json(result, save_path)
                print(f'[{algo}] seed={seed} summary={result["summary"]}')
        else:
            with ProcessPoolExecutor(max_workers=max(1, args.max_workers)) as executor:
                future_map = {
                    executor.submit(runners[algo], args.simulator_path, seed, args, algo): (algo, seed)
                    for algo, seed in tasks
                }
                for fut in as_completed(future_map):
                    algo, seed = future_map[fut]
                    result = fut.result()
                    save_path = os.path.join(args.results_root, algo, f'seed_{seed}.json')
                    save_run_json(result, save_path)
                    print(f'[{algo}] seed={seed} summary={result["summary"]}')

        summary_df = aggregate_results(args.results_root, args.algorithms)
        print('\n=== Comparison summary ===')
        if summary_df.empty:
            print('No results found.')
        else:
            print(summary_df.to_string(index=False))
            print(f"\nSaved summary to: {os.path.join(args.results_root, 'comparison_summary.csv')}")

    if args.test_simulator_path:
        test_eval_episodes = args.eval_episodes if args.test_eval_episodes is None else args.test_eval_episodes
        test_results_root = args.test_results_root or os.path.join(args.results_root, 'test_eval')
        test_summary_df = evaluate_saved_pareto_on_testset(
            results_root=args.results_root,
            algorithm_names=args.algorithms,
            seeds=args.seeds,
            test_simulator_path=args.test_simulator_path,
            test_eval_episodes=test_eval_episodes,
            ref_state_size=args.ref_state_size,
            test_root=test_results_root,
            max_policies=args.test_max_policies,
        )
        print('\n=== Held-out test summary ===')
        if test_summary_df.empty:
            print('No test results found.')
        else:
            print(test_summary_df.to_string(index=False))
            print(f"\nSaved test summary to: {os.path.join(test_results_root, 'comparison_summary.csv')}")
