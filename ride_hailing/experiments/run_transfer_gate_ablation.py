from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class VariantSpec:
    name: str
    extra_args: List[str]


DEFAULT_VARIANTS = (
    VariantSpec("FullGate", []),
    VariantSpec("HardWarmStart", ["--disable_adaptive_transfer_gate"]),
    VariantSpec("NoTransfer", ["--disable_transfer_gp", "--disable_transfer_de", "--disable_transfer_rl"]),
    VariantSpec("NoQuality", ["--transfer_quality_weight", "0.0"]),
    VariantSpec("NoReliability", ["--transfer_reliability_decay", "1.0"]),
)


def _variant_map() -> dict[str, VariantSpec]:
    return {item.name: item for item in DEFAULT_VARIANTS}


def _common_run_args(args) -> List[str]:
    cmd = [
        sys.executable,
        "run_upper_experiments.py",
        "--simulator_path",
        args.simulator_path,
        "--results_root",
        "",  # placeholder, filled per variant
        "--eval_episodes",
        str(args.eval_episodes),
        "--ref_state_size",
        str(args.ref_state_size),
        "--max_workers",
        str(args.max_workers),
        "--transfer_similarity_threshold",
        str(args.transfer_similarity_threshold),
        "--transfer_gate_threshold",
        str(args.transfer_gate_threshold),
        "--transfer_quality_weight",
        str(args.transfer_quality_weight),
        "--transfer_min_blend",
        str(args.transfer_min_blend),
        "--transfer_reliability_decay",
        str(args.transfer_reliability_decay),
        "--population",
        str(args.population),
        "--generations",
        str(args.generations),
        "--real_eval_quota",
        str(args.real_eval_quota),
        "--gp_crossover",
        str(args.gp_crossover),
        "--gp_mutation",
        str(args.gp_mutation),
        "--gp_tournament",
        str(args.gp_tournament),
        "--gp_max_depth",
        str(args.gp_max_depth),
        "--mpm_structure_bonus_weight",
        str(args.mpm_structure_bonus_weight),
        "--de_f",
        str(args.de_f),
        "--de_cr",
        str(args.de_cr),
        "--ppo_iterations",
        str(args.ppo_iterations),
        "--ppo_episodes_per_iter",
        str(args.ppo_episodes_per_iter),
        "--ppo_horizon",
        str(args.ppo_horizon),
        "--ppo_hidden_dim",
        str(args.ppo_hidden_dim),
        "--ppo_actor_lr",
        str(args.ppo_actor_lr),
        "--ppo_critic_lr",
        str(args.ppo_critic_lr),
        "--ppo_gamma",
        str(args.ppo_gamma),
        "--ppo_gae_lambda",
        str(args.ppo_gae_lambda),
        "--ppo_clip_eps",
        str(args.ppo_clip_eps),
        "--ppo_entropy_coef",
        str(args.ppo_entropy_coef),
        "--ppo_value_coef",
        str(args.ppo_value_coef),
        "--ppo_epochs",
        str(args.ppo_epochs),
        "--ppo_minibatch_size",
        str(args.ppo_minibatch_size),
    ]
    if args.disable_surrogate_gp:
        cmd.append("--disable_surrogate_gp")
    if args.disable_surrogate_de:
        cmd.append("--disable_surrogate_de")
    if args.disable_preference_conditioned_ppo:
        cmd.append("--disable_preference_conditioned_ppo")
    if args.enable_transfer_rl:
        cmd.append("--enable_transfer_rl")
    if args.test_simulator_path:
        cmd.extend(["--test_simulator_path", args.test_simulator_path])
    if args.test_eval_episodes is not None:
        cmd.extend(["--test_eval_episodes", str(args.test_eval_episodes)])
    if args.test_max_policies:
        cmd.extend(["--test_max_policies", str(args.test_max_policies)])
    cmd.extend(["--algorithms", *args.algorithms])
    cmd.extend(["--seeds", *[str(seed) for seed in args.seeds]])
    return cmd


def _run_variant(args, variant: VariantSpec) -> str:
    results_root = os.path.join(args.results_prefix, variant.name)
    os.makedirs(results_root, exist_ok=True)
    cmd = _common_run_args(args)
    results_root_idx = cmd.index("--results_root") + 1
    cmd[results_root_idx] = results_root
    cmd.extend(variant.extra_args)
    print(f"[Ablation] Running {variant.name} -> {results_root}")
    print("[Ablation] Command:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=os.getcwd())
    return results_root


def _run_post_analysis(args, variants: Sequence[VariantSpec], result_roots: Sequence[str]) -> None:
    variant_specs = [f"{variant.name}={root}" for variant, root in zip(variants, result_roots)]
    paper_cmd = [
        sys.executable,
        "paper_ablation_analysis.py",
        *sum([["--variant", spec] for spec in variant_specs], []),
        "--algorithm",
        args.analysis_algorithm,
        "--baseline",
        args.baseline or variants[0].name,
        "--output_dir",
        args.analysis_output_dir,
        "--metrics",
        *args.analysis_metrics,
    ]
    print("[Ablation] Generating paper tables...")
    subprocess.run(paper_cmd, check=True, cwd=os.getcwd())

    diag_cmd = [
        sys.executable,
        "transfer_gate_diagnostics.py",
        *sum([["--variant", spec] for spec in variant_specs], []),
        "--algorithm",
        args.analysis_algorithm,
        "--compatibility_threshold",
        str(args.compatibility_threshold),
        "--top_k_cases",
        str(args.top_k_cases),
        "--output_dir",
        args.diagnostics_output_dir,
    ]
    print("[Ablation] Generating transfer diagnostics...")
    subprocess.run(diag_cmd, check=True, cwd=os.getcwd())


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a standard adaptive-transfer-gate ablation matrix and export paper-ready tables.")
    parser.add_argument("--simulator_path", type=str, default="generator/simulator_driver_nums=400_hex_scaling=0.017031373249357308_weekday.pkl")
    parser.add_argument("--results_prefix", type=str, default="upper_exp_ablations")
    parser.add_argument("--algorithms", nargs="+", default=["TL-SAMOGP"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 23])
    parser.add_argument("--variants", nargs="+", default=[spec.name for spec in DEFAULT_VARIANTS])
    parser.add_argument("--eval_episodes", type=int, default=1)
    parser.add_argument("--ref_state_size", type=int, default=50)
    parser.add_argument("--max_workers", type=int, default=2)
    parser.add_argument("--transfer_similarity_threshold", type=float, default=1.0)
    parser.add_argument("--transfer_gate_threshold", type=float, default=0.55)
    parser.add_argument("--transfer_quality_weight", type=float, default=0.25)
    parser.add_argument("--transfer_min_blend", type=float, default=0.35)
    parser.add_argument("--transfer_reliability_decay", type=float, default=0.8)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--real_eval_quota", type=int, default=5)
    parser.add_argument("--gp_crossover", type=float, default=0.9)
    parser.add_argument("--gp_mutation", type=float, default=0.1)
    parser.add_argument("--gp_tournament", type=int, default=2)
    parser.add_argument("--gp_max_depth", type=int, default=4)
    parser.add_argument("--mpm_structure_bonus_weight", type=float, default=0.45)
    parser.add_argument("--de_f", type=float, default=0.7)
    parser.add_argument("--de_cr", type=float, default=0.9)
    parser.add_argument("--ppo_iterations", type=int, default=12)
    parser.add_argument("--ppo_episodes_per_iter", type=int, default=4)
    parser.add_argument("--ppo_horizon", type=int, default=5)
    parser.add_argument("--ppo_hidden_dim", type=int, default=64)
    parser.add_argument("--ppo_actor_lr", type=float, default=3e-4)
    parser.add_argument("--ppo_critic_lr", type=float, default=1e-3)
    parser.add_argument("--ppo_gamma", type=float, default=0.99)
    parser.add_argument("--ppo_gae_lambda", type=float, default=0.95)
    parser.add_argument("--ppo_clip_eps", type=float, default=0.2)
    parser.add_argument("--ppo_entropy_coef", type=float, default=0.01)
    parser.add_argument("--ppo_value_coef", type=float, default=0.5)
    parser.add_argument("--ppo_epochs", type=int, default=6)
    parser.add_argument("--ppo_minibatch_size", type=int, default=64)
    parser.add_argument("--disable_surrogate_gp", action="store_true")
    parser.add_argument("--disable_surrogate_de", action="store_true")
    parser.add_argument("--enable_transfer_rl", action="store_true")
    parser.add_argument("--disable_preference_conditioned_ppo", action="store_true")
    parser.add_argument("--test_simulator_path", type=str, default=None)
    parser.add_argument("--test_eval_episodes", type=int, default=None)
    parser.add_argument("--test_max_policies", type=int, default=0)
    parser.add_argument("--skip_analysis", action="store_true")
    parser.add_argument("--analysis_algorithm", type=str, default="TL-SAMOGP")
    parser.add_argument(
        "--analysis_metrics",
        nargs="+",
        default=[
            "hypervolume",
            "best_profit",
            "best_efficiency",
            "best_fairness",
            "warm_start_rate",
            "mean_warm_start_gate_score",
            "mean_warm_start_compatibility",
            "cum_eval_time_sec",
        ],
    )
    parser.add_argument("--baseline", type=str, default="FullGate")
    parser.add_argument("--analysis_output_dir", type=str, default="paper_tables_gate")
    parser.add_argument("--diagnostics_output_dir", type=str, default="transfer_gate_diagnostics")
    parser.add_argument("--compatibility_threshold", type=float, default=0.6)
    parser.add_argument("--top_k_cases", type=int, default=30)
    return parser


if __name__ == "__main__":
    args = _build_argparser().parse_args()
    name_to_variant = _variant_map()
    selected_variants: List[VariantSpec] = []
    for name in args.variants:
        if name not in name_to_variant:
            raise ValueError(f"Unknown variant: {name}. Available: {', '.join(name_to_variant)}")
        selected_variants.append(name_to_variant[name])

    result_roots = [_run_variant(args, variant) for variant in selected_variants]
    if not args.skip_analysis:
        _run_post_analysis(args, selected_variants, result_roots)
