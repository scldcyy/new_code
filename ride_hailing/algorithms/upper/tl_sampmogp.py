from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ride_hailing.config import CONFIG
from ride_hailing.algorithms.upper.tl_samogp import (
    EHVISelector,
    GPNode,
    MultiOutputGPSurrogate,
    PRIMITIVES,
    PolicyIndividual,
    _normalized_hv,
    crowding_distance,
    fast_non_dominated_sort,
    fitness_of,
    pareto_front,
)

OBJECTIVE_NAMES = ("profit", "efficiency", "fairness")
SPATIAL_VARS = ("no", "nd", "sd")
TEMPORAL_VARS = ("t",)
SPATIAL_PROBE_TIMES = (0.2, 0.5, 0.8)
SPATIAL_PROBE_ZONES = ((4.0, 20.0), (10.0, 14.0), (18.0, 12.0), (26.0, 9.0), (32.0, 6.0))
TEMPORAL_PROBE_ZONE = (18.0, 12.0)


def _safe_const(value: float) -> GPNode:
    return GPNode("const", float(value))


def _safe_var(name: str) -> GPNode:
    return GPNode("var", str(name))


def _func(name: str, *children: GPNode) -> GPNode:
    return GPNode("func", name, [child.clone() for child in children])


def _split_budget(total: int, confirm_quota: int) -> Tuple[int, int]:
    total = max(1, int(total))
    confirm = min(max(0, int(confirm_quota)), max(0, total - 1))
    new_budget = max(1, total - confirm)
    return new_budget, total - new_budget


def _complexity_of(individual: PolicyIndividual) -> float:
    return float(
        individual.surge_tree.node_count()
        + individual.subsidy_tree.node_count()
        + 0.5 * (individual.surge_tree.max_depth() + individual.subsidy_tree.max_depth())
    )


def _uid_of(individual: PolicyIndividual) -> str:
    formulas = individual.formulas()
    payload = f"{formulas['surge']}||{formulas['subsidy']}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _is_const(tree: GPNode, value: Optional[float] = None) -> bool:
    if tree.kind != "const":
        return False
    if value is None:
        return True
    return abs(float(tree.value) - float(value)) < 1e-9


def _tree_equal(a: GPNode, b: GPNode) -> bool:
    if a.kind != b.kind or a.value != b.value or len(a.children) != len(b.children):
        return False
    return all(_tree_equal(ca, cb) for ca, cb in zip(a.children, b.children))


def _semantic_novelty(point: np.ndarray, refs: Sequence[np.ndarray], k: int = 5) -> float:
    if len(refs) == 0:
        return 1.0
    target = np.asarray(point, dtype=float)
    distances = [
        float(np.linalg.norm(target - np.asarray(other, dtype=float)) / np.sqrt(max(1, target.size)))
        for other in refs
    ]
    distances.sort(reverse=True)
    top = distances[: max(1, min(k, len(distances)))]
    return float(np.mean(top))


def _subtree_strings(tree: GPNode) -> List[str]:
    return [node.to_string() for _, node in tree.paths()]


def _build_role_concepts() -> Dict[str, Dict[str, GPNode]]:
    one = _safe_const(1.0)
    no = _safe_var("no")
    nd = _safe_var("nd")
    sd = _safe_var("sd")
    t = _safe_var("t")
    peak_t = _func("mul", t, _func("sub", one, t))
    concepts = {
        "surge": {
            "log_no": _func("log", _func("add", one, no)),
            "log_nd": _func("log", _func("add", one, nd)),
            "short_gap": _func("max", _func("sub", sd, one), _safe_const(0.0)),
            "slack_gap": _func("max", _func("sub", one, sd), _safe_const(0.0)),
            "imbalance": _func("div", _func("sub", no, nd), _func("add", _func("add", no, nd), _safe_const(1e-6))),
            "peak_t": peak_t,
            "short_peak": _func(
                "mul",
                _func("max", _func("sub", sd, one), _safe_const(0.0)),
                peak_t,
            ),
        },
        "subsidy": {
            "log_no": _func("log", _func("add", one, no)),
            "log_nd": _func("log", _func("add", one, nd)),
            "short_gap": _func("max", _func("sub", sd, one), _safe_const(0.0)),
            "slack_gap": _func("max", _func("sub", one, sd), _safe_const(0.0)),
            "imbalance": _func("div", _func("sub", nd, no), _func("add", _func("add", no, nd), _safe_const(1e-6))),
            "peak_t": peak_t,
            "slack_peak": _func(
                "mul",
                _func("max", _func("sub", one, sd), _safe_const(0.0)),
                peak_t,
            ),
        },
    }
    return concepts


class ConceptLibrary:
    def __init__(self) -> None:
        self.role_concepts = _build_role_concepts()
        self.role_signatures = {
            role: {node.to_string() for node in concepts.values()}
            for role, concepts in self.role_concepts.items()
        }

    def sample(self, role: str) -> GPNode:
        concepts = list(self.role_concepts[role].values())
        return random.choice(concepts).clone()

    def size(self, role: Optional[str] = None) -> int:
        if role is None:
            return sum(len(items) for items in self.role_concepts.values())
        return len(self.role_concepts.get(role, {}))

    def count_matches(self, tree: GPNode, role: str) -> int:
        signatures = self.role_signatures.get(role, set())
        return sum(1 for sig in _subtree_strings(tree) if sig in signatures)

    def maybe_refresh(self, archive: Sequence[PolicyIndividual], use_auto_concepts: bool) -> None:
        if not use_auto_concepts or not archive:
            return


class GrammarGuidedTreeFactory:
    def __init__(self, max_depth: int, concept_library: ConceptLibrary):
        self.max_depth = int(max_depth)
        self.concept_library = concept_library
        self.const_range = (-3.0, 3.0)
        self.role_variables = {
            "surge": ["sd", "no", "nd", "t"],
            "subsidy": ["nd", "no", "sd", "t"],
        }
        self.role_functions = {
            "surge": ["add", "sub", "mul", "div", "tanh", "log", "max", "min"],
            "subsidy": ["add", "sub", "mul", "div", "tanh", "log", "max", "min"],
        }

    def _terminal(self, role: str) -> GPNode:
        draw = random.random()
        if draw < 0.45:
            return self.concept_library.sample(role)
        if draw < 0.82:
            return _safe_var(random.choice(self.role_variables[role]))
        return _safe_const(random.uniform(*self.const_range))

    def random_tree(self, role: str, depth: int = 0, force_function: bool = False) -> GPNode:
        if depth >= self.max_depth or (depth > 0 and not force_function and random.random() < 0.42):
            return self._terminal(role)
        name = random.choice(self.role_functions[role])
        arity = PRIMITIVES[name][0]
        return GPNode("func", name, [self.random_tree(role, depth + 1) for _ in range(arity)])

    def repair_depth(self, tree: GPNode, role: str, depth: int = 0) -> GPNode:
        if depth >= self.max_depth:
            return self._terminal(role)
        if tree.kind != "func":
            return tree.clone()
        repaired_children = [self.repair_depth(child, role, depth + 1) for child in tree.children]
        return GPNode(tree.kind, tree.value, repaired_children)

    def shrink_mutate(self, tree: GPNode, role: str) -> GPNode:
        path = random.choice([p for p, _ in tree.paths()])
        return self.repair_depth(tree.replace(path, self._terminal(role)), role)


class SymbolicSimplifier:
    def __init__(self, tree_factory: GrammarGuidedTreeFactory):
        self.tree_factory = tree_factory

    def _const_eval(self, tree: GPNode) -> GPNode:
        if tree.kind != "func":
            return tree
        if any(child.kind == "func" for child in tree.children):
            return tree
        if not all(child.kind == "const" for child in tree.children):
            return tree
        arity, fn = PRIMITIVES[tree.value]
        vals = [float(child.value) for child in tree.children[:arity]]
        result = float(np.ravel(fn(*vals))[0])
        if np.isfinite(result):
            return _safe_const(np.clip(result, -1e6, 1e6))
        return tree

    def _simplify(self, tree: GPNode) -> GPNode:
        if tree.kind != "func":
            return tree.clone()
        children = [self._simplify(child) for child in tree.children]
        node = GPNode(tree.kind, tree.value, children)
        if len(children) == 2:
            a, b = children
            if node.value == "add":
                if _is_const(a, 0.0):
                    return b
                if _is_const(b, 0.0):
                    return a
            if node.value == "sub":
                if _is_const(b, 0.0):
                    return a
                if _tree_equal(a, b):
                    return _safe_const(0.0)
            if node.value == "mul":
                if _is_const(a, 0.0) or _is_const(b, 0.0):
                    return _safe_const(0.0)
                if _is_const(a, 1.0):
                    return b
                if _is_const(b, 1.0):
                    return a
            if node.value == "div":
                if _is_const(a, 0.0):
                    return _safe_const(0.0)
                if _is_const(b, 1.0):
                    return a
                if _tree_equal(a, b):
                    return _safe_const(1.0)
            if node.value in {"min", "max"} and _tree_equal(a, b):
                return a
        if len(children) == 1 and node.value == "tanh" and children[0].kind == "func" and children[0].value == "tanh":
            return children[0]
        return self._const_eval(node)

    def simplify_tree(self, tree: GPNode, role: str) -> GPNode:
        return self.tree_factory.repair_depth(self._simplify(tree), role)

    def simplify_policy(self, individual: PolicyIndividual) -> PolicyIndividual:
        return PolicyIndividual(
            surge_tree=self.simplify_tree(individual.surge_tree, "surge"),
            subsidy_tree=self.simplify_tree(individual.subsidy_tree, "subsidy"),
            fitness=None if individual.fitness is None else np.asarray(individual.fitness, dtype=float).copy(),
            predicted_fitness=None if individual.predicted_fitness is None else np.asarray(individual.predicted_fitness, dtype=float).copy(),
            ehvi=float(individual.ehvi),
            evaluated=bool(individual.evaluated),
            metadata=copy.deepcopy(individual.metadata),
        )


@dataclass
class SurrogatePrediction:
    mean: np.ndarray
    epistemic_std: np.ndarray
    aleatoric_std: np.ndarray
    total_std: np.ndarray


class EnsembleMultiOutputGPSurrogate:
    def __init__(self, ensemble_size: int, bootstrap_ratio: float, seed: int):
        self.ensemble_size = max(1, int(ensemble_size))
        self.bootstrap_ratio = float(np.clip(bootstrap_ratio, 0.2, 1.0))
        self.seed = int(seed)
        self.models: List[MultiOutputGPSurrogate] = []
        self.fitted = False

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.models = []
        if len(X) == 0:
            self.fitted = False
            return
        sample_size = max(2, min(len(X), int(np.ceil(len(X) * self.bootstrap_ratio))))
        rng = np.random.default_rng(self.seed + len(X))
        for idx in range(self.ensemble_size):
            selected = rng.choice(len(X), size=sample_size, replace=True)
            model = MultiOutputGPSurrogate(seed=self.seed + idx)
            model.fit(X[selected], Y[selected])
            self.models.append(model)
        self.fitted = True

    def predict(self, X: np.ndarray) -> SurrogatePrediction:
        if not self.fitted or not self.models:
            raise RuntimeError("Surrogate ensemble has not been fitted.")
        means: List[np.ndarray] = []
        stds: List[np.ndarray] = []
        for model in self.models:
            mean, std = model.predict(X)
            means.append(mean)
            stds.append(std)
        mean_stack = np.stack(means, axis=0)
        std_stack = np.stack(stds, axis=0)
        mean = np.mean(mean_stack, axis=0)
        epi = np.std(mean_stack, axis=0)
        ale = np.mean(std_stack, axis=0)
        total = np.sqrt(np.maximum(ale ** 2 + epi ** 2, 1e-12))
        return SurrogatePrediction(mean=mean, epistemic_std=epi, aleatoric_std=ale, total_std=total)


@dataclass
class PolicyStats:
    uid: str
    individual: PolicyIndividual
    descriptor: np.ndarray
    phenotype: np.ndarray
    feature_vector: np.ndarray
    fitness_mean: np.ndarray
    fitness_m2: np.ndarray
    eval_count: int
    cell_id: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def fitness_std(self) -> np.ndarray:
        if self.eval_count <= 1:
            return np.zeros_like(self.fitness_mean, dtype=float)
        return np.sqrt(np.maximum(self.fitness_m2 / max(1, self.eval_count - 1), 0.0))

    def update(self, individual: PolicyIndividual, descriptor: np.ndarray, phenotype: np.ndarray, feature_vector: np.ndarray) -> None:
        fit = np.asarray(individual.fitness, dtype=float)
        if self.eval_count == 0:
            self.fitness_mean = fit.copy()
            self.fitness_m2 = np.zeros_like(fit)
            self.eval_count = 1
        else:
            self.eval_count += 1
            delta = fit - self.fitness_mean
            self.fitness_mean = self.fitness_mean + delta / self.eval_count
            delta2 = fit - self.fitness_mean
            self.fitness_m2 = self.fitness_m2 + delta * delta2
        self.individual = individual.clone()
        self.individual.fitness = self.fitness_mean.copy()
        self.individual.metadata.update(copy.deepcopy(individual.metadata))
        self.descriptor = np.asarray(descriptor, dtype=float).copy()
        self.phenotype = np.asarray(phenotype, dtype=float).copy()
        self.feature_vector = np.asarray(feature_vector, dtype=float).copy()
        self.metadata["eval_count"] = int(self.eval_count)
        self.metadata["fitness_std"] = self.fitness_std.tolist()


@dataclass
class QDCell:
    centroid: np.ndarray
    members: List[str] = field(default_factory=list)


class QDCVTArchive:
    def __init__(self, num_cells: int, cell_capacity: int, descriptor_dim: int, seed: int):
        self.num_cells = max(4, int(num_cells))
        self.cell_capacity = max(1, int(cell_capacity))
        self.descriptor_dim = int(descriptor_dim)
        rng = np.random.default_rng(seed)
        self.cells = [QDCell(centroid=rng.uniform(0.0, 1.0, size=self.descriptor_dim)) for _ in range(self.num_cells)]

    def assign_cell(self, descriptor: np.ndarray) -> int:
        desc = np.asarray(descriptor, dtype=float)
        dists = [float(np.linalg.norm(desc - cell.centroid)) for cell in self.cells]
        return int(np.argmin(dists))

    def cell_gap(self, cell_id: int) -> float:
        return float(1.0 - min(1.0, len(self.cells[cell_id].members) / self.cell_capacity))

    def occupancy(self) -> int:
        return sum(1 for cell in self.cells if cell.members)

    def all_uids(self) -> List[str]:
        out: List[str] = []
        for cell in self.cells:
            out.extend(cell.members)
        return out

    def _robust_individual(self, stats: PolicyStats, robust_std_weight: float) -> PolicyIndividual:
        ind = stats.individual.clone()
        ind.fitness = stats.fitness_mean - robust_std_weight * stats.fitness_std
        return ind

    def _trim_cell(self, cell_id: int, stats_by_uid: Dict[str, PolicyStats], robust_std_weight: float) -> None:
        members = [uid for uid in self.cells[cell_id].members if uid in stats_by_uid]
        if len(members) <= self.cell_capacity:
            self.cells[cell_id].members = members
            return
        population = [self._robust_individual(stats_by_uid[uid], robust_std_weight) for uid in members]
        fronts = fast_non_dominated_sort(population)
        kept: List[str] = []
        for front in fronts:
            if len(kept) + len(front) <= self.cell_capacity:
                kept.extend(members[idx] for idx in front)
                continue
            distances = crowding_distance(front, population)
            ranked = sorted(
                front,
                key=lambda idx: (
                    distances[idx],
                    stats_by_uid[members[idx]].individual.metadata.get("structure_score", 0.0),
                    -_complexity_of(stats_by_uid[members[idx]].individual),
                    stats_by_uid[members[idx]].eval_count,
                ),
                reverse=True,
            )
            kept.extend(members[idx] for idx in ranked[: self.cell_capacity - len(kept)])
            break
        self.cells[cell_id].members = kept

    def insert_or_update(self, stats: PolicyStats, stats_by_uid: Dict[str, PolicyStats], robust_std_weight: float) -> None:
        cell_id = int(stats.cell_id)
        cell = self.cells[cell_id]
        if stats.uid not in cell.members:
            cell.members.append(stats.uid)
        self._trim_cell(cell_id, stats_by_uid, robust_std_weight)

    def representatives(self, stats_by_uid: Dict[str, PolicyStats], robust_std_weight: float) -> List[PolicyIndividual]:
        reps: List[PolicyIndividual] = []
        for uid in self.all_uids():
            if uid not in stats_by_uid:
                continue
            ind = stats_by_uid[uid].individual.clone()
            ind.fitness = stats_by_uid[uid].fitness_mean.copy()
            ind.metadata["fitness_std"] = stats_by_uid[uid].fitness_std.tolist()
            ind.metadata["eval_count"] = stats_by_uid[uid].eval_count
            ind.metadata["robust_fitness"] = (
                stats_by_uid[uid].fitness_mean - robust_std_weight * stats_by_uid[uid].fitness_std
            ).tolist()
            reps.append(ind)
        return reps


class RobustQDAcquisition:
    def __init__(self, config: "TLMPMOConfig", selector: EHVISelector):
        self.config = config
        self.selector = selector

    def score(
        self,
        candidates: Sequence[PolicyIndividual],
        prediction: SurrogatePrediction,
        qd_archive: QDCVTArchive,
        stats_by_uid: Dict[str, PolicyStats],
        pareto_points: np.ndarray,
    ) -> np.ndarray:
        ehvi = self.selector.score(prediction.mean, prediction.total_std, pareto_points)
        descriptors = [stats.descriptor for stats in stats_by_uid.values()]
        scores = np.asarray(ehvi, dtype=float)
        for idx, cand in enumerate(candidates):
            desc = np.asarray(cand.metadata.get("qd_descriptor", np.zeros(3, dtype=float)), dtype=float)
            cell_id = int(cand.metadata.get("qd_cell_id", qd_archive.assign_cell(desc)))
            gap_bonus = self.config.qd_gap_weight * qd_archive.cell_gap(cell_id)
            novelty_bonus = self.config.qd_novelty_weight * _semantic_novelty(desc, descriptors)
            risk_penalty = self.config.qd_risk_weight * float(np.mean(prediction.total_std[idx]))
            complexity_penalty = self.config.qd_complexity_weight * _complexity_of(cand) / 20.0
            structure_bonus = self.config.structure_bonus_weight * float(cand.metadata.get("structure_score", 0.0))
            adjusted = float(ehvi[idx] + gap_bonus + novelty_bonus + structure_bonus - risk_penalty - complexity_penalty)
            cand.predicted_fitness = prediction.mean[idx].copy()
            cand.ehvi = adjusted
            cand.metadata["adjusted_ehvi"] = adjusted
            cand.metadata["acq_gap_bonus"] = gap_bonus
            cand.metadata["acq_descriptor_novelty"] = novelty_bonus
            cand.metadata["acq_risk_penalty"] = risk_penalty
            cand.metadata["acq_complexity_penalty"] = complexity_penalty
            cand.metadata["surrogate_total_std"] = prediction.total_std[idx].tolist()
            scores[idx] = adjusted
        return scores


@dataclass
class TLMPMOConfig:
    population_size: int = 40
    generations: int = 40
    real_eval_quota: int = 5
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    shrink_mutation_rate: float = 0.15
    tournament_size: int = 2
    max_tree_depth: int = 4
    ref_state_size: int = 50
    random_seed: int = 7
    use_surrogate: bool = True
    use_transfer: bool = True
    num_populations: int = 3
    migration_interval: int = 2
    migration_size: int = 1
    archive_injection_size: int = 1
    structure_bonus_weight: float = 0.12
    novelty_bonus_weight: float = 0.08
    semantic_trials: int = 6
    semantic_target_distance: float = 0.12
    semantic_distance_tolerance: float = 0.04
    late_stage_single_tree_rate: float = 0.55
    qd_num_cells: int = 24
    qd_cell_capacity: int = 2
    surrogate_ensemble_size: int = 5
    surrogate_bootstrap_ratio: float = 0.8
    confirm_eval_quota: int = 1
    qd_gap_weight: float = 0.35
    qd_novelty_weight: float = 0.15
    qd_risk_weight: float = 0.18
    qd_complexity_weight: float = 0.10
    robust_std_weight: float = 0.20
    simplify_semantic_eps: float = 0.02
    use_auto_concepts: bool = False
    concept_refresh_interval: int = 5


class TLSAMPMOGP:
    def __init__(self, evaluator: Any, config: TLMPMOConfig):
        self.evaluator = evaluator
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        random.seed(config.random_seed)
        self.reference_states = evaluator.phenotype_extractor.reference_states
        self.concept_library = ConceptLibrary()
        self.tree_factory = GrammarGuidedTreeFactory(config.max_tree_depth, self.concept_library)
        self.simplifier = SymbolicSimplifier(self.tree_factory)
        self.surrogate = EnsembleMultiOutputGPSurrogate(
            ensemble_size=config.surrogate_ensemble_size,
            bootstrap_ratio=config.surrogate_bootstrap_ratio,
            seed=config.random_seed,
        )
        self.selector = EHVISelector(seed=config.random_seed)
        self.acquisition = RobustQDAcquisition(config, self.selector)
        self.qd_archive = QDCVTArchive(
            num_cells=config.qd_num_cells,
            cell_capacity=config.qd_cell_capacity,
            descriptor_dim=3,
            seed=config.random_seed,
        )
        self.archive: List[PolicyIndividual] = []
        self.policy_stats: Dict[str, PolicyStats] = {}
        self.history: List[Dict[str, Any]] = []
        self.current_generation = 0
        self.active_max_depth = config.max_tree_depth
        self.shortage_probe_states = [self._probe_state(t, no, nd) for t in SPATIAL_PROBE_TIMES for no, nd in SPATIAL_PROBE_ZONES if no >= nd]
        self.slack_probe_states = [self._probe_state(t, no, nd) for t in SPATIAL_PROBE_TIMES for no, nd in SPATIAL_PROBE_ZONES if no < nd]
        self.temporal_probe_states = [self._probe_state(t, *TEMPORAL_PROBE_ZONE) for t in np.linspace(0.05, 0.95, 7)]

    def _progress(self) -> float:
        return float(self.current_generation / max(1, self.config.generations))

    def _scheduled_depth_limit(self) -> int:
        progress = self._progress()
        if progress < 0.4:
            return max(2, self.config.max_tree_depth)
        if progress < 0.8:
            return max(2, self.config.max_tree_depth - 1)
        return max(2, self.config.max_tree_depth - 1)

    def _set_active_depth_limit(self) -> None:
        self.active_max_depth = self._scheduled_depth_limit()
        self.tree_factory.max_depth = self.active_max_depth

    def _role_bounds(self, role: str) -> Tuple[float, float]:
        if role == "surge":
            return 0.5, 3.0
        return 0.0, float(getattr(CONFIG, "MAX_SUBSIDY", 10.0))

    def _probe_state(self, t: float, no: float, nd: float) -> Dict[str, float]:
        no = float(no)
        nd = float(max(nd, 1e-6))
        return {"t": float(t), "no": no, "nd": nd, "sd": no / nd}

    def _tree_output(self, tree: GPNode, state: Dict[str, float], role: str) -> float:
        ref = np.asarray([state["no"]], dtype=float)
        val = tree.evaluate({"t": state["t"], "no": ref, "nd": np.asarray([state["nd"]]), "sd": np.asarray([state["sd"]])})
        out = float(np.ravel(val)[0])
        lo, hi = self._role_bounds(role)
        return float(np.clip(out, lo, hi))

    def _mean_tree_output(self, tree: GPNode, states: Sequence[Dict[str, float]], role: str) -> float:
        if not states:
            return 0.0
        return float(np.mean([self._tree_output(tree, state, role) for state in states]))

    def _tree_semantics(self, tree: GPNode, role: str) -> np.ndarray:
        vals = [self._tree_output(tree, state, role) for state in self.reference_states]
        return np.asarray(vals, dtype=float)

    def _semantic_distance(self, a: GPNode, b: GPNode, role: str) -> float:
        va = self._tree_semantics(a, role)
        vb = self._tree_semantics(b, role)
        if va.size == 0:
            return 0.0
        return float(np.linalg.norm(va - vb) / np.sqrt(va.size))

    def _spatial_response(self, tree: GPNode, role: str) -> float:
        vals = []
        for t in SPATIAL_PROBE_TIMES:
            samples = [self._tree_output(tree, self._probe_state(t, no, nd), role) for no, nd in SPATIAL_PROBE_ZONES]
            vals.append(float(np.std(samples)))
        return float(np.mean(vals))

    def _temporal_response(self, tree: GPNode, role: str) -> float:
        no, nd = TEMPORAL_PROBE_ZONE
        samples = [self._tree_output(tree, self._probe_state(t, no, nd), role) for t in np.linspace(0.05, 0.95, 9)]
        return float(np.std(samples))

    def _annotate_structure(self, individual: PolicyIndividual) -> None:
        surge_vars = individual.surge_tree.variable_names()
        subsidy_vars = individual.subsidy_tree.variable_names()
        surge_depth = individual.surge_tree.max_depth()
        subsidy_depth = individual.subsidy_tree.max_depth()
        surge_size = individual.surge_tree.node_count()
        subsidy_size = individual.subsidy_tree.node_count()
        active_concepts = self.concept_library.count_matches(individual.surge_tree, "surge") + self.concept_library.count_matches(individual.subsidy_tree, "subsidy")
        surge_spatial = self._spatial_response(individual.surge_tree, "surge")
        subsidy_spatial = self._spatial_response(individual.subsidy_tree, "subsidy")
        surge_temporal = self._temporal_response(individual.surge_tree, "surge")
        subsidy_temporal = self._temporal_response(individual.subsidy_tree, "subsidy")
        structure_score = (
            0.22 * len(surge_vars & set(SPATIAL_VARS))
            + 0.18 * len(subsidy_vars & set(SPATIAL_VARS))
            + 0.15 * float("t" in surge_vars or "t" in subsidy_vars)
            + 0.18 * np.tanh(surge_spatial + subsidy_spatial)
            + 0.14 * np.tanh(surge_temporal + subsidy_temporal)
            + 0.08 * min(4, active_concepts)
            - 0.03 * max(0, surge_depth + subsidy_depth - 2 * self.active_max_depth)
            - 0.01 * max(0, surge_size + subsidy_size - 14)
        )
        individual.metadata.update(
            {
                "tree_depth": int(max(surge_depth, subsidy_depth)),
                "tree_size": int(surge_size + subsidy_size),
                "active_concepts": int(active_concepts),
                "structure_score": float(structure_score),
            }
        )

    def _annotate_descriptor(self, individual: PolicyIndividual) -> None:
        surge_short = self._mean_tree_output(individual.surge_tree, self.shortage_probe_states, "surge")
        surge_slack = self._mean_tree_output(individual.surge_tree, self.slack_probe_states, "surge")
        subsidy_short = self._mean_tree_output(individual.subsidy_tree, self.shortage_probe_states, "subsidy")
        subsidy_slack = self._mean_tree_output(individual.subsidy_tree, self.slack_probe_states, "subsidy")
        temporal_strength = self._temporal_response(individual.surge_tree, "surge") + self._temporal_response(individual.subsidy_tree, "subsidy")
        descriptor = np.asarray(
            [
                np.clip((surge_short - surge_slack + 2.5) / 5.0, 0.0, 1.0),
                np.clip((subsidy_short - subsidy_slack + 4.0) / 8.0, 0.0, 1.0),
                np.clip(temporal_strength / 2.0, 0.0, 1.0),
            ],
            dtype=float,
        )
        cell_id = self.qd_archive.assign_cell(descriptor)
        individual.metadata["qd_descriptor"] = descriptor.tolist()
        individual.metadata["qd_cell_id"] = int(cell_id)

    def _feature_vector(self, individual: PolicyIndividual) -> np.ndarray:
        phenotype = np.asarray(self.evaluator.phenotype_extractor.extract(individual), dtype=float)
        descriptor = np.asarray(individual.metadata["qd_descriptor"], dtype=float)
        structure = np.asarray(
            [
                float(individual.metadata.get("structure_score", 0.0)),
                float(individual.metadata.get("active_concepts", 0)),
                float(individual.metadata.get("tree_depth", 0)),
                float(individual.metadata.get("tree_size", 0)),
            ],
            dtype=float,
        )
        return np.concatenate([phenotype, descriptor, structure], axis=0)

    def _annotate_complexity(self, individual: PolicyIndividual) -> PolicyIndividual:
        self._annotate_structure(individual)
        self._annotate_descriptor(individual)
        individual.metadata["uid"] = _uid_of(individual)
        return individual

    def _simplify_policy(self, individual: PolicyIndividual) -> PolicyIndividual:
        simplified = self.simplifier.simplify_policy(individual)
        return self._annotate_complexity(simplified)

    def _random_individual(self) -> PolicyIndividual:
        individual = PolicyIndividual(
            surge_tree=self.tree_factory.random_tree("surge", force_function=True),
            subsidy_tree=self.tree_factory.random_tree("subsidy", force_function=True),
        )
        return self._simplify_policy(individual)

    def _archive_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.policy_stats:
            return np.empty((0, 0), dtype=float), np.empty((0, 0), dtype=float)
        X = np.asarray([stats.feature_vector for stats in self.policy_stats.values()], dtype=float)
        Y = np.asarray([stats.fitness_mean for stats in self.policy_stats.values()], dtype=float)
        return X, Y

    def _fit_surrogate(self) -> bool:
        if not self.config.use_surrogate or len(self.policy_stats) < 6:
            return False
        X, Y = self._archive_arrays()
        self.surrogate.fit(X, Y)
        return True

    def _stats_individual(self, stats: PolicyStats, robust: bool = False) -> PolicyIndividual:
        ind = stats.individual.clone()
        ind.fitness = stats.fitness_mean.copy()
        if robust:
            ind.fitness = stats.fitness_mean - self.config.robust_std_weight * stats.fitness_std
        ind.metadata["fitness_std"] = stats.fitness_std.tolist()
        ind.metadata["eval_count"] = int(stats.eval_count)
        return ind

    def _unique_archive_view(self, robust: bool = False) -> List[PolicyIndividual]:
        return [self._stats_individual(stats, robust=robust) for stats in self.policy_stats.values()]

    def summary_archive(self) -> List[PolicyIndividual]:
        return self._unique_archive_view(robust=False)

    def evaluation_trace_archive(self) -> List[PolicyIndividual]:
        return [ind.clone() for ind in self.archive]

    def _selection_key(self, individual: PolicyIndividual, rank: int, crowd: float) -> Tuple[float, ...]:
        desc = np.asarray(individual.metadata.get("qd_descriptor", np.zeros(3, dtype=float)), dtype=float)
        cell_id = int(individual.metadata.get("qd_cell_id", self.qd_archive.assign_cell(desc)))
        return (
            -rank,
            float(crowd),
            float(individual.metadata.get("structure_score", 0.0)),
            float(self.qd_archive.cell_gap(cell_id)),
            -float(individual.metadata.get("tree_size", 0)),
        )

    def _prepare_parent_pool(self) -> List[PolicyIndividual]:
        pool = self.qd_archive.representatives(self.policy_stats, self.config.robust_std_weight)
        if not pool:
            pool = self._unique_archive_view(robust=False)
        if not pool:
            pool = [self._random_individual() for _ in range(max(4, self.config.population_size))]
        fronts = fast_non_dominated_sort(pool)
        rank_map: Dict[int, int] = {}
        crowd_map: Dict[int, float] = {}
        for rank, front in enumerate(fronts):
            for idx in front:
                rank_map[idx] = rank
            crowd_map.update(crowding_distance(front, pool))
        indexed = [(idx, ind.clone()) for idx, ind in enumerate(pool)]
        indexed.sort(
            key=lambda item: self._selection_key(
                item[1],
                rank_map.get(item[0], len(pool)),
                crowd_map.get(item[0], 0.0),
            ),
            reverse=True,
        )
        return [ind for _, ind in indexed]

    def _tournament_select(self, population: Sequence[PolicyIndividual]) -> PolicyIndividual:
        contenders = random.sample(list(population), k=min(len(population), self.config.tournament_size))
        fronts = fast_non_dominated_sort(contenders)
        rank_map: Dict[int, int] = {}
        crowd_map: Dict[int, float] = {}
        for rank, front in enumerate(fronts):
            for idx in front:
                rank_map[idx] = rank
            crowd_map.update(crowding_distance(front, contenders))
        best_idx = max(
            range(len(contenders)),
            key=lambda idx: self._selection_key(contenders[idx], rank_map.get(idx, len(contenders)), crowd_map.get(idx, 0.0)),
        )
        return contenders[best_idx].clone()

    def _mutation_paths(self, tree: GPNode) -> List[Tuple[Tuple[int, ...], GPNode]]:
        return [(path, node) for path, node in tree.paths()]

    def _semantic_guided_mutate(self, tree: GPNode, role: str) -> GPNode:
        candidates: List[Tuple[float, GPNode]] = []
        for _ in range(max(1, self.config.semantic_trials)):
            path, _ = random.choice(self._mutation_paths(tree))
            proposal = tree.replace(path, self.tree_factory.random_tree(role))
            proposal = self.tree_factory.repair_depth(proposal, role)
            distance = self._semantic_distance(tree, proposal, role)
            score = -abs(distance - self.config.semantic_target_distance)
            candidates.append((score, proposal))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1].clone() if candidates else tree.clone()

    def _depth_limited_mutate(self, tree: GPNode, role: str) -> GPNode:
        if random.random() < self.config.shrink_mutation_rate:
            return self.tree_factory.shrink_mutate(tree, role)
        mutated = self._semantic_guided_mutate(tree, role)
        return self.tree_factory.repair_depth(mutated, role)

    def _depth_limited_crossover(self, left: GPNode, right: GPNode, role: str) -> Tuple[GPNode, GPNode]:
        path_left = random.choice([path for path, _ in left.paths()])
        path_right = random.choice([path for path, _ in right.paths()])
        child_left = left.replace(path_left, right.subtree(path_right))
        child_right = right.replace(path_right, left.subtree(path_left))
        return self.tree_factory.repair_depth(child_left, role), self.tree_factory.repair_depth(child_right, role)

    def _generate_candidates(self) -> List[PolicyIndividual]:
        parents = self._prepare_parent_pool()
        offspring: List[PolicyIndividual] = []
        target = max(self.config.population_size, self.config.real_eval_quota * 6)
        while len(offspring) < target:
            parent_a = self._tournament_select(parents)
            child = parent_a.clone()
            if random.random() < self.config.crossover_rate:
                parent_b = self._tournament_select(parents)
                surge_a, surge_b = self._depth_limited_crossover(parent_a.surge_tree, parent_b.surge_tree, "surge")
                subsidy_a, subsidy_b = self._depth_limited_crossover(parent_a.subsidy_tree, parent_b.subsidy_tree, "subsidy")
                child = PolicyIndividual(surge_tree=surge_a, subsidy_tree=subsidy_a)
                if len(offspring) + 1 < target and random.random() < 0.35:
                    sibling = self._simplify_policy(PolicyIndividual(surge_tree=surge_b, subsidy_tree=subsidy_b))
                    offspring.append(sibling)
            if random.random() < self.config.mutation_rate:
                mutate_both = random.random() > self.config.late_stage_single_tree_rate or self._progress() < 0.65
                child.surge_tree = self._depth_limited_mutate(child.surge_tree, "surge")
                if mutate_both:
                    child.subsidy_tree = self._depth_limited_mutate(child.subsidy_tree, "subsidy")
                elif random.random() < 0.5:
                    child.subsidy_tree = self._depth_limited_mutate(child.subsidy_tree, "subsidy")
            child = self._simplify_policy(child)
            offspring.append(child)
        return offspring[:target]

    def _mean_pareto_points(self) -> np.ndarray:
        archive = self._unique_archive_view(robust=False)
        if not archive:
            return np.empty((0, len(OBJECTIVE_NAMES)), dtype=float)
        front = pareto_front(archive)
        return np.asarray([fitness_of(ind) for ind in front], dtype=float)

    def _confirm_selection(self) -> List[PolicyStats]:
        candidates = list(self.policy_stats.values())
        if not candidates or self.config.confirm_eval_quota <= 0:
            return []
        ranked = sorted(
            candidates,
            key=lambda stats: (
                float(np.mean(stats.fitness_std)),
                float(stats.individual.metadata.get("warm_start_gate_score", 0.0)),
                -stats.eval_count,
            ),
            reverse=True,
        )
        return ranked[: self.config.confirm_eval_quota]

    def _select_real_eval_batches(self, candidates: Sequence[PolicyIndividual]) -> Tuple[List[PolicyIndividual], List[PolicyStats]]:
        new_quota, _ = _split_budget(self.config.real_eval_quota, self.config.confirm_eval_quota)
        confirm_batch = self._confirm_selection()
        if not candidates:
            return [], confirm_batch
        if not self.config.use_surrogate or len(self.policy_stats) < 6:
            shuffled = list(candidates)
            random.shuffle(shuffled)
            return shuffled[:new_quota], confirm_batch
        features = np.asarray([self._feature_vector(ind) for ind in candidates], dtype=float)
        prediction = self.surrogate.predict(features)
        pareto_points = self._mean_pareto_points()
        scores = self.acquisition.score(candidates, prediction, self.qd_archive, self.policy_stats, pareto_points)
        order = np.argsort(scores)[::-1]
        selected = [candidates[idx].clone() for idx in order[:new_quota]]
        return selected, confirm_batch

    def _register_evaluation(self, individual: PolicyIndividual) -> None:
        individual = self._annotate_complexity(individual)
        uid = individual.metadata["uid"]
        descriptor = np.asarray(individual.metadata["qd_descriptor"], dtype=float)
        phenotype = np.asarray(individual.metadata.get("phenotype", self.evaluator.phenotype_extractor.extract(individual)), dtype=float)
        feature_vector = self._feature_vector(individual)
        cell_id = int(individual.metadata["qd_cell_id"])
        if uid not in self.policy_stats:
            stats = PolicyStats(
                uid=uid,
                individual=individual.clone(),
                descriptor=descriptor.copy(),
                phenotype=phenotype.copy(),
                feature_vector=feature_vector.copy(),
                fitness_mean=np.asarray(individual.fitness, dtype=float).copy(),
                fitness_m2=np.zeros_like(np.asarray(individual.fitness, dtype=float)),
                eval_count=0,
                cell_id=cell_id,
            )
            self.policy_stats[uid] = stats
        self.policy_stats[uid].cell_id = cell_id
        self.policy_stats[uid].update(individual, descriptor, phenotype, feature_vector)
        self.qd_archive.insert_or_update(self.policy_stats[uid], self.policy_stats, self.config.robust_std_weight)
        stored = individual.clone()
        stored.metadata["policy_uid"] = uid
        stored.metadata["eval_count_for_uid"] = int(self.policy_stats[uid].eval_count)
        self.archive.append(stored)

    def _evaluate_new_candidates(self, candidates: Sequence[PolicyIndividual]) -> None:
        for individual in candidates:
            fitness = np.asarray(self.evaluator.evaluate(individual), dtype=float)
            individual.fitness = fitness.copy()
            individual.evaluated = True
            self._register_evaluation(individual)

    def _confirm_candidates(self, stats_batch: Sequence[PolicyStats]) -> int:
        count = 0
        for stats in stats_batch:
            candidate = stats.individual.clone()
            force_seed = self.config.random_seed + self.current_generation * 1000 + count + 1
            fitness = np.asarray(
                self.evaluator.evaluate(
                    candidate,
                    force_seed=force_seed,
                    transfer_override=False,
                    record_snapshot=False,
                ),
                dtype=float,
            )
            candidate.fitness = fitness.copy()
            candidate.evaluated = True
            candidate.metadata["confirmatory_eval"] = True
            self._register_evaluation(candidate)
            count += 1
        return count

    def _initialize_qd_archive(self) -> None:
        initial = [self._random_individual() for _ in range(max(self.config.population_size, self.config.real_eval_quota * 2))]
        quota = min(len(initial), max(self.config.real_eval_quota * 2, 6))
        self._evaluate_new_candidates(initial[:quota])

    def _refresh_concepts_if_needed(self) -> None:
        if self.current_generation <= 0:
            return
        if self.current_generation % max(1, self.config.concept_refresh_interval) != 0:
            return
        self.concept_library.maybe_refresh(self.summary_archive(), self.config.use_auto_concepts)

    def _update_history(self, generation: int, confirm_count: int) -> None:
        archive = self.summary_archive()
        fits = np.asarray([fitness_of(ind) for ind in archive], dtype=float) if archive else np.empty((0, len(OBJECTIVE_NAMES)))
        hv = _normalized_hv(fits, fits, num_samples=1024, rng=self.rng) if len(fits) >= 2 else 0.0
        pareto = pareto_front(archive) if archive else []
        mean_stds = np.asarray([stats.fitness_std for stats in self.policy_stats.values()], dtype=float)
        self.history.append(
            {
                "generation": generation,
                "hypervolume": float(hv),
                "pareto_size": len(pareto),
                "archive_size": len(archive),
                "raw_eval_count": len(self.archive),
                "unique_policies": len(self.policy_stats),
                "qd_occupancy": self.qd_archive.occupancy(),
                "confirm_evals": int(confirm_count),
                "mean_profit_std": float(np.mean(mean_stds[:, 0])) if mean_stds.size else 0.0,
                "mean_efficiency_std": float(np.mean(mean_stds[:, 1])) if mean_stds.size else 0.0,
                "mean_fairness_std": float(np.mean(mean_stds[:, 2])) if mean_stds.size else 0.0,
                "concept_library_size": int(self.concept_library.size()),
            }
        )

    def run(self) -> List[PolicyIndividual]:
        self._set_active_depth_limit()
        self._initialize_qd_archive()
        self._fit_surrogate()
        self._update_history(0, 0)
        for generation in range(1, self.config.generations + 1):
            self.current_generation = generation
            self._set_active_depth_limit()
            self._refresh_concepts_if_needed()
            self._fit_surrogate()
            candidates = self._generate_candidates()
            new_batch, confirm_batch = self._select_real_eval_batches(candidates)
            self._evaluate_new_candidates(new_batch)
            confirm_count = self._confirm_candidates(confirm_batch)
            self._fit_surrogate()
            self._update_history(generation, confirm_count)
        return pareto_front(self.summary_archive())
