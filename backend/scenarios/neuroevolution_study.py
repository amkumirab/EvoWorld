"""Controlled neuroevolution ablation framework (EvoWorld V3.1.3 Stage B / Phase 5).

Implements controlled multi-seed paired experimental comparisons across:
- Core ablation ladder (A through F): initialization, recurrence, persistent memory,
  connection evolution, and extended 24-input sensory vectors.
- Mechanistic controls: rule-based reference, neural mutation disabled, connection
  mutation disabled, frozen brain+body, and physical mutation disabled.
- Factorial interaction conditions: random init with full recurrent/memory/extended
  architecture, and behavior-informed feedforward with extended sensing.

Design invariants:
1. Seed-level replication ONLY: each paired simulation seed produces one independent
   observation per group; within-simulation organisms and within-benchmark clones are
   never treated as independent statistical replicates.
2. Extinct and zero-population runs are retained cleanly in every summary and paired
   contrast (never filtered out).
3. Paired initialization parity is verified directly across groups per seed for terrain,
   initial food distribution, and founder physical genomes.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
import uuid
import zlib
import numpy as np

from ..persistence.paths import data_root
from ..analytics.scientific import (
    compute_behavioral_diversity,
    compute_neural_complexity_summary,
    compute_selection_pressure_analysis,
    paired_statistical_comparison,
)
from ..analytics.statistics import SeedLeakageError, SeedPartitionPolicy
from ..engine.config import (
    AnalyticsConfig,
    BehaviorConfig,
    EnvironmentConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from ..engine.genetics import GENE_NAMES
from ..engine.simulation import SimulationEngine
from ..persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from .experiment_runner import _t_critical_95
from .generation_benchmark import evaluate_archived_generations
from . import research_runner as rr

ABLATION_COMPATIBILITY_TAG = "evoworld_ablation_v1"
ABLATION_CHECKPOINT_FORMAT = "evoworld_ablation_cp_v1"
HISTORICAL_VERIFIABLE_ABLATION_VERSIONS = rr.HISTORICAL_VERIFIABLE_CODE_VERSIONS
LEGACY_UNVERIFIABLE_ABLATION_VERSIONS = rr.LEGACY_UNVERIFIABLE_CODE_VERSIONS
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_STUDY_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _default_ablation_root() -> Path:
    root = data_root() / "ablation_studies"
    root.mkdir(parents=True, exist_ok=True)
    return root


def extract_energy_residual(ledger: dict[str, Any]) -> float:
    """Strictly read and validate finite full-precision energy_residual from last_energy_ledger."""
    if not isinstance(ledger, dict) or "energy_residual" not in ledger:
        raise RuntimeError(
            "Missing required 'energy_residual' key in world.last_energy_ledger; refusing to silently report 0.0."
        )
    val = float(ledger["energy_residual"])
    if not math.isfinite(val):
        raise RuntimeError(f"Non-finite 'energy_residual' encountered in world.last_energy_ledger: {val}")
    return val


@dataclass(frozen=True)
class AblationGroupSpec:
    """Declarative specification for one experimental condition or control group."""

    group_id: str
    short_label: str
    name: str
    category: str  # "core" | "control" | "factorial"
    brain_mode: str  # "neural" | "rule_based"
    architecture: str  # "feedforward" | "recurrent"
    init_mode: str  # "random" | "behavior_informed"
    sensory_mode: str  # "standard" | "extended"
    memory_size: int
    connection_evolution: bool
    initial_connection_density: float
    physical_mutation_enabled: bool
    neural_mutation_enabled: bool
    connection_mutation_enabled: bool
    hidden_size: int
    description: str
    hypothesis: str


_STUDY_GROUPS: dict[str, AblationGroupSpec] = {
    "A_random_feedforward": AblationGroupSpec(
        group_id="A_random_feedforward",
        short_label="A",
        name="A. Random Feedforward",
        category="core",
        brain_mode="neural",
        architecture="feedforward",
        init_mode="random",
        sensory_mode="standard",
        memory_size=0,
        connection_evolution=False,
        initial_connection_density=0.85,
        physical_mutation_enabled=True,
        neural_mutation_enabled=True,
        connection_mutation_enabled=False,
        hidden_size=12,
        description="Pure zero-mean random MLP weights, feedforward pass, standard 18 local sensors.",
        hypothesis="Random initial controllers face severe early foraging/starvation bottlenecks.",
    ),
    "B_informed_feedforward": AblationGroupSpec(
        group_id="B_informed_feedforward",
        short_label="B",
        name="B. Behavior-Informed Feedforward",
        category="core",
        brain_mode="neural",
        architecture="feedforward",
        init_mode="behavior_informed",
        sensory_mode="standard",
        memory_size=0,
        connection_evolution=False,
        initial_connection_density=0.85,
        physical_mutation_enabled=True,
        neural_mutation_enabled=True,
        connection_mutation_enabled=False,
        hidden_size=12,
        description="Documented weak sensorimotor prior weights with feedforward MLP and 18 standard sensors.",
        hypothesis="Isolates the contribution of behavior-informed weight initialization vs pure random init.",
    ),
    "C_informed_recurrent_no_mem": AblationGroupSpec(
        group_id="C_informed_recurrent_no_mem",
        short_label="C",
        name="C. Behavior-Informed Recurrent (No Memory)",
        category="core",
        brain_mode="neural",
        architecture="recurrent",
        init_mode="behavior_informed",
        sensory_mode="standard",
        memory_size=0,
        connection_evolution=False,
        initial_connection_density=0.85,
        physical_mutation_enabled=True,
        neural_mutation_enabled=True,
        connection_mutation_enabled=False,
        hidden_size=12,
        description="Elman hidden-state recurrence without separate persistent internal memory slots.",
        hypothesis="Isolates hidden recurrent state dynamics relative to feedforward Group B.",
    ),
    "D_informed_recurrent_mem": AblationGroupSpec(
        group_id="D_informed_recurrent_mem",
        short_label="D",
        name="D. Behavior-Informed Recurrent + Memory",
        category="core",
        brain_mode="neural",
        architecture="recurrent",
        init_mode="behavior_informed",
        sensory_mode="standard",
        memory_size=3,
        connection_evolution=False,
        initial_connection_density=0.85,
        physical_mutation_enabled=True,
        neural_mutation_enabled=True,
        connection_mutation_enabled=False,
        hidden_size=12,
        description="Elman recurrence plus 3 persistent gene-gated within-lifetime memory channels.",
        hypothesis="Isolates persistent internal memory channels relative to Group C.",
    ),
    "E_informed_recurrent_mem_conn": AblationGroupSpec(
        group_id="E_informed_recurrent_mem_conn",
        short_label="E",
        name="E. Recurrent + Memory + Connection Evolution",
        category="core",
        brain_mode="neural",
        architecture="recurrent",
        init_mode="behavior_informed",
        sensory_mode="standard",
        memory_size=3,
        connection_evolution=True,
        initial_connection_density=0.75,
        physical_mutation_enabled=True,
        neural_mutation_enabled=True,
        connection_mutation_enabled=True,
        hidden_size=12,
        description="Group D plus evolvable binary synapse masks modulating metabolic connectivity cost.",
        hypothesis="Isolates evolvable structural pruning/growth relative to dense Group D.",
    ),
    "F_informed_recurrent_mem_conn_ext": AblationGroupSpec(
        group_id="F_informed_recurrent_mem_conn_ext",
        short_label="F",
        name="F. Full + Extended Sensory Inputs (24-in)",
        category="core",
        brain_mode="neural",
        architecture="recurrent",
        init_mode="behavior_informed",
        sensory_mode="extended",
        memory_size=3,
        connection_evolution=True,
        initial_connection_density=0.75,
        physical_mutation_enabled=True,
        neural_mutation_enabled=True,
        connection_mutation_enabled=True,
        hidden_size=12,
        description="Group E expanded with 24 extended sensors (hazard feelers, food memory vector, crowding).",
        hypothesis="Isolates extended sensory perception relative to standard 18-input Group E.",
    ),
    "CTRL_rule_based_reference": AblationGroupSpec(
        group_id="CTRL_rule_based_reference",
        short_label="RB",
        name="Control: Rule-Based Reference",
        category="control",
        brain_mode="rule_based",
        architecture="feedforward",
        init_mode="random",
        sensory_mode="standard",
        memory_size=0,
        connection_evolution=False,
        initial_connection_density=0.85,
        physical_mutation_enabled=True,
        neural_mutation_enabled=False,
        connection_mutation_enabled=False,
        hidden_size=12,
        description="Handcrafted deterministic rule-based controller with identical physical genetics & ecology.",
        hypothesis="Non-neural ecological reference benchmark sharing exact initial physical founders.",
    ),
    "CTRL_neural_mutation_disabled": AblationGroupSpec(
        group_id="CTRL_neural_mutation_disabled",
        short_label="C-NoNM",
        name="Control: Neural Mutation Disabled (Full Arch)",
        category="control",
        brain_mode="neural",
        architecture="recurrent",
        init_mode="behavior_informed",
        sensory_mode="extended",
        memory_size=3,
        connection_evolution=True,
        initial_connection_density=0.75,
        physical_mutation_enabled=True,
        neural_mutation_enabled=False,
        connection_mutation_enabled=False,
        hidden_size=12,
        description="Full Group F topology with neural & connection mutation rates pinned to 0.0 (physical mutates).",
        hypothesis="Measures how much of Group F outcome comes from initial/physical evolution without new brain mutations.",
    ),
    "CTRL_connection_mutation_disabled": AblationGroupSpec(
        group_id="CTRL_connection_mutation_disabled",
        short_label="C-NoCM",
        name="Control: Connection Mutation Disabled (Group E)",
        category="control",
        brain_mode="neural",
        architecture="recurrent",
        init_mode="behavior_informed",
        sensory_mode="standard",
        memory_size=3,
        connection_evolution=True,
        initial_connection_density=0.75,
        physical_mutation_enabled=True,
        neural_mutation_enabled=True,
        connection_mutation_enabled=False,
        hidden_size=12,
        description="Group E sparse mask topology with connection_mutation_rate=0.0 (synaptic weights still evolve).",
        hypothesis="Separates sparse initial connectivity from ongoing topological mask mutation.",
    ),
    "CTRL_frozen_brain_and_body": AblationGroupSpec(
        group_id="CTRL_frozen_brain_and_body",
        short_label="C-Frz",
        name="Control: Frozen Inherited Brain & Body",
        category="control",
        brain_mode="neural",
        architecture="recurrent",
        init_mode="behavior_informed",
        sensory_mode="extended",
        memory_size=3,
        connection_evolution=True,
        initial_connection_density=0.75,
        physical_mutation_enabled=False,
        neural_mutation_enabled=False,
        connection_mutation_enabled=False,
        hidden_size=12,
        description="Exact clonal inheritance of initial brain+body (all mutation rates 0.0; standing variation sorting only).",
        hypothesis="Null control with zero de novo genetic or synaptic innovation after tick 0.",
    ),
    "CTRL_physical_mutation_disabled": AblationGroupSpec(
        group_id="CTRL_physical_mutation_disabled",
        short_label="C-NoPM",
        name="Control: Physical Mutation Disabled (Neural Evolves)",
        category="control",
        brain_mode="neural",
        architecture="recurrent",
        init_mode="behavior_informed",
        sensory_mode="extended",
        memory_size=3,
        connection_evolution=True,
        initial_connection_density=0.75,
        physical_mutation_enabled=False,
        neural_mutation_enabled=True,
        connection_mutation_enabled=True,
        hidden_size=12,
        description="Freezes physical genome mutation_rate=0.0 while synaptic weights & topology continue mutating.",
        hypothesis="Isolates pure inherited neuroevolution on fixed founder physical morphologies.",
    ),
    "FACT_random_recurrent_mem_ext": AblationGroupSpec(
        group_id="FACT_random_recurrent_mem_ext",
        short_label="F-Rnd",
        name="Factorial: Random Init + Full Recurrent/Ext",
        category="factorial",
        brain_mode="neural",
        architecture="recurrent",
        init_mode="random",
        sensory_mode="extended",
        memory_size=3,
        connection_evolution=True,
        initial_connection_density=0.75,
        physical_mutation_enabled=True,
        neural_mutation_enabled=True,
        connection_mutation_enabled=True,
        hidden_size=12,
        description="Full recurrent+memory+conn+24-in architecture initialized purely randomly without priors.",
        hypothesis="Tests Init x Architecture/Sensing interaction (whether complexity helps without informed init).",
    ),
    "FACT_informed_feedforward_ext": AblationGroupSpec(
        group_id="FACT_informed_feedforward_ext",
        short_label="B-Ext",
        name="Factorial: Informed Feedforward + Extended (24-in)",
        category="factorial",
        brain_mode="neural",
        architecture="feedforward",
        init_mode="behavior_informed",
        sensory_mode="extended",
        memory_size=0,
        connection_evolution=False,
        initial_connection_density=0.85,
        physical_mutation_enabled=True,
        neural_mutation_enabled=True,
        connection_mutation_enabled=False,
        hidden_size=12,
        description="Feedforward MLP with behavior-informed weights and extended 24-input sensing (no recurrence/memory).",
        hypothesis="Tests Recurrence x Extended Sensing interaction vs Group B and Group F.",
    ),
}


_CORE_AND_CTRL_DEFAULT = [
    "A_random_feedforward",
    "B_informed_feedforward",
    "C_informed_recurrent_no_mem",
    "D_informed_recurrent_mem",
    "E_informed_recurrent_mem_conn",
    "F_informed_recurrent_mem_conn_ext",
    "CTRL_rule_based_reference",
    "CTRL_neural_mutation_disabled",
    "CTRL_frozen_brain_and_body",
    "CTRL_physical_mutation_disabled",
]

_STUDY_PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "profile": "smoke",
        "label": "Smoke Sanity Check",
        "seeds": [42, 101],
        "max_ticks": 120,
        "population_size": 36,
        "eval_seeds": [9101, 9202],
        "eval_max_ticks": 50,
        "group_ids": [
            "A_random_feedforward",
            "B_informed_feedforward",
            "D_informed_recurrent_mem",
            "F_informed_recurrent_mem_conn_ext",
            "CTRL_frozen_brain_and_body",
            "CTRL_rule_based_reference",
        ],
        "evidence_level": "smoke_sanity_check_only",
        "interpretation_warning": "Smoke check verifies code execution and invariance only; zero inferential statistical power.",
    },
    "pilot": {
        "profile": "pilot",
        "label": "Controlled Neuroevolution Pilot Study (8 Paired Seeds)",
        "seeds": [42, 101, 202, 303, 404, 505, 606, 707],
        "max_ticks": 450,
        "population_size": 56,
        "eval_seeds": [9101, 9202],
        "eval_max_ticks": 85,
        "group_ids": [
            *_CORE_AND_CTRL_DEFAULT,
            "CTRL_connection_mutation_disabled",
            "FACT_random_recurrent_mem_ext",
            "FACT_informed_feedforward_ext",
        ],
        "evidence_level": "pilot_exploratory_not_confirmatory",
        "interpretation_warning": (
            "Pilot study (8 paired seeds) provides exploratory directional estimates only and must NOT be "
            "treated as strong statistical confirmation."
        ),
    },
    "full": {
        "profile": "full",
        "label": "Full Controlled Neuroevolution Study (20 Paired Seeds)",
        "seeds": [
            42, 101, 202, 303, 404, 505, 606, 707, 808, 909,
            1010, 1111, 1212, 1313, 1414, 1515, 1616, 1717, 1818, 1919,
        ],
        "max_ticks": 1000,
        "population_size": 80,
        "eval_seeds": [9101, 9202, 9303],
        "eval_max_ticks": 110,
        "group_ids": list(_STUDY_GROUPS.keys()),
        "evidence_level": "full_multi_seed_research_study",
        "interpretation_warning": (
            "Multi-seed paired comparison (n=20) measures outcomes inside EvoWorld's simplified ecological rules "
            "without within-lifetime synaptic plasticity; results remain contingent on ecology, sample bounds, and trial arenas."
        ),
    },
}


_CORE_SUMMARY_METRICS = (
    "final_population",
    "mean_population",
    "total_births",
    "historical_max_generation",
    "genetic_diversity",
    "neural_diversity",
    "behavioral_entropy",
    "avg_energy",
    "early_composite_score",
    "late_composite_score",
    "composite_improvement_delta",
    "early_unseen_score",
    "late_unseen_score",
    "unseen_improvement_delta",
)

_PAIRED_COMPARE_METRICS = (
    "final_population",
    "total_births",
    "historical_max_generation",
    "genetic_diversity",
    "behavioral_entropy",
    "late_composite_score",
    "composite_improvement_delta",
    "late_unseen_score",
    "unseen_improvement_delta",
)


def get_ablation_group_specs() -> dict[str, dict[str, Any]]:
    """Return serializable dictionary of all ablation, control, and factorial group definitions."""
    return {gid: asdict(spec) for gid, spec in _STUDY_GROUPS.items()}


def get_study_profiles() -> dict[str, dict[str, Any]]:
    """Return copy of named ablation study profiles (`smoke`, `pilot`, `full`)."""
    return {k: json.loads(json.dumps(v)) for k, v in _STUDY_PROFILES.items()}


def build_ablation_base_config(population_size: int = 56) -> SimulationConfig:
    """Build standardized shared ecological configuration held constant across all ablation conditions."""
    pop = max(12, int(population_size))
    pred = max(2, int(round(pop * 0.10)))
    omni = max(2, int(round(pop * 0.16)))
    herb = max(6, pop - pred - omni)
    max_pop = max(240, pop * 5)
    soft_cap = max(160, int(round(pop * 3.4)))
    init_food = max(80, int(round(pop * 3.8)))
    max_food = max(180, int(round(pop * 7.2)))

    return SimulationConfig(
        seed=42,
        fixed_dt=1.0,
        world=WorldConfig(
            width=1280.0,
            height=840.0,
            grid_cell_size=60.0,
            initial_population=herb,
            initial_omnivores=omni,
            initial_predators=pred,
            max_population=max_pop,
            carrying_capacity_soft=soft_cap,
            initial_food=init_food,
            max_food=max_food,
            food_regeneration_rate=max(1.2, round(pop * 0.042, 3)),
            food_energy_value=32.0,
            carnivore_predation_efficiency=0.78,
            carrion_enabled=True,
        ),
        evolution=EvolutionConfig(
            reproduction_mode="asexual",
            mutation_rate=0.18,
            mutation_strength=0.12,
            neural_mutation_rate=0.18,
            neural_mutation_strength=0.12,
            connection_mutation_rate=0.03,
            maturity_age=55,
            reproduction_cooldown=45,
            reproduction_overhead_cost=6.0,
        ),
        environment=EnvironmentConfig(
            terrain_enabled=True,
            water_coverage=0.08,
            fertile_coverage=0.25,
            hazard_coverage=0.03,
            base_temperature=20.0,
            temperature_variance=6.5,
            day_night_cycle_enabled=True,
            seasonal_cycle_enabled=True,
        ),
        analytics=AnalyticsConfig(
            sample_interval_ticks=20,
            max_history_points=600,
            max_dead_records=2000,
            archive_representative_per_gen=4,
            archive_elite_per_gen=2,
        ),
    )


def configure_group_simulation(
    base_cfg: SimulationConfig,
    group_id: str,
    seed: int,
) -> SimulationConfig:
    """Create a validated SimulationConfig for a specific ablation/control group & paired seed."""
    spec = _STUDY_GROUPS.get(group_id)
    if spec is None:
        raise ValueError(f"Unknown ablation group '{group_id}'")

    cfg = base_cfg.model_copy(deep=True)
    cfg.seed = int(seed)
    cfg.behavior = BehaviorConfig(
        brain_mode=spec.brain_mode,  # type: ignore[arg-type]
        enable_food_memory=True,
    )
    cfg.neural = NeuralConfig(
        architecture=spec.architecture,  # type: ignore[arg-type]
        sensory_mode=spec.sensory_mode,  # type: ignore[arg-type]
        motor_mode="cartesian",
        hidden_size=spec.hidden_size,
        memory_size=spec.memory_size,
        connection_evolution=spec.connection_evolution,
        initial_connection_density=spec.initial_connection_density,
        init_mode=spec.init_mode,  # type: ignore[arg-type]
        weight_init_std=0.5,
        neural_metabolic_cost=0.008,
    )
    cfg.evolution.mutation_rate = 0.18 if spec.physical_mutation_enabled else 0.0
    cfg.evolution.mutation_strength = 0.12 if spec.physical_mutation_enabled else 0.0
    cfg.evolution.neural_mutation_rate = 0.18 if spec.neural_mutation_enabled else 0.0
    cfg.evolution.neural_mutation_strength = 0.12 if spec.neural_mutation_enabled else 0.0
    cfg.evolution.connection_mutation_rate = 0.03 if spec.connection_mutation_enabled else 0.0
    return cfg


def _founder_physical_fingerprint(engine: SimulationEngine) -> dict[str, str]:
    """Compute per-aspect SHA-256 digests over tick-0 terrain, environment, food, and physical founder state."""
    w = engine.world
    env = w.env

    def _h(obj: Any) -> str:
        return hashlib.sha256(
            json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()

    terrain_digest = _h(
        {
            "rows": env.rows,
            "cols": env.cols,
            "tile_size": float(env.tile_size),
            "terrain": env.terrain.tolist(),
            "fertility": np.round(env.fertility, 10).tolist(),
            "local_temp_offset": np.round(env.local_temp_offset, 10).tolist(),
        }
    )
    environment_digest = _h(
        {
            "env_cfg": engine.config.environment.model_dump(mode="json"),
            "ambient_temperature": float(env.ambient_temperature),
            "daylight": float(env.daylight),
            "season_phase": float(env.season_phase),
            "food_multiplier": float(env.food_multiplier),
            "global_temp_shift": float(env.global_temp_shift),
            "crowding_factor": float(env.crowding_factor),
        }
    )
    food_digest = _h(
        [
            (int(f.id), round(float(f.x), 8), round(float(f.y), 8), round(float(f.energy), 8), str(f.kind))
            for f in env.foods
        ]
    )
    positions_digest = _h(
        [
            (
                int(o.id),
                round(float(o.x), 8),
                round(float(o.y), 8),
                round(float(o.vx), 8),
                round(float(o.vy), 8),
                round(float(o.explore_angle), 8),
                str(o.strain_id),
                str(o.phenotype.role),
            )
            for o in w.organisms
        ]
    )
    energy_digest = _h(
        [
            (
                int(o.id),
                round(float(o.energy), 8),
                round(float(o.biomass_energy), 8),
                round(float(o.health), 8),
            )
            for o in w.organisms
        ]
    )
    genome_digest = _h(
        [
            (int(o.id), [round(float(getattr(o.genome, g)), 10) for g in GENE_NAMES])
            for o in w.organisms
        ]
    )
    return {
        "terrain": terrain_digest,
        "environment": environment_digest,
        "foods": food_digest,
        "founder_positions_and_movement": positions_digest,
        "founder_energy": energy_digest,
        "founder_physical_genome": genome_digest,
    }


def _study_config_fingerprint(
    *,
    base_cfg: SimulationConfig | dict[str, Any],
    selected_groups: list[str],
    seed_list: list[int],
    max_ticks: int,
    eval_seeds: list[int],
    eval_max_ticks: int,
    evaluate_benchmarks: bool,
    execution_config: dict[str, Any] | None = None,
) -> str:
    base_dump = dict(base_cfg) if isinstance(base_cfg, dict) else base_cfg.model_dump(mode="json")
    payload: dict[str, Any] = {
        "base_config": base_dump,
        "group_order": list(selected_groups),
        "seeds": [int(s) for s in seed_list],
        "max_ticks": int(max_ticks),
        "eval_seeds": [int(s) for s in eval_seeds],
        "eval_max_ticks": int(eval_max_ticks),
        "evaluate_benchmarks": bool(evaluate_benchmarks),
    }
    if execution_config is not None:
        payload["execution_config"] = execution_config
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _cell_key(group_id: str, seed: int) -> str:
    return f"{group_id}__seed_{int(seed)}"


def _checkpoint_file_for_cell(study_dir: Path, group_id: str, seed: int, cell_idx: int) -> Path:
    cp_dir = study_dir / "checkpoints"
    cp_dir.mkdir(parents=True, exist_ok=True)
    safe_gid = _STUDY_ID_RE.sub("_", group_id)
    return cp_dir / f"cell_{cell_idx:04d}_{safe_gid}_seed_{int(seed)}.json.zlib"


_PARITY_KEYS: tuple[str, ...] = (
    "terrain",
    "environment",
    "foods",
    "founder_positions_and_movement",
    "founder_energy",
    "founder_physical_genome",
)


def _write_cell_checkpoint(
    *,
    path: Path,
    study_id: str,
    group_id: str,
    seed: int,
    cell_index: int,
    config_fingerprint: str,
    engine: SimulationEngine,
    max_energy_residual: float,
    peak_population: int,
    extinction_tick: int | None,
    pop_sum: float,
    pop_count: int,
    session_prior_wall: float,
    session_prior_cpu: float,
    parity_hashes: dict[str, str],
    execution_session_index: int = 0,
    runtime_provenance: dict[str, Any] | None = None,
    execution_config: dict[str, Any] | None = None,
) -> str:
    state = export_simulation_state(engine)
    state_sha256 = hashlib.sha256(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    envelope: dict[str, Any] = {
        "cp_format": ABLATION_CHECKPOINT_FORMAT,
        "compatibility_tag": ABLATION_COMPATIBILITY_TAG,
        "schema_version": SAVE_SCHEMA_VERSION,
        "code_version": rr.RESEARCH_CODE_VERSION,
        "source_fingerprint": rr.compute_source_fingerprint(),
        "study_id": study_id,
        "group_id": group_id,
        "seed": int(seed),
        "cell_index": int(cell_index),
        "config_fingerprint": config_fingerprint,
        "execution_config": execution_config if execution_config is not None else state.get("execution_config"),
        "execution_session_index": int(execution_session_index),
        "runtime_provenance": runtime_provenance or rr.get_runtime_provenance_metadata(ABLATION_COMPATIBILITY_TAG),
        "tick": int(state["tick"]),
        "max_energy_residual": float(max_energy_residual),
        "peak_population": int(peak_population),
        "extinction_tick": extinction_tick,
        "pop_sum": float(pop_sum),
        "pop_count": int(pop_count),
        "accumulated_wall_seconds": float(session_prior_wall),
        "accumulated_cpu_seconds": float(session_prior_cpu),
        "parity_hashes": dict(parity_hashes),
        "state_sha256": state_sha256,
        "state": state,
    }
    # SHA-256 integrity checksum across the full checkpoint envelope for accidental corruption detection (not cryptographic HMAC).
    envelope["envelope_sha256"] = hashlib.sha256(
        json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    rr._atomic_write_bytes(path, zlib.compress(json.dumps(envelope).encode("utf-8"), level=1))
    return str(path)


def _validate_parity_hashes_dict(hashes: Any, label: str) -> None:
    if not isinstance(hashes, dict) or set(hashes.keys()) != set(_PARITY_KEYS):
        raise rr.ResearchCheckpointError(f"{label} invalid parity_hashes keys")
    for k in _PARITY_KEYS:
        v = hashes.get(k)
        if not isinstance(v, str) or len(v) != 64:
            raise rr.ResearchCheckpointError(f"{label} invalid parity hash for '{k}'")


def _validate_ablation_cell_record(
    rec: Any,
    *,
    expected_group_cfg_map: dict[str, SimulationConfig],
    expected_seeds: set[int],
    expected_max_ticks: int,
    label: str,
    require_parity: bool = True,
) -> None:
    if not isinstance(rec, dict):
        raise rr.ResearchCheckpointError(f"{label} record must be an object")
    gid = str(rec.get("group_id", ""))
    if gid not in expected_group_cfg_map:
        raise rr.ResearchCheckpointError(f"{label} foreign group_id '{gid}'")
    seed = int(rec.get("seed", -1))
    if seed not in expected_seeds or str(rec.get("cell_key", "")) != _cell_key(gid, seed):
        raise rr.ResearchCheckpointError(f"{label} invalid seed/cell_key identity")
    max_pop = int(expected_group_cfg_map[gid].world.max_population)
    ft = int(rec.get("final_tick", -1))
    if ft < 0 or ft > expected_max_ticks:
        raise rr.ResearchCheckpointError(f"{label} invalid final_tick {ft}")
    final_pop = int(rec.get("final_population", -1))
    peak_pop = int(rec.get("peak_population", -1))
    mean_pop = float(rec.get("mean_population", -1.0))
    if not math.isfinite(mean_pop) or peak_pop < 0 or peak_pop > max_pop or final_pop < 0 or final_pop > peak_pop:
        raise rr.ResearchCheckpointError(f"{label} population bounds violated (final={final_pop}, peak={peak_pop}, max={max_pop})")
    if mean_pop < 0.0 or mean_pop > float(max_pop):
        raise rr.ResearchCheckpointError(f"{label} mean_population {mean_pop} outside [0, {max_pop}]")
    h = int(rec.get("herbivores", -1))
    o = int(rec.get("omnivores", -1))
    c = int(rec.get("carnivores", -1))
    if h < 0 or o < 0 or c < 0 or (h + o + c) != final_pop:
        raise rr.ResearchCheckpointError(f"{label} role counts do not sum to final_population")
    if bool(rec.get("extinct")) != (final_pop == 0):
        raise rr.ResearchCheckpointError(f"{label} inconsistent extinct flag")
    births = int(rec.get("total_births", 0))
    deaths = int(rec.get("total_deaths", 0))
    if births < 0 or deaths < 0:
        raise rr.ResearchCheckpointError(f"{label} negative birth/death counter")
    cur_gen = int(rec.get("current_max_generation", 0))
    hist_gen = int(rec.get("historical_max_generation", 0))
    if cur_gen < 0 or hist_gen < cur_gen:
        raise rr.ResearchCheckpointError(f"{label} inconsistent generation bounds")
    avg_e = float(rec.get("avg_energy", 0.0))
    if not math.isfinite(avg_e) or avg_e < 0.0:
        raise rr.ResearchCheckpointError(f"{label} invalid avg_energy {avg_e}")
    food_cnt = int(rec.get("total_food_available", 0))
    if food_cnt < 0:
        raise rr.ResearchCheckpointError(f"{label} negative total_food_available")
    res_e = float(rec.get("max_energy_residual", -1.0))
    if not math.isfinite(res_e) or res_e < 0.0:
        raise rr.ResearchCheckpointError(f"{label} invalid max_energy_residual {res_e}")
    for tk in ("wall_seconds", "cpu_seconds", "session_wall_seconds", "session_cpu_seconds"):
        if tk in rec and rec[tk] is not None:
            tv = float(rec[tk])
            if not math.isfinite(tv) or tv < 0.0:
                raise rr.ResearchCheckpointError(f"{label} invalid {tk} {tv}")
    for nn_key in ("prior_ticks_completed", "session_ticks_executed", "total_mutations", "benchmark_generations_evaluated"):
        if nn_key in rec and rec[nn_key] is not None:
            nv = int(rec[nn_key])
            if nv < 0:
                raise rr.ResearchCheckpointError(f"{label} negative {nn_key} {nv}")
    if rec.get("extinction_tick") is not None:
        et = int(rec["extinction_tick"])
        if et < 0 or et > expected_max_ticks:
            raise rr.ResearchCheckpointError(f"{label} invalid extinction_tick {et}")
    for fk in (
        "genetic_diversity",
        "neural_diversity",
        "behavioral_entropy",
        "mean_connection_density",
        "mean_abs_selection_intensity",
    ):
        if fk in rec and rec[fk] is not None:
            fv = float(rec[fk])
            if not math.isfinite(fv) or fv < 0.0:
                raise rr.ResearchCheckpointError(f"{label} invalid {fk} {fv}")
    for bk in (
        "early_composite_score",
        "late_composite_score",
        "composite_improvement_delta",
        "early_foraging_eff",
        "late_foraging_eff",
        "foraging_improvement_delta",
        "early_familiar_score",
        "late_familiar_score",
        "early_unseen_score",
        "late_unseen_score",
        "unseen_improvement_delta",
        "early_generalization_index",
        "late_generalization_index",
    ):
        if bk in rec and rec[bk] is not None:
            bv = float(rec[bk])
            if not math.isfinite(bv):
                raise rr.ResearchCheckpointError(f"{label} non-finite {bk} {bv}")
    if require_parity:
        _validate_parity_hashes_dict(rec.get("_parity_hashes"), label)


def _load_and_verify_cell_checkpoint(
    path: Path,
    *,
    expected_study_id: str,
    expected_group_id: str,
    expected_seed: int,
    expected_cell_index: int,
    expected_config_fingerprint: str,
    expected_max_ticks: int,
    expected_group_cfg: SimulationConfig,
    expected_execution_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        envelope = json.loads(zlib.decompress(path.read_bytes()).decode("utf-8"))
    except Exception as exc:
        raise rr.CheckpointCorruptionError(f"Corrupted ablation cell checkpoint '{path.name}': {exc}") from exc

    if not isinstance(envelope, dict) or envelope.get("cp_format") != ABLATION_CHECKPOINT_FORMAT:
        raise rr.CheckpointCorruptionError(f"Checkpoint '{path.name}' invalid format")

    exp_env_sha = envelope.get("envelope_sha256")
    if not isinstance(exp_env_sha, str) or not exp_env_sha:
        raise rr.CheckpointCorruptionError(f"Ablation checkpoint '{path.name}' missing envelope_sha256 checksum")
    env_no_sha = {k: v for k, v in envelope.items() if k != "envelope_sha256"}
    comp_env_sha = hashlib.sha256(
        json.dumps(env_no_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if comp_env_sha != exp_env_sha:
        raise rr.CheckpointCorruptionError(f"Ablation checkpoint '{path.name}' envelope SHA-256 checksum mismatch")

    if str(envelope.get("study_id")) != expected_study_id:
        raise rr.ForeignCheckpointError(f"Ablation checkpoint study_id mismatch in '{path.name}'")
    if (
        str(envelope.get("group_id")) != expected_group_id
        or int(envelope.get("seed", -1)) != int(expected_seed)
        or int(envelope.get("cell_index", -1)) != int(expected_cell_index)
    ):
        raise rr.ForeignCheckpointError(f"Ablation checkpoint cell identity mismatch in '{path.name}'")

    if envelope.get("compatibility_tag") != ABLATION_COMPATIBILITY_TAG:
        raise rr.IncompatibleCheckpointError(
            f"Incompatible ablation checkpoint tag '{envelope.get('compatibility_tag')}'"
        )
    if envelope.get("schema_version") != SAVE_SCHEMA_VERSION:
        raise rr.IncompatibleCheckpointError(
            f"Incompatible ablation checkpoint schema_version '{envelope.get('schema_version')}'"
        )
    if str(envelope.get("code_version", "")) != rr.RESEARCH_CODE_VERSION:
        raise rr.IncompatibleCheckpointError(
            f"Incompatible ablation checkpoint code_version '{envelope.get('code_version')}' (expected '{rr.RESEARCH_CODE_VERSION}')"
        )
    if str(envelope.get("source_fingerprint", "")) != rr.compute_source_fingerprint():
        raise rr.IncompatibleCheckpointError(
            f"Ablation checkpoint '{path.name}' source_fingerprint mismatch against active runtime"
        )
    if str(envelope.get("config_fingerprint", "")) != expected_config_fingerprint:
        raise rr.IncompatibleCheckpointError(f"Ablation checkpoint config_fingerprint mismatch in '{path.name}'")

    state = envelope.get("state")
    if not isinstance(state, dict):
        raise rr.CheckpointCorruptionError(f"Ablation checkpoint '{path.name}' missing simulation state")
    sha = hashlib.sha256(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if sha != str(envelope.get("state_sha256", "")):
        raise rr.CheckpointCorruptionError(f"Ablation checkpoint '{path.name}' state checksum mismatch")

    cp_tick = int(envelope.get("tick", -1))
    if cp_tick != int(state.get("tick", -2)) or cp_tick < 0 or cp_tick > expected_max_ticks:
        raise rr.CheckpointCorruptionError(f"Ablation checkpoint '{path.name}' invalid tick {cp_tick}")

    if expected_execution_config is not None:
        _, _, cp_ec = rr._parse_manifest_execution_config(
            envelope.get("execution_config"),
            require_complete=True,
            label=f"Ablation checkpoint '{path.name}'",
        )
        if cp_ec != expected_execution_config:
            raise rr.IncompatibleCheckpointError(
                f"Ablation checkpoint '{path.name}' execution_config mismatch against authoritative manifest"
            )

    if state.get("config") != expected_group_cfg.model_dump():
        raise rr.IncompatibleCheckpointError(
            f"Ablation checkpoint '{path.name}' inner state config diverges from manifest specification"
        )

    from ..engine.kernel import ComputeConfig

    exp_comp = (
        ComputeConfig.from_dict(expected_execution_config["compute_config"])
        if expected_execution_config is not None
        else None
    )
    try:
        engine = import_simulation_state(state, compute_config=exp_comp)
    except SaveValidationError as exc:
        raise rr.CheckpointCorruptionError(f"Ablation checkpoint '{path.name}' invalid simulation state: {exc}") from exc

    max_pop = int(expected_group_cfg.world.max_population)
    live_pop = len(engine.world.organisms)
    res_e = float(envelope.get("max_energy_residual", -1.0))
    peak_pop = int(envelope.get("peak_population", -1))
    pop_sum = float(envelope.get("pop_sum", -1.0))
    pop_count = int(envelope.get("pop_count", -1))
    wall_acc = float(envelope.get("accumulated_wall_seconds", -1.0))
    cpu_acc = float(envelope.get("accumulated_cpu_seconds", -1.0))
    ext_t = envelope.get("extinction_tick")

    if not math.isfinite(res_e) or res_e < 0.0:
        raise rr.ResearchCheckpointError(f"Ablation checkpoint '{path.name}' invalid max_energy_residual {res_e}")
    if pop_count != cp_tick + 1:
        raise rr.ResearchCheckpointError(f"Ablation checkpoint '{path.name}' pop_count {pop_count} != tick+1 ({cp_tick + 1})")
    if peak_pop < live_pop or peak_pop > max_pop:
        raise rr.ResearchCheckpointError(f"Ablation checkpoint '{path.name}' invalid peak_population {peak_pop} vs live {live_pop}/max {max_pop}")
    if not math.isfinite(pop_sum) or pop_sum < float(peak_pop) or pop_sum > float(pop_count) * float(max_pop):
        raise rr.ResearchCheckpointError(f"Ablation checkpoint '{path.name}' pop_sum {pop_sum} outside valid range")
    if not math.isfinite(wall_acc) or wall_acc < 0.0 or not math.isfinite(cpu_acc) or cpu_acc < 0.0:
        raise rr.ResearchCheckpointError(f"Ablation checkpoint '{path.name}' invalid timing metadata")
    if live_pop == 0:
        if ext_t is None or int(ext_t) < 0 or int(ext_t) > cp_tick:
            raise rr.ResearchCheckpointError(f"Ablation checkpoint '{path.name}' missing/invalid extinction_tick for extinct world")
    elif ext_t is not None:
        raise rr.ResearchCheckpointError(f"Ablation checkpoint '{path.name}' non-extinct world has extinction_tick={ext_t}")
    _validate_parity_hashes_dict(envelope.get("parity_hashes"), f"Ablation checkpoint '{path.name}'")

    return {
        "engine": engine,
        "tick": cp_tick,
        "max_energy_residual": res_e,
        "peak_population": peak_pop,
        "extinction_tick": ext_t,
        "pop_sum": pop_sum,
        "pop_count": pop_count,
        "accumulated_wall_seconds": wall_acc,
        "accumulated_cpu_seconds": cpu_acc,
        "parity_hashes": dict(envelope["parity_hashes"]),
    }


def _run_ablation_cell_core(
    task: dict[str, Any],
    cancel_check: Callable[[], bool],
    pause_check: Callable[[], bool],
    emit_progress: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Execute or resume one independent (group_id, seed) cell under scoped worker BLAS thread governance."""
    from ..engine.kernel import ComputeConfig

    cc_dict = task.get("compute_config")
    compute_cfg = ComputeConfig.from_dict(cc_dict) if isinstance(cc_dict, dict) else ComputeConfig.reference()
    parent_blas_info = rr.get_runtime_blas_info()
    in_main = multiprocessing.current_process().name == "MainProcess"
    if not in_main and bool(compute_cfg.single_thread_blas_in_workers):
        rr.enforce_single_thread_blas()
    guard = rr.scoped_blas_threads(bool(compute_cfg.single_thread_blas_in_workers)) if in_main else nullcontext()
    with guard:
        worker_blas_info = rr.get_runtime_blas_info()
        return _run_ablation_cell_core_impl(
            task,
            cancel_check,
            pause_check,
            emit_progress,
            parent_blas_info=parent_blas_info,
            worker_blas_info=worker_blas_info,
        )


def _run_ablation_cell_core_impl(
    task: dict[str, Any],
    cancel_check: Callable[[], bool],
    pause_check: Callable[[], bool],
    emit_progress: Callable[[dict[str, Any]], None],
    *,
    parent_blas_info: dict[str, Any] | None = None,
    worker_blas_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inner implementation of _run_ablation_cell_core."""
    study_id = str(task["study_id"])
    study_dir = Path(task["study_dir"])
    group_id = str(task["group_id"])
    seed = int(task["seed"])
    cell_idx = int(task["cell_index"])
    cell_key = _cell_key(group_id, seed)
    max_ticks = int(task["max_ticks"])
    eval_seeds = [int(s) for s in task["eval_seeds"]]
    eval_max_ticks = int(task["eval_max_ticks"])
    evaluate_benchmarks = bool(task["evaluate_benchmarks"])
    checkpoint_interval = int(task.get("checkpoint_interval", 0))
    cfg_fp = str(task["config_fingerprint"])
    base_cfg = SimulationConfig.model_validate(task["base_config"])
    resume_cp_file = task.get("resume_checkpoint_file")
    debug_inject = task.get("_debug_inject_energy_delta")

    cfg = configure_group_simulation(base_cfg, group_id, seed)
    t0 = time.perf_counter()
    c0 = time.process_time()

    cc_dict = task.get("compute_config")
    from ..engine.kernel import ComputeConfig
    compute_cfg = ComputeConfig.from_dict(cc_dict) if isinstance(cc_dict, dict) else ComputeConfig.reference()
    exec_cfg = task.get("execution_config")

    if resume_cp_file:
        restored_cp = _load_and_verify_cell_checkpoint(
            Path(resume_cp_file),
            expected_study_id=study_id,
            expected_group_id=group_id,
            expected_seed=seed,
            expected_cell_index=cell_idx,
            expected_config_fingerprint=cfg_fp,
            expected_max_ticks=max_ticks,
            expected_group_cfg=cfg,
            expected_execution_config=exec_cfg,
        )
        engine = restored_cp["engine"]
        engine.set_compute_config(compute_cfg)
        max_energy_residual = restored_cp["max_energy_residual"]
        peak_population = restored_cp["peak_population"]
        extinction_tick = restored_cp["extinction_tick"]
        pop_sum = restored_cp["pop_sum"]
        pop_count = restored_cp["pop_count"]
        prior_wall = restored_cp["accumulated_wall_seconds"]
        prior_cpu = restored_cp["accumulated_cpu_seconds"]
        parity_hashes = restored_cp["parity_hashes"]
        prior_ticks = restored_cp["tick"]
    else:
        engine = SimulationEngine(cfg, auto_checkpoints=False, compute_config=compute_cfg)
        parity_hashes = _founder_physical_fingerprint(engine)
        max_energy_residual = 0.0
        peak_population = len(engine.world.organisms)
        extinction_tick = None
        pop_sum = float(peak_population)
        pop_count = 1
        prior_wall = float(task.get("prior_wall_seconds", 0.0))
        prior_cpu = float(task.get("prior_cpu_seconds", 0.0))
        prior_ticks = 0

    cp_path = _checkpoint_file_for_cell(study_dir, group_id, seed, cell_idx)
    saved_cp_path: str | None = str(resume_cp_file) if resume_cp_file else None
    interrupted = False
    session_ticks = 0

    def _save_cp() -> str:
        return _write_cell_checkpoint(
            path=cp_path,
            study_id=study_id,
            group_id=group_id,
            seed=seed,
            cell_index=cell_idx,
            config_fingerprint=cfg_fp,
            engine=engine,
            max_energy_residual=max_energy_residual,
            peak_population=peak_population,
            extinction_tick=extinction_tick,
            pop_sum=pop_sum,
            pop_count=pop_count,
            session_prior_wall=prior_wall + (time.perf_counter() - t0),
            session_prior_cpu=prior_cpu + (time.process_time() - c0),
            parity_hashes=parity_hashes,
            execution_session_index=int(task.get("execution_session_index", 0)),
            runtime_provenance=task.get("runtime_provenance"),
            execution_config=exec_cfg,
        )

    def _wait_if_paused() -> bool:
        announced = False
        while pause_check():
            if cancel_check():
                return True
            if not announced:
                announced = True
                nonlocal saved_cp_path
                saved_cp_path = _save_cp()
                rc, rp, _ = rr.get_process_memory_info()
                emit_progress(
                    {
                        "cell_key": cell_key,
                        "group_id": group_id,
                        "seed": seed,
                        "cell_index": cell_idx,
                        "pid": os.getpid(),
                        "state": "paused",
                        "tick": engine.world.tick,
                        "max_ticks": max_ticks,
                        "rss_mb": rc,
                        "peak_rss_mb": rp,
                        "checkpoint_file": saved_cp_path,
                        "checkpoint_saved": True,
                    }
                )
            time.sleep(0.04)
        if announced:
            rc, rp, _ = rr.get_process_memory_info()
            emit_progress(
                {
                    "cell_key": cell_key,
                    "group_id": group_id,
                    "seed": seed,
                    "cell_index": cell_idx,
                    "pid": os.getpid(),
                    "state": "running",
                    "tick": engine.world.tick,
                    "max_ticks": max_ticks,
                    "rss_mb": rc,
                    "peak_rss_mb": rp,
                    "checkpoint_file": saved_cp_path,
                    "checkpoint_saved": False,
                }
            )
        return cancel_check()

    rc0, rp0, _ = rr.get_process_memory_info()
    emit_progress(
        {
            "cell_key": cell_key,
            "group_id": group_id,
            "seed": seed,
            "cell_index": cell_idx,
            "pid": os.getpid(),
            "state": "running",
            "tick": engine.world.tick,
            "max_ticks": max_ticks,
            "rss_mb": rc0,
            "peak_rss_mb": rp0,
            "checkpoint_file": saved_cp_path,
            "checkpoint_saved": False,
        }
    )

    poll_stride = 10
    while engine.world.tick < max_ticks:
        if _wait_if_paused():
            interrupted = True
            saved_cp_path = _save_cp()
            break

        if debug_inject is not None and engine.world.tick + 1 == int(debug_inject[0]) and engine.world.organisms:
            # Test-only deterministic perturbation injected right before step end via world hook
            from ..engine import world as _world_mod
            orig_met = _world_mod.step_metabolism_and_health
            delta_e = float(debug_inject[1])
            _world_mod.step_metabolism_and_health = (
                lambda *a, **kw: (orig_met(*a, **kw)[0], orig_met(*a, **kw)[1] + delta_e)
            )
            try:
                engine.step_once()
            finally:
                _world_mod.step_metabolism_and_health = orig_met
        else:
            engine.step_once()

        session_ticks += 1
        pop_now = len(engine.world.organisms)
        pop_sum += pop_now
        pop_count += 1
        if pop_now > peak_population:
            peak_population = pop_now
        if pop_now == 0 and extinction_tick is None:
            extinction_tick = engine.world.tick

        # A2: Strict unrounded full-precision energy residual reading (never fallback to 0.0!)
        res_abs = abs(extract_energy_residual(engine.world.last_energy_ledger))
        if res_abs > max_energy_residual:
            max_energy_residual = res_abs

        cp_written = False
        if checkpoint_interval > 0 and (engine.world.tick % checkpoint_interval == 0):
            saved_cp_path = _save_cp()
            cp_written = True

        if cp_written or (engine.world.tick % poll_stride == 0) or (engine.world.tick == max_ticks):
            rc, rp, _ = rr.get_process_memory_info()
            emit_progress(
                {
                    "cell_key": cell_key,
                    "group_id": group_id,
                    "seed": seed,
                    "cell_index": cell_idx,
                    "pid": os.getpid(),
                    "state": "running",
                    "tick": engine.world.tick,
                    "max_ticks": max_ticks,
                    "rss_mb": rc,
                    "peak_rss_mb": rp,
                    "checkpoint_file": saved_cp_path,
                    "checkpoint_saved": cp_written,
                }
            )

        if cancel_check():
            interrupted = True
            saved_cp_path = _save_cp()
            break

    snap = engine.analytics.build_snapshot(record=False)
    beh = compute_behavioral_diversity(engine.world)
    ncx = compute_neural_complexity_summary(engine.world)
    sel = compute_selection_pressure_analysis(engine.world)
    diffs = sel.get("selection_differentials", [])
    mean_sel_intensity = (
        round(float(np.mean([abs(float(d["selection_intensity"])) for d in diffs])), 4)
        if diffs
        else 0.0
    )

    early_composite: float | None = None
    late_composite: float | None = None
    composite_delta: float | None = None
    early_foraging: float | None = None
    late_foraging: float | None = None
    foraging_delta: float | None = None
    early_familiar: float | None = None
    late_familiar: float | None = None
    early_unseen: float | None = None
    late_unseen: float | None = None
    unseen_delta: float | None = None
    early_gen_idx: float | None = None
    late_gen_idx: float | None = None
    bench_base_gen: int | None = None
    bench_late_gen: int | None = None
    bench_base_is_g1: bool = False
    bench_gens_count = 0

    if not interrupted and evaluate_benchmarks and engine.world.generation_archive:
        arch = list(engine.world.generation_archive)
        gens_avail = sorted({int(r["generation"]) for r in arch if r.get("sample_category") != "elite"})
        if not gens_avail:
            gens_avail = sorted({int(r["generation"]) for r in arch})
        target_gens: list[int] | None = None
        if len(gens_avail) >= 2:
            target_gens = [gens_avail[0], gens_avail[-1]]
        elif len(gens_avail) == 1:
            target_gens = [gens_avail[0]]

        bench = evaluate_archived_generations(
            arch,
            brain_mode=cfg.behavior.brain_mode,
            neural_cfg=cfg.neural,
            eval_seeds=eval_seeds,
            target_generations=target_gens,
            max_per_generation=2,
            max_ticks_per_trial=eval_max_ticks,
            control_cb=_wait_if_paused,
            include_elite=False,
        )
        if bench.get("cancelled") or cancel_check():
            interrupted = True
            saved_cp_path = _save_cp()
        else:
            rows = bench.get("results", [])
            bench_gens_count = len(rows)
            if rows:
                first_row = rows[0]
                last_row = rows[-1]
                bench_base_gen = int(first_row["generation"])
                bench_late_gen = int(last_row["generation"])
                bench_base_is_g1 = bench_base_gen == 1
                early_composite = first_row.get("composite_exploratory_score")
                early_foraging = first_row.get("food_discovery_efficiency")
                early_familiar = first_row.get("familiar_environment_score")
                early_unseen = first_row.get("adaptation_unseen_score")
                early_gen_idx = first_row.get("generalization_index")
                if len(rows) >= 2:
                    late_composite = last_row.get("composite_exploratory_score")
                    late_foraging = last_row.get("food_discovery_efficiency")
                    late_familiar = last_row.get("familiar_environment_score")
                    late_unseen = last_row.get("adaptation_unseen_score")
                    late_gen_idx = last_row.get("generalization_index")
                    if early_composite is not None and late_composite is not None:
                        composite_delta = round(float(late_composite) - float(early_composite), 4)
                    if early_foraging is not None and late_foraging is not None:
                        foraging_delta = round(float(late_foraging) - float(early_foraging), 4)
                    if early_unseen is not None and late_unseen is not None:
                        unseen_delta = round(float(late_unseen) - float(early_unseen), 4)

    if checkpoint_interval > 0 and not interrupted and saved_cp_path is None:
        saved_cp_path = _save_cp()

    sess_wall_s = time.perf_counter() - t0
    sess_cpu_s = time.process_time() - c0
    cum_wall_s = round(prior_wall + sess_wall_s, 4)
    cum_cpu_s = round(prior_cpu + sess_cpu_s, 4)
    final_pop = int(snap["population"])
    canon_hash = rr.compute_canonical_state_hash(engine)

    rc_end, rp_end, _ = rr.get_process_memory_info()
    emit_progress(
        {
            "cell_key": cell_key,
            "group_id": group_id,
            "seed": seed,
            "cell_index": cell_idx,
            "pid": os.getpid(),
            "state": "interrupted" if interrupted else "completed",
            "tick": engine.world.tick,
            "max_ticks": max_ticks,
            "rss_mb": rc_end,
            "peak_rss_mb": rp_end,
            "checkpoint_file": saved_cp_path,
            "checkpoint_saved": bool(saved_cp_path),
        }
    )

    return {
        "cell_key": cell_key,
        "cell_index": cell_idx,
        "group_id": group_id,
        "short_label": _STUDY_GROUPS[group_id].short_label,
        "category": _STUDY_GROUPS[group_id].category,
        "seed": seed,
        "status": "cancelled" if interrupted else "completed",
        "partial": interrupted,
        "prior_ticks_completed": prior_ticks,
        "session_ticks_executed": session_ticks,
        "final_tick": int(engine.world.tick),
        "canonical_state_hash": canon_hash,
        "saved_checkpoint_file": saved_cp_path,
        "extinct": final_pop == 0,
        "extinction_tick": extinction_tick,
        "predator_extinction": int(snap["carnivores"]) == 0,
        "final_population": final_pop,
        "mean_population": round(pop_sum / max(1, pop_count), 2),
        "peak_population": int(peak_population),
        "herbivores": int(snap["herbivores"]),
        "omnivores": int(snap["omnivores"]),
        "carnivores": int(snap["carnivores"]),
        "total_births": int(snap["total_births"]),
        "total_deaths": int(snap["total_deaths"]),
        "total_mutations": int(engine.world.total_mutations),
        "current_max_generation": int(snap["current_max_generation"]),
        "historical_max_generation": int(snap["historical_max_generation"]),
        "genetic_diversity": float(snap["genetic_diversity"]),
        "neural_diversity": float(snap["neural_diversity"]),
        "behavioral_entropy": float(beh["action_state_entropy"]),
        "mean_connection_density": float(ncx["mean_connection_density"]),
        "mean_abs_selection_intensity": mean_sel_intensity,
        "avg_energy": float(snap["avg_energy"]),
        "total_food_available": int(snap["food_count"]),
        "max_energy_residual": float(max_energy_residual),
        "early_composite_score": early_composite,
        "late_composite_score": late_composite,
        "composite_improvement_delta": composite_delta,
        "early_foraging_eff": early_foraging,
        "late_foraging_eff": late_foraging,
        "foraging_improvement_delta": foraging_delta,
        "early_familiar_score": early_familiar,
        "late_familiar_score": late_familiar,
        "early_unseen_score": early_unseen,
        "late_unseen_score": late_unseen,
        "unseen_improvement_delta": unseen_delta,
        "early_generalization_index": early_gen_idx,
        "late_generalization_index": late_gen_idx,
        "benchmark_baseline_generation": bench_base_gen,
        "benchmark_latest_generation": bench_late_gen,
        "benchmark_baseline_is_gen1": bench_base_is_g1,
        "benchmark_generations_evaluated": bench_gens_count,
        "wall_seconds": cum_wall_s,
        "cpu_seconds": cum_cpu_s,
        "session_wall_seconds": round(sess_wall_s, 4),
        "session_cpu_seconds": round(sess_cpu_s, 4),
        "execution_session_index": int(task.get("execution_session_index", 0)),
        "parent_blas_info": parent_blas_info,
        "worker_blas_info": worker_blas_info,
        "_parity_hashes": parity_hashes,
    }


def _execute_single_ablation_cell(task: dict[str, Any]) -> dict[str, Any]:
    """Picklable top-level worker executing one ablation cell inside ProcessPoolExecutor."""
    def _cancel_chk() -> bool:
        return bool(rr._MP_CANCEL is not None and rr._MP_CANCEL.is_set())

    def _pause_chk() -> bool:
        return bool(rr._MP_PAUSE is not None and rr._MP_PAUSE.is_set())

    def _emit(msg: dict[str, Any]) -> None:
        if rr._MP_PROGRESS_Q is not None:
            try:
                rr._MP_PROGRESS_Q.put_nowait(msg)
            except Exception:
                pass

    return _run_ablation_cell_core(task, _cancel_chk, _pause_chk, _emit)


def _summarize_metric(values: list[float | None], n_total: int) -> dict[str, Any]:
    """Compute honest seed-level summary stats with None std/CI when n_valid < 2."""
    valid = [float(v) for v in values if v is not None]
    n_valid = len(valid)
    if n_valid == 0:
        return {
            "n_valid": 0,
            "n_total": n_total,
            "mean": None,
            "median": None,
            "std": None,
            "ci95": None,
            "min": None,
            "max": None,
        }
    arr = np.array(valid, dtype=np.float64)
    mean = round(float(np.mean(arr)), 4)
    median = round(float(np.median(arr)), 4)
    if n_valid >= 2:
        std_val = float(np.std(arr, ddof=1))
        t_crit = _t_critical_95(n_valid) or 1.96
        ci95 = round(float(t_crit * std_val / math.sqrt(n_valid)), 4)
        std = round(std_val, 4)
    else:
        std = None
        ci95 = None
    return {
        "n_valid": n_valid,
        "n_total": n_total,
        "mean": mean,
        "median": median,
        "std": std,
        "ci95": ci95,
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _build_group_summary(
    gid: str,
    rows: list[dict[str, Any]],
    n_scheduled: int,
) -> dict[str, Any]:
    spec = _STUDY_GROUPS[gid]
    completed_rows = [r for r in rows if r.get("status") == "completed"]
    n_comp = len(completed_rows)
    n_extinct = sum(1 for r in completed_rows if r.get("extinct"))
    n_pred_extinct = sum(1 for r in completed_rows if r.get("predator_extinction"))
    ext_rate = round(n_extinct / n_comp, 4) if n_comp > 0 else None

    metric_stats = {
        m: _summarize_metric([r.get(m) for r in completed_rows], n_comp)
        for m in _CORE_SUMMARY_METRICS
    }
    return {
        "group_id": gid,
        "short_label": spec.short_label,
        "name": spec.name,
        "category": spec.category,
        "description": spec.description,
        "hypothesis": spec.hypothesis,
        "n_scheduled": n_scheduled,
        "n_completed": n_comp,
        "n_interrupted": max(0, n_scheduled - n_comp),
        "n_extinct": n_extinct,
        "extinction_rate": ext_rate,
        "predator_extinction_count": n_pred_extinct,
        "predator_extinction_rate": round(n_pred_extinct / n_comp, 4) if n_comp > 0 else None,
        **metric_stats,
    }


def _paired_contrast(
    group_a: str,
    group_b: str,
    contrast_label: str,
    by_group_seed: dict[tuple[str, int], dict[str, Any]],
    seeds: list[int],
) -> dict[str, Any]:
    """Compute strictly seed-paired comparisons between group_b and group_a across metrics."""
    paired_seeds = [
        s
        for s in seeds
        if (group_a, s) in by_group_seed
        and (group_b, s) in by_group_seed
        and by_group_seed[(group_a, s)].get("status") == "completed"
        and by_group_seed[(group_b, s)].get("status") == "completed"
    ]
    metrics_out: dict[str, Any] = {}
    for m in _PAIRED_COMPARE_METRICS:
        va: list[float] = []
        vb: list[float] = []
        for s in paired_seeds:
            a_val = by_group_seed[(group_a, s)].get(m)
            b_val = by_group_seed[(group_b, s)].get(m)
            if a_val is not None and b_val is not None:
                va.append(float(a_val))
                vb.append(float(b_val))
        metrics_out[m] = paired_statistical_comparison(va, vb)

    return {
        "contrast": contrast_label,
        "group_a": group_a,
        "group_b": group_b,
        "n_paired_seeds": len(paired_seeds),
        "metrics": metrics_out,
    }


def _compute_paired_comparisons(
    selected_groups: list[str],
    by_group_seed: dict[tuple[str, int], dict[str, Any]],
    seed_list: list[int],
) -> list[dict[str, Any]]:
    """Compute canonical paired contrasts deterministically across present groups."""
    candidate_contrasts = [
        ("A_random_feedforward", "B_informed_feedforward", "B vs A (Initialization effect)"),
        ("B_informed_feedforward", "C_informed_recurrent_no_mem", "C vs B (Hidden recurrence effect)"),
        ("C_informed_recurrent_no_mem", "D_informed_recurrent_mem", "D vs C (Persistent memory effect)"),
        ("D_informed_recurrent_mem", "E_informed_recurrent_mem_conn", "E vs D (Sparsity+Conn+Lower-Cost confounded contrast)"),
        ("E_informed_recurrent_mem_conn", "F_informed_recurrent_mem_conn_ext", "F vs E (Extended 24-in sensing effect)"),
        ("A_random_feedforward", "F_informed_recurrent_mem_conn_ext", "F vs A (Full stack vs Random MLP)"),
        ("CTRL_neural_mutation_disabled", "F_informed_recurrent_mem_conn_ext", "F vs Neural-Mutation-Disabled"),
        ("CTRL_connection_mutation_disabled", "E_informed_recurrent_mem_conn", "E vs Connection-Mutation-Disabled (Mask evolution matched control)"),
        ("CTRL_frozen_brain_and_body", "F_informed_recurrent_mem_conn_ext", "F vs Frozen-Brain-and-Body"),
        ("CTRL_physical_mutation_disabled", "F_informed_recurrent_mem_conn_ext", "F vs Physical-Mutation-Disabled"),
        ("CTRL_rule_based_reference", "F_informed_recurrent_mem_conn_ext", "F vs Rule-Based Reference"),
        ("A_random_feedforward", "FACT_random_recurrent_mem_ext", "Factorial: Random Full vs Random FF"),
        ("B_informed_feedforward", "FACT_informed_feedforward_ext", "Factorial: Informed FF-Ext vs Informed FF"),
    ]
    paired_comparisons: list[dict[str, Any]] = []
    present = set(selected_groups)
    for ga, gb, label in candidate_contrasts:
        if ga in present and gb in present:
            paired_comparisons.append(_paired_contrast(ga, gb, label, by_group_seed, seed_list))
    if not paired_comparisons and len(selected_groups) >= 2:
        g0 = selected_groups[0]
        for g1 in selected_groups[1:]:
            paired_comparisons.append(_paired_contrast(g0, g1, f"{g1} vs {g0}", by_group_seed, seed_list))
    return paired_comparisons


def _compute_factorial_interactions(
    selected_groups: list[str],
    by_group_seed: dict[tuple[str, int], dict[str, Any]],
    seed_list: list[int],
) -> list[dict[str, Any]]:
    """Compute canonical 2x2 factorial interaction contrasts when all four groups are present."""
    factorial_interactions: list[dict[str, Any]] = []
    present = set(selected_groups)
    needed_fact = {
        "A_random_feedforward",
        "B_informed_feedforward",
        "FACT_random_recurrent_mem_ext",
        "F_informed_recurrent_mem_conn_ext",
    }
    if needed_fact <= present:
        inter_seeds = [s for s in seed_list if all((g, s) in by_group_seed for g in needed_fact)]
        inter_metrics: dict[str, Any] = {}
        for m in ("final_population", "late_composite_score", "late_unseen_score"):
            deltas_inter: list[float] = []
            for s in inter_seeds:
                va = by_group_seed[("A_random_feedforward", s)].get(m)
                vb = by_group_seed[("B_informed_feedforward", s)].get(m)
                vfr = by_group_seed[("FACT_random_recurrent_mem_ext", s)].get(m)
                vf = by_group_seed[("F_informed_recurrent_mem_conn_ext", s)].get(m)
                if None not in (va, vb, vfr, vf):
                    deltas_inter.append((float(vf) - float(vfr)) - (float(vb) - float(va)))
            inter_metrics[m] = paired_statistical_comparison([0.0] * len(deltas_inter), deltas_inter)
        factorial_interactions.append(
            {
                "interaction": "Init (Random vs Informed) x Architecture (Feedforward vs Full Recurrent/Ext)",
                "contrast_formula": "(F - FACT_random_recurrent_mem_ext) - (B - A)",
                "n_paired_seeds": len(inter_seeds),
                "metrics": inter_metrics,
            }
        )
    return factorial_interactions


def classify_evidence_level(
    *,
    status: str,
    cancelled: bool,
    scheduled_runs: int,
    completed_runs: int,
    seed_list: list[int],
    selected_groups: list[str],
    raw_rows: list[dict[str, Any]],
    max_ticks: int,
    paired_init_verified: bool = True,
    evaluate_benchmarks: bool = True,
    preregistered: bool = False,
) -> tuple[str, str]:
    """Classify evidential strength strictly from completion, parity, benchmarks, sample coverage & design."""
    if cancelled or status != "completed" or completed_runs < scheduled_runs or not raw_rows:
        return (
            "incomplete_or_cancelled_not_valid_for_inference",
            "Study did not complete all scheduled paired cells; partial/cancelled data must not be used for inferential claims.",
        )

    completed_by_group: dict[str, set[int]] = {}
    for r in raw_rows:
        if r.get("status") == "completed":
            completed_by_group.setdefault(str(r["group_id"]), set()).add(int(r["seed"]))

    if not selected_groups or any(len(completed_by_group.get(g, set())) == 0 for g in selected_groups):
        return (
            "incomplete_or_cancelled_not_valid_for_inference",
            "At least one selected group lacks completed runs.",
        )

    if not paired_init_verified:
        return (
            "paired_initialization_failed_invalid_comparison",
            "Paired initialization parity verification failed across conditions; groups did not share verified initial world/founder state.",
        )

    paired_seeds_all_groups = set.intersection(*(completed_by_group[g] for g in selected_groups))
    n_paired = len(paired_seeds_all_groups)

    if n_paired < 2 or len(selected_groups) < 2:
        return (
            "single_seed_or_single_group_demonstration",
            f"Only {n_paired} complete paired seed(s) across {len(selected_groups)} group(s); lacks statistical replication.",
        )
    if n_paired < 8 or max_ticks < 250:
        return (
            "smoke_or_underpowered_check",
            f"Underpowered short check ({n_paired} paired seeds, {max_ticks} ticks); suitable for pipeline verification only.",
        )

    has_valid_bench = any(
        r.get("late_composite_score") is not None and r.get("late_unseen_score") is not None
        for r in raw_rows
        if r.get("status") == "completed"
    )
    if not evaluate_benchmarks or not has_valid_bench:
        return (
            "simulation_dynamics_only_unverified_arena_generalization",
            "Population and ecosystem trajectories completed without multi-generation standardized arena benchmark metrics; behavioral adaptation claims are unverified.",
        )

    core_set = {
        "A_random_feedforward",
        "B_informed_feedforward",
        "C_informed_recurrent_no_mem",
        "D_informed_recurrent_mem",
        "E_informed_recurrent_mem_conn",
        "F_informed_recurrent_mem_conn_ext",
    }
    has_core_ablation = core_set <= set(selected_groups)
    has_control = any(_STUDY_GROUPS[g].category == "control" for g in selected_groups)

    if n_paired < 20 or max_ticks < 800 or not has_core_ablation or not has_control:
        return (
            "pilot_exploratory_not_confirmatory",
            f"Exploratory dataset ({n_paired} paired seeds, {max_ticks} ticks, core_ablation={has_core_ablation}, has_control={has_control}); do NOT treat as strong confirmatory evidence.",
        )

    if not preregistered:
        return (
            "exploratory_multi_seed_comparison_not_confirmatory",
            f"Unregistered multi-seed paired study ({n_paired} seeds, {max_ticks} ticks) inside EvoWorld's simplified ecological rules; 20 seeds alone do not establish confirmatory proof or biological intelligence.",
        )

    return (
        "preregistered_multi_seed_within_model",
        f"Preregistered multi-seed paired comparison ({n_paired} seeds, {max_ticks} ticks across A-F + controls) within EvoWorld's abstract bioenergetic model; no online weight plasticity occurs within lifetimes.",
    )


def _compute_paired_initialization_report(
    *,
    status: str,
    cancelled: bool,
    seed_list: list[int],
    selected_groups: list[str],
    raw_rows: list[dict[str, Any]],
    scheduled_runs: int,
) -> tuple[bool, dict[str, Any]]:
    """Verify per-aspect physical initialization parity across groups, never passing on empty/incomplete runs."""
    check_keys = (
        "terrain",
        "environment",
        "foods",
        "founder_positions_and_movement",
        "founder_energy",
        "founder_physical_genome",
    )
    if not raw_rows:
        return False, {
            "status": "empty_no_runs",
            "checks": {k: False for k in check_keys},
            "discrepancies": ["No completed runs exist to verify paired initialization."],
            "seed_reports": [],
        }

    if cancelled or status != "completed" or len(raw_rows) < scheduled_runs:
        discrepancies = [
            f"Study incomplete ({len(raw_rows)}/{scheduled_runs} completed cells); complete paired parity cannot be claimed."
        ]
    else:
        discrepancies = []

    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in raw_rows:
        by_seed.setdefault(int(r["seed"]), []).append(r)

    overall_checks = {k: True for k in check_keys}
    seed_reports: list[dict[str, Any]] = []

    for s in seed_list:
        s_rows = by_seed.get(s, [])
        if len(s_rows) < len(selected_groups):
            for k in check_keys:
                overall_checks[k] = False
            discrepancies.append(f"Seed {s}: only {len(s_rows)}/{len(selected_groups)} group cells completed.")
            seed_reports.append({"seed": s, "complete": False, "all_identical": False})
            continue

        ref_h = s_rows[0]["_parity_hashes"]
        seed_all_ok = True
        for r in s_rows:
            hashes = r["_parity_hashes"]
            row_parity: dict[str, bool] = {}
            for k in check_keys:
                ok = hashes.get(k) == ref_h.get(k) and bool(hashes.get(k))
                row_parity[k] = ok
                if not ok:
                    overall_checks[k] = False
                    seed_all_ok = False
                    discrepancies.append(f"Seed {s} group {r['group_id']}: mismatch on {k}")
            r["initialization_parity"] = {
                "terrain_identical": row_parity["terrain"],
                "environment_identical": row_parity["environment"],
                "initial_food_identical": row_parity["foods"],
                "positions_movement_identical": row_parity["founder_positions_and_movement"],
                "founder_energy_identical": row_parity["founder_energy"],
                "physical_founders_identical": row_parity["founder_physical_genome"],
            }
        seed_reports.append({"seed": s, "complete": True, "all_identical": seed_all_ok})

    for r in raw_rows:
        r.pop("_parity_hashes", None)
        if "initialization_parity" not in r:
            r["initialization_parity"] = {
                "terrain_identical": False,
                "environment_identical": False,
                "initial_food_identical": False,
                "positions_movement_identical": False,
                "founder_energy_identical": False,
                "physical_founders_identical": False,
            }

    verified = (
        status == "completed"
        and not cancelled
        and len(raw_rows) == scheduled_runs
        and len(discrepancies) == 0
        and all(overall_checks.values())
    )
    return verified, {
        "status": "verified" if verified else ("incomplete" if cancelled or len(raw_rows) < scheduled_runs else "mismatch_detected"),
        "checks": overall_checks,
        "discrepancies": discrepancies,
        "seed_reports": seed_reports,
    }


def _compute_ablation_result_sha256(payload: dict[str, Any]) -> str:
    """Compute an unkeyed SHA-256 digest for accidental corruption detection (not cryptographic auth)."""
    clean = {k: v for k, v in payload.items() if k != "result_sha256"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _save_ablation_manifest(manifest_path: Path, payload: dict[str, Any]) -> None:
    clean = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    # Unkeyed SHA-256 checksum for accidental corruption detection (not cryptographic HMAC authentication).
    clean["manifest_sha256"] = hashlib.sha256(
        json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    rr._atomic_write_json(manifest_path, clean)


def _validate_ablation_manifest(
    study_id: str,
    manifest: Any,
    *,
    allow_historical_versions: bool = False,
) -> tuple[
    SimulationConfig,
    list[str],
    list[int],
    int,
    int,
    list[int],
    int,
    bool,
    str,
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    (
        base_cfg,
        selected_groups,
        seed_list,
        max_ticks,
        pop,
        ev_seeds,
        ev_ticks,
        eval_bench,
        expected_fp,
        existing_completed,
        existing_partial,
        _meta,
    ) = _validate_ablation_manifest_with_meta(
        study_id, manifest, allow_historical_versions=allow_historical_versions
    )
    return (
        base_cfg,
        selected_groups,
        seed_list,
        max_ticks,
        pop,
        ev_seeds,
        ev_ticks,
        eval_bench,
        expected_fp,
        existing_completed,
        existing_partial,
    )


def _validate_ablation_manifest_with_meta(
    study_id: str,
    manifest: Any,
    *,
    allow_historical_versions: bool = False,
) -> tuple[
    SimulationConfig,
    list[str],
    list[int],
    int,
    int,
    list[int],
    int,
    bool,
    str,
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    """Validate ablation manifest checksum, schema, provenance, config fingerprint, cell records, and compatibility tier."""
    rr.assert_all_finite_json(manifest, f"ablation_manifest[{study_id}]")
    if not isinstance(manifest, dict):
        raise rr.ResearchCheckpointError(f"Ablation manifest for '{study_id}' must be a JSON object")
    if manifest.get("compatibility_tag") != ABLATION_COMPATIBILITY_TAG:
        raise rr.ResearchCheckpointError(
            f"Incompatible ablation study compatibility_tag '{manifest.get('compatibility_tag')}'"
        )
    man_schema = str(manifest.get("schema_version", ""))
    allowed_hist_schemas = {"3.1.0", "3.2.0"} if allow_historical_versions else set()
    if man_schema != SAVE_SCHEMA_VERSION and man_schema not in allowed_hist_schemas:
        raise rr.ResearchCheckpointError(
            f"Incompatible ablation schema_version '{manifest.get('schema_version')}' (expected '{SAVE_SCHEMA_VERSION}')"
        )

    exp_msha = manifest.get("manifest_sha256")
    has_msha = False
    if isinstance(exp_msha, str) and exp_msha:
        clean_m = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        comp_msha = hashlib.sha256(
            json.dumps(clean_m, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if comp_msha != exp_msha:
            raise rr.ResearchCheckpointError("Ablation manifest SHA-256 checksum verification failed")
        has_msha = True

    if str(manifest.get("study_id")) != study_id:
        raise rr.ResearchCheckpointError("Ablation manifest study_id mismatch")

    try:
        base_cfg = SimulationConfig.model_validate(manifest["base_config"])
    except Exception as exc:
        raise rr.ResearchCheckpointError(f"Invalid ablation manifest base_config: {exc}") from exc

    selected_groups = manifest.get("group_order")
    if not isinstance(selected_groups, list) or not selected_groups:
        raise rr.ResearchCheckpointError("Ablation manifest group_order must be a non-empty list")
    selected_groups = [str(g) for g in selected_groups]
    if len(set(selected_groups)) != len(selected_groups) or any(g not in _STUDY_GROUPS for g in selected_groups):
        raise rr.ResearchCheckpointError("Ablation manifest contains invalid or duplicate group_order entries")

    raw_seeds = manifest.get("seeds")
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise rr.ResearchCheckpointError("Ablation manifest seeds must be a non-empty list")
    seed_list = [int(s) for s in raw_seeds]
    if len(set(seed_list)) != len(seed_list):
        raise rr.ResearchCheckpointError("Corrupted ablation manifest contains duplicate seeds")

    max_ticks = int(manifest.get("max_ticks", 0))
    pop = int(manifest.get("population_size", 0))
    if max_ticks < 1 or pop < 1 or pop > int(base_cfg.world.max_population):
        raise rr.ResearchCheckpointError("Ablation manifest invalid max_ticks or population_size")
    ev_seeds = [int(s) for s in manifest.get("eval_seeds", [])]
    ev_ticks = int(manifest.get("eval_max_ticks", 0))
    eval_bench = bool(manifest.get("evaluate_benchmarks", True))
    if eval_bench and (not ev_seeds or len(set(ev_seeds)) != len(ev_seeds) or ev_ticks < 1):
        raise rr.ResearchCheckpointError("Ablation manifest invalid evaluation seed/tick settings")

    man_code_ver_pre = str(manifest.get("code_version", ""))
    _, _, parsed_ec = rr._parse_manifest_execution_config(
        manifest.get("execution_config"),
        require_complete=(man_code_ver_pre == rr.RESEARCH_CODE_VERSION),
        label=f"Ablation study '{study_id}'",
    )
    if (
        not allow_historical_versions
        and isinstance(parsed_ec, dict)
        and bool((parsed_ec.get("storage_config") or {}).get("enabled", False))
    ):
        raise rr.IncompatibleCheckpointError(
            f"Ablation study '{study_id}' specifies unsupported LongHorizonStorageConfig(enabled=True)."
        )
    expected_fp = _study_config_fingerprint(
        base_cfg=manifest["base_config"],
        selected_groups=selected_groups,
        seed_list=seed_list,
        max_ticks=max_ticks,
        eval_seeds=ev_seeds,
        eval_max_ticks=ev_ticks,
        evaluate_benchmarks=eval_bench,
        execution_config=(
            parsed_ec
            if man_code_ver_pre == rr.RESEARCH_CODE_VERSION or manifest.get("execution_config") is not None
            else None
        ),
    )
    if str(manifest.get("config_fingerprint", "")) != expected_fp:
        raise rr.ResearchCheckpointError("Ablation manifest config_fingerprint mismatch")

    sessions = manifest.get("sessions")
    if sessions is not None and (not isinstance(sessions, list) or any(not isinstance(s, dict) for s in sessions)):
        raise rr.ResearchCheckpointError("Ablation manifest sessions must be a list of objects")

    group_cfg_map = {gid: configure_group_simulation(base_cfg, gid, seed_list[0]) for gid in selected_groups}
    seed_set = set(seed_list)
    completed_raw = manifest.get("completed_cells", [])
    partial_raw = manifest.get("partial_cells", [])
    if not isinstance(completed_raw, list) or not isinstance(partial_raw, list):
        raise rr.ResearchCheckpointError("Ablation manifest cell lists must be arrays")

    existing_completed: dict[str, dict[str, Any]] = {}
    for r in completed_raw:
        _validate_ablation_cell_record(
            r,
            expected_group_cfg_map=group_cfg_map,
            expected_seeds=seed_set,
            expected_max_ticks=max_ticks,
            label="Manifest completed_cells",
            require_parity=True,
        )
        ck = str(r["cell_key"])
        if ck in existing_completed:
            raise rr.ResearchCheckpointError(f"Duplicate completed cell '{ck}' in ablation manifest")
        if isinstance(sessions, list) and "execution_session_index" in r:
            s_idx = int(r["execution_session_index"])
            if s_idx < 0 or s_idx >= len(sessions):
                raise rr.ResearchCheckpointError(
                    f"Manifest completed cell '{ck}' has out-of-range execution_session_index {s_idx}"
                )
        existing_completed[ck] = r

    existing_partial: dict[str, dict[str, Any]] = {}
    for r in partial_raw:
        _validate_ablation_cell_record(
            r,
            expected_group_cfg_map=group_cfg_map,
            expected_seeds=seed_set,
            expected_max_ticks=max_ticks,
            label="Manifest partial_cells",
            require_parity=True,
        )
        ck = str(r["cell_key"])
        if ck in existing_partial:
            raise rr.ResearchCheckpointError(f"Duplicate partial cell '{ck}' in ablation manifest")
        if ck in existing_completed:
            raise rr.ResearchCheckpointError(
                f"Cell '{ck}' overlaps completed_cells and partial_cells in ablation manifest"
            )
        if isinstance(sessions, list) and "execution_session_index" in r:
            s_idx = int(r["execution_session_index"])
            if s_idx < 0 or s_idx >= len(sessions):
                raise rr.ResearchCheckpointError(
                    f"Manifest partial cell '{ck}' has out-of-range execution_session_index {s_idx}"
                )
        existing_partial[ck] = r

    raw_status = str(manifest.get("status", "unknown"))
    expected_total_cells = len(selected_groups) * len(seed_list)
    if raw_status == "completed" and len(existing_completed) != expected_total_cells:
        raise rr.ResearchCheckpointError(
            f"Ablation manifest status is 'completed' but completed_cells ({len(existing_completed)}) "
            f"!= total scheduled cells ({expected_total_cells})"
        )

    man_code_ver = str(manifest.get("code_version", ""))
    eff_wt = (
        1
        if isinstance(parsed_ec, dict) and bool((parsed_ec.get("compute_config") or {}).get("single_thread_blas_in_workers"))
        else None
    )
    compat = rr.classify_artifact_compatibility(
        artifact_kind="ablation study",
        code_version=man_code_ver,
        provenance=manifest.get("provenance"),
        has_manifest_sha256=has_msha,
        raw_status=raw_status,
        allow_legacy_without_sha256=False,
        effective_worker_threads=eff_wt,
    )

    if not allow_historical_versions and compat["tier"] != "current":
        if compat["tier"] == "unknown_source_revision":
            raise rr.UnknownSourceRevisionError(
                f"Ablation study '{study_id}' carries unrecognized code_version/source revision "
                f"('{compat['code_version']}') and cannot be resumed under '{rr.RESEARCH_CODE_VERSION}'."
            )
        raise rr.ResearchCheckpointError(
            f"Incompatible ablation code_version '{man_code_ver}' for resume (expected '{rr.RESEARCH_CODE_VERSION}'); "
            "valid historical completed studies support read-only viewing/export only."
        )

    return (
        base_cfg,
        selected_groups,
        seed_list,
        max_ticks,
        pop,
        ev_seeds,
        ev_ticks,
        eval_bench,
        expected_fp,
        existing_completed,
        existing_partial,
        compat,
    )


def _same_metric_number_or_none(a: Any, b: Any, *, tol: float = 1e-4) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    try:
        fa = float(a)
        fb = float(b)
    except (TypeError, ValueError):
        return a == b
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return False
    return math.isclose(fa, fb, rel_tol=0.0, abs_tol=tol)


def _validate_stat_block(obs: Any, exp: dict[str, Any], *, ctx: str, keys: tuple[str, ...], tol: float = 1e-4) -> None:
    if not isinstance(obs, dict):
        raise rr.ResearchCheckpointError(f"{ctx} must be a JSON object")
    for k in keys:
        ov = obs.get(k)
        ev = exp.get(k)
        if k in ("n_valid", "n_total", "n", "wins_b", "wins_a", "ties"):
            if ev is None:
                if ov is not None:
                    raise rr.ResearchCheckpointError(f"{ctx}.{k} ({ov}) contradicts recomputed value (None)")
            elif ov is None or isinstance(ov, bool) or int(ov) != int(ev):
                raise rr.ResearchCheckpointError(f"{ctx}.{k} ({ov}) contradicts recomputed value ({ev})")
        else:
            if not _same_metric_number_or_none(ov, ev, tol=tol):
                raise rr.ResearchCheckpointError(f"{ctx}.{k} ({ov}) contradicts recomputed value ({ev})")


def _validate_ablation_result_against_manifest(
    study_id: str,
    res: Any,
    manifest: dict[str, Any],
    *,
    base_cfg: SimulationConfig,
    selected_groups: list[str],
    seed_list: list[int],
    max_ticks: int,
    expected_fp: str,
    completed_map: dict[str, dict[str, Any]],
    require_result_sha256: bool = True,
) -> None:
    """Verify a finalized study_result.json checksum, provenance, raw cell parity, and full recomputed statistics."""
    rr.assert_all_finite_json(res, f"study_result[{study_id}]")
    if not isinstance(res, dict):
        raise rr.ResearchCheckpointError("study_result.json must be a JSON object")
    exp_sha = res.get("result_sha256")
    if isinstance(exp_sha, str) and exp_sha:
        if _compute_ablation_result_sha256(res) != exp_sha:
            raise rr.ResearchCheckpointError("study_result.json SHA-256 integrity checksum verification failed")
    elif require_result_sha256:
        raise rr.ResearchCheckpointError("study_result.json missing required result_sha256 integrity checksum")

    if str(res.get("study_id")) != study_id:
        raise rr.ResearchCheckpointError("study_result.json study_id mismatch")
    if res.get("status") != manifest.get("status"):
        raise rr.ResearchCheckpointError("study_result.json status does not match manifest")
    if res.get("group_order") != selected_groups or [int(s) for s in res.get("seeds", [])] != seed_list:
        raise rr.ResearchCheckpointError("study_result.json group_order or seeds mismatch against manifest")
    if int(res.get("max_ticks", -1)) != max_ticks:
        raise rr.ResearchCheckpointError("study_result.json max_ticks does not match manifest")
    if int(res.get("population_size", -1)) != int(manifest.get("population_size", -2)):
        raise rr.ResearchCheckpointError("study_result.json population_size does not match manifest")
    eval_bench = bool(manifest.get("evaluate_benchmarks", True))
    if bool(res.get("evaluate_benchmarks", eval_bench)) != eval_bench:
        raise rr.ResearchCheckpointError("study_result.json evaluate_benchmarks does not match manifest")
    if eval_bench:
        exp_es = [int(s) for s in manifest.get("eval_seeds", [])]
        exp_et = int(manifest.get("eval_max_ticks", 0))
        if [int(s) for s in res.get("eval_seeds", [])] != exp_es or int(res.get("eval_max_ticks", -1)) != exp_et:
            raise rr.ResearchCheckpointError("study_result.json evaluation seeds/ticks do not match manifest")

    total_cells = len(seed_list) * len(selected_groups)
    if int(res.get("scheduled_runs", -1)) != total_cells or int(res.get("completed_runs", -1)) != len(completed_map):
        raise rr.ResearchCheckpointError("study_result.json scheduled_runs or completed_runs mismatch")
    exp_interrupted = max(0, total_cells - len(completed_map))
    if "interrupted_runs" in res and int(res.get("interrupted_runs", -1)) != exp_interrupted:
        raise rr.ResearchCheckpointError("study_result.json interrupted_runs mismatch")

    res_prov = res.get("provenance")
    man_prov = manifest["provenance"]
    if not isinstance(res_prov, dict):
        raise rr.ResearchCheckpointError("study_result.json missing provenance metadata")
    if res_prov.get("config_fingerprint") != expected_fp:
        raise rr.ResearchCheckpointError("study_result.json config_fingerprint mismatch against manifest")
    for pk in ("code_version", "source_fingerprint", "python_version", "numpy_version"):
        if str(res_prov.get(pk, "")) != str(man_prov.get(pk, "")):
            raise rr.ResearchCheckpointError(f"study_result.json provenance '{pk}' does not match manifest provenance")
    if manifest.get("execution_config") is not None and res.get("execution_config") != manifest.get("execution_config"):
        raise rr.ResearchCheckpointError("study_result.json execution_config does not match manifest execution_config")

    raw_runs = res.get("raw_runs")
    if not isinstance(raw_runs, list) or len(raw_runs) != len(completed_map):
        raise rr.ResearchCheckpointError("study_result.json raw_runs count does not match manifest completed_cells")

    group_cfg_map = {gid: configure_group_simulation(base_cfg, gid, seed_list[0]) for gid in selected_groups}
    seed_set = set(seed_list)
    seen_keys: set[str] = set()
    by_group_rows: dict[str, list[dict[str, Any]]] = {gid: [] for gid in selected_groups}
    by_group_seed: dict[tuple[str, int], dict[str, Any]] = {}
    consistent_fields = (
        "cell_index",
        "short_label",
        "category",
        "status",
        "partial",
        "prior_ticks_completed",
        "session_ticks_executed",
        "final_tick",
        "canonical_state_hash",
        "saved_checkpoint_file",
        "extinct",
        "extinction_tick",
        "predator_extinction",
        "final_population",
        "mean_population",
        "peak_population",
        "herbivores",
        "omnivores",
        "carnivores",
        "total_births",
        "total_deaths",
        "total_mutations",
        "current_max_generation",
        "historical_max_generation",
        "genetic_diversity",
        "neural_diversity",
        "behavioral_entropy",
        "mean_connection_density",
        "mean_abs_selection_intensity",
        "avg_energy",
        "total_food_available",
        "max_energy_residual",
        "early_composite_score",
        "late_composite_score",
        "composite_improvement_delta",
        "early_foraging_eff",
        "late_foraging_eff",
        "foraging_improvement_delta",
        "early_familiar_score",
        "late_familiar_score",
        "early_unseen_score",
        "late_unseen_score",
        "unseen_improvement_delta",
        "early_generalization_index",
        "late_generalization_index",
        "benchmark_baseline_generation",
        "benchmark_latest_generation",
        "benchmark_baseline_is_gen1",
        "benchmark_generations_evaluated",
        "wall_seconds",
        "cpu_seconds",
        "session_wall_seconds",
        "session_cpu_seconds",
        "execution_session_index",
    )
    for row in raw_runs:
        _validate_ablation_cell_record(
            row,
            expected_group_cfg_map=group_cfg_map,
            expected_seeds=seed_set,
            expected_max_ticks=max_ticks,
            label="study_result raw_runs",
            require_parity=False,
        )
        ck = str(row["cell_key"])
        if ck in seen_keys or ck not in completed_map:
            raise rr.ResearchCheckpointError(f"study_result raw_runs contains unexpected/duplicate cell '{ck}'")
        seen_keys.add(ck)
        man_row = completed_map[ck]
        for fk in consistent_fields:
            rv = row.get(fk)
            mv = man_row.get(fk)
            if isinstance(rv, float) or isinstance(mv, float):
                if not _same_metric_number_or_none(rv, mv, tol=1e-9):
                    raise rr.ResearchCheckpointError(
                        f"study_result cell '{ck}' metric '{fk}' ({rv}) contradicts manifest ({mv})"
                    )
            elif rv != mv:
                raise rr.ResearchCheckpointError(
                    f"study_result cell '{ck}' metric '{fk}' ({rv}) contradicts manifest ({mv})"
                )
        by_group_rows[str(row["group_id"])].append(row)
        by_group_seed[(str(row["group_id"]), int(row["seed"]))] = row

    # Recompute paired initialization report from manifest's _parity_hashes without mutating manifest
    parity_rows_copy = [json.loads(json.dumps(r)) for r in completed_map.values()]
    exp_parity_ok, exp_parity_report = _compute_paired_initialization_report(
        status=str(manifest.get("status", "unknown")),
        cancelled=(str(manifest.get("status")) == "cancelled"),
        seed_list=seed_list,
        selected_groups=selected_groups,
        raw_rows=parity_rows_copy,
        scheduled_runs=total_cells,
    )
    if bool(res.get("paired_initialization_verified")) != exp_parity_ok:
        raise rr.ResearchCheckpointError("study_result.json paired_initialization_verified contradicts manifest parity hashes")
    obs_parity_report = res.get("paired_initialization_report")
    if not isinstance(obs_parity_report, dict):
        raise rr.ResearchCheckpointError("study_result.json missing paired_initialization_report")
    if obs_parity_report.get("status") != exp_parity_report["status"] or obs_parity_report.get("checks") != exp_parity_report["checks"]:
        raise rr.ResearchCheckpointError("study_result.json paired_initialization_report contradicts manifest parity hashes")
    if obs_parity_report.get("seed_reports") != exp_parity_report["seed_reports"]:
        raise rr.ResearchCheckpointError("study_result.json paired_initialization_report seed_reports contradicts manifest")
    parity_by_ck = {str(r["cell_key"]): r.get("initialization_parity") for r in parity_rows_copy}
    for row in raw_runs:
        if "initialization_parity" in row and row["initialization_parity"] != parity_by_ck.get(str(row["cell_key"])):
            raise rr.ResearchCheckpointError(
                f"study_result cell '{row['cell_key']}' initialization_parity contradicts manifest"
            )

    # Full recomputation of every group_summaries metric block & count
    group_summaries = res.get("group_summaries")
    if not isinstance(group_summaries, dict) or set(group_summaries.keys()) != set(selected_groups):
        raise rr.ResearchCheckpointError("study_result.json group_summaries missing or mismatched against group_order")
    summary_stat_keys = ("n_valid", "n_total", "mean", "median", "std", "ci95", "min", "max")
    for gid in selected_groups:
        gs = group_summaries.get(gid)
        if not isinstance(gs, dict):
            raise rr.ResearchCheckpointError(f"study_result group_summaries['{gid}'] must be an object")
        exp_gs = _build_group_summary(gid, by_group_rows[gid], len(seed_list))
        for key in ("group_id", "short_label", "category", "n_scheduled", "n_completed", "n_interrupted", "n_extinct", "predator_extinction_count"):
            if gs.get(key) != exp_gs[key]:
                raise rr.ResearchCheckpointError(
                    f"study_result group_summaries['{gid}'].{key} ({gs.get(key)}) contradicts raw_runs ({exp_gs[key]})"
                )
        for rate_key in ("extinction_rate", "predator_extinction_rate"):
            if not _same_metric_number_or_none(gs.get(rate_key), exp_gs[rate_key], tol=1e-4):
                raise rr.ResearchCheckpointError(
                    f"study_result group_summaries['{gid}'].{rate_key} ({gs.get(rate_key)}) contradicts raw_runs ({exp_gs[rate_key]})"
                )
        for metric_name in _CORE_SUMMARY_METRICS:
            _validate_stat_block(
                gs.get(metric_name),
                exp_gs[metric_name],
                ctx=f"study_result group_summaries['{gid}'].{metric_name}",
                keys=summary_stat_keys,
                tol=1e-4,
            )

    # Full recomputation of paired_comparisons
    obs_comps = res.get("paired_comparisons")
    exp_comps = _compute_paired_comparisons(selected_groups, by_group_seed, seed_list)
    if not isinstance(obs_comps, list) or len(obs_comps) != len(exp_comps):
        raise rr.ResearchCheckpointError("study_result.json paired_comparisons count or type contradicts raw_runs")
    paired_stat_keys = ("n", "mean_diff", "std_diff", "ci95", "paired_t", "cohens_dz", "wins_b", "wins_a", "ties")
    for idx, (oc, ec) in enumerate(zip(obs_comps, exp_comps)):
        if not isinstance(oc, dict):
            raise rr.ResearchCheckpointError(f"study_result paired_comparisons[{idx}] must be an object")
        for ck_field in ("contrast", "group_a", "group_b", "n_paired_seeds"):
            if oc.get(ck_field) != ec[ck_field]:
                raise rr.ResearchCheckpointError(
                    f"study_result paired_comparisons[{idx}].{ck_field} contradicts raw_runs"
                )
        om = oc.get("metrics")
        if not isinstance(om, dict) or set(om.keys()) != set(ec["metrics"].keys()):
            raise rr.ResearchCheckpointError(f"study_result paired_comparisons[{idx}].metrics keys mismatch")
        for m_name, em_block in ec["metrics"].items():
            _validate_stat_block(
                om.get(m_name),
                em_block,
                ctx=f"study_result paired_comparisons[{idx}].metrics.{m_name}",
                keys=paired_stat_keys,
                tol=1e-4,
            )

    # Full recomputation of factorial_interactions
    obs_facts = res.get("factorial_interactions", [])
    exp_facts = _compute_factorial_interactions(selected_groups, by_group_seed, seed_list)
    if not isinstance(obs_facts, list) or len(obs_facts) != len(exp_facts):
        raise rr.ResearchCheckpointError("study_result.json factorial_interactions count contradicts raw_runs")
    for idx, (of, ef) in enumerate(zip(obs_facts, exp_facts)):
        if not isinstance(of, dict):
            raise rr.ResearchCheckpointError(f"study_result factorial_interactions[{idx}] must be an object")
        for fk_field in ("interaction", "contrast_formula", "n_paired_seeds"):
            if of.get(fk_field) != ef[fk_field]:
                raise rr.ResearchCheckpointError(
                    f"study_result factorial_interactions[{idx}].{fk_field} contradicts raw_runs"
                )
        om = of.get("metrics")
        if not isinstance(om, dict) or set(om.keys()) != set(ef["metrics"].keys()):
            raise rr.ResearchCheckpointError(f"study_result factorial_interactions[{idx}].metrics keys mismatch")
        for m_name, em_block in ef["metrics"].items():
            _validate_stat_block(
                om.get(m_name),
                em_block,
                ctx=f"study_result factorial_interactions[{idx}].metrics.{m_name}",
                keys=paired_stat_keys,
                tol=1e-4,
            )

    # Recompute evidence_level honestly
    exp_ev_level, _ = classify_evidence_level(
        status=str(manifest.get("status", "unknown")),
        cancelled=(str(manifest.get("status")) == "cancelled"),
        scheduled_runs=total_cells,
        completed_runs=len(raw_runs),
        seed_list=seed_list,
        selected_groups=selected_groups,
        raw_rows=raw_runs,
        max_ticks=max_ticks,
        paired_init_verified=exp_parity_ok,
        evaluate_benchmarks=eval_bench,
        preregistered=bool(manifest.get("preregistered", False)),
    )
    if res.get("evidence_level") != exp_ev_level:
        raise rr.ResearchCheckpointError(
            f"study_result.json evidence_level '{res.get('evidence_level')}' contradicts recomputed classification '{exp_ev_level}'"
        )


def _execute_ablation_internal(
    *,
    study_id: str,
    study_dir: Path,
    manifest_path: Path,
    profile: str,
    prof_label: str,
    base_cfg: SimulationConfig,
    selected_groups: list[str],
    seed_list: list[int],
    max_ticks: int,
    population_size: int,
    ev_seeds: list[int],
    ev_ticks: int,
    evaluate_benchmarks: bool,
    parallel_workers: int,
    checkpoint_interval: int,
    config_fingerprint: str,
    existing_completed: dict[str, dict[str, Any]],
    existing_partial: dict[str, dict[str, Any]],
    prior_wall_s: float,
    cancel_event: threading.Event | None,
    pause_event: threading.Event | None,
    progress_cb: Callable[..., None] | None,
    state_cb: Callable[[str], None] | None,
    debug_inject_energy_delta: tuple[int, float] | None = None,
    lease_ctx: tuple[Path, str] | None = None,
    preregistered: bool = False,
    creation_provenance: dict[str, Any] | None = None,
    sessions: list[dict[str, Any]] | None = None,
    session_index: int = 0,
    session_provenance: dict[str, Any] | None = None,
    mixed_env_used: bool = False,
    compute_config: object | None = None,
    storage_config: object | None = None,
) -> dict[str, Any]:
    norm_comp, norm_stor, exec_cfg = rr._normalize_execution_config(compute_config, storage_config)  # type: ignore[arg-type]
    if norm_stor.enabled:
        raise ValueError(
            "LongHorizonStorageConfig(enabled=True) is not supported for ablation studies; "
            "set storage_config=LongHorizonStorageConfig(enabled=False) or omit storage_config."
        )
    lease_mgr = nullcontext(lease_ctx) if lease_ctx is not None else rr.campaign_lease(study_dir, study_id)
    with lease_mgr as (lease_path, owner_id):
        rr._clean_orphan_temps(study_dir)
        t_start = time.perf_counter()
        cur_sess_prov = (
            dict(session_provenance)
            if session_provenance is not None
            else rr.get_runtime_provenance_metadata(ABLATION_COMPATIBILITY_TAG)
        )
        frozen_creation_prov = dict(creation_provenance) if creation_provenance is not None else dict(cur_sess_prov)
        sessions_list = list(sessions) if sessions is not None else [
            {
                "session_index": int(session_index),
                "started_at": round(time.time(), 3),
                "mixed_environment": False,
                "environment_mismatches": [],
                **cur_sess_prov,
            }
        ]

        all_cells: list[tuple[int, int, str]] = []
        idx_counter = 0
        for s in seed_list:
            for gid in selected_groups:
                all_cells.append((idx_counter, s, gid))
                idx_counter += 1

        pending_tasks: list[dict[str, Any]] = []
        cell_states: dict[str, dict[str, Any]] = {}
        prior_ticks_total = 0

        for cell_idx, s, gid in all_cells:
            ckey = _cell_key(gid, s)
            if ckey in existing_completed:
                rec = existing_completed[ckey]
                prior_ticks_total += int(rec["final_tick"])
                cell_states[ckey] = {
                    "cell_key": ckey,
                    "group_id": gid,
                    "seed": s,
                    "cell_index": cell_idx,
                    "tick": int(rec["final_tick"]),
                    "max_ticks": max_ticks,
                    "state": "completed",
                    "checkpoint_file": rec.get("saved_checkpoint_file"),
                }
                continue

            prev_part = existing_partial.get(ckey)
            cand_paths: list[Path] = []
            if prev_part and prev_part.get("saved_checkpoint_file"):
                cand_paths.append(Path(str(prev_part["saved_checkpoint_file"])))
            det_cp = _checkpoint_file_for_cell(study_dir, gid, s, cell_idx)
            if det_cp.exists() and det_cp not in cand_paths:
                cand_paths.append(det_cp)

            resume_cp: str | None = None
            verified_tick = 0
            group_cfg = configure_group_simulation(base_cfg, gid, s)
            for cand in cand_paths:
                if cand.exists():
                    info = _load_and_verify_cell_checkpoint(
                        cand,
                        expected_study_id=study_id,
                        expected_group_id=gid,
                        expected_seed=s,
                        expected_cell_index=cell_idx,
                        expected_config_fingerprint=config_fingerprint,
                        expected_max_ticks=max_ticks,
                        expected_group_cfg=group_cfg,
                        expected_execution_config=exec_cfg,
                    )
                    resume_cp = str(cand)
                    verified_tick = int(info["tick"])
                    break
                elif prev_part and prev_part.get("saved_checkpoint_file") == str(cand):
                    raise rr.MissingCheckpointError(
                        f"Missing expected ablation cell checkpoint '{cand}' for {ckey}"
                    )

            prior_ticks_total += verified_tick
            cell_states[ckey] = {
                "cell_key": ckey,
                "group_id": gid,
                "seed": s,
                "cell_index": cell_idx,
                "tick": verified_tick,
                "max_ticks": max_ticks,
                "state": "queued",
                "checkpoint_file": resume_cp,
            }
            pending_tasks.append(
                {
                    "study_id": study_id,
                    "study_dir": str(study_dir),
                    "group_id": gid,
                    "seed": s,
                    "cell_index": cell_idx,
                    "max_ticks": max_ticks,
                    "eval_seeds": ev_seeds,
                    "eval_max_ticks": ev_ticks,
                    "evaluate_benchmarks": evaluate_benchmarks,
                    "checkpoint_interval": checkpoint_interval,
                    "config_fingerprint": config_fingerprint,
                    "base_config": base_cfg.model_dump(mode="json"),
                    "resume_checkpoint_file": resume_cp,
                    "prior_wall_seconds": float(prev_part.get("wall_seconds", 0.0)) if prev_part else 0.0,
                    "prior_cpu_seconds": float(prev_part.get("cpu_seconds", 0.0)) if prev_part else 0.0,
                    "_debug_inject_energy_delta": debug_inject_energy_delta,
                    "execution_session_index": int(session_index),
                    "runtime_provenance": cur_sess_prov,
                    "compute_config": norm_comp.to_dict(),
                    "storage_config": norm_stor.to_dict(),
                    "execution_config": exec_cfg,
                }
            )

        total_cells = len(all_cells)
        total_ticks_budget = max(1, total_cells * max_ticks)

        def _emit_parent_progress() -> None:
            if progress_cb is None:
                return
            done_ticks = sum(int(st.get("tick", 0)) for st in cell_states.values())
            done_cells = sum(1 for st in cell_states.values() if st.get("state") == "completed")
            details = {
                "study_id": study_id,
                "completed_cells": done_cells,
                "total_cells": total_cells,
                "completed_ticks": done_ticks,
                "total_ticks": total_ticks_budget,
            }
            try:
                progress_cb(done_ticks, total_ticks_budget, details)
            except TypeError:
                progress_cb(done_ticks, total_ticks_budget)

        def _persist_manifest(cur_status: str, err: str | None = None, cum_wall: float | None = None) -> None:
            comp_list = [existing_completed[_cell_key(g, s)] for _, s, g in all_cells if _cell_key(g, s) in existing_completed]
            part_list = [
                existing_partial[_cell_key(g, s)]
                for _, s, g in all_cells
                if _cell_key(g, s) in existing_partial and _cell_key(g, s) not in existing_completed
            ]
            manifest = {
                "study_id": study_id,
                "compatibility_tag": ABLATION_COMPATIBILITY_TAG,
                "schema_version": SAVE_SCHEMA_VERSION,
                "code_version": rr.RESEARCH_CODE_VERSION,
                "provenance": frozen_creation_prov,
                "sessions": sessions_list,
                "mixed_environment_used": bool(mixed_env_used),
                "reproducibility_guarantee": (
                    "mixed_environment_not_bit_identical" if mixed_env_used else "same_environment_deterministic"
                ),
                "profile": profile,
                "label": prof_label,
                "preregistered": bool(preregistered),
                "config_fingerprint": config_fingerprint,
                "execution_config": exec_cfg,
                "status": cur_status,
                "error": err,
                "base_config": base_cfg.model_dump(mode="json"),
                "group_order": selected_groups,
                "seeds": seed_list,
                "max_ticks": max_ticks,
                "population_size": population_size,
                "eval_seeds": ev_seeds,
                "eval_max_ticks": ev_ticks,
                "evaluate_benchmarks": evaluate_benchmarks,
                "checkpoint_interval": checkpoint_interval,
                "parallel_workers": parallel_workers,
                "cell_states": cell_states,
                "completed_cells": comp_list,
                "partial_cells": part_list,
                "cumulative_wall_seconds": round(cum_wall if cum_wall is not None else prior_wall_s, 4),
                "updated_at": time.time(),
            }
            _save_ablation_manifest(manifest_path, manifest)
            rr._refresh_campaign_lease(lease_path, study_id, owner_id)

        def _cancel_chk() -> bool:
            return bool(cancel_event is not None and cancel_event.is_set())

        _persist_manifest("queued")
        _emit_parent_progress()

        eff_workers, cancelled_while_queued = rr._acquire_worker_slots(
            parallel_workers,
            len(pending_tasks),
            _cancel_chk,
            state_cb=state_cb,
        )
        cancelled = cancelled_while_queued
        failed_err: str | None = None
        use_mp = eff_workers > 1 and len(pending_tasks) > 1
        last_flush = time.perf_counter()

        try:
            if not cancelled and pending_tasks:
                if state_cb is not None and (pause_event is None or not pause_event.is_set()):
                    state_cb("running")
                _persist_manifest("running")

                if use_mp:
                    st_blas = bool(norm_comp.single_thread_blas_in_workers)
                    ctx = multiprocessing.get_context("spawn")
                    mp_cancel = ctx.Event()
                    mp_pause = ctx.Event()
                    mp_progress_q = ctx.Queue()

                    with rr.scoped_blas_threads(st_blas), ProcessPoolExecutor(
                        max_workers=eff_workers,
                        mp_context=ctx,
                        initializer=rr._init_worker_ipc,
                        initargs=(mp_cancel, mp_pause, mp_progress_q, st_blas),
                    ) as pool:
                        max_in_flight = eff_workers
                        next_idx = 0
                        active_futs: set[Any] = set()

                        while next_idx < len(pending_tasks) and len(active_futs) < max_in_flight and not _cancel_chk():
                            active_futs.add(pool.submit(_execute_single_ablation_cell, pending_tasks[next_idx]))
                            next_idx += 1

                        while active_futs:
                            if _cancel_chk() and not mp_cancel.is_set():
                                mp_cancel.set()
                                mp_pause.clear()
                                cancelled = True

                            if pause_event is not None:
                                if pause_event.is_set() and not mp_pause.is_set():
                                    mp_pause.set()
                                elif not pause_event.is_set() and mp_pause.is_set():
                                    mp_pause.clear()
                                    if state_cb is not None:
                                        state_cb("running")

                            should_flush = False
                            while True:
                                try:
                                    msg = mp_progress_q.get_nowait()
                                except Exception:
                                    break
                                ck = str(msg["cell_key"])
                                cell_states[ck] = {
                                    "cell_key": ck,
                                    "group_id": msg["group_id"],
                                    "seed": msg["seed"],
                                    "cell_index": msg["cell_index"],
                                    "tick": msg["tick"],
                                    "max_ticks": msg["max_ticks"],
                                    "state": msg["state"],
                                    "checkpoint_file": msg.get("checkpoint_file"),
                                }
                                if msg.get("checkpoint_saved"):
                                    should_flush = True
                                _emit_parent_progress()

                            if mp_pause.is_set() and not mp_cancel.is_set():
                                if not any(st.get("state") == "running" for st in cell_states.values()) and any(
                                    st.get("state") == "paused" for st in cell_states.values()
                                ):
                                    if state_cb is not None:
                                        state_cb("paused")
                                    should_flush = True

                            done_now = [f for f in list(active_futs) if f.done()]
                            for fut in done_now:
                                active_futs.remove(fut)
                                res = fut.result()
                                ck = str(res["cell_key"])
                                if res.get("partial"):
                                    existing_partial[ck] = res
                                    cell_states[ck]["state"] = "interrupted"
                                    cancelled = True
                                else:
                                    existing_completed[ck] = res
                                    existing_partial.pop(ck, None)
                                    cell_states[ck]["state"] = "completed"
                                _emit_parent_progress()
                                should_flush = True

                                while (
                                    next_idx < len(pending_tasks)
                                    and len(active_futs) < max_in_flight
                                    and not _cancel_chk()
                                    and not cancelled
                                ):
                                    active_futs.add(pool.submit(_execute_single_ablation_cell, pending_tasks[next_idx]))
                                    next_idx += 1

                            if should_flush or (time.perf_counter() - last_flush >= 0.5):
                                st_lbl = "paused" if mp_pause.is_set() else ("cancelling" if mp_cancel.is_set() else "running")
                                _persist_manifest(st_lbl)
                                last_flush = time.perf_counter()

                            if active_futs:
                                time.sleep(0.03)
                else:
                    def _seq_pause() -> bool:
                        return bool(pause_event is not None and pause_event.is_set())

                    def _seq_emit(msg: dict[str, Any]) -> None:
                        ck = str(msg["cell_key"])
                        cell_states[ck] = {
                            "cell_key": ck,
                            "group_id": msg["group_id"],
                            "seed": msg["seed"],
                            "cell_index": msg["cell_index"],
                            "tick": msg["tick"],
                            "max_ticks": msg["max_ticks"],
                            "state": msg["state"],
                            "checkpoint_file": msg.get("checkpoint_file"),
                        }
                        if msg.get("state") == "paused" and state_cb is not None:
                            state_cb("paused")
                            _persist_manifest("paused")
                        elif msg.get("state") == "running" and state_cb is not None and not _seq_pause():
                            state_cb("running")
                        elif msg.get("checkpoint_saved"):
                            _persist_manifest("running")
                        _emit_parent_progress()

                    for t in pending_tasks:
                        if _cancel_chk():
                            cancelled = True
                            break
                        res = _run_ablation_cell_core(t, _cancel_chk, _seq_pause, _seq_emit)
                        ck = str(res["cell_key"])
                        if res.get("partial"):
                            existing_partial[ck] = res
                            cell_states[ck]["state"] = "interrupted"
                            cancelled = True
                            _emit_parent_progress()
                            _persist_manifest("cancelling")
                            break
                        existing_completed[ck] = res
                        existing_partial.pop(ck, None)
                        cell_states[ck]["state"] = "completed"
                        _emit_parent_progress()
                        _persist_manifest("running")

        except Exception as exc:
            failed_err = str(exc)
            _persist_manifest("failed", err=failed_err, cum_wall=prior_wall_s + (time.perf_counter() - t_start))
            raise
        finally:
            rr._release_worker_slots(eff_workers)

        if _cancel_chk():
            cancelled = True

        # Only completed cells enter raw_runs (cancelled mid-cell runs live in partial_runs, never inflating completed_runs!)
        raw_rows = [json.loads(json.dumps(r)) for r in existing_completed.values()]
        group_pos = {gid: i for i, gid in enumerate(selected_groups)}
        seed_pos = {s: i for i, s in enumerate(seed_list)}
        raw_rows.sort(key=lambda r: (group_pos.get(r["group_id"], 999), seed_pos.get(int(r["seed"]), 999)))

        partial_rows = [
            json.loads(json.dumps({k: v for k, v in r.items() if k != "_parity_hashes"}))
            for k, r in existing_partial.items()
            if k not in existing_completed
        ]
        partial_rows.sort(key=lambda r: (group_pos.get(r["group_id"], 999), seed_pos.get(int(r["seed"]), 999)))

        final_status = "cancelled" if cancelled else ("incomplete" if len(raw_rows) < total_cells else "completed")
        wall_total = round(prior_wall_s + (time.perf_counter() - t_start), 3)
        _persist_manifest(final_status, cum_wall=wall_total)

        result = _assemble_ablation_result(
            study_id=study_id,
            manifest_path=manifest_path,
            profile=profile,
            prof_label=prof_label,
            final_status=final_status,
            cancelled=cancelled,
            failed_err=failed_err,
            wall_total=wall_total,
            eff_workers=eff_workers,
            max_ticks=max_ticks,
            population_size=population_size,
            seed_list=seed_list,
            ev_seeds=ev_seeds,
            ev_ticks=ev_ticks,
            evaluate_benchmarks=evaluate_benchmarks,
            base_cfg=base_cfg,
            selected_groups=selected_groups,
            raw_rows=raw_rows,
            partial_rows=partial_rows,
            config_fingerprint=config_fingerprint,
            preregistered=bool(preregistered),
            creation_provenance=frozen_creation_prov,
            sessions=sessions_list,
            mixed_env_used=mixed_env_used,
            execution_config=exec_cfg,
        )
        result["result_sha256"] = _compute_ablation_result_sha256(result)
        rr._atomic_write_json(study_dir / "study_result.json", result)
        return result

def _assemble_ablation_result(
    *,
    study_id: str,
    manifest_path: Path,
    profile: str,
    prof_label: str,
    final_status: str,
    cancelled: bool,
    failed_err: str | None,
    wall_total: float,
    eff_workers: int,
    max_ticks: int,
    population_size: int,
    seed_list: list[int],
    ev_seeds: list[int],
    ev_ticks: int,
    evaluate_benchmarks: bool,
    base_cfg: SimulationConfig,
    selected_groups: list[str],
    raw_rows: list[dict[str, Any]],
    partial_rows: list[dict[str, Any]],
    config_fingerprint: str,
    preregistered: bool = False,
    creation_provenance: dict[str, Any] | None = None,
    sessions: list[dict[str, Any]] | None = None,
    mixed_env_used: bool = False,
    execution_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic summaries, paired contrasts, parity checks, evidence classification, and provenance."""
    total_cells = len(seed_list) * len(selected_groups)
    all_parity_ok, parity_report = _compute_paired_initialization_report(
        status=final_status,
        cancelled=cancelled,
        seed_list=seed_list,
        selected_groups=selected_groups,
        raw_rows=raw_rows,
        scheduled_runs=total_cells,
    )

    by_group: dict[str, list[dict[str, Any]]] = {gid: [] for gid in selected_groups}
    by_group_seed: dict[tuple[str, int], dict[str, Any]] = {}
    for r in raw_rows:
        by_group.setdefault(r["group_id"], []).append(r)
        by_group_seed[(r["group_id"], int(r["seed"]))] = r

    group_summaries = {
        gid: _build_group_summary(gid, by_group[gid], len(seed_list))
        for gid in selected_groups
    }

    paired_comparisons = _compute_paired_comparisons(selected_groups, by_group_seed, seed_list)
    factorial_interactions = _compute_factorial_interactions(selected_groups, by_group_seed, seed_list)

    evidence_level, interp_warning = classify_evidence_level(
        status=final_status,
        cancelled=cancelled,
        scheduled_runs=total_cells,
        completed_runs=len(raw_rows),
        seed_list=seed_list,
        selected_groups=selected_groups,
        raw_rows=raw_rows,
        max_ticks=max_ticks,
        paired_init_verified=all_parity_ok,
        evaluate_benchmarks=evaluate_benchmarks,
        preregistered=bool(preregistered),
    )

    base_prov = (
        dict(creation_provenance)
        if creation_provenance is not None
        else rr.get_runtime_provenance_metadata(ABLATION_COMPATIBILITY_TAG)
    )
    prov = {
        **base_prov,
        "study_id": study_id,
        "manifest_path": str(manifest_path),
        "completion_status": final_status,
        "config_fingerprint": config_fingerprint,
        "seeds": seed_list,
        "eval_seeds": ev_seeds if evaluate_benchmarks else [],
        "eval_max_ticks": ev_ticks if evaluate_benchmarks else 0,
        "max_ticks": max_ticks,
        "population_size": population_size,
        "group_configs": {
            gid: configure_group_simulation(base_cfg, gid, seed_list[0]).model_dump(mode="json")
            for gid in selected_groups
        },
        "integrity_verification": (
            "Unkeyed SHA-256 digests on manifest.json and study_result.json provide accidental corruption detection, "
            "not cryptographic authentication."
        ),
        "cross_platform_floating_point_note": (
            "Exact canonical state hash parity is verified within identical OS/CPU/NumPy BLAS environments; "
            "cross-platform hardware or BLAS changes can cause tiny IEEE-754 rounding divergence over long horizons."
        ),
    }

    return {
        "study_id": study_id,
        "manifest_path": str(manifest_path),
        "profile": profile,
        "label": prof_label,
        "status": final_status,
        "evidence_level": evidence_level,
        "interpretation_warning": interp_warning,
        "cancelled": cancelled,
        "error": failed_err,
        "created_at_unix": round(time.time(), 3),
        "wall_seconds": wall_total,
        "workers_used": eff_workers,
        "max_ticks": max_ticks,
        "population_size": population_size,
        "seeds": seed_list,
        "eval_seeds": ev_seeds if evaluate_benchmarks else [],
        "eval_max_ticks": ev_ticks if evaluate_benchmarks else 0,
        "evaluate_benchmarks": evaluate_benchmarks,
        "base_config": base_cfg.model_dump(mode="json"),
        "group_order": selected_groups,
        "sessions": list(sessions or []),
        "mixed_environment_used": bool(mixed_env_used),
        "reproducibility_guarantee": (
            "mixed_environment_not_bit_identical" if mixed_env_used else "same_environment_deterministic"
        ),
        "execution_config": dict(execution_config or {}),
        "group_specs": {gid: asdict(_STUDY_GROUPS[gid]) for gid in selected_groups},
        "paired_initialization_verified": all_parity_ok,
        "paired_initialization_report": parity_report,
        "scheduled_runs": total_cells,
        "completed_runs": len(raw_rows),
        "interrupted_runs": max(0, total_cells - len(raw_rows)),
        "group_summaries": group_summaries,
        "paired_comparisons": paired_comparisons,
        "factorial_interactions": factorial_interactions,
        "provenance": prov,
        "raw_runs": raw_rows,
        "partial_runs": partial_rows,
        "statistical_methods_note": (
            "Unit of replication = independent simulation seed (paired across all groups with verified shared "
            "terrain, environment, food layout, founder positions/velocities, founder energy, and founder physical alleles). "
            "Standardized behavioral evaluations use independent eval_seeds separate from simulation seeds and invariant canonical "
            "rule-based arena opponents (including opponent descendants). Extinct runs are always retained (final_population=0). "
            "Standard deviation and Student-t 95% CI require >= 2 valid observations and report null otherwise. "
            "Multiple paired contrasts are unadjusted exploratory/planned comparisons; no within-lifetime synaptic plasticity occurs."
        ),
    }


DEFAULT_PILOT_EXPLORATORY_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404, 505, 606, 707)


def run_neuroevolution_ablation_study(
    *,
    profile: str = "pilot",
    group_ids: list[str] | None = None,
    seeds: list[int] | None = None,
    max_ticks: int | None = None,
    population_size: int | None = None,
    eval_seeds: list[int] | None = None,
    eval_max_ticks: int | None = None,
    evaluate_benchmarks: bool = True,
    parallel_workers: int = 1,
    checkpoint_interval: int = 100,
    campaigns_root: str | Path | None = None,
    progress_cb: Callable[..., None] | None = None,
    cancel_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    state_cb: Callable[[str], None] | None = None,
    _debug_inject_energy_delta: tuple[int, float] | None = None,
    compute_config: object | None = None,
    storage_config: object | None = None,
    preregistered: bool = False,
    seed_partition_policy: SeedPartitionPolicy | None = None,
) -> dict[str, Any]:
    """Execute a resumable, checkpointed, paired-seed controlled neuroevolution ablation study."""
    prof = _STUDY_PROFILES.get(profile)
    if prof is None:
        raise ValueError(f"Unknown study profile '{profile}'; expected one of {list(_STUDY_PROFILES.keys())}")

    selected_groups = list(group_ids) if group_ids is not None else list(prof["group_ids"])
    if not selected_groups:
        raise ValueError("At least one experimental group must be selected.")
    for gid in selected_groups:
        if gid not in _STUDY_GROUPS:
            raise ValueError(f"Unknown ablation group '{gid}'")
    if len(set(selected_groups)) != len(selected_groups):
        raise ValueError("Duplicate group_ids are not permitted.")

    seed_list = [int(s) for s in (seeds if seeds is not None else prof["seeds"])]
    if not seed_list:
        raise ValueError("At least one simulation seed must be specified.")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("Duplicate simulation seeds are not allowed; each run requires a unique paired seed.")

    if seed_partition_policy is not None:
        if preregistered:
            seed_partition_policy.assert_confirmatory_clean(seed_list)
        else:
            SeedPartitionPolicy.split_cohort(
                prior_exploratory_seeds=seed_partition_policy.exploratory_seeds,
                candidate_seeds=seed_list,
                strict_confirmatory=False,
            )
    elif preregistered:
        SeedPartitionPolicy.split_cohort(
            prior_exploratory_seeds=DEFAULT_PILOT_EXPLORATORY_SEEDS,
            candidate_seeds=seed_list,
            strict_confirmatory=True,
        )

    ev_seeds = [int(s) for s in (eval_seeds if eval_seeds is not None else prof["eval_seeds"])]
    if evaluate_benchmarks:
        if not ev_seeds:
            raise ValueError("eval_seeds must contain at least one seed when evaluate_benchmarks=True.")
        if len(set(ev_seeds)) != len(ev_seeds):
            raise ValueError("Duplicate eval_seeds are not allowed.")

    ticks = int(max_ticks if max_ticks is not None else prof["max_ticks"])
    pop = int(population_size if population_size is not None else prof["population_size"])
    ev_ticks = int(eval_max_ticks if eval_max_ticks is not None else prof["eval_max_ticks"])
    base_cfg = build_ablation_base_config(population_size=pop)

    norm_comp, norm_stor, exec_cfg = rr._normalize_execution_config(compute_config, storage_config)  # type: ignore[arg-type]
    if norm_stor.enabled:
        raise ValueError(
            "LongHorizonStorageConfig(enabled=True) is not supported for ablation studies; "
            "set storage_config=LongHorizonStorageConfig(enabled=False) or omit storage_config."
        )
    root = Path(campaigns_root) if campaigns_root is not None else _default_ablation_root()
    study_id = f"study_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    study_dir = root / study_id
    study_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = study_dir / "manifest.json"
    cfg_fp = _study_config_fingerprint(
        base_cfg=base_cfg,
        selected_groups=selected_groups,
        seed_list=seed_list,
        max_ticks=ticks,
        eval_seeds=ev_seeds,
        eval_max_ticks=ev_ticks,
        evaluate_benchmarks=evaluate_benchmarks,
        execution_config=exec_cfg,
    )
    init_prov = rr.get_runtime_provenance_metadata(ABLATION_COMPATIBILITY_TAG)
    init_sessions = [
        {
            "session_index": 0,
            "started_at": round(time.time(), 3),
            "mixed_environment": False,
            "environment_mismatches": [],
            **init_prov,
        }
    ]

    return _execute_ablation_internal(
        study_id=study_id,
        study_dir=study_dir,
        manifest_path=manifest_path,
        profile=profile,
        prof_label=str(prof["label"]),
        base_cfg=base_cfg,
        selected_groups=selected_groups,
        seed_list=seed_list,
        max_ticks=ticks,
        population_size=pop,
        ev_seeds=ev_seeds,
        ev_ticks=ev_ticks,
        evaluate_benchmarks=evaluate_benchmarks,
        parallel_workers=int(parallel_workers),
        checkpoint_interval=max(0, int(checkpoint_interval)),
        config_fingerprint=cfg_fp,
        existing_completed={},
        existing_partial={},
        prior_wall_s=0.0,
        cancel_event=cancel_event,
        pause_event=pause_event,
        progress_cb=progress_cb,
        state_cb=state_cb,
        debug_inject_energy_delta=_debug_inject_energy_delta,
        creation_provenance=init_prov,
        sessions=init_sessions,
        session_index=0,
        session_provenance=init_prov,
        mixed_env_used=False,
        preregistered=bool(preregistered),
        compute_config=norm_comp,
        storage_config=norm_stor,
    )


def resume_ablation_study(
    study_id: str,
    *,
    campaigns_root: str | Path | None = None,
    parallel_workers: int | None = None,
    allow_mixed_environment: bool = False,
    cancel_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    progress_cb: Callable[..., None] | None = None,
    state_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Resume an interrupted, paused, or crashed ablation study under exclusive ownership lock and checksum/provenance validation."""
    root = Path(campaigns_root) if campaigns_root is not None else _default_ablation_root()
    study_dir = root / study_id
    manifest_path = study_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Ablation study manifest not found for '{study_id}'")

    with rr.campaign_lease(study_dir, study_id) as lease_ctx:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Ablation study manifest not found for '{study_id}'")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise rr.ResearchCheckpointError(f"Corrupted ablation manifest '{study_id}': {exc}") from exc

        (
            base_cfg,
            selected_groups,
            seed_list,
            max_ticks,
            pop,
            ev_seeds,
            ev_ticks,
            eval_bench,
            expected_fp,
            existing_completed,
            existing_partial,
        ) = _validate_ablation_manifest(study_id, manifest)

        rec_comp, rec_stor, _rec_ec = rr._parse_manifest_execution_config(
            manifest.get("execution_config"),
            require_complete=True,
            label=f"Ablation study '{study_id}'",
        )
        if rec_stor.enabled:
            raise ValueError(
                "LongHorizonStorageConfig(enabled=True) is not supported for ablation studies."
            )

        prov = manifest["provenance"]
        cur_prov = rr.get_runtime_provenance_metadata(ABLATION_COMPATIBILITY_TAG)
        mismatches = rr.verify_runtime_provenance_compatibility(
            prov,
            cur_prov,
            allow_mixed_environment=allow_mixed_environment,
            label=f"Ablation study '{study_id}'",
            effective_worker_threads=(1 if rec_comp.single_thread_blas_in_workers else None),
        )

        if manifest.get("status") == "completed":
            raise rr.CampaignAlreadyCompletedError(
                f"Ablation study '{study_id}' is already completed and cannot be overwritten."
            )

        prior_sessions = list(manifest.get("sessions", []))
        sess_idx = len(prior_sessions)
        next_session = {
            "session_index": sess_idx,
            "started_at": round(time.time(), 3),
            "mixed_environment": bool(mismatches),
            "environment_mismatches": list(mismatches),
            **cur_prov,
        }
        updated_sessions = [*prior_sessions, next_session]
        mixed_used = (
            bool(manifest.get("mixed_environment_used", False))
            or any(bool(s.get("mixed_environment")) for s in prior_sessions if isinstance(s, dict))
            or bool(mismatches)
        )
        eff_workers = int(parallel_workers) if parallel_workers is not None else int(manifest.get("parallel_workers", 1))

        return _execute_ablation_internal(
            study_id=study_id,
            study_dir=study_dir,
            manifest_path=manifest_path,
            profile=str(manifest["profile"]),
            prof_label=str(manifest["label"]),
            base_cfg=base_cfg,
            selected_groups=selected_groups,
            seed_list=seed_list,
            max_ticks=max_ticks,
            population_size=pop,
            ev_seeds=ev_seeds,
            ev_ticks=ev_ticks,
            evaluate_benchmarks=eval_bench,
            parallel_workers=eff_workers,
            checkpoint_interval=int(manifest.get("checkpoint_interval", 100)),
            config_fingerprint=expected_fp,
            existing_completed=existing_completed,
            existing_partial=existing_partial,
            prior_wall_s=float(manifest.get("cumulative_wall_seconds", 0.0)),
            cancel_event=cancel_event,
            pause_event=pause_event,
            progress_cb=progress_cb,
            state_cb=state_cb,
            lease_ctx=lease_ctx,
            preregistered=bool(manifest.get("preregistered", False)),
            creation_provenance=dict(prov),
            sessions=updated_sessions,
            session_index=sess_idx,
            session_provenance=cur_prov,
            mixed_env_used=mixed_used,
            compute_config=rec_comp,
            storage_config=rec_stor,
        )


def list_persisted_ablation_studies(
    campaigns_root: str | Path | None = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    """List persisted ablation studies, distinguishing current, valid historical read-only, unverifiable legacy, unknown source, runtime mismatch, and corrupted artifacts."""
    root = (Path(campaigns_root) if campaigns_root is not None else _default_ablation_root()).resolve()
    out: list[dict[str, Any]] = []
    if not root.exists():
        return out
    for mpath in sorted(root.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        try:
            resolved_mp = mpath.resolve()
            if not resolved_mp.is_relative_to(root):
                continue
        except OSError:
            continue
        sid = mpath.parent.name
        m_obj: dict[str, Any] = {}
        try:
            m_obj = json.loads(mpath.read_text(encoding="utf-8"))
            sid = str(m_obj.get("study_id") or sid)
            (
                base_cfg,
                selected_groups,
                seed_list,
                max_ticks,
                _pop,
                _ev_seeds,
                _ev_ticks,
                _eval_bench,
                expected_fp,
                completed_map,
                _partial_map,
                meta,
            ) = _validate_ablation_manifest_with_meta(sid, m_obj, allow_historical_versions=True)

            if meta["tier"] == "legacy_unverifiable":
                out.append(
                    {
                        "study_id": sid,
                        "profile": m_obj.get("profile", "unknown"),
                        "label": m_obj.get("label", sid),
                        "status": "legacy_unverifiable",
                        "artifact_integrity": meta["artifact_integrity"],
                        "integrity_status": "unverifiable_legacy",
                        "source_compatibility": meta["source_compatibility"],
                        "runtime_compatibility": meta["runtime_compatibility"],
                        "runtime_mismatches": [],
                        "runtime_compatibility_detail": meta["runtime_compatibility_detail"],
                        "integrity_ok": False,
                        "compatible_for_resume": False,
                        "compatible_for_mixed_env_resume": False,
                        "viewable_readonly": False,
                        "historical_code_version": meta["code_version"],
                        "completed_cells": len(m_obj.get("completed_cells", [])),
                        "partial_cells": len(m_obj.get("partial_cells", [])),
                        "total_cells": len(seed_list) * len(selected_groups),
                        "max_ticks": max_ticks,
                        "evidence_level": None,
                        "reproducibility_guarantee": "unverifiable_legacy",
                        "error": (
                            f"Historical {meta['code_version']} study lacks manifest_sha256 integrity checksum; "
                            "cannot verify or resume."
                        ),
                        "updated_at": m_obj.get("updated_at", 0.0),
                        "manifest_path": str(mpath),
                    }
                )
                continue

            if meta["tier"] == "unknown_source_revision":
                fp_short = str((m_obj.get("provenance") or {}).get("source_fingerprint", ""))[:12]
                out.append(
                    {
                        "study_id": sid,
                        "profile": m_obj.get("profile", "unknown"),
                        "label": m_obj.get("label", sid),
                        "status": "unknown_source_revision",
                        "artifact_integrity": meta["artifact_integrity"],
                        "integrity_status": "unknown_source_revision",
                        "source_compatibility": meta["source_compatibility"],
                        "runtime_compatibility": meta["runtime_compatibility"],
                        "runtime_mismatches": [],
                        "runtime_compatibility_detail": meta["runtime_compatibility_detail"],
                        "integrity_ok": False,
                        "compatible_for_resume": False,
                        "compatible_for_mixed_env_resume": False,
                        "viewable_readonly": False,
                        "historical_code_version": meta["code_version"],
                        "completed_cells": len(m_obj.get("completed_cells", [])),
                        "partial_cells": len(m_obj.get("partial_cells", [])),
                        "total_cells": len(seed_list) * len(selected_groups),
                        "max_ticks": max_ticks,
                        "evidence_level": None,
                        "reproducibility_guarantee": "unknown_source_revision",
                        "error": (
                            f"Study checksum is valid, but code_version '{meta['code_version']}' / "
                            f"source_fingerprint '{fp_short}...' is not a recognized release revision for '{rr.RESEARCH_CODE_VERSION}'."
                        ),
                        "updated_at": m_obj.get("updated_at", 0.0),
                        "manifest_path": str(mpath),
                    }
                )
                continue

            sdir = mpath.parent
            evidence_lvl = None
            res_path = sdir / "study_result.json"
            if res_path.exists() and m_obj.get("status") == "completed":
                res_obj = json.loads(res_path.read_text(encoding="utf-8"))
                _validate_ablation_result_against_manifest(
                    sid,
                    res_obj,
                    m_obj,
                    base_cfg=base_cfg,
                    selected_groups=selected_groups,
                    seed_list=seed_list,
                    max_ticks=max_ticks,
                    expected_fp=expected_fp,
                    completed_map=completed_map,
                    require_result_sha256=(meta["tier"] == "current"),
                )
                evidence_lvl = res_obj.get("evidence_level")

            err_msg = m_obj.get("error")
            if meta["tier"] == "historical_verifiable" and not err_msg:
                if meta["viewable_readonly"]:
                    err_msg = (
                        f"Historical {meta['code_version']} ({meta['revision_label']}) study verified via manifest_sha256; "
                        f"read-only viewing/export supported, resume blocked in {rr.RESEARCH_CODE_VERSION}."
                    )
                else:
                    err_msg = (
                        f"Incomplete historical {meta['code_version']} study is incompatible for resume in {rr.RESEARCH_CODE_VERSION}."
                    )
            elif (
                meta["tier"] == "current"
                and m_obj.get("status") != "completed"
                and meta["runtime_compatibility"] == "mixed_environment_requires_opt_in"
                and not err_msg
            ):
                err_msg = meta["runtime_compatibility_detail"]

            out.append(
                {
                    "study_id": sid,
                    "profile": m_obj.get("profile", "unknown"),
                    "label": m_obj.get("label", sid),
                    "status": m_obj.get("status", "unknown"),
                    "artifact_integrity": meta["artifact_integrity"],
                    "integrity_status": meta["integrity_status"],
                    "source_compatibility": meta["source_compatibility"],
                    "runtime_compatibility": meta["runtime_compatibility"],
                    "runtime_mismatches": meta["runtime_mismatches"],
                    "runtime_compatibility_detail": meta["runtime_compatibility_detail"],
                    "integrity_ok": meta["integrity_ok"],
                    "compatible_for_resume": meta["compatible_for_resume"],
                    "compatible_for_mixed_env_resume": meta["compatible_for_mixed_env_resume"],
                    "viewable_readonly": meta["viewable_readonly"],
                    "historical_code_version": meta["code_version"] if meta["tier"] != "current" else None,
                    "completed_cells": len(m_obj.get("completed_cells", [])),
                    "partial_cells": len(m_obj.get("partial_cells", [])),
                    "total_cells": len(seed_list) * len(selected_groups),
                    "max_ticks": max_ticks,
                    "evidence_level": evidence_lvl,
                    "reproducibility_guarantee": m_obj.get(
                        "reproducibility_guarantee",
                        "historical_readonly" if meta["tier"] == "historical_verifiable" else "same_environment_deterministic",
                    ),
                    "error": err_msg,
                    "updated_at": m_obj.get("updated_at", 0.0),
                    "manifest_path": str(mpath),
                }
            )
        except Exception as exc:
            out.append(
                {
                    "study_id": sid,
                    "profile": str(m_obj.get("profile", "unknown")) if isinstance(m_obj, dict) else "unknown",
                    "label": str(m_obj.get("label", sid)) if isinstance(m_obj, dict) else sid,
                    "status": "corrupted",
                    "artifact_integrity": "corrupted",
                    "integrity_status": "corrupted",
                    "source_compatibility": "corrupted",
                    "runtime_compatibility": "corrupted",
                    "runtime_mismatches": [],
                    "runtime_compatibility_detail": str(exc),
                    "integrity_ok": False,
                    "compatible_for_resume": False,
                    "compatible_for_mixed_env_resume": False,
                    "viewable_readonly": False,
                    "historical_code_version": None,
                    "completed_cells": 0,
                    "partial_cells": 0,
                    "total_cells": 0,
                    "max_ticks": 0,
                    "evidence_level": None,
                    "reproducibility_guarantee": "corrupted",
                    "error": str(exc),
                    "updated_at": mpath.stat().st_mtime,
                    "manifest_path": str(mpath),
                }
            )
    return out


def load_persisted_ablation_result(
    study_id: str,
    *,
    campaigns_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load persisted ablation result JSON after strict checksum/manifest verification, or assemble safely from valid manifest."""
    if not study_id or "/" in study_id or "\\" in study_id or ".." in study_id:
        raise ValueError(f"Invalid ablation study_id '{study_id}'")
    root = Path(campaigns_root) if campaigns_root is not None else _default_ablation_root()
    sdir = root / study_id
    mpath = sdir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Ablation study '{study_id}' not found")

    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise rr.ResearchCheckpointError(f"Corrupted ablation manifest '{study_id}': {exc}") from exc

    (
        base_cfg,
        selected_groups,
        seed_list,
        max_ticks,
        population_size,
        ev_seeds,
        ev_ticks,
        eval_bench,
        expected_fp,
        completed_map,
        partial_map,
        meta,
    ) = _validate_ablation_manifest_with_meta(study_id, manifest, allow_historical_versions=True)

    if meta["tier"] == "legacy_unverifiable":
        raise rr.UnverifiableLegacyArtifactError(
            f"Legacy {meta['code_version']} study '{study_id}' lacks manifest_sha256 integrity checksum and cannot be verified."
        )
    if meta["tier"] == "unknown_source_revision":
        raise rr.UnknownSourceRevisionError(
            f"Ablation study '{study_id}' carries unrecognized code_version/source revision ('{meta['code_version']}') "
            f"and cannot be verified against '{rr.RESEARCH_CODE_VERSION}'."
        )

    is_hist = meta["tier"] == "historical_verifiable"
    if is_hist and str(manifest.get("status")) != "completed":
        raise rr.ResearchCheckpointError(
            f"Incomplete historical {meta['code_version']} study '{study_id}' cannot be resumed or viewed as a completed study in {rr.RESEARCH_CODE_VERSION}."
        )

    def _annotate_historical(payload: dict[str, Any]) -> dict[str, Any]:
        if not is_hist:
            return payload
        annotated = json.loads(json.dumps(payload))
        annotated["artifact_integrity"] = meta["artifact_integrity"]
        annotated["integrity_status"] = "verified_historical_readonly"
        annotated["source_compatibility"] = meta["source_compatibility"]
        annotated["historical_readonly"] = True
        annotated["historical_code_version"] = meta["code_version"]
        annotated["compatible_for_resume"] = False
        annotated["historical_compatibility_notice"] = (
            f"Historical {meta['code_version']} ({meta['revision_label']}) study verified via manifest_sha256 and full "
            f"cell/summary/comparison recomputation; read-only viewing and export enabled, while resume in {rr.RESEARCH_CODE_VERSION} is blocked."
        )
        return annotated

    res_path = sdir / "study_result.json"
    if res_path.exists() and manifest.get("status") == "completed":
        try:
            res_obj = json.loads(res_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise rr.ResearchCheckpointError(f"Corrupted study_result.json for '{study_id}': {exc}") from exc
        _validate_ablation_result_against_manifest(
            study_id,
            res_obj,
            manifest,
            base_cfg=base_cfg,
            selected_groups=selected_groups,
            seed_list=seed_list,
            max_ticks=max_ticks,
            expected_fp=expected_fp,
            completed_map=completed_map,
            require_result_sha256=(meta["tier"] == "current"),
        )
        return _annotate_historical(res_obj)

    group_pos = {gid: i for i, gid in enumerate(selected_groups)}
    seed_pos = {s: i for i, s in enumerate(seed_list)}
    raw_rows = [json.loads(json.dumps(r)) for r in completed_map.values()]
    raw_rows.sort(key=lambda r: (group_pos.get(r["group_id"], 999), seed_pos.get(int(r["seed"]), 999)))
    partial_rows = [
        json.loads(json.dumps({k: v for k, v in r.items() if k != "_parity_hashes"}))
        for r in partial_map.values()
    ]
    partial_rows.sort(key=lambda r: (group_pos.get(r["group_id"], 999), seed_pos.get(int(r["seed"]), 999)))
    st = str(manifest.get("status", "incomplete"))
    assembled = _assemble_ablation_result(
        study_id=study_id,
        manifest_path=mpath,
        profile=str(manifest.get("profile", "unknown")),
        prof_label=str(manifest.get("label", study_id)),
        final_status=st,
        cancelled=st == "cancelled",
        failed_err=manifest.get("error"),
        wall_total=float(manifest.get("cumulative_wall_seconds", 0.0)),
        eff_workers=int(manifest.get("parallel_workers", 1)),
        max_ticks=max_ticks,
        population_size=population_size,
        seed_list=seed_list,
        ev_seeds=ev_seeds,
        ev_ticks=ev_ticks,
        evaluate_benchmarks=eval_bench,
        base_cfg=base_cfg,
        selected_groups=selected_groups,
        raw_rows=raw_rows,
        partial_rows=partial_rows,
        config_fingerprint=expected_fp,
        preregistered=bool(manifest.get("preregistered", False)),
        creation_provenance=dict(manifest["provenance"]),
        sessions=list(manifest.get("sessions", [])),
        mixed_env_used=bool(manifest.get("mixed_environment_used", False)),
    )
    return _annotate_historical(assembled)


def ablation_raw_to_csv(study: dict[str, Any]) -> str:
    """Export seed-level raw ablation dataset as structured CSV."""
    buf = io.StringIO()
    cols = [
        "study_id",
        "profile",
        "group_id",
        "short_label",
        "category",
        "seed",
        "status",
        "final_tick",
        "canonical_state_hash",
        "extinct",
        "extinction_tick",
        "predator_extinction",
        "final_population",
        "mean_population",
        "peak_population",
        "herbivores",
        "omnivores",
        "carnivores",
        "total_births",
        "total_deaths",
        "total_mutations",
        "current_max_generation",
        "historical_max_generation",
        "genetic_diversity",
        "neural_diversity",
        "behavioral_entropy",
        "mean_connection_density",
        "mean_abs_selection_intensity",
        "avg_energy",
        "total_food_available",
        "max_energy_residual",
        "early_composite_score",
        "late_composite_score",
        "composite_improvement_delta",
        "early_foraging_eff",
        "late_foraging_eff",
        "foraging_improvement_delta",
        "early_familiar_score",
        "late_familiar_score",
        "early_unseen_score",
        "late_unseen_score",
        "unseen_improvement_delta",
        "early_generalization_index",
        "late_generalization_index",
        "benchmark_baseline_generation",
        "benchmark_latest_generation",
        "benchmark_baseline_is_gen1",
        "wall_seconds",
        "cpu_seconds",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in study.get("raw_runs", []):
        row = {
            "study_id": study.get("study_id"),
            "profile": study.get("profile"),
            **{k: r.get(k) for k in cols if k not in ("study_id", "profile")},
        }
        writer.writerow(row)
    return buf.getvalue()


def ablation_summary_to_csv(study: dict[str, Any]) -> str:
    """Export group-level summary statistics across seeds as CSV."""
    buf = io.StringIO()
    cols = [
        "study_id",
        "profile",
        "group_id",
        "short_label",
        "category",
        "n_scheduled",
        "n_completed",
        "n_interrupted",
        "n_extinct",
        "extinction_rate",
        "final_population_mean",
        "final_population_median",
        "final_population_std",
        "final_population_ci95",
        "total_births_mean",
        "historical_max_generation_mean",
        "genetic_diversity_mean",
        "behavioral_entropy_mean",
        "early_composite_score_mean",
        "late_composite_score_mean",
        "composite_improvement_delta_mean",
        "late_unseen_score_mean",
        "unseen_improvement_delta_mean",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    summaries = study.get("group_summaries", {})
    for gid in study.get("group_order", list(summaries.keys())):
        gs = summaries[gid]
        writer.writerow(
            {
                "study_id": study.get("study_id"),
                "profile": study.get("profile"),
                "group_id": gid,
                "short_label": gs.get("short_label"),
                "category": gs.get("category"),
                "n_scheduled": gs.get("n_scheduled"),
                "n_completed": gs.get("n_completed"),
                "n_interrupted": gs.get("n_interrupted"),
                "n_extinct": gs.get("n_extinct"),
                "extinction_rate": gs.get("extinction_rate"),
                "final_population_mean": gs["final_population"]["mean"],
                "final_population_median": gs["final_population"]["median"],
                "final_population_std": gs["final_population"]["std"],
                "final_population_ci95": gs["final_population"]["ci95"],
                "total_births_mean": gs["total_births"]["mean"],
                "historical_max_generation_mean": gs["historical_max_generation"]["mean"],
                "genetic_diversity_mean": gs["genetic_diversity"]["mean"],
                "behavioral_entropy_mean": gs["behavioral_entropy"]["mean"],
                "early_composite_score_mean": gs["early_composite_score"]["mean"],
                "late_composite_score_mean": gs["late_composite_score"]["mean"],
                "composite_improvement_delta_mean": gs["composite_improvement_delta"]["mean"],
                "late_unseen_score_mean": gs["late_unseen_score"]["mean"],
                "unseen_improvement_delta_mean": gs["unseen_improvement_delta"]["mean"],
            }
        )
    return buf.getvalue()
