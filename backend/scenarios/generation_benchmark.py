"""Standardized behavioral evaluation arenas and generation benchmarking suite (EvoWorld V3.1.2).

IMPORTANT SCIENTIFIC INVARIANT:
All evaluations run inside completely isolated mini-arenas using cloned genomes and their
own archived neural topologies. Benchmark scores NEVER influence fitness, survival,
reproduction, or selection in the primary ecosystem.
"""

from __future__ import annotations

import math
from typing import Any, Callable
import numpy as np

from ..engine.config import (
    AnalyticsConfig,
    BehaviorConfig,
    EnvironmentConfig,
    EvolutionConfig,
    MorphologyConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from ..engine.genetics import Genome, create_founder_genome, express_phenotype, neural_weight_count
from ..engine.world import World

MILESTONE_GENERATIONS: tuple[int, ...] = (1, 3, 5, 10, 15, 25, 50, 75, 100, 150, 200)

COMPOSITE_EXPLORATORY_WEIGHTS: dict[str, float] = {
    "food_discovery_efficiency": 0.22,
    "energy_efficiency": 0.16,
    "predator_avoidance": 0.20,
    "reproductive_success": 0.14,
    "exploration_efficiency": 0.10,
    "adaptation_unseen_score": 0.18,
}


def is_milestone_generation(gen: int) -> bool:
    """Return True if generation is an archival milestone (1, 3, 5, 10, 15, 25, 50, 75, 100, ...)."""
    if gen in MILESTONE_GENERATIONS:
        return True
    return gen > 100 and gen % 25 == 0


def _make_subject_clones(
    genome: Genome,
    count: int,
    arena_w: float,
    arena_h: float,
    offset_x: float = 0.0,
) -> list[tuple[Genome, float, float]]:
    """Place `count` clones at reproducible symmetric arena coordinates."""
    coords = [
        (arena_w * 0.5 + offset_x, arena_h * 0.5),
        (arena_w * 0.35 + offset_x, arena_h * 0.38),
        (arena_w * 0.65 + offset_x, arena_h * 0.62),
    ]
    out: list[tuple[Genome, float, float]] = []
    for idx in range(count):
        gx, gy = coords[idx % len(coords)]
        g_copy = Genome.from_dict(genome.to_dict(), strict=False)
        out.append((g_copy, gx, gy))
    return out


def _canonical_opponent_genome(
    role: str,
    seed: int,
    brain_mode: str,
    neural_cfg: NeuralConfig,
    comm_cfg: Any | None = None,
) -> Genome:
    rng = np.random.Generator(np.random.PCG64(seed))
    return create_founder_genome(
        rng,
        role=role,  # type: ignore[arg-type]
        neural_enabled=(brain_mode == "neural"),
        neural_cfg=neural_cfg,
        neural_rng=rng,
        comm_cfg=comm_cfg,
        comm_rng=rng,
    )


def _run_arena_with_tracking(
    cfg: SimulationConfig,
    founders: list[tuple[Genome, float, float]],
    subject_count: int,
    max_ticks: int,
    *,
    stop_when_subjects_extinct: bool = False,
    seed_carrion_count: int = 0,
) -> tuple[World, dict[int, dict[str, Any]], dict[int, set[tuple[int, int]]], dict[int, int]]:
    """Execute an isolated arena while recording complete subject outcomes independent of dead_records caps."""
    w = World(cfg, custom_founders=founders)
    if seed_carrion_count > 0:
        for k in range(seed_carrion_count):
            cx = cfg.world.width * (0.2 + 0.16 * (k % 4))
            cy = cfg.world.height * (0.25 + 0.2 * ((k // 4) % 3))
            if w.env.is_passable(cx, cy):
                w.env.add_carrion(cx, cy, 45.0)
            else:
                px, py = w.env.find_passable_position(w.streams.spawn)
                w.env.add_carrion(px, py, 45.0)

    subj_ids = [o.id for o in w.organisms[:subject_count]]
    # Enforce identical deterministic canonical rule-based opponent policy across ALL architectures (A4)
    for opp in w.organisms[subject_count:]:
        opp.policy_override = "canonical_rule_based"
    outcomes: dict[int, dict[str, Any]] = {
        o.id: {
            "id": o.id,
            "age": o.age,
            "alive": o.alive,
            "cause_of_death": o.cause_of_death,
            "food_eaten": o.food_eaten,
            "kills": o.kills,
            "offspring_count": o.offspring_count,
            "energy_gained_total": o.energy_gained_total,
            "energy_spent_total": o.energy_spent_total,
            "distance_traveled": o.distance_traveled,
        }
        for o in w.organisms[:subject_count]
    }
    visited_cells: dict[int, set[tuple[int, int]]] = {oid: set() for oid in subj_ids}
    first_gain_tick: dict[int, int] = {}

    def _sync_outcomes() -> None:
        for oid in subj_ids:
            org = w.org_by_id.get(oid)
            if org is not None:
                outcomes[oid] = {
                    "id": org.id,
                    "age": org.age,
                    "alive": org.alive,
                    "cause_of_death": org.cause_of_death,
                    "food_eaten": org.food_eaten,
                    "kills": org.kills,
                    "offspring_count": org.offspring_count,
                    "energy_gained_total": org.energy_gained_total,
                    "energy_spent_total": org.energy_spent_total,
                    "distance_traveled": org.distance_traveled,
                }
                if org.alive:
                    visited_cells[oid].add((int(org.x // 25.0), int(org.y // 25.0)))
                if (org.food_eaten > 0 or org.kills > 0) and oid not in first_gain_tick:
                    first_gain_tick[oid] = w.tick

    for _ in range(max_ticks):
        w.step()
        _sync_outcomes()
        if stop_when_subjects_extinct and not any(outcomes[oid]["alive"] for oid in subj_ids):
            break

    return w, outcomes, visited_cells, first_gain_tick


def _comparable_arena_outcome(
    outcomes: dict[int, dict[str, Any]],
    n_subjects: int,
    max_ticks: int,
) -> float:
    """Identical outcome metric applied to both familiar and unfamiliar stress arenas."""
    vals = list(outcomes.values())
    if not vals:
        return 0.0
    surv_frac = float(np.mean([s["age"] for s in vals])) / max(1, max_ticks)
    acquisitions = sum(s["food_eaten"] + s["kills"] for s in vals)
    forage_norm = min(1.0, acquisitions / max(1.0, n_subjects * 3.0))
    alive_frac = sum(1 for s in vals if s["alive"]) / max(1, n_subjects)
    return 0.55 * surv_frac + 0.25 * forage_norm + 0.20 * alive_frac


def evaluate_genome_suite(
    genome: Genome,
    brain_mode: str = "neural",
    neural_cfg: NeuralConfig | None = None,
    eval_seed: int = 9001,
    max_ticks_per_trial: int = 180,
    morphology_cfg: MorphologyConfig | None = None,
    communication_cfg: Any | None = None,
) -> dict[str, Any]:
    """Evaluate one cloned genotype/brain across controlled role-aware and OOD isolated arenas."""
    from ..engine.config import CommunicationConfig

    ncfg = neural_cfg or NeuralConfig()
    if morphology_cfg is not None:
        mcfg = morphology_cfg
    elif genome.morphology is not None:
        mcfg = MorphologyConfig(enabled=True, frozen=True)
    else:
        mcfg = MorphologyConfig(enabled=False)

    if communication_cfg is not None:
        ccfg = communication_cfg
    elif genome.communication is not None:
        ccfg = CommunicationConfig(enabled=True, frozen=True)
    else:
        ccfg = CommunicationConfig(enabled=False)

    if brain_mode == "neural":
        if genome.neural_weights is None:
            raise ValueError("Cannot evaluate non-neural genome in brain_mode='neural'")
        exp_w = neural_weight_count(ncfg, comm_cfg=ccfg)
        if genome.neural_weights.shape[0] != exp_w:
            raise ValueError(
                f"Neural weight length {genome.neural_weights.shape[0]} does not match topology count {exp_w}"
            )

    phen = express_phenotype(genome, morphology_cfg=mcfg)
    role = phen.role
    arena_w, arena_h = 460.0, 460.0
    n_subjects = 3  # Within-arena clones (documented as clones_per_arena, never inflated as sample n)

    base_analytics = AnalyticsConfig(max_dead_records=200)

    # --- Trial 1: Resource Acquisition, Energy Efficiency & Exploration ---
    cfg_forage = SimulationConfig(
        seed=eval_seed,
        world=WorldConfig(
            width=arena_w,
            height=arena_h,
            grid_cell_size=60.0,
            initial_population=0,
            initial_predators=0,
            initial_omnivores=0,
            max_population=20,
            carrying_capacity_soft=20,
            initial_food=48 if role != "carnivore" else 16,
            max_food=64,
            food_regeneration_rate=0.6 if role != "carnivore" else 0.15,
            food_energy_value=28.0,
        ),
        environment=EnvironmentConfig(
            terrain_enabled=True,
            water_coverage=0.05,
            fertile_coverage=0.35,
            hazard_coverage=0.0,
            day_night_cycle_enabled=False,
            seasonal_cycle_enabled=False,
            temperature_variance=3.0,
        ),
        evolution=EvolutionConfig(maturity_age=2000),
        behavior=BehaviorConfig(brain_mode=brain_mode),  # type: ignore[arg-type]
        neural=ncfg,
        analytics=base_analytics,
        morphology=mcfg,
        communication=ccfg,
    )
    founders_1 = _make_subject_clones(genome, n_subjects, arena_w, arena_h)
    if role == "carnivore":
        opp_ncfg1 = ncfg.model_copy(update={"init_mode": "behavior_informed"})
        for k in range(4):
            pg = _canonical_opponent_genome("herbivore", eval_seed + 400 + k, brain_mode, opp_ncfg1, ccfg)
            founders_1.append((pg, arena_w * (0.2 + 0.18 * k), arena_h * (0.25 + 0.2 * (k % 2))))

    _, out_1, cells_1, first_gain_1 = _run_arena_with_tracking(
        cfg_forage,
        founders_1,
        n_subjects,
        max_ticks_per_trial,
        seed_carrion_count=(5 if role in ("carnivore", "omnivore") else 0),
    )
    vals_1 = list(out_1.values())
    total_eaten_1 = sum(s["food_eaten"] for s in vals_1)
    total_kills_1 = sum(s["kills"] for s in vals_1)
    total_gained_1 = sum(s["energy_gained_total"] for s in vals_1)
    total_spent_1 = sum(max(1.0, s["energy_spent_total"]) for s in vals_1)
    total_dist_1 = sum(s["distance_traveled"] for s in vals_1)
    mean_first_gain = float(np.mean([first_gain_1.get(oid, max_ticks_per_trial) for oid in out_1]))
    mean_cells = float(np.mean([len(cells_1[oid]) for oid in out_1]))

    if role == "carnivore":
        target_acq = max(1.0, n_subjects * 2.5)
        raw_acq = total_eaten_1 + total_kills_1
    else:
        target_acq = max(1.0, n_subjects * 4.5)
        raw_acq = total_eaten_1

    food_discovery_eff = min(
        1.0,
        (raw_acq / target_acq) * (1.0 - 0.5 * (mean_first_gain / max(1, max_ticks_per_trial))),
    )
    energy_eff = min(2.0, total_gained_1 / max(1.0, total_spent_1)) / 2.0
    exploration_eff = min(1.0, (mean_cells / 28.0) * (1.0 if total_dist_1 > 20.0 else 0.1))
    survival_1 = float(np.mean([s["age"] for s in vals_1])) / max(1, max_ticks_per_trial)

    # --- Trial 2: Predator Avoidance Arena (Starvation-Neutralized) ---
    cfg_evade = cfg_forage.model_copy(deep=True)
    cfg_evade.seed = eval_seed + 101
    cfg_evade.world.initial_food = 30
    cfg_evade.world.food_regeneration_rate = 0.65
    cfg_evade.world.max_population = 20
    cfg_evade.world.carrying_capacity_soft = 20
    founders_2 = _make_subject_clones(genome, n_subjects, arena_w, arena_h, offset_x=-70.0)
    opp_ncfg2 = ncfg.model_copy(update={"init_mode": "behavior_informed"})
    for k in range(3):
        pred_g = _canonical_opponent_genome("carnivore", eval_seed + 500 + k, brain_mode, opp_ncfg2, ccfg)
        founders_2.append((pred_g, arena_w * 0.8 - 20.0 * k, arena_h * (0.25 + 0.25 * k)))

    _, out_2, _, _ = _run_arena_with_tracking(
        cfg_evade,
        founders_2,
        n_subjects,
        max_ticks_per_trial,
        stop_when_subjects_extinct=True,
    )
    vals_2 = list(out_2.values())
    alive_2 = sum(1 for s in vals_2 if s["alive"])
    pred_deaths_2 = sum(1 for s in vals_2 if s["cause_of_death"] == "predation")
    non_pred_deaths_2 = sum(1 for s in vals_2 if not s["alive"] and s["cause_of_death"] != "predation")
    evasion_surv = float(np.mean([s["age"] for s in vals_2])) / max(1, max_ticks_per_trial)
    # Use alive_2 at trial end (never reward starvation/hazard deaths as avoiding predation)
    predator_avoidance = max(0.0, min(1.0, 0.50 * evasion_surv + 0.50 * (alive_2 / max(1, n_subjects))))

    # --- Trial 3: Reproduction & Hunting Arena (Role-Specific Hunting) ---
    cfg_hunt_repro = cfg_forage.model_copy(deep=True)
    cfg_hunt_repro.seed = eval_seed + 202
    cfg_hunt_repro.world.initial_food = 52
    cfg_hunt_repro.world.max_food = 70
    cfg_hunt_repro.world.food_regeneration_rate = 1.2
    cfg_hunt_repro.world.max_population = 32
    cfg_hunt_repro.world.carrying_capacity_soft = 32
    cfg_hunt_repro.evolution = EvolutionConfig(
        reproduction_mode="asexual",
        maturity_age=25,
        reproduction_cooldown=30,
        mutation_rate=0.0,
    )
    founders_3 = _make_subject_clones(genome, n_subjects, arena_w, arena_h)
    opp_ncfg3 = ncfg.model_copy(update={"init_mode": "behavior_informed"})
    for k in range(5):
        prey_g = _canonical_opponent_genome("herbivore", eval_seed + 800 + k, brain_mode, opp_ncfg3, ccfg)
        founders_3.append((prey_g, arena_w * (0.2 + 0.15 * k), arena_h * (0.2 + 0.14 * (k % 3))))

    _, out_3, _, _ = _run_arena_with_tracking(
        cfg_hunt_repro,
        founders_3,
        n_subjects,
        max_ticks_per_trial,
    )
    vals_3 = list(out_3.values())
    total_kills_3 = sum(s["kills"] for s in vals_3)
    total_offspring_3 = sum(s["offspring_count"] for s in vals_3)
    hunting_success: float | None = (
        None if role == "herbivore" else round(min(1.0, total_kills_3 / max(1.0, n_subjects * 1.5)), 4)
    )
    reproductive_success = min(1.0, total_offspring_3 / max(1.0, n_subjects * 2.0))

    # --- Trial 4a & 4b: Paired Familiar vs Unseen Environments Using IDENTICAL Outcome Metrics ---
    cfg_fam_eval = SimulationConfig(
        seed=eval_seed + 302,
        world=WorldConfig(
            width=arena_w,
            height=arena_h,
            grid_cell_size=60.0,
            initial_population=0,
            initial_predators=0,
            initial_omnivores=0,
            max_population=18,
            carrying_capacity_soft=18,
            initial_food=36,
            max_food=48,
            food_regeneration_rate=0.75,
            food_energy_value=28.0,
        ),
        environment=EnvironmentConfig(
            terrain_enabled=True,
            water_coverage=0.06,
            fertile_coverage=0.32,
            hazard_coverage=0.0,
            base_temperature=20.0,
            temperature_variance=3.5,
            seasonal_cycle_enabled=False,
        ),
        evolution=EvolutionConfig(maturity_age=2000),
        behavior=BehaviorConfig(brain_mode=brain_mode),  # type: ignore[arg-type]
        neural=ncfg,
        analytics=base_analytics,
        morphology=mcfg,
        communication=ccfg,
    )
    cfg_unseen = cfg_fam_eval.model_copy(deep=True)
    cfg_unseen.seed = eval_seed + 303
    cfg_unseen.world.initial_food = 26
    cfg_unseen.world.max_food = 40
    cfg_unseen.world.food_regeneration_rate = 0.45
    cfg_unseen.world.food_energy_value = 26.0
    cfg_unseen.environment = EnvironmentConfig(
        terrain_enabled=True,
        water_coverage=0.18,
        fertile_coverage=0.12,
        hazard_coverage=0.09,
        base_temperature=31.0,
        temperature_variance=14.0,
        seasonal_cycle_enabled=False,
    )

    founders_4a = _make_subject_clones(genome, n_subjects, arena_w, arena_h)
    founders_4b = _make_subject_clones(genome, n_subjects, arena_w, arena_h)
    pred_cfg4 = ncfg.model_copy(update={"init_mode": "behavior_informed"})
    for k in range(2):
        pred_g4 = _canonical_opponent_genome("carnivore", eval_seed + 1200 + k, brain_mode, pred_cfg4, ccfg)
        pred_g4_b = _canonical_opponent_genome("carnivore", eval_seed + 1200 + k, brain_mode, pred_cfg4, ccfg)
        founders_4a.append((pred_g4, arena_w * (0.18 + 0.6 * k), arena_h * 0.8))
        founders_4b.append((pred_g4_b, arena_w * (0.18 + 0.6 * k), arena_h * 0.8))

    _, out_4a, _, _ = _run_arena_with_tracking(cfg_fam_eval, founders_4a, n_subjects, max_ticks_per_trial)
    _, out_4b, _, _ = _run_arena_with_tracking(cfg_unseen, founders_4b, n_subjects, max_ticks_per_trial)

    familiar_score = _comparable_arena_outcome(out_4a, n_subjects, max_ticks_per_trial)
    adaptation_unseen = _comparable_arena_outcome(out_4b, n_subjects, max_ticks_per_trial)
    generalization_idx = round(min(2.0, adaptation_unseen / max(0.05, familiar_score)), 4)

    mean_survival_ticks = round(
        float(np.mean([s["age"] for s in (vals_1 + vals_2 + list(out_4b.values()))])),
        2,
    )
    composite_exploratory = (
        COMPOSITE_EXPLORATORY_WEIGHTS["food_discovery_efficiency"] * food_discovery_eff
        + COMPOSITE_EXPLORATORY_WEIGHTS["energy_efficiency"] * energy_eff
        + COMPOSITE_EXPLORATORY_WEIGHTS["predator_avoidance"] * predator_avoidance
        + COMPOSITE_EXPLORATORY_WEIGHTS["reproductive_success"] * reproductive_success
        + COMPOSITE_EXPLORATORY_WEIGHTS["exploration_efficiency"] * exploration_eff
        + COMPOSITE_EXPLORATORY_WEIGHTS["adaptation_unseen_score"] * adaptation_unseen
    )

    return {
        "eval_seed": eval_seed,
        "role": role,
        "clones_per_arena": n_subjects,
        "max_ticks_per_trial": max_ticks_per_trial,
        "food_discovery_efficiency": round(food_discovery_eff, 4),
        "energy_efficiency": round(energy_eff, 4),
        "predator_avoidance": round(predator_avoidance, 4),
        "evasion_predation_deaths": pred_deaths_2,
        "evasion_non_predation_deaths": non_pred_deaths_2,
        "hunting_success": hunting_success,
        "reproductive_success": round(reproductive_success, 4),
        "survival_duration_ticks": mean_survival_ticks,
        "survival_rate_familiar": round((survival_1 + (alive_2 / max(1, n_subjects))) * 0.5, 4),
        "exploration_efficiency": round(exploration_eff, 4),
        "familiar_environment_score": round(familiar_score, 4),
        "adaptation_unseen_score": round(adaptation_unseen, 4),
        "generalization_index": generalization_idx,
        "composite_exploratory_score": round(composite_exploratory, 4),
        "composite_benchmark_score": round(composite_exploratory, 4),
        "composite_weights": dict(COMPOSITE_EXPLORATORY_WEIGHTS),
        "composite_exploratory_note": (
            "Weighted exploratory summary across standardized tasks; NOT an objective measure of biological fitness or intelligence."
        ),
    }


def _reconstruct_archived_topology(
    rec: dict[str, Any],
    fallback_mode: str,
    fallback_ncfg: NeuralConfig,
) -> tuple[str, NeuralConfig]:
    """Reconstruct each archived organism's own saved brain_mode & NeuralConfig topology."""
    bcfg = rec.get("brain_config")
    if not isinstance(bcfg, dict) or not bcfg:
        return fallback_mode, fallback_ncfg

    rec_mode = str(bcfg.get("brain_mode", fallback_mode))
    if rec_mode not in ("rule_based", "neural"):
        raise ValueError(f"Unsupported archived brain_mode '{rec_mode}'")
    if rec_mode == "rule_based":
        return "rule_based", fallback_ncfg

    arch_ncfg = NeuralConfig.model_validate(
        {
            "input_size": bcfg.get("input_size", fallback_ncfg.input_size),
            "hidden_size": bcfg.get("hidden_size", fallback_ncfg.hidden_size),
            "output_size": bcfg.get("output_size", fallback_ncfg.output_size),
            "architecture": bcfg.get("architecture", "feedforward"),
            "sensory_mode": bcfg.get("sensory_mode", "standard"),
            "motor_mode": bcfg.get("motor_mode", "cartesian"),
            "memory_size": bcfg.get("memory_size", 0),
            "connection_evolution": bcfg.get("connection_evolution", False),
            "init_mode": bcfg.get("init_mode", "random"),
            "neural_metabolic_cost": bcfg.get(
                "neural_metabolic_cost", fallback_ncfg.neural_metabolic_cost
            ),
            "initial_connection_density": bcfg.get(
                "initial_connection_density", fallback_ncfg.initial_connection_density
            ),
            "weight_init_std": bcfg.get(
                "weight_init_std", fallback_ncfg.weight_init_std
            ),
        }
    )
    return "neural", arch_ncfg


def _aggregate_generation_group(
    gen: int,
    reps: list[dict[str, Any]],
    rep_seeds: list[int],
    fallback_mode: str,
    fallback_ncfg: NeuralConfig,
    max_ticks_per_trial: int,
    sample_category: str,
    control_cb: Callable[[], bool] | None,
) -> tuple[dict[str, Any] | None, int, bool]:
    metric_keys = (
        "food_discovery_efficiency",
        "energy_efficiency",
        "predator_avoidance",
        "hunting_success",
        "reproductive_success",
        "survival_duration_ticks",
        "exploration_efficiency",
        "familiar_environment_score",
        "adaptation_unseen_score",
        "generalization_index",
        "composite_exploratory_score",
        "composite_benchmark_score",
    )
    genome_summaries: list[dict[str, Any]] = []
    skipped = 0
    aborted = False

    for rec in reps:
        if control_cb is not None and control_cb():
            aborted = True
            break
        try:
            from ..engine.config import CommunicationConfig

            g_obj = Genome.from_dict(rec["genome"], strict=False)
            rec_mode, rec_ncfg = _reconstruct_archived_topology(rec, fallback_mode, fallback_ncfg)
            raw_mcfg = rec.get("morphology_config")
            rec_mcfg = (
                MorphologyConfig.model_validate(raw_mcfg)
                if isinstance(raw_mcfg, dict)
                else (MorphologyConfig(enabled=True, frozen=True) if g_obj.morphology is not None else MorphologyConfig(enabled=False))
            )
            raw_ccfg = rec.get("communication_config")
            rec_ccfg = (
                CommunicationConfig.model_validate(raw_ccfg)
                if isinstance(raw_ccfg, dict)
                else (
                    CommunicationConfig(enabled=True, frozen=True)
                    if (rec.get("communication_enabled") is True or g_obj.communication is not None)
                    else CommunicationConfig(enabled=False)
                )
            )
            if rec_mode == "neural":
                if g_obj.neural_weights is None or g_obj.neural_weights.shape[0] != neural_weight_count(rec_ncfg, comm_cfg=rec_ccfg):
                    skipped += 1
                    continue
        except Exception:
            skipped += 1
            continue

        rep_trials: list[dict[str, Any]] = []
        for s_val in rep_seeds:
            if control_cb is not None and control_cb():
                aborted = True
                break
            trial_res = evaluate_genome_suite(
                g_obj,
                brain_mode=rec_mode,
                neural_cfg=rec_ncfg,
                eval_seed=int(s_val),
                max_ticks_per_trial=max_ticks_per_trial,
                morphology_cfg=rec_mcfg,
                communication_cfg=rec_ccfg,
            )
            rep_trials.append(trial_res)
        if aborted:
            break
        if rep_trials:
            per_genome: dict[str, Any] = {
                "org_id": rec.get("org_id"),
                "role": rep_trials[0]["role"],
                "replicates": len(rep_trials),
            }
            for k in metric_keys:
                non_null = [float(t[k]) for t in rep_trials if t.get(k) is not None]
                per_genome[k] = float(np.mean(non_null)) if non_null else None
            genome_summaries.append(per_genome)

    if aborted or not genome_summaries:
        return None, skipped, aborted

    n_indep = len(genome_summaries)
    agg_metrics: dict[str, float | None] = {}
    std_metrics: dict[str, float | None] = {}
    se_metrics: dict[str, float | None] = {}
    metric_sample_counts: dict[str, int] = {}
    for k in metric_keys:
        vals = [float(g[k]) for g in genome_summaries if g.get(k) is not None]
        metric_sample_counts[k] = len(vals)
        if not vals:
            agg_metrics[k] = None
            std_metrics[f"{k}_std"] = None
            se_metrics[f"{k}_se"] = None
        else:
            arr = np.array(vals, dtype=np.float64)
            agg_metrics[k] = round(float(np.mean(arr)), 4)
            if len(arr) >= 2:
                std_v = float(np.std(arr, ddof=1))
                std_metrics[f"{k}_std"] = round(std_v, 4)
                se_metrics[f"{k}_se"] = round(std_v / math.sqrt(len(arr)), 4)
            else:
                # Never report 0.0 std/se when fewer than 2 independent observations exist (A4)
                std_metrics[f"{k}_std"] = None
                se_metrics[f"{k}_se"] = None

    row = {
        "generation": gen,
        "sample_category": sample_category,
        "samples_evaluated": n_indep,
        "independent_genomes_evaluated": n_indep,
        "replicates_per_genome": len(rep_seeds),
        "clones_per_arena": 3,
        "total_suite_runs": n_indep * len(rep_seeds),
        "roles_evaluated": sorted({str(g["role"]) for g in genome_summaries}),
        "metric_sample_counts": metric_sample_counts,
        "opponent_policy_mode": "canonical_rule_based",
        **agg_metrics,
        **std_metrics,
        **se_metrics,
    }
    return row, skipped, False


def evaluate_archived_generations(
    archive_records: list[dict[str, Any]],
    brain_mode: str,
    neural_cfg: NeuralConfig,
    eval_seed: int = 9001,
    target_generations: list[int] | None = None,
    max_per_generation: int = 3,
    max_ticks_per_trial: int = 160,
    control_cb: Callable[[], bool] | None = None,
    *,
    eval_seeds: list[int] | None = None,
    replicates: int = 2,
    include_elite: bool = True,
) -> dict[str, Any]:
    """Evaluate archived generations across multiple controlled replicates using each archive's own topology."""
    if eval_seeds is not None:
        if len(eval_seeds) == 0:
            raise ValueError("eval_seeds must contain at least one evaluation seed.")
        if len(set(eval_seeds)) != len(eval_seeds):
            raise ValueError(
                "Duplicate eval_seeds are not allowed; each replicate must use a distinct evaluation seed."
            )
        rep_seeds = [int(s) for s in eval_seeds]
    else:
        rep_seeds = [int(eval_seed) + 1000 * i for i in range(max(1, replicates))]
    warnings: list[str] = []

    rep_by_gen: dict[int, list[dict[str, Any]]] = {}
    elite_by_gen: dict[int, list[dict[str, Any]]] = {}
    has_unlabeled_legacy = False

    for rec in archive_records:
        g = int(rec["generation"])
        if target_generations is not None and g not in target_generations:
            continue
        sc = rec.get("sample_category")
        if sc == "elite":
            elite_by_gen.setdefault(g, []).append(rec)
        else:
            if sc is None:
                has_unlabeled_legacy = True
            rep_by_gen.setdefault(g, []).append(rec)

    if has_unlabeled_legacy:
        warnings.append(
            "Archive includes legacy records without sample_category provenance; treated as representative cohort."
        )

    if not rep_by_gen and not elite_by_gen:
        return {
            "eval_seed": eval_seed,
            "eval_seeds": rep_seeds,
            "replicates_per_genome": len(rep_seeds),
            "opponent_policy_mode": "canonical_rule_based",
            "generations_evaluated": [],
            "results": [],
            "elite_results": [],
            "g1_comparison": None,
            "warnings": warnings,
            "cancelled": False,
            "note": "No archived generation representatives matched the requested filter.",
        }

    gen_rows: list[dict[str, Any]] = []
    elite_rows: list[dict[str, Any]] = []
    skipped_total = 0
    aborted = False

    for gen in sorted(rep_by_gen.keys()):
        reps = list(rep_by_gen[gen])[:max_per_generation]
        row, sk, was_aborted = _aggregate_generation_group(
            gen, reps, rep_seeds, brain_mode, neural_cfg, max_ticks_per_trial, "representative", control_cb
        )
        skipped_total += sk
        if was_aborted:
            aborted = True
            break
        if row is not None:
            gen_rows.append(row)

    if include_elite and not aborted:
        for gen in sorted(elite_by_gen.keys()):
            elites = sorted(
                elite_by_gen[gen],
                key=lambda r: (r.get("offspring_at_archive", 0), r.get("age_at_archive", 0)),
                reverse=True,
            )[:max_per_generation]
            row, sk, was_aborted = _aggregate_generation_group(
                gen, elites, rep_seeds, brain_mode, neural_cfg, max_ticks_per_trial, "elite", control_cb
            )
            skipped_total += sk
            if was_aborted:
                aborted = True
                break
            if row is not None:
                elite_rows.append(row)

    if skipped_total > 0:
        warnings.append(
            f"Skipped {skipped_total} archived record(s) with incompatible or missing neural topology/weights."
        )
    missing_legacy_ncfg = any(
        r.get("historical_brain_config_incomplete")
        or (
            isinstance(r.get("brain_config"), dict)
            and r["brain_config"].get("brain_mode") == "neural"
            and "neural_metabolic_cost" not in r["brain_config"]
        )
        for r in archive_records
        if (target_generations is None or int(r["generation"]) in target_generations)
    )
    if missing_legacy_ncfg:
        warnings.append(
            "Some legacy archived neural records lacked historical neural_metabolic_cost/connection config and used evaluation NeuralConfig rather than guaranteed historical metabolic parameters."
        )

    evaluated_gens = [int(r["generation"]) for r in gen_rows]
    has_g1 = 1 in evaluated_gens
    if gen_rows and not has_g1:
        warnings.append(
            f"Generation 1 is absent from evaluated archive (earliest archived generation is G{evaluated_gens[0]}). "
            "Comparison baseline is NOT Generation 1."
        )

    g1_comp = None
    if len(gen_rows) >= 2:
        g_base = gen_rows[0]
        g_last = gen_rows[-1]
        g1_comp = {
            "baseline_generation": g_base["generation"],
            "baseline_is_gen1": bool(g_base["generation"] == 1),
            "latest_generation": g_last["generation"],
            "composite_delta": round(
                float(g_last["composite_exploratory_score"]) - float(g_base["composite_exploratory_score"]),
                4,
            ),
            "foraging_delta": round(
                float(g_last["food_discovery_efficiency"]) - float(g_base["food_discovery_efficiency"]),
                4,
            ),
            "evasion_delta": round(
                float(g_last["predator_avoidance"]) - float(g_base["predator_avoidance"]),
                4,
            ),
            "unseen_adaptation_delta": round(
                float(g_last["adaptation_unseen_score"]) - float(g_base["adaptation_unseen_score"]),
                4,
            ),
            "generalization_delta": round(
                float(g_last["generalization_index"]) - float(g_base["generalization_index"]),
                4,
            ),
        }

    note = (
        "Evaluated in isolated deterministic multi-seed mini-arenas using each record's own saved brain topology. "
        "Within-arena symmetric clones share one trial; sample uncertainty reflects independent archived organisms only."
    )
    if warnings:
        note = f"{note} {' '.join(warnings)}"

    return {
        "eval_seed": eval_seed,
        "eval_seeds": rep_seeds,
        "replicates_per_genome": len(rep_seeds),
        "opponent_policy_mode": "canonical_rule_based",
        "generations_evaluated": evaluated_gens,
        "results": gen_rows,
        "elite_results": elite_rows,
        "g1_comparison": g1_comp,
        "warnings": warnings,
        "cancelled": aborted,
        "note": note,
    }
