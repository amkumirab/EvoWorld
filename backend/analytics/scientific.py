"""Advanced scientific analytics: neural complexity, behavioral diversity & clusters, outcome surfaces, and selection differentials (EvoWorld V3.1.2)."""

from __future__ import annotations

import math
from typing import Any
import numpy as np

from ..engine.genetics import GENE_BOUNDS, GENE_NAMES
from ..engine.world import World
from .statistics import (
    SeedLeakageError,
    SeedPartitionPolicy,
    benjamini_hochberg_adjust,
    holm_bonferroni_adjust,
    paired_comparison_full,
    student_t_critical_975,
    student_t_two_tailed_p,
    wilcoxon_signed_rank,
)

ALL_BEHAVIOR_STATES: tuple[str, ...] = (
    "explore",
    "seek_food",
    "seek_memory",
    "consume",
    "escape",
    "hunt",
    "rest",
    "reproduce",
    "avoid_hazard",
)

SCIENTIFIC_INTERPRETATION_NOTE = (
    "Distinguish carefully: (1) Inter-generational shifts (G_latest - G_1) reflect inherited allelic/synaptic frequency "
    "changes from natural selection + drift across surviving cohorts; (2) Within-cohort selection differentials (S) "
    "measure observational phenotypic covariance with reproduction, NOT causal fitness proof; "
    "(3) Recurrent hidden/memory vectors hold transient within-lifetime activation state while network weights stay fixed after birth "
    "(no online synaptic plasticity/learning); (4) Behavioral diversity and clusters summarize realized states, NOT intelligence or biological species."
)


def compute_neural_complexity_summary(world: World) -> dict[str, Any]:
    """Measure structural neural complexity across living organisms (explicitly distinguished from intelligence)."""
    base = {
        "enabled": world.config.behavior.brain_mode == "neural",
        "architecture": world.config.neural.architecture,
        "sensory_mode": world.config.neural.sensory_mode,
        "motor_mode": world.config.neural.motor_mode,
        "memory_size": world.config.neural.memory_size,
        "connection_evolution": world.config.neural.connection_evolution,
        "init_mode": world.config.neural.init_mode,
        "has_weight_learning": False,
        "interpretation_note": (
            "Parameter count and synapse density quantify structural network capacity only, NOT organism intelligence or cognition. "
            "Synaptic weights remain fixed within an individual's lifetime (neuroevolution occurs across generations)."
        ),
    }
    if hasattr(world, "sync_neural_telemetry"):
        world.sync_neural_telemetry()
    neural_orgs = [o for o in world.organisms if o.brain is not None]
    if not neural_orgs:
        return {
            **base,
            "neural_population": 0,
            "mean_total_params": 0,
            "mean_active_connections": 0.0,
            "mean_connection_density": 0.0,
            "connection_density_std": 0.0,
            "mean_abs_weight": 0.0,
            "hidden_activation_dispersion": 0.0,
        }

    metrics = [o.brain.complexity_metrics() for o in neural_orgs if o.brain is not None]
    h_vecs = [o.last_neural_hidden for o in neural_orgs if len(o.last_neural_hidden) > 0]
    hid_disp = 0.0
    if len(h_vecs) >= 2:
        h_mat = np.array(h_vecs, dtype=np.float64)
        hid_disp = float(np.mean(np.std(h_mat, axis=0)))

    return {
        **base,
        "neural_population": len(neural_orgs),
        "mean_total_params": int(metrics[0]["total_params"]),
        "mean_active_connections": round(float(np.mean([m["active_connections"] for m in metrics])), 2),
        "mean_connection_density": round(float(np.mean([m["connection_density"] for m in metrics])), 4),
        "connection_density_std": round(
            float(np.std([m["connection_density"] for m in metrics], ddof=1)) if len(metrics) > 1 else 0.0,
            4,
        ),
        "mean_abs_weight": round(float(np.mean([m["mean_abs_weight"] for m in metrics])), 4),
        "hidden_activation_dispersion": round(hid_disp, 4),
    }


def compute_behavioral_diversity(world: World) -> dict[str, Any]:
    """Quantify realized behavioral state entropy and motor output dispersion without state misclassification."""
    orgs = world.organisms
    keys = [*ALL_BEHAVIOR_STATES]
    if not orgs:
        return {
            "population": 0,
            "action_state_entropy": 0.0,
            "state_distribution": {s: 0.0 for s in keys},
            "other_state_count": 0,
            "motor_output_diversity": 0.0,
        }

    counts: dict[str, int] = {s: 0 for s in keys}
    other_count = 0
    for o in orgs:
        if o.behavior_state in counts:
            counts[o.behavior_state] += 1
        else:
            other_count += 1
            counts.setdefault("other", 0)
            counts["other"] += 1

    n = len(orgs)
    dist = {s: round(c / n, 4) for s, c in counts.items()}
    probs = [c / n for c in counts.values() if c > 0]
    max_ent = math.log(max(2, len(counts)))
    raw_ent = -sum(p * math.log(p) for p in probs)
    norm_ent = raw_ent / max_ent if max_ent > 0 else 0.0

    motor_vecs = [o.last_neural_outputs for o in orgs if len(o.last_neural_outputs) >= 6]
    motor_div = 0.0
    if len(motor_vecs) >= 2:
        mat = np.array(motor_vecs, dtype=np.float64)
        motor_div = float(np.clip(np.mean(np.std(mat, axis=0)) * 2.0, 0.0, 1.0))

    return {
        "population": n,
        "action_state_entropy": round(norm_ent, 4),
        "state_distribution": dist,
        "other_state_count": other_count,
        "motor_output_diversity": round(motor_div, 4),
    }


def compute_behavioral_clusters(world: World, threshold: float = 0.36) -> dict[str, Any]:
    """Unsupervised greedy centroid grouping in realized behavioral/sensory-motor feature space."""
    orgs = world.organisms
    note = (
        "Exploratory clustering over realized speed, energy reserve, foraging memory, diet preference, "
        "action state, and neural outputs. Reflects phenotypic/state similarity, NOT intelligence or biological species."
    )
    if not orgs:
        return {"note": note, "cluster_count": 0, "clusters": []}

    centroids: list[np.ndarray] = []
    clusters: list[dict[str, Any]] = []

    for o in orgs:
        spd_ratio = min(1.0, math.hypot(o.vx, o.vy) / max(0.5, o.phenotype.max_speed))
        e_ratio = o.energy / max(1.0, o.phenotype.max_energy)
        state_vec = [
            spd_ratio,
            e_ratio,
            o.genome.food_preference,
            o.genome.aggression,
            min(1.0, o.memory_food_strength),
            1.0 if o.behavior_state == "hunt" else 0.0,
            1.0 if o.behavior_state == "escape" else 0.0,
            1.0 if o.behavior_state == "rest" else 0.0,
            1.0 if o.behavior_state == "reproduce" else 0.0,
            1.0 if o.behavior_state == "consume" else 0.0,
        ]
        if len(o.last_neural_outputs) >= 6:
            state_vec.extend([float(v) for v in o.last_neural_outputs[:6]])
        vec = np.array(state_vec, dtype=np.float64)

        best_idx = -1
        best_dist = float("inf")
        for idx, c in enumerate(centroids):
            if c.shape != vec.shape:
                continue
            d = float(np.linalg.norm(vec - c) / math.sqrt(len(vec)))
            if d <= threshold and d < best_dist:
                best_dist = d
                best_idx = idx

        if best_idx == -1:
            centroids.append(vec.copy())
            clusters.append(
                {
                    "cluster_id": len(clusters) + 1,
                    "count": 1,
                    "dominant_state": o.behavior_state,
                    "states": {o.behavior_state: 1},
                    "roles": {o.phenotype.role: 1},
                    "mean_speed_ratio": spd_ratio,
                    "mean_energy_ratio": e_ratio,
                }
            )
        else:
            cl = clusters[best_idx]
            cnt = cl["count"]
            centroids[best_idx] = (centroids[best_idx] * cnt + vec) / (cnt + 1)
            cl["count"] = cnt + 1
            cl["states"][o.behavior_state] = cl["states"].get(o.behavior_state, 0) + 1
            cl["roles"][o.phenotype.role] = cl["roles"].get(o.phenotype.role, 0) + 1
            cl["mean_speed_ratio"] = (cl["mean_speed_ratio"] * cnt + spd_ratio) / (cnt + 1)
            cl["mean_energy_ratio"] = (cl["mean_energy_ratio"] * cnt + e_ratio) / (cnt + 1)
            cl["dominant_state"] = max(cl["states"].items(), key=lambda kv: kv[1])[0]

    for cl in clusters:
        cl["mean_speed_ratio"] = round(cl["mean_speed_ratio"], 3)
        cl["mean_energy_ratio"] = round(cl["mean_energy_ratio"], 3)
    clusters.sort(key=lambda c: c["count"], reverse=True)
    return {
        "note": note,
        "threshold": threshold,
        "cluster_count": len(clusters),
        "clusters": clusters[:20],
    }


def compute_fitness_landscape(
    world: World,
    x_trait: str = "movement_speed",
    y_trait: str = "body_size",
    bins: int = 7,
) -> dict[str, Any]:
    """Observational 2D realized trait-outcome surface (explicitly not a causal fitness surface)."""
    if x_trait not in GENE_BOUNDS or y_trait not in GENE_BOUNDS:
        raise ValueError(f"Traits must be valid GENE_NAMES; got {x_trait}, {y_trait}")
    bins = max(3, min(15, int(bins)))
    sample = list(world.organisms) + list(world.dead_records)
    living_censored = len(world.organisms)
    dead_truncated = world.total_deaths > len(world.dead_records)

    x_lo, x_hi = GENE_BOUNDS[x_trait]
    y_lo, y_hi = GENE_BOUNDS[y_trait]
    x_edges = np.linspace(x_lo, x_hi, bins + 1)
    y_edges = np.linspace(y_lo, y_hi, bins + 1)

    grid: list[dict[str, Any]] = []
    buckets: dict[tuple[int, int], list] = {}
    for o in sample:
        xv = float(getattr(o.genome, x_trait))
        yv = float(getattr(o.genome, y_trait))
        ix = min(bins - 1, max(0, int((xv - x_lo) / max(1e-9, x_hi - x_lo) * bins)))
        iy = min(bins - 1, max(0, int((yv - y_lo) / max(1e-9, y_hi - y_lo) * bins)))
        buckets.setdefault((ix, iy), []).append(o)

    for iy in range(bins):
        for ix in range(bins):
            grp = buckets.get((ix, iy), [])
            dead_grp = [g for g in grp if not g.alive]
            grid.append(
                {
                    "ix": ix,
                    "iy": iy,
                    "x_center": round(float(0.5 * (x_edges[ix] + x_edges[ix + 1])), 3),
                    "y_center": round(float(0.5 * (y_edges[iy] + y_edges[iy + 1])), 3),
                    "count": len(grp),
                    "mean_offspring": round(float(np.mean([g.offspring_count for g in grp])), 3) if grp else 0.0,
                    "mean_completed_lifespan": (
                        round(float(np.mean([g.age for g in dead_grp])), 1) if dead_grp else None
                    ),
                }
            )

    return {
        "empirical_surface_type": "observational_trait_outcome_surface",
        "x_trait": x_trait,
        "y_trait": y_trait,
        "bins": bins,
        "sample_size": len(sample),
        "living_censored_count": living_censored,
        "dead_records_truncated": dead_truncated,
        "note": (
            "Observational trait-outcome surface (NOT an experimentally established causal fitness landscape). "
            "Subject to right-censoring on living organisms, ecological confounding across roles/ages, and finite dead-record retention."
        ),
        "cells": grid,
    }


def _compute_role_selection_differentials(pool: list, mature_age: int) -> list[dict[str, Any]]:
    reproducers = [o for o in pool if o.offspring_count > 0]
    if len(pool) < 4:
        return []
    out: list[dict[str, Any]] = []
    for name in GENE_NAMES:
        vals = np.array([getattr(o.genome, name) for o in pool], dtype=np.float64)
        mean_all = float(np.mean(vals))
        std_all = float(np.std(vals))
        if reproducers:
            w = np.array([float(o.offspring_count) for o in reproducers], dtype=np.float64)
            rvals = np.array([getattr(o.genome, name) for o in reproducers], dtype=np.float64)
            mean_rep = float(np.sum(w * rvals) / max(1.0, np.sum(w)))
        else:
            mean_rep = mean_all
        s = mean_rep - mean_all
        out.append(
            {
                "trait": name,
                "selection_differential": round(s, 4),
                "selection_intensity": round(s / std_all if std_all > 1e-9 else 0.0, 4),
            }
        )
    out.sort(key=lambda d: abs(d["selection_intensity"]), reverse=True)
    return out[:6]


def compute_selection_pressure_analysis(world: World) -> dict[str, Any]:
    """Compute observational within-generation selection differentials with explicit censoring, role, and G1 checks."""
    sample = list(world.organisms) + list(world.dead_records)
    mature_pool = [
        o for o in sample
        if o.age >= world.config.evolution.maturity_age or o.offspring_count > 0 or not o.alive
    ]
    censored_living_count = sum(1 for o in sample if o.alive)
    completed_dead_count = sum(1 for o in sample if not o.alive)
    dead_truncated = world.total_deaths > len(world.dead_records)
    reproducers = [o for o in mature_pool if o.offspring_count > 0]

    g1_pool = [o for o in sample if o.generation == 1]
    g1_present = len(g1_pool) > 0
    latest_gen = max((o.generation for o in world.organisms), default=1)
    glate_pool = [o for o in world.organisms if o.generation == latest_gen]

    differentials: list[dict[str, Any]] = []
    if len(mature_pool) >= 4:
        for name in GENE_NAMES:
            all_vals = np.array([getattr(o.genome, name) for o in mature_pool], dtype=np.float64)
            mean_all = float(np.mean(all_vals))
            std_all = float(np.std(all_vals))
            if reproducers:
                w = np.array([float(o.offspring_count) for o in reproducers], dtype=np.float64)
                rep_vals = np.array([getattr(o.genome, name) for o in reproducers], dtype=np.float64)
                mean_rep = float(np.sum(w * rep_vals) / max(1.0, np.sum(w)))
            else:
                mean_rep = mean_all
            sel_diff = mean_rep - mean_all
            intensity = sel_diff / std_all if std_all > 1e-9 else 0.0

            gen_shift: float | None = None
            if g1_present and glate_pool and latest_gen > 1:
                m1 = float(np.mean([getattr(o.genome, name) for o in g1_pool]))
                m_late = float(np.mean([getattr(o.genome, name) for o in glate_pool]))
                gen_shift = round(m_late - m1, 4)

            differentials.append(
                {
                    "trait": name,
                    "mean_population": round(mean_all, 4),
                    "std_population": round(std_all, 4),
                    "mean_reproducers_weighted": round(mean_rep, 4),
                    "selection_differential": round(sel_diff, 4),
                    "selection_intensity": round(intensity, 4),
                    "gen_shift_latest_minus_g1": gen_shift,
                }
            )
        differentials.sort(key=lambda d: abs(d["selection_intensity"]), reverse=True)

    by_role: dict[str, Any] = {}
    for role in ("herbivore", "omnivore", "carnivore"):
        r_pool = [o for o in mature_pool if o.phenotype.role == role]
        if r_pool:
            by_role[role] = {
                "pool_size": len(r_pool),
                "reproducers": sum(1 for o in r_pool if o.offspring_count > 0),
                "top_differentials": _compute_role_selection_differentials(
                    r_pool, world.config.evolution.maturity_age
                ),
            }

    return {
        "pool_size": len(mature_pool),
        "reproducer_count": len(reproducers),
        "censored_living_count": censored_living_count,
        "completed_dead_count": completed_dead_count,
        "dead_records_truncated": dead_truncated,
        "g1_present": g1_present,
        "latest_living_generation": latest_gen,
        "by_role": by_role,
        "behavior_provenance": {
            "brain_mode": world.config.behavior.brain_mode,
            "neural_init_mode": world.config.neural.init_mode if world.config.behavior.brain_mode == "neural" else None,
            "programmed_rules_active": world.config.behavior.brain_mode == "rule_based",
            "within_lifetime_synaptic_learning": False,
            "recurrent_memory_active": (
                world.config.behavior.brain_mode == "neural"
                and (world.config.neural.architecture == "recurrent" or world.config.neural.memory_size > 0)
            ),
            "optional_rule_modules": {
                "enable_grouping": world.config.behavior.enable_grouping,
                "enable_territoriality": world.config.behavior.enable_territoriality,
                "enable_food_memory": world.config.behavior.enable_food_memory,
            },
        },
        "disclaimer": SCIENTIFIC_INTERPRETATION_NOTE,
        "selection_differentials": differentials,
    }


def paired_statistical_comparison(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    """Compute paired seed-by-seed statistics (mean delta, std, Student-t 95% CI, paired t, Cohen's dz)."""
    n = min(len(vals_a), len(vals_b))
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "std_diff": 0.0, "ci95": None, "paired_t": None, "cohens_dz": None}
    a = np.array(vals_a[:n], dtype=np.float64)
    b = np.array(vals_b[:n], dtype=np.float64)
    diffs = b - a
    mean_d = float(np.mean(diffs))
    wins_b = int(np.sum(diffs > 1e-9))
    wins_a = int(np.sum(diffs < -1e-9))
    ties = int(n - wins_b - wins_a)
    if n < 2:
        return {
            "n": n,
            "mean_diff": round(mean_d, 4),
            "std_diff": 0.0,
            "ci95": None,
            "paired_t": None,
            "cohens_dz": None,
            "wins_b": wins_b,
            "wins_a": wins_a,
            "ties": ties,
        }
    std_d = float(np.std(diffs, ddof=1))
    from ..scenarios.experiment_runner import _t_critical_95

    t_crit = _t_critical_95(n) or student_t_critical_975(n - 1)
    se = std_d / math.sqrt(n)
    ci95 = round(float(t_crit * se), 4)
    paired_t = round(mean_d / se, 4) if se > 1e-12 else None
    cohens_dz = round(mean_d / std_d, 4) if std_d > 1e-12 else None
    p_value_t = student_t_two_tailed_p(mean_d / se, n - 1) if se > 1e-12 else (1.0 if abs(mean_d) <= 1e-12 else 0.0)
    wx = wilcoxon_signed_rank(vals_a[:n], vals_b[:n])
    return {
        "n": n,
        "mean_diff": round(mean_d, 4),
        "std_diff": round(std_d, 4),
        "ci95": ci95,
        "paired_t": paired_t,
        "cohens_dz": cohens_dz,
        "p_value_t": round(float(p_value_t), 8),
        "wilcoxon_w": wx["w_stat"],
        "wilcoxon_p": round(float(wx["p_value"]), 8) if wx["p_value"] is not None else None,
        "wins_b": wins_b,
        "wins_a": wins_a,
        "ties": ties,
    }
