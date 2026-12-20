"""Metabolic energy accounting, thermal stress, health, aging, and disease mechanics (V2)."""

from __future__ import annotations

import math
import numpy as np

from .communication import compute_sensory_maintenance_cost
from .config import SimulationConfig
from .environment import Environment, TERRAIN_HAZARD
from .organism import Organism
from .spatial_index import SpatialHash


def _scale_prob(p: float, dt: float) -> float:
    """Convert per-unit-time probability p to a fixed_dt step probability cleanly."""
    p_clamped = min(1.0, max(0.0, p))
    if dt == 1.0 or p_clamped <= 0.0:
        return p_clamped
    if p_clamped >= 1.0:
        return 1.0
    return 1.0 - math.pow(1.0 - p_clamped, dt)


def compute_energy_expenditure(
    org: Organism,
    local_temp: float,
    config: SimulationConfig,
) -> float:
    """Calculate single-tick energy expenditure from explicit biological trade-offs."""
    phen = org.phenotype
    maintenance = phen.metabolic_cost_base + phen.vision_cost + phen.immunity_cost
    if org.behavior_state == "rest":
        maintenance *= config.behavior.rest_energy_discount

    if (
        config.behavior.brain_mode == "neural"
        and org.brain is not None
        and org.policy_override != "canonical_rule_based"
    ):
        maintenance += config.neural.neural_metabolic_cost * (
            0.45 + 0.55 * org.brain.connection_density
        )
    # Cognitive retention maintenance trade-off
    maintenance += 0.008 * org.genome.memory_retention
    # P1-C structural morphology organ maintenance (non-discounted ongoing biological cost)
    maintenance += phen.morphology_maintenance_cost
    # P2-A communication receptor maintenance cost (proportional to heritable receiver_gain)
    if config.communication.enabled and org.policy_override != "canonical_rule_based":
        maintenance += compute_sensory_maintenance_cost(
            org.genome.communication, config.communication
        )

    speed_sq = org.vx * org.vx + org.vy * org.vy
    movement_cost = phen.movement_cost_factor * speed_sq

    temp_diff = abs(local_temp - phen.thermal_optimum)
    excess_temp = max(0.0, temp_diff - phen.thermal_tolerance_width)
    thermal_cost = 0.008 * (excess_temp ** 1.6) if excess_temp > 0.0 else 0.0

    disease_cost = (
        config.disease.energy_drain_per_tick
        if (config.disease.enabled and org.infected)
        else 0.0
    )

    return (maintenance + movement_cost + thermal_cost + disease_cost) * config.fixed_dt


def step_metabolism_and_health(
    organisms: list[Organism],
    org_index: SpatialHash[Organism],
    env: Environment,
    config: SimulationConfig,
    tick: int,
    rng: np.random.Generator,
) -> tuple[list[Organism], float]:
    """Update metabolism, aging, terrain hazards, and disease for all living organisms.

    Returns (newly_dead_organisms, total_metabolic_energy_spent).
    """
    dead: list[Organism] = []
    total_spent = 0.0
    disease_cfg = config.disease
    dt = config.fixed_dt

    # Optional scheduled outbreak
    if (
        disease_cfg.enabled
        and disease_cfg.outbreak_tick is not None
        and tick == disease_cfg.outbreak_tick
        and organisms
    ):
        uninfected = [o for o in organisms if o.alive and not o.infected]
        if uninfected:
            count = min(disease_cfg.outbreak_count, len(uninfected))
            chosen_idx = rng.choice(len(uninfected), size=count, replace=False)
            for idx in chosen_idx:
                uninfected[int(idx)].infected = True
                uninfected[int(idx)].infection_ticks = 0

    for org in organisms:
        if not org.alive:
            continue

        org.age += 1
        if org.reproduction_cooldown > 0:
            org.reproduction_cooldown -= 1

        local_temp = env.temperature_at(org.x, org.y)
        energy_cost = compute_energy_expenditure(org, local_temp, config)
        actual_spent = min(max(0.0, org.energy), energy_cost)
        org.energy = max(0.0, org.energy - energy_cost)
        org.energy_spent_total += actual_spent
        total_spent += actual_spent

        # Terrain hazard check
        terrain = env.terrain_at(org.x, org.y)
        if terrain == TERRAIN_HAZARD:
            org.health -= 0.85 * dt
            haz_drain = min(org.energy, 0.35 * dt)
            org.energy -= haz_drain
            org.energy_spent_total += haz_drain
            total_spent += haz_drain
            if org.health <= 0.0:
                org.alive = False
                org.cause_of_death = "hazard"
                org.death_tick = tick
                dead.append(org)
                continue

        # Disease transmission, recovery, and mortality (strictly gated by disease.enabled)
        if disease_cfg.enabled:
            if org.infected:
                org.infection_ticks += 1
                res = org.genome.disease_resistance
                recovery_prob = _scale_prob(
                    disease_cfg.base_recovery_rate_per_tick * (0.4 + 1.8 * res),
                    dt,
                )
                if rng.random() < recovery_prob:
                    org.infected = False
                    org.infection_ticks = 0
                else:
                    mortality_prob = _scale_prob(
                        max(0.0, disease_cfg.mortality_rate_per_tick * (1.25 - 0.85 * res)),
                        dt,
                    )
                    if rng.random() < mortality_prob:
                        org.energy = max(0.0, org.energy)
                        org.alive = False
                        org.cause_of_death = "disease"
                        org.death_tick = tick
                        dead.append(org)
                        continue
            else:
                neighbors = org_index.query_radius(
                    org.x,
                    org.y,
                    disease_cfg.transmission_radius,
                    exclude_item=org,
                )
                infected_neighbors = sum(1 for n, _ in neighbors if n.alive and n.infected)
                if infected_neighbors > 0:
                    susceptibility = 1.0 - 0.88 * org.genome.disease_resistance
                    per_neighbor = _scale_prob(
                        disease_cfg.base_infection_probability * susceptibility,
                        dt,
                    )
                    p_infect = 1.0 - math.pow(max(0.0, 1.0 - per_neighbor), infected_neighbors)
                    if rng.random() < p_infect:
                        org.infected = True
                        org.infection_ticks = 0

        # Health recovery when well-fed, or starvation damage when energy depleted
        if org.energy <= 0.0:
            org.energy = 0.0
            org.health -= 1.8 * dt
            if org.health <= 0.0:
                org.alive = False
                org.cause_of_death = "starvation"
                org.death_tick = tick
                dead.append(org)
                continue
        elif org.energy > org.phenotype.max_energy * 0.55 and org.health < org.phenotype.max_health:
            regen = 0.25 * (0.5 if org.infected else 1.0) * dt
            org.health = min(org.phenotype.max_health, org.health + regen)
            heal_cost = min(org.energy, regen * 0.4)
            org.energy -= heal_cost
            org.energy_spent_total += heal_cost
            total_spent += heal_cost

        # Juvenile somatic growth: convert surplus stored energy 1:1 into structural biomass
        if (
            org.biomass_energy < org.phenotype.biomass_energy
            and org.energy > org.phenotype.max_energy * 0.45
        ):
            needed_bio = org.phenotype.biomass_energy - org.biomass_energy
            surplus = org.energy - org.phenotype.max_energy * 0.35
            grow = min(0.35 * dt, needed_bio, max(0.0, surplus))
            if grow > 0.0:
                org.energy -= grow
                org.biomass_energy += grow

        # Old age check
        if org.age >= org.phenotype.max_age:
            org.alive = False
            org.cause_of_death = "old_age"
            org.death_tick = tick
            dead.append(org)

    return dead, total_spent
