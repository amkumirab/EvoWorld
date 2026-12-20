"""Reproduction rules, sexual/asexual inheritance, conserved energy transfer, and offspring creation (V2)."""

from __future__ import annotations

import math
import numpy as np

from .config import SimulationConfig
from .environment import Environment
from .genetics import crossover_genomes, mutate_genome
from .morphology import compute_effective_vision
from .organism import Organism
from .spatial_index import SpatialHash


def can_reproduce(
    org: Organism,
    config: SimulationConfig,
    current_population: int,
) -> bool:
    """Strictly verify biological and computational reproduction preconditions."""
    if not org.alive:
        return False
    if current_population >= config.world.max_population:
        return False
    if org.age < config.evolution.maturity_age:
        return False
    if org.reproduction_cooldown > 0:
        return False
    if org.energy < org.phenotype.reproduction_energy_threshold:
        return False
    return True


def attempt_reproduction(
    parent: Organism,
    org_index: SpatialHash[Organism],
    env: Environment,
    config: SimulationConfig,
    next_id: int,
    current_population: int,
    mutation_rng: np.random.Generator,
    behavior_rng: np.random.Generator,
    neural_willingness: float | None = None,
    morphology_rng: np.random.Generator | None = None,
    comm_rng: np.random.Generator | None = None,
) -> tuple[Organism | None, int, float]:
    """Attempt asexual or sexual reproduction for an eligible parent organism.

    Uses isolated `mutation_rng` for genetic operators and `behavior_rng` for placement.
    Conserves energy: child_energy <= parent investment; overhead is spent.
    Returns (offspring_or_None, updated_next_id, overhead_energy_spent).
    """
    if not can_reproduce(parent, config, current_population):
        return None, next_id, 0.0

    if neural_willingness is not None and neural_willingness < 0.45:
        return None, next_id, 0.0

    evo = config.evolution
    mate: Organism | None = None

    if evo.reproduction_mode in ("sexual", "hybrid"):
        eff_vr = compute_effective_vision(
            parent.phenotype.vision_radius,
            parent.genome.morphology,
            env.effective_illumination,
            config.morphology,
        )
        search_r = eff_vr * evo.mate_search_radius_multiplier
        candidates = org_index.query_radius(parent.x, parent.y, search_r, exclude_item=parent)
        best_dist_sq = float("inf")
        for cand, d_sq in candidates:
            if not can_reproduce(cand, config, current_population):
                continue
            if cand.policy_override != parent.policy_override:
                continue
            if abs(cand.genome.food_preference - parent.genome.food_preference) > 0.45:
                continue
            if d_sq < best_dist_sq:
                best_dist_sq = d_sq
                mate = cand

        if evo.reproduction_mode == "sexual" and mate is None:
            return None, next_id, 0.0

    # Energy budget validation BEFORE allocating offspring
    overhead = evo.reproduction_overhead_cost
    if mate is not None:
        p_invest = parent.energy * parent.phenotype.reproduction_investment * 0.58
        m_invest = mate.energy * mate.phenotype.reproduction_investment * 0.58
        if (
            parent.energy - p_invest - overhead * 0.5 < 5.0
            or mate.energy - m_invest - overhead * 0.5 < 5.0
        ):
            return None, next_id, 0.0
    else:
        p_invest = parent.energy * parent.phenotype.reproduction_investment
        if parent.energy - p_invest - overhead < 5.0:
            return None, next_id, 0.0

    # Compute inherited genotype via dedicated mutation_rng
    if mate is not None:
        base_genome = crossover_genomes(
            parent.genome,
            mate.genome,
            mutation_rng,
            crossover_rate=evo.crossover_rate,
            morphology_rng=morphology_rng,
            comm_rng=comm_rng,
        )
        parent_ids = (parent.id, mate.id)
        generation = max(parent.generation, mate.generation) + 1
        lineage_id = parent.lineage_id
        strain_id = parent.strain_id
    else:
        base_genome = parent.genome
        parent_ids = (parent.id,)
        generation = parent.generation + 1
        lineage_id = parent.lineage_id
        strain_id = parent.strain_id

    arena_rule_opponent = parent.policy_override == "canonical_rule_based"
    morph_cfg = config.morphology
    comm_cfg = config.communication
    child_genome, num_mut = mutate_genome(
        base_genome,
        mutation_rng,
        mutation_rate=evo.mutation_rate,
        mutation_strength=evo.mutation_strength,
        neural_mutation_rate=(0.0 if arena_rule_opponent else evo.effective_neural_mutation_rate()),
        neural_mutation_strength=(0.0 if arena_rule_opponent else evo.effective_neural_mutation_strength()),
        connection_mutation_rate=(
            0.0
            if arena_rule_opponent
            else (evo.connection_mutation_rate if config.neural.connection_evolution else 0.0)
        ),
        morphology_rng=morphology_rng,
        morph_mutation_rate=(
            0.0
            if (arena_rule_opponent or not morph_cfg.enabled)
            else morph_cfg.effective_mutation_rate(evo.mutation_rate)
        ),
        morph_mutation_strength=(
            0.0
            if (arena_rule_opponent or not morph_cfg.enabled)
            else morph_cfg.effective_mutation_strength(evo.mutation_strength)
        ),
        morph_frozen=bool(morph_cfg.frozen or arena_rule_opponent),
        comm_rng=comm_rng,
        comm_mutation_rate=(
            0.0
            if (arena_rule_opponent or not comm_cfg.enabled)
            else comm_cfg.effective_mutation_rate(evo.mutation_rate)
        ),
        comm_mutation_strength=(
            0.0
            if (arena_rule_opponent or not comm_cfg.enabled)
            else comm_cfg.effective_mutation_strength(evo.mutation_strength)
        ),
        comm_frozen=bool(comm_cfg.frozen or arena_rule_opponent),
    )

    if mate is not None:
        parent.energy -= p_invest + overhead * 0.5
        mate.energy -= m_invest + overhead * 0.5
        parent.energy_spent_total += p_invest + overhead * 0.5
        mate.energy_spent_total += m_invest + overhead * 0.5
        parent.reproduction_cooldown = evo.reproduction_cooldown
        mate.reproduction_cooldown = evo.reproduction_cooldown
        parent.offspring_count += 1
        mate.offspring_count += 1
        raw_child_energy = p_invest + m_invest
    else:
        parent.energy -= p_invest + overhead
        parent.energy_spent_total += p_invest + overhead
        parent.reproduction_cooldown = evo.reproduction_cooldown
        parent.offspring_count += 1
        raw_child_energy = p_invest

    # Conserved energy partition: offspring's initial biomass AND energy come strictly from parental investment.
    total_invest = (p_invest + m_invest) if mate is not None else p_invest
    target_adult_bio = min(14.0 + child_genome.body_size * 10.5, total_invest * 0.55)
    child_biomass = max(0.5, target_adult_bio)
    raw_child_energy = max(0.0, total_invest - child_biomass)

    spawn_x, spawn_y = env.find_passable_position(
        behavior_rng,
        near_x=parent.x,
        near_y=parent.y,
        spread=parent.phenotype.body_radius * 2.5 + 10.0,
    )
    explore_angle = float(behavior_rng.uniform(0.0, 2.0 * math.pi))

    child = Organism.create(
        org_id=next_id,
        x=spawn_x,
        y=spawn_y,
        genome=child_genome,
        energy=raw_child_energy,
        generation=generation,
        parent_ids=parent_ids,
        lineage_id=lineage_id,
        strain_id=strain_id,
        explore_angle=explore_angle,
        mutations_from_parent=num_mut,
        neural_cfg=config.neural,
        brain_mode=config.behavior.brain_mode,
        trail_length=config.analytics.trail_length,
        initial_biomass=child_biomass,
        morphology_cfg=morph_cfg,
        comm_cfg=comm_cfg,
    )
    # Propagate arena-only canonical opponent policy override so opponent descendants never switch to evaluated neural policy
    if parent.policy_override is not None:
        child.policy_override = parent.policy_override
    # Exact dissipated energy: parental total deduction minus exact child biomass & stored energy
    dissipated = (total_invest + overhead) - (child.biomass_energy + child.energy)
    parent.behavior_state = "reproduce"
    return child, next_id + 1, dissipated
