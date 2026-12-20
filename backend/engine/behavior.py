"""Staged sensory perception, movement, feeding, predation, and neuroevolution behavior (V2.1)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .config import MorphologyConfig, SimulationConfig, effective_neural_dims
from .environment import Environment, FoodItem, TERRAIN_HAZARD, TERRAIN_WATER
from .morphology import compute_effective_vision
from .organism import Organism
from .spatial_index import SpatialHash


@dataclass(frozen=True, slots=True)
class PerceptionSnapshot:
    """Immutable scalar sensory state captured at tick-start before any movement occurs."""

    food_x: float | None
    food_y: float | None
    food_dist_sq: float
    threat_x: float | None
    threat_y: float | None
    threat_dist_sq: float
    prey_x: float | None
    prey_y: float | None
    prey_dist_sq: float
    mate_x: float | None
    mate_y: float | None
    mate_dist_sq: float
    herbivore_centroid_x: float | None
    herbivore_centroid_y: float | None
    territorial_repulsion_x: float
    territorial_repulsion_y: float
    haz_x: float
    haz_y: float
    has_hazard: bool
    nearby_org_count: int = 0
    signal_intensity: float = 0.0
    signal_dir_x: float = 0.0
    signal_dir_y: float = 0.0
    signal_hits: int = 0


def _is_predator_threat(viewer: Organism, other: Organism) -> bool:
    """Return True if `other` poses a credible predation threat to `viewer`."""
    if not other.alive or other is viewer:
        return False
    if other.phenotype.role == "herbivore" and other.genome.aggression < 0.65:
        return False
    if other.genome.food_preference < 0.38 and other.genome.aggression < 0.65:
        return False
    return (
        other.phenotype.bite_damage > viewer.phenotype.bite_damage * 0.85
        or other.phenotype.body_radius > viewer.phenotype.body_radius * 0.92
    )


def _is_valid_prey(hunter: Organism, target: Organism) -> bool:
    """Return True if `hunter` considers `target` huntable prey."""
    if not target.alive or target is hunter:
        return False
    if hunter.lineage_id == target.lineage_id and hunter.genome.aggression < 0.85:
        return False
    size_ratio = target.phenotype.body_radius / max(1.0, hunter.phenotype.body_radius)
    max_ratio = 1.05 + hunter.genome.risk_tolerance * 0.45
    return size_ratio <= max_ratio


def _food_utility(org: Organism, food: FoodItem, dist_sq: float) -> float:
    """Score food attractiveness within sensory range using diet efficiency & distance."""
    eff = org.phenotype.plant_efficiency if food.kind == "plant" else org.phenotype.meat_efficiency
    if eff <= 0.08:
        return -1.0
    return (food.energy * eff) / (math.sqrt(dist_sq) + 12.0)


def _hazard_avoidance_vector(org: Organism, env: Environment) -> tuple[float, float]:
    """Probe short distance ahead for water or toxic hazard tiles."""
    probe_dist = org.phenotype.body_radius + 22.0
    ang = (
        math.atan2(org.vy, org.vx)
        if (org.vx * org.vx + org.vy * org.vy) > 0.02
        else org.explore_angle
    )
    ax = 0.0
    ay = 0.0
    for offset in (-0.55, 0.0, 0.55):
        pa = ang + offset
        px = org.x + math.cos(pa) * probe_dist
        py = org.y + math.sin(pa) * probe_dist
        if (
            px < 4.0
            or px >= env.world_cfg.width - 4.0
            or py < 4.0
            or py >= env.world_cfg.height - 4.0
        ):
            ax -= math.cos(pa)
            ay -= math.sin(pa)
            continue
        t = env.terrain_at(px, py)
        if t == TERRAIN_WATER or (t == TERRAIN_HAZARD and org.genome.risk_tolerance < 0.7):
            ax -= math.cos(pa)
            ay -= math.sin(pa)
    return ax, ay


def capture_perceptions(
    organisms: list[Organism],
    org_index: SpatialHash[Organism],
    env: Environment,
    morphology_cfg: MorphologyConfig | None = None,
) -> dict[int, PerceptionSnapshot]:
    """Stage 1: Capture frozen scalar sensory snapshots at tick-start positions."""
    perceptions: dict[int, PerceptionSnapshot] = {}
    sqrt = math.sqrt
    food_buckets_fn = env.food_index.iter_buckets
    org_buckets_fn = org_index.iter_buckets
    eff_illum = env.effective_illumination
    morph_on = morphology_cfg is not None and morphology_cfg.enabled
    comm_on = env.comm_cfg.enabled

    for org in organisms:
        if not org.alive:
            continue
        phen = org.phenotype
        org_genome = org.genome
        ox = org.x
        oy = org.y
        vr = (
            compute_effective_vision(phen.vision_radius, org_genome.morphology, eff_illum, morphology_cfg)
            if morph_on
            else phen.vision_radius
        )
        vr_sq = vr * vr
        o_fp = org_genome.food_preference
        o_lin = org.lineage_id
        o_meat_eff = phen.meat_efficiency
        o_plant_eff = phen.plant_efficiency
        can_hunt = o_meat_eff >= 0.25

        nearest_threat: Organism | None = None
        nearest_threat_sq = float("inf")
        nearest_prey: Organism | None = None
        nearest_prey_sq = float("inf")
        nearest_mate: Organism | None = None
        nearest_mate_sq = float("inf")

        herb_cx = 0.0
        herb_cy = 0.0
        herb_cnt = 0
        rep_x = 0.0
        rep_y = 0.0
        terr_r_sq = (vr * 0.45) ** 2
        nearby_cnt = 0

        for bucket in org_buckets_fn(ox, oy, vr):
            for other in bucket:
                if other is org or not other.alive:
                    continue
                dx = other.x - ox
                dy = other.y - oy
                d_sq = dx * dx + dy * dy
                if d_sq > vr_sq:
                    continue
                nearby_cnt += 1
                if _is_predator_threat(org, other) and d_sq < nearest_threat_sq:
                    nearest_threat_sq = d_sq
                    nearest_threat = other
                if can_hunt and _is_valid_prey(org, other) and d_sq < nearest_prey_sq:
                    nearest_prey_sq = d_sq
                    nearest_prey = other
                if abs(other.genome.food_preference - o_fp) <= 0.45 and d_sq < nearest_mate_sq:
                    nearest_mate_sq = d_sq
                    nearest_mate = other
                if other.phenotype.role == "herbivore":
                    herb_cx += other.x
                    herb_cy += other.y
                    herb_cnt += 1
                if other.lineage_id != o_lin and d_sq < terr_r_sq:
                    dist = sqrt(d_sq) + 1e-6
                    rep_x += (ox - other.x) / dist
                    rep_y += (oy - other.y) / dist

        best_food: FoodItem | None = None
        best_food_sq = float("inf")
        best_food_score = -1.0
        for bucket in food_buckets_fn(ox, oy, vr):
            for food in bucket:
                fe = food.energy
                if fe <= 0.1:
                    continue
                dx = food.x - ox
                dy = food.y - oy
                d_sq = dx * dx + dy * dy
                if d_sq > vr_sq:
                    continue
                eff = o_plant_eff if food.kind == "plant" else o_meat_eff
                if eff <= 0.08:
                    continue
                score = (fe * eff) / (sqrt(d_sq) + 12.0)
                if score > best_food_score:
                    best_food_score = score
                    best_food = food
                    best_food_sq = d_sq

        haz_x, haz_y = _hazard_avoidance_vector(org, env)
        has_hazard = (haz_x * haz_x + haz_y * haz_y) > 0.01

        sig_int = 0.0
        sig_dx = 0.0
        sig_dy = 0.0
        sig_hits = 0
        if comm_on and org.policy_override != "canonical_rule_based":
            sig_int, sig_dx, sig_dy, sig_hits = env.comm.observe_for_organism(
                org.id, ox, oy, org.genome.communication
            )
            org.last_signal_received = sig_int
            org.last_signal_dir_x = sig_dx
            org.last_signal_dir_y = sig_dy
            org.signals_received_count += sig_hits
        else:
            org.last_signal_received = 0.0
            org.last_signal_dir_x = 0.0
            org.last_signal_dir_y = 0.0

        perceptions[org.id] = PerceptionSnapshot(
            food_x=best_food.x if best_food is not None else None,
            food_y=best_food.y if best_food is not None else None,
            food_dist_sq=best_food_sq,
            threat_x=nearest_threat.x if nearest_threat is not None else None,
            threat_y=nearest_threat.y if nearest_threat is not None else None,
            threat_dist_sq=nearest_threat_sq,
            prey_x=nearest_prey.x if nearest_prey is not None else None,
            prey_y=nearest_prey.y if nearest_prey is not None else None,
            prey_dist_sq=nearest_prey_sq,
            mate_x=nearest_mate.x if nearest_mate is not None else None,
            mate_y=nearest_mate.y if nearest_mate is not None else None,
            mate_dist_sq=nearest_mate_sq,
            herbivore_centroid_x=(herb_cx / herb_cnt) if herb_cnt > 0 else None,
            herbivore_centroid_y=(herb_cy / herb_cnt) if herb_cnt > 0 else None,
            territorial_repulsion_x=rep_x,
            territorial_repulsion_y=rep_y,
            haz_x=haz_x,
            haz_y=haz_y,
            has_hazard=has_hazard,
            nearby_org_count=nearby_cnt,
            signal_intensity=sig_int,
            signal_dir_x=sig_dx,
            signal_dir_y=sig_dy,
            signal_hits=sig_hits,
        )

    return perceptions


def _apply_steering_and_move(
    org: Organism,
    desired_vx: float,
    desired_vy: float,
    env: Environment,
    config: SimulationConfig,
) -> None:
    """Apply smooth acceleration, drag, speed clamping, and passable terrain movement."""
    phen = org.phenotype
    accel = min(config.behavior.max_acceleration, phen.acceleration)
    dvx = desired_vx - org.vx
    dvy = desired_vy - org.vy
    dv_len = math.hypot(dvx, dvy)
    if dv_len > accel and dv_len > 1e-9:
        scale = accel / dv_len
        dvx *= scale
        dvy *= scale

    org.vx = (org.vx + dvx) * config.behavior.drag
    org.vy = (org.vy + dvy) * config.behavior.drag

    spd = math.hypot(org.vx, org.vy)
    if spd > phen.max_speed and spd > 1e-9:
        scale = phen.max_speed / spd
        org.vx *= scale
        org.vy *= scale

    dt = config.fixed_dt
    old_x, old_y = org.x, org.y
    nx = org.x + org.vx * dt
    ny = org.y + org.vy * dt
    w = config.world.width
    h = config.world.height

    if nx < 3.0:
        nx = 3.0
        org.vx = abs(org.vx) * 0.7
    elif nx > w - 3.0:
        nx = w - 3.0
        org.vx = -abs(org.vx) * 0.7

    if ny < 3.0:
        ny = 3.0
        org.vy = abs(org.vy) * 0.7
    elif ny > h - 3.0:
        ny = h - 3.0
        org.vy = -abs(org.vy) * 0.7

    if env.is_passable(nx, ny):
        org.x = nx
        org.y = ny
    else:
        if env.is_passable(nx, org.y):
            org.x = nx
            org.vy = -org.vy * 0.6
        elif env.is_passable(org.x, ny):
            org.y = ny
            org.vx = -org.vx * 0.6
        else:
            org.vx = -org.vx * 0.7
            org.vy = -org.vy * 0.7
            org.explore_angle += math.pi * 0.75

    org.distance_traveled += math.hypot(org.x - old_x, org.y - old_y)
    org.record_trail_point(config.analytics.trail_length)


def _build_neural_inputs(
    org: Organism,
    env: Environment,
    p: PerceptionSnapshot,
    config: SimulationConfig,
) -> np.ndarray:
    """Build 18 standard or 24 extended strictly local sensory inputs in [-1, 1] or [0, 1]."""
    phen = org.phenotype
    base_vr = phen.vision_radius
    vr = max(
        1.0,
        compute_effective_vision(
            base_vr, org.genome.morphology, env.effective_illumination, config.morphology
        )
        if config.morphology.enabled
        else base_vr,
    )
    n_in, _, _ = effective_neural_dims(config.neural, config.communication)
    core_in = config.neural.input_size
    inp = np.zeros(n_in, dtype=np.float64)

    inp[0] = org.energy / max(1.0, phen.max_energy)
    inp[1] = org.health / max(1.0, phen.max_health)
    inp[2] = min(1.0, org.age / max(1.0, float(phen.max_age)))

    if p.food_x is not None and p.food_y is not None:
        d = math.sqrt(p.food_dist_sq) + 1e-6
        inp[3] = (p.food_x - org.x) / d
        inp[4] = (p.food_y - org.y) / d
        inp[5] = max(0.0, 1.0 - d / vr)

    if p.threat_x is not None and p.threat_y is not None:
        d = math.sqrt(p.threat_dist_sq) + 1e-6
        inp[6] = (p.threat_x - org.x) / d
        inp[7] = (p.threat_y - org.y) / d
        inp[8] = max(0.0, 1.0 - d / vr)

    if p.prey_x is not None and p.prey_y is not None:
        d = math.sqrt(p.prey_dist_sq) + 1e-6
        inp[9] = (p.prey_x - org.x) / d
        inp[10] = (p.prey_y - org.y) / d
        inp[11] = max(0.0, 1.0 - d / vr)

    if p.mate_x is not None and p.mate_y is not None:
        d = math.sqrt(p.mate_dist_sq) + 1e-6
        inp[12] = (p.mate_x - org.x) / d
        inp[13] = (p.mate_y - org.y) / d

    inp[14] = 1.0 if p.has_hazard else 0.0
    local_temp = env.temperature_at(org.x, org.y)
    t_norm = (local_temp - phen.thermal_optimum) / 25.0
    inp[15] = -1.0 if t_norm < -1.0 else (1.0 if t_norm > 1.0 else t_norm)
    inp[16] = org.genome.food_preference
    inp[17] = org.prev_move_intensity

    if core_in >= 24:
        if p.has_hazard:
            hnorm = math.hypot(p.haz_x, p.haz_y) + 1e-6
            inp[18] = p.haz_x / hnorm
            inp[19] = p.haz_y / hnorm
        if org.memory_food_x is not None and org.memory_food_y is not None and org.memory_food_strength > 0.0:
            mx = org.memory_food_x - org.x
            my = org.memory_food_y - org.y
            md = math.hypot(mx, my) + 1e-6
            inp[20] = (mx / md) * org.memory_food_strength
            inp[21] = (my / md) * org.memory_food_strength
        inp[22] = min(1.0, p.nearby_org_count / 12.0)
        repro_ok = (
            org.age >= config.evolution.maturity_age
            and org.reproduction_cooldown <= 0
            and org.energy >= phen.reproduction_energy_threshold
        )
        inp[23] = 1.0 if repro_ok else 0.0

    if config.communication.enabled:
        inp[core_in] = p.signal_intensity
        inp[core_in + 1] = p.signal_dir_x
        inp[core_in + 2] = p.signal_dir_y

    return inp


def compute_intentions(
    organisms: list[Organism],
    perceptions: dict[int, PerceptionSnapshot],
    env: Environment,
    config: SimulationConfig,
    rng: np.random.Generator,
    *,
    evaluator: object | None = None,
    lazy_telemetry: bool = False,
) -> tuple[dict[int, tuple[float, float]], dict[int, float], dict[int, bool]]:
    """Stage 2: Compute movement/action intentions strictly from frozen tick-start perceptions.

    Strictly forbids silent fallback to rule-based behavior when `brain_mode == 'neural'`.
    Returns (desired_velocities_by_id, neural_reproduce_willingness, attack_intent_by_id).
    """
    desired_velocities: dict[int, tuple[float, float]] = {}
    neural_repro_intent: dict[int, float] = {}
    attack_intent: dict[int, bool] = {}
    is_neural = config.behavior.brain_mode == "neural"

    if is_neural and evaluator is not None:
        neural_orgs: list[Organism] = []
        neural_inputs: list[np.ndarray] = []
        rule_orgs: list[Organism] = []
        for org in organisms:
            if not org.alive:
                continue
            p = perceptions[org.id]
            if config.behavior.enable_food_memory:
                if p.food_x is not None and p.food_y is not None:
                    org.memory_food_x = p.food_x
                    org.memory_food_y = p.food_y
                    org.memory_food_strength = 1.0
                elif org.memory_food_strength > 0.0:
                    mem_decay = (0.026 - 0.020 * org.genome.memory_retention) * config.fixed_dt
                    org.memory_food_strength = max(0.0, org.memory_food_strength - mem_decay)
                    if org.memory_food_strength <= 0.02:
                        org.memory_food_x = None
                        org.memory_food_y = None
                        org.memory_food_strength = 0.0
            if org.policy_override != "canonical_rule_based":
                if org.brain is None:
                    raise RuntimeError(
                        f"Organism {org.id} has no NeuralBrain while brain_mode='neural'"
                    )
                neural_orgs.append(org)
                neural_inputs.append(_build_neural_inputs(org, env, p, config))
            else:
                rule_orgs.append(org)

        if neural_orgs:
            in_mat = np.asarray(neural_inputs, dtype=np.float64)
            out_mat, _, _ = evaluator.evaluate_batch(  # type: ignore[attr-defined]
                neural_orgs, in_mat, config, lazy_telemetry=lazy_telemetry
            )
            for idx, org in enumerate(neural_orgs):
                p = perceptions[org.id]
                phen = org.phenotype
                out_row = out_mat[idx]
                move_x, move_y, move_int, atk_tend, rest_tend, repro_tend = out_row[:6]
                org._pending_signal_emit = float(out_row[6]) if (config.communication.enabled and out_row.shape[0] > 6) else 0.0
                org.prev_move_intensity = float(move_int)
                neural_repro_intent[org.id] = float(repro_tend)
                attack_intent[org.id] = bool(atk_tend > 0.48)
                if rest_tend > 0.76:
                    org.behavior_state = "rest"
                    desired_vx, desired_vy = 0.0, 0.0
                else:
                    if config.neural.motor_mode == "heading_turn":
                        org.explore_angle = (org.explore_angle + float(move_x) * (math.pi * 0.45)) % (2.0 * math.pi)
                        thrust = max(0.0, min(1.0, (float(move_y) + 1.0) * 0.5 * float(move_int)))
                        speed = phen.max_speed * thrust
                        desired_vx = math.cos(org.explore_angle) * speed
                        desired_vy = math.sin(org.explore_angle) * speed
                    else:
                        norm = math.hypot(move_x, move_y)
                        if norm > 1e-6:
                            speed = phen.max_speed * float(move_int)
                            desired_vx = (move_x / norm) * speed
                            desired_vy = (move_y / norm) * speed
                        else:
                            desired_vx, desired_vy = 0.0, 0.0
                    org.behavior_state = (
                        "hunt" if (atk_tend > 0.48 and p.prey_x is not None) else "explore"
                    )
                desired_velocities[org.id] = (desired_vx, desired_vy)
        if not rule_orgs:
            return desired_velocities, neural_repro_intent, attack_intent
        # Evaluate remaining rule-based / canonical opponent organisms cleanly without repeating food memory update
        organisms = rule_orgs
        # Food memory already updated above for `rule_orgs`; compute rule logic directly below
        _skip_mem_update = True
    else:
        _skip_mem_update = False

    for org in organisms:
        if not org.alive:
            continue
        p = perceptions[org.id]
        phen = org.phenotype

        if config.behavior.enable_food_memory and not _skip_mem_update:
            if p.food_x is not None and p.food_y is not None:
                org.memory_food_x = p.food_x
                org.memory_food_y = p.food_y
                org.memory_food_strength = 1.0
            elif org.memory_food_strength > 0.0:
                mem_decay = (0.026 - 0.020 * org.genome.memory_retention) * config.fixed_dt
                org.memory_food_strength = max(0.0, org.memory_food_strength - mem_decay)
                if org.memory_food_strength <= 0.02:
                    org.memory_food_x = None
                    org.memory_food_y = None
                    org.memory_food_strength = 0.0

        if is_neural and org.policy_override != "canonical_rule_based":
            if org.brain is None:
                raise RuntimeError(
                    f"Organism {org.id} has no NeuralBrain while brain_mode='neural'"
                )
            inputs = _build_neural_inputs(org, env, p, config)
            outputs, hidden, mem = org.brain.forward_with_state(
                inputs, memory_retention=org.genome.memory_retention
            )
            org.last_neural_inputs = inputs.round(4).tolist()
            org.last_neural_hidden = hidden.round(4).tolist()
            org.last_neural_outputs = outputs.round(4).tolist()
            org.last_internal_memory = mem.round(4).tolist() if mem.shape[0] > 0 else []

            move_x, move_y, move_int, atk_tend, rest_tend, repro_tend = outputs[:6]
            org._pending_signal_emit = float(outputs[6]) if (config.communication.enabled and outputs.shape[0] > 6) else 0.0
            org.prev_move_intensity = float(move_int)
            neural_repro_intent[org.id] = float(repro_tend)
            attack_intent[org.id] = bool(atk_tend > 0.48)

            if rest_tend > 0.76:
                org.behavior_state = "rest"
                desired_vx, desired_vy = 0.0, 0.0
            else:
                # Neural decisions drive steering purely without scripted hazard overrides
                if config.neural.motor_mode == "heading_turn":
                    org.explore_angle = (org.explore_angle + float(move_x) * (math.pi * 0.45)) % (2.0 * math.pi)
                    thrust = max(0.0, min(1.0, (float(move_y) + 1.0) * 0.5 * float(move_int)))
                    speed = phen.max_speed * thrust
                    desired_vx = math.cos(org.explore_angle) * speed
                    desired_vy = math.sin(org.explore_angle) * speed
                else:
                    norm = math.hypot(move_x, move_y)
                    if norm > 1e-6:
                        speed = phen.max_speed * float(move_int)
                        desired_vx = (move_x / norm) * speed
                        desired_vy = (move_y / norm) * speed
                    else:
                        desired_vx, desired_vy = 0.0, 0.0
                org.behavior_state = (
                    "hunt" if (atk_tend > 0.48 and p.prey_x is not None) else "explore"
                )

            desired_velocities[org.id] = (desired_vx, desired_vy)
            continue

        # --- Rule-based behavior ---
        org._pending_signal_emit = 0.0
        energy_frac = org.energy / max(1.0, phen.max_energy)
        desired_vx = 0.0
        desired_vy = 0.0
        attack_intent[org.id] = False

        if p.threat_x is not None and p.threat_y is not None:
            dx = org.x - p.threat_x
            dy = org.y - p.threat_y
            dist = math.hypot(dx, dy) + 1e-6
            desired_vx = (dx / dist) * phen.max_speed
            desired_vy = (dy / dist) * phen.max_speed
            org.behavior_state = "escape"

        elif p.has_hazard:
            norm = math.hypot(p.haz_x, p.haz_y) + 1e-6
            desired_vx = (p.haz_x / norm) * phen.max_speed * 0.85
            desired_vy = (p.haz_y / norm) * phen.max_speed * 0.85
            org.explore_angle = math.atan2(desired_vy, desired_vx)
            org.behavior_state = "avoid_hazard"

        elif (
            p.prey_x is not None
            and p.prey_y is not None
            and (
                phen.role == "carnivore"
                or (
                    phen.role == "omnivore"
                    and (energy_frac < 0.72 or org.genome.aggression > 0.55)
                )
            )
            and (
                p.food_x is None
                or phen.role == "carnivore"
                or p.prey_dist_sq < p.food_dist_sq * 1.3
            )
        ):
            dx = p.prey_x - org.x
            dy = p.prey_y - org.y
            dist = math.hypot(dx, dy) + 1e-6
            chase_speed = phen.max_speed * (0.88 + 0.12 * org.genome.aggression)
            desired_vx = (dx / dist) * chase_speed
            desired_vy = (dy / dist) * chase_speed
            org.behavior_state = "hunt"
            attack_intent[org.id] = True

        elif p.food_x is not None and p.food_y is not None and energy_frac < 0.94:
            dx = p.food_x - org.x
            dy = p.food_y - org.y
            dist = math.hypot(dx, dy) + 1e-6
            desired_vx = (dx / dist) * phen.max_speed * 0.92
            desired_vy = (dy / dist) * phen.max_speed * 0.92
            org.behavior_state = "seek_food"

        elif (
            config.behavior.enable_food_memory
            and org.memory_food_x is not None
            and org.memory_food_y is not None
            and energy_frac < 0.70
        ):
            dx = org.memory_food_x - org.x
            dy = org.memory_food_y - org.y
            dist = math.hypot(dx, dy) + 1e-6
            if dist < 14.0:
                org.memory_food_x = None
                org.memory_food_y = None
                org.memory_food_strength = 0.0
            else:
                desired_vx = (dx / dist) * phen.max_speed * 0.75
                desired_vy = (dy / dist) * phen.max_speed * 0.75
                org.behavior_state = "seek_memory"

        elif (energy_frac < 0.22 and rng.random() < 0.4) or (
            energy_frac > 0.88 and org.reproduction_cooldown > 0
        ):
            desired_vx = 0.0
            desired_vy = 0.0
            org.behavior_state = "rest"

        else:
            turn_jitter = (
                0.10
                + 0.28 * (1.0 - org.genome.foraging_persistence)
                + 0.20 * org.genome.exploration_tendency
            )
            org.explore_angle += float(rng.normal(0.0, turn_jitter))
            cruise = phen.max_speed * (0.45 + 0.45 * org.genome.exploration_tendency)
            desired_vx = math.cos(org.explore_angle) * cruise
            desired_vy = math.sin(org.explore_angle) * cruise
            org.behavior_state = "explore"

            if (
                config.behavior.enable_grouping
                and phen.role == "herbivore"
                and p.herbivore_centroid_x is not None
                and p.herbivore_centroid_y is not None
            ):
                gx = p.herbivore_centroid_x - org.x
                gy = p.herbivore_centroid_y - org.y
                gd = math.hypot(gx, gy) + 1e-6
                cohesion_w = 0.12 + 0.28 * org.genome.social_affinity
                desired_vx += (gx / gd) * phen.max_speed * cohesion_w
                desired_vy += (gy / gd) * phen.max_speed * cohesion_w

            if config.behavior.enable_territoriality and org.genome.aggression > 0.55:
                desired_vx += p.territorial_repulsion_x * phen.max_speed * 0.3
                desired_vy += p.territorial_repulsion_y * phen.max_speed * 0.3

        desired_velocities[org.id] = (desired_vx, desired_vy)

    return desired_velocities, neural_repro_intent, attack_intent


def apply_movements(
    organisms: list[Organism],
    desired_velocities: dict[int, tuple[float, float]],
    env: Environment,
    config: SimulationConfig,
) -> None:
    """Stage 3: Apply movement physics to all organisms from Stage 2 intentions."""
    for org in organisms:
        if not org.alive:
            continue
        dvx, dvy = desired_velocities.get(org.id, (0.0, 0.0))
        _apply_steering_and_move(org, dvx, dvy, env, config)


def compute_intentions_and_move(
    organisms: list[Organism],
    perceptions: dict[int, PerceptionSnapshot],
    env: Environment,
    config: SimulationConfig,
    rng: np.random.Generator,
    *,
    evaluator: object | None = None,
    lazy_telemetry: bool = False,
) -> tuple[dict[int, float], dict[int, bool]]:
    """Run Stage 2 (intentions) strictly before Stage 3 (movements)."""
    desired, neural_repro, attack_intent = compute_intentions(
        organisms,
        perceptions,
        env,
        config,
        rng,
        evaluator=evaluator,
        lazy_telemetry=lazy_telemetry,
    )
    apply_movements(organisms, desired, env, config)
    return neural_repro, attack_intent


def resolve_interactions(
    organisms: list[Organism],
    org_index: SpatialHash[Organism],
    env: Environment,
    config: SimulationConfig,
    attack_intent: dict[int, bool],
    tick: int,
    rng: np.random.Generator,
) -> tuple[list[Organism], dict[str, float]]:
    """Stage 5: Resolve feeding & combat using post-movement spatial indexes in shuffled order."""
    killed: list[Organism] = []
    feeding_gained = 0.0
    feeding_conversion_loss = 0.0
    predation_gained = 0.0
    combat_energy_spent = 0.0
    predation_unrecovered_loss = 0.0
    carrion_dropped = 0.0

    food_buckets_fn = env.food_index.iter_buckets
    org_buckets_fn = org_index.iter_buckets
    sqrt = math.sqrt
    order = rng.permutation(len(organisms))
    for idx in order:
        org = organisms[int(idx)]
        if not org.alive:
            continue

        ox = org.x
        oy = org.y
        phen = org.phenotype
        o_plant = phen.plant_efficiency
        o_meat = phen.meat_efficiency

        # 1. Feeding using current post-movement coordinates
        contact_food_r = phen.body_radius + 7.5
        c_food_sq = contact_food_r * contact_food_r
        best_food: FoodItem | None = None
        best_util = 0.0
        for fbucket in food_buckets_fn(ox, oy, contact_food_r):
            for food in fbucket:
                fe = food.energy
                if fe <= 0.1:
                    continue
                dx = food.x - ox
                dy = food.y - oy
                d_sq = dx * dx + dy * dy
                if d_sq > c_food_sq:
                    continue
                eff = o_plant if food.kind == "plant" else o_meat
                if eff <= 0.08:
                    continue
                util = (fe * eff) / (sqrt(d_sq) + 12.0)
                if util > best_util:
                    best_util = util
                    best_food = food

        if best_food is not None:
            eff = o_plant if best_food.kind == "plant" else o_meat
            needed = max(0.0, phen.max_energy - org.energy)
            if needed > 0.5:
                raw_take = min(best_food.energy, needed / max(0.05, eff))
                gained = raw_take * eff
                org.energy = min(phen.max_energy, org.energy + gained)
                org.energy_gained_total += gained
                best_food.energy -= raw_take
                org.food_eaten += 1
                org.behavior_state = "consume"
                feeding_gained += gained
                feeding_conversion_loss += raw_take - gained

        # 2. Combat / predation using current post-movement spatial index
        if attack_intent.get(org.id, False) and o_meat >= 0.25:
            max_contact = phen.body_radius + 20.5
            max_c_sq = max_contact * max_contact
            best_target: Organism | None = None
            best_dist_sq = float("inf")
            for obucket in org_buckets_fn(ox, oy, max_contact):
                for cand in obucket:
                    if cand is org or not cand.alive:
                        continue
                    dx = cand.x - ox
                    dy = cand.y - oy
                    d_sq = dx * dx + dy * dy
                    if d_sq > max_c_sq or not _is_valid_prey(org, cand):
                        continue
                    contact_r = phen.body_radius + cand.phenotype.body_radius + 4.5
                    if d_sq <= contact_r * contact_r and d_sq < best_dist_sq:
                        best_dist_sq = d_sq
                        best_target = cand

            if best_target is not None:
                raw_dmg = org.phenotype.bite_damage
                effective_dmg = raw_dmg * (1.0 - best_target.phenotype.armor_reduction)
                best_target.health -= effective_dmg
                bite_cost = min(org.energy, 0.5)
                org.energy = max(0.0, org.energy - bite_cost)
                org.energy_spent_total += bite_cost
                combat_energy_spent += bite_cost

                if best_target.health <= 0.0:
                    best_target.alive = False
                    best_target.cause_of_death = "predation"
                    best_target.death_tick = tick
                    org.kills += 1
                    killed.append(best_target)

                    # Conserved energy transfer bounded by prey's total biomass + stored energy
                    total_prey_pool = (
                        best_target.biomass_energy + max(0.0, best_target.energy)
                    )
                    max_extractable = (
                        total_prey_pool
                        * org.phenotype.meat_efficiency
                        * config.world.carnivore_predation_efficiency
                    )
                    needed = max(0.0, org.phenotype.max_energy - org.energy)
                    absorbed = min(needed, max_extractable)
                    org.energy += absorbed
                    org.energy_gained_total += absorbed
                    predation_gained += absorbed

                    leftover_pool = max(0.0, total_prey_pool - absorbed)
                    carrion_added = 0.0
                    if leftover_pool > 6.0:
                        carrion_added = env.add_carrion(
                            best_target.x, best_target.y, leftover_pool * 0.65
                        )
                        carrion_dropped += carrion_added
                    predation_unrecovered_loss += total_prey_pool - absorbed - carrion_added

    return killed, {
        "feeding_gained": feeding_gained,
        "feeding_conversion_loss": feeding_conversion_loss,
        "predation_gained": predation_gained,
        "combat_energy_spent": combat_energy_spent,
        "predation_unrecovered_loss": predation_unrecovered_loss,
        "carrion_dropped": carrion_dropped,
    }
