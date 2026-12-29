"""Complete versioned persistence (V2.1) with genuine V1 migration and strict transactional validation."""

from __future__ import annotations

from collections import deque
import json
import math
from typing import Any
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from ..engine.communication import CommunicationField
from ..engine.config import (
    CommunicationConfig,
    MorphologyConfig,
    NeuralConfig,
    SUPPORTED_NEURAL_INPUTS,
    SUPPORTED_NEURAL_OUTPUTS,
    SimulationConfig,
    StellarCycleConfig,
    effective_neural_dims,
)
from ..engine.environment import FoodItem
from ..engine.genetics import Genome, neural_weight_count
from ..engine.kernel import ComputeConfig
from ..engine.lost_ages import WorldHistoryArchive, capture_organism_specimen
from ..engine.organism import Organism
from ..engine.simulation import SimulationEngine
from ..engine.stellar_cycles import StellarCycleController
from ..engine.world import LineageRecord

SAVE_SCHEMA_VERSION = "4.6.0"
_SUPPORTED_LEGACY_VERSIONS: frozenset[tuple[int, int]] = frozenset(
    {(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5)}
)


def _parse_schema_version(raw_version: str) -> tuple[int, int, int]:
    parts = raw_version.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise SaveValidationError(
            f"Malformed save schema_version '{raw_version}'; expected 'MAJOR.MINOR.PATCH'"
        )
    return int(parts[0]), int(parts[1]), int(parts[2])

# Exact input-index mapping from V1 (14 inputs) to V2 (18 inputs)
_V1_TO_V2_INPUT_MAP: tuple[tuple[int, int], ...] = (
    (0, 0),   # energy_norm
    (1, 1),   # health_norm
    (2, 2),   # age_norm
    (3, 3),   # food_dir_x
    (4, 4),   # food_dir_y
    (5, 5),   # food_prox
    (6, 6),   # threat_dir_x
    (7, 7),   # threat_dir_y
    (8, 8),   # threat_prox
    (9, 9),   # other_dir_x -> prey_dir_x
    (10, 10), # other_dir_y -> prey_dir_y
    (11, 11), # other_prox -> prey_prox
    (12, 15), # thermal_stress
    (13, 17), # prev_move_intensity
)


class SaveValidationError(ValueError):
    """Raised when an imported simulation file is malformed, corrupt, or incompatible."""


class AppearanceMetadata(BaseModel, extra="forbid", strict=True):
    """Optional viewer extension. Excluded from the canonical scientific state."""

    version: int = Field(ge=1, le=1)
    cosmetic_seed: int = Field(ge=0, le=2_147_483_647)


class SaveFileEnvelope(BaseModel):
    """Top-level schema validation for EvoWorld V1 and V2 save files."""

    schema_version: str
    appearance: AppearanceMetadata | None = None
    tick: int = Field(ge=0)
    next_org_id: int = Field(ge=1)
    total_births: int = Field(ge=0)
    total_deaths: int = Field(ge=0)
    total_mutations: int = Field(ge=0)
    max_generation_seen: int = Field(default=1, ge=1)
    extinction_recorded: bool = False
    sandbox_modified: bool = False
    custom_founders_mode: str | None = None
    death_cause_totals: dict[str, int]
    config: dict[str, Any]
    rng_state: dict[str, Any] | None = None
    rng_streams: dict[str, dict[str, Any]] | None = None
    environment: dict[str, Any]
    organisms: list[dict[str, Any]]
    dead_records: list[dict[str, Any]] = Field(default_factory=list)
    lineages: list[dict[str, Any]]
    event_log: list[dict[str, Any]] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)
    lineage_history: list[dict[str, Any]] = Field(default_factory=list)
    analytics_state: dict[str, int] = Field(default_factory=dict)
    controller_state: dict[str, Any] = Field(default_factory=dict)
    death_heatmap: list[list[int]] | None = None
    last_energy_ledger: dict[str, float] = Field(default_factory=dict)
    pending_external_energy_added: float = 0.0
    pending_external_energy_removed: float = 0.0
    initialization_manifest: dict[str, Any] | None = None
    generation_archive: list[dict[str, Any]] = Field(default_factory=list)
    archive_sampling_state: dict[str, Any] | None = None
    lost_ages: dict[str, Any] | None = None
    timeline_meta: dict[str, Any] | None = None
    execution_config: dict[str, Any] | None = None


def _require_finite(val: float, label: str) -> float:
    if not math.isfinite(val):
        raise SaveValidationError(f"Non-finite value for '{label}': {val}")
    return val


def _strict_int(val: Any, label: str) -> int:
    if isinstance(val, bool):
        raise SaveValidationError(f"Expected integer for '{label}', got bool")
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    raise SaveValidationError(f"Expected integer for '{label}', got {type(val).__name__}")


def _strict_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SaveValidationError(f"Expected numeric value for '{label}', got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise SaveValidationError(f"Non-finite value for '{label}': {val}")
    return f


_VALID_BEHAVIOR_STATES: frozenset[str] = frozenset(
    {
        "explore",
        "seek_food",
        "seek_memory",
        "consume",
        "escape",
        "hunt",
        "rest",
        "reproduce",
        "avoid_hazard",
    }
)

_LEGACY_31_ARCHIVE_BRAIN_KEYS: frozenset[str] = frozenset(
    {
        "brain_mode",
        "input_size",
        "hidden_size",
        "output_size",
        "architecture",
        "sensory_mode",
        "motor_mode",
        "memory_size",
        "connection_evolution",
        "init_mode",
    }
)

_REQUIRED_ARCHIVE_BRAIN_KEYS: frozenset[str] = _LEGACY_31_ARCHIVE_BRAIN_KEYS | frozenset(
    {
        "neural_metabolic_cost",
        "initial_connection_density",
        "weight_init_std",
    }
)

_ALLOWED_TIMELINE_META_KEYS: frozenset[str] = frozenset(
    {
        "save_kind",
        "includes_full_branch_history",
        "active_branch_id",
        "parent_branch_id",
        "fork_tick",
        "journal_length",
    }
)


def _migrate_v1_neural_weights(
    old_weights: list[float],
    old_in: int,
    old_h: int,
    old_out: int,
) -> np.ndarray:
    """Remap legacy V1 (14-H-6) neural weights into V2 (18-H-6) preserving legacy pathways."""
    expected_old = old_in * old_h + old_h + old_h * old_out + old_out
    if len(old_weights) != expected_old:
        raise SaveValidationError(
            f"Legacy V1 neural_weights length {len(old_weights)} does not match ({old_in}-{old_h}-{old_out})={expected_old}"
        )
    arr = np.array(old_weights, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise SaveValidationError("Non-finite weights in legacy V1 neural_weights")

    p1 = old_in * old_h
    p2 = p1 + old_h
    p3 = p2 + old_h * old_out
    w1_old = arr[:p1].reshape(old_in, old_h)
    b1_old = arr[p1:p2]
    w2_old = arr[p2:p3].reshape(old_h, old_out)
    b2_old = arr[p3:]

    w1_new = np.zeros((SUPPORTED_NEURAL_INPUTS, old_h), dtype=np.float64)
    for src_idx, dst_idx in _V1_TO_V2_INPUT_MAP:
        if src_idx < old_in and dst_idx < SUPPORTED_NEURAL_INPUTS:
            w1_new[dst_idx, :] = w1_old[src_idx, :]

    w2_new = np.zeros((old_h, SUPPORTED_NEURAL_OUTPUTS), dtype=np.float64)
    cols = min(old_out, SUPPORTED_NEURAL_OUTPUTS)
    w2_new[:, :cols] = w2_old[:, :cols]

    b2_new = np.zeros(SUPPORTED_NEURAL_OUTPUTS, dtype=np.float64)
    b2_new[:cols] = b2_old[:cols]

    return np.concatenate([w1_new.ravel(), b1_old, w2_new.ravel(), b2_new]).astype(np.float64)


def _migrate_v1_config(raw_cfg: dict[str, Any]) -> tuple[dict[str, Any], list[str], tuple[int, int, int]]:
    """Migrate a genuine V1 SimulationConfig dictionary to V2 format with explicit warnings."""
    cfg = json.loads(json.dumps(raw_cfg))
    warnings: list[str] = [
        "Migrated V1 save format: deterministic continuation with V1 cannot be guaranteed due to engine & RNG stream upgrades."
    ]
    neural_raw = cfg.get("neural", {})
    old_in = int(neural_raw.get("input_size", 14))
    old_h = int(neural_raw.get("hidden_size", 10))
    old_out = int(neural_raw.get("output_size", 6))

    if old_in != SUPPORTED_NEURAL_INPUTS or old_out != SUPPORTED_NEURAL_OUTPUTS:
        warnings.append(
            f"Migrated legacy neural IO dimensions ({old_in}->{old_h}->{old_out}) to V2 ({SUPPORTED_NEURAL_INPUTS}->{old_h}->{SUPPORTED_NEURAL_OUTPUTS}); new sensory weights (mate, hazard, diet_bias) initialized to 0."
        )
        neural_raw["input_size"] = SUPPORTED_NEURAL_INPUTS
        neural_raw["output_size"] = SUPPORTED_NEURAL_OUTPUTS
        cfg["neural"] = neural_raw

    world_raw = cfg.get("world", {})
    max_pop = int(world_raw.get("max_population", 800))
    soft_cap = int(world_raw.get("carrying_capacity_soft", 500))
    if soft_cap > max_pop:
        world_raw["carrying_capacity_soft"] = max_pop
        warnings.append(f"Clamped legacy carrying_capacity_soft ({soft_cap}) to max_population ({max_pop}).")
    cfg["world"] = world_raw

    return cfg, warnings, (old_in, old_h, old_out)


def _serialize_organism(o: Organism) -> dict[str, Any]:
    return {
        "id": o.id,
        "x": o.x,
        "y": o.y,
        "vx": o.vx,
        "vy": o.vy,
        "energy": o.energy,
        "biomass_energy": o.biomass_energy,
        "health": o.health,
        "generation": o.generation,
        "parent_ids": list(o.parent_ids),
        "lineage_id": o.lineage_id,
        "strain_id": o.strain_id,
        "age": o.age,
        "offspring_count": o.offspring_count,
        "alive": o.alive,
        "cause_of_death": o.cause_of_death,
        "death_tick": o.death_tick,
        "behavior_state": o.behavior_state,
        "reproduction_cooldown": o.reproduction_cooldown,
        "infected": o.infected,
        "infection_ticks": o.infection_ticks,
        "kills": o.kills,
        "food_eaten": o.food_eaten,
        "energy_gained_total": o.energy_gained_total,
        "energy_spent_total": o.energy_spent_total,
        "distance_traveled": o.distance_traveled,
        "mutations_from_parent": o.mutations_from_parent,
        "explore_angle": o.explore_angle,
        "prev_move_intensity": o.prev_move_intensity,
        "memory_food_x": o.memory_food_x,
        "memory_food_y": o.memory_food_y,
        "memory_food_strength": o.memory_food_strength,
        "trail": [list(pt) for pt in o.trail],
        "last_neural_inputs": list(o.last_neural_inputs),
        "last_neural_hidden": list(o.last_neural_hidden),
        "last_neural_outputs": list(o.last_neural_outputs),
        "last_internal_memory": list(o.last_internal_memory),
        "signals_emitted_count": int(o.signals_emitted_count),
        "signals_received_count": int(o.signals_received_count),
        "last_signal_emitted": float(o.last_signal_emitted),
        "last_signal_received": float(o.last_signal_received),
        "last_signal_dir_x": float(o.last_signal_dir_x),
        "last_signal_dir_y": float(o.last_signal_dir_y),
        "last_signal_emit_suppressed": bool(o.last_signal_emit_suppressed),
        "comm_energy_spent_total": float(o.comm_energy_spent_total),
        "pending_signal_emit": float(o._pending_signal_emit),
        "brain_prev_hidden": (
            o.brain.prev_hidden.tolist() if o.brain is not None else []
        ),
        "brain_internal_memory": (
            o.brain.internal_memory.tolist() if o.brain is not None else []
        ),
        "genome": o.genome.to_dict(),
    }


def _restore_organism(
    od: dict[str, Any],
    config: SimulationConfig,
    alive_flag: bool,
    world_tick: int = 0,
    is_v1: bool = False,
    is_legacy: bool = False,
    strict_core: bool = True,
    is_current: bool = True,
    is_exact_current: bool = True,
    supports_morphology: bool = True,
    supports_communication: bool = True,
    v1_neural_dims: tuple[int, int, int] = (14, 10, 6),
    norm_counts: dict[str, int] | None = None,
) -> Organism:
    org_id = _strict_int(od["id"], "org.id")
    if org_id < 1:
        raise SaveValidationError(f"Organism id must be >= 1, got {org_id}")
    x = _strict_float(od["x"], f"org[{org_id}].x")
    y = _strict_float(od["y"], f"org[{org_id}].y")
    vx = _strict_float(od.get("vx", 0.0), f"org[{org_id}].vx")
    vy = _strict_float(od.get("vy", 0.0), f"org[{org_id}].vy")
    if abs(vx) > 1e4 or abs(vy) > 1e4:
        raise SaveValidationError(f"Organism {org_id} velocity ({vx}, {vy}) exceeds sane bound")
    energy = _strict_float(od["energy"], f"org[{org_id}].energy")
    health = _strict_float(od["health"], f"org[{org_id}].health")
    generation = _strict_int(od["generation"], f"org[{org_id}].generation")
    lineage_id = _strict_int(od["lineage_id"], f"org[{org_id}].lineage_id")
    age = _strict_int(od["age"], f"org[{org_id}].age")
    offspring_count = _strict_int(od.get("offspring_count", 0), f"org[{org_id}].offspring_count")
    repro_cd = _strict_int(od.get("reproduction_cooldown", 0), f"org[{org_id}].reproduction_cooldown")
    mutations_from_parent = _strict_int(
        od.get("mutations_from_parent", 0), f"org[{org_id}].mutations_from_parent"
    )

    if not (0.0 <= x <= config.world.width and 0.0 <= y <= config.world.height):
        raise SaveValidationError(
            f"Organism {org_id} coordinates ({x}, {y}) outside world bounds "
            f"({config.world.width}x{config.world.height})"
        )
    if (
        energy < 0.0
        or age < 0
        or generation < 1
        or lineage_id < 1
        or offspring_count < 0
        or repro_cd < 0
        or mutations_from_parent < 0
    ):
        raise SaveValidationError(f"Invalid vital counters for organism {org_id}")
    if alive_flag and health <= 0.0:
        raise SaveValidationError(f"Living organism {org_id} has non-positive health {health}")

    if "alive" in od:
        if not isinstance(od["alive"], bool) or od["alive"] is not alive_flag:
            raise SaveValidationError(
                f"Organism {org_id} alive flag ({od['alive']}) contradicts container ({alive_flag})"
            )

    raw_cod = od.get("cause_of_death")
    raw_dtick = od.get("death_tick")
    if alive_flag:
        if raw_cod is not None or raw_dtick is not None:
            raise SaveValidationError(
                f"Living organism {org_id} cannot have cause_of_death or death_tick"
            )
    else:
        if raw_cod is not None and (not isinstance(raw_cod, str) or not raw_cod.strip()):
            raise SaveValidationError(f"Deceased organism {org_id} has invalid cause_of_death")
        if raw_dtick is not None:
            dt_int = _strict_int(raw_dtick, f"org[{org_id}].death_tick")
            if dt_int < 0 or dt_int > world_tick:
                raise SaveValidationError(
                    f"Deceased organism {org_id} death_tick {dt_int} outside [0, {world_tick}]"
                )
            raw_dtick = dt_int

    raw_strain = od.get("strain_id", "default")
    if not isinstance(raw_strain, str) or not raw_strain.strip():
        raise SaveValidationError(f"Organism {org_id} has invalid strain_id")

    raw_bstate = od.get("behavior_state", "explore")
    if not isinstance(raw_bstate, str) or not raw_bstate.strip():
        raise SaveValidationError(f"Organism {org_id} has invalid behavior_state")
    if is_current and raw_bstate not in _VALID_BEHAVIOR_STATES:
        raise SaveValidationError(
            f"Organism {org_id} has unsupported behavior_state '{raw_bstate}'"
        )

    raw_genome = od["genome"]
    if not isinstance(raw_genome, dict):
        raise SaveValidationError(f"Organism {org_id} genome must be a JSON object")
    raw_genome = dict(raw_genome)
    if is_v1 and config.behavior.brain_mode == "neural" and raw_genome.get("neural_weights") is not None:
        raw_w = raw_genome["neural_weights"]
        if len(raw_w) != neural_weight_count(config.neural):
            raw_genome["neural_weights"] = _migrate_v1_neural_weights(
                raw_w, *v1_neural_dims
            ).tolist()

    try:
        genome = Genome.from_dict(raw_genome, strict=strict_core)
    except ValueError as exc:
        raise SaveValidationError(f"Organism {org_id} invalid genome: {exc}") from exc

    if config.behavior.brain_mode == "neural":
        expected_w = neural_weight_count(config.neural, comm_cfg=config.communication)
        if genome.neural_weights is None or genome.neural_weights.shape[0] != expected_w:
            got = 0 if genome.neural_weights is None else genome.neural_weights.shape[0]
            raise SaveValidationError(
                f"Organism {org_id} neural_weights length {got} does not match expected {expected_w}"
            )
        if strict_core and config.neural.connection_evolution and genome.neural_mask is None:
            raise SaveValidationError(
                f"Organism {org_id} missing required neural_mask when connection_evolution=True"
            )

    if supports_morphology and config.morphology.enabled and genome.morphology is None:
        raise SaveValidationError(
            f"Organism {org_id} missing required 'morphology' genotype when morphology.enabled=True"
        )
    if supports_morphology and not config.morphology.enabled and genome.morphology is not None:
        raise SaveValidationError(
            f"Organism {org_id} contains unexpected 'morphology' genotype while morphology.enabled=False"
        )
    if supports_communication and config.communication.enabled and genome.communication is None:
        raise SaveValidationError(
            f"Organism {org_id} missing required 'communication' genotype when communication.enabled=True"
        )
    if supports_communication and not config.communication.enabled and genome.communication is not None:
        raise SaveValidationError(
            f"Organism {org_id} contains unexpected 'communication' genotype while communication.enabled=False"
        )

    raw_pids = od.get("parent_ids", [])
    if not isinstance(raw_pids, list):
        raise SaveValidationError(f"Organism {org_id} parent_ids must be a list")
    parent_ids = tuple(_strict_int(p, f"org[{org_id}].parent_id") for p in raw_pids)
    for pid in parent_ids:
        if pid < 1 or pid >= org_id:
            raise SaveValidationError(
                f"Organism {org_id} has invalid parent_id {pid} (must satisfy 1 <= pid < org_id)"
            )

    raw_bio = od.get("biomass_energy")
    init_bio = _strict_float(raw_bio, f"org[{org_id}].biomass_energy") if raw_bio is not None else None
    if init_bio is not None and init_bio <= 0.0:
        raise SaveValidationError(f"Organism {org_id} biomass_energy must be > 0, got {init_bio}")
    if strict_core and init_bio is None:
        raise SaveValidationError(f"Organism {org_id} missing required biomass_energy in strict save")

    org = Organism.create(
        org_id=org_id,
        x=x,
        y=y,
        genome=genome,
        energy=energy,
        generation=generation,
        parent_ids=parent_ids,
        lineage_id=lineage_id,
        strain_id=raw_strain,
        explore_angle=_strict_float(od.get("explore_angle", 0.0), f"org[{org_id}].explore_angle"),
        mutations_from_parent=mutations_from_parent,
        neural_cfg=config.neural,
        brain_mode=config.behavior.brain_mode,
        trail_length=config.analytics.trail_length,
        initial_biomass=init_bio,
        morphology_cfg=config.morphology,
        comm_cfg=config.communication,
    )
    if init_bio is not None:
        if strict_core and (init_bio < 0.5 - 1e-4 or init_bio > org.phenotype.biomass_energy + 1e-4):
            raise SaveValidationError(
                f"Organism {org_id} biomass_energy ({init_bio}) exceeds phenotype biomass bound ({org.phenotype.biomass_energy})"
            )

    if energy > org.phenotype.max_energy + 1e-4:
        if is_v1:
            energy = org.phenotype.max_energy
            if norm_counts is not None:
                norm_counts["energy"] = norm_counts.get("energy", 0) + 1
        else:
            raise SaveValidationError(
                f"Organism {org_id} energy ({energy}) exceeds phenotype max_energy ({org.phenotype.max_energy})"
            )
    if health > org.phenotype.max_health + 1e-4:
        if is_v1:
            health = min(
                org.phenotype.max_health,
                (health / 100.0) * org.phenotype.max_health if health <= 100.0 else org.phenotype.max_health,
            )
            health = max(1e-3, min(org.phenotype.max_health, health))
            if norm_counts is not None:
                norm_counts["health"] = norm_counts.get("health", 0) + 1
        else:
            raise SaveValidationError(
                f"Organism {org_id} health ({health}) exceeds phenotype max_health ({org.phenotype.max_health})"
            )
    org.energy = energy

    raw_inf = od.get("infected", False)
    if not isinstance(raw_inf, bool):
        raise SaveValidationError(f"Organism {org_id} infected must be boolean")
    inf_ticks = _strict_int(od.get("infection_ticks", 0), f"org[{org_id}].infection_ticks")
    kills = _strict_int(od.get("kills", 0), f"org[{org_id}].kills")
    food_eaten = _strict_int(od.get("food_eaten", 0), f"org[{org_id}].food_eaten")
    if inf_ticks < 0 or kills < 0 or food_eaten < 0:
        raise SaveValidationError(f"Organism {org_id} counters cannot be negative")
    if strict_core and not raw_inf and inf_ticks > 0:
        raise SaveValidationError(
            f"Organism {org_id} has non-zero infection_ticks={inf_ticks} while infected=False"
        )

    e_gained = _strict_float(od.get("energy_gained_total", 0.0), f"org[{org_id}].energy_gained_total")
    e_spent = _strict_float(od.get("energy_spent_total", 0.0), f"org[{org_id}].energy_spent_total")
    dist_trav = _strict_float(od.get("distance_traveled", 0.0), f"org[{org_id}].distance_traveled")
    if e_gained < 0.0 or e_spent < 0.0 or dist_trav < 0.0:
        raise SaveValidationError(f"Organism {org_id} accumulated statistics cannot be negative")

    prev_int = _strict_float(od.get("prev_move_intensity", 0.5), f"org[{org_id}].prev_move_intensity")
    if not (-1e-4 <= prev_int <= 1.0 + 1e-4):
        raise SaveValidationError(
            f"Organism {org_id} prev_move_intensity ({prev_int}) outside [0, 1]"
        )

    # Validate memory_food coordinates, pairing, bounds, and strength
    mx_raw = od.get("memory_food_x")
    my_raw = od.get("memory_food_y")
    if (mx_raw is None) != (my_raw is None):
        raise SaveValidationError(
            f"Organism {org_id} memory_food_x and memory_food_y must both be null or both be numbers"
        )
    ms = _strict_float(od.get("memory_food_strength", 0.0), f"org[{org_id}].memory_food_strength")
    if not (0.0 <= ms <= 1.0 + 1e-4):
        raise SaveValidationError(
            f"Organism {org_id} memory_food_strength ({ms}) outside [0, 1]"
        )
    if mx_raw is not None and my_raw is not None:
        mx_val = _strict_float(mx_raw, f"org[{org_id}].memory_food_x")
        my_val = _strict_float(my_raw, f"org[{org_id}].memory_food_y")
        if not (0.0 <= mx_val <= config.world.width and 0.0 <= my_val <= config.world.height):
            raise SaveValidationError(
                f"Organism {org_id} memory_food ({mx_val}, {my_val}) outside world bounds"
            )
        org.memory_food_x = mx_val
        org.memory_food_y = my_val
        org.memory_food_strength = min(1.0, max(0.0, ms))
    else:
        if ms > 1e-4:
            raise SaveValidationError(
                f"Organism {org_id} memory_food_strength={ms} cannot be positive without memory coordinates"
            )
        org.memory_food_x = None
        org.memory_food_y = None
        org.memory_food_strength = 0.0

    raw_trail = od.get("trail", [])
    if not isinstance(raw_trail, list):
        raise SaveValidationError(f"Organism {org_id} trail must be a list")
    validated_trail: list[tuple[float, float]] = []
    for pt_idx, pt in enumerate(raw_trail):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise SaveValidationError(f"Organism {org_id} trail[{pt_idx}] must be a [x, y] pair")
        tx = _strict_float(pt[0], f"org[{org_id}].trail[{pt_idx}].x")
        ty = _strict_float(pt[1], f"org[{org_id}].trail[{pt_idx}].y")
        if not (0.0 <= tx <= config.world.width and 0.0 <= ty <= config.world.height):
            raise SaveValidationError(
                f"Organism {org_id} trail[{pt_idx}] ({tx}, {ty}) outside world bounds"
            )
        validated_trail.append((tx, ty))

    org.vx = vx
    org.vy = vy
    org.health = health
    org.age = age
    org.offspring_count = offspring_count
    org.alive = alive_flag
    org.cause_of_death = raw_cod
    org.death_tick = raw_dtick
    org.behavior_state = raw_bstate
    org.reproduction_cooldown = repro_cd
    org.infected = raw_inf
    org.infection_ticks = inf_ticks
    org.kills = kills
    org.food_eaten = food_eaten
    org.energy_gained_total = e_gained
    org.energy_spent_total = e_spent
    org.distance_traveled = dist_trav
    org.prev_move_intensity = min(1.0, max(0.0, prev_int))
    trail_cap = (
        max(0, config.analytics.trail_length)
        if alive_flag
        else max(len(validated_trail), max(0, config.analytics.trail_length))
    )
    org.trail = deque(validated_trail, maxlen=trail_cap)

    def _checked_float_list(field_name: str, expected_len: int | None = None, allow_empty: bool = True) -> list[float]:
        raw_val = od.get(field_name)
        if raw_val is None:
            if not allow_empty:
                raise SaveValidationError(f"Organism {org_id} missing required '{field_name}'")
            return []
        if not isinstance(raw_val, list):
            raise SaveValidationError(f"Organism {org_id} {field_name} must be a list")
        vals = [_strict_float(v, f"org[{org_id}].{field_name}[{i}]") for i, v in enumerate(raw_val)]
        if vals or not allow_empty:
            if expected_len is not None and len(vals) != expected_len:
                raise SaveValidationError(
                    f"Organism {org_id} {field_name} length {len(vals)} != expected {expected_len}"
                )
        return vals

    eff_in, eff_out, _ = effective_neural_dims(config.neural, config.communication)
    eff_mem = config.neural.memory_size
    if config.behavior.brain_mode == "neural" and org.brain is not None:
        org.last_neural_inputs = _checked_float_list("last_neural_inputs", eff_in, allow_empty=True)
        org.last_neural_hidden = _checked_float_list("last_neural_hidden", config.neural.hidden_size, allow_empty=True)
        org.last_neural_outputs = _checked_float_list("last_neural_outputs", eff_out, allow_empty=True)
        org.last_internal_memory = _checked_float_list("last_internal_memory", eff_mem, allow_empty=True)

        if is_current:
            any_io = bool(org.last_neural_inputs or org.last_neural_hidden or org.last_neural_outputs)
            if any_io and not (
                len(org.last_neural_inputs) == eff_in
                and len(org.last_neural_hidden) == config.neural.hidden_size
                and len(org.last_neural_outputs) == eff_out
                and (eff_mem == 0 or len(org.last_internal_memory) == eff_mem)
            ):
                raise SaveValidationError(
                    f"Organism {org_id} has incomplete neural IO activation snapshot"
                )
            for label_vec, vec in (
                ("last_neural_hidden", org.last_neural_hidden),
                ("last_internal_memory", org.last_internal_memory),
            ):
                if vec and any(v < -1.0 - 1e-4 or v > 1.0 + 1e-4 for v in vec):
                    raise SaveValidationError(
                        f"Organism {org_id} {label_vec} contains values outside [-1, 1]"
                    )

        # Strictly reject incorrect or missing recurrent hidden & internal memory states
        raw_prev_h = od.get("brain_prev_hidden")
        if raw_prev_h is None:
            if is_current or org.brain.recurrent:
                raise SaveValidationError(
                    f"Organism {org_id} missing required brain_prev_hidden for neural brain"
                )
        else:
            vals_h = _checked_float_list(
                "brain_prev_hidden",
                org.brain.hidden_size,
                allow_empty=not (is_current or org.brain.recurrent),
            )
            if vals_h:
                arr_h = np.array(vals_h, dtype=np.float64)
                if np.any((arr_h < -1.0 - 1e-4) | (arr_h > 1.0 + 1e-4)):
                    raise SaveValidationError(f"Organism {org_id} brain_prev_hidden values outside [-1, 1]")
                org.brain.prev_hidden = arr_h

        raw_mem = od.get("brain_internal_memory")
        if org.brain.memory_size > 0:
            if raw_mem is None or not isinstance(raw_mem, list) or len(raw_mem) != org.brain.memory_size:
                got_len = 0 if not isinstance(raw_mem, list) else len(raw_mem)
                raise SaveValidationError(
                    f"Organism {org_id} brain_internal_memory length {got_len} != expected memory_size {org.brain.memory_size}"
                )
            vals_m = _checked_float_list("brain_internal_memory", org.brain.memory_size, allow_empty=False)
            arr_m = np.array(vals_m, dtype=np.float64)
            if np.any((arr_m < -1.0 - 1e-4) | (arr_m > 1.0 + 1e-4)):
                raise SaveValidationError(f"Organism {org_id} brain_internal_memory values outside [-1, 1]")
            org.brain.internal_memory = arr_m
        elif raw_mem is not None and isinstance(raw_mem, list) and len(raw_mem) > 0:
            raise SaveValidationError(
                f"Organism {org_id} has non-empty brain_internal_memory when memory_size == 0"
            )
    else:
        org.last_neural_inputs = _checked_float_list("last_neural_inputs")
        org.last_neural_hidden = _checked_float_list("last_neural_hidden")
        org.last_neural_outputs = _checked_float_list("last_neural_outputs")
        org.last_internal_memory = _checked_float_list("last_internal_memory")
        if is_current:
            if (
                od.get("brain_prev_hidden")
                or od.get("brain_internal_memory")
                or org.last_neural_inputs
                or org.last_neural_hidden
                or org.last_neural_outputs
                or org.last_internal_memory
            ):
                raise SaveValidationError(
                    f"Organism {org_id} carries neural runtime state while brain_mode='rule_based'"
                )
    if is_current:
        sig_em_cnt = _strict_int(od.get("signals_emitted_count", 0), f"org[{org_id}].signals_emitted_count")
        sig_rc_cnt = _strict_int(od.get("signals_received_count", 0), f"org[{org_id}].signals_received_count")
        last_em = _strict_float(od.get("last_signal_emitted", 0.0), f"org[{org_id}].last_signal_emitted")
        last_rc = _strict_float(od.get("last_signal_received", 0.0), f"org[{org_id}].last_signal_received")
        last_dx = _strict_float(od.get("last_signal_dir_x", 0.0), f"org[{org_id}].last_signal_dir_x")
        last_dy = _strict_float(od.get("last_signal_dir_y", 0.0), f"org[{org_id}].last_signal_dir_y")
        raw_supp = od.get("last_signal_emit_suppressed", False)
        if not isinstance(raw_supp, bool):
            raise SaveValidationError(f"Organism {org_id} last_signal_emit_suppressed must be boolean")
        comm_spent = _strict_float(od.get("comm_energy_spent_total", 0.0), f"org[{org_id}].comm_energy_spent_total")
        pend_emit = _strict_float(od.get("pending_signal_emit", 0.0), f"org[{org_id}].pending_signal_emit")
        if sig_em_cnt < 0 or sig_rc_cnt < 0 or last_em < 0.0 or comm_spent < 0.0:
            raise SaveValidationError(f"Organism {org_id} communication counters cannot be negative")
        if not (0.0 <= last_rc <= 1.0 + 1e-4) or not (-1.0 - 1e-4 <= last_dx <= 1.0 + 1e-4) or not (-1.0 - 1e-4 <= last_dy <= 1.0 + 1e-4):
            raise SaveValidationError(f"Organism {org_id} received signal vector outside [-1, 1]")
        if not (0.0 <= pend_emit <= 1.0 + 1e-4):
            raise SaveValidationError(f"Organism {org_id} pending_signal_emit outside [0, 1]")
        if last_em > float(config.communication.max_intensity) + 1e-4 and config.communication.enabled:
            raise SaveValidationError(f"Organism {org_id} last_signal_emitted exceeds max_intensity")
        if strict_core and comm_spent > e_spent + 1e-4:
            raise SaveValidationError(f"Organism {org_id} comm_energy_spent_total exceeds energy_spent_total")
        if supports_communication and not config.communication.enabled:
            if sig_em_cnt > 0 or sig_rc_cnt > 0 or comm_spent > 0.0 or last_em > 0.0 or last_rc > 0.0 or raw_supp:
                raise SaveValidationError(
                    f"Organism {org_id} carries non-zero communication telemetry while communication.enabled=False"
                )
        org.signals_emitted_count = sig_em_cnt
        org.signals_received_count = sig_rc_cnt
        org.last_signal_emitted = last_em
        org.last_signal_received = min(1.0, max(0.0, last_rc))
        org.last_signal_dir_x = min(1.0, max(-1.0, last_dx))
        org.last_signal_dir_y = min(1.0, max(-1.0, last_dy))
        org.last_signal_emit_suppressed = raw_supp
        org.comm_energy_spent_total = comm_spent
        org._pending_signal_emit = min(1.0, max(0.0, pend_emit))
    return org


def _validate_lost_ages_against_world(*, w: World, config: SimulationConfig) -> None:
    """Enforce strict cross-validation of Lost Ages archive against retained lineages, organisms, and config."""
    arch = w.history_archive
    total_orgs_ever = sum(lin.total_members for lin in w.lineages.values())

    live_roles = {"herbivore": 0, "omnivore": 0, "carnivore": 0}
    post_tick_sandbox_roles = {"herbivore": 0, "omnivore": 0, "carnivore": 0}
    for o in w.organisms:
        rk = o.phenotype.role
        live_roles[rk] = live_roles.get(rk, 0) + 1
        lin_o = w.lineages.get(o.lineage_id)
        if (
            lin_o is not None
            and lin_o.founded_tick == w.tick
            and o.generation == 1
            and o.age == 0
            and o.strain_id.startswith("sandbox_")
        ):
            post_tick_sandbox_roles[rk] = post_tick_sandbox_roles.get(rk, 0) + 1

    post_sb_total = sum(post_tick_sandbox_roles.values())
    live_total = len(w.organisms)

    # Finding B: Impossible historical population peaks
    if arch.peak_population_seen > total_orgs_ever:
        raise SaveValidationError(
            f"Lost Ages peak_population_seen ({arch.peak_population_seen}) exceeds total organisms ever created ({total_orgs_ever})"
        )
    min_possible_peak = max(0, live_total - post_sb_total)
    if arch.peak_population_seen < min_possible_peak:
        raise SaveValidationError(
            f"Lost Ages peak_population_seen ({arch.peak_population_seen}) < current non-sandbox population ({min_possible_peak})"
        )
    if w.tick == 0 and not arch.migrated_empty and post_sb_total == 0:
        if arch.peak_population_seen != live_total or arch.peak_population_tick != 0:
            raise SaveValidationError(
                f"Lost Ages tick-0 peak mismatch ({arch.peak_population_seen}@{arch.peak_population_tick} vs live {live_total}@0)"
            )
    if arch.migrated_empty and arch.baseline_tick is not None and arch.peak_population_tick < arch.baseline_tick:
        raise SaveValidationError(
            f"Migrated Lost Ages peak_population_tick ({arch.peak_population_tick}) predates baseline_tick ({arch.baseline_tick})"
        )

    # Peak provenance & mathematical tick-0 founding invariants
    if not arch.migrated_empty:
        if not arch.peak_population_known:
            raise SaveValidationError(
                "Lost Ages state_trackers.peak_population_known cannot be False when migrated_empty=False"
            )
        if arch.baseline_tick is not None:
            raise SaveValidationError(
                f"Non-migrated Lost Ages archive carries unexpected baseline_tick ({arch.baseline_tick})"
            )
    else:
        if arch.peak_population_known:
            raise SaveValidationError(
                "Migrated Lost Ages archive cannot claim peak_population_known=True across unrecorded pre-baseline ticks"
            )
        if arch.baseline_tick is None or not (0 <= arch.baseline_tick <= w.tick):
            raise SaveValidationError(
                f"Migrated Lost Ages archive requires valid baseline_tick in [0, {w.tick}], got {arch.baseline_tick}"
            )

    for lid_chk, l_rec in w.lineages.items():
        # Reproduction runs only during step() at tick >= 1; no lineage can ever have >1 living members at tick 0.
        if l_rec.peak_population > 1 and l_rec.peak_population_tick == 0:
            raise SaveValidationError(
                f"Lineage #{lid_chk} claims impossible peak_population={l_rec.peak_population} at tick 0"
            )
        if not arch.migrated_empty:
            if not l_rec.peak_population_known:
                raise SaveValidationError(
                    f"Non-migrated lineage #{lid_chk} cannot have peak_population_known=False"
                )
        elif arch.baseline_tick is not None:
            if l_rec.founded_tick < arch.baseline_tick and l_rec.peak_population_known:
                raise SaveValidationError(
                    f"Pre-migration lineage #{lid_chk} (founded T={l_rec.founded_tick} < baseline T={arch.baseline_tick}) "
                    "cannot claim peak_population_known=True"
                )
            # Same-tick founders (founded_tick == baseline_tick, e.g. tick-0 founders or sandbox spawns on
            # the import tick) have ambiguous pre- vs post-import observation provenance in RC.1 migrated saves,
            # so peak_population_known may be conservatively False (unknown) or True.
            if l_rec.founded_tick > arch.baseline_tick and not l_rec.peak_population_known:
                raise SaveValidationError(
                    f"Post-migration lineage #{lid_chk} (founded T={l_rec.founded_tick} > baseline T={arch.baseline_tick}) "
                    "must have peak_population_known=True"
                )

    # Finding C: Baseline consistency with active configuration
    if arch.morph_baseline is not None and not config.morphology.enabled:
        raise SaveValidationError("Lost Ages carries morph_baseline while morphology.enabled=False")
    if arch.comm_baseline is not None and not config.communication.enabled:
        raise SaveValidationError("Lost Ages carries comm_baseline while communication.enabled=False")

    # Finding F: Impossible prev_role_counts accounting for between-tick sandbox spawns
    for rk in ("herbivore", "omnivore", "carnivore"):
        prev_c = arch.prev_role_counts[rk]
        live_c = live_roles[rk]
        sb_c = post_tick_sandbox_roles[rk]
        if sb_c == 0 and prev_c != live_c:
            raise SaveValidationError(
                f"Lost Ages prev_role_counts.{rk} ({prev_c}) contradicts living {rk} count ({live_c})"
            )
        if sb_c > 0 and (prev_c > live_c or (live_c - prev_c) > sb_c):
            raise SaveValidationError(
                f"Lost Ages prev_role_counts.{rk} ({prev_c}) inconsistent with living {live_c} and {sb_c} post-tick sandbox spawn(s)"
            )

    # Findings A & D & P3.1 Specimen Integrity: cross-check against authoritative retained state & phenotype model
    from ..engine.genetics import express_phenotype as _express_phen_chk

    extinct_by_lid: dict[int, Any] = {}
    for rec in arch.extinct_lineages:
        extinct_by_lid[rec.lineage_id] = rec
        lin_chk = w.lineages.get(rec.lineage_id)
        if lin_chk is None:
            raise SaveValidationError(
                f"Lost Ages extinct lineage #{rec.lineage_id} references unknown lineage"
            )
        if lin_chk.living_count > 0:
            raise SaveValidationError(
                f"Lost Ages extinct lineage #{rec.lineage_id} still has {lin_chk.living_count} living member(s)"
            )
        if lin_chk.extinct_tick is None or lin_chk.extinct_tick != rec.last_observed_tick:
            raise SaveValidationError(
                f"Lost Ages extinct lineage #{rec.lineage_id} last_observed_tick ({rec.last_observed_tick}) != lineage extinct_tick ({lin_chk.extinct_tick})"
            )
        if (
            lin_chk.founder_role != rec.founder_role
            or lin_chk.strain_id != rec.strain_id
            or lin_chk.founded_tick != rec.first_observed_tick
            or lin_chk.total_members != rec.total_members
            or lin_chk.max_generation != rec.total_generations
            or lin_chk.total_offspring != rec.total_offspring
            or lin_chk.parent_lineage_id != rec.parent_lineage_id
            or lin_chk.peak_population != rec.peak_population
            or lin_chk.peak_population_tick != rec.peak_population_tick
            or lin_chk.peak_population_known != rec.peak_population_known
        ):
            raise SaveValidationError(
                f"Lost Ages extinct lineage #{rec.lineage_id} metadata disagrees with authoritative lineage record"
            )
        if not arch.migrated_empty and rec.peak_population_known and rec.peak_population > arch.peak_population_seen:
            raise SaveValidationError(
                f"Lost Ages extinct lineage #{rec.lineage_id} peak_population ({rec.peak_population}) > world peak ({arch.peak_population_seen})"
            )
        if rec.parent_lineage_id is not None:
            par_lin = w.lineages.get(rec.parent_lineage_id)
            if par_lin is None or par_lin.founded_tick > rec.first_observed_tick:
                raise SaveValidationError(
                    f"Lost Ages extinct lineage #{rec.lineage_id} references invalid parent_lineage_id {rec.parent_lineage_id}"
                )
        if lin_chk.last_living_org_id is not None and rec.last_organism_id != lin_chk.last_living_org_id:
            raise SaveValidationError(
                f"Lost Ages extinct lineage #{rec.lineage_id} last_organism_id ({rec.last_organism_id}) != lineage last_living_org_id ({lin_chk.last_living_org_id})"
            )
        if rec.specimen_retained and rec.last_organism is not None:
            rend = rec.last_organism["render"]
            if not (0.0 <= float(rend["x"]) <= config.world.width and 0.0 <= float(rend["y"]) <= config.world.height):
                raise SaveValidationError(
                    f"Lost Ages extinct lineage #{rec.lineage_id} specimen render coordinates outside world bounds"
                )
            if not config.morphology.enabled and rec.last_organism.get("morphology") is not None:
                raise SaveValidationError(
                    f"Lost Ages extinct lineage #{rec.lineage_id} specimen carries morphology while morphology.enabled=False"
                )
            if config.morphology.enabled and rec.last_organism.get("morphology") is None:
                raise SaveValidationError(
                    f"Lost Ages extinct lineage #{rec.lineage_id} specimen omits morphology while morphology.enabled=True"
                )
            if not config.communication.enabled and rec.last_organism.get("communication") is not None:
                raise SaveValidationError(
                    f"Lost Ages extinct lineage #{rec.lineage_id} specimen carries communication while communication.enabled=False"
                )
            # Re-verify speed & armor render derivations under active morphology_cfg even when d_org was evicted
            gd = rec.last_organism["genetics"]
            synth_genome = Genome.from_dict(
                {
                    **gd,
                    "reproduction_threshold": 0.65,
                    "reproduction_investment": 0.40,
                    "risk_tolerance": 0.50,
                    "exploration_tendency": 0.50,
                    "memory_retention": 0.80,
                    "social_affinity": 0.50,
                    "foraging_persistence": 0.50,
                    "morphology": rec.last_organism.get("morphology"),
                    "communication": rec.last_organism.get("communication"),
                },
                strict=False,
            )
            exp_phen = _express_phen_chk(synth_genome, config.morphology)
            if abs(float(rend["spd"]) - exp_phen.max_speed) > 0.03:
                raise SaveValidationError(
                    f"Lost Ages extinct lineage #{rec.lineage_id} specimen render.spd ({rend['spd']}) contradicts phenotype max_speed ({exp_phen.max_speed:.3f})"
                )
            if abs(float(rend["arm"]) - exp_phen.armor_reduction) > 0.025:
                raise SaveValidationError(
                    f"Lost Ages extinct lineage #{rec.lineage_id} specimen render.arm ({rend['arm']}) contradicts phenotype armor ({exp_phen.armor_reduction:.3f})"
                )
        if rec.last_organism_id is not None:
            if rec.last_organism_id >= w.next_org_id:
                raise SaveValidationError(
                    f"Lost Ages extinct lineage #{rec.lineage_id} last_organism_id ({rec.last_organism_id}) >= next_org_id ({w.next_org_id})"
                )
            d_org = w.org_by_id.get(rec.last_organism_id)
            if d_org is not None:
                if (
                    d_org.alive
                    or d_org.lineage_id != rec.lineage_id
                    or d_org.death_tick != rec.last_observed_tick
                    or d_org.cause_of_death != rec.cause_of_last_death
                ):
                    raise SaveValidationError(
                        f"Lost Ages extinct lineage #{rec.lineage_id} last_organism #{rec.last_organism_id} contradicts retained organism record"
                    )
                if not rec.specimen_retained or rec.last_organism is None:
                    raise SaveValidationError(
                        f"Lost Ages extinct lineage #{rec.lineage_id} omits specimen while authoritative deceased organism #{d_org.id} is retained"
                    )
                expected_spec = capture_organism_specimen(d_org)
                actual_spec = dict(rec.last_organism)
                actual_rend = dict(actual_spec["render"])
                actual_rend["trl"] = [list(pt) for pt in actual_rend.get("trl", [])]
                actual_spec["render"] = actual_rend
                if actual_spec != expected_spec:
                    raise SaveValidationError(
                        f"Lost Ages extinct lineage #{rec.lineage_id} archived specimen disagrees with retained authoritative organism #{d_org.id}"
                    )

    # Finding E: Event-specific cross-checks against authoritative world state
    seen_ext_event_lids: set[int] = set()
    for ev in arch.events:
        if arch.migrated_empty and arch.baseline_tick is not None and ev.tick < arch.baseline_tick:
            raise SaveValidationError(
                f"Migrated Lost Ages event {ev.event_id} at T={ev.tick} predates baseline_tick ({arch.baseline_tick})"
            )
        if ev.kind == "stellar_era":
            if not config.stellar_cycle.enabled and ev.stellar_era != "disabled":
                raise SaveValidationError(
                    f"Lost Ages event {ev.event_id} claims stellar era '{ev.stellar_era}' while stellar_cycle.enabled=False"
                )
        elif ev.kind == "lineage_emergence":
            if "lineage_id" in ev.data:
                elid = int(ev.data["lineage_id"])
                elin = w.lineages.get(elid)
                if elin is None:
                    raise SaveValidationError(
                        f"Lost Ages event {ev.event_id} references unknown lineage #{elid}"
                    )
                if elin.founded_tick != ev.tick or elin.founder_role != ev.data["founder_role"]:
                    raise SaveValidationError(
                        f"Lost Ages event {ev.event_id} disagrees with lineage #{elid} founding metadata"
                    )
            else:
                pop = int(ev.data["population"])
                lcnt = int(ev.data["lineage_count"])
                if pop > arch.peak_population_seen or pop > total_orgs_ever or lcnt > len(w.lineages):
                    raise SaveValidationError(
                        f"Lost Ages founding event {ev.event_id} population/lineage count exceeds world bounds"
                    )
        elif ev.kind == "lineage_extinction":
            elid = int(ev.data["lineage_id"])
            if elid in seen_ext_event_lids:
                raise SaveValidationError(f"Duplicate lineage_extinction event for lineage #{elid}")
            seen_ext_event_lids.add(elid)
            elin = w.lineages.get(elid)
            if elin is None or elin.living_count > 0 or elin.extinct_tick != ev.tick:
                raise SaveValidationError(
                    f"Lost Ages extinction event {ev.event_id} contradicts lineage #{elid} status"
                )
            if (
                elin.founder_role != ev.data["founder_role"]
                or elin.strain_id != ev.data["strain_id"]
                or elin.total_members != int(ev.data["total_members"])
                or elin.max_generation != int(ev.data["max_generation"])
                or (elin.peak_population_known and elin.peak_population != int(ev.data["peak_population"]))
            ):
                raise SaveValidationError(
                    f"Lost Ages extinction event {ev.event_id} payload disagrees with lineage #{elid}"
                )
            if elid in extinct_by_lid and extinct_by_lid[elid].cause_of_last_death is not None:
                if ev.data["cause_of_death"] != extinct_by_lid[elid].cause_of_last_death:
                    raise SaveValidationError(
                        f"Lost Ages extinction event {ev.event_id} cause_of_death ('{ev.data['cause_of_death']}') "
                        f"contradicts extinct lineage #{elid} ('{extinct_by_lid[elid].cause_of_last_death}')"
                    )
            if elin.last_living_org_id is not None and elin.last_living_org_id in w.org_by_id:
                d_em = w.org_by_id[elin.last_living_org_id]
                if d_em.cause_of_death is not None and ev.data["cause_of_death"] != d_em.cause_of_death:
                    raise SaveValidationError(
                        f"Lost Ages extinction event {ev.event_id} cause_of_death ('{ev.data['cause_of_death']}') "
                        f"contradicts retained deceased organism #{d_em.id} ('{d_em.cause_of_death}')"
                    )
        elif ev.kind == "role_extinction":
            rpop = int(ev.data["remaining_population"])
            if rpop > total_orgs_ever or rpop > arch.peak_population_seen:
                raise SaveValidationError(
                    f"Lost Ages role_extinction event {ev.event_id} remaining_population ({rpop}) exceeds world bounds"
                )
        elif ev.kind == "global_extinction":
            if int(ev.data["total_births"]) > w.total_births or int(ev.data["total_deaths"]) > w.total_deaths:
                raise SaveValidationError(
                    f"Lost Ages global_extinction event {ev.event_id} birth/death counters exceed world totals"
                )
            if not w.sandbox_modified and live_total > 0:
                raise SaveValidationError(
                    f"Lost Ages records global_extinction at T={ev.tick} while {live_total} non-sandbox organisms remain alive"
                )
        elif ev.kind == "population_peak":
            pp = int(ev.data["population"])
            if pp > arch.peak_population_seen or pp > total_orgs_ever:
                raise SaveValidationError(
                    f"Lost Ages population_peak event {ev.event_id} ({pp}) exceeds world peak ({arch.peak_population_seen})"
                )
        elif ev.kind == "population_collapse":
            fp = int(ev.data["from_population"])
            if fp > arch.peak_population_seen or fp > total_orgs_ever:
                raise SaveValidationError(
                    f"Lost Ages population_collapse event {ev.event_id} from_population ({fp}) exceeds world peak ({arch.peak_population_seen})"
                )
        elif ev.kind in ("morphology_shift", "communication_trend"):
            ss = int(ev.data["sample_size"])
            if ss > arch.peak_population_seen or ss > total_orgs_ever:
                raise SaveValidationError(
                    f"Lost Ages event {ev.event_id} sample_size ({ss}) exceeds world peak ({arch.peak_population_seen})"
                )
        if ev.kind == "morphology_shift" and not config.morphology.enabled:
            raise SaveValidationError(
                f"Lost Ages event {ev.event_id} records morphology_shift while morphology.enabled=False"
            )
        if ev.kind == "communication_trend" and not config.communication.enabled:
            raise SaveValidationError(
                f"Lost Ages event {ev.event_id} records communication_trend while communication.enabled=False"
            )


def export_simulation_state(engine: SimulationEngine) -> dict[str, Any]:
    """Serialize complete V2.1 simulation state including deceased records, events, and RNG streams."""
    with engine.lock:
        w = engine.world
        if hasattr(w, "sync_neural_telemetry"):
            w.sync_neural_telemetry()
        env = w.env
        return {
            "schema_version": SAVE_SCHEMA_VERSION,
            "appearance": {"version": 1, "cosmetic_seed": w.cosmetic_seed},
            "tick": w.tick,
            "next_org_id": w.next_org_id,
            "total_births": w.total_births,
            "total_deaths": w.total_deaths,
            "total_mutations": w.total_mutations,
            "max_generation_seen": w.max_generation_seen,
            "extinction_recorded": w.extinction_recorded,
            "sandbox_modified": w.sandbox_modified,
            "custom_founders_mode": w.custom_founders_mode,
            "death_cause_totals": dict(w.death_cause_totals),
            "config": engine.config.model_dump(),
            "execution_config": {
                "compute_config": engine.compute_config.to_dict(),
                "execution_mode": engine.compute_config.execution_mode_label(),
            },
            "rng_streams": w.streams.export_states(),
            "environment": {
                "rows": env.rows,
                "cols": env.cols,
                "tile_size": env.tile_size,
                "terrain": env.terrain.tolist(),
                "fertility": env.fertility.tolist(),
                "local_temp_offset": env.local_temp_offset.tolist(),
                "echo_field": env.echo_field.tolist(),
                "stellar_state": env.stellar.export_state(),
                "communication_state": env.comm.export_state(),
                "ambient_temperature": env.ambient_temperature,
                "daylight": env.daylight,
                "season_phase": env.season_phase,
                "food_multiplier": env.food_multiplier,
                "global_temp_shift": env.global_temp_shift,
                "crowding_factor": env.crowding_factor,
                "next_food_id": env._next_food_id,
                "food_accumulator": env._food_accumulator,
                "foods": [
                    {
                        "id": f.id,
                        "x": f.x,
                        "y": f.y,
                        "energy": f.energy,
                        "kind": f.kind,
                        "decay_timer": f.decay_timer,
                    }
                    for f in env.foods
                ],
            },
            "organisms": [_serialize_organism(o) for o in w.organisms],
            "dead_records": [_serialize_organism(d) for d in w.dead_records],
            "lineages": [lin.to_dict() for lin in w.lineages.values()],
            "event_log": list(w.event_log),
            "history": list(engine.analytics.history),
            "lineage_history": list(engine.analytics.lineage_history),
            "analytics_state": {
                "window_births": engine.analytics._window_births,
                "window_deaths": engine.analytics._window_deaths,
                "window_mutations": engine.analytics._window_mutations,
            },
            "controller_state": {
                "speed_multiplier": engine.speed_multiplier,
            },
            "death_heatmap": w.death_heatmap.tolist(),
            "last_energy_ledger": dict(w.last_energy_ledger),
            "pending_external_energy_added": float(w._pending_external_energy_added),
            "pending_external_energy_removed": float(w._pending_external_energy_removed),
            "initialization_manifest": dict(w.initialization_manifest),
            "generation_archive": list(w.generation_archive),
            "lost_ages": w.history_archive.to_dict(),
            "archive_sampling_state": {
                "sampling_state_known": bool(w._archive_sampling_state_known),
                "seen_by_gen": {str(g): int(v) for g, v in sorted(w._archive_seen_by_gen.items())},
                "archived_by_gen": {str(g): int(v) for g, v in sorted(w._archived_by_gen.items())},
                "elite_by_gen": {str(g): int(v) for g, v in sorted(w._archive_elite_by_gen.items())},
                "archive_rng_state": w._archive_rng.bit_generator.state,
            },
            "timeline_meta": (
                {
                    "save_kind": "world_snapshot",
                    "includes_full_branch_history": False,
                    "active_branch_id": engine.replay.active_branch_id,
                    "parent_branch_id": engine.replay.active_branch.parent_branch_id,
                    "fork_tick": engine.replay.active_branch.fork_tick,
                    "journal_length": len(engine.replay.active_branch.journal),
                }
                if hasattr(engine, "replay") and engine.replay.active_branch_id in engine.replay.branches
                else None
            ),
        }


def import_simulation_state(
    raw: dict[str, Any] | str,
    *,
    compute_config: object | None = None,
    allow_compute_mode_override: bool = False,
) -> SimulationEngine:
    """Transactionally validate and restore a SimulationEngine from V4 current or supported legacy saves."""
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SaveValidationError(f"Invalid JSON save payload: {exc}") from exc
    elif isinstance(raw, dict):
        data = raw
    else:
        raise SaveValidationError("Save payload must be a JSON object or string")

    try:
        env_model = SaveFileEnvelope.model_validate(data)
    except ValidationError as exc:
        raise SaveValidationError(f"Save schema validation failed: {exc}") from exc

    major, minor, _patch = _parse_schema_version(env_model.schema_version)
    ver_pair = (major, minor)
    is_exact_current = ver_pair == (4, 6)
    supports_morphology = ver_pair in ((4, 4), (4, 5), (4, 6))
    supports_communication = ver_pair in ((4, 5), (4, 6))
    is_legacy_v4 = ver_pair in ((4, 1), (4, 2), (4, 3), (4, 4), (4, 5))
    is_current = ver_pair in ((4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6))
    requires_echo_field = ver_pair in ((4, 2), (4, 3), (4, 4), (4, 5), (4, 6))
    requires_stellar_state = ver_pair in ((4, 3), (4, 4), (4, 5), (4, 6))
    requires_comm_state = ver_pair in ((4, 5), (4, 6))
    requires_lost_ages = ver_pair == (4, 6)
    is_legacy_31 = ver_pair in ((3, 1), (3, 2))
    if not is_exact_current and ver_pair not in _SUPPORTED_LEGACY_VERSIONS:
        raise SaveValidationError(
            f"Unsupported save schema version '{env_model.schema_version}'; current is '{SAVE_SCHEMA_VERSION}', supported legacy: 1.0.x..4.5.x"
        )
    is_v1 = major == 1
    is_v20 = ver_pair == (2, 0)
    is_legacy = not is_exact_current
    strict_core = not (is_v1 or is_v20)
    migration_warnings: list[str] = []
    v1_neural_dims = (14, 10, 6)
    cfg_dict = env_model.config
    if is_v1:
        cfg_dict, migration_warnings, v1_neural_dims = _migrate_v1_config(env_model.config)
    elif ver_pair not in ((3, 2), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5)) and is_legacy:
        migration_warnings.append(
            f"Migrated V{major}.{minor} save to {SAVE_SCHEMA_VERSION}; missing newer fields are flagged explicitly without fabricating unknown historical state."
        )

    # Strict execution_config provenance resolution & validation
    saved_compute_cfg: ComputeConfig | None = None
    if env_model.execution_config is not None:
        ec = env_model.execution_config
        if not isinstance(ec, dict):
            raise SaveValidationError("execution_config must be a JSON object")
        extra_ec = set(ec.keys()) - {"compute_config", "execution_mode"}
        if extra_ec:
            raise SaveValidationError(f"Unknown field(s) in execution_config: {sorted(extra_ec)}")
        if "compute_config" not in ec:
            raise SaveValidationError("execution_config missing required 'compute_config'")
        try:
            saved_compute_cfg = ComputeConfig.from_dict(ec["compute_config"])
        except Exception as exc:
            raise SaveValidationError(f"Invalid execution_config.compute_config: {exc}") from exc
        if "execution_mode" in ec and ec["execution_mode"] != saved_compute_cfg.execution_mode_label():
            raise SaveValidationError(
                f"execution_config.execution_mode '{ec['execution_mode']}' does not match compute_config "
                f"('{saved_compute_cfg.execution_mode_label()}')"
            )
    elif is_current:
        raise SaveValidationError(
            f"Save schema {SAVE_SCHEMA_VERSION} requires explicit 'execution_config' metadata"
        )

    explicit_compute_cfg: ComputeConfig | None = None
    if compute_config is not None:
        try:
            explicit_compute_cfg = ComputeConfig.from_dict(compute_config)
        except Exception as exc:
            raise SaveValidationError(f"Invalid caller compute_config override: {exc}") from exc

    if explicit_compute_cfg is not None:
        if saved_compute_cfg is not None and explicit_compute_cfg != saved_compute_cfg:
            if not allow_compute_mode_override:
                raise SaveValidationError(
                    f"Save was created with compute mode '{saved_compute_cfg.execution_mode_label()}', "
                    f"cannot silently switch to '{explicit_compute_cfg.execution_mode_label()}'. "
                    "Pass allow_compute_mode_override=True only for explicit non-bit-identical continuation."
                )
            migration_warnings.append(
                f"Explicit compute_config override applied ({saved_compute_cfg.execution_mode_label()} -> "
                f"{explicit_compute_cfg.execution_mode_label()}); trajectory is not bit-identical to original kernel mode."
            )
        resolved_compute_cfg = explicit_compute_cfg
    elif saved_compute_cfg is not None:
        resolved_compute_cfg = saved_compute_cfg
    else:
        resolved_compute_cfg = ComputeConfig.reference()
        if ver_pair == (3, 2):
            migration_warnings.append(
                "Migrated V3.2 save lacking execution_config; restored using reference ComputeConfig."
            )

    pending_ext_add = _require_finite(
        float(env_model.pending_external_energy_added), "pending_external_energy_added"
    )
    pending_ext_rem = _require_finite(
        float(env_model.pending_external_energy_removed), "pending_external_energy_removed"
    )
    if pending_ext_add < 0.0 or pending_ext_rem < 0.0:
        raise SaveValidationError("Pending external energy accounting values cannot be negative")

    if "speed_multiplier" in env_model.controller_state:
        spd_mult = _require_finite(
            float(env_model.controller_state["speed_multiplier"]), "controller_state.speed_multiplier"
        )
        if not (0.25 <= spd_mult <= 20.0):
            raise SaveValidationError(
                f"controller_state.speed_multiplier ({spd_mult}) outside permitted range [0.25, 20.0]"
            )
    else:
        spd_mult = 1.0

    try:
        config = SimulationConfig.model_validate(cfg_dict)
    except ValidationError as exc:
        raise SaveValidationError(f"Invalid simulation configuration in save file: {exc}") from exc

    if len(env_model.organisms) > config.world.max_population:
        raise SaveValidationError(
            f"Living organism count ({len(env_model.organisms)}) exceeds max_population ({config.world.max_population})"
        )

    validated_deaths: dict[str, int] = {}
    for k, v in env_model.death_cause_totals.items():
        if not isinstance(k, str) or not k.strip():
            raise SaveValidationError("death_cause_totals keys must be non-empty strings")
        cnt = _strict_int(v, f"death_cause_totals.{k}")
        if cnt < 0:
            raise SaveValidationError(f"Negative count {cnt} in death_cause_totals.{k}")
        validated_deaths[k] = cnt

    validated_ledger: dict[str, float] = {}
    for k, v in env_model.last_energy_ledger.items():
        if not isinstance(k, str) or not k.strip():
            raise SaveValidationError("last_energy_ledger keys must be non-empty strings")
        validated_ledger[k] = _strict_float(v, f"last_energy_ledger.{k}")

    for akey in ("window_births", "window_deaths", "window_mutations"):
        if akey in env_model.analytics_state:
            aval = _strict_int(env_model.analytics_state[akey], f"analytics_state.{akey}")
            if aval < 0:
                raise SaveValidationError(f"Negative value {aval} in analytics_state.{akey}")

    if env_model.timeline_meta is not None:
        tm = env_model.timeline_meta
        if not isinstance(tm, dict):
            raise SaveValidationError("timeline_meta must be a JSON object")
        extra_tm = set(tm.keys()) - _ALLOWED_TIMELINE_META_KEYS
        if extra_tm:
            raise SaveValidationError(
                f"Unknown field(s) in timeline_meta: {sorted(extra_tm)}"
            )
        if is_current:
            if tm.get("save_kind") != "world_snapshot":
                raise SaveValidationError(
                    f"Unsupported timeline_meta.save_kind '{tm.get('save_kind')}'; expected 'world_snapshot'"
                )
            if tm.get("includes_full_branch_history") is not False:
                raise SaveValidationError(
                    "Snapshot save timeline_meta.includes_full_branch_history must be false"
                )
        elif is_legacy_31:
            if "save_kind" in tm and tm.get("save_kind") != "world_snapshot":
                raise SaveValidationError(
                    f"Unsupported timeline_meta.save_kind '{tm.get('save_kind')}'; expected 'world_snapshot'"
                )
            if "includes_full_branch_history" in tm and tm.get("includes_full_branch_history") is not False:
                raise SaveValidationError(
                    "Snapshot save timeline_meta.includes_full_branch_history must be false"
                )
            if "save_kind" not in tm or "includes_full_branch_history" not in tm:
                migration_warnings.append(
                    "Migrated V3.1.0 timeline_meta lacking save_kind/includes_full_branch_history; restored as point-in-time world snapshot without overwriting event_log."
                )
        active_bid = tm.get("active_branch_id")
        if not isinstance(active_bid, str) or not active_bid.strip():
            raise SaveValidationError("timeline_meta.active_branch_id must be a non-empty string")
        parent_bid = tm.get("parent_branch_id")
        if parent_bid is not None and (not isinstance(parent_bid, str) or not parent_bid.strip() or parent_bid == active_bid):
            raise SaveValidationError("Invalid timeline_meta.parent_branch_id")
        fork_t = tm.get("fork_tick")
        if fork_t is not None:
            fork_t_int = _strict_int(fork_t, "timeline_meta.fork_tick")
            if fork_t_int < 0 or fork_t_int > env_model.tick:
                raise SaveValidationError(
                    f"timeline_meta.fork_tick ({fork_t_int}) outside [0, {env_model.tick}]"
                )
            if parent_bid is None:
                raise SaveValidationError("timeline_meta.fork_tick requires parent_branch_id")
        jlen = _strict_int(tm.get("journal_length", 0), "timeline_meta.journal_length")
        if jlen < 0:
            raise SaveValidationError("timeline_meta.journal_length cannot be negative")
        if parent_bid is not None or jlen > 0:
            migration_warnings.append(
                f"Snapshot save restored point-in-time world state into fresh root branch 'main'; prior branch history and {jlen} journal entries are not preserved across snapshot exports."
            )

    engine = SimulationEngine(config, compute_config=resolved_compute_cfg)
    w = engine.world
    if env_model.appearance is not None:
        w.cosmetic_seed = env_model.appearance.cosmetic_seed
    # Never retain temporary founder archives fabricated during SimulationEngine(config) bootstrap
    w.generation_archive = []
    w._archived_by_gen = {}

    w.tick = env_model.tick
    w.next_org_id = env_model.next_org_id
    w.total_births = env_model.total_births
    w.total_deaths = env_model.total_deaths
    w.total_mutations = env_model.total_mutations
    w.extinction_recorded = env_model.extinction_recorded
    w.sandbox_modified = env_model.sandbox_modified
    w.custom_founders_mode = env_model.custom_founders_mode
    w.death_cause_totals = validated_deaths
    w._pending_external_energy_added = pending_ext_add
    w._pending_external_energy_removed = pending_ext_rem

    # Restore independent RNG streams (required for V2+/V3/V3.1/V4) or migrate legacy single rng_state (V1 only)
    try:
        if env_model.rng_streams is not None:
            expected_streams = set(w.streams.stream_seeds_manifest().keys())
            got_streams = set(env_model.rng_streams.keys())
            legacy_no_morph_or_comm = expected_streams - {"morphology", "communication"}
            legacy_with_morph_no_comm = expected_streams - {"communication"}
            legacy_no_morph = expected_streams - {"morphology"}
            legacy_valid_sets = (
                legacy_no_morph_or_comm,
                legacy_with_morph_no_comm,
                legacy_no_morph,
            )
            if is_exact_current:
                if got_streams != expected_streams:
                    raise SaveValidationError(
                        f"rng_streams keys {sorted(got_streams)} do not match required streams {sorted(expected_streams)}"
                    )
                w.streams.restore_states(env_model.rng_streams)
            elif got_streams == expected_streams:
                w.streams.restore_states(env_model.rng_streams)
            elif got_streams in legacy_valid_sets or not (is_current or is_legacy_31):
                if (is_current or is_legacy_31) and got_streams not in legacy_valid_sets:
                    raise SaveValidationError(
                        f"rng_streams keys {sorted(got_streams)} do not match required streams {sorted(legacy_with_morph_no_comm)}"
                    )
                for sname in got_streams & expected_streams:
                    getattr(w.streams, sname).bit_generator.state = env_model.rng_streams[sname]
                if "morphology" not in got_streams and is_legacy_v4:
                    migration_warnings.append(
                        f"Migrated V{major}.{minor} rng_streams to {SAVE_SCHEMA_VERSION}; initialized morphology RNG stream deterministically."
                    )
                if "communication" not in got_streams and is_legacy_v4:
                    migration_warnings.append(
                        f"Migrated V{major}.{minor} rng_streams to {SAVE_SCHEMA_VERSION}; initialized communication RNG stream deterministically."
                    )
            else:
                raise SaveValidationError(
                    f"rng_streams keys {sorted(got_streams)} do not match required streams {sorted(legacy_with_morph_no_comm)}"
                )
        elif is_v1 and env_model.rng_state is not None:
            w.streams.behavior.bit_generator.state = env_model.rng_state
            migration_warnings.append(
                "Legacy V1 single RNG state restored into behavior stream; secondary streams initialized from config.seed."
            )
        elif not is_v1:
            raise SaveValidationError(
                f"Save schema {env_model.schema_version} requires full 'rng_streams' (legacy single rng_state fallback is permitted only for V1 saves)"
            )
        else:
            raise SaveValidationError("Legacy V1 save missing rng_state")
    except SaveValidationError:
        raise
    except Exception as exc:
        raise SaveValidationError(f"Invalid RNG state in save file: {exc}") from exc

    # Restore and strictly validate environment geometry & physics
    ed = env_model.environment
    try:
        tile_size = _require_finite(float(ed["tile_size"]), "environment.tile_size")
        if tile_size <= 0.0:
            raise SaveValidationError(f"environment.tile_size must be positive, got {tile_size}")

        terrain = np.array(ed["terrain"], dtype=np.int64)
        fertility = np.array(ed["fertility"], dtype=np.float64)
        local_temp_offset = np.array(ed["local_temp_offset"], dtype=np.float64)
        if terrain.ndim != 2 or terrain.shape[0] < 1 or terrain.shape[1] < 1:
            raise SaveValidationError("Terrain grid must be a non-empty 2D array")
        if terrain.shape != fertility.shape or terrain.shape != local_temp_offset.shape:
            raise SaveValidationError("Terrain, fertility, and temperature grids must have identical 2D shape")
        rows_declared = int(ed.get("rows", terrain.shape[0]))
        cols_declared = int(ed.get("cols", terrain.shape[1]))
        if rows_declared < 1 or cols_declared < 1 or terrain.shape != (rows_declared, cols_declared):
            raise SaveValidationError(
                f"Terrain shape {terrain.shape} does not match declared ({rows_declared}, {cols_declared})"
            )
        if np.any((terrain < 0) | (terrain > 4)):
            raise SaveValidationError("Terrain grid contains invalid terrain type codes outside [0..4]")
        if not (np.all(np.isfinite(fertility)) and np.all(np.isfinite(local_temp_offset))):
            raise SaveValidationError("Non-finite values in environment grids")
        if np.any(fertility < 0.0):
            raise SaveValidationError("Negative fertility values in environment grid")

        ambient_temp = _require_finite(float(ed["ambient_temperature"]), "ambient_temperature")
        daylight = _require_finite(float(ed["daylight"]), "daylight")
        season_phase = _require_finite(float(ed["season_phase"]), "season_phase")
        food_multiplier = _require_finite(float(ed["food_multiplier"]), "food_multiplier")
        global_temp_shift = _require_finite(float(ed.get("global_temp_shift", 0.0)), "global_temp_shift")
        crowding_factor = _require_finite(float(ed.get("crowding_factor", 1.0)), "crowding_factor")
        food_acc = _require_finite(float(ed.get("food_accumulator", 0.0)), "food_accumulator")

        if not (0.0 <= daylight <= 1.0) or not (0.0 <= season_phase <= 1.0):
            raise SaveValidationError("daylight and season_phase must be in [0, 1]")
        if food_multiplier < 0.0 or crowding_factor <= 0.0 or food_acc < 0.0:
            raise SaveValidationError("Invalid negative or zero environment multiplier/accumulator")

        w.env.terrain = terrain.astype(np.uint8)
        w.env.fertility = fertility
        w.env.local_temp_offset = local_temp_offset
        w.env.echo_cfg = config.echo_field

        raw_echo = ed.get("echo_field")
        if raw_echo is None:
            if requires_echo_field:
                raise SaveValidationError(
                    f"Save schema {env_model.schema_version} requires 'environment.echo_field'"
                )
            echo_arr = np.zeros(terrain.shape, dtype=np.float64)
            if is_legacy_v4:
                migration_warnings.append(
                    f"Migrated V{major}.{minor} save to {SAVE_SCHEMA_VERSION}; initialized disabled zero Echo Field."
                )
        else:
            if not isinstance(raw_echo, list):
                raise SaveValidationError("environment.echo_field must be a 2D list")
            for row_idx, row_vals in enumerate(raw_echo):
                if not isinstance(row_vals, list):
                    raise SaveValidationError(f"environment.echo_field row {row_idx} must be a list")
                for col_idx, cell_v in enumerate(row_vals):
                    if isinstance(cell_v, bool) or not isinstance(cell_v, (int, float)):
                        raise SaveValidationError(
                            f"environment.echo_field[{row_idx}][{col_idx}] must be numeric"
                        )
            echo_arr = np.array(raw_echo, dtype=np.float64)
            if echo_arr.ndim != 2 or echo_arr.shape != terrain.shape:
                raise SaveValidationError(
                    f"environment.echo_field shape {echo_arr.shape} does not match terrain {terrain.shape}"
                )
            if not np.all(np.isfinite(echo_arr)):
                raise SaveValidationError("Non-finite values in environment.echo_field")
            if np.any(echo_arr < 0.0):
                raise SaveValidationError("Negative values in environment.echo_field")
            if config.echo_field.enabled and np.any(echo_arr > float(config.echo_field.max_intensity) + 1e-6):
                raise SaveValidationError(
                    f"environment.echo_field exceeds configured max_intensity ({config.echo_field.max_intensity})"
                )
        w.env.echo_field = echo_arr
        raw_stellar = ed.get("stellar_state")
        if raw_stellar is None:
            if requires_stellar_state:
                raise SaveValidationError(
                    f"Save schema {env_model.schema_version} requires 'environment.stellar_state'"
                )
            if config.stellar_cycle.enabled:
                raise SaveValidationError(
                    f"Legacy V{major}.{minor} save missing 'environment.stellar_state' cannot enable stellar_cycle"
                )
            w.env.stellar = StellarCycleController(StellarCycleConfig(enabled=False))
            if is_legacy_v4:
                migration_warnings.append(
                    f"Migrated V{major}.{minor} save to {SAVE_SCHEMA_VERSION}; initialized disabled stellar regimes."
                )
        else:
            try:
                w.env.stellar = StellarCycleController.from_state(
                    config.stellar_cycle,
                    raw_stellar,
                    expected_tick=env_model.tick,
                    fixed_dt=config.fixed_dt,
                )
            except Exception as exc:
                raise SaveValidationError(f"Invalid environment.stellar_state: {exc}") from exc
        if not supports_morphology and config.morphology.enabled:
            raise SaveValidationError(
                f"Legacy V{major}.{minor} save cannot enable morphology without 4.4.0 morphology genotypes"
            )
        if not supports_communication and config.communication.enabled:
            raise SaveValidationError(
                f"Legacy V{major}.{minor} save cannot enable communication without 4.5.0 communication genotypes and weights"
            )
        raw_comm = ed.get("communication_state")
        if raw_comm is None:
            if requires_comm_state:
                raise SaveValidationError(
                    f"Save schema {env_model.schema_version} requires 'environment.communication_state'"
                )
            w.env.comm = CommunicationField(config.communication)
            w.env.comm_cfg = config.communication
            if is_legacy_v4:
                migration_warnings.append(
                    f"Migrated V{major}.{minor} save to {SAVE_SCHEMA_VERSION}; initialized disabled empty communication field."
                )
        else:
            try:
                w.env.comm_cfg = config.communication
                w.env.comm = CommunicationField.from_state(
                    raw_comm,
                    cfg=config.communication,
                    world_width=config.world.width,
                    world_height=config.world.height,
                    current_tick=w.tick,
                )
            except Exception as exc:
                raise SaveValidationError(f"Invalid environment.communication_state: {exc}") from exc
        w.env.rows, w.env.cols = terrain.shape
        w.env.tile_size = tile_size
        w.env._inv_tile = 1.0 / tile_size
        w.env.ambient_temperature = ambient_temp
        w.env.daylight = daylight
        w.env._effective_illumination = float(w.env.daylight) * float(
            w.env.stellar.evaluate_current()["stellar_irradiance"]
        )
        w.env.season_phase = season_phase
        w.env.food_multiplier = food_multiplier
        w.env.global_temp_shift = global_temp_shift
        w.env.crowding_factor = crowding_factor
        w.env._next_food_id = int(ed["next_food_id"])
        w.env._food_accumulator = food_acc

        seen_food_ids: set[int] = set()
        foods: list[FoodItem] = []
        for f in ed["foods"]:
            fid = int(f["id"])
            if fid < 1 or fid in seen_food_ids:
                raise SaveValidationError(f"Invalid or duplicate food id {fid} in save file")
            seen_food_ids.add(fid)
            fx = _require_finite(float(f["x"]), f"food[{fid}].x")
            fy = _require_finite(float(f["y"]), f"food[{fid}].y")
            fe = _require_finite(float(f["energy"]), f"food[{fid}].energy")
            fkind = str(f.get("kind", "plant"))
            if fkind not in ("plant", "carrion"):
                raise SaveValidationError(f"Invalid food kind '{fkind}' for food {fid}")
            if not (0.0 <= fx <= config.world.width and 0.0 <= fy <= config.world.height) or fe < 0.0:
                raise SaveValidationError(f"Invalid food {fid} bounds or energy")
            foods.append(
                FoodItem(
                    id=fid,
                    x=fx,
                    y=fy,
                    energy=fe,
                    kind=fkind,
                    decay_timer=_require_finite(float(f.get("decay_timer", 0.0)), f"food[{fid}].decay_timer"),
                )
            )
        plant_count = sum(1 for f in foods if f.kind == "plant")
        if strict_core and plant_count > config.world.max_food:
            raise SaveValidationError(
                f"Plant food count ({plant_count}) exceeds world.max_food ({config.world.max_food})"
            )
        food_allowance = config.world.max_food + (200 if config.world.carrion_enabled else 0)
        if len(foods) > food_allowance:
            raise SaveValidationError(
                f"Food count ({len(foods)}) exceeds max_food allowance ({food_allowance})"
            )
        if w.env._next_food_id <= (max(seen_food_ids) if seen_food_ids else 0):
            raise SaveValidationError("next_food_id must exceed all saved food IDs")
        w.env.foods = foods
        w.env.food_index.rebuild(w.env.foods)
    except SaveValidationError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise SaveValidationError(f"Corrupt environment data in save file: {exc}") from exc

    # Detect P2-B (4.6.0) & RC.1-reexported P2-B migrated (4.6.0) vs native RC.1+ (4.6.0) Lost Ages provenance
    raw_lost_ages_pre = data.get("lost_ages")
    is_rc1_plus_46 = False
    is_p2b_migrated_46 = False
    is_rc1_p2b_migrated_46 = False
    p2b_inferred_baseline_tick = w.tick
    if requires_lost_ages and isinstance(raw_lost_ages_pre, dict):
        pre_trk = raw_lost_ages_pre.get("state_trackers")
        if isinstance(pre_trk, dict):
            has_pk_key = "peak_population_known" in pre_trk
            is_rc1_plus_46 = has_pk_key
            if not has_pk_key and pre_trk.get("migrated_empty") is True:
                is_p2b_migrated_46 = True
            elif (
                has_pk_key
                and pre_trk.get("migrated_empty") is True
                and pre_trk.get("peak_population_known") is False
                and "baseline_tick" in pre_trk
                and pre_trk.get("baseline_tick") is None
            ):
                # RC.1 defaulted missing P2-B lineage/extinct_lineage peak_population_known to True
                # and missing state_trackers.baseline_tick to None when re-exporting a P2-A->P2-B save.
                # Require that no lineage/extinct record already carries RC.1+/RC.2+ peak_population_known=False
                # so corrupted current saves with wiped baseline_tick continue to be rejected.
                raw_ext_pre = raw_lost_ages_pre.get("extinct_lineages", [])
                all_lin_not_false = all(
                    isinstance(ld_p, dict) and ld_p.get("peak_population_known") is not False
                    for ld_p in env_model.lineages
                )
                all_ext_not_false = isinstance(raw_ext_pre, list) and all(
                    isinstance(er_p, dict) and er_p.get("peak_population_known") is not False
                    for er_p in raw_ext_pre
                )
                if env_model.lineages and all_lin_not_false and all_ext_not_false:
                    is_p2b_migrated_46 = True
                    is_rc1_p2b_migrated_46 = True
            if is_p2b_migrated_46:
                cand_ticks = [w.tick]
                for tk_name in ("peak_population_tick", "last_peak_event_tick", "wave_peak_tick"):
                    tv = pre_trk.get(tk_name)
                    if not isinstance(tv, bool) and isinstance(tv, int) and 0 <= tv <= w.tick:
                        cand_ticks.append(tv)
                raw_evs_pre = raw_lost_ages_pre.get("events")
                if isinstance(raw_evs_pre, list):
                    for ev_p in raw_evs_pre:
                        if isinstance(ev_p, dict):
                            etv = ev_p.get("tick")
                            if not isinstance(etv, bool) and isinstance(etv, int) and 0 <= etv <= w.tick:
                                cand_ticks.append(etv)
                p2b_inferred_baseline_tick = min(cand_ticks)

    # Restore lineages first to validate lineage references
    w.lineages = {}
    has_incomplete_legacy_lineages = False
    normalized_p2b_migrated_lineages = 0
    for ld in env_model.lineages:
        try:
            lid = _strict_int(ld["lineage_id"], "lineage.lineage_id")
            if lid < 1 or lid in w.lineages:
                raise SaveValidationError(f"Invalid or duplicate lineage_id {lid}")
            founded_t = _strict_int(ld["founded_tick"], f"lineage[{lid}].founded_tick")
            tot_mem = _strict_int(ld["total_members"], f"lineage[{lid}].total_members")
            liv_cnt = _strict_int(ld["living_count"], f"lineage[{lid}].living_count")
            max_g = _strict_int(ld["max_generation"], f"lineage[{lid}].max_generation")
            tot_off = _strict_int(ld.get("total_offspring", 0), f"lineage[{lid}].total_offspring")
            ext_raw = ld.get("extinct_tick")
            ext_t = _strict_int(ext_raw, f"lineage[{lid}].extinct_tick") if ext_raw is not None else None
            par_raw = ld.get("parent_lineage_id")
            par_lid = _strict_int(par_raw, f"lineage[{lid}].parent_lineage_id") if par_raw is not None else None
            has_peak_fields = (
                "peak_population" in ld
                and "peak_population_tick" in ld
                and "last_observed_tick" in ld
            )
            if requires_lost_ages and not has_peak_fields:
                raise SaveValidationError(
                    f"Lineage {lid} missing required P2-B tracking fields in schema {env_model.schema_version}"
                )
            if requires_lost_ages and has_peak_fields:
                if is_rc1_plus_46 and "peak_population_known" not in ld:
                    raise SaveValidationError(
                        f"Lineage {lid} missing required 'peak_population_known' boolean in current 4.6.0 save"
                    )
                peak_pop = _strict_int(ld["peak_population"], f"lineage[{lid}].peak_population")
                peak_tick = _strict_int(ld["peak_population_tick"], f"lineage[{lid}].peak_population_tick")
                last_obs_t = _strict_int(ld["last_observed_tick"], f"lineage[{lid}].last_observed_tick")
                if is_p2b_migrated_46 and ("peak_population_known" not in ld or is_rc1_p2b_migrated_46):
                    if founded_t < p2b_inferred_baseline_tick or (
                        is_rc1_p2b_migrated_46 and founded_t == p2b_inferred_baseline_tick
                    ):
                        peak_known = False
                        normalized_p2b_migrated_lineages += 1
                        if peak_tick < p2b_inferred_baseline_tick:
                            if liv_cnt > 0:
                                peak_tick = p2b_inferred_baseline_tick
                                last_obs_t = max(last_obs_t, p2b_inferred_baseline_tick)
                            else:
                                baseline_end = ext_t if ext_t is not None else min(w.tick, founded_t)
                                if peak_tick == founded_t and peak_pop > 1:
                                    peak_pop = 1
                                peak_tick = max(founded_t, min(baseline_end, peak_tick))
                                last_obs_t = max(last_obs_t, peak_tick)
                    else:
                        peak_known = True
                else:
                    raw_pk_known = ld.get("peak_population_known", True)
                    if not isinstance(raw_pk_known, bool):
                        raise SaveValidationError(f"Lineage {lid}.peak_population_known must be boolean")
                    peak_known = raw_pk_known
            else:
                if founded_t <= w.tick:
                    has_incomplete_legacy_lineages = True
                    peak_known = False
                else:
                    peak_known = True
                if liv_cnt > 0:
                    peak_pop = liv_cnt
                    peak_tick = w.tick
                    last_obs_t = w.tick
                else:
                    baseline_end = ext_t if ext_t is not None else min(w.tick, founded_t)
                    peak_pop = 1
                    peak_tick = baseline_end
                    last_obs_t = baseline_end
            last_org_raw = ld.get("last_living_org_id")
            last_org_id = (
                _strict_int(last_org_raw, f"lineage[{lid}].last_living_org_id")
                if last_org_raw is not None
                else None
            )
            if last_org_id is not None and last_org_id < 1:
                raise SaveValidationError(f"Invalid last_living_org_id {last_org_id} for lineage {lid}")
            lin = LineageRecord(
                lineage_id=lid,
                founder_role=ld["founder_role"],
                founded_tick=founded_t,
                strain_id=str(ld.get("strain_id", "default")),
                total_members=tot_mem,
                living_count=liv_cnt,
                max_generation=max_g,
                total_offspring=tot_off,
                extinct_tick=ext_t,
                parent_lineage_id=par_lid,
                peak_population=peak_pop,
                peak_population_tick=peak_tick,
                last_observed_tick=last_obs_t,
                last_living_org_id=last_org_id,
                peak_population_known=peak_known,
            )
            if lin.founder_role not in ("herbivore", "omnivore", "carnivore"):
                raise SaveValidationError(f"Lineage {lid} invalid founder_role '{lin.founder_role}'")
            if (
                lin.founded_tick < 0
                or lin.total_members < 1
                or lin.living_count < 0
                or lin.living_count > lin.total_members
                or lin.max_generation < 1
                or lin.total_offspring < 0
                or lin.peak_population < 1
                or lin.peak_population > lin.total_members
                or lin.peak_population_tick < lin.founded_tick
                or lin.peak_population_tick > w.tick
                or lin.last_observed_tick < lin.founded_tick
                or lin.last_observed_tick > w.tick
            ):
                raise SaveValidationError(
                    f"Inconsistent counters in lineage {lid} "
                    f"(living_count={lin.living_count}, total_members={lin.total_members})"
                )
            if lin.parent_lineage_id is not None and (int(lin.parent_lineage_id) < 1 or int(lin.parent_lineage_id) == lid):
                raise SaveValidationError(f"Invalid parent_lineage_id {lin.parent_lineage_id} for lineage {lid}")
            if lin.extinct_tick is not None and (int(lin.extinct_tick) < lin.founded_tick or int(lin.extinct_tick) > w.tick):
                raise SaveValidationError(f"Invalid extinct_tick {lin.extinct_tick} for lineage {lid}")
            w.lineages[lid] = lin
        except SaveValidationError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise SaveValidationError(f"Corrupt lineage record in save file: {exc}") from exc
    if has_incomplete_legacy_lineages:
        migration_warnings.append(
            f"Migrated V{major}.{minor} lineages lack lifetime peak history; set import-time observation baselines at tick {w.tick} with peak_population_known=False without inventing historical peak timestamps."
        )

    # Restore living and deceased organisms with strict ID uniqueness & reference validation
    w.organisms = []
    w.dead_records = deque(maxlen=config.analytics.max_dead_records)
    w.org_by_id = {}
    seen_org_ids: set[int] = set()
    actual_living_by_lin: dict[int, int] = {}
    actual_max_gen_by_lin: dict[int, int] = {}
    norm_counts: dict[str, int] = {}
    max_gen = 1

    try:
        for od in env_model.organisms:
            org = _restore_organism(
                od,
                config,
                alive_flag=True,
                world_tick=w.tick,
                is_v1=is_v1,
                is_legacy=is_legacy,
                strict_core=strict_core,
                is_current=is_current,
                is_exact_current=is_exact_current,
                supports_morphology=supports_morphology,
                supports_communication=supports_communication,
                v1_neural_dims=v1_neural_dims,
                norm_counts=norm_counts,
            )
            if org.id in seen_org_ids:
                raise SaveValidationError(f"Duplicate organism ID {org.id} in save file")
            if org.lineage_id not in w.lineages:
                raise SaveValidationError(f"Organism {org.id} references unknown lineage {org.lineage_id}")
            seen_org_ids.add(org.id)
            max_gen = max(max_gen, org.generation)
            actual_living_by_lin[org.lineage_id] = actual_living_by_lin.get(org.lineage_id, 0) + 1
            actual_max_gen_by_lin[org.lineage_id] = max(actual_max_gen_by_lin.get(org.lineage_id, 1), org.generation)
            w.organisms.append(org)
            w.org_by_id[org.id] = org

        for dd in env_model.dead_records:
            dorg = _restore_organism(
                dd,
                config,
                alive_flag=False,
                world_tick=w.tick,
                is_v1=is_v1,
                is_legacy=is_legacy,
                strict_core=strict_core,
                is_current=is_current,
                is_exact_current=is_exact_current,
                supports_morphology=supports_morphology,
                supports_communication=supports_communication,
                v1_neural_dims=v1_neural_dims,
                norm_counts=norm_counts,
            )
            if dorg.id in seen_org_ids:
                raise SaveValidationError(f"Duplicate organism ID {dorg.id} across living/dead records")
            if dorg.lineage_id not in w.lineages:
                raise SaveValidationError(f"Dead organism {dorg.id} references unknown lineage {dorg.lineage_id}")
            seen_org_ids.add(dorg.id)
            max_gen = max(max_gen, dorg.generation)
            actual_max_gen_by_lin[dorg.lineage_id] = max(actual_max_gen_by_lin.get(dorg.lineage_id, 1), dorg.generation)
            w.dead_records.append(dorg)
            w.org_by_id[dorg.id] = dorg

        # Check lineage consistency in strict saves
        if strict_core:
            for lid, lin in w.lineages.items():
                actual_live = actual_living_by_lin.get(lid, 0)
                if lin.living_count != actual_live:
                    raise SaveValidationError(
                        f"Lineage {lid} living_count ({lin.living_count}) disagrees with restored living organisms ({actual_live})"
                    )
                if lin.max_generation < actual_max_gen_by_lin.get(lid, 1):
                    raise SaveValidationError(
                        f"Lineage {lid} max_generation ({lin.max_generation}) is below observed member generation ({actual_max_gen_by_lin.get(lid, 1)})"
                    )
                if lin.living_count > 0 and lin.extinct_tick is not None:
                    raise SaveValidationError(
                        f"Lineage {lid} has living_count={lin.living_count} yet extinct_tick={lin.extinct_tick}"
                    )

        # Check retained parent_id generation consistency
        for oid, org in w.org_by_id.items():
            for pid in org.parent_ids:
                if pid in w.org_by_id and w.org_by_id[pid].generation >= org.generation:
                    raise SaveValidationError(
                        f"Invalid ancestry: organism {oid} (G{org.generation}) has parent {pid} (G{w.org_by_id[pid].generation})"
                    )
    except SaveValidationError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise SaveValidationError(f"Corrupt organism record in save file: {exc}") from exc

    if seen_org_ids and w.next_org_id <= max(seen_org_ids):
        raise SaveValidationError(
            f"next_org_id ({w.next_org_id}) must be greater than max organism ID ({max(seen_org_ids)})"
        )
    active_by_org: dict[int, int] = {}
    for pulse in w.env.comm.active_signals:
        if pulse.emitter_lineage_id not in w.lineages:
            raise SaveValidationError(
                f"Signal pulse {pulse.id} references unknown lineage {pulse.emitter_lineage_id}"
            )
        lin_em = w.lineages[pulse.emitter_lineage_id]
        if pulse.emitted_tick < lin_em.founded_tick:
            raise SaveValidationError(
                f"Signal pulse {pulse.id} emitted_tick ({pulse.emitted_tick}) < lineage #{lin_em.lineage_id} founded_tick ({lin_em.founded_tick})"
            )
        if lin_em.extinct_tick is not None and pulse.emitted_tick > lin_em.extinct_tick:
            raise SaveValidationError(
                f"Signal pulse {pulse.id} emitted_tick ({pulse.emitted_tick}) > lineage #{lin_em.lineage_id} extinct_tick ({lin_em.extinct_tick})"
            )
        if pulse.emitter_id >= w.next_org_id:
            raise SaveValidationError(
                f"Signal pulse {pulse.id} emitter_id {pulse.emitter_id} >= next_org_id ({w.next_org_id})"
            )
        em_org = w.org_by_id.get(pulse.emitter_id)
        if em_org is not None:
            if em_org.lineage_id != pulse.emitter_lineage_id:
                raise SaveValidationError(
                    f"Signal pulse {pulse.id} emitter_lineage_id ({pulse.emitter_lineage_id}) contradicts emitter #{pulse.emitter_id} lineage ({em_org.lineage_id})"
                )
            if not em_org.alive and em_org.death_tick is not None and pulse.emitted_tick > em_org.death_tick:
                raise SaveValidationError(
                    f"Signal pulse {pulse.id} emitted_tick ({pulse.emitted_tick}) exceeds dead emitter #{pulse.emitter_id} death_tick ({em_org.death_tick})"
                )
        active_by_org[pulse.emitter_id] = active_by_org.get(pulse.emitter_id, 0) + 1

    if strict_core and supports_communication:
        for em_oid, acnt in active_by_org.items():
            em_org = w.org_by_id.get(em_oid)
            if em_org is not None and em_org.signals_emitted_count < acnt:
                raise SaveValidationError(
                    f"Organism #{em_oid} signals_emitted_count ({em_org.signals_emitted_count}) < active signal count ({acnt})"
                )
        retained_em_sum = sum(o.signals_emitted_count for o in w.org_by_id.values())
        if retained_em_sum > w.env.comm.total_signals_emitted:
            raise SaveValidationError(
                f"Retained organism signal sum ({retained_em_sum}) > communication_state.total_signals_emitted ({w.env.comm.total_signals_emitted})"
            )
        retained_e_sum = sum(o.comm_energy_spent_total for o in w.org_by_id.values())
        if retained_e_sum > w.env.comm.total_emission_energy_spent + 1e-3:
            raise SaveValidationError(
                f"Retained organism communication energy sum ({retained_e_sum:.4f}) > total_emission_energy_spent ({w.env.comm.total_emission_energy_spent:.4f})"
            )

    if norm_counts.get("health", 0) > 0:
        migration_warnings.append(
            f"Normalized legacy health values to current phenotype max_health for {norm_counts['health']} organism(s)."
        )
    if norm_counts.get("energy", 0) > 0:
        migration_warnings.append(
            f"Normalized legacy energy values to current phenotype max_energy for {norm_counts['energy']} organism(s)."
        )

    computed_max_gen = max(max_gen, max((l.max_generation for l in w.lineages.values()), default=1))
    if strict_core and env_model.max_generation_seen < computed_max_gen:
        raise SaveValidationError(
            f"Inconsistent max_generation_seen ({env_model.max_generation_seen}) < observed maximum generation ({computed_max_gen})"
        )
    w.max_generation_seen = max(env_model.max_generation_seen, computed_max_gen)
    w.org_index.rebuild(w.organisms)

    w.event_log = deque(env_model.event_log, maxlen=400)

    if env_model.death_heatmap is not None:
        hm = np.array(env_model.death_heatmap, dtype=np.int32)
        if hm.shape != (w.env.rows, w.env.cols):
            raise SaveValidationError(
                f"death_heatmap shape {hm.shape} does not match terrain ({w.env.rows}, {w.env.cols})"
            )
        w.death_heatmap = hm
    else:
        w.death_heatmap = np.zeros((w.env.rows, w.env.cols), dtype=np.int32)

    w.last_energy_ledger = validated_ledger
    if env_model.initialization_manifest is not None:
        w.initialization_manifest = dict(env_model.initialization_manifest)

    # Strictly restore or migrate generation_archive without ever fabricating historical founder data
    has_archive_key = "generation_archive" in data
    if (is_current or is_legacy_31) and not has_archive_key:
        raise SaveValidationError(
            f"Save schema {env_model.schema_version} missing required 'generation_archive' field (use [] for empty archive)"
        )
    incomplete_legacy_bcfg_count = 0
    if not has_archive_key:
        w.generation_archive = []
        w._archived_by_gen = {}
        migration_warnings.append(
            "Legacy save omitted generation_archive; initialized empty archive instead of fabricating historical founder genomes."
        )
    elif env_model.generation_archive:
        from ..engine.genetics import express_phenotype

        if len(env_model.generation_archive) > 120:
            raise SaveValidationError(
                f"generation_archive length ({len(env_model.generation_archive)}) exceeds bounded limit 120"
            )
        seen_arch_ids: set[str] = set()
        validated_archive: list[dict[str, Any]] = []
        rep_counts_by_g: dict[int, int] = {}
        elite_counts_by_g: dict[int, int] = {}
        for idx, rec in enumerate(env_model.generation_archive):
            if not isinstance(rec, dict):
                raise SaveValidationError(f"generation_archive[{idx}] must be an object")
            try:
                raw_aid = rec["archive_id"]
                if not isinstance(raw_aid, str):
                    raise SaveValidationError(f"generation_archive[{idx}].archive_id must be a string")
                aid = raw_aid.strip()
                gen = _strict_int(rec["generation"], f"generation_archive[{idx}].generation")
                arch_tick = _strict_int(rec["archived_tick"], f"generation_archive[{idx}].archived_tick")
                a_org_id = _strict_int(rec["org_id"], f"generation_archive[{idx}].org_id")
                a_lin_id = _strict_int(rec["lineage_id"], f"generation_archive[{idx}].lineage_id")
                a_role = rec["role"]
                if not isinstance(a_role, str):
                    raise SaveValidationError(f"generation_archive[{idx}].role must be a string")
                a_age = _strict_int(rec.get("age_at_archive", 0), f"generation_archive[{idx}].age_at_archive")
                a_off = _strict_int(rec.get("offspring_at_archive", 0), f"generation_archive[{idx}].offspring_at_archive")
            except SaveValidationError:
                raise
            except (KeyError, TypeError, ValueError) as exc:
                raise SaveValidationError(f"Corrupt metadata in generation_archive[{idx}]: {exc}") from exc

            if not aid or aid in seen_arch_ids:
                raise SaveValidationError(f"Invalid or duplicate archive_id '{aid}' in generation_archive[{idx}]")
            seen_arch_ids.add(aid)
            if gen < 1 or gen > w.max_generation_seen:
                raise SaveValidationError(
                    f"generation_archive[{idx}] generation {gen} outside [1, {w.max_generation_seen}]"
                )
            if arch_tick < 0 or arch_tick > w.tick:
                raise SaveValidationError(
                    f"generation_archive[{idx}] archived_tick {arch_tick} outside [0, {w.tick}]"
                )
            if a_org_id < 1 or a_org_id >= w.next_org_id or a_lin_id not in w.lineages:
                raise SaveValidationError(f"Invalid org/lineage reference in generation_archive[{idx}]")
            if a_role not in ("herbivore", "omnivore", "carnivore") or a_age < 0 or a_off < 0:
                raise SaveValidationError(f"Invalid role/age/offspring in generation_archive[{idx}]")

            lin_rec = w.lineages[a_lin_id]
            if arch_tick < lin_rec.founded_tick or gen > lin_rec.max_generation:
                raise SaveValidationError(
                    f"generation_archive[{idx}] inconsistent with lineage L{a_lin_id} timeline/generation bounds"
                )
            if a_org_id in w.org_by_id:
                matched_org = w.org_by_id[a_org_id]
                if matched_org.lineage_id != a_lin_id or matched_org.generation != gen:
                    raise SaveValidationError(
                        f"generation_archive[{idx}] org #{a_org_id} disagrees with retained organism lineage/generation"
                    )

            raw_ag = rec.get("genome")
            if not isinstance(raw_ag, dict):
                raise SaveValidationError(f"generation_archive[{idx}] missing genome object")
            try:
                ag = Genome.from_dict(raw_ag, strict=strict_core)
            except (ValueError, KeyError, TypeError) as exc:
                raise SaveValidationError(f"Invalid genome in generation_archive[{idx}]: {exc}") from exc
            if supports_morphology and config.morphology.enabled and ag.morphology is None:
                raise SaveValidationError(
                    f"generation_archive[{idx}] genome missing required 'morphology' when morphology.enabled=True"
                )

            if express_phenotype(ag, config.morphology).role != a_role:
                raise SaveValidationError(
                    f"generation_archive[{idx}] role '{a_role}' disagrees with genome phenotype role '{express_phenotype(ag, config.morphology).role}'"
                )

            rec_out = dict(rec)
            bcfg = rec.get("brain_config")
            if (is_current or is_legacy_31) and bcfg is None:
                raise SaveValidationError(
                    f"generation_archive[{idx}] missing required brain_config metadata in {env_model.schema_version} save"
                )
            if bcfg is not None:
                if not isinstance(bcfg, dict):
                    raise SaveValidationError(f"generation_archive[{idx}].brain_config must be an object")
                if is_current:
                    hist_inc = rec.get("historical_brain_config_incomplete")
                    if hist_inc is True:
                        missing_base = _LEGACY_31_ARCHIVE_BRAIN_KEYS - set(bcfg.keys())
                        if missing_base:
                            raise SaveValidationError(
                                f"generation_archive[{idx}].brain_config missing required base keys {sorted(missing_base)}"
                            )
                        incomplete_legacy_bcfg_count += 1
                    elif hist_inc is not None and not isinstance(hist_inc, bool):
                        raise SaveValidationError(
                            f"generation_archive[{idx}].historical_brain_config_incomplete must be boolean"
                        )
                    else:
                        missing_bk = _REQUIRED_ARCHIVE_BRAIN_KEYS - set(bcfg.keys())
                        if missing_bk:
                            raise SaveValidationError(
                                f"generation_archive[{idx}].brain_config missing required keys {sorted(missing_bk)}"
                            )
                elif is_legacy_31:
                    missing_base = _LEGACY_31_ARCHIVE_BRAIN_KEYS - set(bcfg.keys())
                    if missing_base:
                        raise SaveValidationError(
                            f"generation_archive[{idx}].brain_config missing required legacy V3.1 keys {sorted(missing_base)}"
                        )
                    missing_v313 = _REQUIRED_ARCHIVE_BRAIN_KEYS - set(bcfg.keys())
                    if missing_v313:
                        rec_out["historical_brain_config_incomplete"] = True
                        rec_out["missing_historical_brain_keys"] = sorted(missing_v313)
                        incomplete_legacy_bcfg_count += 1
                else:
                    missing_v313 = _REQUIRED_ARCHIVE_BRAIN_KEYS - set(bcfg.keys())
                    if missing_v313:
                        rec_out["historical_brain_config_incomplete"] = True
                        incomplete_legacy_bcfg_count += 1

                bmode = bcfg.get("brain_mode", config.behavior.brain_mode)
                if not isinstance(bmode, str) or bmode not in ("rule_based", "neural"):
                    raise SaveValidationError(f"Invalid brain_mode '{bmode}' in generation_archive[{idx}]")
                if bmode == "neural":
                    try:
                        arch_ncfg = NeuralConfig.model_validate(
                            {
                                "input_size": bcfg.get("input_size", config.neural.input_size),
                                "hidden_size": bcfg.get("hidden_size", config.neural.hidden_size),
                                "output_size": bcfg.get("output_size", config.neural.output_size),
                                "architecture": bcfg.get("architecture", "feedforward"),
                                "sensory_mode": bcfg.get("sensory_mode", "standard"),
                                "motor_mode": bcfg.get("motor_mode", "cartesian"),
                                "memory_size": bcfg.get("memory_size", 0),
                                "connection_evolution": bcfg.get("connection_evolution", False),
                                "init_mode": bcfg.get("init_mode", "random"),
                                "neural_metabolic_cost": bcfg.get("neural_metabolic_cost", config.neural.neural_metabolic_cost),
                                "initial_connection_density": bcfg.get("initial_connection_density", config.neural.initial_connection_density),
                                "weight_init_std": bcfg.get("weight_init_std", config.neural.weight_init_std),
                            }
                        )
                    except ValidationError as exc:
                        raise SaveValidationError(
                            f"Invalid brain_config topology in generation_archive[{idx}]: {exc}"
                        ) from exc
                    raw_acfg = rec.get("communication_config")
                    arch_ccfg: CommunicationConfig | None = None
                    if isinstance(raw_acfg, dict):
                        try:
                            arch_ccfg = CommunicationConfig.model_validate(raw_acfg)
                        except ValidationError as exc:
                            raise SaveValidationError(
                                f"Invalid communication_config in generation_archive[{idx}]: {exc}"
                            ) from exc
                    elif rec.get("communication_enabled") is True or ag.communication is not None:
                        arch_ccfg = CommunicationConfig(enabled=True)
                    exp_aw = neural_weight_count(arch_ncfg, comm_cfg=arch_ccfg)
                    if ag.neural_weights is None or ag.neural_weights.shape[0] != exp_aw:
                        raise SaveValidationError(
                            f"Archived genome in generation_archive[{idx}] neural_weights mismatch expected {exp_aw}"
                        )
                    if arch_ncfg.connection_evolution and strict_core and ag.neural_mask is None:
                        raise SaveValidationError(
                            f"Archived genome in generation_archive[{idx}] missing neural_mask"
                        )
                elif (is_current or is_legacy_31) and (ag.neural_weights is not None or ag.neural_mask is not None):
                    raise SaveValidationError(
                        f"Archived genome in generation_archive[{idx}] carries neural arrays while brain_mode='rule_based'"
                    )

            sc = rec.get("sample_category")
            if sc is not None and (not isinstance(sc, str) or sc not in ("representative", "elite", "import_sample")):
                raise SaveValidationError(
                    f"generation_archive[{idx}] invalid sample_category '{sc}'"
                )

            validated_archive.append(rec_out)
            if sc == "elite":
                elite_counts_by_g[gen] = elite_counts_by_g.get(gen, 0) + 1
            else:
                rep_counts_by_g[gen] = rep_counts_by_g.get(gen, 0) + 1
        w.generation_archive = validated_archive
        w._archived_by_gen = dict(rep_counts_by_g)
        if incomplete_legacy_bcfg_count > 0:
            migration_warnings.append(
                f"Migrated {incomplete_legacy_bcfg_count} historical archive record(s) lacking neural_metabolic_cost/initial_connection_density/weight_init_std; flagged historical_brain_config_incomplete=True without fabricating values."
            )
    else:
        w.generation_archive = []
        w._archived_by_gen = {}

    # Restore or mark unknown archive sampling state explicitly without fabricated candidate counts
    has_samp_key = "archive_sampling_state" in data and env_model.archive_sampling_state is not None
    if is_current and not has_samp_key:
        raise SaveValidationError("Current-version save missing required 'archive_sampling_state'")
    if has_samp_key:
        ast = env_model.archive_sampling_state
        assert ast is not None
        if not isinstance(ast, dict):
            raise SaveValidationError("archive_sampling_state must be a JSON object")
        known_flag = ast.get("sampling_state_known")
        if not isinstance(known_flag, bool):
            raise SaveValidationError("archive_sampling_state.sampling_state_known must be boolean")
        w._archive_sampling_state_known = known_flag

        def _restore_gen_map(field_n: str) -> dict[int, int]:
            raw_m = ast.get(field_n, {})
            if not isinstance(raw_m, dict):
                raise SaveValidationError(f"archive_sampling_state.{field_n} must be a dict")
            parsed: dict[int, int] = {}
            for k_str, v_raw in raw_m.items():
                try:
                    g_key = int(k_str)
                except (TypeError, ValueError) as exc:
                    raise SaveValidationError(f"Invalid generation key '{k_str}' in {field_n}") from exc
                val_i = _strict_int(v_raw, f"archive_sampling_state.{field_n}[{k_str}]")
                if g_key < 1 or val_i < 0:
                    raise SaveValidationError(f"Negative or invalid counter in {field_n}[{k_str}]")
                parsed[g_key] = val_i
            return parsed

        seen_map = _restore_gen_map("seen_by_gen")
        arch_map = _restore_gen_map("archived_by_gen")
        elite_map = _restore_gen_map("elite_by_gen")
        if known_flag and env_model.generation_archive:
            for g_k, g_rep_cnt in rep_counts_by_g.items():
                if seen_map.get(g_k, 0) < g_rep_cnt:
                    raise SaveValidationError(
                        f"archive_sampling_state.seen_by_gen[{g_k}] ({seen_map.get(g_k, 0)}) < retained representative count ({g_rep_cnt})"
                    )
            for g_k, g_el_cnt in elite_counts_by_g.items():
                if elite_map and elite_map.get(g_k, 0) < g_el_cnt:
                    raise SaveValidationError(
                        f"archive_sampling_state.elite_by_gen[{g_k}] ({elite_map.get(g_k, 0)}) < retained elite count ({g_el_cnt})"
                    )
        w._archive_seen_by_gen = seen_map
        w._archived_by_gen = arch_map if arch_map else dict(w._archived_by_gen)
        w._archive_elite_by_gen = elite_map

        rng_s = ast.get("archive_rng_state")
        if not isinstance(rng_s, dict):
            raise SaveValidationError("archive_sampling_state missing valid archive_rng_state")
        try:
            w._archive_rng.bit_generator.state = rng_s
        except Exception as exc:
            raise SaveValidationError(f"Invalid archive_rng_state: {exc}") from exc
    else:
        w._archive_sampling_state_known = False
        w._archive_seen_by_gen = {}
        w._archive_elite_by_gen = {}
        migration_warnings.append(
            "Legacy save omitted archive_sampling_state; historical archive sampling counts and RNG state are unknown and marked unrecorded."
        )

    # Restore or cleanly migrate Lost Ages historical chronicle without inventing unrecorded past events
    raw_lost_ages = data.get("lost_ages")
    if requires_lost_ages and raw_lost_ages is None:
        raise SaveValidationError(f"Save schema {env_model.schema_version} requires 'lost_ages' archive object")
    if requires_lost_ages and raw_lost_ages is not None:
        if is_rc1_plus_46 and isinstance(raw_lost_ages, dict):
            raw_trk_chk = raw_lost_ages.get("state_trackers", {})
            if isinstance(raw_trk_chk, dict) and "baseline_tick" not in raw_trk_chk:
                raise SaveValidationError(
                    "Current 4.6.0 lost_ages.state_trackers missing required 'baseline_tick' key"
                )
            for ext_idx, ext_raw_item in enumerate(raw_lost_ages.get("extinct_lineages", [])):
                if isinstance(ext_raw_item, dict) and "peak_population_known" not in ext_raw_item:
                    raise SaveValidationError(
                        f"Current 4.6.0 lost_ages.extinct_lineages[{ext_idx}] missing required 'peak_population_known' boolean"
                    )
        try:
            w.history_archive = WorldHistoryArchive.from_dict(raw_lost_ages, max_tick=w.tick)
        except Exception as exc:
            raise SaveValidationError(f"Invalid 'lost_ages' archive: {exc}") from exc
        if is_p2b_migrated_46:
            w.history_archive.peak_population_known = False
            if w.history_archive.baseline_tick is None:
                w.history_archive.baseline_tick = p2b_inferred_baseline_tick
            for rec in w.history_archive.extinct_lineages:
                lin_m = w.lineages.get(rec.lineage_id)
                if lin_m is not None:
                    rec.peak_population_known = lin_m.peak_population_known
                    rec.peak_population = lin_m.peak_population
                    rec.peak_population_tick = lin_m.peak_population_tick
            src_label = "P2-B/RC.1" if is_rc1_p2b_migrated_46 else "P2-B"
            migration_warnings.append(
                f"Normalized {src_label} (4.6.0) legacy-migrated Lost Ages provenance ({normalized_p2b_migrated_lineages} pre-baseline lineage(s)): "
                f"set peak_population_known=False and observation baseline_tick={w.history_archive.baseline_tick} without retaining fabricated tick-0 peak timestamps."
            )
        _validate_lost_ages_against_world(w=w, config=config)
    else:
        cur_era = str(w.env.stellar.evaluate_current()["current_era"]) if w.env.stellar.enabled else "disabled"
        cur_seg = int(w.env.stellar.evaluate_current()["era_index"]) if w.env.stellar.enabled else -1
        role_counts_now = {"herbivore": 0, "omnivore": 0, "carnivore": 0}
        for lo in w.organisms:
            role_counts_now[lo.phenotype.role] = role_counts_now.get(lo.phenotype.role, 0) + 1
        pop_now = len(w.organisms)
        w.history_archive = WorldHistoryArchive(
            last_stellar_era=cur_era,
            last_stellar_segment=cur_seg,
            prev_role_counts=role_counts_now,
            peak_population_seen=pop_now,
            peak_population_tick=w.tick,
            last_peak_event_pop=pop_now,
            last_peak_event_tick=w.tick,
            wave_peak_pop=pop_now,
            wave_peak_tick=w.tick,
            migrated_empty=True,
            peak_population_known=False,
            baseline_tick=w.tick,
        )
        migration_warnings.append(
            f"Migrated V{major}.{minor} save to {SAVE_SCHEMA_VERSION}; initialized empty Lost Ages baseline at tick {w.tick} without fabricating historical events or lifetime peaks."
        )

    # Store transient migration diagnostics outside persistent world.event_log so save-load-resave cycles remain idempotent.
    engine.migration_warnings = migration_warnings

    engine.analytics.history = deque(
        env_model.history,
        maxlen=config.analytics.max_history_points,
    )
    engine.analytics.lineage_history = deque(
        env_model.lineage_history,
        maxlen=config.analytics.max_history_points,
    )
    engine.analytics._window_births = int(env_model.analytics_state.get("window_births", 0))
    engine.analytics._window_deaths = int(env_model.analytics_state.get("window_deaths", 0))
    engine.analytics._window_mutations = int(env_model.analytics_state.get("window_mutations", 0))

    engine.speed_multiplier = spd_mult

    return engine
