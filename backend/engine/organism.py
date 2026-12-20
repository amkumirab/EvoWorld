"""Digital organism entity state, morphology, trails, memory, and lifecycle metadata (V2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .config import CommunicationConfig, MorphologyConfig, NeuralConfig
from .genetics import Genome, Phenotype, express_phenotype
from .morphology import compute_effective_vision, compute_ocular_low_light_factor
from .neural_brain import NeuralBrain


@dataclass(slots=True)
class Organism:
    """Autonomous digital organism inhabiting the 2D EvoWorld ecosystem."""

    id: int
    x: float
    y: float
    vx: float
    vy: float
    energy: float
    health: float
    biomass_energy: float
    genome: Genome
    phenotype: Phenotype
    generation: int = 1
    parent_ids: tuple[int, ...] = ()
    lineage_id: int = 1
    strain_id: str = "default"
    age: int = 0
    offspring_count: int = 0
    alive: bool = True
    cause_of_death: str | None = None
    death_tick: int | None = None
    behavior_state: str = "explore"
    reproduction_cooldown: int = 0
    infected: bool = False
    infection_ticks: int = 0
    kills: int = 0
    food_eaten: int = 0
    energy_gained_total: float = 0.0
    energy_spent_total: float = 0.0
    distance_traveled: float = 0.0
    mutations_from_parent: int = 0
    explore_angle: float = 0.0
    prev_move_intensity: float = 0.5
    memory_food_x: float | None = None
    memory_food_y: float | None = None
    memory_food_strength: float = 0.0
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=16))
    brain: NeuralBrain | None = None
    policy_override: str | None = None
    last_neural_inputs: list[float] = field(default_factory=list)
    last_neural_hidden: list[float] = field(default_factory=list)
    last_neural_outputs: list[float] = field(default_factory=list)
    last_internal_memory: list[float] = field(default_factory=list)
    signals_emitted_count: int = 0
    signals_received_count: int = 0
    last_signal_emitted: float = 0.0
    last_signal_received: float = 0.0
    last_signal_dir_x: float = 0.0
    last_signal_dir_y: float = 0.0
    last_signal_emit_suppressed: bool = False
    comm_energy_spent_total: float = 0.0
    _pending_signal_emit: float = field(default=0.0, repr=False, compare=False)
    _lazy_neural_state: object = field(default=None, repr=False, compare=False)

    @classmethod
    def create(
        cls,
        org_id: int,
        x: float,
        y: float,
        genome: Genome,
        energy: float,
        generation: int = 1,
        parent_ids: tuple[int, ...] = (),
        lineage_id: int | None = None,
        strain_id: str = "default",
        explore_angle: float = 0.0,
        mutations_from_parent: int = 0,
        neural_cfg: NeuralConfig | None = None,
        brain_mode: str = "rule_based",
        trail_length: int = 16,
        initial_biomass: float | None = None,
        morphology_cfg: MorphologyConfig | None = None,
        comm_cfg: CommunicationConfig | None = None,
    ) -> "Organism":
        """Construct an organism with expressed phenotype and strict neural brain initialization."""
        phen = express_phenotype(genome, morphology_cfg=morphology_cfg)
        brain: NeuralBrain | None = None
        if brain_mode == "neural":
            if genome.neural_weights is None or neural_cfg is None:
                raise ValueError(
                    f"Organism {org_id} created in neural mode without neural_weights or neural_cfg"
                )
            brain = NeuralBrain.from_flat_weights(
                genome.neural_weights,
                neural_cfg,
                connection_mask=genome.neural_mask,
                comm_cfg=comm_cfg,
            )

        clamped_energy = float(min(max(0.0, energy), phen.max_energy))
        biomass = (
            float(min(phen.biomass_energy, max(0.5, initial_biomass)))
            if initial_biomass is not None
            else phen.biomass_energy
        )
        trail: deque[tuple[float, float]] = deque(maxlen=max(0, trail_length))
        if trail_length > 0:
            trail.append((round(float(x), 1), round(float(y), 1)))

        return cls(
            id=org_id,
            x=float(x),
            y=float(y),
            vx=0.0,
            vy=0.0,
            energy=clamped_energy,
            health=phen.max_health,
            biomass_energy=biomass,
            genome=genome,
            phenotype=phen,
            generation=generation,
            parent_ids=parent_ids,
            lineage_id=lineage_id if lineage_id is not None else org_id,
            strain_id=strain_id,
            explore_angle=explore_angle,
            mutations_from_parent=mutations_from_parent,
            trail=trail,
            brain=brain,
        )

    def record_trail_point(self, max_len: int) -> None:
        """Append current coordinates if trail tracking is enabled."""
        if max_len <= 0:
            if self.trail:
                self.trail.clear()
            return
        if self.trail.maxlen != max_len:
            self.trail = deque(self.trail, maxlen=max_len)
        self.trail.append((round(self.x, 1), round(self.y, 1)))

    def to_render_dict(self) -> dict:
        """Compact state + morphology representation for real-time Canvas rendering."""
        d = {
            "id": self.id,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "vx": round(self.vx, 2),
            "vy": round(self.vy, 2),
            "r": round(self.phenotype.body_radius, 2),
            "role": self.phenotype.role,
            "strain": self.strain_id,
            "e": round(self.energy, 1),
            "me": round(self.phenotype.max_energy, 1),
            "h": round(self.health, 1),
            "mh": round(self.phenotype.max_health, 1),
            "age": self.age,
            "gen": self.generation,
            "lin": self.lineage_id,
            "st": self.behavior_state,
            "inf": self.infected,
            "vr": round(self.phenotype.vision_radius, 1),
            "spd": round(self.phenotype.max_speed, 2),
            "shp": self.phenotype.body_shape,
            "elg": round(self.phenotype.elongation, 2),
            "cr": round(self.phenotype.sensory_crest_scale, 2),
            "jaw": round(self.phenotype.jaw_scale, 2),
            "fin": round(self.phenotype.fin_scale, 2),
            "arm": round(self.phenotype.armor_reduction, 2),
            "hue": round(self.genome.pattern_hue, 1),
            "trl": [list(pt) for pt in self.trail],
        }
        if self.phenotype.morphology_enabled:
            d["morph_on"] = True
            d["oc"] = round(self.phenotype.ocular_crest, 3)
            d["ch"] = round(self.phenotype.chitin_shell, 3)
            d["th"] = round(self.phenotype.thermal_mantle, 3)
        if self.genome.communication is not None:
            d["comm_on"] = True
            if self.last_signal_emitted > 0.0:
                d["em"] = round(self.last_signal_emitted, 3)
            if self.last_signal_received > 0.0:
                d["rc"] = round(self.last_signal_received, 3)
                d["rx"] = round(self.last_signal_dir_x, 3)
                d["ry"] = round(self.last_signal_dir_y, 3)
        return d

    def to_inspector_dict(
        self,
        *,
        effective_illumination: float | None = None,
        morphology_cfg: MorphologyConfig | None = None,
        lineage_morphology: dict | None = None,
        comm_cfg: CommunicationConfig | None = None,
    ) -> dict:
        """Detailed organism telemetry for the Organism Inspector and side-by-side comparison."""
        if getattr(self, "_lazy_neural_state", None) is not None:
            from .kernel.neural_batch import materialize_lazy_neural_telemetry

            materialize_lazy_neural_telemetry([self])
        illum = 1.0 if effective_illumination is None else float(effective_illumination)
        eff_vision = compute_effective_vision(
            self.phenotype.vision_radius,
            self.genome.morphology,
            illum,
            morphology_cfg,
        )
        low_light_factor = (
            compute_ocular_low_light_factor(illum, morphology_cfg)
            if (morphology_cfg is not None and morphology_cfg.enabled and self.phenotype.morphology_enabled)
            else 0.0
        )
        morph_payload = {
            "enabled": bool(self.phenotype.morphology_enabled),
            "genotype": (
                self.genome.morphology.to_dict() if self.genome.morphology is not None else None
            ),
            "phenotype": {
                "ocular_crest": round(self.phenotype.ocular_crest, 4),
                "chitin_shell": round(self.phenotype.chitin_shell, 4),
                "thermal_mantle": round(self.phenotype.thermal_mantle, 4),
                "base_armor_reduction": round(self.phenotype.base_armor_reduction, 4),
                "chitin_armor_bonus": round(self.phenotype.chitin_armor_bonus, 4),
                "effective_armor_reduction": round(self.phenotype.armor_reduction, 4),
                "chitin_speed_penalty_fraction": round(self.phenotype.chitin_speed_penalty_fraction, 4),
                "effective_max_speed": round(self.phenotype.max_speed, 4),
                "chitin_move_cost_multiplier": round(self.phenotype.chitin_move_cost_multiplier, 4),
                "effective_move_cost_factor": round(self.phenotype.movement_cost_factor, 5),
                "mantle_tolerance_bonus": round(self.phenotype.mantle_tolerance_bonus, 3),
                "effective_thermal_tolerance_width": round(self.phenotype.thermal_tolerance_width, 3),
                "ocular_maintenance_cost": round(self.phenotype.ocular_maintenance_cost, 5),
                "chitin_maintenance_cost": round(self.phenotype.chitin_maintenance_cost, 5),
                "mantle_maintenance_cost": round(self.phenotype.mantle_maintenance_cost, 5),
                "total_maintenance_cost": round(self.phenotype.morphology_maintenance_cost, 5),
            },
            "environmental": {
                "effective_illumination": round(illum, 4),
                "low_light_activation": round(low_light_factor, 4),
                "base_vision_radius": round(self.phenotype.vision_radius, 2),
                "effective_vision_radius": round(eff_vision, 2),
                "ocular_vision_bonus": round(max(0.0, eff_vision - self.phenotype.vision_radius), 2),
            },
            "lineage_history": lineage_morphology,
        }
        comm_enabled = bool(comm_cfg is not None and comm_cfg.enabled)
        comm_supported = bool(
            comm_enabled
            and self.brain is not None
            and self.policy_override != "canonical_rule_based"
            and self.genome.communication is not None
        )
        comm_eff_radius = (
            float(comm_cfg.transmission_radius) * (0.25 + 0.75 * self.genome.communication.range_investment)
            if (comm_cfg is not None and self.genome.communication is not None)
            else 0.0
        )
        comm_payload = {
            "enabled": comm_enabled,
            "reception_enabled": bool(comm_cfg.reception_enabled) if comm_cfg is not None else False,
            "supported": comm_supported,
            "genotype": (
                self.genome.communication.to_dict() if self.genome.communication is not None else None
            ),
            "effective_radius": round(comm_eff_radius, 2),
            "current_emission_intensity": round(float(self.last_signal_emitted), 4),
            "last_signal_emitted": round(float(self.last_signal_emitted), 4),
            "emit_suppressed": bool(self.last_signal_emit_suppressed),
            "signals_emitted_count": int(self.signals_emitted_count),
            "received_signal_intensity": round(float(self.last_signal_received), 4),
            "received_dir_x": round(float(self.last_signal_dir_x), 4),
            "received_dir_y": round(float(self.last_signal_dir_y), 4),
            "signals_received_count": int(self.signals_received_count),
            "comm_energy_spent_total": round(float(self.comm_energy_spent_total), 4),
        }
        return {
            "id": self.id,
            "alive": self.alive,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "vx": round(self.vx, 3),
            "vy": round(self.vy, 3),
            "energy": round(self.energy, 2),
            "max_energy": round(self.phenotype.max_energy, 2),
            "biomass_energy": round(self.biomass_energy, 2),
            "adult_biomass_energy": round(self.phenotype.biomass_energy, 2),
            "health": round(self.health, 2),
            "max_health": round(self.phenotype.max_health, 2),
            "age": self.age,
            "max_age": self.phenotype.max_age,
            "generation": self.generation,
            "parent_ids": list(self.parent_ids),
            "lineage_id": self.lineage_id,
            "strain_id": self.strain_id,
            "offspring_count": self.offspring_count,
            "behavior_state": self.behavior_state,
            "role": self.phenotype.role,
            "infected": self.infected,
            "infection_ticks": self.infection_ticks,
            "kills": self.kills,
            "food_eaten": self.food_eaten,
            "energy_gained_total": round(self.energy_gained_total, 2),
            "energy_spent_total": round(self.energy_spent_total, 2),
            "distance_traveled": round(self.distance_traveled, 1),
            "mutations_from_parent": self.mutations_from_parent,
            "cause_of_death": self.cause_of_death,
            "death_tick": self.death_tick,
            "reproduction_cooldown": self.reproduction_cooldown,
            "trail": list(self.trail),
            "memory_food": (
                {
                    "x": round(self.memory_food_x, 1),
                    "y": round(self.memory_food_y, 1),
                    "strength": round(self.memory_food_strength, 2),
                }
                if self.memory_food_x is not None and self.memory_food_y is not None
                else None
            ),
            "genome": self.genome.to_dict(),
            "morphology": morph_payload,
            "communication": comm_payload,
            "phenotype": {
                "role": self.phenotype.role,
                "body_shape": self.phenotype.body_shape,
                "elongation": round(self.phenotype.elongation, 3),
                "armor_reduction": round(self.phenotype.armor_reduction, 3),
                "biomass_energy": round(self.phenotype.biomass_energy, 2),
                "sensory_crest_scale": round(self.phenotype.sensory_crest_scale, 3),
                "jaw_scale": round(self.phenotype.jaw_scale, 3),
                "fin_scale": round(self.phenotype.fin_scale, 3),
                "max_speed": round(self.phenotype.max_speed, 3),
                "acceleration": round(self.phenotype.acceleration, 3),
                "vision_radius": round(self.phenotype.vision_radius, 2),
                "body_radius": round(self.phenotype.body_radius, 2),
                "max_energy": round(self.phenotype.max_energy, 2),
                "max_health": round(self.phenotype.max_health, 2),
                "max_age": self.phenotype.max_age,
                "reproduction_energy_threshold": round(
                    self.phenotype.reproduction_energy_threshold, 2
                ),
                "bite_damage": round(self.phenotype.bite_damage, 2),
                "plant_efficiency": round(self.phenotype.plant_efficiency, 3),
                "meat_efficiency": round(self.phenotype.meat_efficiency, 3),
                "metabolic_cost_base": round(self.phenotype.metabolic_cost_base, 4),
                "thermal_optimum": round(self.phenotype.thermal_optimum, 2),
                "thermal_tolerance_width": round(self.phenotype.thermal_tolerance_width, 2),
            },
            "neural_inputs": self.last_neural_inputs,
            "neural_hidden": self.last_neural_hidden,
            "neural_outputs": self.last_neural_outputs,
            "internal_memory": self.last_internal_memory,
            "neural_complexity": (
                self.brain.complexity_metrics() if self.brain is not None else None
            ),
        }
