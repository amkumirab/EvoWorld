"""EvoWorld V2 validated simulation configuration models and parameter scope classification."""

from __future__ import annotations

from typing import Literal
import math
from pydantic import BaseModel, Field, model_validator

SUPPORTED_NEURAL_INPUTS = 18
EXTENDED_NEURAL_INPUTS = 24
SUPPORTED_NEURAL_OUTPUTS = 6


class WorldConfig(BaseModel):
    """Spatial, resource, and population capacity parameters for the 2D world."""

    width: float = Field(default=1600.0, ge=200.0, le=10000.0)
    height: float = Field(default=1000.0, ge=200.0, le=10000.0)
    grid_cell_size: float = Field(default=60.0, ge=20.0, le=300.0)
    initial_population: int = Field(default=90, ge=0, le=5000)
    initial_predators: int = Field(default=12, ge=0, le=2000)
    initial_omnivores: int = Field(default=18, ge=0, le=2000)
    max_population: int = Field(default=800, ge=10, le=10000)
    carrying_capacity_soft: int = Field(default=500, ge=10, le=10000)
    initial_food: int = Field(default=260, ge=0, le=10000)
    max_food: int = Field(default=520, ge=0, le=20000)
    food_regeneration_rate: float = Field(default=2.4, ge=0.0, le=100.0)
    food_energy_value: float = Field(default=32.0, ge=1.0, le=300.0)
    carnivore_predation_efficiency: float = Field(default=0.78, ge=0.1, le=1.0)
    carrion_enabled: bool = Field(default=True)

    @model_validator(mode="after")
    def check_population_bounds(self) -> "WorldConfig":
        total_init = self.initial_population + self.initial_predators + self.initial_omnivores
        if total_init > self.max_population:
            raise ValueError(
                f"Total initial organisms ({total_init}) exceeds max_population ({self.max_population})"
            )
        if self.carrying_capacity_soft > self.max_population:
            raise ValueError(
                f"carrying_capacity_soft ({self.carrying_capacity_soft}) cannot exceed max_population ({self.max_population})"
            )
        if self.initial_food > self.max_food:
            raise ValueError(
                f"initial_food ({self.initial_food}) cannot exceed max_food ({self.max_food})"
            )
        return self


class EvolutionConfig(BaseModel):
    """Genetics, inheritance, mutation, and reproduction parameters."""

    reproduction_mode: Literal["asexual", "sexual", "hybrid"] = Field(default="asexual")
    mutation_rate: float = Field(default=0.18, ge=0.0, le=1.0)
    mutation_strength: float = Field(default=0.12, ge=0.0, le=1.0)
    neural_mutation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    neural_mutation_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    connection_mutation_rate: float = Field(default=0.03, ge=0.0, le=1.0)
    crossover_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    maturity_age: int = Field(default=120, ge=10, le=2000)
    reproduction_cooldown: int = Field(default=90, ge=5, le=2000)
    reproduction_overhead_cost: float = Field(default=6.0, ge=0.0, le=100.0)
    mate_search_radius_multiplier: float = Field(default=1.0, ge=0.2, le=2.0)

    def effective_neural_mutation_rate(self) -> float:
        return self.mutation_rate if self.neural_mutation_rate is None else self.neural_mutation_rate

    def effective_neural_mutation_strength(self) -> float:
        return self.mutation_strength if self.neural_mutation_strength is None else self.neural_mutation_strength


class EnvironmentConfig(BaseModel):
    """Terrain, climate, day/night, seasonal cycles, and dynamic shifts."""

    terrain_enabled: bool = Field(default=True)
    water_coverage: float = Field(default=0.09, ge=0.0, le=0.45)
    fertile_coverage: float = Field(default=0.24, ge=0.0, le=0.6)
    hazard_coverage: float = Field(default=0.03, ge=0.0, le=0.3)
    base_temperature: float = Field(default=20.0, ge=-20.0, le=55.0)
    temperature_variance: float = Field(default=8.0, ge=0.0, le=35.0)
    day_night_cycle_enabled: bool = Field(default=True)
    day_length_ticks: int = Field(default=400, ge=40, le=10000)
    seasonal_cycle_enabled: bool = Field(default=True)
    season_length_ticks: int = Field(default=2400, ge=100, le=50000)
    seasonal_temp_amplitude: float = Field(default=7.5, ge=0.0, le=25.0)
    temperature_drift_per_1000_ticks: float = Field(default=0.0, ge=-15.0, le=15.0)
    scarcity_event_tick: int | None = Field(default=None, ge=1)
    scarcity_food_multiplier: float = Field(default=0.35, ge=0.0, le=2.0)
    predator_intro_tick: int | None = Field(default=None, ge=1)
    predator_intro_count: int = Field(default=0, ge=0, le=500)


class DiseaseConfig(BaseModel):
    """Experimental pathogen transmission, recovery, and mortality settings."""

    enabled: bool = Field(default=False)
    initial_infected: int = Field(default=0, ge=0, le=1000)
    outbreak_tick: int | None = Field(default=None, ge=1)
    outbreak_count: int = Field(default=8, ge=0, le=500)
    base_infection_probability: float = Field(default=0.08, ge=0.0, le=1.0)
    transmission_radius: float = Field(default=22.0, ge=2.0, le=150.0)
    energy_drain_per_tick: float = Field(default=0.18, ge=0.0, le=5.0)
    mortality_rate_per_tick: float = Field(default=0.0025, ge=0.0, le=0.5)
    base_recovery_rate_per_tick: float = Field(default=0.012, ge=0.0, le=1.0)


class BehaviorConfig(BaseModel):
    """Sensory, movement, social grouping, memory, and territorial behavior rules."""

    brain_mode: Literal["rule_based", "neural"] = Field(default="rule_based")
    enable_grouping: bool = Field(default=False)
    enable_territoriality: bool = Field(default=False)
    enable_food_memory: bool = Field(default=True)
    max_acceleration: float = Field(default=0.45, ge=0.05, le=5.0)
    drag: float = Field(default=0.88, ge=0.1, le=0.99)
    rest_energy_discount: float = Field(default=0.55, ge=0.1, le=1.0)


class NeuralConfig(BaseModel):
    """Lightweight NumPy MLP/Elman-RNN parameters when brain_mode == 'neural'.

    `sensory_mode='standard'` uses 18 local sensory inputs; `'extended'` uses 24
    inputs (adding directional hazard feelers, food memory vector, crowding, and
    reproduction readiness). `architecture='recurrent'` enables Elman hidden
    recurrence across ticks, `memory_size > 0` adds persistent internal memory
    slots, and `connection_evolution` enables evolvable binary synapse masks.
    """

    input_size: int = Field(default=SUPPORTED_NEURAL_INPUTS)
    hidden_size: int = Field(default=12, ge=4, le=64)
    output_size: int = Field(default=SUPPORTED_NEURAL_OUTPUTS)
    architecture: Literal["feedforward", "recurrent"] = Field(default="feedforward")
    sensory_mode: Literal["standard", "extended"] = Field(default="standard")
    motor_mode: Literal["cartesian", "heading_turn"] = Field(default="cartesian")
    memory_size: int = Field(default=0, ge=0, le=6)
    connection_evolution: bool = Field(default=False)
    initial_connection_density: float = Field(default=0.85, ge=0.2, le=1.0)
    init_mode: Literal["random", "behavior_informed"] = Field(default="random")
    weight_init_std: float = Field(default=0.5, ge=0.05, le=2.0)
    neural_metabolic_cost: float = Field(default=0.008, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def validate_io_dimensions(self) -> "NeuralConfig":
        if self.sensory_mode == "extended" and "input_size" not in self.model_fields_set:
            self.input_size = EXTENDED_NEURAL_INPUTS
        elif (
            self.input_size == EXTENDED_NEURAL_INPUTS
            and "input_size" in self.model_fields_set
            and "sensory_mode" not in self.model_fields_set
        ):
            self.sensory_mode = "extended"

        expected_in = (
            EXTENDED_NEURAL_INPUTS
            if self.sensory_mode == "extended"
            else SUPPORTED_NEURAL_INPUTS
        )
        if self.input_size != expected_in:
            raise ValueError(
                f"Unsupported neural input_size={self.input_size} for sensory_mode='{self.sensory_mode}'; "
                f"expected {expected_in}."
            )
        if self.output_size != SUPPORTED_NEURAL_OUTPUTS:
            raise ValueError(
                f"Unsupported neural output_size={self.output_size}; "
                f"must equal {SUPPORTED_NEURAL_OUTPUTS} matching motor vector."
            )
        return self


class AnalyticsConfig(BaseModel):
    """Sampling rates and memory bounds for recorded telemetry."""

    sample_interval_ticks: int = Field(default=10, ge=1, le=500)
    max_history_points: int = Field(default=1200, ge=50, le=20000)
    max_dead_records: int = Field(default=3000, ge=50, le=50000)
    species_cluster_threshold: float = Field(default=0.42, ge=0.05, le=2.0)
    trail_length: int = Field(default=16, ge=0, le=60)
    archive_representative_per_gen: int = Field(default=6, ge=1, le=20)
    archive_elite_per_gen: int = Field(default=2, ge=0, le=6)


class EchoFieldConfig(BaseModel):
    """P1-A persistent spatial ecological-memory layer (disabled by default)."""

    enabled: bool = False
    deposit_weight: float = Field(default=1.0, ge=0.0, le=25.0)
    decay_rate: float = Field(default=0.015, ge=0.0, le=0.5)
    diffusion_rate: float = Field(default=0.05, ge=0.0, le=0.2)
    regeneration_bias: float = Field(default=1.5, ge=0.0, le=20.0)
    max_intensity: float = Field(default=25.0, ge=0.1, le=500.0)


StellarEraName = Literal["awakening", "eclipse", "collapse", "rebirth"]


class StellarEraProfile(BaseModel):
    """Quantitative environmental forcing parameters for one Dying Star regime."""

    duration_ticks: int = Field(default=280, ge=20, le=100000)
    irradiance_multiplier: float = Field(default=1.0, ge=0.05, le=3.0)
    temperature_offset: float = Field(default=0.0, ge=-30.0, le=30.0)
    productivity_multiplier: float = Field(default=1.0, ge=0.05, le=4.0)

    @model_validator(mode="after")
    def validate_finite_fields(self) -> "StellarEraProfile":
        for name in ("irradiance_multiplier", "temperature_offset", "productivity_multiplier"):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"Non-finite stellar profile parameter '{name}': {val}")
        return self


def default_era_profiles() -> dict[StellarEraName, StellarEraProfile]:
    """Documented provisional Dying Star regime defaults."""
    return {
        "awakening": StellarEraProfile(
            duration_ticks=320,
            irradiance_multiplier=1.18,
            temperature_offset=2.5,
            productivity_multiplier=1.22,
        ),
        "eclipse": StellarEraProfile(
            duration_ticks=260,
            irradiance_multiplier=0.58,
            temperature_offset=-5.0,
            productivity_multiplier=0.72,
        ),
        "collapse": StellarEraProfile(
            duration_ticks=200,
            irradiance_multiplier=0.35,
            temperature_offset=-8.5,
            productivity_multiplier=0.38,
        ),
        "rebirth": StellarEraProfile(
            duration_ticks=280,
            irradiance_multiplier=0.95,
            temperature_offset=0.5,
            productivity_multiplier=1.08,
        ),
    }


class StellarCycleConfig(BaseModel):
    """P1-B recurring long-timescale stellar regime configuration (disabled by default)."""

    enabled: bool = False
    schedule_seed: int = Field(default=1042, ge=0, le=2_147_483_647)
    repeat_sequence: bool = True
    era_order: list[StellarEraName] = Field(
        default_factory=lambda: ["awakening", "eclipse", "collapse", "rebirth"]
    )
    duration_variation_fraction: float = Field(default=0.08, ge=0.0, le=0.5)
    transition_fraction: float = Field(default=0.22, ge=0.0, le=0.49)
    era_profiles: dict[StellarEraName, StellarEraProfile] = Field(
        default_factory=default_era_profiles
    )

    @model_validator(mode="after")
    def validate_stellar_cycle(self) -> "StellarCycleConfig":
        if not self.era_order:
            raise ValueError("stellar_cycle.era_order must contain at least one era")
        for era in self.era_order:
            if era not in self.era_profiles:
                raise ValueError(f"stellar_cycle.era_profiles missing specification for era '{era}'")
        if not math.isfinite(float(self.duration_variation_fraction)):
            raise ValueError("duration_variation_fraction must be finite")
        if not math.isfinite(float(self.transition_fraction)):
            raise ValueError("transition_fraction must be finite")
        return self


MorphologyInitMode = Literal["zero", "balanced_variation", "uniform"]


class MorphologyConfig(BaseModel):
    """P1-C heritable functional morphology subsystem (disabled by default)."""

    enabled: bool = False
    frozen: bool = False
    init_mode: MorphologyInitMode = "balanced_variation"
    init_mean: float = Field(default=0.28, ge=0.0, le=1.0)
    init_std: float = Field(default=0.14, ge=0.0, le=0.5)
    mutation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mutation_strength: float | None = Field(default=None, ge=0.0, le=0.8)

    # Ocular Crest (Photoreceptor investment -> low-light sensing gain vs maintenance cost)
    ocular_vision_bonus_max: float = Field(default=0.45, ge=0.0, le=1.2)
    ocular_low_light_midpoint: float = Field(default=0.55, ge=0.1, le=1.5)
    ocular_maintenance_cost: float = Field(default=0.055, ge=0.0, le=0.5)

    # Chitin Shell (Carapace investment -> bounded armor mitigation vs speed/kinetic/maintenance penalties)
    chitin_armor_bonus_max: float = Field(default=0.30, ge=0.0, le=0.55)
    chitin_speed_penalty_max: float = Field(default=0.22, ge=0.0, le=0.50)
    chitin_movement_cost_max: float = Field(default=0.28, ge=0.0, le=1.0)
    chitin_maintenance_cost: float = Field(default=0.065, ge=0.0, le=0.5)

    # Thermal Mantle (Thermal insulation -> bounded thermal tolerance extension vs maintenance cost)
    mantle_tolerance_bonus_max: float = Field(default=9.0, ge=0.0, le=20.0)
    mantle_maintenance_cost: float = Field(default=0.055, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def validate_finite_morphology_fields(self) -> "MorphologyConfig":
        for name in (
            "init_mean",
            "init_std",
            "ocular_vision_bonus_max",
            "ocular_low_light_midpoint",
            "ocular_maintenance_cost",
            "chitin_armor_bonus_max",
            "chitin_speed_penalty_max",
            "chitin_movement_cost_max",
            "chitin_maintenance_cost",
            "mantle_tolerance_bonus_max",
            "mantle_maintenance_cost",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"Non-finite morphology parameter '{name}': {val}")
        for opt_name in ("mutation_rate", "mutation_strength"):
            opt_val = getattr(self, opt_name)
            if opt_val is not None and not math.isfinite(float(opt_val)):
                raise ValueError(f"Non-finite morphology parameter '{opt_name}': {opt_val}")
        return self

    def effective_mutation_rate(self, default_rate: float) -> float:
        if self.frozen:
            return 0.0
        return float(default_rate if self.mutation_rate is None else self.mutation_rate)

    def effective_mutation_strength(self, default_strength: float) -> float:
        if self.frozen:
            return 0.0
        return float(default_strength if self.mutation_strength is None else self.mutation_strength)


class CommunicationConfig(BaseModel):
    """P2-A optional single-channel local pulse communication subsystem (disabled by default)."""

    enabled: bool = False
    reception_enabled: bool = True
    max_intensity: float = Field(default=1.0, ge=0.05, le=2.0)
    transmission_radius: float = Field(default=140.0, ge=20.0, le=500.0)
    attenuation_power: float = Field(default=1.5, ge=0.5, le=3.5)
    signal_duration_ticks: int = Field(default=3, ge=1, le=20)
    emission_energy_cost: float = Field(default=0.22, ge=0.0, le=5.0)
    sensory_maintenance_cost: float = Field(default=0.015, ge=0.0, le=0.5)
    emission_threshold: float = Field(default=0.45, ge=0.0, le=0.95)
    max_active_signals: int = Field(default=1500, ge=50, le=10000)
    init_gain_mean: float = Field(default=1.0, ge=0.0, le=2.0)
    init_gain_std: float = Field(default=0.25, ge=0.0, le=1.0)
    mutation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mutation_strength: float | None = Field(default=None, ge=0.0, le=0.8)
    frozen: bool = False

    @model_validator(mode="after")
    def validate_finite_communication_fields(self) -> "CommunicationConfig":
        for name in (
            "max_intensity",
            "transmission_radius",
            "attenuation_power",
            "emission_energy_cost",
            "sensory_maintenance_cost",
            "emission_threshold",
            "init_gain_mean",
            "init_gain_std",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"Non-finite communication parameter '{name}': {val}")
        for opt_name in ("mutation_rate", "mutation_strength"):
            opt_val = getattr(self, opt_name)
            if opt_val is not None and not math.isfinite(float(opt_val)):
                raise ValueError(f"Non-finite communication parameter '{opt_name}': {opt_val}")
        return self

    def effective_mutation_rate(self, default_rate: float) -> float:
        if self.frozen:
            return 0.0
        return float(default_rate if self.mutation_rate is None else self.mutation_rate)

    def effective_mutation_strength(self, default_strength: float) -> float:
        if self.frozen:
            return 0.0
        return float(default_strength if self.mutation_strength is None else self.mutation_strength)


def effective_neural_dims(
    neural_cfg: NeuralConfig,
    comm_cfg: CommunicationConfig | None = None,
) -> tuple[int, int, str]:
    """Return effective `(input_size, output_size, controller_version)` without mutating core NeuralConfig."""
    if comm_cfg is not None and comm_cfg.enabled:
        return (neural_cfg.input_size + 3, neural_cfg.output_size + 1, "comm_ext_v1")
    return (neural_cfg.input_size, neural_cfg.output_size, "core_v1")


class SimulationConfig(BaseModel):
    """Root configuration for an EvoWorld simulation instance."""

    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    fixed_dt: float = Field(default=1.0, ge=0.1, le=5.0)
    world: WorldConfig = Field(default_factory=WorldConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    disease: DiseaseConfig = Field(default_factory=DiseaseConfig)
    behavior: BehaviorConfig = Field(default_factory=BehaviorConfig)
    neural: NeuralConfig = Field(default_factory=NeuralConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    echo_field: EchoFieldConfig = Field(default_factory=EchoFieldConfig)
    stellar_cycle: StellarCycleConfig = Field(default_factory=StellarCycleConfig)
    morphology: MorphologyConfig = Field(default_factory=MorphologyConfig)
    communication: CommunicationConfig = Field(default_factory=CommunicationConfig)

    @model_validator(mode="after")
    def validate_communication_controller_support(self) -> "SimulationConfig":
        if self.communication.enabled and self.behavior.brain_mode != "neural":
            raise ValueError(
                "Evolutionary communication requires behavior.brain_mode='neural'; "
                "rule-based communication is unsupported."
            )
        return self


RESET_REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "seed",
        "fixed_dt",
        "world.width",
        "world.height",
        "world.grid_cell_size",
        "world.initial_population",
        "world.initial_predators",
        "world.initial_omnivores",
        "world.initial_food",
        "environment.terrain_enabled",
        "environment.water_coverage",
        "environment.fertile_coverage",
        "environment.hazard_coverage",
        "environment.temperature_variance",
        "behavior.brain_mode",
        "neural.input_size",
        "neural.hidden_size",
        "neural.output_size",
        "neural.architecture",
        "neural.sensory_mode",
        "neural.motor_mode",
        "neural.memory_size",
        "neural.connection_evolution",
        "neural.initial_connection_density",
        "neural.init_mode",
        "neural.weight_init_std",
        "stellar_cycle.enabled",
        "stellar_cycle.schedule_seed",
        "stellar_cycle.repeat_sequence",
        "stellar_cycle.era_order",
        "stellar_cycle.duration_variation_fraction",
        "stellar_cycle.transition_fraction",
        "stellar_cycle.era_profiles",
        "morphology.enabled",
        "morphology.init_mode",
        "morphology.init_mean",
        "morphology.init_std",
        "morphology.ocular_vision_bonus_max",
        "morphology.ocular_low_light_midpoint",
        "morphology.ocular_maintenance_cost",
        "morphology.chitin_armor_bonus_max",
        "morphology.chitin_speed_penalty_max",
        "morphology.chitin_movement_cost_max",
        "morphology.chitin_maintenance_cost",
        "morphology.mantle_tolerance_bonus_max",
        "morphology.mantle_maintenance_cost",
        "communication.enabled",
        "communication.reception_enabled",
        "communication.max_intensity",
        "communication.transmission_radius",
        "communication.attenuation_power",
        "communication.signal_duration_ticks",
        "communication.emission_energy_cost",
        "communication.sensory_maintenance_cost",
        "communication.emission_threshold",
        "communication.max_active_signals",
        "communication.init_gain_mean",
        "communication.init_gain_std",
    }
)

NEXT_TICK_FIELDS: frozenset[str] = frozenset(
    {
        "evolution.reproduction_mode",
        "evolution.maturity_age",
        "evolution.reproduction_cooldown",
        "analytics.sample_interval_ticks",
        "analytics.max_history_points",
        "analytics.max_dead_records",
        "analytics.species_cluster_threshold",
        "analytics.trail_length",
        "analytics.archive_representative_per_gen",
        "analytics.archive_elite_per_gen",
        "echo_field.enabled",
        "echo_field.deposit_weight",
        "echo_field.decay_rate",
        "echo_field.diffusion_rate",
        "echo_field.regeneration_bias",
        "echo_field.max_intensity",
        "morphology.frozen",
        "morphology.mutation_rate",
        "morphology.mutation_strength",
        "communication.frozen",
        "communication.mutation_rate",
        "communication.mutation_strength",
    }
)


def classify_config_changes(
    old: SimulationConfig,
    new: SimulationConfig,
) -> dict[str, list[str]]:
    """Diff two SimulationConfig instances into immediate, next_tick, and reset_required changes."""
    old_d = old.model_dump()
    new_d = new.model_dump()

    immediate: list[str] = []
    next_tick: list[str] = []
    reset_required: list[str] = []

    def _walk(prefix: str, a: object, b: object) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a.keys()) | set(b.keys())):
                path = f"{prefix}.{k}" if prefix else k
                _walk(path, a.get(k), b.get(k))
        elif a != b:
            if prefix in RESET_REQUIRED_FIELDS or prefix.startswith("stellar_cycle."):
                reset_required.append(prefix)
            elif prefix in NEXT_TICK_FIELDS:
                next_tick.append(prefix)
            else:
                immediate.append(prefix)

    _walk("", old_d, new_d)
    return {
        "immediate": immediate,
        "next_tick": next_tick,
        "reset_required": reset_required,
    }


def describe_config_diff(old: SimulationConfig, new: SimulationConfig) -> list[dict[str, object]]:
    """Return exact changed parameter paths with old/new values for controlled comparison manifests."""
    old_d = old.model_dump()
    new_d = new.model_dump()
    diffs: list[dict[str, object]] = []

    def _walk(prefix: str, a: object, b: object) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a.keys()) | set(b.keys())):
                path = f"{prefix}.{k}" if prefix else k
                _walk(path, a.get(k), b.get(k))
        elif a != b:
            diffs.append({"parameter": prefix, "value_a": a, "value_b": b})

    _walk("", old_d, new_d)
    return diffs
