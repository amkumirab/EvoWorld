"""Built-in scientific scenario presets for EvoWorld V2 experiments."""

from __future__ import annotations

from dataclasses import dataclass

from ..engine.config import (
    BehaviorConfig,
    DiseaseConfig,
    CommunicationConfig,
    EchoFieldConfig,
    EnvironmentConfig,
    EvolutionConfig,
    MorphologyConfig,
    NeuralConfig,
    SimulationConfig,
    StellarCycleConfig,
    WorldConfig,
)


@dataclass(frozen=True)
class ScenarioPreset:
    """Named experimental configuration and scientific hypothesis."""

    id: str
    name: str
    description: str
    hypothesis: str
    recommended_ticks: int
    config: SimulationConfig
    custom_founders_mode: str | None = None


def get_scenario_presets() -> dict[str, ScenarioPreset]:
    """Return all built-in EvoWorld experiment scenarios."""
    presets = [
        ScenarioPreset(
            id="stable_selection",
            name="1. Natural Selection in a Stable Ecosystem",
            description="Balanced trophic ecosystem of herbivores, omnivores, and predators under steady climate and food regeneration.",
            hypothesis="Trade-offs between speed, body size, and vision reach dynamic equilibrium rather than unbounded maximization.",
            recommended_ticks=1500,
            config=SimulationConfig(seed=42),
        ),
        ScenarioPreset(
            id="food_scarcity",
            name="2. Sudden Food Shortage",
            description="Abundant resources until tick 350, followed by a 68% drop in food regeneration and standing crop.",
            hypothesis="Scarcity creates a bottleneck selecting for lower basal metabolic rate and efficient foraging.",
            recommended_ticks=1500,
            config=SimulationConfig(
                seed=42,
                world=WorldConfig(
                    initial_population=100,
                    initial_predators=8,
                    initial_omnivores=12,
                    initial_food=360,
                    max_food=600,
                    food_regeneration_rate=3.0,
                ),
                environment=EnvironmentConfig(scarcity_event_tick=350, scarcity_food_multiplier=0.32),
            ),
        ),
        ScenarioPreset(
            id="predator_introduction",
            name="3. Introduction of Predators",
            description="Pure herbivore ecosystem for the first 300 ticks, followed by sudden release of 18 carnivore predators.",
            hypothesis="Predation pressure shifts prey survival toward higher speed, broader vision, or larger armored body size.",
            recommended_ticks=1500,
            config=SimulationConfig(
                seed=42,
                world=WorldConfig(initial_population=115, initial_predators=0, initial_omnivores=0),
                environment=EnvironmentConfig(predator_intro_tick=300, predator_intro_count=18),
            ),
        ),
        ScenarioPreset(
            id="global_warming",
            name="4. Global Temperature Increase",
            description="Ambient temperature rises continuously (+11°C per 1000 ticks), creating strong thermal selection pressure.",
            hypothesis="Mean genetic temperature_tolerance shifts upward across surviving lineages while unadapted strains decline.",
            recommended_ticks=1800,
            config=SimulationConfig(
                seed=42,
                environment=EnvironmentConfig(
                    base_temperature=18.0,
                    temperature_drift_per_1000_ticks=11.0,
                    seasonal_temp_amplitude=5.0,
                ),
            ),
        ),
        ScenarioPreset(
            id="high_vs_low_mutation",
            name="5. High Mutation Rate Regime",
            description="Elevated mutation probability (0.45) and magnitude (0.24) testing mutational load vs adaptive speed.",
            hypothesis="Very high mutation increases genetic diversity rapidly but can erode well-adapted phenotypes (mutational meltdown risk).",
            recommended_ticks=1400,
            config=SimulationConfig(
                seed=42,
                evolution=EvolutionConfig(mutation_rate=0.45, mutation_strength=0.24),
            ),
        ),
        ScenarioPreset(
            id="disease_outbreak",
            name="6. Disease Outbreak",
            description="A contagious pathogen emerges at tick 250 with local proximity transmission and resistance-dependent survival.",
            hypothesis="Pathogen pressure selects for higher disease_resistance despite its continuous metabolic immune cost.",
            recommended_ticks=1600,
            config=SimulationConfig(
                seed=42,
                disease=DiseaseConfig(
                    enabled=True,
                    outbreak_tick=250,
                    outbreak_count=12,
                    base_infection_probability=0.11,
                    transmission_radius=26.0,
                    mortality_rate_per_tick=0.0035,
                    base_recovery_rate_per_tick=0.011,
                ),
            ),
        ),
        ScenarioPreset(
            id="population_competition",
            name="7. Competing Genetic Populations",
            description="Two distinct founder strains (Swift-Small strain_a vs Armored-Large strain_b) compete alongside predators.",
            hypothesis="Resource density and predation pressure determine which life-history strategy persists or dominates.",
            recommended_ticks=1500,
            config=SimulationConfig(
                seed=42,
                world=WorldConfig(initial_population=90, initial_predators=8, initial_omnivores=0),
            ),
            custom_founders_mode="competition",
        ),
        ScenarioPreset(
            id="rule_vs_neural",
            name="8. Evolved Neural Brains (Neuroevolution)",
            description="Organisms use an inheritable, mutable 18-12-6 NumPy neural network evolved solely via natural selection.",
            hypothesis="Over generations, neural wiring evolves foraging and threat-avoidance behavior without reward engineering.",
            recommended_ticks=1600,
            config=SimulationConfig(
                seed=42,
                behavior=BehaviorConfig(brain_mode="neural"),
                evolution=EvolutionConfig(mutation_rate=0.22, mutation_strength=0.14),
            ),
        ),
        ScenarioPreset(
            id="dying_star_echoes",
            name="9. Echoes of Extinction: The Dying Star",
            description="Alien biosphere under recurring Awakening, Eclipse, Collapse, and Rebirth stellar regimes coupled with persistent Echo Field mortality traces.",
            hypothesis="Recurring resource and thermal shifts sculpt spatial Echo memory corridors that reshape post-Collapse lineage recovery.",
            recommended_ticks=1500,
            config=SimulationConfig(
                seed=42,
                world=WorldConfig(
                    initial_population=80,
                    initial_predators=8,
                    initial_omnivores=12,
                    carrying_capacity_soft=320,
                    max_population=520,
                    initial_food=240,
                    max_food=520,
                    food_regeneration_rate=2.4,
                ),
                environment=EnvironmentConfig(
                    terrain_enabled=True,
                    water_coverage=0.14,
                    fertile_coverage=0.22,
                    hazard_coverage=0.06,
                    base_temperature=17.5,
                    temperature_variance=8.5,
                    seasonal_temp_amplitude=5.5,
                ),
                behavior=BehaviorConfig(brain_mode="neural"),
                neural=NeuralConfig(
                    architecture="recurrent",
                    init_mode="behavior_informed",
                    memory_size=2,
                    connection_evolution=True,
                    sensory_mode="standard",
                    input_size=18,
                    hidden_size=12,
                    output_size=6,
                ),
                echo_field=EchoFieldConfig(
                    enabled=True,
                    deposit_weight=1.1,
                    decay_rate=0.012,
                    diffusion_rate=0.05,
                    regeneration_bias=1.8,
                    max_intensity=25.0,
                ),
                stellar_cycle=StellarCycleConfig(enabled=True),
            ),
        ),
        ScenarioPreset(
            id="echoes_living_forms",
            name="10. Echoes: The Living Forms",
            description="Complete Echoes of Extinction world uniting Echo Field memory, recurring Dying Star regimes, and heritable morphological organs (Ocular Crest, Chitin Shell, Thermal Mantle).",
            hypothesis="Low-light Collapse eras and predation/thermal trade-offs selectively reshape Ocular Crest, Chitin Shell, and Thermal Mantle distributions across lineages without scripted fitness rules.",
            recommended_ticks=1500,
            config=SimulationConfig(
                seed=1042,
                world=WorldConfig(
                    initial_population=80,
                    initial_predators=8,
                    initial_omnivores=12,
                    carrying_capacity_soft=320,
                    max_population=520,
                    initial_food=240,
                    max_food=520,
                    food_regeneration_rate=2.4,
                ),
                environment=EnvironmentConfig(
                    terrain_enabled=True,
                    water_coverage=0.14,
                    fertile_coverage=0.22,
                    hazard_coverage=0.06,
                    base_temperature=17.5,
                    temperature_variance=8.5,
                    seasonal_temp_amplitude=5.5,
                ),
                behavior=BehaviorConfig(brain_mode="neural"),
                neural=NeuralConfig(
                    architecture="recurrent",
                    init_mode="behavior_informed",
                    memory_size=2,
                    connection_evolution=True,
                    sensory_mode="standard",
                    input_size=18,
                    hidden_size=12,
                    output_size=6,
                ),
                echo_field=EchoFieldConfig(
                    enabled=True,
                    deposit_weight=1.1,
                    decay_rate=0.012,
                    diffusion_rate=0.05,
                    regeneration_bias=1.8,
                    max_intensity=25.0,
                ),
                stellar_cycle=StellarCycleConfig(enabled=True),
                morphology=MorphologyConfig(
                    enabled=True,
                    frozen=False,
                    init_mode="balanced_variation",
                    init_mean=0.28,
                    init_std=0.14,
                ),
            ),
        ),
        ScenarioPreset(
            id="echoes_first_language",
            name="11. Echoes: The First Language",
            description="Complete Echoes of Extinction world combining Echo Field memory, Dying Star cycles, Living Morphology, Recurrent Neuroevolution, and optional single-channel local pulse communication.",
            hypothesis="When emission and reception carry real metabolic costs and carry zero pre-assigned semantic tags, evolving lineages selectively tune signal emission and receiver gain only if local signaling yields net ecological survival advantages.",
            recommended_ticks=1500,
            config=SimulationConfig(
                seed=2042,
                world=WorldConfig(
                    initial_population=80,
                    initial_predators=8,
                    initial_omnivores=12,
                    carrying_capacity_soft=320,
                    max_population=520,
                    initial_food=240,
                    max_food=520,
                    food_regeneration_rate=2.4,
                ),
                environment=EnvironmentConfig(
                    terrain_enabled=True,
                    water_coverage=0.14,
                    fertile_coverage=0.22,
                    hazard_coverage=0.06,
                    base_temperature=17.5,
                    temperature_variance=8.5,
                    seasonal_temp_amplitude=5.5,
                ),
                behavior=BehaviorConfig(brain_mode="neural"),
                neural=NeuralConfig(
                    architecture="recurrent",
                    init_mode="behavior_informed",
                    memory_size=2,
                    connection_evolution=True,
                    sensory_mode="standard",
                    input_size=18,
                    hidden_size=12,
                    output_size=6,
                ),
                echo_field=EchoFieldConfig(
                    enabled=True,
                    deposit_weight=1.1,
                    decay_rate=0.012,
                    diffusion_rate=0.05,
                    regeneration_bias=1.8,
                    max_intensity=25.0,
                ),
                stellar_cycle=StellarCycleConfig(enabled=True),
                morphology=MorphologyConfig(
                    enabled=True,
                    frozen=False,
                    init_mode="balanced_variation",
                    init_mean=0.28,
                    init_std=0.14,
                ),
                communication=CommunicationConfig(
                    enabled=True,
                    reception_enabled=True,
                    frozen=False,
                    transmission_radius=120.0,
                    signal_duration_ticks=4,
                    max_intensity=1.0,
                    attenuation_power=1.5,
                    emission_threshold=0.5,
                    emission_energy_cost=0.12,
                    sensory_maintenance_cost=0.015,
                    max_active_signals=400,
                    init_gain_mean=1.0,
                    init_gain_std=0.2,
                ),
            ),
        ),
    ]
    return {p.id: p for p in presets}
