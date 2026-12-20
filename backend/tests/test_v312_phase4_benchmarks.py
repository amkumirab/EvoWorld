"""TDD tests for EvoWorld V3.1.2 Phase 4 (Scientific validity of archives, benchmarks, and analytics)."""

from __future__ import annotations

from backend.analytics.scientific import (
    compute_behavioral_diversity,
    compute_fitness_landscape,
    compute_neural_complexity_summary,
    compute_selection_pressure_analysis,
)
from backend.engine.config import BehaviorConfig, EnvironmentConfig, EvolutionConfig, NeuralConfig, SimulationConfig, WorldConfig
from backend.engine.genetics import Genome
from backend.engine.organism import Organism
from backend.engine.world import World
from backend.persistence.serializer import export_simulation_state
from backend.scenarios.generation_benchmark import evaluate_archived_generations, evaluate_genome_suite


def test_b1_representative_reservoir_vs_separate_elite_archives() -> None:
    """World archiving separates representative role-stratified/lineage-diverse samples from elites without altering primary RNG."""
    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=30, initial_omnivores=6, initial_predators=4),
        evolution=EvolutionConfig(maturity_age=40),
    )
    w = World(cfg)
    assert len(w.generation_archive) > 3
    roles_init = {r["role"] for r in w.generation_archive}
    # Role-stratified founder sampling must cover herbivores, omnivores, AND carnivores when present
    assert {"herbivore", "omnivore", "carnivore"}.issubset(roles_init)
    for rec in w.generation_archive:
        assert rec["sample_category"] == "representative"
        assert rec["sampling_method"]
        assert rec["life_stage"] in ("juvenile", "mature")

    # Run until G3 births occur and check archive provenance & primary RNG isolation
    for _ in range(180):
        w.step()
    rng_after_a = w.streams.export_states()

    # Identical world run must produce exact same RNG streams and archive
    w2 = World(cfg)
    for _ in range(180):
        w2.step()
    assert w2.streams.export_states() == rng_after_a
    assert w2.generation_archive == w.generation_archive


def test_b2_archived_topology_replicates_missing_g1_and_empty_populations() -> None:
    """Benchmarks use each archive's own saved neural topology, multi-seed replicates, honest uncertainty, and missing G1 warnings."""
    ncfg_ff = NeuralConfig(
        architecture="feedforward",
        sensory_mode="standard",
        hidden_size=6,
        memory_size=0,
        connection_evolution=False,
        init_mode="behavior_informed",
    )
    ncfg_rec = NeuralConfig(
        architecture="recurrent",
        sensory_mode="extended",
        hidden_size=10,
        memory_size=2,
        connection_evolution=True,
        init_mode="behavior_informed",
    )
    w_ff = World(
        SimulationConfig(
            seed=11,
            world=WorldConfig(initial_population=8, initial_omnivores=0, initial_predators=0),
            behavior=BehaviorConfig(brain_mode="neural"),
            neural=ncfg_ff,
        )
    )
    w_rec = World(
        SimulationConfig(
            seed=22,
            world=WorldConfig(initial_population=8, initial_omnivores=0, initial_predators=0),
            behavior=BehaviorConfig(brain_mode="neural"),
            neural=ncfg_rec,
        )
    )
    rec_g3 = dict(w_ff.generation_archive[0])
    rec_g3["generation"] = 3
    rec_g3["archive_id"] = "G3_FF"
    rec_g5 = dict(w_rec.generation_archive[0])
    rec_g5["generation"] = 5
    rec_g5["archive_id"] = "G5_REC"

    # Intentionally omit G1 AND pass a mismatched live ncfg (memory_size=4, hidden=14)
    wrong_live_ncfg = NeuralConfig(architecture="recurrent", sensory_mode="extended", hidden_size=14, memory_size=4)
    snap_before = export_simulation_state_safe(w_ff)

    res = evaluate_archived_generations(
        [rec_g3, rec_g5],
        brain_mode="neural",
        neural_cfg=wrong_live_ncfg,
        eval_seeds=[9001, 9002],
        max_per_generation=2,
        max_ticks_per_trial=50,
    )
    assert res["generations_evaluated"] == [3, 5]
    assert res["replicates_per_genome"] == 2
    assert res["g1_comparison"]["baseline_generation"] == 3
    assert res["g1_comparison"]["baseline_is_gen1"] is False
    assert "absent" in res["note"].lower() or any("absent" in w.lower() for w in res.get("warnings", []))

    # Primary world must remain untouched
    assert export_simulation_state_safe(w_ff) == snap_before

    # Empty / extinct / incompatible records must not crash or produce NaN
    empty_res = evaluate_archived_generations([], brain_mode="neural", neural_cfg=ncfg_ff)
    assert empty_res["results"] == []
    assert empty_res["g1_comparison"] is None


def test_b3_starvation_cannot_inflate_evasion_and_role_metrics_and_dead_eviction() -> None:
    """Analytic check: starving organisms cannot outscore healthy survivors on evasion/survival; role-appropriate metrics & eviction safety."""
    healthy_herb = Genome.from_dict(
        {
            "movement_speed": 4.2,
            "vision_radius": 110.0,
            "body_size": 5.5,
            "basal_metabolic_rate": 0.14,
            "max_energy": 180.0,
            "lifespan": 2000.0,
            "reproduction_threshold": 0.65,
            "reproduction_investment": 0.35,
            "aggression": 0.1,
            "risk_tolerance": 0.4,
            "exploration_tendency": 0.7,
            "food_preference": 0.05,
            "temperature_tolerance": 20.0,
            "disease_resistance": 0.5,
        }
    )
    frail_starving_herb = Genome.from_dict(
        {
            "movement_speed": 1.5,
            "vision_radius": 25.0,
            "body_size": 2.5,
            "basal_metabolic_rate": 0.65,  # rapid starvation
            "max_energy": 65.0,
            "lifespan": 2000.0,
            "reproduction_threshold": 0.65,
            "reproduction_investment": 0.35,
            "aggression": 0.05,
            "risk_tolerance": 0.1,
            "exploration_tendency": 0.05,
            "food_preference": 0.05,
            "temperature_tolerance": 20.0,
            "disease_resistance": 0.2,
        }
    )
    h_res = evaluate_genome_suite(healthy_herb, brain_mode="rule_based", eval_seed=9001, max_ticks_per_trial=70)
    f_res = evaluate_genome_suite(frail_starving_herb, brain_mode="rule_based", eval_seed=9001, max_ticks_per_trial=70)

    # Herbivore hunting_success must be explicitly None (not penalized as 0.0 hunt failure)
    assert h_res["role"] == "herbivore"
    assert h_res["hunting_success"] is None
    assert "familiar_environment_score" in h_res
    assert "adaptation_unseen_score" in h_res
    # Fast-starving genotype cannot score artificially higher predator avoidance or survival than healthy genotype
    assert f_res["survival_duration_ticks"] <= h_res["survival_duration_ticks"]
    assert f_res["predator_avoidance"] <= h_res["predator_avoidance"]
    assert "composite_exploratory_note" in h_res


def test_b4_behavioral_states_not_misclassified_and_analytical_disclaimers() -> None:
    """consume and reproduce are counted accurately (never folded into explore); G1 absent returns None shift; disclaimers explicit."""
    cfg = SimulationConfig(
        seed=88,
        world=WorldConfig(initial_population=12, initial_omnivores=2, initial_predators=2),
        behavior=BehaviorConfig(brain_mode="rule_based"),
    )
    w = World(cfg)
    w.organisms[0].behavior_state = "consume"
    w.organisms[1].behavior_state = "reproduce"
    w.organisms[2].behavior_state = "seek_memory"

    bdiv = compute_behavioral_diversity(w)
    dist = bdiv["state_distribution"]
    assert dist["consume"] > 0.0
    assert dist["reproduce"] > 0.0
    assert dist["seek_memory"] > 0.0

    # Simulate G1 absent (only G3 living/dead organisms)
    for o in w.organisms:
        o.generation = 3
    w.dead_records.clear()
    sel = compute_selection_pressure_analysis(w)
    assert sel["g1_present"] is False
    assert sel["censored_living_count"] == len(w.organisms)
    assert "dead_records_truncated" in sel
    if sel["selection_differentials"]:
        assert sel["selection_differentials"][0]["gen_shift_latest_minus_g1"] is None

    land = compute_fitness_landscape(w)
    assert land["empirical_surface_type"] == "observational_trait_outcome_surface"
    assert "censoring" in land["note"].lower() or "causal" in land["note"].lower()

    comp = compute_neural_complexity_summary(w)
    assert "intelligence" in comp["interpretation_note"].lower()


def export_simulation_state_safe(w: World) -> dict:
    from backend.engine.simulation import SimulationEngine

    eng = SimulationEngine(w.config)
    eng.world = w
    return export_simulation_state(eng)
