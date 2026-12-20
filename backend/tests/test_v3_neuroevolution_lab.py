"""EvoWorld V3 tests for recurrent neuroevolution, generation benchmarking, evolution replay, research automation, and scientific analytics."""

from __future__ import annotations

import time
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.analytics.scientific import (
    compute_behavioral_clusters,
    compute_behavioral_diversity,
    compute_fitness_landscape,
    compute_neural_complexity_summary,
    compute_selection_pressure_analysis,
    paired_statistical_comparison,
)
from backend.api.server import create_app
from backend.engine.config import (
    BehaviorConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.genetics import create_founder_genome, mutate_genome
from backend.engine.simulation import SimulationEngine
from backend.persistence.replay import compare_genomes_and_brains
from backend.persistence.serializer import export_simulation_state, import_simulation_state
from backend.scenarios.generation_benchmark import (
    evaluate_archived_generations,
    evaluate_genome_suite,
)
from backend.scenarios.research_runner import research_campaign_to_csv, run_research_campaign


def test_recurrent_memory_connection_evolution_and_independent_mutation() -> None:
    ncfg = NeuralConfig(
        hidden_size=10,
        architecture="recurrent",
        sensory_mode="extended",
        motor_mode="heading_turn",
        memory_size=3,
        connection_evolution=True,
        initial_connection_density=0.75,
        init_mode="random",
    )
    assert ncfg.input_size == 24

    cfg = SimulationConfig(
        seed=55,
        world=WorldConfig(
            initial_population=30,
            initial_omnivores=6,
            initial_predators=4,
            max_population=120,
            carrying_capacity_soft=100,
        ),
        evolution=EvolutionConfig(
            mutation_rate=0.0,
            mutation_strength=0.0,
            neural_mutation_rate=0.45,
            neural_mutation_strength=0.18,
            connection_mutation_rate=0.10,
            maturity_age=18,
        ),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=ncfg,
    )
    eng = SimulationEngine(cfg)
    max_res = 0.0
    for _ in range(90):
        s = eng.step_once()
        max_res = max(max_res, abs(s.energy_ledger["energy_residual"]))
    assert max_res < 1e-5

    sample = eng.world.organisms[0]
    assert sample.brain is not None
    assert sample.brain.recurrent is True
    assert sample.brain.memory_size == 3
    assert len(sample.last_neural_inputs) == 24
    assert len(sample.last_internal_memory) == 3
    assert np.any(sample.brain.prev_hidden != 0.0)
    assert sample.genome.neural_mask is not None
    assert 0.24 <= float(np.mean(sample.genome.neural_mask)) <= 1.0

    # Independent physical vs neural mutation
    rng = np.random.Generator(np.random.PCG64(7))
    founder = create_founder_genome(rng, neural_enabled=True, neural_cfg=ncfg, neural_rng=rng)
    child, _ = mutate_genome(
        founder,
        rng,
        mutation_rate=0.0,
        mutation_strength=0.0,
        neural_mutation_rate=0.6,
        neural_mutation_strength=0.2,
        connection_mutation_rate=0.15,
    )
    assert np.allclose(child.as_array(), founder.as_array())
    assert child.neural_weights is not None and founder.neural_weights is not None
    assert not np.allclose(child.neural_weights, founder.neural_weights)

    # Save/restore preserves recurrent hidden + internal memory + mask cleanly
    saved = export_simulation_state(eng)
    restored = import_simulation_state(saved)
    orig_res = eng.step_once()
    rest_res = restored.step_once()
    assert len(eng.world.organisms) == len(restored.world.organisms)
    assert orig_res.energy_ledger["energy_residual"] == pytest.approx(rest_res.energy_ledger["energy_residual"], abs=1e-9)


def test_generation_archive_and_isolated_benchmark_arenas() -> None:
    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=36, initial_omnivores=6, initial_predators=4),
        evolution=EvolutionConfig(maturity_age=20, reproduction_cooldown=25),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(init_mode="behavior_informed", hidden_size=10),
    )
    eng = SimulationEngine(cfg)
    eng.run_ticks(140)
    assert len(eng.world.generation_archive) >= 3
    gens_archived = {r["generation"] for r in eng.world.generation_archive}
    assert 1 in gens_archived

    # Running isolated evaluation MUST NOT alter primary world RNG or organism state
    before_x = [o.x for o in eng.world.organisms]
    before_tick = eng.world.tick
    g0 = eng.world.organisms[0].genome
    single_eval = evaluate_genome_suite(g0, brain_mode="neural", neural_cfg=cfg.neural, eval_seed=9001, max_ticks_per_trial=80)
    for k in (
        "food_discovery_efficiency",
        "energy_efficiency",
        "predator_avoidance",
        "hunting_success",
        "reproductive_success",
        "survival_duration_ticks",
        "exploration_efficiency",
        "adaptation_unseen_score",
        "generalization_index",
    ):
        assert k in single_eval

    bench = evaluate_archived_generations(
        eng.world.generation_archive,
        brain_mode="neural",
        neural_cfg=cfg.neural,
        eval_seed=9001,
        max_per_generation=2,
        max_ticks_per_trial=70,
    )
    assert len(bench["results"]) >= 1
    assert [o.x for o in eng.world.organisms] == before_x
    assert eng.world.tick == before_tick


def test_evolution_replay_deterministic_scrubbing_and_branching() -> None:
    cfg = SimulationConfig(
        seed=101,
        world=WorldConfig(initial_population=25, initial_omnivores=4, initial_predators=3),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(init_mode="behavior_informed", hidden_size=8),
    )
    eng = SimulationEngine(cfg, auto_checkpoints=True, checkpoint_interval=40)
    eng.run_ticks(75)
    target_pop = len(eng.world.organisms)
    target_coords = [(o.id, round(o.x, 6), round(o.y, 6), round(o.energy, 6)) for o in eng.world.organisms]

    tl = eng.replay.timeline_summary()
    assert 0 in [c["tick"] for c in tl["checkpoints"]]
    assert 40 in [c["tick"] for c in tl["checkpoints"]]

    replayed = eng.replay.replay_to_tick(75)
    assert replayed["source_checkpoint_tick"] == 40
    assert replayed["target_tick"] == 75
    rep_coords = [(o["id"], round(o["x"], 6), round(o["y"], 6), round(o["e"], 6)) for o in replayed["frame"]["organisms"]]
    assert len(rep_coords) == target_pop
    assert [(o.id, round(o.x, 2), round(o.y, 2)) for o in eng.world.organisms] == [
        (r[0], round(r[1], 2), round(r[2], 2)) for r in rep_coords
    ]

    # Branching from tick 40 with a new seed produces an independent branch cleanly
    branched = eng.replay.restore_engine_at_checkpoint(40, branch_seed=777)
    branched.run_ticks(35)
    assert branched.world.tick == 75
    assert branched.config.seed == 777

    if len(eng.world.organisms) >= 2:
        comp = compare_genomes_and_brains(
            {"genome": eng.world.organisms[0].genome.to_dict()},
            {"genome": eng.world.organisms[1].genome.to_dict()},
        )
        assert comp["neural_comparison"]["compatible"] is True
        assert "cosine_similarity" in comp["neural_comparison"]


def test_parallel_research_automation_and_scientific_analytics_api() -> None:
    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(initial_population=20, initial_omnivores=4, initial_predators=2),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(init_mode="behavior_informed", hidden_size=8),
    )
    res_par = run_research_campaign(
        cfg,
        seeds=[11, 22, 33, 44],
        max_ticks=80,
        target_generation=5,
        parallel_workers=2,
        checkpoint_interval=40,
        evaluate_benchmarks=True,
    )
    assert res_par["cancelled"] is False
    assert res_par["aggregated"]["num_runs"] == 4
    assert res_par["resources"]["peak_rss_mb"] > 5.0
    assert "final_population" in research_campaign_to_csv(res_par)

    paired = paired_statistical_comparison([10.0, 12.0, 14.0], [15.0, 16.0, 19.0])
    assert paired["mean_diff"] == pytest.approx(4.6667, abs=1e-3)
    assert paired["paired_t"] is not None and paired["paired_t"] > 5.0

    # Test V3 REST endpoints end-to-end
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/simulation/reset", json={"config": cfg.model_dump()})
        client.post("/api/simulation/step", json={"ticks": 60})

        sci = client.get("/api/analytics/scientific")
        assert sci.status_code == 200
        sdata = sci.json()
        assert sdata["neural_complexity"]["enabled"] is True
        assert "action_state_entropy" in sdata["behavioral_diversity"]
        assert "selection_differentials" in sdata["selection_pressure"]
        assert "cells" in sdata["fitness_landscape"]

        arch = client.get("/api/benchmarks/archive").json()
        assert arch["archive_count"] >= 1
        bench = client.post("/api/benchmarks/evaluate", json={"max_ticks_per_trial": 50})
        assert bench.status_code == 200
        assert len(bench.json()["results"]) >= 1

        tl = client.get("/api/replay/timeline").json()
        assert tl["checkpoint_count"] >= 1
        cp = client.post("/api/replay/checkpoint")
        assert cp.status_code == 200

        insp = client.post("/api/replay/inspect", json={"target_tick": 60})
        assert insp.status_code == 200
        assert insp.json()["target_tick"] == 60

        # Branch restore at tick 0
        rest = client.post("/api/replay/restore", json={"checkpoint_tick": 0, "branch_seed": 888})
        assert rest.status_code == 200
        assert rest.json()["tick"] == 0

        # Submit pausable research job
        rj = client.post(
            "/api/research/jobs",
            json={"label": "API Research", "seeds": [1, 2], "max_ticks": 60, "parallel_workers": 1},
        )
        assert rj.status_code == 200
        jid = rj.json()["job_id"]
        for _ in range(40):
            st = client.get(f"/api/experiments/jobs/{jid}").json()
            if st["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)
        assert st["status"] == "completed"
        csv_resp = client.get("/api/research/last/csv")
        assert csv_resp.status_code == 200
        assert "final_population" in csv_resp.text
