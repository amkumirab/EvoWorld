"""TDD regression tests for EvoWorld V3.1.3 Stage A (Archive sampling persistence, canonical hash, archived config, stats/opponents, inner config verification)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import threading
import zlib

from fastapi.testclient import TestClient
import pytest

from backend.api.server import create_app
from backend.engine.config import BehaviorConfig, EvolutionConfig, NeuralConfig, SimulationConfig, WorldConfig
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import export_simulation_state, import_simulation_state
from backend.scenarios import research_runner
from backend.scenarios.generation_benchmark import _reconstruct_archived_topology, evaluate_archived_generations


def _neural_cfg(seed: int = 42, pop: int = 28) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(initial_population=pop, initial_omnivores=4, initial_predators=2),
        evolution=EvolutionConfig(maturity_age=18, reproduction_cooldown=20),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            sensory_mode="extended",
            hidden_size=8,
            memory_size=2,
            connection_evolution=True,
            initial_connection_density=0.6,
            weight_init_std=0.8,
            neural_metabolic_cost=0.04,
            init_mode="behavior_informed",
        ),
    )


def test_a1_a2_archive_sampling_state_persisted_and_hashed() -> None:
    """Persist seen/archived/elite counters + archive RNG; preserve deterministic continuation & include in canonical hash."""
    cfg = _neural_cfg(seed=42, pop=32)
    eng = SimulationEngine(cfg)
    eng.run_ticks(350)

    saved = export_simulation_state(eng)
    assert "archive_sampling_state" in saved
    assert saved["archive_sampling_state"]["sampling_state_known"] is True
    assert saved["archive_sampling_state"]["seen_by_gen"] == {
        str(k): v for k, v in eng.world._archive_seen_by_gen.items()
    }

    restored = import_simulation_state(saved)
    assert restored.world._archive_seen_by_gen == eng.world._archive_seen_by_gen
    assert restored.world._archived_by_gen == eng.world._archived_by_gen
    assert restored.world._archive_elite_by_gen == eng.world._archive_elite_by_gen
    assert restored.world._archive_sampling_state_known is True

    # Continuing both worlds across further births/replacements MUST stay bit-identical
    eng.run_ticks(150)
    restored.run_ticks(150)
    assert eng.world.generation_archive == restored.world.generation_archive
    assert export_simulation_state(eng) == export_simulation_state(restored)
    assert research_runner.compute_canonical_state_hash(eng) == research_runner.compute_canonical_state_hash(restored)

    # Mutating _archive_seen_by_gen MUST alter canonical hash (A2)
    h_before = research_runner.compute_canonical_state_hash(eng)
    eng.world._archive_seen_by_gen[1] = eng.world._archive_seen_by_gen.get(1, 0) + 5
    h_after = research_runner.compute_canonical_state_hash(eng)
    assert h_after != h_before

    # Legacy save without archive_sampling_state marks unknown honestly
    v1_path = Path(__file__).resolve().parent / "fixtures" / "v1_rule_save.json"
    v1_res = import_simulation_state(json.loads(v1_path.read_text(encoding="utf-8")))
    assert v1_res.world._archive_sampling_state_known is False
    assert any("sampling" in w.lower() for w in v1_res.migration_warnings)


def test_a3_complete_archived_neural_config_preserved_without_silent_default() -> None:
    """brain_config preserves neural_metabolic_cost, connection density & weight_init_std and uses them in benchmarks."""
    cfg = _neural_cfg(seed=51, pop=14)
    eng = SimulationEngine(cfg)
    rec = eng.world.generation_archive[0]
    bcfg = rec["brain_config"]
    assert bcfg["neural_metabolic_cost"] == pytest.approx(0.04)
    assert bcfg["initial_connection_density"] == pytest.approx(0.6)
    assert bcfg["weight_init_std"] == pytest.approx(0.8)

    fallback = NeuralConfig(
        architecture="recurrent",
        sensory_mode="extended",
        hidden_size=8,
        memory_size=2,
        connection_evolution=True,
        neural_metabolic_cost=0.008,
        initial_connection_density=0.95,
        weight_init_std=0.25,
    )
    mode, recon_ncfg = _reconstruct_archived_topology(rec, "neural", fallback)
    assert mode == "neural"
    assert recon_ncfg.neural_metabolic_cost == pytest.approx(0.04)
    assert recon_ncfg.initial_connection_density == pytest.approx(0.6)
    assert recon_ncfg.weight_init_std == pytest.approx(0.8)


def test_a4_duplicate_eval_seeds_uncertainty_none_sampling_and_invariant_opponents() -> None:
    """Reject duplicate eval_seeds, report None std/se when n<2, expose metric counts & replicate API/controls."""
    cfg = _neural_cfg(seed=64, pop=18)
    eng = SimulationEngine(cfg)
    eng.run_ticks(30)

    # Duplicate eval_seeds must fail cleanly
    with pytest.raises(ValueError, match="(?i)duplicate"):
        evaluate_archived_generations(
            eng.world.generation_archive,
            brain_mode="neural",
            neural_cfg=cfg.neural,
            eval_seeds=[9001, 9001],
            max_ticks_per_trial=40,
        )

    # Honest uncertainty: n=1 independent genome MUST report std=None and se=None (never 0.0!)
    n1 = evaluate_archived_generations(
        eng.world.generation_archive,
        brain_mode="neural",
        neural_cfg=cfg.neural,
        eval_seeds=[9001, 9002],
        max_per_generation=1,
        max_ticks_per_trial=40,
    )
    row1 = n1["results"][0]
    assert row1["independent_genomes_evaluated"] == 1
    assert row1["food_discovery_efficiency_std"] is None
    assert row1["food_discovery_efficiency_se"] is None
    assert "metric_sample_counts" in row1
    assert row1["opponent_policy_mode"] == "canonical_rule_based"
    # Diversity-biased heuristics must not be labeled uniform reservoir sampling
    for r in eng.world.generation_archive:
        assert "uniform" not in r["sampling_method"].lower()

    # API exposes eval_seeds + replicates and rejects duplicate eval_seeds with 400
    app = create_app()
    with TestClient(app) as client:
        try:
            client.post("/api/simulation/reset", json={"config": cfg.model_dump()})
            bad_eval = client.post(
                "/api/benchmarks/evaluate",
                json={"eval_seeds": [9001, 9001], "max_ticks_per_trial": 40},
            )
            assert bad_eval.status_code == 400

            ok_eval = client.post(
                "/api/benchmarks/evaluate",
                json={"eval_seeds": [9001, 9005, 9009], "max_per_generation": 2, "max_ticks_per_trial": 40},
            )
            assert ok_eval.status_code == 200
            assert ok_eval.json()["replicates_per_genome"] == 3
        finally:
            client.post("/api/simulation/reset", json={"config": SimulationConfig().model_dump()})


def test_a5_checkpoint_verifier_recomputes_inner_config_fingerprint(tmp_path: Path) -> None:
    """Checkpoint with mutated inner config + recomputed SHA-256 checksum (spoofed outer fingerprint) MUST be rejected."""
    cfg = _neural_cfg(seed=42, pop=12)
    cancel_ev = threading.Event()

    def _cb(done, tot, details=None):
        if done >= 20:
            cancel_ev.set()

    camp = research_runner.run_research_campaign(
        cfg,
        seeds=[42],
        max_ticks=60,
        parallel_workers=1,
        checkpoint_interval=20,
        campaigns_root=tmp_path / "verify_inner",
        cancel_event=cancel_ev,
        progress_cb=_cb,
    )
    assert camp["cancelled"] is True
    cp_path = Path(camp["partial_runs"][0]["saved_checkpoint_file"])

    # Alter inner mutation rate AND recalculate state_sha256 while leaving outer config_fingerprint untouched
    env_dict = json.loads(zlib.decompress(cp_path.read_bytes()).decode("utf-8"))
    env_dict["state"]["config"]["evolution"]["mutation_rate"] = 0.77
    env_dict["state_sha256"] = hashlib.sha256(
        json.dumps(env_dict["state"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cp_path.write_bytes(zlib.compress(json.dumps(env_dict).encode("utf-8"), level=4))

    with pytest.raises(research_runner.ResearchCheckpointError):
        research_runner.resume_research_campaign(
            camp["campaign_id"],
            campaigns_root=tmp_path / "verify_inner",
        )
