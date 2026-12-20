"""TDD verification tests for EvoWorld V3.1.3 Phase 5 controlled neuroevolution ablation framework."""

from __future__ import annotations

import csv
import io
import json

from fastapi.testclient import TestClient
import pytest

from backend.api.server import create_app
from backend.engine.config import SimulationConfig
from backend.engine.genetics import GENE_NAMES
from backend.scenarios import neuroevolution_study as ns


def test_ablation_groups_controls_factorial_and_profiles_defined() -> None:
    """Groups A-F, mechanistic controls, factorial cells, and >=20 seed full profile are valid."""
    specs = ns.get_ablation_group_specs()
    required_core = [
        "A_random_feedforward",
        "B_informed_feedforward",
        "C_informed_recurrent_no_mem",
        "D_informed_recurrent_mem",
        "E_informed_recurrent_mem_conn",
        "F_informed_recurrent_mem_conn_ext",
    ]
    required_controls = [
        "CTRL_rule_based_reference",
        "CTRL_neural_mutation_disabled",
        "CTRL_connection_mutation_disabled",
        "CTRL_frozen_brain_and_body",
        "CTRL_physical_mutation_disabled",
    ]
    required_factorial = [
        "FACT_random_recurrent_mem_ext",
        "FACT_informed_feedforward_ext",
    ]
    for gid in required_core + required_controls + required_factorial:
        assert gid in specs

    profiles = ns.get_study_profiles()
    assert set(profiles.keys()) >= {"smoke", "pilot", "full"}
    assert len(profiles["full"]["seeds"]) >= 20
    assert len(set(profiles["full"]["seeds"])) == len(profiles["full"]["seeds"])
    assert profiles["pilot"]["evidence_level"] != "confirmatory"

    with pytest.raises(ValueError, match="(?i)duplicate"):
        ns.run_neuroevolution_ablation_study(
            profile="smoke",
            seeds=[42, 42],
            max_ticks=40,
            parallel_workers=1,
        )

    with pytest.raises(ValueError, match="(?i)unknown"):
        ns.run_neuroevolution_ablation_study(
            profile="smoke",
            group_ids=["A_random_feedforward", "NON_EXISTENT_GROUP"],
            seeds=[42],
            max_ticks=40,
            parallel_workers=1,
        )


def test_ablation_controls_enforce_exact_mutation_isolation_and_paired_parity() -> None:
    """Verify paired physical founder parity across groups and actual zero-mutation controls."""
    base_cfg = ns.build_ablation_base_config(population_size=24)

    # Confirm physical founders & terrain match identically across A, B, F, and CTRL_rule_based_reference
    cfg_a = ns.configure_group_simulation(base_cfg, "A_random_feedforward", seed=77)
    cfg_f = ns.configure_group_simulation(base_cfg, "F_informed_recurrent_mem_conn_ext", seed=77)
    cfg_rb = ns.configure_group_simulation(base_cfg, "CTRL_rule_based_reference", seed=77)
    cfg_phys_frozen = ns.configure_group_simulation(base_cfg, "CTRL_physical_mutation_disabled", seed=77)
    cfg_neural_frozen = ns.configure_group_simulation(base_cfg, "CTRL_neural_mutation_disabled", seed=77)

    assert cfg_phys_frozen.evolution.mutation_rate == 0.0
    assert cfg_phys_frozen.evolution.effective_neural_mutation_rate() > 0.0
    assert cfg_neural_frozen.evolution.effective_neural_mutation_rate() == 0.0
    assert cfg_neural_frozen.evolution.connection_mutation_rate == 0.0
    assert cfg_neural_frozen.evolution.mutation_rate > 0.0

    from backend.engine.simulation import SimulationEngine

    eng_a = SimulationEngine(cfg_a)
    eng_f = SimulationEngine(cfg_f)
    eng_rb = SimulationEngine(cfg_rb)

    # Terrain & initial food must match bit-for-bit across paired seed groups
    assert eng_a.world.env.terrain.tolist() == eng_f.world.env.terrain.tolist()
    assert eng_a.world.env.terrain.tolist() == eng_rb.world.env.terrain.tolist()
    foods_a = [(round(f.x, 6), round(f.y, 6), round(f.energy, 6)) for f in eng_a.world.env.foods]
    foods_rb = [(round(f.x, 6), round(f.y, 6), round(f.energy, 6)) for f in eng_rb.world.env.foods]
    assert foods_a == foods_rb

    # Initial physical genomes must match identically across all groups for the same seed
    for oa, of, orb in zip(eng_a.world.organisms, eng_f.world.organisms, eng_rb.world.organisms):
        for gname in GENE_NAMES:
            assert getattr(oa.genome, gname) == pytest.approx(getattr(of.genome, gname))
            assert getattr(oa.genome, gname) == pytest.approx(getattr(orb.genome, gname))


def test_ablation_study_execution_stats_extinct_inclusion_and_api_exports() -> None:
    """Run fast controlled study covering A, B, F & controls; verify seed-level stats, extinct retention & exports."""
    res = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=[
            "A_random_feedforward",
            "B_informed_feedforward",
            "F_informed_recurrent_mem_conn_ext",
            "CTRL_frozen_brain_and_body",
            "CTRL_rule_based_reference",
        ],
        seeds=[42, 101],
        max_ticks=80,
        population_size=28,
        eval_seeds=[9101, 9202],
        eval_max_ticks=45,
        evaluate_benchmarks=True,
        parallel_workers=1,
    )

    assert len(res["seeds"]) == 2
    assert len(res["group_order"]) == 5
    # 5 groups x 2 paired seeds = 10 raw seed-level rows (never organism-level n)
    assert len(res["raw_runs"]) == 10
    assert all(r["initialization_parity"]["terrain_identical"] for r in res["raw_runs"])
    assert all(r["initialization_parity"]["physical_founders_identical"] for r in res["raw_runs"])

    # Every group summary preserves n_scheduled == 2 (never drops runs) & statistical provenance
    for gid in res["group_order"]:
        gs = res["group_summaries"][gid]
        assert gs["n_scheduled"] == 2
        assert gs["n_completed"] == 2
        assert "median" in gs["final_population"]
        assert "ci95" in gs["final_population"]
        assert gs["extinction_rate"] >= 0.0

    # Paired comparisons present with honest sample size n=2
    assert len(res["paired_comparisons"]) >= 3
    first_pair = res["paired_comparisons"][0]
    assert first_pair["n_paired_seeds"] == 2
    assert "final_population" in first_pair["metrics"]

    # CSV & JSON exports preserve all rows and disclaimers
    raw_csv = ns.ablation_raw_to_csv(res)
    rows = list(csv.DictReader(io.StringIO(raw_csv)))
    assert len(rows) == 10
    sum_csv = ns.ablation_summary_to_csv(res)
    srows = list(csv.DictReader(io.StringIO(sum_csv)))
    assert len(srows) == 5

    app = create_app()
    with TestClient(app) as client:
        try:
            spec_resp = client.get("/api/experiments/ablation/specs")
            assert spec_resp.status_code == 200
            spec_json = spec_resp.json()
            assert "groups" in spec_json and "profiles" in spec_json

            run_resp = client.post(
                "/api/experiments/ablation/run",
                json={
                    "profile": "smoke",
                    "group_ids": ["A_random_feedforward", "B_informed_feedforward"],
                    "seeds": [42, 101],
                    "max_ticks": 50,
                    "population_size": 24,
                    "eval_seeds": [9101],
                    "eval_max_ticks": 40,
                    "evaluate_benchmarks": True,
                    "parallel_workers": 1,
                },
            )
            assert run_resp.status_code == 200
            body = run_resp.json()
            assert len(body["raw_runs"]) == 4

            csv_resp = client.get("/api/experiments/ablation/last/csv")
            assert csv_resp.status_code == 200
            assert "A_random_feedforward" in csv_resp.text

            json_resp = client.get("/api/experiments/ablation/last/json")
            assert json_resp.status_code == 200
            parsed = json.loads(json_resp.text)
            assert parsed["study_id"] == body["study_id"]
        finally:
            client.post("/api/simulation/reset", json={"config": SimulationConfig().model_dump()})
