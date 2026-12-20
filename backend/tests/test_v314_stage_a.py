"""TDD failing regression tests for EvoWorld V3.1.4 Stage A integrity hotfixes (A1-A6)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import zlib

import pytest

from backend.engine.config import (
    AnalyticsConfig,
    BehaviorConfig,
    EvolutionConfig,
    NeuralConfig,
    SimulationConfig,
    WorldConfig,
)
from backend.engine.simulation import SimulationEngine
from backend.persistence.serializer import (
    SAVE_SCHEMA_VERSION,
    SaveValidationError,
    export_simulation_state,
    import_simulation_state,
)
from backend.scenarios import neuroevolution_study as ns
from backend.scenarios import research_runner
from backend.scenarios.generation_benchmark import evaluate_archived_generations


def _make_neural_sim(seed: int = 42, pop: int = 16, ticks: int = 35) -> SimulationEngine:
    cfg = SimulationConfig(
        seed=seed,
        world=WorldConfig(initial_population=pop, initial_omnivores=3, initial_predators=2),
        evolution=EvolutionConfig(maturity_age=18, reproduction_cooldown=20),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            sensory_mode="extended",
            hidden_size=8,
            memory_size=2,
            connection_evolution=True,
            initial_connection_density=0.7,
            neural_metabolic_cost=0.025,
            weight_init_std=0.65,
            init_mode="behavior_informed",
        ),
    )
    eng = SimulationEngine(cfg)
    eng.run_ticks(ticks)
    return eng


def test_a1_save_schema_320_v312_v313_migration_and_campaign_compat(tmp_path: Path) -> None:
    """Native schema is 4.6.0; genuine V3.1.2 & V3.1.3 3.1.0 saves migrate honestly; old research campaigns reject clearly."""
    assert SAVE_SCHEMA_VERSION == "4.6.0"

    eng = _make_neural_sim(seed=42, pop=14, ticks=25)
    native = export_simulation_state(eng)
    assert native["schema_version"] == "4.6.0"

    # Strict native save missing archive_sampling_state MUST fail
    bad_native = copy.deepcopy(native)
    del bad_native["archive_sampling_state"]
    with pytest.raises(SaveValidationError, match="archive_sampling_state"):
        import_simulation_state(bad_native)

    # Genuine V3.1.2 save shape: schema_version 3.1.0, NO archive_sampling_state, 10-key brain_config
    v312_save = copy.deepcopy(native)
    v312_save["schema_version"] = "3.1.0"
    v312_save.pop("archive_sampling_state", None)
    assert len(v312_save["generation_archive"]) >= 1
    for rec in v312_save["generation_archive"]:
        bcfg = rec["brain_config"]
        bcfg.pop("neural_metabolic_cost", None)
        bcfg.pop("initial_connection_density", None)
        bcfg.pop("weight_init_std", None)

    restored_312 = import_simulation_state(v312_save)
    assert restored_312.world._archive_sampling_state_known is False
    assert any("sampling" in w.lower() or "3.1" in w.lower() for w in restored_312.migration_warnings)
    assert restored_312.world.generation_archive[0].get("historical_brain_config_incomplete") is True
    # Benchmarks on incomplete historical brain_config still execute and emit explicit provenance warning
    bench = evaluate_archived_generations(
        restored_312.world.generation_archive,
        brain_mode="neural",
        neural_cfg=restored_312.config.neural,
        eval_seeds=[9101],
        max_per_generation=1,
        max_ticks_per_trial=40,
        include_elite=False,
    )
    assert any("historical" in w.lower() or "neural_metabolic_cost" in w.lower() for w in bench["warnings"])
    # Resaving upgrades cleanly to 4.4.0
    resaved = export_simulation_state(restored_312)
    assert resaved["schema_version"] == "4.6.0"
    import_simulation_state(resaved)

    # Regression for full representative (6) + elite (2) generation archive round-trip without false seen < total rejection
    if native["generation_archive"]:
        full_rep_el = copy.deepcopy(native)
        g_t = int(full_rep_el["generation_archive"][0]["generation"])
        # Ensure we test exact case seen_by_gen == rep_count while elite adds extra entries in same generation
        rep_entries = [r for r in full_rep_el["generation_archive"] if int(r["generation"]) == g_t and r.get("sample_category") != "elite"]
        if rep_entries:
            base_rec = copy.deepcopy(rep_entries[0])
            base_rec["archive_id"] = f"EL{g_t}_SYNTH_99"
            base_rec["sample_category"] = "elite"
            base_rec["sampling_method"] = "reproductive_elite"
            full_rep_el["generation_archive"].append(base_rec)
            full_rep_el["archive_sampling_state"]["seen_by_gen"][str(g_t)] = len(rep_entries)
            full_rep_el["archive_sampling_state"]["elite_by_gen"][str(g_t)] = (
                full_rep_el["archive_sampling_state"]["elite_by_gen"].get(str(g_t), 0) + 1
            )
            import_simulation_state(full_rep_el)

    # V3.1.3 save shape (3.1.0 WITH archive_sampling_state & 13 brain keys) migrates cleanly
    v313_save = copy.deepcopy(native)
    v313_save["schema_version"] = "3.1.0"
    restored_313 = import_simulation_state(v313_save)
    assert restored_313.world._archive_sampling_state_known is True

    # Historical research campaign with incompatible tag/schema MUST be rejected cleanly
    old_camp = research_runner.run_research_campaign(
        eng.config,
        seeds=[42],
        max_ticks=30,
        parallel_workers=1,
        checkpoint_interval=10,
        campaigns_root=tmp_path / "old_camps",
    )
    mpath = Path(old_camp["manifest_path"])
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    mdata["status"] = "cancelled"
    mdata["compatibility_tag"] = "evoworld_research_v1"
    mpath.write_text(json.dumps(mdata), encoding="utf-8")
    with pytest.raises(research_runner.ResearchCheckpointError, match="(?i)incompatible"):
        research_runner.resume_research_campaign(old_camp["campaign_id"], campaigns_root=tmp_path / "old_camps")


def test_a2_energy_residual_key_precision_and_missing_metric_error(tmp_path: Path) -> None:
    """world publishes full-precision energy_residual; ablation reads energy_residual and fails on missing key."""
    cfg = SimulationConfig(seed=42, world=WorldConfig(initial_population=18, initial_predators=2, initial_omnivores=3))
    eng = SimulationEngine(cfg)
    eng.step_once()
    assert "energy_residual" in eng.world.last_energy_ledger

    # Unrounded: 1e-11 mismatch during a step must not round away to 0.0
    from backend.engine import metabolism as _met_mod
    orig_met = _met_mod.step_metabolism_and_health
    def _inject_step(orgs, idx, env, c, tick, rng):
        dead, spent = orig_met(orgs, idx, env, c, tick, rng)
        return dead, spent + 2.46813579e-11
    _met_mod.step_metabolism_and_health = _inject_step
    try:
        eng.step_once()
    finally:
        _met_mod.step_metabolism_and_health = orig_met
    # Note: world.py imports step_metabolism_and_health directly by name; check module global too
    from backend.engine import world as _world_mod
    orig_w_met = _world_mod.step_metabolism_and_health
    _world_mod.step_metabolism_and_health = lambda *a, **kw: (orig_w_met(*a, **kw)[0], orig_w_met(*a, **kw)[1] + 2.46813579e-11)
    try:
        eng.step_once()
    finally:
        _world_mod.step_metabolism_and_health = orig_w_met
    assert abs(float(eng.world.last_energy_ledger["energy_residual"])) > 1.0e-11

    # Missing energy_residual in last_energy_ledger MUST raise explicit RuntimeError (never silent 0.0!)
    with pytest.raises(RuntimeError, match="energy_residual"):
        ns.extract_energy_residual({})

    # Deliberately nonzero injected residual inside an ablation step helper triggers accumulation
    study = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward"],
        seeds=[42],
        max_ticks=25,
        population_size=18,
        evaluate_benchmarks=False,
        parallel_workers=1,
        campaigns_root=tmp_path / "a2_study",
        _debug_inject_energy_delta=(15, 0.375),
    )
    assert study["raw_runs"][0]["max_energy_residual"] >= 0.374


def test_a3_ablation_checkpoints_cancel_pause_crash_recovery_and_exactly_once(tmp_path: Path) -> None:
    """Ablation reuses checkpoint/lease infrastructure: mid-run cancel never marks completed, and proc.kill recovers cleanly."""
    groups = ["A_random_feedforward", "B_informed_feedforward"]
    seeds = [42, 101]
    base_root = tmp_path / "ab_base"
    crash_root = tmp_path / "ab_crash"

    ref = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=groups,
        seeds=seeds,
        max_ticks=40,
        population_size=18,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=1,
        campaigns_root=base_root,
    )
    assert ref["status"] == "completed"
    ref_hashes = {(r["group_id"], r["seed"]): r["canonical_state_hash"] for r in ref["raw_runs"]}

    # 1. Cooperative mid-cell cancellation MUST mark status="cancelled", NEVER completed!
    cancel_ev = threading.Event()
    def _stop_soon(done, tot, details=None):
        if done >= 15:
            cancel_ev.set()

    cancelled_study = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=groups,
        seeds=seeds,
        max_ticks=40,
        population_size=18,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=2,
        campaigns_root=tmp_path / "ab_cancel",
        cancel_event=cancel_ev,
        progress_cb=_stop_soon,
    )
    assert cancelled_study["cancelled"] is True
    assert cancelled_study["status"] == "cancelled"
    assert cancelled_study["evidence_level"] == "incomplete_or_cancelled_not_valid_for_inference"
    assert cancelled_study["paired_initialization_verified"] is False

    # 2. Subprocess proc.kill() crash recovery -> resumes from checkpoint & matches uninterrupted hashes!
    repo_root = Path(__file__).resolve().parents[2]
    worker_py = tmp_path / "ab_crash_worker.py"
    worker_py.write_text(
        (
            "from backend.scenarios.neuroevolution_study import run_neuroevolution_ablation_study\n"
            "run_neuroevolution_ablation_study(\n"
            f"    profile='smoke', group_ids={groups!r}, seeds={seeds!r}, max_ticks=40, population_size=18,\n"
            f"    evaluate_benchmarks=False, checkpoint_interval=10, parallel_workers=1, campaigns_root=r'{crash_root}'\n"
            ")\n"
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.Popen([sys.executable, str(worker_py)], cwd=str(repo_root), env=env)
    killed = False
    study_id: str | None = None
    try:
        deadline = time.time() + 30.0
        while time.time() < deadline:
            manifests = list(crash_root.glob("*/manifest.json"))
            if manifests:
                sdir = manifests[0].parent
                study_id = sdir.name
                cps = list((sdir / "checkpoints").glob("cell_*.json.zlib"))
                if cps and cps[0].stat().st_size > 100:
                    raw_blob = json.loads(zlib.decompress(cps[0].read_bytes()).decode("utf-8"))
                    if int(raw_blob.get("tick", 0)) >= 10:
                        proc.kill()
                        proc.wait(timeout=5)
                        killed = True
                        break
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert killed and study_id is not None

    resumed = ns.resume_ablation_study(study_id, campaigns_root=crash_root, parallel_workers=1)
    assert resumed["status"] == "completed"
    assert len(resumed["raw_runs"]) == 4
    res_hashes = {(r["group_id"], r["seed"]): r["canonical_state_hash"] for r in resumed["raw_runs"]}
    assert res_hashes == ref_hashes

    # 3. Cancel during final running cell (cell 4 of 4) -> status='cancelled', resume completes exactly-once!
    fin_ev = threading.Event()
    def _cancel_final_cell(done, tot, details=None):
        # 3 completed cells = 120 ticks; cancel inside 4th cell around tick 130
        if done >= 130:
            fin_ev.set()

    final_cancel_root = tmp_path / "ab_final_cancel"
    part_fin = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=groups,
        seeds=seeds,
        max_ticks=40,
        population_size=18,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=1,
        campaigns_root=final_cancel_root,
        cancel_event=fin_ev,
        progress_cb=_cancel_final_cell,
    )
    assert part_fin["status"] == "cancelled"
    assert part_fin["cancelled"] is True
    assert len(part_fin["raw_runs"]) == 3
    assert len(part_fin["partial_runs"]) == 1
    assert part_fin["evidence_level"] == "incomplete_or_cancelled_not_valid_for_inference"

    resumed_fin = ns.resume_ablation_study(
        part_fin["study_id"],
        campaigns_root=final_cancel_root,
        parallel_workers=1,
    )
    assert resumed_fin["status"] == "completed"
    assert len(resumed_fin["raw_runs"]) == 4
    assert {(r["group_id"], r["seed"]): r["canonical_state_hash"] for r in resumed_fin["raw_runs"]} == ref_hashes

    # 4. Concurrent lease lock prevents duplicate active study execution
    study_dir = final_cancel_root / part_fin["study_id"]
    with research_runner.campaign_lease(study_dir, part_fin["study_id"]):
        with pytest.raises((research_runner.CampaignLockError, research_runner.CampaignAlreadyCompletedError)):
            ns.resume_ablation_study(part_fin["study_id"], campaigns_root=final_cancel_root, parallel_workers=1)


def test_a4_evidence_classification_and_expanded_paired_parity(tmp_path: Path) -> None:
    """One-seed override of profile='full' is NOT labeled full study; paired parity checks positions/energy/env."""
    one_seed = ns.run_neuroevolution_ablation_study(
        profile="full",
        group_ids=["A_random_feedforward", "B_informed_feedforward"],
        seeds=[42],
        max_ticks=25,
        population_size=16,
        evaluate_benchmarks=False,
        parallel_workers=1,
        campaigns_root=tmp_path / "a4_one",
    )
    assert one_seed["evidence_level"] != "full_multi_seed_research_study"
    assert "single_seed" in one_seed["evidence_level"]
    assert one_seed["paired_initialization_verified"] is True
    report = one_seed["paired_initialization_report"]
    assert report["checks"]["terrain"] is True
    assert report["checks"]["environment"] is True
    assert report["checks"]["foods"] is True
    assert report["checks"]["founder_positions_and_movement"] is True
    assert report["checks"]["founder_energy"] is True
    assert report["checks"]["founder_physical_genome"] is True

    # Empty study MUST NOT report paired_initialization_verified=True
    ev_imm = threading.Event()
    ev_imm.set()
    empty_study = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward", "B_informed_feedforward"],
        seeds=[42],
        max_ticks=25,
        population_size=16,
        evaluate_benchmarks=False,
        parallel_workers=1,
        campaigns_root=tmp_path / "a4_empty",
        cancel_event=ev_imm,
    )
    assert empty_study["paired_initialization_verified"] is False
    assert empty_study["status"] == "cancelled"


def test_a5_arena_opponent_offspring_keep_canonical_rule_based_policy() -> None:
    """Opponent offspring inherit canonical_rule_based in isolated arenas while normal worlds stay unaffected."""
    from backend.engine.genetics import create_founder_genome
    from backend.engine.world import World
    import numpy as np

    cfg = SimulationConfig(
        seed=99,
        world=WorldConfig(
            width=420.0,
            height=420.0,
            initial_population=0,
            initial_omnivores=0,
            initial_predators=0,
            max_population=20,
            carrying_capacity_soft=20,
            initial_food=50,
            max_food=60,
        ),
        evolution=EvolutionConfig(maturity_age=10, reproduction_cooldown=5, mutation_rate=0.05),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(architecture="recurrent", sensory_mode="extended", memory_size=2),
    )
    rng = np.random.Generator(np.random.PCG64(123))
    opp_g = create_founder_genome(rng, role="herbivore", neural_enabled=True, neural_cfg=cfg.neural, neural_rng=rng)
    subj_g = create_founder_genome(rng, role="herbivore", neural_enabled=True, neural_cfg=cfg.neural, neural_rng=rng)

    w = World(cfg, custom_founders=[(subj_g, 100.0, 100.0), (opp_g, 250.0, 250.0)])
    # Subject keeps None; opponent gets arena override + plenty of energy to reproduce
    opp = w.organisms[1]
    opp.policy_override = "canonical_rule_based"
    opp.age = 10
    opp.energy = opp.phenotype.max_energy * 0.95

    spawned_opp_children = []
    for _ in range(25):
        w.step()
        for o in w.organisms:
            if o.id > 2 and opp.id in o.parent_ids:
                spawned_opp_children.append(o)
        if spawned_opp_children:
            break

    assert len(spawned_opp_children) >= 1
    assert all(c.policy_override == "canonical_rule_based" for c in spawned_opp_children)

    # Normal simulation reproduction MUST leave child policy_override as None
    cfg_norm = cfg.model_copy(
        update={"world": cfg.world.model_copy(update={"initial_population": 8})}
    )
    w_norm = World(cfg_norm)
    parent = w_norm.organisms[0]
    parent.age = 20
    parent.energy = parent.phenotype.max_energy * 0.95
    assert parent.policy_override is None
    for _ in range(10):
        w_norm.step()
    for o in w_norm.organisms:
        assert o.policy_override is None


def test_a6_provenance_metadata_and_sequential_vs_parallel_parity(tmp_path: Path) -> None:
    """Ablation exports complete provenance + identical canonical state hashes across sequential and parallel runs."""
    groups = ["A_random_feedforward", "B_informed_feedforward"]
    seeds = [42, 101]

    seq = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=groups,
        seeds=seeds,
        max_ticks=35,
        population_size=18,
        evaluate_benchmarks=False,
        parallel_workers=1,
        campaigns_root=tmp_path / "a6_seq",
    )
    par = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=groups,
        seeds=seeds,
        max_ticks=35,
        population_size=18,
        evaluate_benchmarks=False,
        parallel_workers=2,
        campaigns_root=tmp_path / "a6_par",
    )

    prov = seq["provenance"]
    for req_key in (
        "source_fingerprint",
        "code_version",
        "save_schema_version",
        "python_version",
        "numpy_version",
        "pydantic_version",
        "platform",
        "compatibility_tag",
    ):
        assert req_key in prov and prov[req_key]

    seq_hashes = {(r["group_id"], r["seed"]): r["canonical_state_hash"] for r in seq["raw_runs"]}
    par_hashes = {(r["group_id"], r["seed"]): r["canonical_state_hash"] for r in par["raw_runs"]}
    assert len(seq_hashes) == 4
    assert seq_hashes == par_hashes
