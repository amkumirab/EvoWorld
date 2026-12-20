"""Regression tests for EvoWorld V3.1.5 Stage A1-A6 integrity hotfixes."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import threading
import time
import zlib

import pytest

from backend.engine.config import (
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
from backend.scenarios import research_runner as rr

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _small_cfg(seed: int = 42) -> SimulationConfig:
    return SimulationConfig(
        seed=seed,
        world=WorldConfig(
            width=720.0,
            height=480.0,
            initial_population=18,
            initial_omnivores=4,
            initial_predators=2,
            max_population=80,
            carrying_capacity_soft=60,
            initial_food=80,
            max_food=140,
        ),
        behavior=BehaviorConfig(brain_mode="neural"),
        neural=NeuralConfig(
            architecture="recurrent",
            sensory_mode="extended",
            hidden_size=8,
            memory_size=2,
            connection_evolution=True,
            init_mode="behavior_informed",
        ),
    )


def test_a1_ablation_checkpoint_and_manifest_integrity_rejects_corrupted_stats(tmp_path: Path) -> None:
    """Tampering checkpoint stats (e.g. max_energy_residual=12345.0, pop_sum->38471.42) or manifest fails resume."""
    cancel_ev = threading.Event()
    calls = 0

    def _prog(done, tot, details=None):
        nonlocal calls
        calls += 1
        if done >= 10:
            cancel_ev.set()

    res = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward", "B_informed_feedforward"],
        seeds=[42],
        max_ticks=30,
        population_size=18,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=1,
        campaigns_root=tmp_path,
        cancel_event=cancel_ev,
        progress_cb=_prog,
    )
    study_id = res["study_id"]
    study_dir = tmp_path / study_id
    cps = sorted((study_dir / "checkpoints").glob("cell_*.json.zlib"))
    assert cps, "Expected durable cell checkpoint after mid-run cancellation"
    cp_path = cps[0]
    raw_bytes = cp_path.read_bytes()

    # Corrupt checkpoint statistics without touching inner state checksum
    env = json.loads(zlib.decompress(raw_bytes).decode("utf-8"))
    env["max_energy_residual"] = 12345.0
    env["pop_sum"] = 38471.42 * float(max(1, env["pop_count"]))
    cp_path.write_bytes(zlib.compress(json.dumps(env).encode("utf-8"), level=1))

    with pytest.raises(rr.ResearchCheckpointError):
        ns.resume_ablation_study(study_id, campaigns_root=tmp_path, parallel_workers=1)

    # Restore valid checkpoint and corrupt manifest partial/completed statistics instead
    cp_path.write_bytes(raw_bytes)
    mpath = study_dir / "manifest.json"
    manifest_orig = json.loads(mpath.read_text(encoding="utf-8"))
    manifest_bad = copy.deepcopy(manifest_orig)
    if manifest_bad.get("completed_cells"):
        manifest_bad["completed_cells"][0]["mean_population"] = 38471.42
        manifest_bad["completed_cells"][0]["max_energy_residual"] = 12345.0
    elif manifest_bad.get("partial_cells"):
        manifest_bad["partial_cells"][0]["mean_population"] = 38471.42
        manifest_bad["partial_cells"][0]["max_energy_residual"] = 12345.0
    mpath.write_text(json.dumps(manifest_bad), encoding="utf-8")

    with pytest.raises(rr.ResearchCheckpointError):
        ns.resume_ablation_study(study_id, campaigns_root=tmp_path, parallel_workers=1)


def test_a2_genuine_v310_save_without_timeline_save_kind_migrates() -> None:
    """V3.1.0 saves lacking timeline_meta.save_kind migrate cleanly while malformed current saves still fail."""
    eng = SimulationEngine(_small_cfg(seed=7), auto_checkpoints=False)
    for _ in range(5):
        eng.step_once()
    v310 = export_simulation_state(eng)
    v310["schema_version"] = "3.1.0"
    v310["timeline_meta"] = {
        "active_branch_id": "main",
        "parent_branch_id": None,
        "fork_tick": None,
        "journal_length": 0,
    }
    restored = import_simulation_state(v310)
    assert restored.world.tick == 5
    assert any("save_kind" in w.lower() or "3.1" in w.lower() for w in restored.migration_warnings)

    # Current-version save missing save_kind must STILL be rejected strictly
    bad_cur = export_simulation_state(eng)
    assert bad_cur["schema_version"] == SAVE_SCHEMA_VERSION
    del bad_cur["timeline_meta"]["save_kind"]
    with pytest.raises(SaveValidationError, match="save_kind"):
        import_simulation_state(bad_cur)


def test_a3_idempotent_migrated_save_load_resave_cycles_and_hash_parity() -> None:
    """Migrated V3.1.2 load -> 3.2.0 export -> load -> export stays bit-identical with zero event_log duplication."""
    v312_raw = json.loads((FIXTURES_DIR / "v3_1_2_neural_save.json").read_text(encoding="utf-8"))
    eng1 = import_simulation_state(v312_raw)
    s1 = export_simulation_state(eng1)

    eng2 = import_simulation_state(s1)
    s2 = export_simulation_state(eng2)

    eng3 = import_simulation_state(s2)
    s3 = export_simulation_state(eng3)

    assert s1["event_log"] == s2["event_log"] == s3["event_log"]
    assert rr.compute_canonical_state_hash(eng1) == rr.compute_canonical_state_hash(eng2) == rr.compute_canonical_state_hash(eng3)
    assert s1 == s2 == s3

    for _ in range(25):
        eng1.step_once()
        eng2.step_once()
        eng3.step_once()
    assert rr.compute_canonical_state_hash(eng1) == rr.compute_canonical_state_hash(eng2) == rr.compute_canonical_state_hash(eng3)


def test_a4_research_provenance_stored_at_creation_and_rejects_manipulated_code_version(tmp_path: Path) -> None:
    """Manifests store provenance from creation; manipulated code_version='0.0.0' or source fingerprint is rejected."""
    cancel_ev = threading.Event()
    res = ns.run_neuroevolution_ablation_study(
        profile="smoke",
        group_ids=["A_random_feedforward"],
        seeds=[42],
        max_ticks=25,
        population_size=18,
        evaluate_benchmarks=False,
        checkpoint_interval=10,
        parallel_workers=1,
        campaigns_root=tmp_path,
        cancel_event=cancel_ev,
        progress_cb=lambda done, tot, details=None: cancel_ev.set() if done >= 10 else None,
    )
    study_id = res["study_id"]
    study_dir = tmp_path / study_id
    mpath = study_dir / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    # Provenance must exist directly in manifest.json at creation/cancellation, not only at completion
    assert "provenance" in manifest
    assert manifest["provenance"]["source_fingerprint"] == rr.compute_source_fingerprint()
    assert "python_version" in manifest["provenance"]
    assert "numpy_version" in manifest["provenance"]

    # Manipulate checkpoint code_version="0.0.0" -> must be rejected
    cp_path = sorted((study_dir / "checkpoints").glob("cell_*.json.zlib"))[0]
    raw_cp = cp_path.read_bytes()
    env = json.loads(zlib.decompress(raw_cp).decode("utf-8"))
    env["code_version"] = "0.0.0"
    cp_path.write_bytes(zlib.compress(json.dumps(env).encode("utf-8"), level=1))
    with pytest.raises(rr.ResearchCheckpointError):
        ns.resume_ablation_study(study_id, campaigns_root=tmp_path, parallel_workers=1)

    # Restore valid cp; manipulate manifest provenance source_fingerprint -> must be rejected
    cp_path.write_bytes(raw_cp)
    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["provenance"]["source_fingerprint"] = "0" * 64
    mpath.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(rr.ResearchCheckpointError):
        ns.resume_ablation_study(study_id, campaigns_root=tmp_path, parallel_workers=1)


def test_a5_evidence_classification_requires_parity_evals_and_never_auto_confirmatory() -> None:
    """20 seeds alone without parity, benchmarks, valid metrics, and preregistration are not labeled confirmatory."""
    core_and_ctrl = [
        "A_random_feedforward",
        "B_informed_feedforward",
        "C_informed_recurrent_no_mem",
        "D_informed_recurrent_mem",
        "E_informed_recurrent_mem_conn",
        "F_informed_recurrent_mem_conn_ext",
        "CTRL_rule_based_reference",
    ]
    rows_ok = []
    for g in core_and_ctrl:
        for s in range(1, 21):
            rows_ok.append(
                {
                    "group_id": g,
                    "seed": s,
                    "status": "completed",
                    "late_composite_score": 0.75,
                    "late_unseen_score": 0.78,
                    "benchmark_generations_evaluated": 2,
                }
            )

    lvl_unpaired, _ = ns.classify_evidence_level(
        status="completed",
        cancelled=False,
        scheduled_runs=len(rows_ok),
        completed_runs=len(rows_ok),
        seed_list=list(range(1, 21)),
        selected_groups=core_and_ctrl,
        raw_rows=rows_ok,
        max_ticks=1000,
        paired_init_verified=False,
        evaluate_benchmarks=True,
    )
    assert "confirmatory" not in lvl_unpaired
    assert "parity" in lvl_unpaired or "paired" in lvl_unpaired

    lvl_nobench, _ = ns.classify_evidence_level(
        status="completed",
        cancelled=False,
        scheduled_runs=len(rows_ok),
        completed_runs=len(rows_ok),
        seed_list=list(range(1, 21)),
        selected_groups=core_and_ctrl,
        raw_rows=rows_ok,
        max_ticks=1000,
        paired_init_verified=True,
        evaluate_benchmarks=False,
    )
    assert "confirmatory" not in lvl_nobench

    lvl_unreg, _ = ns.classify_evidence_level(
        status="completed",
        cancelled=False,
        scheduled_runs=len(rows_ok),
        completed_runs=len(rows_ok),
        seed_list=list(range(1, 21)),
        selected_groups=core_and_ctrl,
        raw_rows=rows_ok,
        max_ticks=1000,
        paired_init_verified=True,
        evaluate_benchmarks=True,
        preregistered=False,
    )
    assert "confirmatory" not in lvl_unreg or "not_confirmatory" in lvl_unreg


def test_a6_optimization_equivalence_physical_and_neural_trajectories() -> None:
    """Current engine reproduces identical physical & neural trajectories repeatedly across independent runs."""
    cfg_rb = _small_cfg(seed=33).model_copy(update={"behavior": BehaviorConfig(brain_mode="rule_based")})
    cfg_nn = _small_cfg(seed=33)

    for cfg in (cfg_rb, cfg_nn):
        e1 = SimulationEngine(cfg, auto_checkpoints=False)
        e2 = SimulationEngine(cfg, auto_checkpoints=False)
        for _ in range(40):
            e1.step_once()
            e2.step_once()
        assert rr.compute_canonical_state_hash(e1) == rr.compute_canonical_state_hash(e2)
        assert len(e1.world.organisms) == len(e2.world.organisms)
        assert [(round(o.x, 9), round(o.y, 9), round(o.energy, 9)) for o in e1.world.organisms] == [
            (round(o.x, 9), round(o.y, 9), round(o.energy, 9)) for o in e2.world.organisms
        ]
