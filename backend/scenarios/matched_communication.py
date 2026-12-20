"""Matched-architecture / matched-core-weight evolutionary communication experiment (P3.1 / V4.0.0-RC.2).

Resolves the acknowledged P2-A topology-initialization confound where ``communication.enabled=False``
sampled ``core_v1`` (18/24 -> H -> 6) weights while ``communication.enabled=True`` sampled ``comm_ext_v1``
(21/27 -> H -> 7) weights, shifting ``streams.neural`` draws across founders.

Here, for every paired seed:
1. A canonical ``core_v1`` founder population is generated once (fixing terrain, food, positions,
   explore angles, 17 physical genes, P1-C morphology loci, and core/recurrent/memory neural weights).
2. ``M1_matched_emit_cost_only`` and ``M2_matched_full_signaling`` expand every founder's exact
   ``core_v1`` weights and synapse masks into ``comm_ext_v1`` via ``migrate_neural_weights_to_comm_v1``,
   initializing only the +3 sensory / +1 motor communication slice from an isolated per-founder seed
   sequence (or exact 0.0 neutral initialization) without perturbing ``RandomStreams``.
3. Post-founder ``RandomStreams`` states, initial ``FoodItem`` records, and ``explore_angle`` headings
   are synchronized identically across all three arms before Tick 1.
"""

from __future__ import annotations

import copy
import csv
import io
import time
from typing import Any, Literal
import numpy as np

from ..analytics.statistics import holm_bonferroni_adjust, paired_comparison_full
from ..engine.config import SimulationConfig
from ..engine.genetics import (
    CommunicationGenotype,
    Genome,
    MorphologyGenotype,
    compute_genetic_diversity,
    compute_neural_diversity,
)
from ..engine.kernel import ComputeConfig
from ..engine.neural_brain import migrate_neural_weights_to_comm_v1
from ..engine.simulation import SimulationEngine
from .presets import get_scenario_presets
from .research_runner import get_runtime_provenance_metadata

CommWeightInitMode = Literal["zero_neutral", "matched_random"]

ARM_SPECS: tuple[tuple[str, str, bool, bool], ...] = (
    (
        "M0_matched_silent_core",
        "Matched Core Baseline (Signaling Disabled, Identical Core Weights)",
        False,
        False,
    ),
    (
        "M1_matched_emit_cost_only",
        "Matched Emit-Cost Control (Identical Core + Comm Weights, Reception Disabled)",
        True,
        False,
    ),
    (
        "M2_matched_full_signaling",
        "Matched Full Signaling (Identical Core + Comm Weights, Emission + Reception Enabled)",
        True,
        True,
    ),
)


def _extract_core_slice_from_comm_weights(
    comm_vec: np.ndarray,
    *,
    core_in: int,
    hidden: int,
    core_out: int,
) -> np.ndarray:
    """Extract the core_v1 sub-tensors from a comm_ext_v1 weight or mask vector for parity verification."""
    ext_in = core_in + 3
    ext_out = core_out + 1
    idx = 0
    w1_ext = comm_vec[idx : idx + ext_in * hidden].reshape(ext_in, hidden)
    idx += ext_in * hidden
    b1 = comm_vec[idx : idx + hidden]
    idx += hidden
    w2_ext = comm_vec[idx : idx + hidden * ext_out].reshape(hidden, ext_out)
    idx += hidden * ext_out
    b2_ext = comm_vec[idx : idx + ext_out]
    idx += ext_out
    tail = comm_vec[idx:]

    w1_core = w1_ext[:core_in, :]
    w2_core = w2_ext[:, :core_out]
    b2_core = b2_ext[:core_out]
    return np.concatenate([w1_core.ravel(), b1, w2_core.ravel(), b2_core, tail]).astype(np.float64)


def _populate_comm_slice(
    expanded_weights: np.ndarray,
    expanded_mask: np.ndarray | None,
    *,
    core_in: int,
    hidden: int,
    core_out: int,
    mode: CommWeightInitMode,
    comm_slice_rng: np.random.Generator,
    weight_std: float,
    connection_density: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Populate only the (+3 input, +1 output) communication parameters without touching core weights."""
    if mode == "zero_neutral":
        return expanded_weights, expanded_mask

    ext_in = core_in + 3
    ext_out = core_out + 1
    out_w = expanded_weights.copy()
    idx_w1 = 0
    w1_ext = out_w[idx_w1 : idx_w1 + ext_in * hidden].reshape(ext_in, hidden)
    idx_b1 = idx_w1 + ext_in * hidden
    idx_w2 = idx_b1 + hidden
    w2_ext = out_w[idx_w2 : idx_w2 + hidden * ext_out].reshape(hidden, ext_out)
    idx_b2 = idx_w2 + hidden * ext_out
    b2_ext = out_w[idx_b2 : idx_b2 + ext_out]

    w1_ext[core_in:, :] = np.clip(
        comm_slice_rng.normal(0.0, weight_std, size=(3, hidden)), -2.5, 2.5
    )
    w2_ext[:, core_out:] = np.clip(
        comm_slice_rng.normal(0.0, weight_std, size=(hidden, 1)), -2.5, 2.5
    )
    b2_ext[core_out:] = np.clip(comm_slice_rng.normal(0.0, 0.2, size=(1,)), -1.5, 1.5)

    out_m: np.ndarray | None = None
    if expanded_mask is not None:
        out_m = expanded_mask.copy()
        m1_ext = out_m[idx_w1 : idx_w1 + ext_in * hidden].reshape(ext_in, hidden)
        m2_ext = out_m[idx_w2 : idx_w2 + hidden * ext_out].reshape(hidden, ext_out)
        m1_ext[core_in:, :] = (comm_slice_rng.random((3, hidden)) < connection_density).astype(np.float64)
        m2_ext[:, core_out:] = (comm_slice_rng.random((hidden, 1)) < connection_density).astype(np.float64)
    return out_w, out_m


def _clone_core_genome_with_comm(
    base_genome: Genome,
    *,
    weights: np.ndarray,
    mask: np.ndarray | None,
    comm_genotype: CommunicationGenotype | None,
) -> Genome:
    raw = base_genome.to_dict()
    raw["neural_weights"] = weights.copy()
    raw["neural_mask"] = mask.copy() if mask is not None else None
    morph_copy = (
        MorphologyGenotype(
            base_genome.morphology.ocular_crest,
            base_genome.morphology.chitin_shell,
            base_genome.morphology.thermal_mantle,
        )
        if base_genome.morphology is not None
        else None
    )
    gene_kwargs = {k: float(raw[k]) for k in base_genome.to_dict() if isinstance(raw[k], (int, float)) and k != "pattern_hue"}
    return Genome(
        **gene_kwargs,
        neural_weights=weights.copy(),
        neural_mask=mask.copy() if mask is not None else None,
        pattern_hue=float(base_genome.pattern_hue),
        morphology=morph_copy,
        communication=comm_genotype,
    )


def build_matched_communication_engines(
    base_config: SimulationConfig,
    seed: int,
    *,
    comm_weight_init: CommWeightInitMode = "zero_neutral",
    compute_config: ComputeConfig | None = None,
) -> tuple[dict[str, SimulationEngine], dict[str, Any]]:
    """Build M0, M1, and M2 engines for ``seed`` with verified Tick-0 physical and core-neural parity."""
    comp_cfg = compute_config or ComputeConfig.v4_fast()

    cfg_m0 = base_config.model_copy(deep=True)
    cfg_m0.seed = int(seed)
    cfg_m0.behavior.brain_mode = "neural"
    cfg_m0.communication.enabled = False
    cfg_m0.communication.reception_enabled = False

    eng_m0 = SimulationEngine(cfg_m0, auto_checkpoints=False, compute_config=comp_cfg)
    w0 = eng_m0.world
    saved_streams = w0.streams.export_states()
    core_in = cfg_m0.neural.input_size
    hidden = cfg_m0.neural.hidden_size
    core_out = cfg_m0.neural.output_size

    comm_founders: list[tuple[Genome, float, float]] = []
    strain_ids: list[str] = []
    explore_angles: list[float] = []
    infected_flags: list[bool] = []

    for idx, org in enumerate(w0.organisms):
        assert org.genome.neural_weights is not None
        exp_w, exp_m = migrate_neural_weights_to_comm_v1(
            org.genome.neural_weights,
            org.genome.neural_mask,
            cfg_m0.neural,
        )
        slice_rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([int(seed), 7701, idx]))
        )
        comm_gene_rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([int(seed), 7702, idx]))
        )
        exp_w, exp_m = _populate_comm_slice(
            exp_w,
            exp_m,
            core_in=core_in,
            hidden=hidden,
            core_out=core_out,
            mode=comm_weight_init,
            comm_slice_rng=slice_rng,
            weight_std=float(cfg_m0.neural.weight_init_std),
            connection_density=float(cfg_m0.neural.initial_connection_density),
        )
        g_mean = min(1.0, max(0.0, float(base_config.communication.init_gain_mean) * 0.5))
        g_std = min(0.45, max(0.0, float(base_config.communication.init_gain_std)))
        c_vals = np.clip(comm_gene_rng.normal(g_mean, g_std, size=3), 0.0, 1.0)
        c_geno = CommunicationGenotype(
            emission_gain=float(c_vals[0]),
            receiver_gain=float(c_vals[1]),
            range_investment=float(c_vals[2]),
        )
        g_ext = _clone_core_genome_with_comm(
            org.genome,
            weights=exp_w,
            mask=exp_m,
            comm_genotype=c_geno,
        )
        comm_founders.append((g_ext, float(org.x), float(org.y)))
        strain_ids.append(str(org.strain_id))
        explore_angles.append(float(org.explore_angle))
        infected_flags.append(bool(org.infected))

    engines: dict[str, SimulationEngine] = {"M0_matched_silent_core": eng_m0}
    for arm_id, _label, comm_on, recv_on in ARM_SPECS[1:]:
        cfg_arm = base_config.model_copy(deep=True)
        cfg_arm.seed = int(seed)
        cfg_arm.behavior.brain_mode = "neural"
        cfg_arm.communication.enabled = comm_on
        cfg_arm.communication.reception_enabled = recv_on
        cloned_founders = [
            (
                _clone_core_genome_with_comm(
                    g,
                    weights=g.neural_weights,  # type: ignore[arg-type]
                    mask=g.neural_mask,
                    comm_genotype=(
                        CommunicationGenotype(
                            g.communication.emission_gain,
                            g.communication.receiver_gain,
                            g.communication.range_investment,
                        )
                        if g.communication is not None
                        else None
                    ),
                ),
                x,
                y,
            )
            for g, x, y in comm_founders
        ]
        eng_arm = SimulationEngine(
            cfg_arm,
            auto_checkpoints=False,
            custom_founders=cloned_founders,
            compute_config=comp_cfg,
        )
        wa = eng_arm.world
        for idx, oa in enumerate(wa.organisms):
            oa.strain_id = strain_ids[idx]
            wa.lineages[oa.lineage_id].strain_id = strain_ids[idx]
            oa.explore_angle = explore_angles[idx]
            oa.infected = infected_flags[idx]
        wa.streams.restore_states(copy.deepcopy(saved_streams))
        wa._archive_rng.bit_generator.state = copy.deepcopy(w0._archive_rng.bit_generator.state)
        wa.generation_archive = []
        wa._archived_by_gen = {}
        wa._archive_seen_by_gen = {}
        wa._archive_elite_by_gen = {}
        wa._archive_initial_generation()
        wa.initialization_manifest = wa._build_initialization_manifest()
        engines[arm_id] = eng_arm

    # Programmatically verify strict Tick-0 parity across all 3 arms
    w1 = engines["M1_matched_emit_cost_only"].world
    w2 = engines["M2_matched_full_signaling"].world
    terrain_ok = (
        np.array_equal(w0.env.terrain, w1.env.terrain)
        and np.array_equal(w0.env.terrain, w2.env.terrain)
        and np.array_equal(w0.env.fertility, w1.env.fertility)
        and np.array_equal(w0.env.fertility, w2.env.fertility)
    )
    food_ok = (
        [(f.id, f.x, f.y, f.energy) for f in w0.env.foods]
        == [(f.id, f.x, f.y, f.energy) for f in w1.env.foods]
        == [(f.id, f.x, f.y, f.energy) for f in w2.env.foods]
    )
    phys_ok = len(w0.organisms) == len(w1.organisms) == len(w2.organisms)
    core_weights_ok = True
    comm_weights_m1_m2_ok = True
    for o0, o1, o2 in zip(w0.organisms, w1.organisms, w2.organisms):
        if (o0.x, o0.y, o0.explore_angle, o0.strain_id) != (o1.x, o1.y, o1.explore_angle, o1.strain_id):
            phys_ok = False
        if (o1.x, o1.y, o1.explore_angle, o1.strain_id) != (o2.x, o2.y, o2.explore_angle, o2.strain_id):
            phys_ok = False
        if not (
            np.array_equal(o0.genome.as_array(), o1.genome.as_array())
            and np.array_equal(o0.genome.as_array(), o2.genome.as_array())
        ):
            phys_ok = False
        if (o0.genome.morphology and o0.genome.morphology.to_dict()) != (
            o1.genome.morphology and o1.genome.morphology.to_dict()
        ) or (o1.genome.morphology and o1.genome.morphology.to_dict()) != (
            o2.genome.morphology and o2.genome.morphology.to_dict()
        ):
            phys_ok = False
        assert o0.genome.neural_weights is not None
        assert o1.genome.neural_weights is not None
        assert o2.genome.neural_weights is not None
        c1 = _extract_core_slice_from_comm_weights(
            o1.genome.neural_weights, core_in=core_in, hidden=hidden, core_out=core_out
        )
        c2 = _extract_core_slice_from_comm_weights(
            o2.genome.neural_weights, core_in=core_in, hidden=hidden, core_out=core_out
        )
        if not (np.array_equal(o0.genome.neural_weights, c1) and np.array_equal(o0.genome.neural_weights, c2)):
            core_weights_ok = False
        if not np.array_equal(o1.genome.neural_weights, o2.genome.neural_weights):
            comm_weights_m1_m2_ok = False
        if o0.genome.neural_mask is not None:
            assert o1.genome.neural_mask is not None and o2.genome.neural_mask is not None
            m1_c = _extract_core_slice_from_comm_weights(
                o1.genome.neural_mask, core_in=core_in, hidden=hidden, core_out=core_out
            )
            m2_c = _extract_core_slice_from_comm_weights(
                o2.genome.neural_mask, core_in=core_in, hidden=hidden, core_out=core_out
            )
            if not (np.array_equal(o0.genome.neural_mask, m1_c) and np.array_equal(o0.genome.neural_mask, m2_c)):
                core_weights_ok = False
            if not np.array_equal(o1.genome.neural_mask, o2.genome.neural_mask):
                comm_weights_m1_m2_ok = False

    rng_ok = (
        w0.streams.export_states() == w1.streams.export_states() == w2.streams.export_states()
    )
    parity_report = {
        "seed": int(seed),
        "founder_count": len(w0.organisms),
        "comm_weight_init": comm_weight_init,
        "terrain_identical": bool(terrain_ok),
        "food_identical": bool(food_ok),
        "physical_and_morphology_identical": bool(phys_ok),
        "core_neural_weights_identical": bool(core_weights_ok),
        "m1_m2_full_comm_weights_identical": bool(comm_weights_m1_m2_ok),
        "rng_streams_identical": bool(rng_ok),
    }
    if not all(
        [terrain_ok, food_ok, phys_ok, core_weights_ok, comm_weights_m1_m2_ok, rng_ok]
    ):
        raise RuntimeError(f"Matched communication Tick-0 parity invariant failed: {parity_report}")
    return engines, parity_report


def run_matched_communication_study(
    *,
    seeds: list[int],
    max_ticks: int = 1000,
    comm_weight_init: CommWeightInitMode = "zero_neutral",
    base_config: SimulationConfig | None = None,
    compute_config: ComputeConfig | None = None,
) -> dict[str, Any]:
    """Execute a paired matched-core-weight communication study across M0, M1, and M2."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list of unique integers")
    if max_ticks < 1:
        raise ValueError("max_ticks must be >= 1")

    preset_cfg = (
        base_config.model_copy(deep=True)
        if base_config is not None
        else get_scenario_presets()["echoes_first_language"].config.model_copy(deep=True)
    )
    comp_cfg = compute_config or ComputeConfig.v4_fast()
    t0 = time.perf_counter()

    parity_checks: list[dict[str, Any]] = []
    runs_by_arm: dict[str, list[dict[str, Any]]] = {arm_id: [] for arm_id, *_ in ARM_SPECS}
    global_max_energy_residual = 0.0

    for s in seeds:
        engines, parity_rep = build_matched_communication_engines(
            preset_cfg,
            int(s),
            comm_weight_init=comm_weight_init,
            compute_config=comp_cfg,
        )
        parity_checks.append(parity_rep)
        for arm_id, arm_label, _comm_on, _recv_on in ARM_SPECS:
            eng = engines[arm_id]
            w = eng.world
            arm_t0 = time.perf_counter()
            max_res = 0.0
            peak_pop = len(w.organisms)
            extinct_tick: int | None = None
            for _ in range(max_ticks):
                eng.step_once()
                res = abs(float(w.last_energy_ledger.get("energy_residual", 0.0)))
                if res > max_res:
                    max_res = res
                pop_now = len(w.organisms)
                if pop_now > peak_pop:
                    peak_pop = pop_now
                if pop_now == 0 and extinct_tick is None:
                    extinct_tick = w.tick
                    break
            if max_res > global_max_energy_residual:
                global_max_energy_residual = max_res
            elapsed_s = max(1e-6, time.perf_counter() - arm_t0)
            genomes = [o.genome for o in w.organisms]
            comm_genos = [g.communication for g in genomes if g.communication is not None]
            runs_by_arm[arm_id].append(
                {
                    "arm_id": arm_id,
                    "arm_label": arm_label,
                    "seed": int(s),
                    "final_tick": int(w.tick),
                    "survived_horizon": len(w.organisms) > 0,
                    "extinct_tick": extinct_tick,
                    "final_population": len(w.organisms),
                    "peak_population": int(peak_pop),
                    "total_births": int(w.total_births),
                    "total_deaths": int(w.total_deaths),
                    "historical_max_generation": int(w.max_generation_seen),
                    "genetic_diversity": round(compute_genetic_diversity(genomes), 5),
                    "neural_diversity": round(compute_neural_diversity(genomes), 5),
                    "total_signals_emitted": int(w.env.comm.total_signals_emitted),
                    "total_signal_receptions": int(w.env.comm.total_signal_receptions),
                    "total_emission_energy_spent": round(float(w.env.comm.total_emission_energy_spent), 4),
                    "mean_emission_gain": (
                        round(float(np.mean([c.emission_gain for c in comm_genos])), 4)
                        if comm_genos
                        else 0.0
                    ),
                    "mean_receiver_gain": (
                        round(float(np.mean([c.receiver_gain for c in comm_genos])), 4)
                        if comm_genos
                        else 0.0
                    ),
                    "max_abs_energy_residual": float(max_res),
                    "wall_seconds": round(elapsed_s, 3),
                    "ticks_per_second": round(w.tick / elapsed_s, 2),
                }
            )

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_id, arm_label, comm_on, recv_on in ARM_SPECS:
        rows = runs_by_arm[arm_id]
        n = len(rows)
        arm_summaries[arm_id] = {
            "arm_id": arm_id,
            "arm_label": arm_label,
            "communication_enabled": comm_on,
            "reception_enabled": recv_on,
            "n_seeds": n,
            "survival_rate": round(sum(1 for r in rows if r["survived_horizon"]) / float(n), 4),
            "extinction_count": sum(1 for r in rows if not r["survived_horizon"]),
            "mean_final_population": round(float(np.mean([r["final_population"] for r in rows])), 3),
            "std_final_population": (
                round(float(np.std([r["final_population"] for r in rows], ddof=1)), 3) if n >= 2 else None
            ),
            "mean_total_births": round(float(np.mean([r["total_births"] for r in rows])), 3),
            "mean_max_generation": round(float(np.mean([r["historical_max_generation"] for r in rows])), 3),
            "mean_signals_emitted": round(float(np.mean([r["total_signals_emitted"] for r in rows])), 2),
            "mean_signal_receptions": round(float(np.mean([r["total_signal_receptions"] for r in rows])), 2),
            "mean_emission_energy_spent": round(
                float(np.mean([r["total_emission_energy_spent"] for r in rows])), 4
            ),
            "max_abs_energy_residual": float(max(r["max_abs_energy_residual"] for r in rows)),
        }

    # Paired comparisons on primary outcomes (final_population, total_births, historical_max_generation)
    contrast_pairs = (
        ("M2_vs_M0_full_vs_silent_core", "M0_matched_silent_core", "M2_matched_full_signaling"),
        ("M2_vs_M1_full_vs_emit_cost_only", "M1_matched_emit_cost_only", "M2_matched_full_signaling"),
        ("M1_vs_M0_emit_cost_vs_silent_core", "M0_matched_silent_core", "M1_matched_emit_cost_only"),
    )
    comparisons: dict[str, dict[str, Any]] = {}
    raw_p_family: list[float] = []
    p_keys: list[tuple[str, str]] = []
    for cname, arm_a, arm_b in contrast_pairs:
        comparisons[cname] = {"arm_a": arm_a, "arm_b": arm_b, "metrics": {}}
        for metric in ("final_population", "total_births", "historical_max_generation"):
            va = [float(r[metric]) for r in runs_by_arm[arm_a]]
            vb = [float(r[metric]) for r in runs_by_arm[arm_b]]
            stat = paired_comparison_full(va, vb)
            comparisons[cname]["metrics"][metric] = stat
            if stat.get("p_value_t") is not None:
                raw_p_family.append(float(stat["p_value_t"]))
                p_keys.append((cname, metric))

    if raw_p_family:
        holm_adj = holm_bonferroni_adjust(raw_p_family)
        for (cname, metric), p_holm in zip(p_keys, holm_adj):
            comparisons[cname]["metrics"][metric]["p_value_holm"] = round(float(p_holm), 6)

    evidence_level = (
        "exploratory_matched_pilot"
        if len(seeds) < 20
        else "multi_seed_matched_study"
    )
    return {
        "protocol_id": "p3_1_matched_core_weight_communication_v1",
        "evidence_level": evidence_level,
        "epistemic_disclaimer": (
            "Matched-core-weight initialization eliminates the P2-A (18->12->6 vs 21->12->7) neural RNG "
            "confound at Tick 0. Signal emission and reception statistics measure energetic local pulse "
            "coupling, NOT semantic language or intelligence. Pilot runs with n < 20 paired seeds are "
            "exploratory and must not be interpreted as confirmatory proof."
        ),
        "historical_p2a_preservation_note": (
            "Historical P2-A pilot artifacts in research_runs/echoes_p2a_pilot/ are preserved unchanged "
            "with their documented topology-initialization confound."
        ),
        "provenance": get_runtime_provenance_metadata(),
        "execution_config": {
            "compute_config": comp_cfg.to_dict(),
            "execution_mode": comp_cfg.execution_mode_label(),
        },
        "parameters": {
            "seeds": [int(s) for s in seeds],
            "n_seeds": len(seeds),
            "max_ticks": int(max_ticks),
            "comm_weight_init": comm_weight_init,
        },
        "all_tick0_parity_passed": all(
            p["terrain_identical"]
            and p["food_identical"]
            and p["physical_and_morphology_identical"]
            and p["core_neural_weights_identical"]
            and p["m1_m2_full_comm_weights_identical"]
            and p["rng_streams_identical"]
            for p in parity_checks
        ),
        "parity_checks": parity_checks,
        "global_max_abs_energy_residual": float(global_max_energy_residual),
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
        "arm_summaries": arm_summaries,
        "paired_comparisons": comparisons,
        "runs": [r for arm_id, *_ in ARM_SPECS for r in runs_by_arm[arm_id]],
    }


def matched_communication_runs_to_csv(result: dict[str, Any]) -> str:
    """Serialize per-run matched communication dataset rows to deterministic CSV."""
    rows = result.get("runs", [])
    if not rows:
        return ""
    buf = io.StringIO()
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return buf.getvalue()
