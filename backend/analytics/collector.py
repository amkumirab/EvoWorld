"""Analytics collector, censored survival analysis, trait statistics, and CSV/JSON export (V2)."""

from __future__ import annotations

from collections import deque
import csv
import io
import json
import math
from typing import Any
import numpy as np

from ..engine.genetics import (
    GENE_BOUNDS,
    GENE_NAMES,
    compute_genetic_diversity,
    compute_neural_diversity,
)
from ..engine.world import TickSummary, World


CORRELATION_DISCLAIMER = (
    "Statistical correlations measure linear association (Pearson r) across observed "
    "organisms and do not establish causal relationships."
)


class AnalyticsCollector:
    """Records bounded time-series metrics and computes population & evolutionary statistics."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.history: deque[dict[str, Any]] = deque(
            maxlen=world.config.analytics.max_history_points
        )
        self.lineage_history: deque[dict[str, Any]] = deque(
            maxlen=world.config.analytics.max_history_points
        )
        self._window_births: int = 0
        self._window_deaths: int = 0
        self._window_mutations: int = 0
        self.sample_snapshot()

    def resize_history(self, new_max_points: int) -> None:
        """Adjust bounded history deques when analytics.max_history_points changes."""
        if self.history.maxlen != new_max_points:
            self.history = deque(self.history, maxlen=new_max_points)
            self.lineage_history = deque(self.lineage_history, maxlen=new_max_points)

    def on_tick(self, summary: TickSummary) -> None:
        """Accumulate tick deltas and record sample at configured interval."""
        self._window_births += summary.births
        self._window_deaths += summary.deaths
        self._window_mutations += summary.mutations

        interval = self.world.config.analytics.sample_interval_ticks
        if summary.tick % interval == 0:
            self.sample_snapshot()

    def build_snapshot(self, record: bool = False) -> dict[str, Any]:
        """Compute telemetry snapshot from current world state.

        When `record=False`, window accumulators are NOT reset and history is NOT modified,
        allowing exact final-tick inspection without corrupting periodic sampling.
        """
        orgs = self.world.organisms
        n = len(orgs)
        herb = 0
        omni = 0
        carn = 0
        infected = 0
        strain_counts: dict[str, int] = {}

        if n > 0:
            for o in orgs:
                role = o.phenotype.role
                if role == "herbivore":
                    herb += 1
                elif role == "carnivore":
                    carn += 1
                else:
                    omni += 1
                if o.infected:
                    infected += 1
                strain_counts[o.strain_id] = strain_counts.get(o.strain_id, 0) + 1

            energies = np.array([o.energy for o in orgs], dtype=np.float64)
            ages = np.array([o.age for o in orgs], dtype=np.float64)
            gens = np.array([o.generation for o in orgs], dtype=np.float64)
            offspring = np.array([o.offspring_count for o in orgs], dtype=np.float64)

            speeds = np.array([o.genome.movement_speed for o in orgs], dtype=np.float64)
            sizes = np.array([o.genome.body_size for o in orgs], dtype=np.float64)
            visions = np.array([o.genome.vision_radius for o in orgs], dtype=np.float64)
            aggressions = np.array([o.genome.aggression for o in orgs], dtype=np.float64)
            resistances = np.array([o.genome.disease_resistance for o in orgs], dtype=np.float64)
            temp_opts = np.array([o.genome.temperature_tolerance for o in orgs], dtype=np.float64)
            food_prefs = np.array([o.genome.food_preference for o in orgs], dtype=np.float64)

            genomes = [o.genome for o in orgs]
            # A measurement at the same tick must have the same sample, even
            # after a reload or an extra viewer. Never borrow a dynamics stream.
            sample = None
            if n > 300:
                key = [self.world.config.seed, self.world.tick, 0x44495631]
                sample = np.random.Generator(np.random.PCG64(key))
            diversity = compute_genetic_diversity(genomes, sample)
            neural_diversity = compute_neural_diversity(genomes, sample)
            avg_energy = float(np.mean(energies))
            avg_age = float(np.mean(ages))
            avg_gen = float(np.mean(gens))
            current_max_gen = int(np.max(gens))
            avg_offspring = float(np.mean(offspring))
            avg_speed = float(np.mean(speeds))
            avg_size = float(np.mean(sizes))
            avg_vision = float(np.mean(visions))
            avg_aggression = float(np.mean(aggressions))
            avg_resistance = float(np.mean(resistances))
            avg_temp_opt = float(np.mean(temp_opts))
            avg_food_pref = float(np.mean(food_prefs))
        else:
            diversity = 0.0
            neural_diversity = 0.0
            avg_energy = avg_age = avg_gen = avg_offspring = 0.0
            current_max_gen = 0
            avg_speed = avg_size = avg_vision = avg_aggression = avg_resistance = 0.0
            avg_temp_opt = avg_food_pref = 0.0

        # Strictly separate completed lifespan (deceased only) from living organism age
        dead = list(self.world.dead_records)
        avg_completed_lifespan = float(np.mean([d.age for d in dead])) if dead else None
        active_lineages = sum(1 for lin in self.world.lineages.values() if lin.living_count > 0)

        point = {
            "tick": self.world.tick,
            "population": n,
            "herbivores": herb,
            "omnivores": omni,
            "carnivores": carn,
            "infected": infected,
            "strain_counts": strain_counts,
            "food_count": len(self.world.env.foods),
            "births_window": self._window_births,
            "deaths_window": self._window_deaths,
            "mutations_window": self._window_mutations,
            "total_births": self.world.total_births,
            "total_deaths": self.world.total_deaths,
            "total_mutations": self.world.total_mutations,
            "avg_energy": round(avg_energy, 2),
            "avg_age": round(avg_age, 2),
            "avg_completed_lifespan": (
                round(avg_completed_lifespan, 2) if avg_completed_lifespan is not None else None
            ),
            # Alias kept for backward compatibility in charts (uses 0 only when no deaths recorded yet)
            "avg_lifespan": round(avg_completed_lifespan, 2) if avg_completed_lifespan is not None else 0.0,
            "completed_lifespan_samples": len(dead),
            "avg_generation": round(avg_gen, 2),
            "current_max_generation": current_max_gen,
            "historical_max_generation": self.world.max_generation_seen,
            "max_generation": self.world.max_generation_seen,
            "avg_offspring": round(avg_offspring, 3),
            "genetic_diversity": round(diversity, 4),
            "neural_diversity": round(neural_diversity, 4),
            "behavioral_diversity": self._behavioral_diversity_metric(orgs),
            "neural_connection_density": self._mean_connection_density(orgs),
            "avg_speed": round(avg_speed, 3),
            "avg_body_size": round(avg_size, 3),
            "avg_vision": round(avg_vision, 2),
            "avg_aggression": round(avg_aggression, 3),
            "avg_disease_resistance": round(avg_resistance, 3),
            "avg_temp_tolerance": round(avg_temp_opt, 2),
            "avg_food_preference": round(avg_food_pref, 3),
            "ambient_temp": round(self.world.env.ambient_temperature, 2),
            "daylight": round(self.world.env.daylight, 3),
            "active_lineages": active_lineages,
            "echo_field_mean": float(self.world.env.echo_summary()["mean_intensity"]),
            "echo_field_max": float(self.world.env.echo_summary()["max_intensity"]),
            "echo_field_concentration": float(self.world.env.echo_summary()["spatial_concentration"]),
            "stellar_era": str(self.world.env.stellar.evaluate_current()["current_era"]),
            "stellar_irradiance": float(self.world.env.stellar.evaluate_current()["stellar_irradiance"]),
            "stellar_productivity": float(self.world.env.stellar.evaluate_current()["stellar_productivity"]),
            "morphology_enabled": bool(self.world.config.morphology.enabled),
            "avg_ocular_crest": (
                round(
                    float(np.mean([o.phenotype.ocular_crest for o in orgs])),
                    4,
                )
                if n > 0 and self.world.config.morphology.enabled
                else 0.0
            ),
            "avg_chitin_shell": (
                round(
                    float(np.mean([o.phenotype.chitin_shell for o in orgs])),
                    4,
                )
                if n > 0 and self.world.config.morphology.enabled
                else 0.0
            ),
            "avg_thermal_mantle": (
                round(
                    float(np.mean([o.phenotype.thermal_mantle for o in orgs])),
                    4,
                )
                if n > 0 and self.world.config.morphology.enabled
                else 0.0
            ),
            "communication_enabled": bool(self.world.config.communication.enabled),
            "signals_per_tick": int(self.world.env.comm.last_tick_emitted_count),
            "signals_emitted_total": int(self.world.env.comm.total_signals_emitted),
            "active_signals_count": len(self.world.env.comm.active_signals),
            "avg_emission_intensity": round(float(self.world.env.comm.last_tick_mean_intensity), 4),
            "avg_signal_received": (
                round(float(np.mean([o.last_signal_received for o in orgs])), 4)
                if n > 0 and self.world.config.communication.enabled
                else 0.0
            ),
            "mean_emission_gain": (
                round(
                    float(
                        np.mean(
                            [
                                o.genome.communication.emission_gain
                                for o in orgs
                                if o.genome.communication is not None
                            ]
                        )
                    ),
                    4,
                )
                if n > 0
                and self.world.config.communication.enabled
                and any(o.genome.communication is not None for o in orgs)
                else 0.0
            ),
            "mean_receiver_gain": (
                round(
                    float(
                        np.mean(
                            [
                                o.genome.communication.receiver_gain
                                for o in orgs
                                if o.genome.communication is not None
                            ]
                        )
                    ),
                    4,
                )
                if n > 0
                and self.world.config.communication.enabled
                and any(o.genome.communication is not None for o in orgs)
                else 0.0
            ),
            "mean_range_investment": (
                round(
                    float(
                        np.mean(
                            [
                                o.genome.communication.range_investment
                                for o in orgs
                                if o.genome.communication is not None
                            ]
                        )
                    ),
                    4,
                )
                if n > 0
                and self.world.config.communication.enabled
                and any(o.genome.communication is not None for o in orgs)
                else 0.0
            ),
            "comm_energy_per_tick": round(float(self.world.env.comm.last_tick_emission_energy), 4),
            "total_suppressed_emissions": int(self.world.env.comm.total_suppressed_emissions),
        }

        if record:
            self._window_births = 0
            self._window_deaths = 0
            self._window_mutations = 0
            self.history.append(point)
            self._record_lineage_frequencies(n)

        return point

    @staticmethod
    def _behavioral_diversity_metric(orgs: list) -> float:
        if not orgs:
            return 0.0
        counts: dict[str, int] = {}
        for o in orgs:
            counts[o.behavior_state] = counts.get(o.behavior_state, 0) + 1
        n = len(orgs)
        ent = -sum((c / n) * math.log(c / n) for c in counts.values() if c > 0)
        return round(ent / math.log(7), 4)

    @staticmethod
    def _mean_connection_density(orgs: list) -> float:
        dens = [o.brain.connection_density for o in orgs if o.brain is not None]
        if not dens:
            return 1.0
        return round(float(np.mean(dens)), 4)

    def _record_lineage_frequencies(self, total_pop: int) -> None:
        """Record top lineage shares at the current sampling tick."""
        if total_pop <= 0:
            self.lineage_history.append({"tick": self.world.tick, "shares": {}})
            return
        active = sorted(
            (l for l in self.world.lineages.values() if l.living_count > 0),
            key=lambda l: l.living_count,
            reverse=True,
        )[:6]
        shares = {
            f"L{l.lineage_id}": round(l.living_count / total_pop, 4)
            for l in active
        }
        self.lineage_history.append({"tick": self.world.tick, "shares": shares})

    def sample_snapshot(self) -> dict[str, Any]:
        """Compute, reset window accumulators, and append a telemetry sample."""
        return self.build_snapshot(record=True)

    def trait_distributions(self, bins: int = 12) -> dict[str, Any]:
        """Return histograms with consistent fixed GENE_BOUNDS bins across all traits."""
        orgs = self.world.organisms
        result: dict[str, Any] = {"population": len(orgs), "traits": {}}
        if not orgs:
            return result

        for name in GENE_NAMES:
            lo, hi = GENE_BOUNDS[name]
            vals = np.array([getattr(o.genome, name) for o in orgs], dtype=np.float64)
            edges = np.linspace(lo, hi, bins + 1)
            counts, _ = np.histogram(vals, bins=edges)
            result["traits"][name] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "bound_min": lo,
                "bound_max": hi,
                "bins": [
                    {
                        "start": round(float(edges[i]), 3),
                        "end": round(float(edges[i + 1]), 3),
                        "count": int(counts[i]),
                    }
                    for i in range(len(counts))
                ],
            }
        if self.world.config.morphology.enabled:
            for m_name in ("ocular_crest", "chitin_shell", "thermal_mantle"):
                m_vals = np.array(
                    [
                        getattr(o.genome.morphology, m_name)
                        if o.genome.morphology is not None
                        else 0.0
                        for o in orgs
                    ],
                    dtype=np.float64,
                )
                m_edges = np.linspace(0.0, 1.0, bins + 1)
                m_counts, _ = np.histogram(m_vals, bins=m_edges)
                result["traits"][m_name] = {
                    "mean": round(float(np.mean(m_vals)), 4),
                    "std": round(float(np.std(m_vals)), 4),
                    "min": round(float(np.min(m_vals)), 4),
                    "max": round(float(np.max(m_vals)), 4),
                    "bound_min": 0.0,
                    "bound_max": 1.0,
                    "bins": [
                        {
                            "start": round(float(m_edges[i]), 3),
                            "end": round(float(m_edges[i + 1]), 3),
                            "count": int(m_counts[i]),
                        }
                        for i in range(len(m_counts))
                    ],
                }
        return result

    def survival_analysis(self) -> dict[str, Any]:
        """Compute Kaplan-Meier survival curve accounting for right-censored living organisms."""
        events: list[tuple[int, bool]] = []
        for d in self.world.dead_records:
            events.append((int(d.age), True))  # observed death (uncensored)
        for o in self.world.organisms:
            events.append((int(o.age), False))  # still alive (right-censored)

        if not events:
            return {
                "total_observed": 0,
                "uncensored_deaths": 0,
                "censored_living": 0,
                "median_survival_age": None,
                "curve": [],
            }

        events.sort(key=lambda x: x[0])
        n_at_risk = len(events)
        surv = 1.0
        median_age: int | None = None
        curve: list[dict[str, Any]] = [{"age": 0, "survival_prob": 1.0, "at_risk": n_at_risk}]

        # Group by age bucket to produce compact, accurate step curve
        idx = 0
        total_events = len(events)
        while idx < total_events:
            t = events[idx][0]
            deaths_at_t = 0
            censored_at_t = 0
            while idx < total_events and events[idx][0] == t:
                if events[idx][1]:
                    deaths_at_t += 1
                else:
                    censored_at_t += 1
                idx += 1
            if deaths_at_t > 0 and n_at_risk > 0:
                surv *= 1.0 - (deaths_at_t / n_at_risk)
                if median_age is None and surv <= 0.5:
                    median_age = t
                curve.append(
                    {
                        "age": t,
                        "survival_prob": round(surv, 4),
                        "at_risk": n_at_risk,
                    }
                )
            n_at_risk -= deaths_at_t + censored_at_t

        # Downsample curve cleanly if very dense while preserving start/end
        if len(curve) > 80:
            step = max(1, len(curve) // 75)
            curve = curve[::step] + ([curve[-1]] if curve[-1] is not curve[::step][-1] else [])

        truncated = self.world.total_deaths > len(self.world.dead_records)
        note = (
            "Kaplan-Meier estimator treating living organisms as right-censored observations."
        )
        if truncated:
            note += (
                f" Note: dead_records buffer retains the most recent {len(self.world.dead_records)} "
                f"of {self.world.total_deaths} total deaths; older deceased organisms were evicted "
                "to bound memory, so long-horizon survival estimates reflect the retained window."
            )

        return {
            "total_observed": len(events),
            "uncensored_deaths": len(self.world.dead_records),
            "total_historical_deaths": self.world.total_deaths,
            "buffer_truncated": truncated,
            "censored_living": len(self.world.organisms),
            "median_survival_age": median_age,
            "note": note,
            "curve": curve,
        }

    def generation_comparison(self) -> list[dict[str, Any]]:
        """Group living and recent dead organisms by generation to compare trait shifts."""
        buckets: dict[int, list] = {}
        for o in self.world.organisms:
            buckets.setdefault(o.generation, []).append(o)
        for d in self.world.dead_records:
            buckets.setdefault(d.generation, []).append(d)

        rows: list[dict[str, Any]] = []
        for gen in sorted(buckets.keys()):
            group = buckets[gen]
            dead_in_gen = [g for g in group if not g.alive]
            rows.append(
                {
                    "generation": gen,
                    "count": len(group),
                    "living": sum(1 for g in group if g.alive),
                    "avg_speed": round(float(np.mean([g.genome.movement_speed for g in group])), 3),
                    "avg_body_size": round(float(np.mean([g.genome.body_size for g in group])), 3),
                    "avg_vision": round(float(np.mean([g.genome.vision_radius for g in group])), 2),
                    "avg_aggression": round(float(np.mean([g.genome.aggression for g in group])), 3),
                    "avg_disease_resistance": round(float(np.mean([g.genome.disease_resistance for g in group])), 3),
                    "avg_offspring": round(float(np.mean([g.offspring_count for g in group])), 3),
                    "avg_completed_lifespan": (
                        round(float(np.mean([g.age for g in dead_in_gen])), 2)
                        if dead_in_gen
                        else None
                    ),
                    "avg_age": round(float(np.mean([g.age for g in group])), 2),
                }
            )
        return rows[-30:]

    def correlation_analysis(self) -> dict[str, Any]:
        """Compute Pearson correlations between traits and completed lifespan / offspring.

        Separates completed lifespan (deceased organisms) from current age (all organisms)
        and includes explicit causal caveat.
        """
        dead = list(self.world.dead_records)
        all_sample = list(self.world.organisms) + dead
        if len(all_sample) < 5:
            return {
                "sample_size": len(all_sample),
                "completed_lifespan_sample_size": len(dead),
                "disclaimer": CORRELATION_DISCLAIMER,
                "correlations": [],
                "scatter_samples": [],
            }

        offspring_all = np.array([o.offspring_count for o in all_sample], dtype=np.float64)
        dead_ages = np.array([d.age for d in dead], dtype=np.float64) if len(dead) >= 5 else None

        def _pearson(x: np.ndarray, y: np.ndarray) -> float:
            sx = float(np.std(x))
            sy = float(np.std(y))
            if sx < 1e-9 or sy < 1e-9:
                return 0.0
            r = float(np.corrcoef(x, y)[0, 1])
            return 0.0 if math.isnan(r) else round(r, 4)

        correlations = []
        for name in GENE_NAMES:
            vals_all = np.array([getattr(o.genome, name) for o in all_sample], dtype=np.float64)
            r_lifespan = 0.0
            if dead_ages is not None:
                vals_dead = np.array([getattr(d.genome, name) for d in dead], dtype=np.float64)
                r_lifespan = _pearson(vals_dead, dead_ages)
            correlations.append(
                {
                    "trait": name,
                    "r_lifespan": r_lifespan,
                    "r_offspring": _pearson(vals_all, offspring_all),
                }
            )

        step = max(1, len(all_sample) // 180)
        scatter = [
            {
                "id": o.id,
                "role": o.phenotype.role,
                "alive": o.alive,
                "speed": round(o.genome.movement_speed, 3),
                "body_size": round(o.genome.body_size, 3),
                "vision_radius": round(o.genome.vision_radius, 2),
                "aggression": round(o.genome.aggression, 3),
                "age": o.age,
                "offspring": o.offspring_count,
                "generation": o.generation,
            }
            for o in all_sample[::step][:180]
        ]

        return {
            "sample_size": len(all_sample),
            "completed_lifespan_sample_size": len(dead),
            "disclaimer": CORRELATION_DISCLAIMER,
            "correlations": correlations,
            "scatter_samples": scatter,
        }

    def export_csv(self) -> str:
        """Export recorded time-series telemetry as CSV string."""
        rows = list(self.history)
        if not rows:
            return ""
        flat_rows = []
        for r in rows:
            copy_r = {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()}
            flat_rows.append(copy_r)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)
        return buf.getvalue()

    def export_json(self) -> str:
        """Export full analytics report as JSON string."""
        payload = {
            "config": self.world.config.model_dump(),
            "initialization_manifest": self.world.initialization_manifest,
            "tick": self.world.tick,
            "death_causes": self.world.death_cause_totals,
            "history": list(self.history),
            "lineage_history": list(self.lineage_history),
            "survival_analysis": self.survival_analysis(),
            "trait_distributions": self.trait_distributions(),
            "correlations": self.correlation_analysis(),
            "generations": self.generation_comparison(),
        }
        return json.dumps(payload, indent=2)
