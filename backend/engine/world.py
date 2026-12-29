"""World state container orchestrating organisms, environment, spatial indexes, and 8-stage execution (V2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import numpy as np

from .behavior import (
    capture_perceptions,
    compute_intentions_and_move,
    resolve_interactions,
)
from .communication import (
    compute_emission_energy_cost,
    sample_founder_communication,
)
from .config import SimulationConfig
from .environment import Environment
from .genetics import (
    EcologicalRole,
    Genome,
    create_founder_genome,
    sample_neural_mask,
    sample_neural_weights,
)
from .lost_ages import WorldHistoryArchive
from .morphology import sample_founder_morphology
from .kernel import ComputeConfig
from .kernel.neural_batch import BatchedNeuralEvaluator, materialize_lazy_neural_telemetry
from .kernel.spatial_csr import CSRGrid2D, capture_perceptions_batch, compute_intentions_and_move_fast
from .metabolism import step_metabolism_and_health
from .organism import Organism
from .reproduction import attempt_reproduction
from .rng import RandomStreams
from .spatial_index import SpatialHash
import time


@dataclass(slots=True)
class LineageRecord:
    """Summary telemetry for a genetic founder lineage."""

    lineage_id: int
    founder_role: EcologicalRole
    founded_tick: int
    strain_id: str = "default"
    total_members: int = 1
    living_count: int = 1
    max_generation: int = 1
    total_offspring: int = 0
    extinct_tick: int | None = None
    parent_lineage_id: int | None = None
    peak_population: int = 1
    peak_population_tick: int = 0
    last_observed_tick: int = 0
    last_living_org_id: int | None = None
    peak_population_known: bool = True

    def to_dict(self) -> dict:
        return {
            "lineage_id": self.lineage_id,
            "founder_role": self.founder_role,
            "founded_tick": self.founded_tick,
            "strain_id": self.strain_id,
            "total_members": self.total_members,
            "living_count": self.living_count,
            "max_generation": self.max_generation,
            "total_offspring": self.total_offspring,
            "extinct_tick": self.extinct_tick,
            "parent_lineage_id": self.parent_lineage_id,
            "peak_population": self.peak_population,
            "peak_population_tick": self.peak_population_tick,
            "last_observed_tick": self.last_observed_tick,
            "last_living_org_id": self.last_living_org_id,
            "peak_population_known": bool(self.peak_population_known),
        }


@dataclass(slots=True)
class TickSummary:
    """Per-tick event counts and energy accounting emitted by World.step()."""

    tick: int
    births: int = 0
    deaths: int = 0
    mutations: int = 0
    death_causes: dict[str, int] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)
    energy_ledger: dict[str, float] = field(default_factory=dict)


def _competition_strain_genome(
    strain: str,
    genome_rng: np.random.Generator,
    neural_enabled: bool,
    neural_rng: np.random.Generator,
    config: SimulationConfig,
) -> Genome:
    """Sample a competition founder genome for strain_a (Swift-Small) or strain_b (Armored-Large)."""
    if strain == "strain_a":
        raw = {
            "movement_speed": float(genome_rng.uniform(4.4, 5.4)),
            "vision_radius": float(genome_rng.uniform(95.0, 125.0)),
            "body_size": float(genome_rng.uniform(3.8, 5.0)),
            "basal_metabolic_rate": float(genome_rng.uniform(0.14, 0.22)),
            "max_energy": float(genome_rng.uniform(110.0, 150.0)),
            "lifespan": float(genome_rng.uniform(1600.0, 2200.0)),
            "reproduction_threshold": 0.62,
            "reproduction_investment": 0.34,
            "aggression": 0.15,
            "risk_tolerance": 0.65,
            "exploration_tendency": 0.78,
            "food_preference": 0.12,
            "temperature_tolerance": config.environment.base_temperature,
            "disease_resistance": 0.30,
            "pattern_hue": 165.0,
        }
    else:
        raw = {
            "movement_speed": float(genome_rng.uniform(2.0, 2.8)),
            "vision_radius": float(genome_rng.uniform(75.0, 100.0)),
            "body_size": float(genome_rng.uniform(8.8, 11.2)),
            "basal_metabolic_rate": float(genome_rng.uniform(0.16, 0.24)),
            "max_energy": float(genome_rng.uniform(210.0, 270.0)),
            "lifespan": float(genome_rng.uniform(2600.0, 3600.0)),
            "reproduction_threshold": 0.68,
            "reproduction_investment": 0.38,
            "aggression": 0.42,
            "risk_tolerance": 0.35,
            "exploration_tendency": 0.35,
            "food_preference": 0.18,
            "temperature_tolerance": config.environment.base_temperature,
            "disease_resistance": 0.55,
            "pattern_hue": 42.0,
        }
    weights = (
        sample_neural_weights(
            neural_rng,
            config.neural,
            comm_cfg=config.communication,
        )
        if neural_enabled
        else None
    )
    mask = (
        sample_neural_mask(
            neural_rng,
            config.neural,
            comm_cfg=config.communication,
        )
        if (neural_enabled and config.neural.connection_evolution)
        else None
    )
    return Genome.from_dict({**raw, "neural_weights": weights, "neural_mask": mask})


class World:
    """Complete simulation state for an EvoWorld 2D artificial-life ecosystem."""

    def __init__(
        self,
        config: SimulationConfig,
        custom_founders: list[tuple[Genome, float, float]] | None = None,
        custom_founders_mode: str | None = None,
        compute_config: ComputeConfig | None = None,
    ) -> None:
        self.config = config
        self.compute_config = compute_config or ComputeConfig.reference()
        self.custom_founders_mode = custom_founders_mode
        # Cosmetic phase is viewer metadata, never a simulation RNG stream.
        self.cosmetic_seed = (config.seed ^ 0x35D18F21) & 0x7FFFFFFF
        self.streams = RandomStreams.from_seed(config.seed)
        # Keep alias `rng` for compatibility with external inspection/tests
        self.rng = self.streams.behavior
        self.tick: int = 0
        self.env = Environment(
            config.world,
            config.environment,
            self.streams.terrain,
            echo_cfg=config.echo_field,
            stellar_cfg=config.stellar_cycle,
            comm_cfg=config.communication,
        )
        if self.compute_config.spatial_index_mode == "csr_numpy":
            self.org_index: Any = CSRGrid2D(
                cell_size=config.world.grid_cell_size,
                width=config.world.width,
                height=config.world.height,
            )
            f_csr: CSRGrid2D = CSRGrid2D(
                cell_size=config.world.grid_cell_size,
                width=config.world.width,
                height=config.world.height,
            )
            f_csr.rebuild(self.env.foods)
            self.env.food_index = f_csr
        else:
            self.org_index = SpatialHash(cell_size=config.world.grid_cell_size)

        self._neural_evaluator = (
            BatchedNeuralEvaluator() if self.compute_config.neural_kernel == "numpy_batched" else None
        )
        self._org_index_clean: bool = False
        self.enable_stage_profiling: bool = False
        self.last_stage_timings_ms: dict[str, float] = {}

        self.organisms: list[Organism] = []
        self.dead_records: deque[Organism] = deque(maxlen=config.analytics.max_dead_records)
        self.org_by_id: dict[int, Organism] = {}
        self.lineages: dict[int, LineageRecord] = {}
        self.event_log: deque[dict] = deque(maxlen=400)
        self.death_heatmap = np.zeros((self.env.rows, self.env.cols), dtype=np.int32)

        self.next_org_id: int = 1
        self.total_births: int = 0
        self.total_deaths: int = 0
        self.total_mutations: int = 0
        self.max_generation_seen: int = 1
        self.extinction_recorded: bool = False
        self.sandbox_modified: bool = False
        self.death_cause_totals: dict[str, int] = {
            "starvation": 0,
            "predation": 0,
            "disease": 0,
            "old_age": 0,
            "hazard": 0,
        }
        self.last_energy_ledger: dict[str, float] = {}
        self._pending_external_energy_added: float = 0.0
        self._pending_external_energy_removed: float = 0.0
        self.generation_archive: list[dict] = []
        self._archived_by_gen: dict[int, int] = {}
        self._archive_seen_by_gen: dict[int, int] = {}
        self._archive_elite_by_gen: dict[int, int] = {}
        self._archive_sampling_state_known: bool = True
        self.history_archive = WorldHistoryArchive()
        self._bootstrapping_founders: bool = True
        # Dedicated non-selective RNG so archive sampling never mutates primary evolutionary RNG streams
        self._archive_rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([int(config.seed), 909]))
        )

        if custom_founders is not None:
            for genome, x, y in custom_founders:
                if not self.env.is_passable(x, y):
                    x, y = self.env.find_passable_position(self.streams.spawn)
                self._spawn_founder_with_genome(genome, x, y, strain_id="custom")
        elif custom_founders_mode == "competition":
            self._spawn_competition_population()
        else:
            self._spawn_initial_population()
        self._bootstrapping_founders = False

        self.org_index.rebuild(self.organisms)
        self._org_index_clean = True
        self._archive_initial_generation()
        self.history_archive.bootstrap_world_start(self)
        self.initialization_manifest = self._build_initialization_manifest()

    def sync_neural_telemetry(self) -> None:
        """Materialize any deferred lazy neural arrays into rounded JSON-safe lists."""
        if self.compute_config.lazy_neural_telemetry:
            materialize_lazy_neural_telemetry(self.organisms)
            if self.dead_records:
                materialize_lazy_neural_telemetry(list(self.dead_records))

    def set_compute_config(self, compute_config: ComputeConfig) -> None:
        """Switch compute/spatial execution backend safely without altering biological state."""
        old_mode = self.compute_config.spatial_index_mode
        self.compute_config = compute_config
        if compute_config.spatial_index_mode == "csr_numpy" and old_mode != "csr_numpy":
            self.org_index = CSRGrid2D(
                cell_size=self.config.world.grid_cell_size,
                width=self.config.world.width,
                height=self.config.world.height,
            )
            self.org_index.rebuild(self.organisms)
            f_csr: CSRGrid2D = CSRGrid2D(
                cell_size=self.config.world.grid_cell_size,
                width=self.config.world.width,
                height=self.config.world.height,
            )
            f_csr.rebuild(self.env.foods)
            self.env.food_index = f_csr
        elif compute_config.spatial_index_mode == "dict_hash" and old_mode != "dict_hash":
            self.org_index = SpatialHash(cell_size=self.config.world.grid_cell_size)
            self.org_index.rebuild(self.organisms)
            fh: SpatialHash = SpatialHash(cell_size=self.config.world.grid_cell_size)
            fh.rebuild(self.env.foods)
            self.env.food_index = fh
        self._org_index_clean = True
        if compute_config.neural_kernel == "numpy_batched":
            if self._neural_evaluator is None:
                self._neural_evaluator = BatchedNeuralEvaluator()
            else:
                self._neural_evaluator.invalidate_cache()
        else:
            self._neural_evaluator = None

    def _build_initialization_manifest(self) -> dict:
        """Compute verifiable fingerprint of initial physical genomes, positions, and terrain."""
        physical_fingerprint = hashlib.sha256(
            json.dumps(
                [
                    {
                        "id": o.id,
                        "x": round(o.x, 8),
                        "y": round(o.y, 8),
                        "strain": o.strain_id,
                        "genes": [round(float(v), 8) for v in o.genome.as_array()],
                        **(
                            {
                                "morph": {
                                    k: round(float(v), 8)
                                    for k, v in o.genome.morphology.to_dict().items()
                                }
                            }
                            if o.genome.morphology is not None
                            else {}
                        ),
                    }
                    for o in self.organisms
                ],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        terrain_hash = hashlib.sha256(self.env.terrain.tobytes()).hexdigest()[:16]
        fertility_hash = hashlib.sha256(self.env.fertility.tobytes()).hexdigest()[:16]
        temp_map_hash = hashlib.sha256(self.env.local_temp_offset.tobytes()).hexdigest()[:16]
        food_hash = hashlib.sha256(
            json.dumps(
                [
                    {
                        "id": f.id,
                        "x": round(f.x, 8),
                        "y": round(f.y, 8),
                        "e": round(f.energy, 8),
                        "k": f.kind,
                    }
                    for f in self.env.foods
                ],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        lifecycle_hash = hashlib.sha256(
            json.dumps(
                [
                    {
                        "id": o.id,
                        "e": round(o.energy, 8),
                        "b": round(o.biomass_energy, 8),
                        "h": round(o.health, 8),
                        "age": o.age,
                        "ang": round(o.explore_angle, 8),
                    }
                    for o in self.organisms
                ],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        morphology_hash = hashlib.sha256(
            json.dumps(
                [
                    {
                        "id": o.id,
                        "morph": (
                            {k: round(float(v), 8) for k, v in o.genome.morphology.to_dict().items()}
                            if o.genome.morphology is not None
                            else None
                        ),
                    }
                    for o in self.organisms
                ],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        comm_founders_hash = hashlib.sha256(
            json.dumps(
                [
                    {
                        "id": o.id,
                        "comm": (
                            {k: round(float(v), 8) for k, v in o.genome.communication.to_dict().items()}
                            if o.genome.communication is not None
                            else None
                        ),
                    }
                    for o in self.organisms
                ],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        return {
            "seed": self.config.seed,
            "stream_seeds": self.streams.stream_seeds_manifest(),
            "custom_founders_mode": self.custom_founders_mode,
            "initial_count": len(self.organisms),
            "initial_food_count": len(self.env.foods),
            "terrain_hash": terrain_hash,
            "fertility_hash": fertility_hash,
            "temperature_map_hash": temp_map_hash,
            "food_hash": food_hash,
            "lifecycle_hash": lifecycle_hash,
            "physical_founders_hash": physical_fingerprint,
            "morphology_founders_hash": morphology_hash,
            "communication_founders_hash": comm_founders_hash,
        }

    def _spawn_founder_with_genome(
        self,
        genome: Genome,
        x: float,
        y: float,
        strain_id: str = "default",
    ) -> Organism:
        if self.config.morphology.enabled and genome.morphology is None:
            genome = Genome.from_dict(
                {
                    **genome.to_dict(),
                    "morphology": sample_founder_morphology(
                        self.streams.morphology, self.config.morphology
                    ).to_dict(),
                },
                strict=False,
            )
        if self.config.communication.enabled and genome.communication is None:
            genome = Genome.from_dict(
                {
                    **genome.to_dict(),
                    "communication": sample_founder_communication(
                        self.streams.communication, self.config.communication
                    ).to_dict(),
                },
                strict=False,
            )
        oid = self.next_org_id
        self.next_org_id += 1
        ang = float(self.streams.spawn.uniform(0.0, 2.0 * math.pi))
        org = Organism.create(
            org_id=oid,
            x=x,
            y=y,
            genome=genome,
            energy=genome.max_energy * 0.65,
            generation=1,
            parent_ids=(),
            lineage_id=oid,
            strain_id=strain_id,
            explore_angle=ang,
            neural_cfg=self.config.neural,
            brain_mode=self.config.behavior.brain_mode,
            trail_length=self.config.analytics.trail_length,
            morphology_cfg=self.config.morphology,
            comm_cfg=self.config.communication,
        )
        self.organisms.append(org)
        self.org_by_id[oid] = org
        self._org_index_clean = False
        self.lineages[oid] = LineageRecord(
            lineage_id=oid,
            founder_role=org.phenotype.role,
            founded_tick=self.tick,
            strain_id=strain_id,
            parent_lineage_id=None,
            peak_population=1,
            peak_population_tick=self.tick,
            last_observed_tick=self.tick,
            last_living_org_id=oid,
        )
        if not self._bootstrapping_founders:
            era = (
                self.env.stellar.evaluate_current()["current_era"]
                if self.env.stellar.enabled
                else "disabled"
            )
            self.history_archive.record_event(
                tick=self.tick,
                kind="lineage_emergence",
                severity="milestone",
                title=f"Lineage #{oid} Emerged ({org.phenotype.role})",
                detail=f"New {org.phenotype.role} lineage #{oid} (strain '{strain_id}') founded by #{oid} at tick {self.tick}.",
                stellar_era=str(era),
                data={"lineage_id": oid, "founder_role": org.phenotype.role, "strain_id": strain_id},
            )
        return org

    def _spawn_founder(
        self,
        role: EcologicalRole,
        strain_id: str | None = None,
        x: float | None = None,
        y: float | None = None,
    ) -> Organism:
        neural_enabled = self.config.behavior.brain_mode == "neural"
        genome = create_founder_genome(
            self.streams.genome,
            role=role,
            neural_enabled=neural_enabled,
            neural_cfg=self.config.neural,
            neural_rng=self.streams.neural,
            base_temp=self.config.environment.base_temperature,
            morphology_cfg=self.config.morphology,
            morphology_rng=self.streams.morphology,
            comm_cfg=self.config.communication,
            comm_rng=self.streams.communication,
        )
        if x is None or y is None or not self.env.is_passable(x, y):
            x, y = self.env.find_passable_position(self.streams.spawn)
        return self._spawn_founder_with_genome(
            genome,
            x,
            y,
            strain_id=strain_id or role,
        )

    def _spawn_initial_population(self) -> None:
        w_cfg = self.config.world
        for _ in range(w_cfg.initial_population):
            self._spawn_founder("herbivore", strain_id="herbivore")
        for _ in range(w_cfg.initial_omnivores):
            self._spawn_founder("omnivore", strain_id="omnivore")
        for _ in range(w_cfg.initial_predators):
            self._spawn_founder("carnivore", strain_id="predator")
        self._apply_initial_disease()

    def _spawn_competition_population(self) -> None:
        """Spawn two competing herbivore strains plus configured omnivores and predators."""
        w_cfg = self.config.world
        neural_enabled = self.config.behavior.brain_mode == "neural"
        n_a = w_cfg.initial_population // 2
        n_b = w_cfg.initial_population - n_a

        for _ in range(n_a):
            g = _competition_strain_genome(
                "strain_a",
                self.streams.genome,
                neural_enabled,
                self.streams.neural,
                self.config,
            )
            x, y = self.env.find_passable_position(self.streams.spawn)
            self._spawn_founder_with_genome(g, x, y, strain_id="strain_a")

        for _ in range(n_b):
            g = _competition_strain_genome(
                "strain_b",
                self.streams.genome,
                neural_enabled,
                self.streams.neural,
                self.config,
            )
            x, y = self.env.find_passable_position(self.streams.spawn)
            self._spawn_founder_with_genome(g, x, y, strain_id="strain_b")

        for _ in range(w_cfg.initial_omnivores):
            self._spawn_founder("omnivore", strain_id="omnivore")
        for _ in range(w_cfg.initial_predators):
            self._spawn_founder("carnivore", strain_id="predator")
        self._apply_initial_disease()

    def _apply_initial_disease(self) -> None:
        if (
            self.config.disease.enabled
            and self.config.disease.initial_infected > 0
            and self.organisms
        ):
            count = min(self.config.disease.initial_infected, len(self.organisms))
            chosen = self.streams.behavior.choice(len(self.organisms), size=count, replace=False)
            for idx in chosen:
                self.organisms[int(idx)].infected = True

    def _record_event(self, kind: str, message: str) -> None:
        self.event_log.append({"tick": self.tick, "kind": kind, "message": message})

    def resize_dead_records(self, new_max: int) -> None:
        """Resize dead_records deque and prune evicted deceased IDs from org_by_id."""
        if self.dead_records.maxlen == new_max:
            return
        old_list = list(self.dead_records)
        if len(old_list) > new_max:
            evicted = old_list[: len(old_list) - new_max]
            for ev in evicted:
                if not ev.alive:
                    self.org_by_id.pop(ev.id, None)
            old_list = old_list[len(old_list) - new_max :]
        self.dead_records = deque(old_list, maxlen=new_max)

    def _handle_deaths(self, newly_dead: list[Organism], summary: TickSummary) -> tuple[float, float]:
        if self.compute_config.lazy_neural_telemetry and newly_dead:
            materialize_lazy_neural_telemetry(newly_dead)
        carrion_added = 0.0
        death_unrecovered_loss = 0.0
        for org in newly_dead:
            cause = org.cause_of_death or "unknown"
            summary.deaths += 1
            summary.death_causes[cause] = summary.death_causes.get(cause, 0) + 1
            self.total_deaths += 1
            self.death_cause_totals[cause] = self.death_cause_totals.get(cause, 0) + 1

            r, c = self.env._tile_coords(org.x, org.y)
            self.death_heatmap[r, c] += 1
            if self.env.echo_cfg.enabled and self.env.echo_cfg.deposit_weight > 0.0:
                self.env.deposit_echo(
                    org.x,
                    org.y,
                    float(org.genome.body_size) * float(self.env.echo_cfg.deposit_weight),
                )

            # Conserved carrion drop for non-predation deaths bounded by biomass + remaining energy
            if cause != "predation":
                avail = max(0.0, org.biomass_energy + max(0.0, org.energy))
                dropped = self.env.add_carrion(org.x, org.y, avail * 0.65)
                carrion_added += dropped
                death_unrecovered_loss += avail - dropped

            lin = self.lineages.get(org.lineage_id)
            if lin is not None:
                lin.last_observed_tick = self.tick
                lin.last_living_org_id = org.id
                lin.living_count = max(0, lin.living_count - 1)
                if lin.living_count == 0 and lin.extinct_tick is None:
                    lin.extinct_tick = self.tick
                    era = (
                        str(self.env.stellar.evaluate_current()["current_era"])
                        if self.env.stellar.enabled
                        else "disabled"
                    )
                    self.history_archive.record_extinct_lineage(
                        lin=lin,
                        last_org=org,
                        extinct_tick=self.tick,
                        stellar_era=era,
                    )
                    self.history_archive.record_event(
                        tick=self.tick,
                        kind="lineage_extinction",
                        severity="extinction" if lin.total_members >= 2 else "normal",
                        title=f"Lineage #{lin.lineage_id} Extinguished ({lin.founder_role})",
                        detail=(
                            f"Lineage #{lin.lineage_id} ({lin.founder_role}, strain '{lin.strain_id}') ended at T={self.tick} "
                            f"(cause: {cause}, members: {lin.total_members}, max G{lin.max_generation})."
                        ),
                        stellar_era=era,
                        data={
                            "lineage_id": lin.lineage_id,
                            "founder_role": lin.founder_role,
                            "strain_id": lin.strain_id,
                            "total_members": lin.total_members,
                            "max_generation": lin.max_generation,
                            "peak_population": lin.peak_population,
                            "cause_of_death": cause,
                            "scope": "lineage_extinction",
                        },
                    )
                    if lin.total_members >= 3:
                        self._record_event(
                            "lineage",
                            f"Lineage #{lin.lineage_id} ({lin.founder_role}) went extinct at G{lin.max_generation}",
                        )

            if self.dead_records.maxlen == 0:
                if not org.alive:
                    self.org_by_id.pop(org.id, None)
            else:
                if len(self.dead_records) == self.dead_records.maxlen and self.dead_records:
                    evicted = self.dead_records[0]
                    if not evicted.alive:
                        self.org_by_id.pop(evicted.id, None)
                self.dead_records.append(org)
        return carrion_added, death_unrecovered_loss

    def _raw_energy_totals(self) -> tuple[float, float, float]:
        stored = float(sum(max(0.0, o.energy) for o in self.organisms))
        biomass = float(sum(o.biomass_energy for o in self.organisms))
        food = self.env.total_food_energy()
        return stored, biomass, food

    def compute_energy_balance(self) -> dict[str, float]:
        """Snapshot instantaneous stored organism energy, structural biomass, and food energy."""
        stored, biomass, food = self._raw_energy_totals()
        return {
            "organism_stored_energy": round(stored, 2),
            "organism_biomass_energy": round(biomass, 2),
            "world_food_energy": round(food, 2),
            "total_ecosystem_energy": round(stored + biomass + food, 2),
        }

    def density_heatmap(self) -> list[list[int]]:
        """Return current living organism count per terrain tile."""
        grid = np.zeros((self.env.rows, self.env.cols), dtype=np.int32)
        for o in self.organisms:
            r, c = self.env._tile_coords(o.x, o.y)
            grid[r, c] += 1
        return grid.tolist()

    def food_heatmap(self) -> list[list[int]]:
        """Return current food count per terrain tile."""
        grid = np.zeros((self.env.rows, self.env.cols), dtype=np.int32)
        for f in self.env.foods:
            r, c = self.env._tile_coords(f.x, f.y)
            grid[r, c] += 1
        return grid.tolist()

    def step(self) -> TickSummary:
        """Advance the entire ecosystem simulation by one fixed timestep in 8 explicit stages."""
        self.tick += 1
        summary = TickSummary(tick=self.tick)
        prof = self.enable_stage_profiling
        timings: dict[str, float] = {}

        # Capture exact pre-tick ecosystem energy (including subtracting any pending external sandbox delta)
        s0, b0, f0 = self._raw_energy_totals()
        e_before = (s0 + b0 + f0) - self._pending_external_energy_added + self._pending_external_energy_removed
        external_added = self._pending_external_energy_added
        external_removed = self._pending_external_energy_removed
        self._pending_external_energy_added = 0.0
        self._pending_external_energy_removed = 0.0

        # Environment cycle & resource update
        t0 = time.perf_counter() if prof else 0.0
        env_events, env_deltas = self.env.step(
            self.tick,
            self.streams.environment,
            fixed_dt=self.config.fixed_dt,
            population_count=len(self.organisms),
        )
        if prof:
            timings["env_step"] = (time.perf_counter() - t0) * 1000.0
        for msg in env_events:
            self._record_event("environment", msg)
            summary.events.append(msg)

        # Scheduled predator introduction experiment hook
        if (
            self.config.environment.predator_intro_tick is not None
            and self.tick == self.config.environment.predator_intro_tick
            and self.config.environment.predator_intro_count > 0
        ):
            added = 0
            for _ in range(self.config.environment.predator_intro_count):
                if len(self.organisms) >= self.config.world.max_population:
                    break
                pred = self._spawn_founder("carnivore", strain_id="predator_intro")
                external_added += pred.energy + pred.biomass_energy
                added += 1
            if added > 0:
                self._org_index_clean = False
            msg = f"Introduced {added} carnivore predators at tick {self.tick}"
            self._record_event("experiment", msg)
            summary.events.append(msg)

        if not self.organisms:
            if not self.extinction_recorded:
                self.extinction_recorded = True
                msg = f"Global extinction occurred at tick {self.tick}"
                self._record_event("extinction", msg)
                summary.events.append(msg)
            if self.config.communication.enabled:
                self.env.comm.age_and_publish((), self.tick)
                self.env.comm.last_tick_receptions = 0
                self.env.comm.last_tick_emission_energy = 0.0
            self.history_archive.observe_tick(self)
            s1, b1, f1 = self._raw_energy_totals()
            e_after = s1 + b1 + f1
            net_expected = (
                env_deltas["plant_energy_added"]
                + external_added
                - env_deltas["scarcity_energy_removed"]
                - env_deltas["carrion_energy_decayed"]
                - external_removed
            )
            residual = (e_after - e_before) - net_expected
            self.last_energy_ledger = {
                **self.compute_energy_balance(),
                "feeding_gained": 0.0,
                "predation_gained": 0.0,
                "metabolic_spent": 0.0,
                "communication_energy_spent": 0.0,
                "reproduction_dissipated": 0.0,
                "carrion_dropped": 0.0,
                "plant_energy_added": round(env_deltas["plant_energy_added"], 4),
                "external_energy_added": round(external_added, 4),
                "energy_residual": float(residual),
            }
            summary.energy_ledger = dict(self.last_energy_ledger)
            return summary

        self.extinction_recorded = False
        cc = self.compute_config
        use_csr = cc.spatial_index_mode == "csr_numpy"
        use_inc = cc.incremental_spatial_index

        # Stage 1: Ensure spatial index at tick-start positions & capture immutable perceptions
        tick_receptions = 0
        t0 = time.perf_counter() if prof else 0.0
        if not (use_inc and self._org_index_clean):
            self.org_index.rebuild(self.organisms)
        if not (use_csr and cc.neural_kernel == "numpy_batched"):
            # Reference & CSR-only path: uses self.org_index + self.env.food_index (SpatialHash or CSRGrid2D)
            # with exact scalar IEEE-754 operations so csr_only is bit-identical to reference across OS/libm.
            perceptions = capture_perceptions(
                self.organisms, self.org_index, self.env, morphology_cfg=self.config.morphology
            )
            if self.config.communication.enabled:
                tick_receptions = sum(p.signal_hits for p in perceptions.values())
            if prof:
                timings["s1_perceptions_and_rebuild"] = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter() if prof else 0.0
            neural_repro, attack_intent = compute_intentions_and_move(
                self.organisms,
                perceptions,
                self.env,
                self.config,
                self.streams.behavior,
                evaluator=self._neural_evaluator,
                lazy_telemetry=cc.lazy_neural_telemetry,
            )
            if prof:
                timings["s2_3_intentions_move"] = (time.perf_counter() - t0) * 1000.0
        else:
            pb = capture_perceptions_batch(
                self.organisms, self.env, morphology_cfg=self.config.morphology
            )
            if self.config.communication.enabled:
                tick_receptions = int(np.sum(pb.signal_hits))
            if prof:
                timings["s1_perceptions_and_rebuild"] = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter() if prof else 0.0
            ev = self._neural_evaluator
            if ev is None:
                ev = BatchedNeuralEvaluator()
                self._neural_evaluator = ev
            neural_repro, attack_intent = compute_intentions_and_move_fast(
                pb,
                self.env,
                self.config,
                self.streams.behavior,
                ev,
                lazy_neural_telemetry=cc.lazy_neural_telemetry,
            )
            if prof:
                timings["s2_3_intentions_move"] = (time.perf_counter() - t0) * 1000.0

        # Stage 3b: Charge communication emission costs and queue bounded pulses for next step
        comm_emission_spent = 0.0
        pending_pulses: list[tuple[int, int, float, float, float, float]] = []
        if self.config.communication.enabled:
            comm_cfg = self.config.communication
            thresh = float(comm_cfg.emission_threshold)
            self.env.comm.last_tick_receptions = tick_receptions
            self.env.comm.total_signal_receptions += tick_receptions
            for org in sorted(self.organisms, key=lambda o: o.id):
                drive = float(org._pending_signal_emit)
                org._pending_signal_emit = 0.0
                org.last_signal_emitted = 0.0
                org.last_signal_emit_suppressed = False
                if drive < thresh or org.genome.communication is None:
                    continue
                comm_gen = org.genome.communication
                intensity = min(
                    float(comm_cfg.max_intensity),
                    float(comm_cfg.max_intensity) * drive * (2.0 * float(comm_gen.emission_gain)),
                )
                if intensity <= 1e-6:
                    continue
                radius = float(comm_cfg.transmission_radius) * (
                    0.3 + 0.7 * float(comm_gen.range_investment)
                )
                req_cost = compute_emission_energy_cost(intensity, radius, comm_cfg)
                if org.energy >= req_cost:
                    org.energy -= req_cost
                    org.energy_spent_total += req_cost
                    org.comm_energy_spent_total += req_cost
                    comm_emission_spent += req_cost
                    org.signals_emitted_count += 1
                    org.last_signal_emitted = intensity
                    pending_pulses.append(
                        (org.id, org.lineage_id, org.x, org.y, intensity, radius)
                    )
                else:
                    org.last_signal_emit_suppressed = True
                    self.env.comm.total_suppressed_emissions += 1
            self.env.comm.last_tick_emission_energy = comm_emission_spent
            self.env.comm.total_emission_energy_spent += comm_emission_spent

        # Stage 4: Update spatial index at post-movement positions before any contact resolution
        t0 = time.perf_counter() if prof else 0.0
        self.org_index.rebuild(self.organisms)
        if prof:
            timings["s4_rebuild"] = (time.perf_counter() - t0) * 1000.0

        # Stage 5: Resolve feeding and combat using current post-movement positions
        t0 = time.perf_counter() if prof else 0.0
        predation_dead, interaction_energy = resolve_interactions(
            self.organisms,
            self.org_index,
            self.env,
            self.config,
            attack_intent,
            self.tick,
            self.streams.behavior,
        )
        if prof:
            timings["s5_interactions"] = (time.perf_counter() - t0) * 1000.0

        # Stage 6: Resolve metabolism, hazards, disease, and aging
        t0 = time.perf_counter() if prof else 0.0
        metabolic_dead, metabolic_spent = step_metabolism_and_health(
            self.organisms,
            self.org_index,
            self.env,
            self.config,
            self.tick,
            self.streams.behavior,
        )
        if prof:
            timings["s6_metabolism"] = (time.perf_counter() - t0) * 1000.0

        dead_seen: set[int] = set()
        newly_dead: list[Organism] = []
        for d in predation_dead + metabolic_dead:
            if d.id not in dead_seen:
                dead_seen.add(d.id)
                newly_dead.append(d)

        carrion_from_deaths = 0.0
        death_unrecovered_loss = 0.0
        if newly_dead:
            carrion_from_deaths, death_unrecovered_loss = self._handle_deaths(newly_dead, summary)

        living = [o for o in self.organisms if o.alive]

        # Stage 7: Resolve reproduction in shuffled order (no list-index bias)
        t0 = time.perf_counter() if prof else 0.0
        newborns: list[Organism] = []
        pop_count = len(living)
        repro_dissipated = 0.0
        if living:
            if use_inc and isinstance(self.org_index, CSRGrid2D):
                if newly_dead:
                    self.org_index.remove_many(newly_dead)
            elif not (use_inc and not newly_dead):
                self.org_index.rebuild(living)
            order = self.streams.behavior.permutation(len(living))
            for idx in order:
                if pop_count >= self.config.world.max_population:
                    break
                org = living[int(idx)]
                willingness = (
                    neural_repro.get(org.id)
                    if self.config.behavior.brain_mode == "neural"
                    else None
                )
                child, self.next_org_id, diss = attempt_reproduction(
                    org,
                    self.org_index,
                    self.env,
                    self.config,
                    self.next_org_id,
                    pop_count,
                    self.streams.mutation,
                    self.streams.behavior,
                    neural_willingness=willingness,
                    morphology_rng=self.streams.morphology,
                    comm_rng=self.streams.communication,
                )
                repro_dissipated += diss
                if child is not None:
                    newborns.append(child)
                    self.org_by_id[child.id] = child
                    pop_count += 1
                    summary.births += 1
                    summary.mutations += child.mutations_from_parent
                    self.total_births += 1
                    self.total_mutations += child.mutations_from_parent

                    lin = self.lineages.get(child.lineage_id)
                    if lin is not None:
                        lin.total_members += 1
                        lin.living_count += 1
                        lin.total_offspring += 1
                        lin.last_observed_tick = self.tick
                        lin.last_living_org_id = child.id
                        if lin.living_count > lin.peak_population:
                            lin.peak_population = lin.living_count
                            lin.peak_population_tick = self.tick
                        if child.generation > lin.max_generation:
                            lin.max_generation = child.generation
                    if child.lineage_id in self.lineages and self._is_milestone_gen(org.generation):
                        self._consider_elite_archive(org)
                    if self._is_milestone_gen(child.generation):
                        self._archive_organism_record(child)
                    if child.generation > self.max_generation_seen:
                        self.max_generation_seen = child.generation
                        self._record_event(
                            "evolution",
                            f"New generation milestone: G{child.generation} ({child.phenotype.role} #{child.id})",
                        )

        if newborns:
            living.extend(newborns)

        self.organisms = living
        # Keep spatial index synchronized after all births and deaths at end of tick
        if use_inc and isinstance(self.org_index, CSRGrid2D):
            if newborns:
                for child in newborns:
                    self.org_index.insert(child)
        elif not (use_inc and not newborns):
            self.org_index.rebuild(self.organisms)
        self._org_index_clean = True
        if prof:
            timings["s7_reproduction"] = (time.perf_counter() - t0) * 1000.0
            self.last_stage_timings_ms = timings

        if not self.organisms and not self.extinction_recorded:
            self.extinction_recorded = True
            msg = f"Global extinction occurred at tick {self.tick}"
            self._record_event("extinction", msg)
            summary.events.append(msg)

        # Publish newly emitted signals for next tick observation
        if self.config.communication.enabled:
            self.env.comm.age_and_publish(pending_pulses, self.tick)

        self.history_archive.observe_tick(self)

        # Stage 8: Exact energy conservation accounting & residual verification
        s1, b1, f1 = self._raw_energy_totals()
        e_after = s1 + b1 + f1
        total_inputs = env_deltas["plant_energy_added"] + external_added
        total_losses = (
            env_deltas["scarcity_energy_removed"]
            + env_deltas["carrion_energy_decayed"]
            + interaction_energy["feeding_conversion_loss"]
            + interaction_energy["combat_energy_spent"]
            + interaction_energy["predation_unrecovered_loss"]
            + metabolic_spent
            + comm_emission_spent
            + death_unrecovered_loss
            + repro_dissipated
            + external_removed
        )
        energy_residual = (e_after - e_before) - (total_inputs - total_losses)

        self.last_energy_ledger = {
            **self.compute_energy_balance(),
            "feeding_gained": round(interaction_energy["feeding_gained"], 3),
            "predation_gained": round(interaction_energy["predation_gained"], 3),
            "metabolic_spent": round(metabolic_spent, 3),
            "communication_energy_spent": round(comm_emission_spent, 4),
            "reproduction_dissipated": round(repro_dissipated, 3),
            "carrion_dropped": round(
                interaction_energy["carrion_dropped"] + carrion_from_deaths, 3
            ),
            "plant_energy_added": round(env_deltas["plant_energy_added"], 3),
            "external_energy_added": round(external_added, 3),
            "energy_residual": float(energy_residual),
        }
        summary.energy_ledger = dict(self.last_energy_ledger)
        return summary

    @staticmethod
    def _is_milestone_gen(gen: int) -> bool:
        return gen in (1, 3, 5, 10, 15, 25, 50, 75, 100, 150, 200) or (gen > 100 and gen % 25 == 0)

    def _build_archive_entry(
        self,
        org: Organism,
        *,
        sample_category: str,
        sampling_method: str,
        seen_candidates: int = 1,
    ) -> dict:
        maturity_age = self.config.evolution.maturity_age
        life_stage = "mature" if org.age >= maturity_age else "juvenile"
        return {
            "archive_id": f"{'EL' if sample_category == 'elite' else 'G'}{org.generation}_ID{org.id}_T{self.tick}",
            "generation": org.generation,
            "archived_tick": self.tick,
            "org_id": org.id,
            "lineage_id": org.lineage_id,
            "role": org.phenotype.role,
            "sample_category": sample_category,
            "sampling_method": sampling_method,
            "life_stage": life_stage,
            "seen_candidates": seen_candidates,
            "age_at_archive": org.age,
            "offspring_at_archive": org.offspring_count,
            "genome": org.genome.to_dict(),
            "brain_config": {
                "brain_mode": self.config.behavior.brain_mode,
                "input_size": self.config.neural.input_size,
                "hidden_size": self.config.neural.hidden_size,
                "output_size": self.config.neural.output_size,
                "architecture": self.config.neural.architecture,
                "sensory_mode": self.config.neural.sensory_mode,
                "motor_mode": self.config.neural.motor_mode,
                "memory_size": self.config.neural.memory_size,
                "connection_evolution": self.config.neural.connection_evolution,
                "init_mode": self.config.neural.init_mode,
                "neural_metabolic_cost": self.config.neural.neural_metabolic_cost,
                "initial_connection_density": self.config.neural.initial_connection_density,
                "weight_init_std": self.config.neural.weight_init_std,
            },
            "morphology_config": self.config.morphology.model_dump(),
            "communication_enabled": bool(self.config.communication.enabled),
            "controller_version": "comm_ext_v1" if self.config.communication.enabled else "core_v1",
            "communication_config": self.config.communication.model_dump(),
        }

    def inspect_organism(self, org_id: int) -> dict | None:
        """Build complete organism inspector payload including real parent/offspring morphology."""
        org = self.org_by_id.get(org_id)
        if org is None:
            for d in self.dead_records:
                if d.id == org_id:
                    org = d
                    break
        if org is None:
            return None

        parents_meta: list[dict] = []
        for pid in org.parent_ids:
            p = self.org_by_id.get(pid)
            if p is None:
                parents_meta.append({"id": int(pid), "available": False, "morphology": None})
            else:
                parents_meta.append(
                    {
                        "id": int(pid),
                        "available": True,
                        "generation": int(p.generation),
                        "alive": bool(p.alive),
                        "morphology": (
                            p.genome.morphology.to_dict() if p.genome.morphology is not None else None
                        ),
                    }
                )

        offspring_meta: list[dict] = []
        seen_children: set[int] = set()
        for cand in self.organisms + list(self.dead_records):
            if cand.id in seen_children:
                continue
            if org.id in cand.parent_ids:
                seen_children.add(cand.id)
                offspring_meta.append(
                    {
                        "id": int(cand.id),
                        "generation": int(cand.generation),
                        "alive": bool(cand.alive),
                        "morphology": (
                            cand.genome.morphology.to_dict()
                            if cand.genome.morphology is not None
                            else None
                        ),
                    }
                )
                if len(offspring_meta) >= 12:
                    break

        lin_hist = {
            "parents": parents_meta,
            "offspring": offspring_meta,
            "retained_dead_records": len(self.dead_records),
        }
        details = org.to_inspector_dict(
            effective_illumination=self.env.effective_illumination,
            morphology_cfg=self.config.morphology,
            comm_cfg=self.config.communication,
            lineage_morphology=lin_hist,
        )
        details["appearance"] = {"version": 1, "cosmetic_seed": self.cosmetic_seed}
        details["source_tick"] = self.tick if org.alive else org.death_tick
        return details

    def _archive_organism_record(
        self,
        org: Organism,
        max_per_gen: int | None = None,
        max_total: int = 120,
    ) -> bool:
        """Role-stratified, lineage-diverse reservoir sampling for representative population archives."""
        rep_cap = max_per_gen if max_per_gen is not None else self.config.analytics.archive_representative_per_gen
        gen = org.generation
        seen_n = self._archive_seen_by_gen.get(gen, 0) + 1
        self._archive_seen_by_gen[gen] = seen_n

        existing_indices = [
            idx
            for idx, r in enumerate(self.generation_archive)
            if int(r["generation"]) == gen and r.get("sample_category", "representative") == "representative"
        ]
        if any(int(self.generation_archive[idx]["org_id"]) == org.id for idx in existing_indices):
            return False

        entry = self._build_archive_entry(
            org,
            sample_category="representative",
            sampling_method="diversity_biased_stratified_reservoir",
            seen_candidates=seen_n,
        )

        if len(existing_indices) < rep_cap:
            if len(self.generation_archive) >= max_total:
                return False
            self.generation_archive.append(entry)
            self._archived_by_gen[gen] = self._archived_by_gen.get(gen, 0) + 1
            return True

        # Deterministic per-candidate hash RNG prevents reservoir state drift across save/restore
        draw_rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([int(self.config.seed), 909, gen, org.id, seen_n]))
        )
        j = int(draw_rng.integers(0, seen_n))
        if j < rep_cap:
            existing_roles = [self.generation_archive[i]["role"] for i in existing_indices]
            existing_lins = [self.generation_archive[i]["lineage_id"] for i in existing_indices]
            role_counts = {r: existing_roles.count(r) for r in set(existing_roles)}
            lin_counts = {l: existing_lins.count(l) for l in set(existing_lins)}

            # Only replace if candidate improves or preserves role/lineage balance
            def _redundancy(idx: int) -> tuple[int, int]:
                rec = self.generation_archive[idx]
                return (role_counts.get(rec["role"], 0), lin_counts.get(rec["lineage_id"], 0))

            target_idx = max(existing_indices, key=_redundancy)
            self.generation_archive[target_idx] = entry
            return True
        return False

    def _consider_elite_archive(self, org: Organism, max_total: int = 120) -> bool:
        """Archive high-reproduction mature organisms strictly in the separate 'elite' category."""
        elite_cap = self.config.analytics.archive_elite_per_gen
        if elite_cap <= 0 or org.offspring_count <= 0:
            return False
        gen = org.generation
        elite_indices = [
            idx
            for idx, r in enumerate(self.generation_archive)
            if int(r["generation"]) == gen and r.get("sample_category") == "elite"
        ]
        # Update existing elite entry for this org cleanly if already present
        for idx in elite_indices:
            if int(self.generation_archive[idx]["org_id"]) == org.id:
                self.generation_archive[idx] = self._build_archive_entry(
                    org, sample_category="elite", sampling_method="reproductive_elite"
                )
                return True

        entry = self._build_archive_entry(
            org, sample_category="elite", sampling_method="reproductive_elite"
        )
        if len(elite_indices) < elite_cap:
            if len(self.generation_archive) >= max_total:
                return False
            self.generation_archive.append(entry)
            self._archived_by_gen[gen] = self._archived_by_gen.get(gen, 0) + 1
            self._archive_elite_by_gen[gen] = self._archive_elite_by_gen.get(gen, 0) + 1
            return True

        # Replace lowest-offspring elite ONLY if candidate strictly outperforms it
        worst_idx = min(
            elite_indices,
            key=lambda i: (
                int(self.generation_archive[i].get("offspring_at_archive", 0)),
                int(self.generation_archive[i].get("age_at_archive", 0)),
            ),
        )
        worst = self.generation_archive[worst_idx]
        if (org.offspring_count, org.age) > (
            int(worst.get("offspring_at_archive", 0)),
            int(worst.get("age_at_archive", 0)),
        ):
            self.generation_archive[worst_idx] = entry
            return True
        return False

    def _archive_initial_generation(self) -> None:
        """Archive role-stratified, lineage-diverse Generation 1 founders deterministically without perturbing sim RNG."""
        if not self.organisms:
            return
        rep_cap = self.config.analytics.archive_representative_per_gen
        by_role: dict[str, list[Organism]] = {"herbivore": [], "omnivore": [], "carnivore": []}
        for o in self.organisms:
            by_role.setdefault(o.phenotype.role, []).append(o)

        role_orders: dict[str, list[Organism]] = {}
        for r, pool in by_role.items():
            if not pool:
                role_orders[r] = []
                continue
            perm = self._archive_rng.permutation(len(pool))
            role_orders[r] = [pool[int(i)] for i in perm]

        selected: list[Organism] = []
        used_ids: set[int] = set()
        used_lineages: set[int] = set()
        round_idx = 0
        while len(selected) < rep_cap and any(round_idx < len(v) for v in role_orders.values()):
            for r in ("herbivore", "omnivore", "carnivore"):
                pool = role_orders.get(r, [])
                if round_idx < len(pool) and len(selected) < rep_cap:
                    # Prefer distinct lineage if available later in role pool
                    cand = pool[round_idx]
                    if cand.lineage_id in used_lineages:
                        alt = next((x for x in pool[round_idx:] if x.lineage_id not in used_lineages and x.id not in used_ids), None)
                        if alt is not None:
                            cand = alt
                    if cand.id not in used_ids:
                        selected.append(cand)
                        used_ids.add(cand.id)
                        used_lineages.add(cand.lineage_id)
            round_idx += 1

        self._archive_seen_by_gen[1] = len(self.organisms)
        for o in selected:
            entry = self._build_archive_entry(
                o,
                sample_category="representative",
                sampling_method="role_stratified_initial",
                seen_candidates=len(self.organisms),
            )
            self.generation_archive.append(entry)
            self._archived_by_gen[1] = self._archived_by_gen.get(1, 0) + 1
