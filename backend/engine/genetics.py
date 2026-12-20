"""Genotype representation, phenotype expression, evolutionary trade-offs, and genetic operators (V2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
import numpy as np

from .communication import (
    CommunicationGenotype,
    crossover_communication,
    mutate_communication,
    sample_founder_communication,
)
from .config import (
    CommunicationConfig,
    MorphologyConfig,
    NeuralConfig,
    effective_neural_dims,
)
from .morphology import (
    MorphologyGenotype,
    crossover_morphology,
    express_morphology_effects,
    mutate_morphology,
    sample_founder_morphology,
)

EcologicalRole = Literal["herbivore", "omnivore", "carnivore"]

GENE_BOUNDS: dict[str, tuple[float, float]] = {
    "movement_speed": (0.8, 7.5),
    "vision_radius": (25.0, 180.0),
    "body_size": (3.0, 16.0),
    "basal_metabolic_rate": (0.06, 0.90),
    "max_energy": (60.0, 360.0),
    "lifespan": (600.0, 6500.0),
    "reproduction_threshold": (0.42, 0.88),
    "reproduction_investment": (0.18, 0.52),
    "aggression": (0.0, 1.0),
    "risk_tolerance": (0.0, 1.0),
    "exploration_tendency": (0.0, 1.0),
    "food_preference": (0.0, 1.0),
    "temperature_tolerance": (-5.0, 42.0),
    "disease_resistance": (0.0, 1.0),
    # V3 Heritable behavioral genes with biological cost/behavior coupling
    "memory_retention": (0.0, 1.0),
    "social_affinity": (0.0, 1.0),
    "foraging_persistence": (0.0, 1.0),
}

_LEGACY_CORE_14_GENES: tuple[str, ...] = (
    "movement_speed",
    "vision_radius",
    "body_size",
    "basal_metabolic_rate",
    "max_energy",
    "lifespan",
    "reproduction_threshold",
    "reproduction_investment",
    "aggression",
    "risk_tolerance",
    "exploration_tendency",
    "food_preference",
    "temperature_tolerance",
    "disease_resistance",
)
_V3_BEHAVIOR_GENES: tuple[str, ...] = (
    "memory_retention",
    "social_affinity",
    "foraging_persistence",
)

GENE_NAMES: tuple[str, ...] = tuple(GENE_BOUNDS.keys())
_GENE_LOW = np.array([GENE_BOUNDS[g][0] for g in GENE_NAMES], dtype=np.float64)
_GENE_HIGH = np.array([GENE_BOUNDS[g][1] for g in GENE_NAMES], dtype=np.float64)
_GENE_SPAN = _GENE_HIGH - _GENE_LOW


@dataclass(slots=True)
class Genome:
    """Inheritable genotype of an organism."""

    movement_speed: float
    vision_radius: float
    body_size: float
    basal_metabolic_rate: float
    max_energy: float
    lifespan: float
    reproduction_threshold: float
    reproduction_investment: float
    aggression: float
    risk_tolerance: float
    exploration_tendency: float
    food_preference: float
    temperature_tolerance: float
    disease_resistance: float
    memory_retention: float = 0.5
    social_affinity: float = 0.5
    foraging_persistence: float = 0.5
    neural_weights: np.ndarray | None = field(default=None)
    neural_mask: np.ndarray | None = field(default=None)
    # Non-adaptive inherited visual clade marker in [0, 360) for lineage recognition
    pattern_hue: float = 160.0
    morphology: MorphologyGenotype | None = None
    communication: CommunicationGenotype | None = None

    def as_array(self) -> np.ndarray:
        """Return the 14 scalar genes as a float64 NumPy array in GENE_NAMES order."""
        return np.array(
            [getattr(self, name) for name in GENE_NAMES],
            dtype=np.float64,
        )

    def normalized_array(self) -> np.ndarray:
        """Return scalar genes normalized to [0, 1] relative to GENE_BOUNDS."""
        return (self.as_array() - _GENE_LOW) / _GENE_SPAN

    def to_dict(self) -> dict:
        """Serialize genotype to a JSON-safe dictionary preserving full precision."""
        data: dict = {name: float(getattr(self, name)) for name in GENE_NAMES}
        data["pattern_hue"] = float(self.pattern_hue)
        if self.neural_weights is not None:
            data["neural_weights"] = [float(w) for w in self.neural_weights]
        else:
            data["neural_weights"] = None
        if self.neural_mask is not None:
            data["neural_mask"] = [int(round(v)) for v in self.neural_mask]
        else:
            data["neural_mask"] = None
        if self.morphology is not None:
            data["morphology"] = self.morphology.to_dict()
        else:
            data["morphology"] = None
        if self.communication is not None:
            data["communication"] = self.communication.to_dict()
        else:
            data["communication"] = None
        return data

    @classmethod
    def from_dict(cls, data: dict, strict: bool = False) -> "Genome":
        """Reconstruct and validate a Genome from a dictionary.

        When `strict=True`, out-of-bounds physical genes, hues, or neural weights
        raise ValueError instead of being silently clipped.
        """
        kwargs: dict[str, float] = {}
        for name in GENE_NAMES:
            lo, hi = GENE_BOUNDS[name]
            if name not in data:
                if name in _V3_BEHAVIOR_GENES:
                    kwargs[name] = 0.5
                    continue
                raise KeyError(name)
            val = float(data[name])
            if not np.isfinite(val):
                raise ValueError(f"Non-finite value for gene '{name}': {val}")
            if strict and (val < lo - 1e-6 or val > hi + 1e-6):
                raise ValueError(
                    f"Gene '{name}' value {val} outside permitted bounds [{lo}, {hi}]"
                )
            kwargs[name] = float(np.clip(val, lo, hi))
        raw_weights = data.get("neural_weights")
        weights = None
        if raw_weights is not None:
            weights = np.array(raw_weights, dtype=np.float64)
            if not np.all(np.isfinite(weights)):
                raise ValueError("Non-finite neural weight in genome")
            if strict and np.any((weights < -4.0 - 1e-4) | (weights > 4.0 + 1e-4)):
                raise ValueError("Neural weight outside permitted bounds [-4.0, 4.0]")
        raw_mask = data.get("neural_mask")
        mask = None
        if raw_mask is not None:
            mask = np.array(raw_mask, dtype=np.float64)
            if not np.all(np.isfinite(mask)):
                raise ValueError("Non-finite value in neural_mask")
            if strict:
                if weights is not None and mask.shape != weights.shape:
                    raise ValueError(
                        f"neural_mask length {mask.shape[0]} != neural_weights length {weights.shape[0]}"
                    )
                if np.any((mask != 0.0) & (mask != 1.0)):
                    raise ValueError("neural_mask entries must strictly be 0 or 1")
            mask = (mask > 0.5).astype(np.float64)
        raw_hue = float(data.get("pattern_hue", 160.0))
        if not np.isfinite(raw_hue):
            raise ValueError(f"Non-finite pattern_hue: {raw_hue}")
        if strict and (raw_hue < -1e-6 or raw_hue > 360.0 + 1e-6):
            raise ValueError(f"pattern_hue {raw_hue} outside [0, 360]")
        hue = raw_hue % 360.0
        raw_morph = data.get("morphology")
        morph: MorphologyGenotype | None = None
        if raw_morph is not None:
            morph = MorphologyGenotype.from_dict(raw_morph, strict=strict)
        raw_comm = data.get("communication")
        comm: CommunicationGenotype | None = None
        if raw_comm is not None:
            comm = CommunicationGenotype.from_dict(raw_comm, strict=strict)
        return cls(
            **kwargs,
            neural_weights=weights,
            neural_mask=mask,
            pattern_hue=hue,
            morphology=morph,
            communication=comm,
        )


@dataclass(slots=True)
class Phenotype:
    """Expressed physical, metabolic, sensory, morphological, and ecological traits."""

    role: EcologicalRole
    max_speed: float
    acceleration: float
    vision_radius: float
    body_radius: float
    max_energy: float
    max_health: float
    max_age: int
    reproduction_energy_threshold: float
    reproduction_investment: float
    bite_damage: float
    armor_reduction: float
    biomass_energy: float
    plant_efficiency: float
    meat_efficiency: float
    metabolic_cost_base: float
    movement_cost_factor: float
    vision_cost: float
    immunity_cost: float
    thermal_optimum: float
    thermal_tolerance_width: float
    # Connected mechanical morphology metrics for rendering & physics
    body_shape: str
    elongation: float
    sensory_crest_scale: float
    jaw_scale: float
    fin_scale: float
    # P1-C expressed morphology breakdown (neutral zeros when disabled)
    base_armor_reduction: float = 0.0
    morphology_enabled: bool = False
    ocular_crest: float = 0.0
    chitin_shell: float = 0.0
    thermal_mantle: float = 0.0
    chitin_armor_bonus: float = 0.0
    chitin_speed_penalty_fraction: float = 0.0
    chitin_move_cost_multiplier: float = 1.0
    mantle_tolerance_bonus: float = 0.0
    ocular_maintenance_cost: float = 0.0
    chitin_maintenance_cost: float = 0.0
    mantle_maintenance_cost: float = 0.0
    morphology_maintenance_cost: float = 0.0


def classify_ecological_role(food_preference: float) -> EcologicalRole:
    """Map continuous food_preference gene [0, 1] to ecological role."""
    if food_preference < 0.35:
        return "herbivore"
    if food_preference > 0.65:
        return "carnivore"
    return "omnivore"


def express_phenotype(
    genome: Genome,
    morphology_cfg: MorphologyConfig | None = None,
) -> Phenotype:
    """Compute phenotype and connected morphology with explicit biological trade-offs."""
    role = classify_ecological_role(genome.food_preference)
    size_norm = genome.body_size / 8.0

    body_radius = genome.body_size
    max_health = 45.0 + genome.body_size * 10.5
    structural_energy_cap = 140.0 + genome.body_size * 22.0
    max_energy = min(genome.max_energy, structural_energy_cap)

    # Structural biomass energy (used for conserved predation/carrion accounting)
    biomass_energy = 14.0 + genome.body_size * 10.5

    # Morphology coupled to mechanics:
    # Higher speed relative to size yields streamlined elongated body; larger size yields armored carapace.
    speed_size_ratio = genome.movement_speed / max(3.0, genome.body_size)
    elongation = float(np.clip(0.95 + speed_size_ratio * 0.55, 0.9, 1.75))
    armor_reduction_base = float(
        np.clip(0.03 * (size_norm ** 1.1) + 0.08 * genome.disease_resistance, 0.02, 0.32)
    )

    # Mass & armor reduce agility/top speed while raising kinetic cost
    mass_factor = size_norm ** 1.35
    max_speed_base = (
        genome.movement_speed
        * (1.0 / (0.82 + 0.18 * size_norm))
        * (1.0 - armor_reduction_base * 0.22)
    )
    acceleration = 0.54 / (0.65 + 0.35 * size_norm)

    # Diet specialization trade-off (convex specialist advantage)
    pref = genome.food_preference
    plant_efficiency = max(0.05, 0.94 * ((1.0 - pref) ** 0.72))
    meat_efficiency = max(0.05, 0.92 * (pref ** 0.72))

    # Combat capability scales with body size, aggression, and carnivory
    bite_damage = 8.0 + genome.body_size * 2.1 + genome.aggression * 16.0 + pref * 12.0

    # Metabolic trade-off costs (per tick)
    metabolic_cost_base = genome.basal_metabolic_rate * (0.45 + 0.55 * (size_norm ** 1.45))
    movement_cost_factor_base = 0.017 * mass_factor / (0.9 + 0.1 * elongation)
    vision_cost = 0.0014 * (genome.vision_radius ** 1.15)
    immunity_cost = 0.045 * (genome.disease_resistance ** 1.4)

    thermal_tolerance_width_base = 7.5 + genome.body_size * 0.45

    mbd = express_morphology_effects(
        genome.morphology,
        base_armor=armor_reduction_base,
        base_max_speed=max_speed_base,
        base_move_cost_factor=movement_cost_factor_base,
        base_thermal_width=thermal_tolerance_width_base,
        cfg=morphology_cfg,
    )

    if role == "carnivore":
        body_shape = "predator_dart"
    elif role == "omnivore":
        body_shape = "hex_forager"
    else:
        body_shape = "oval_grazer"

    sensory_crest_scale = float(np.clip((genome.vision_radius - 25.0) / 155.0, 0.1, 1.0))
    jaw_scale = float(np.clip(0.2 + 0.5 * pref + 0.3 * genome.aggression, 0.15, 1.0))
    fin_scale = float(np.clip((genome.movement_speed - 0.8) / 6.7, 0.1, 1.0))

    return Phenotype(
        role=role,
        max_speed=mbd.effective_max_speed,
        acceleration=acceleration,
        vision_radius=genome.vision_radius,
        body_radius=body_radius,
        max_energy=max_energy,
        max_health=max_health,
        max_age=int(round(genome.lifespan)),
        reproduction_energy_threshold=max_energy * genome.reproduction_threshold,
        reproduction_investment=genome.reproduction_investment,
        bite_damage=bite_damage,
        armor_reduction=mbd.effective_armor_reduction,
        biomass_energy=biomass_energy,
        plant_efficiency=plant_efficiency,
        meat_efficiency=meat_efficiency,
        metabolic_cost_base=metabolic_cost_base,
        movement_cost_factor=mbd.effective_move_cost_factor,
        vision_cost=vision_cost,
        immunity_cost=immunity_cost,
        thermal_optimum=genome.temperature_tolerance,
        thermal_tolerance_width=mbd.effective_thermal_tolerance_width,
        body_shape=body_shape,
        elongation=elongation,
        sensory_crest_scale=sensory_crest_scale,
        jaw_scale=jaw_scale,
        fin_scale=fin_scale,
        base_armor_reduction=armor_reduction_base,
        morphology_enabled=mbd.enabled,
        ocular_crest=mbd.ocular_crest,
        chitin_shell=mbd.chitin_shell,
        thermal_mantle=mbd.thermal_mantle,
        chitin_armor_bonus=mbd.chitin_armor_bonus,
        chitin_speed_penalty_fraction=mbd.chitin_speed_penalty_fraction,
        chitin_move_cost_multiplier=mbd.chitin_move_cost_multiplier,
        mantle_tolerance_bonus=mbd.mantle_tolerance_bonus,
        ocular_maintenance_cost=mbd.ocular_maintenance_cost,
        chitin_maintenance_cost=mbd.chitin_maintenance_cost,
        mantle_maintenance_cost=mbd.mantle_maintenance_cost,
        morphology_maintenance_cost=mbd.total_maintenance_cost,
    )


def neural_weight_count(
    neural_cfg: NeuralConfig,
    comm_cfg: CommunicationConfig | None = None,
) -> int:
    """Total scalar parameters for feedforward/recurrent MLP + optional persistent memory and comm I/O."""
    i, o, _ = effective_neural_dims(neural_cfg, comm_cfg)
    h = neural_cfg.hidden_size
    base = i * h + h + h * o + o
    rec = (h * h) if neural_cfg.architecture == "recurrent" else 0
    mem = (2 * h * neural_cfg.memory_size) if neural_cfg.memory_size > 0 else 0
    return base + rec + mem


def sample_neural_weights(
    neural_rng: np.random.Generator,
    neural_cfg: NeuralConfig,
    comm_cfg: CommunicationConfig | None = None,
) -> np.ndarray:
    """Sample initial neural weights from the dedicated neural RNG stream.

    Supports:
    - `random`: Xavier-scaled isotropic normal initialization (zero prior knowledge).
    - `behavior_informed`: Explicit weak sensory-motor priors (foraging toward food,
      evading threats, baseline locomotion, extended hazard evasion) plus exploratory noise.
      Communication extension weights remain unbiased random draws without scripted signal meaning.
    """
    i, o, _ = effective_neural_dims(neural_cfg, comm_cfg)
    h = neural_cfg.hidden_size
    is_rec = neural_cfg.architecture == "recurrent"
    m = neural_cfg.memory_size

    s1 = neural_cfg.weight_init_std / np.sqrt(max(1, i))
    s2 = neural_cfg.weight_init_std / np.sqrt(max(1, h))
    w1 = neural_rng.normal(0.0, s1, size=(i, h))
    b1 = neural_rng.normal(0.0, 0.05, size=h)
    w2 = neural_rng.normal(0.0, s2, size=(h, o))
    b2 = neural_rng.normal(0.0, 0.05, size=o)

    if neural_cfg.init_mode == "behavior_informed" and h >= 4:
        # Explicitly documented built-in prior relays on core hidden units 0..3 (never shifts comm I/O)
        core_in = neural_cfg.input_size
        w1[3, 0] += 0.9
        w1[4, 1] += 0.9
        w1[6, 0] -= 0.9
        w1[7, 1] -= 0.9
        w1[9, 2] += 0.7
        w1[10, 3] += 0.7
        if core_in >= 20:
            # Extended sensory channels 18=haz_dir_x, 19=haz_dir_y repel strongly from hazards
            w1[18, 0] += 0.8
            w1[19, 1] += 0.8
        w2[0, 0] += 1.1
        w2[1, 1] += 1.1
        w2[2, 0] += 0.4
        w2[3, 1] += 0.4
        b2[2] += 0.5
        b2[4] -= 0.8
        b2[5] += 0.3

    parts = [w1.ravel(), b1, w2.ravel(), b2]
    if is_rec:
        s_rec = min(0.35, neural_cfg.weight_init_std) / np.sqrt(max(1, h))
        w_rec = neural_rng.normal(0.0, s_rec, size=(h, h))
        if neural_cfg.init_mode == "behavior_informed":
            np.fill_diagonal(w_rec, w_rec.diagonal() + 0.25)
        parts.append(w_rec.ravel())
    if m > 0:
        s_mem = neural_cfg.weight_init_std / np.sqrt(max(1, m + h))
        w_mem_in = neural_rng.normal(0.0, s_mem, size=(m, h))
        w_mem_out = neural_rng.normal(0.0, s_mem, size=(h, m))
        parts.extend([w_mem_in.ravel(), w_mem_out.ravel()])

    return np.clip(np.concatenate(parts), -4.0, 4.0).astype(np.float64)


def sample_neural_mask(
    neural_rng: np.random.Generator,
    neural_cfg: NeuralConfig,
    comm_cfg: CommunicationConfig | None = None,
) -> np.ndarray:
    """Sample binary synapse mask in {0, 1} for evolvable neural connectivity."""
    n = neural_weight_count(neural_cfg, comm_cfg)
    mask = (neural_rng.random(n) < neural_cfg.initial_connection_density).astype(np.float64)
    if np.mean(mask) < 0.25 and n > 0:
        mask[: max(1, n // 4)] = 1.0
    return mask


def create_founder_genome(
    genome_rng: np.random.Generator,
    role: EcologicalRole = "herbivore",
    neural_enabled: bool = False,
    neural_cfg: NeuralConfig | None = None,
    neural_rng: np.random.Generator | None = None,
    base_temp: float = 20.0,
    morphology_cfg: MorphologyConfig | None = None,
    morphology_rng: np.random.Generator | None = None,
    comm_cfg: CommunicationConfig | None = None,
    comm_rng: np.random.Generator | None = None,
) -> Genome:
    """Sample a founder genome using separate physical and neural RNG streams."""
    if role == "herbivore":
        food_pref = float(genome_rng.uniform(0.02, 0.25))
        aggression = float(genome_rng.uniform(0.05, 0.35))
        body_size = float(genome_rng.uniform(4.8, 8.5))
        speed = float(genome_rng.uniform(2.2, 4.2))
        vision = float(genome_rng.uniform(65.0, 120.0))
        max_energy = float(genome_rng.uniform(135.0, 210.0))
        hue = float(genome_rng.uniform(125.0, 175.0))
    elif role == "carnivore":
        food_pref = float(genome_rng.uniform(0.75, 0.98))
        aggression = float(genome_rng.uniform(0.60, 0.95))
        body_size = float(genome_rng.uniform(6.5, 10.2))
        speed = float(genome_rng.uniform(3.0, 5.1))
        vision = float(genome_rng.uniform(95.0, 150.0))
        max_energy = float(genome_rng.uniform(175.0, 260.0))
        hue = float(genome_rng.uniform(335.0, 359.0))
    else:  # omnivore
        food_pref = float(genome_rng.uniform(0.38, 0.62))
        aggression = float(genome_rng.uniform(0.25, 0.60))
        body_size = float(genome_rng.uniform(5.2, 9.0))
        speed = float(genome_rng.uniform(2.4, 4.4))
        vision = float(genome_rng.uniform(70.0, 125.0))
        max_energy = float(genome_rng.uniform(145.0, 225.0))
        hue = float(genome_rng.uniform(28.0, 52.0))

    raw = {
        "movement_speed": speed,
        "vision_radius": vision,
        "body_size": body_size,
        "basal_metabolic_rate": float(genome_rng.uniform(0.14, 0.30)),
        "max_energy": max_energy,
        "lifespan": float(genome_rng.uniform(1800.0, 3600.0)),
        "reproduction_threshold": float(genome_rng.uniform(0.56, 0.76)),
        "reproduction_investment": float(genome_rng.uniform(0.28, 0.42)),
        "aggression": aggression,
        "risk_tolerance": float(genome_rng.uniform(0.2, 0.8)),
        "exploration_tendency": float(genome_rng.uniform(0.25, 0.85)),
        "food_preference": food_pref,
        "temperature_tolerance": float(np.clip(genome_rng.normal(base_temp, 6.0), -5.0, 42.0)),
        "disease_resistance": float(genome_rng.uniform(0.15, 0.65)),
        "memory_retention": float(genome_rng.uniform(0.25, 0.78)),
        "social_affinity": float(genome_rng.uniform(0.20, 0.80)),
        "foraging_persistence": float(genome_rng.uniform(0.25, 0.82)),
        "pattern_hue": hue,
    }

    weights: np.ndarray | None = None
    mask: np.ndarray | None = None
    if neural_enabled and neural_cfg is not None:
        n_rng = neural_rng if neural_rng is not None else genome_rng
        weights = sample_neural_weights(n_rng, neural_cfg, comm_cfg=comm_cfg)
        if neural_cfg.connection_evolution:
            mask = sample_neural_mask(n_rng, neural_cfg, comm_cfg=comm_cfg)

    morph_dict: dict[str, float] | None = None
    if morphology_cfg is not None and morphology_cfg.enabled:
        m_rng = morphology_rng if morphology_rng is not None else genome_rng
        morph_dict = sample_founder_morphology(m_rng, morphology_cfg).to_dict()

    comm_dict: dict[str, float] | None = None
    if comm_cfg is not None and comm_cfg.enabled:
        c_rng = comm_rng if comm_rng is not None else genome_rng
        comm_dict = sample_founder_communication(c_rng, comm_cfg).to_dict()

    return Genome.from_dict(
        {
            **raw,
            "neural_weights": weights,
            "neural_mask": mask,
            "morphology": morph_dict,
            "communication": comm_dict,
        }
    )


def mutate_genome(
    genome: Genome,
    rng: np.random.Generator,
    mutation_rate: float,
    mutation_strength: float,
    neural_mutation_rate: float | None = None,
    neural_mutation_strength: float | None = None,
    connection_mutation_rate: float = 0.0,
    morphology_rng: np.random.Generator | None = None,
    morph_mutation_rate: float | None = None,
    morph_mutation_strength: float | None = None,
    morph_frozen: bool = False,
    comm_rng: np.random.Generator | None = None,
    comm_mutation_rate: float | None = None,
    comm_mutation_strength: float | None = None,
    comm_frozen: bool = False,
) -> tuple[Genome, int]:
    """Return a mutated copy of genome and count of mutated physical & neural loci."""
    values = genome.as_array()
    mutation_mask = rng.random(len(GENE_NAMES)) < mutation_rate
    num_mutations = int(np.sum(mutation_mask))

    if num_mutations > 0:
        deltas = rng.normal(0.0, mutation_strength, size=len(GENE_NAMES)) * _GENE_SPAN
        values = np.where(mutation_mask, values + deltas, values)
        values = np.clip(values, _GENE_LOW, _GENE_HIGH)

    new_hue = (genome.pattern_hue + float(rng.normal(0.0, 3.0))) % 360.0

    eff_n_rate = mutation_rate if neural_mutation_rate is None else neural_mutation_rate
    eff_n_str = mutation_strength if neural_mutation_strength is None else neural_mutation_strength

    new_weights: np.ndarray | None = None
    if genome.neural_weights is not None:
        w = genome.neural_weights.copy()
        w_mask = rng.random(w.shape[0]) < eff_n_rate
        if np.any(w_mask):
            w_deltas = rng.normal(0.0, eff_n_str * 1.1, size=w.shape[0])
            w = np.where(w_mask, np.clip(w + w_deltas, -4.0, 4.0), w)
        new_weights = w

    new_mask: np.ndarray | None = None
    if genome.neural_mask is not None:
        m = genome.neural_mask.copy()
        if connection_mutation_rate > 0.0:
            flip = rng.random(m.shape[0]) < connection_mutation_rate
            if np.any(flip):
                m = np.where(flip, 1.0 - m, m)
                if np.mean(m) < 0.25:
                    # Guard minimal viable connectivity
                    zero_idx = np.where(m < 0.5)[0]
                    need = max(1, int(0.25 * m.shape[0]) - int(np.sum(m > 0.5)))
                    if len(zero_idx) > 0:
                        reactivate = rng.choice(zero_idx, size=min(len(zero_idx), need), replace=False)
                        m[reactivate] = 1.0
        new_mask = m

    new_morph: MorphologyGenotype | None = None
    if genome.morphology is not None:
        m_rng = morphology_rng if morphology_rng is not None else rng
        eff_m_rate = mutation_rate if morph_mutation_rate is None else morph_mutation_rate
        eff_m_str = mutation_strength if morph_mutation_strength is None else morph_mutation_strength
        new_morph, morph_muts = mutate_morphology(
            genome.morphology,
            m_rng,
            eff_m_rate,
            eff_m_str,
            frozen=morph_frozen,
        )
        num_mutations += morph_muts

    new_comm: CommunicationGenotype | None = None
    if genome.communication is not None:
        c_rng = comm_rng if comm_rng is not None else rng
        eff_c_rate = mutation_rate if comm_mutation_rate is None else comm_mutation_rate
        eff_c_str = mutation_strength if comm_mutation_strength is None else comm_mutation_strength
        new_comm, comm_muts = mutate_communication(
            genome.communication,
            c_rng,
            eff_c_rate,
            eff_c_str,
            frozen=comm_frozen,
        )
        num_mutations += comm_muts

    kwargs = {name: float(values[i]) for i, name in enumerate(GENE_NAMES)}
    return (
        Genome(
            **kwargs,
            neural_weights=new_weights,
            neural_mask=new_mask,
            pattern_hue=new_hue,
            morphology=new_morph,
            communication=new_comm,
        ),
        num_mutations,
    )


def crossover_genomes(
    parent_a: Genome,
    parent_b: Genome,
    rng: np.random.Generator,
    crossover_rate: float = 0.5,
    morphology_rng: np.random.Generator | None = None,
    comm_rng: np.random.Generator | None = None,
) -> Genome:
    """Perform uniform/blend crossover between two parent genomes."""
    arr_a = parent_a.as_array()
    arr_b = parent_b.as_array()

    choose_a = rng.random(len(GENE_NAMES)) < crossover_rate
    blend_alpha = rng.uniform(0.35, 0.65, size=len(GENE_NAMES))
    blended = blend_alpha * arr_a + (1.0 - blend_alpha) * arr_b
    child_arr = np.where(
        rng.random(len(GENE_NAMES)) < 0.3,
        blended,
        np.where(choose_a, arr_a, arr_b),
    )
    child_arr = np.clip(child_arr, _GENE_LOW, _GENE_HIGH)
    child_hue = (parent_a.pattern_hue if rng.random() < 0.5 else parent_b.pattern_hue) % 360.0

    new_weights: np.ndarray | None = None
    new_mask: np.ndarray | None = None
    if parent_a.neural_weights is not None and parent_b.neural_weights is not None:
        wa = parent_a.neural_weights
        wb = parent_b.neural_weights
        if wa.shape == wb.shape:
            w_mask = rng.random(wa.shape[0]) < crossover_rate
            new_weights = np.where(w_mask, wa, wb).copy()
            if parent_a.neural_mask is not None and parent_b.neural_mask is not None and parent_a.neural_mask.shape == parent_b.neural_mask.shape:
                new_mask = np.where(w_mask, parent_a.neural_mask, parent_b.neural_mask).copy()
            elif parent_a.neural_mask is not None:
                new_mask = parent_a.neural_mask.copy()
        else:
            new_weights = wa.copy()
            if parent_a.neural_mask is not None:
                new_mask = parent_a.neural_mask.copy()
    elif parent_a.neural_weights is not None:
        new_weights = parent_a.neural_weights.copy()
        if parent_a.neural_mask is not None:
            new_mask = parent_a.neural_mask.copy()

    new_morph: MorphologyGenotype | None = None
    if parent_a.morphology is not None and parent_b.morphology is not None:
        m_rng = morphology_rng if morphology_rng is not None else rng
        new_morph = crossover_morphology(
            parent_a.morphology, parent_b.morphology, m_rng, crossover_rate=crossover_rate
        )
    elif parent_a.morphology is not None:
        new_morph = MorphologyGenotype(
            parent_a.morphology.ocular_crest,
            parent_a.morphology.chitin_shell,
            parent_a.morphology.thermal_mantle,
        )
    elif parent_b.morphology is not None:
        new_morph = MorphologyGenotype(
            parent_b.morphology.ocular_crest,
            parent_b.morphology.chitin_shell,
            parent_b.morphology.thermal_mantle,
        )

    new_comm: CommunicationGenotype | None = None
    if parent_a.communication is not None and parent_b.communication is not None:
        c_rng = comm_rng if comm_rng is not None else rng
        new_comm = crossover_communication(
            parent_a.communication, parent_b.communication, c_rng, crossover_rate=crossover_rate
        )
    elif parent_a.communication is not None:
        new_comm = CommunicationGenotype(
            parent_a.communication.emission_gain,
            parent_a.communication.receiver_gain,
            parent_a.communication.range_investment,
        )
    elif parent_b.communication is not None:
        new_comm = CommunicationGenotype(
            parent_b.communication.emission_gain,
            parent_b.communication.receiver_gain,
            parent_b.communication.range_investment,
        )

    kwargs = {name: float(child_arr[i]) for i, name in enumerate(GENE_NAMES)}
    return Genome(
        **kwargs,
        neural_weights=new_weights,
        neural_mask=new_mask,
        pattern_hue=child_hue,
        morphology=new_morph,
        communication=new_comm,
    )


def compute_genetic_diversity(
    genomes: list[Genome],
    rng: np.random.Generator | None = None,
) -> float:
    """Compute normalized physical genetic diversity in [0, 1]."""
    n = len(genomes)
    if n < 2:
        return 0.0
    mat = np.array([g.normalized_array() for g in genomes], dtype=np.float64)
    if n > 400 and rng is not None:
        idx = rng.choice(n, size=400, replace=False)
        mat = mat[idx]
    gene_std = np.std(mat, axis=0)
    return float(np.clip(np.mean(gene_std) * 2.0, 0.0, 1.0))


def compute_neural_diversity(
    genomes: list[Genome],
    rng: np.random.Generator | None = None,
) -> float:
    """Compute normalized neural weight diversity in [0, 1] separately from physical genes."""
    w_list = [g.neural_weights for g in genomes if g.neural_weights is not None]
    n = len(w_list)
    if n < 2:
        return 0.0
    mat = np.array(w_list, dtype=np.float64)
    if n > 300 and rng is not None:
        idx = rng.choice(n, size=300, replace=False)
        mat = mat[idx]
    w_std = np.std(mat, axis=0)
    # Weights are bounded in [-4, 4]; typical active std ~ 1.0 -> normalize to [0, 1]
    return float(np.clip(np.mean(w_std) / 1.5, 0.0, 1.0))
