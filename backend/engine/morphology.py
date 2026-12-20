"""Heritable functional morphology subsystem for EvoWorld: P1-C The Living Forms.

Separates:
1. Heritable genotype investments (`MorphologyGenotype` in [0.0, 1.0])
2. Expressed static functional phenotype modifiers (`MorphologyPhenotypeBreakdown`)
3. Dynamic environment-dependent effectiveness (e.g., Ocular Crest under low light)

When `MorphologyConfig.enabled` is False, all modifiers evaluate identically to
zero-cost neutral pass-throughs and zero draws are made from any RNG stream.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np

from .config import MorphologyConfig

MORPHOLOGY_TRAITS: tuple[str, ...] = (
    "ocular_crest",
    "chitin_shell",
    "thermal_mantle",
)

MORPHOLOGY_LABELS: dict[str, str] = {
    "ocular_crest": "Ocular Crest",
    "chitin_shell": "Chitin Shell",
    "thermal_mantle": "Thermal Mantle",
}

_MAX_COMBINED_ARMOR_REDUCTION = 0.70
_VISION_EXP = 0.85
_ARMOR_EXP = 0.85
_MANTLE_EXP = 0.85
_PENALTY_EXP = 1.15
_COST_EXP = 1.45


def _clip01(val: float) -> float:
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return float(val)


def _organ_maintenance_cost(investment: float, coeff: float) -> float:
    """Convex structural maintenance energy/tick with zero base free-lunch at 0.0."""
    m = _clip01(investment)
    if m <= 0.0 or coeff <= 0.0:
        return 0.0
    return float(coeff) * (0.55 * m + 0.45 * (m ** _COST_EXP))


@dataclass(frozen=True, slots=True)
class MorphologyGenotype:
    """Three independently heritable structural investments bounded in [0.0, 1.0]."""

    ocular_crest: float = 0.0
    chitin_shell: float = 0.0
    thermal_mantle: float = 0.0

    def __post_init__(self) -> None:
        for name in MORPHOLOGY_TRAITS:
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0.0 or v > 1.0:
                raise ValueError(f"Morphology trait '{name}' must be finite in [0.0, 1.0], got {v}")
            object.__setattr__(self, name, float(v))

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.ocular_crest, self.chitin_shell, self.thermal_mantle],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "ocular_crest": float(self.ocular_crest),
            "chitin_shell": float(self.chitin_shell),
            "thermal_mantle": float(self.thermal_mantle),
        }

    @classmethod
    def from_dict(cls, data: Any, strict: bool = False) -> "MorphologyGenotype":
        if not isinstance(data, dict):
            raise ValueError("morphology must be a JSON object")
        extra = set(data.keys()) - set(MORPHOLOGY_TRAITS)
        if strict and extra:
            raise ValueError(f"Unknown morphology field(s): {sorted(extra)}")
        kwargs: dict[str, float] = {}
        for name in MORPHOLOGY_TRAITS:
            if name not in data:
                raise ValueError(f"Morphology missing required investment '{name}'")
            raw = data[name]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Morphology investment '{name}' must be numeric")
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite morphology investment '{name}': {val}")
            if strict and (val < -1e-6 or val > 1.0 + 1e-6):
                raise ValueError(f"Morphology investment '{name}' value {val} outside [0.0, 1.0]")
            kwargs[name] = _clip01(val)
        return cls(**kwargs)


@dataclass(frozen=True, slots=True)
class MorphologyPhenotypeBreakdown:
    """Expressed static functional effects and ongoing per-tick metabolic penalties."""

    enabled: bool
    ocular_crest: float
    chitin_shell: float
    thermal_mantle: float
    chitin_armor_bonus: float
    effective_armor_reduction: float
    chitin_speed_penalty_fraction: float
    effective_max_speed: float
    chitin_move_cost_multiplier: float
    effective_move_cost_factor: float
    mantle_tolerance_bonus: float
    effective_thermal_tolerance_width: float
    ocular_maintenance_cost: float
    chitin_maintenance_cost: float
    mantle_maintenance_cost: float
    total_maintenance_cost: float


def sample_founder_morphology(
    morph_rng: np.random.Generator,
    cfg: MorphologyConfig,
) -> MorphologyGenotype:
    """Sample initial heritable morphology investments using isolated morphology RNG."""
    if not cfg.enabled or cfg.init_mode == "zero":
        return MorphologyGenotype(0.0, 0.0, 0.0)
    if cfg.init_mode == "uniform":
        vals = morph_rng.uniform(0.0, 1.0, size=3)
    else:
        vals = morph_rng.normal(float(cfg.init_mean), float(cfg.init_std), size=3)
    return MorphologyGenotype(
        ocular_crest=_clip01(float(vals[0])),
        chitin_shell=_clip01(float(vals[1])),
        thermal_mantle=_clip01(float(vals[2])),
    )


def crossover_morphology(
    parent_a: MorphologyGenotype,
    parent_b: MorphologyGenotype,
    morph_rng: np.random.Generator,
    crossover_rate: float = 0.7,
) -> MorphologyGenotype:
    """Recombine morphology investments per-locus or via intermediate arithmetic blend."""
    vals: list[float] = []
    for name in MORPHOLOGY_TRAITS:
        va = float(getattr(parent_a, name))
        vb = float(getattr(parent_b, name))
        if float(morph_rng.random()) < float(crossover_rate):
            alpha = float(morph_rng.uniform(0.25, 0.75))
            vals.append(_clip01(alpha * va + (1.0 - alpha) * vb))
        else:
            vals.append(va if float(morph_rng.random()) < 0.5 else vb)
    return MorphologyGenotype(vals[0], vals[1], vals[2])


def mutate_morphology(
    morph: MorphologyGenotype,
    morph_rng: np.random.Generator,
    mutation_rate: float,
    mutation_strength: float,
    *,
    frozen: bool = False,
) -> tuple[MorphologyGenotype, int]:
    """Apply bounded Gaussian perturbations to morphology investments. Returns (child, mut_count)."""
    if frozen or mutation_rate <= 0.0 or mutation_strength <= 0.0:
        return MorphologyGenotype(morph.ocular_crest, morph.chitin_shell, morph.thermal_mantle), 0
    vals: list[float] = []
    mutations = 0
    for name in MORPHOLOGY_TRAITS:
        v = float(getattr(morph, name))
        if float(morph_rng.random()) < mutation_rate:
            delta = float(morph_rng.normal(0.0, mutation_strength))
            v = _clip01(v + delta)
            mutations += 1
        vals.append(v)
    return MorphologyGenotype(vals[0], vals[1], vals[2]), mutations


def express_morphology_effects(
    morph: MorphologyGenotype | None,
    *,
    base_armor: float,
    base_max_speed: float,
    base_move_cost_factor: float,
    base_thermal_width: float,
    cfg: MorphologyConfig | None,
) -> MorphologyPhenotypeBreakdown:
    """Compute bounded functional consequences without double-counting baseline armor or speed penalties."""
    if cfg is None or not cfg.enabled or morph is None:
        return MorphologyPhenotypeBreakdown(
            enabled=False,
            ocular_crest=0.0,
            chitin_shell=0.0,
            thermal_mantle=0.0,
            chitin_armor_bonus=0.0,
            effective_armor_reduction=float(base_armor),
            chitin_speed_penalty_fraction=0.0,
            effective_max_speed=float(base_max_speed),
            chitin_move_cost_multiplier=1.0,
            effective_move_cost_factor=float(base_move_cost_factor),
            mantle_tolerance_bonus=0.0,
            effective_thermal_tolerance_width=float(base_thermal_width),
            ocular_maintenance_cost=0.0,
            chitin_maintenance_cost=0.0,
            mantle_maintenance_cost=0.0,
            total_maintenance_cost=0.0,
        )

    oc = _clip01(morph.ocular_crest)
    ch = _clip01(morph.chitin_shell)
    th = _clip01(morph.thermal_mantle)

    # Multiplicative armor composition prevents double-counting & prevents invulnerability (>=1.0)
    raw_armor_bonus = float(cfg.chitin_armor_bonus_max) * (ch ** _ARMOR_EXP) if ch > 0.0 else 0.0
    combined_armor = 1.0 - (1.0 - float(base_armor)) * (1.0 - raw_armor_bonus)
    effective_armor = min(_MAX_COMBINED_ARMOR_REDUCTION, max(float(base_armor), combined_armor))
    chitin_armor_bonus = max(0.0, effective_armor - float(base_armor))

    speed_penalty = min(
        0.75,
        float(cfg.chitin_speed_penalty_max) * (ch ** _PENALTY_EXP) if ch > 0.0 else 0.0,
    )
    effective_max_speed = max(0.05, float(base_max_speed) * (1.0 - speed_penalty))

    move_cost_mult = 1.0 + (
        float(cfg.chitin_movement_cost_max) * (ch ** _PENALTY_EXP) if ch > 0.0 else 0.0
    )
    effective_move_cost_factor = float(base_move_cost_factor) * move_cost_mult

    mantle_bonus = float(cfg.mantle_tolerance_bonus_max) * (th ** _MANTLE_EXP) if th > 0.0 else 0.0
    effective_thermal_width = float(base_thermal_width) + mantle_bonus

    oc_cost = _organ_maintenance_cost(oc, cfg.ocular_maintenance_cost)
    ch_cost = _organ_maintenance_cost(ch, cfg.chitin_maintenance_cost)
    th_cost = _organ_maintenance_cost(th, cfg.mantle_maintenance_cost)

    return MorphologyPhenotypeBreakdown(
        enabled=True,
        ocular_crest=oc,
        chitin_shell=ch,
        thermal_mantle=th,
        chitin_armor_bonus=chitin_armor_bonus,
        effective_armor_reduction=effective_armor,
        chitin_speed_penalty_fraction=speed_penalty,
        effective_max_speed=effective_max_speed,
        chitin_move_cost_multiplier=move_cost_mult,
        effective_move_cost_factor=effective_move_cost_factor,
        mantle_tolerance_bonus=mantle_bonus,
        effective_thermal_tolerance_width=effective_thermal_width,
        ocular_maintenance_cost=oc_cost,
        chitin_maintenance_cost=ch_cost,
        mantle_maintenance_cost=th_cost,
        total_maintenance_cost=oc_cost + ch_cost + th_cost,
    )


def compute_ocular_low_light_factor(effective_illumination: float, cfg: MorphologyConfig) -> float:
    """Return low-light activation in [0.0, 1.0] from non-double-counted effective illumination.

    High illumination (>= 1.6 * ocular_low_light_midpoint) yields 0.0 bonus while
    maintaining full organ metabolic upkeep; dimmer conditions ramp smoothly to 1.0.
    """
    sat = max(0.15, 1.6 * float(cfg.ocular_low_light_midpoint))
    eff_illum = max(0.0, float(effective_illumination))
    raw = 1.0 - (eff_illum / sat)
    return _clip01(raw)


def compute_effective_vision(
    base_vision_radius: float,
    morph: MorphologyGenotype | None,
    effective_illumination: float,
    cfg: MorphologyConfig | None,
) -> float:
    """Scalar effective vision radius combining genetic vision and illumination-gated Ocular Crest."""
    if cfg is None or not cfg.enabled or morph is None or morph.ocular_crest <= 0.0:
        return float(base_vision_radius)
    low_light = compute_ocular_low_light_factor(effective_illumination, cfg)
    if low_light <= 0.0 or cfg.ocular_vision_bonus_max <= 0.0:
        return float(base_vision_radius)
    gain = float(cfg.ocular_vision_bonus_max) * (_clip01(morph.ocular_crest) ** _VISION_EXP) * low_light
    return float(base_vision_radius) * (1.0 + gain)


def compute_effective_vision_batch(
    base_vision_radii: np.ndarray,
    ocular_investments: np.ndarray,
    effective_illumination: float,
    cfg: MorphologyConfig | None,
) -> np.ndarray:
    """Vectorized effective vision matching `compute_effective_vision` exactly."""
    if cfg is None or not cfg.enabled or cfg.ocular_vision_bonus_max <= 0.0:
        return base_vision_radii
    low_light = compute_ocular_low_light_factor(effective_illumination, cfg)
    if low_light <= 0.0:
        return base_vision_radii
    oc = np.clip(ocular_investments, 0.0, 1.0)
    gain = float(cfg.ocular_vision_bonus_max) * np.power(oc, _VISION_EXP) * low_light
    return base_vision_radii * (1.0 + gain)
