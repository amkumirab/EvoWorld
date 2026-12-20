"""2D environment terrain, climate cycles, renewable resources, and food items (V2)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .communication import CommunicationField
from .config import CommunicationConfig, EchoFieldConfig, EnvironmentConfig, StellarCycleConfig, WorldConfig
from .spatial_index import SpatialHash
from .stellar_cycles import StellarCycleController

TERRAIN_PLAIN = 0
TERRAIN_FERTILE = 1
TERRAIN_WATER = 2
TERRAIN_DESERT = 3
TERRAIN_HAZARD = 4

TERRAIN_NAMES = {
    TERRAIN_PLAIN: "plain",
    TERRAIN_FERTILE: "fertile",
    TERRAIN_WATER: "water",
    TERRAIN_DESERT: "desert",
    TERRAIN_HAZARD: "hazard",
}


@dataclass(slots=True)
class FoodItem:
    """A discrete plant or carrion resource unit in the 2D world."""

    id: int
    x: float
    y: float
    energy: float
    kind: str = "plant"  # "plant" or "carrion"
    decay_timer: float = 0.0


def _smooth_noise_2d(
    rows: int,
    cols: int,
    rng: np.random.Generator,
    octaves: tuple[tuple[int, float], ...] = ((4, 0.55), (8, 0.30), (14, 0.15)),
) -> np.ndarray:
    """Generate smooth 2D scalar field in [0, 1] using bilinearly interpolated grid octaves."""
    acc = np.zeros((rows, cols), dtype=np.float64)
    y_coords = np.linspace(0.0, 1.0, rows, endpoint=False)
    x_coords = np.linspace(0.0, 1.0, cols, endpoint=False)

    for freq, weight in octaves:
        coarse = rng.random((freq + 1, freq + 1))
        gy = y_coords * freq
        gx = x_coords * freq
        y0 = np.floor(gy).astype(int)
        x0 = np.floor(gx).astype(int)
        ty = (gy - y0)[:, None]
        tx = (gx - x0)[None, :]
        sy = ty * ty * (3.0 - 2.0 * ty)
        sx = tx * tx * (3.0 - 2.0 * tx)

        y1 = y0 + 1
        x1 = x0 + 1
        c00 = coarse[np.ix_(y0, x0)]
        c10 = coarse[np.ix_(y1, x0)]
        c01 = coarse[np.ix_(y0, x1)]
        c11 = coarse[np.ix_(y1, x1)]

        interp = (
            c00 * (1.0 - sy) * (1.0 - sx)
            + c10 * sy * (1.0 - sx)
            + c01 * (1.0 - sy) * sx
            + c11 * sy * sx
        )
        acc += interp * weight

    lo = float(np.min(acc))
    hi = float(np.max(acc))
    if hi - lo < 1e-9:
        return np.full((rows, cols), 0.5, dtype=np.float64)
    return (acc - lo) / (hi - lo)


class Environment:
    """Manages 2D terrain map, temperature field, cycles, and food regeneration."""

    def __init__(
        self,
        world_cfg: WorldConfig,
        env_cfg: EnvironmentConfig,
        rng: np.random.Generator,
        tile_size: float = 40.0,
        echo_cfg: EchoFieldConfig | None = None,
        stellar_cfg: StellarCycleConfig | None = None,
        comm_cfg: CommunicationConfig | None = None,
    ) -> None:
        self.world_cfg = world_cfg
        self.env_cfg = env_cfg
        self.echo_cfg = echo_cfg or EchoFieldConfig()
        self.stellar = StellarCycleController(stellar_cfg)
        self.comm_cfg = comm_cfg or CommunicationConfig()
        self.comm = CommunicationField(self.comm_cfg)
        self.tile_size = float(tile_size)
        self._inv_tile = 1.0 / self.tile_size
        self.cols = max(8, int(math.ceil(world_cfg.width / self.tile_size)))
        self.rows = max(8, int(math.ceil(world_cfg.height / self.tile_size)))

        self.terrain = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.fertility = np.ones((self.rows, self.cols), dtype=np.float64)
        self.local_temp_offset = np.zeros((self.rows, self.cols), dtype=np.float64)
        self.echo_field = np.zeros((self.rows, self.cols), dtype=np.float64)

        self._generate_terrain(rng)

        self.ambient_temperature: float = env_cfg.base_temperature
        self.daylight: float = 1.0
        self.season_phase: float = 0.0
        self.food_multiplier: float = 1.0
        self.global_temp_shift: float = 0.0
        self.crowding_factor: float = 1.0
        self._effective_illumination: float = float(self.daylight) * float(
            self.stellar.evaluate_current()["stellar_irradiance"]
        )

        self.foods: list[FoodItem] = []
        self.food_index: SpatialHash[FoodItem] = SpatialHash(cell_size=world_cfg.grid_cell_size)
        self._next_food_id: int = 1
        self._food_accumulator: float = 0.0

        self._spawn_initial_food(rng)

    def _generate_terrain(self, rng: np.random.Generator) -> None:
        """Procedurally assign terrain types and fertility from smooth noise fields."""
        if not self.env_cfg.terrain_enabled:
            self.terrain.fill(TERRAIN_PLAIN)
            self.fertility.fill(1.0)
            return

        elev = _smooth_noise_2d(self.rows, self.cols, rng)
        moisture = _smooth_noise_2d(self.rows, self.cols, rng)
        hazard_noise = _smooth_noise_2d(self.rows, self.cols, rng, octaves=((6, 0.6), (12, 0.4)))

        water_q = self.env_cfg.water_coverage
        if water_q > 0.0:
            water_thresh = float(np.quantile(elev, water_q))
            self.terrain[elev <= water_thresh] = TERRAIN_WATER

        passable_mask = self.terrain != TERRAIN_WATER
        if not np.any(passable_mask):
            # Ensure at least center tile is passable
            self.terrain[self.rows // 2, self.cols // 2] = TERRAIN_PLAIN
            passable_mask = self.terrain != TERRAIN_WATER

        fertile_q = self.env_cfg.fertile_coverage
        if fertile_q > 0.0 and np.any(passable_mask):
            fertile_thresh = float(np.quantile(moisture[passable_mask], 1.0 - fertile_q))
            fertile_mask = passable_mask & (moisture >= fertile_thresh)
            self.terrain[fertile_mask] = TERRAIN_FERTILE

        dry_score = (1.0 - moisture) * 0.7 + elev * 0.3
        plain_mask = self.terrain == TERRAIN_PLAIN
        if np.any(plain_mask):
            desert_thresh = float(np.quantile(dry_score[plain_mask], 0.82))
            desert_mask = plain_mask & (dry_score >= desert_thresh)
            self.terrain[desert_mask] = TERRAIN_DESERT

        haz_q = self.env_cfg.hazard_coverage
        if haz_q > 0.0:
            cand = self.terrain != TERRAIN_WATER
            if np.any(cand):
                haz_thresh = float(np.quantile(hazard_noise[cand], 1.0 - haz_q))
                self.terrain[cand & (hazard_noise >= haz_thresh)] = TERRAIN_HAZARD

        self.fertility.fill(1.0)
        self.fertility[self.terrain == TERRAIN_FERTILE] = 2.2
        self.fertility[self.terrain == TERRAIN_DESERT] = 0.25
        self.fertility[self.terrain == TERRAIN_HAZARD] = 0.15
        self.fertility[self.terrain == TERRAIN_WATER] = 0.0

        lat_y = np.linspace(-1.0, 1.0, self.rows)[:, None]
        self.local_temp_offset = (
            lat_y * (self.env_cfg.temperature_variance * 0.65)
            + (elev - 0.5) * (-self.env_cfg.temperature_variance * 0.4)
        )
        self.local_temp_offset[self.terrain == TERRAIN_DESERT] += 6.5
        self.local_temp_offset[self.terrain == TERRAIN_WATER] -= 3.0
        self.local_temp_offset[self.terrain == TERRAIN_FERTILE] -= 0.5

    def _tile_coords(self, x: float, y: float) -> tuple[int, int]:
        inv = self._inv_tile if hasattr(self, "_inv_tile") else (1.0 / self.tile_size)
        c = int(x * inv)
        if c < 0:
            c = 0
        elif c >= self.cols:
            c = self.cols - 1
        r = int(y * inv)
        if r < 0:
            r = 0
        elif r >= self.rows:
            r = self.rows - 1
        return r, c

    def terrain_at(self, x: float, y: float) -> int:
        """Return terrain code at world coordinates (x, y)."""
        inv = self._inv_tile
        c = int(x * inv)
        if c < 0:
            c = 0
        elif c >= self.cols:
            c = self.cols - 1
        r = int(y * inv)
        if r < 0:
            r = 0
        elif r >= self.rows:
            r = self.rows - 1
        return int(self.terrain.item(r, c))

    def is_passable(self, x: float, y: float) -> bool:
        """Return True if (x, y) is inside bounds and not impassable water."""
        w_cfg = self.world_cfg
        if x < 0.0 or x >= w_cfg.width or y < 0.0 or y >= w_cfg.height:
            return False
        inv = self._inv_tile
        c = int(x * inv)
        if c < 0:
            c = 0
        elif c >= self.cols:
            c = self.cols - 1
        r = int(y * inv)
        if r < 0:
            r = 0
        elif r >= self.rows:
            r = self.rows - 1
        return self.terrain.item(r, c) != TERRAIN_WATER

    def temperature_at(self, x: float, y: float) -> float:
        """Return local temperature in °C at (x, y)."""
        inv = self._inv_tile
        c = int(x * inv)
        if c < 0:
            c = 0
        elif c >= self.cols:
            c = self.cols - 1
        r = int(y * inv)
        if r < 0:
            r = 0
        elif r >= self.rows:
            r = self.rows - 1
        return float(self.ambient_temperature + self.local_temp_offset.item(r, c))

    def find_passable_position(
        self,
        rng: np.random.Generator,
        near_x: float | None = None,
        near_y: float | None = None,
        spread: float = 25.0,
    ) -> tuple[float, float]:
        """Sample a passable (non-water) position in the world."""
        w = self.world_cfg.width
        h = self.world_cfg.height
        if near_x is not None and near_y is not None:
            for _ in range(32):
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dist = float(rng.uniform(4.0, spread))
                px = float(np.clip(near_x + math.cos(ang) * dist, 4.0, w - 4.0))
                py = float(np.clip(near_y + math.sin(ang) * dist, 4.0, h - 4.0))
                if self.is_passable(px, py):
                    return px, py

        for _ in range(180):
            px = float(rng.uniform(6.0, w - 6.0))
            py = float(rng.uniform(6.0, h - 6.0))
            if self.is_passable(px, py):
                return px, py

        # Deterministic scan fallback across tile centers
        for r in range(self.rows):
            for c in range(self.cols):
                if self.terrain[r, c] != TERRAIN_WATER:
                    px = min(w - 4.0, (c + 0.5) * self.tile_size)
                    py = min(h - 4.0, (r + 0.5) * self.tile_size)
                    return px, py
        return w * 0.5, h * 0.5

    def _spawn_initial_food(self, rng: np.random.Generator) -> None:
        """Spawn starting plant food weighted toward fertile terrain."""
        for _ in range(self.world_cfg.initial_food):
            self._spawn_single_plant(rng)
        self.food_index.rebuild(self.foods)

    def deposit_echo(self, x: float, y: float, amount: float) -> None:
        """Deposit a bounded ecological-memory trace on organism death when Echo Field is enabled."""
        if not self.echo_cfg.enabled or amount <= 0.0 or not math.isfinite(amount):
            return
        r, c = self._tile_coords(x, y)
        ceiling = float(self.echo_cfg.max_intensity)
        self.echo_field[r, c] = min(ceiling, float(self.echo_field[r, c]) + float(amount))

    def step_echo_field(self, fixed_dt: float = 1.0) -> None:
        """Apply conservative symmetric diffusion and bounded multiplicative decay when enabled."""
        if not self.echo_cfg.enabled:
            return
        arr = self.echo_field
        diff_rate = float(self.echo_cfg.diffusion_rate)
        if diff_rate > 0.0:
            k = min(0.2, max(0.0, diff_rate * fixed_dt))
            if k > 0.0:
                out = arr.copy()
                if self.cols > 1:
                    dh = k * (arr[:, 1:] - arr[:, :-1])
                    out[:, :-1] += dh
                    out[:, 1:] -= dh
                if self.rows > 1:
                    dv = k * (arr[1:, :] - arr[:-1, :])
                    out[:-1, :] += dv
                    out[1:, :] -= dv
                arr = out
        decay_factor = max(0.0, 1.0 - float(self.echo_cfg.decay_rate) * fixed_dt)
        if decay_factor < 1.0:
            arr = arr * decay_factor
        arr[arr < 1e-12] = 0.0
        np.clip(arr, 0.0, float(self.echo_cfg.max_intensity), out=arr)
        self.echo_field = arr

    def echo_summary(self) -> dict[str, Any]:
        """Compute lightweight bounded spatial summary metrics for the Echo Field."""
        arr = self.echo_field
        total = float(np.sum(arr))
        max_val = float(np.max(arr)) if arr.size else 0.0
        mean_val = total / max(1, int(arr.size))
        nonzero = int(np.count_nonzero(arr > 1e-6))
        # Spatial concentration: normalized ratio max / (mean * N) bounded in [0, 1] when non-zero
        concentration = float(max_val / total) if total > 1e-12 else 0.0
        return {
            "enabled": bool(self.echo_cfg.enabled),
            "mean_intensity": round(mean_val, 5),
            "max_intensity": round(max_val, 5),
            "total_intensity": round(total, 5),
            "nonzero_tiles": nonzero,
            "total_tiles": int(arr.size),
            "spatial_concentration": round(min(1.0, max(0.0, concentration)), 5),
        }

    def _spawn_single_plant(self, rng: np.random.Generator) -> FoodItem | None:
        if len(self.foods) >= self.world_cfg.max_food:
            return None
        if (
            self.echo_cfg.enabled
            and self.echo_cfg.regeneration_bias > 0.0
            and float(np.max(self.echo_field)) > 0.0
        ):
            land = self.terrain != TERRAIN_WATER
            ref_scale = max(1.0, float(self.echo_cfg.max_intensity) * 0.25)
            norm_echo = np.minimum(1.0, np.maximum(0.0, self.echo_field) / ref_scale)
            weights = np.where(
                land,
                np.maximum(0.0, self.fertility) * (1.0 + float(self.echo_cfg.regeneration_bias) * norm_echo),
                0.0,
            )
            flat_w = weights.ravel()
            total_w = float(np.sum(flat_w))
            if total_w > 0.0 and math.isfinite(total_w):
                cdf = np.cumsum(flat_w)
                u = float(rng.random()) * cdf[-1]
                idx = min(int(np.searchsorted(cdf, u, side="right")), flat_w.size - 1)
                r, c = divmod(idx, self.cols)
                px = float(np.clip((c + float(rng.random())) * self.tile_size, 4.0, self.world_cfg.width - 4.0))
                py = float(np.clip((r + float(rng.random())) * self.tile_size, 4.0, self.world_cfg.height - 4.0))
                if not self.is_passable(px, py):
                    px = float(np.clip((c + 0.5) * self.tile_size, 4.0, self.world_cfg.width - 4.0))
                    py = float(np.clip((r + 0.5) * self.tile_size, 4.0, self.world_cfg.height - 4.0))
                item = FoodItem(
                    id=self._next_food_id,
                    x=px,
                    y=py,
                    energy=self.world_cfg.food_energy_value,
                    kind="plant",
                )
                self._next_food_id += 1
                self.foods.append(item)
                return item

        for _ in range(20):
            px = float(rng.uniform(4.0, self.world_cfg.width - 4.0))
            py = float(rng.uniform(4.0, self.world_cfg.height - 4.0))
            r, c = self._tile_coords(px, py)
            t = int(self.terrain[r, c])
            if t == TERRAIN_WATER:
                continue
            fert = float(self.fertility[r, c])
            if rng.random() < min(1.0, fert * 0.55):
                item = FoodItem(
                    id=self._next_food_id,
                    x=px,
                    y=py,
                    energy=self.world_cfg.food_energy_value,
                    kind="plant",
                )
                self._next_food_id += 1
                self.foods.append(item)
                return item
        return None

    def spawn_food_at(self, x: float, y: float, energy: float | None = None, kind: str = "plant") -> FoodItem | None:
        """Explicitly spawn a food unit (used by Sandbox interventions)."""
        if not self.is_passable(x, y):
            return None
        item = FoodItem(
            id=self._next_food_id,
            x=float(np.clip(x, 2.0, self.world_cfg.width - 2.0)),
            y=float(np.clip(y, 2.0, self.world_cfg.height - 2.0)),
            energy=float(energy if energy is not None else self.world_cfg.food_energy_value),
            kind=kind,
            decay_timer=360.0 if kind == "carrion" else 0.0,
        )
        self._next_food_id += 1
        self.foods.append(item)
        self.food_index.insert(item)
        return item

    def add_carrion(self, x: float, y: float, energy: float) -> float:
        """Drop carrion food at (x, y) when an organism dies. Returns carrion energy added."""
        if not self.world_cfg.carrion_enabled or energy < 3.0:
            return 0.0
        if len(self.foods) >= self.world_cfg.max_food + 160:
            return 0.0
        if not self.is_passable(x, y):
            return 0.0
        item = FoodItem(
            id=self._next_food_id,
            x=float(np.clip(x, 2.0, self.world_cfg.width - 2.0)),
            y=float(np.clip(y, 2.0, self.world_cfg.height - 2.0)),
            energy=float(energy),
            kind="carrion",
            decay_timer=360.0,
        )
        self._next_food_id += 1
        self.foods.append(item)
        return float(energy)

    def total_food_energy(self) -> float:
        """Return total available energy stored in all food items."""
        return float(sum(max(0.0, f.energy) for f in self.foods))

    def step(
        self,
        tick: int,
        rng: np.random.Generator,
        fixed_dt: float = 1.0,
        population_count: int = 0,
    ) -> tuple[list[str], dict[str, float]]:
        """Advance environmental cycles, crowding, and food regeneration with exact energy deltas."""
        events: list[str] = []
        self.step_echo_field(fixed_dt=fixed_dt)
        stellar_events, stellar_vals = self.stellar.step(fixed_dt=fixed_dt, tick=tick)
        events.extend(stellar_events)
        plant_energy_added = 0.0
        scarcity_energy_removed = 0.0
        carrion_energy_decayed = 0.0
        cfg = self.env_cfg
        sim_time = tick * fixed_dt

        if cfg.day_night_cycle_enabled:
            day_angle = 2.0 * math.pi * (sim_time % cfg.day_length_ticks) / cfg.day_length_ticks
            self.daylight = 0.5 + 0.5 * math.sin(day_angle)
        else:
            self.daylight = 1.0

        if cfg.seasonal_cycle_enabled:
            self.season_phase = (sim_time % cfg.season_length_ticks) / cfg.season_length_ticks
            season_wave = math.sin(2.0 * math.pi * self.season_phase)
        else:
            self.season_phase = 0.25
            season_wave = 0.0

        self.global_temp_shift = cfg.temperature_drift_per_1000_ticks * (sim_time / 1000.0)
        diurnal_swing = (self.daylight - 0.5) * 4.5 if cfg.day_night_cycle_enabled else 0.0
        self._effective_illumination = float(self.daylight) * float(stellar_vals["stellar_irradiance"])
        self.ambient_temperature = (
            cfg.base_temperature
            + self.global_temp_shift
            + season_wave * cfg.seasonal_temp_amplitude
            + diurnal_swing
            + float(stellar_vals["stellar_temp_offset"])
        )

        # Scheduled scarcity event
        if cfg.scarcity_event_tick is not None and tick == cfg.scarcity_event_tick:
            self.food_multiplier = cfg.scarcity_food_multiplier
            keep_count = int(len(self.foods) * max(0.15, cfg.scarcity_food_multiplier))
            if keep_count < len(self.foods):
                scarcity_energy_removed += float(sum(max(0.0, f.energy) for f in self.foods[keep_count:]))
                self.foods = self.foods[:keep_count]
            events.append(f"Environmental scarcity shock triggered at tick {tick}")

        # Decay carrion & clean consumed food residue
        if self.foods:
            surviving_foods: list[FoodItem] = []
            for f in self.foods:
                if f.energy <= 0.1:
                    carrion_energy_decayed += max(0.0, f.energy)
                    continue
                if f.kind == "carrion":
                    f.decay_timer -= fixed_dt
                    if f.decay_timer <= 0.0:
                        carrion_energy_decayed += max(0.0, f.energy)
                        continue
                surviving_foods.append(f)
            self.foods = surviving_foods

        # Soft carrying capacity crowding pressure (reduces effective primary productivity when pop > soft cap)
        soft_cap = max(1, self.world_cfg.carrying_capacity_soft)
        if population_count > soft_cap:
            self.crowding_factor = soft_cap / float(population_count)
        else:
            self.crowding_factor = 1.0

        season_growth_mod = 1.0 + 0.28 * season_wave
        light_mod = 0.65 + 0.55 * self.daylight
        stellar_prod_mod = float(stellar_vals["stellar_productivity"])
        regen = (
            self.world_cfg.food_regeneration_rate
            * fixed_dt
            * self.food_multiplier
            * self.crowding_factor
            * max(0.15, season_growth_mod)
            * light_mod
            * stellar_prod_mod
        )
        self._food_accumulator += regen
        to_spawn = int(self._food_accumulator)
        if to_spawn > 0:
            self._food_accumulator -= to_spawn
            for _ in range(to_spawn):
                if len(self.foods) >= self.world_cfg.max_food:
                    break
                spawned = self._spawn_single_plant(rng)
                if spawned is not None:
                    plant_energy_added += spawned.energy

        self.food_index.rebuild(self.foods)
        return events, {
            "plant_energy_added": plant_energy_added,
            "scarcity_energy_removed": scarcity_energy_removed,
            "carrion_energy_decayed": carrion_energy_decayed,
        }

    @property
    def effective_illumination(self) -> float:
        """Combined diurnal and stellar irradiance without double-counting."""
        return float(self._effective_illumination)

    def stellar_summary(self, *, include_history: bool = True) -> dict:
        """Return stellar cycle state combined with effective diurnal illumination without double-counting."""
        st = self.stellar.summary(include_history=include_history)
        self._effective_illumination = float(self.daylight) * float(st["stellar_irradiance"])
        st["effective_illumination"] = round(self._effective_illumination, 5)
        st["ambient_temperature"] = round(self.ambient_temperature, 2)
        return st

    def temperature_grid(self) -> list[list[float]]:
        """Return 2D temperature field in °C for heatmap rendering."""
        grid = self.ambient_temperature + self.local_temp_offset
        return np.round(grid, 1).tolist()

    def to_summary_dict(self) -> dict:
        """Compact summary of terrain grid & live climate for frontend/persistence."""
        return {
            "rows": self.rows,
            "cols": self.cols,
            "tile_size": self.tile_size,
            "terrain": self.terrain.tolist(),
            "temperature_grid": self.temperature_grid(),
            "ambient_temperature": round(self.ambient_temperature, 2),
            "daylight": round(self.daylight, 3),
            "season_phase": round(self.season_phase, 3),
            "food_multiplier": round(self.food_multiplier, 3),
            "crowding_factor": round(self.crowding_factor, 3),
        }
