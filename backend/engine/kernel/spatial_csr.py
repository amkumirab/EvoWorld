"""Contiguous spatial grid (CSR/flat) and vectorized Stage 1-3 kernel (EvoWorld V4.0-alpha P0)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Generic, Iterable, TypeVar
import numpy as np

from ..behavior import (
    PerceptionSnapshot,
    compute_intentions as _ref_compute_intentions,
)
from ..config import MorphologyConfig, SimulationConfig, effective_neural_dims
from ..environment import Environment, TERRAIN_HAZARD, TERRAIN_WATER
from ..morphology import compute_effective_vision_batch
from ..organism import Organism
from ..spatial_index import HasPosition
from .neural_batch import BatchedNeuralEvaluator

T = TypeVar("T", bound=HasPosition)


class CSRGrid2D(Generic[T]):
    """Contiguous flat-array 2D grid index compatible with SpatialHash plus incremental maintenance.

    Avoids nested dict-of-dict lookups and tracks cell slots by object identity (`id(item)`)
    so deaths (`remove_many`) and births (`insert`) run incrementally in O(delta) without full
    world rebuilds when positions have not changed.
    """

    def __init__(self, cell_size: float = 60.0, width: float = 1600.0, height: float = 1000.0) -> None:
        if cell_size <= 0.0:
            raise ValueError("cell_size must be positive")
        self.cell_size = float(cell_size)
        self.inv_cell_size = 1.0 / self.cell_size
        self.cols = max(1, int(math.ceil(max(1.0, float(width)) * self.inv_cell_size)) + 2)
        self.rows = max(1, int(math.ceil(max(1.0, float(height)) * self.inv_cell_size)) + 2)
        self._buckets: list[list[T]] = [[] for _ in range(self.rows * self.cols)]
        self._nonempty: list[int] = []
        self._loc: dict[int, int] = {}

    def _cell_index(self, x: float, y: float) -> int:
        inv = self.inv_cell_size
        cx = int(math.floor(x * inv))
        cy = int(math.floor(y * inv))
        if cx < 0:
            cx = 0
        elif cx >= self.cols:
            cx = self.cols - 1
        if cy < 0:
            cy = 0
        elif cy >= self.rows:
            cy = self.rows - 1
        # Column-major flat layout (cx outer, cy inner) matches SpatialHash bucket scan order exactly.
        return cx * self.rows + cy

    def clear(self) -> None:
        buckets = self._buckets
        for cidx in self._nonempty:
            buckets[cidx].clear()
        self._nonempty.clear()
        self._loc.clear()

    def insert(self, item: T) -> None:
        key = id(item)
        old = self._loc.get(key)
        cidx = self._cell_index(item.x, item.y)
        if old is not None:
            if old == cidx:
                return
            try:
                self._buckets[old].remove(item)
            except ValueError:
                pass
        b = self._buckets[cidx]
        if not b:
            self._nonempty.append(cidx)
        b.append(item)
        self._loc[key] = cidx

    def remove_many(self, items: Iterable[T]) -> None:
        loc = self._loc
        buckets = self._buckets
        for item in items:
            cidx = loc.pop(id(item), None)
            if cidx is not None:
                b = buckets[cidx]
                try:
                    b.remove(item)
                except ValueError:
                    pass

    def rebuild(self, items: list[T]) -> None:
        buckets = self._buckets
        for cidx in self._nonempty:
            buckets[cidx].clear()
        self._nonempty.clear()
        loc = self._loc
        loc.clear()
        inv = self.inv_cell_size
        cols = self.cols
        rows = self.rows
        cols_m1 = cols - 1
        rows_m1 = rows - 1
        floor = math.floor
        nonempty_app = self._nonempty.append
        for item in items:
            cx = int(floor(item.x * inv))
            cy = int(floor(item.y * inv))
            if cx < 0:
                cx = 0
            elif cx > cols_m1:
                cx = cols_m1
            if cy < 0:
                cy = 0
            elif cy > rows_m1:
                cy = rows_m1
            cidx = cx * rows + cy
            b = buckets[cidx]
            if not b:
                nonempty_app(cidx)
            b.append(item)
            loc[id(item)] = cidx

    def iter_buckets(self, x: float, y: float, radius: float) -> list[list[T]]:
        if radius <= 0.0 or not self._nonempty:
            return []
        inv = self.inv_cell_size
        floor = math.floor
        cols = self.cols
        rows = self.rows
        min_cx = int(floor((x - radius) * inv))
        max_cx = int(floor((x + radius) * inv))
        min_cy = int(floor((y - radius) * inv))
        max_cy = int(floor((y + radius) * inv))
        if min_cx < 0:
            min_cx = 0
        if min_cy < 0:
            min_cy = 0
        if max_cx >= cols:
            max_cx = cols - 1
        if max_cy >= rows:
            max_cy = rows - 1
        if min_cx > max_cx or min_cy > max_cy:
            return []
        buckets = self._buckets
        out: list[list[T]] = []
        app = out.append
        for cx in range(min_cx, max_cx + 1):
            base = cx * rows
            for b in buckets[base + min_cy : base + max_cy + 1]:
                if b:
                    app(b)
        return out

    def query_radius(
        self,
        x: float,
        y: float,
        radius: float,
        exclude_item: T | None = None,
    ) -> list[tuple[T, float]]:
        if radius <= 0.0 or not self._nonempty:
            return []
        r_sq = radius * radius
        inv = self.inv_cell_size
        floor = math.floor
        cols = self.cols
        rows = self.rows
        min_cx = int(floor((x - radius) * inv))
        max_cx = int(floor((x + radius) * inv))
        min_cy = int(floor((y - radius) * inv))
        max_cy = int(floor((y + radius) * inv))
        if min_cx < 0:
            min_cx = 0
        if min_cy < 0:
            min_cy = 0
        if max_cx >= cols:
            max_cx = cols - 1
        if max_cy >= rows:
            max_cy = rows - 1
        if min_cx > max_cx or min_cy > max_cy:
            return []
        buckets = self._buckets
        results: list[tuple[T, float]] = []
        app = results.append
        for cx in range(min_cx, max_cx + 1):
            base = cx * rows
            for b in buckets[base + min_cy : base + max_cy + 1]:
                if not b:
                    continue
                for item in b:
                    if item is exclude_item:
                        continue
                    dx = item.x - x
                    dy = item.y - y
                    d_sq = dx * dx + dy * dy
                    if d_sq <= r_sq:
                        app((item, d_sq))
        return results

    def to_csr_arrays(self, items: list[T]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pack positions into contiguous CSR cell arrays `(cell_starts, cell_ends, order, xs, ys)`."""
        n = len(items)
        num_cells = self.rows * self.cols
        if n == 0:
            empty_i = np.zeros(num_cells, dtype=np.int32)
            empty_f = np.zeros(0, dtype=np.float64)
            return empty_i, empty_i, np.zeros(0, dtype=np.int32), empty_f, empty_f
        xs = np.fromiter((it.x for it in items), dtype=np.float64, count=n)
        ys = np.fromiter((it.y for it in items), dtype=np.float64, count=n)
        cx = np.clip(np.floor(xs * self.inv_cell_size).astype(np.int32), 0, self.cols - 1)
        cy = np.clip(np.floor(ys * self.inv_cell_size).astype(np.int32), 0, self.rows - 1)
        cids = cy * self.cols + cx
        counts = np.bincount(cids, minlength=num_cells)
        cell_ends = np.cumsum(counts, dtype=np.int32)
        cell_starts = np.empty(num_cells, dtype=np.int32)
        cell_starts[0] = 0
        cell_starts[1:] = cell_ends[:-1]
        order = np.argsort(cids, kind="mergesort").astype(np.int32)
        return cell_starts, cell_ends, order, xs[order], ys[order]


@dataclass(slots=True)
class PerceptionBatch:
    """Contiguous NumPy perception batch computed at tick start for all living organisms."""

    living: list[Organism]
    ox: np.ndarray
    oy: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    vr: np.ndarray
    energy: np.ndarray
    max_energy: np.ndarray
    health: np.ndarray
    max_health: np.ndarray
    age: np.ndarray
    max_age: np.ndarray
    max_speed: np.ndarray
    acceleration: np.ndarray
    body_radius: np.ndarray
    thermal_optimum: np.ndarray
    food_pref: np.ndarray
    explore_angle: np.ndarray
    prev_move_intensity: np.ndarray
    memory_retention: np.ndarray
    repro_threshold_energy: np.ndarray
    repro_cooldown: np.ndarray
    mem_food_x: np.ndarray
    mem_food_y: np.ndarray
    mem_food_strength: np.ndarray
    has_mem_food: np.ndarray

    has_food: np.ndarray
    food_x: np.ndarray
    food_y: np.ndarray
    food_dist_sq: np.ndarray
    has_threat: np.ndarray
    threat_x: np.ndarray
    threat_y: np.ndarray
    threat_dist_sq: np.ndarray
    has_prey: np.ndarray
    prey_x: np.ndarray
    prey_y: np.ndarray
    prey_dist_sq: np.ndarray
    has_mate: np.ndarray
    mate_x: np.ndarray
    mate_y: np.ndarray
    mate_dist_sq: np.ndarray
    has_herb_centroid: np.ndarray
    herb_centroid_x: np.ndarray
    herb_centroid_y: np.ndarray
    rep_x: np.ndarray
    rep_y: np.ndarray
    haz_x: np.ndarray
    haz_y: np.ndarray
    has_hazard: np.ndarray
    nearby_org_count: np.ndarray
    signal_intensity: np.ndarray
    signal_dir_x: np.ndarray
    signal_dir_y: np.ndarray
    signal_hits: np.ndarray


def _hazard_avoidance_batch(
    ox: np.ndarray,
    oy: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    explore_angle: np.ndarray,
    body_radius: np.ndarray,
    risk_tolerance: np.ndarray,
    env: Environment,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batch hazard probe matching `behavior._hazard_avoidance_vector`."""
    n = ox.shape[0]
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, np.zeros(0, dtype=bool)

    ang = np.where((vx * vx + vy * vy) > 0.02, np.arctan2(vy, vx), explore_angle)
    probe_dist = body_radius + 22.0
    offsets = np.array([-0.55, 0.0, 0.55], dtype=np.float64)
    pa = ang[:, None] + offsets[None, :]  # (N, 3)
    c_pa = np.cos(pa)
    s_pa = np.sin(pa)
    px = ox[:, None] + c_pa * probe_dist[:, None]
    py = oy[:, None] + s_pa * probe_dist[:, None]

    w_lim = env.world_cfg.width - 4.0
    h_lim = env.world_cfg.height - 4.0
    oob = (px < 4.0) | (px >= w_lim) | (py < 4.0) | (py >= h_lim)

    cols = env.cols
    rows = env.rows
    inv = env._inv_tile
    tc = np.clip((px * inv).astype(np.intp), 0, cols - 1)
    tr = np.clip((py * inv).astype(np.intp), 0, rows - 1)
    terr = env.terrain[tr, tc]

    blocked = oob | (terr == TERRAIN_WATER) | ((terr == TERRAIN_HAZARD) & (risk_tolerance[:, None] < 0.7))
    ax = -np.sum(np.where(blocked, c_pa, 0.0), axis=1)
    ay = -np.sum(np.where(blocked, s_pa, 0.0), axis=1)
    has_haz = (ax * ax + ay * ay) > 0.01
    return ax, ay, has_haz


def capture_perceptions_batch(
    organisms: list[Organism],
    env: Environment,
    morphology_cfg: MorphologyConfig | None = None,
) -> PerceptionBatch:
    """Vectorized X-sorted sliding-band Stage 1 sensory capture matching `capture_perceptions` semantics."""
    living = [o for o in organisms if o.alive]
    n = len(living)
    if n == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int32)
        empty_b = np.zeros(0, dtype=bool)
        return PerceptionBatch(
            living=living, ox=empty_f, oy=empty_f, vx=empty_f, vy=empty_f, vr=empty_f,
            energy=empty_f, max_energy=empty_f, health=empty_f, max_health=empty_f,
            age=empty_f, max_age=empty_f, max_speed=empty_f, acceleration=empty_f,
            body_radius=empty_f, thermal_optimum=empty_f, food_pref=empty_f,
            explore_angle=empty_f, prev_move_intensity=empty_f, memory_retention=empty_f,
            repro_threshold_energy=empty_f, repro_cooldown=empty_i,
            mem_food_x=empty_f, mem_food_y=empty_f, mem_food_strength=empty_f, has_mem_food=empty_b,
            has_food=empty_b, food_x=empty_f, food_y=empty_f, food_dist_sq=empty_f,
            has_threat=empty_b, threat_x=empty_f, threat_y=empty_f, threat_dist_sq=empty_f,
            has_prey=empty_b, prey_x=empty_f, prey_y=empty_f, prey_dist_sq=empty_f,
            has_mate=empty_b, mate_x=empty_f, mate_y=empty_f, mate_dist_sq=empty_f,
            has_herb_centroid=empty_b, herb_centroid_x=empty_f, herb_centroid_y=empty_f,
            rep_x=empty_f, rep_y=empty_f, haz_x=empty_f, haz_y=empty_f, has_hazard=empty_b,
            nearby_org_count=empty_i,
            signal_intensity=empty_f, signal_dir_x=empty_f, signal_dir_y=empty_f, signal_hits=empty_i,
        )

    # Single-pass attribute extraction into contiguous float64/int/bool arrays
    ox = np.empty(n, dtype=np.float64)
    oy = np.empty(n, dtype=np.float64)
    vx = np.empty(n, dtype=np.float64)
    vy = np.empty(n, dtype=np.float64)
    vr = np.empty(n, dtype=np.float64)
    energy = np.empty(n, dtype=np.float64)
    max_energy = np.empty(n, dtype=np.float64)
    health = np.empty(n, dtype=np.float64)
    max_health = np.empty(n, dtype=np.float64)
    age = np.empty(n, dtype=np.float64)
    max_age = np.empty(n, dtype=np.float64)
    max_speed = np.empty(n, dtype=np.float64)
    acceleration = np.empty(n, dtype=np.float64)
    body_r = np.empty(n, dtype=np.float64)
    bite = np.empty(n, dtype=np.float64)
    plant_eff = np.empty(n, dtype=np.float64)
    meat_eff = np.empty(n, dtype=np.float64)
    therm_opt = np.empty(n, dtype=np.float64)
    repro_thr = np.empty(n, dtype=np.float64)
    fp = np.empty(n, dtype=np.float64)
    agg = np.empty(n, dtype=np.float64)
    risk = np.empty(n, dtype=np.float64)
    exp_ang = np.empty(n, dtype=np.float64)
    prev_mi = np.empty(n, dtype=np.float64)
    mem_ret = np.empty(n, dtype=np.float64)
    lin_id = np.empty(n, dtype=np.int64)
    repro_cd = np.empty(n, dtype=np.int32)
    is_herb = np.empty(n, dtype=bool)
    mem_fx = np.zeros(n, dtype=np.float64)
    mem_fy = np.zeros(n, dtype=np.float64)
    mem_fstr = np.empty(n, dtype=np.float64)
    has_mem_f = np.empty(n, dtype=bool)

    for idx, o in enumerate(living):
        p = o.phenotype
        g = o.genome
        ox[idx] = o.x
        oy[idx] = o.y
        vx[idx] = o.vx
        vy[idx] = o.vy
        vr[idx] = p.vision_radius
        energy[idx] = o.energy
        max_energy[idx] = p.max_energy
        health[idx] = o.health
        max_health[idx] = p.max_health
        age[idx] = float(o.age)
        max_age[idx] = float(p.max_age)
        max_speed[idx] = p.max_speed
        acceleration[idx] = p.acceleration
        body_r[idx] = p.body_radius
        bite[idx] = p.bite_damage
        plant_eff[idx] = p.plant_efficiency
        meat_eff[idx] = p.meat_efficiency
        therm_opt[idx] = p.thermal_optimum
        repro_thr[idx] = p.reproduction_energy_threshold
        is_herb[idx] = (p.role == "herbivore")
        fp[idx] = g.food_preference
        agg[idx] = g.aggression
        risk[idx] = g.risk_tolerance
        exp_ang[idx] = o.explore_angle
        prev_mi[idx] = o.prev_move_intensity
        mem_ret[idx] = g.memory_retention
        lin_id[idx] = o.lineage_id
        repro_cd[idx] = o.reproduction_cooldown
        mstr = o.memory_food_strength
        mem_fstr[idx] = mstr
        if o.memory_food_x is not None and o.memory_food_y is not None and mstr > 0.0:
            has_mem_f[idx] = True
            mem_fx[idx] = o.memory_food_x
            mem_fy[idx] = o.memory_food_y
        else:
            has_mem_f[idx] = False

    if morphology_cfg is not None and morphology_cfg.enabled:
        oc_arr = np.array(
            [
                o.genome.morphology.ocular_crest if o.genome.morphology is not None else 0.0
                for o in living
            ],
            dtype=np.float64,
        )
        vr = compute_effective_vision_batch(vr, oc_arr, env.effective_illumination, morphology_cfg)
        terr_r_sq = (vr * 0.45) ** 2
    else:
        terr_r_sq = (vr * 0.45) ** 2

    haz_x, haz_y, has_haz = _hazard_avoidance_batch(ox, oy, vx, vy, exp_ang, body_r, risk, env)

    # Precompute invariant organism threat flags & output buffers
    not_credible_pred = (is_herb & (agg < 0.65)) | ((fp < 0.38) & (agg < 0.65))
    credible_pred = ~not_credible_pred
    can_hunt = meat_eff >= 0.25

    has_threat = np.zeros(n, dtype=bool)
    threat_x = np.zeros(n, dtype=np.float64)
    threat_y = np.zeros(n, dtype=np.float64)
    threat_d2 = np.full(n, np.inf, dtype=np.float64)

    has_prey = np.zeros(n, dtype=bool)
    prey_x = np.zeros(n, dtype=np.float64)
    prey_y = np.zeros(n, dtype=np.float64)
    prey_d2 = np.full(n, np.inf, dtype=np.float64)

    has_mate = np.zeros(n, dtype=bool)
    mate_x = np.zeros(n, dtype=np.float64)
    mate_y = np.zeros(n, dtype=np.float64)
    mate_d2 = np.full(n, np.inf, dtype=np.float64)

    herb_cx_out = np.zeros(n, dtype=np.float64)
    herb_cy_out = np.zeros(n, dtype=np.float64)
    herb_cnt_out = np.zeros(n, dtype=np.int32)
    rep_x_out = np.zeros(n, dtype=np.float64)
    rep_y_out = np.zeros(n, dtype=np.float64)
    nearby_cnt = np.zeros(n, dtype=np.int32)

    # Sort organisms along X once for tight sliding-band O(N*k) neighbor scans
    o_ord = np.argsort(ox, kind="mergesort")
    oxs = ox[o_ord]
    oys = oy[o_ord]
    vrs = vr[o_ord]
    vr2s = vrs * vrs
    bites = bite[o_ord]
    rads = body_r[o_ord]
    fps = fp[o_ord]
    aggs = agg[o_ord]
    risks = risk[o_ord]
    lins = lin_id[o_ord]
    preds = credible_pred[o_ord]
    chunts = can_hunt[o_ord]
    herbs = is_herb[o_ord]
    terr2s = terr_r_sq[o_ord]

    chunk_rows = 256
    tile_cols = 256
    for s in range(0, n, chunk_rows):
        e = min(n, s + chunk_rows)
        c_max_vr = float(np.max(vrs[s:e]))
        lo_o = int(np.searchsorted(oxs, oxs[s] - c_max_vr, side="left"))
        hi_o = int(np.searchsorted(oxs, oxs[e - 1] + c_max_vr, side="right"))
        if hi_o <= lo_o:
            continue

        c_len = e - s
        row_ids = np.arange(s, e)[:, None]
        oxi = oxs[s:e, None]
        oyi = oys[s:e, None]
        vr2_i = vr2s[s:e, None]
        terr2_i = terr2s[s:e, None]
        bi_i = bites[s:e, None]
        rad_i = rads[s:e, None]
        fp_i = fps[s:e, None]
        agg_i = aggs[s:e, None]
        lin_i = lins[s:e, None]
        chunt_i = chunts[s:e, None]
        max_ratio_i = 1.05 + risks[s:e, None] * 0.45

        best_th_d2 = np.full(c_len, np.inf, dtype=np.float64)
        best_th_j = np.full(c_len, -1, dtype=np.intp)
        best_pr_d2 = np.full(c_len, np.inf, dtype=np.float64)
        best_pr_j = np.full(c_len, -1, dtype=np.intp)
        best_mt_d2 = np.full(c_len, np.inf, dtype=np.float64)
        best_mt_j = np.full(c_len, -1, dtype=np.intp)
        h_cx = np.zeros(c_len, dtype=np.float64)
        h_cy = np.zeros(c_len, dtype=np.float64)
        h_cnt = np.zeros(c_len, dtype=np.int32)
        rx = np.zeros(c_len, dtype=np.float64)
        ry = np.zeros(c_len, dtype=np.float64)
        ncnt = np.zeros(c_len, dtype=np.int32)

        for js in range(lo_o, hi_o, tile_cols):
            je = min(hi_o, js + tile_cols)
            col_ids = np.arange(js, je)[None, :]
            dx = oxs[js:je][None, :] - oxi
            dy = oys[js:je][None, :] - oyi
            d2 = dx * dx + dy * dy
            in_rng = (d2 <= vr2_i) & (col_ids != row_ids)
            if not np.any(in_rng):
                continue

            ncnt += np.sum(in_rng, axis=1, dtype=np.int32)

            # Threat match
            is_th = in_rng & preds[js:je][None, :] & (
                (bites[js:je][None, :] > bi_i * 0.85) | (rads[js:je][None, :] > rad_i * 0.92)
            )
            if np.any(is_th):
                th_d2_t = np.where(is_th, d2, np.inf)
                t_col = np.argmin(th_d2_t, axis=1)
                t_val = th_d2_t[np.arange(c_len), t_col]
                upd = t_val < best_th_d2
                best_th_d2 = np.where(upd, t_val, best_th_d2)
                best_th_j = np.where(upd, js + t_col, best_th_j)

            # Prey match
            if np.any(chunt_i):
                rad_denom = np.maximum(1.0, rad_i)
                is_pr = (
                    in_rng
                    & chunt_i
                    & (~((lins[js:je][None, :] == lin_i) & (agg_i < 0.85)))
                    & ((rads[js:je][None, :] / rad_denom) <= max_ratio_i)
                )
                if np.any(is_pr):
                    pr_d2_t = np.where(is_pr, d2, np.inf)
                    p_col = np.argmin(pr_d2_t, axis=1)
                    p_val = pr_d2_t[np.arange(c_len), p_col]
                    upd = p_val < best_pr_d2
                    best_pr_d2 = np.where(upd, p_val, best_pr_d2)
                    best_pr_j = np.where(upd, js + p_col, best_pr_j)

            # Mate match
            is_mt = in_rng & (np.abs(fps[js:je][None, :] - fp_i) <= 0.45)
            if np.any(is_mt):
                mt_d2_t = np.where(is_mt, d2, np.inf)
                m_col = np.argmin(mt_d2_t, axis=1)
                m_val = mt_d2_t[np.arange(c_len), m_col]
                upd = m_val < best_mt_d2
                best_mt_d2 = np.where(upd, m_val, best_mt_d2)
                best_mt_j = np.where(upd, js + m_col, best_mt_j)

            # Herbivore centroid
            is_hc = in_rng & herbs[js:je][None, :]
            if np.any(is_hc):
                h_cnt += np.sum(is_hc, axis=1, dtype=np.int32)
                h_cx += np.sum(np.where(is_hc, oxs[js:je][None, :], 0.0), axis=1)
                h_cy += np.sum(np.where(is_hc, oys[js:je][None, :], 0.0), axis=1)

            # Territorial repulsion (match behavior.py: dist = sqrt(d_sq) + 1e-6; (ox - other.x) / dist)
            is_ter = in_rng & (lins[js:je][None, :] != lin_i) & (d2 < terr2_i)
            if np.any(is_ter):
                dist_ter = np.where(is_ter, np.sqrt(np.maximum(d2, 0.0)) + 1e-6, 1.0)
                rx += np.sum(np.where(is_ter, -dx / dist_ter, 0.0), axis=1)
                ry += np.sum(np.where(is_ter, -dy / dist_ter, 0.0), axis=1)

        orig_rows = o_ord[s:e]
        nearby_cnt[orig_rows] = ncnt
        herb_cnt_out[orig_rows] = h_cnt
        herb_cx_out[orig_rows] = np.where(h_cnt > 0, h_cx / np.maximum(1, h_cnt), 0.0)
        herb_cy_out[orig_rows] = np.where(h_cnt > 0, h_cy / np.maximum(1, h_cnt), 0.0)
        rep_x_out[orig_rows] = rx
        rep_y_out[orig_rows] = ry

        th_ok = best_th_j >= 0
        has_threat[orig_rows] = th_ok
        threat_d2[orig_rows] = best_th_d2
        safe_tj = np.maximum(0, best_th_j)
        threat_x[orig_rows] = np.where(th_ok, oxs[safe_tj], 0.0)
        threat_y[orig_rows] = np.where(th_ok, oys[safe_tj], 0.0)

        pr_ok = best_pr_j >= 0
        has_prey[orig_rows] = pr_ok
        prey_d2[orig_rows] = best_pr_d2
        safe_pj = np.maximum(0, best_pr_j)
        prey_x[orig_rows] = np.where(pr_ok, oxs[safe_pj], 0.0)
        prey_y[orig_rows] = np.where(pr_ok, oys[safe_pj], 0.0)

        mt_ok = best_mt_j >= 0
        has_mate[orig_rows] = mt_ok
        mate_d2[orig_rows] = best_mt_d2
        safe_mj = np.maximum(0, best_mt_j)
        mate_x[orig_rows] = np.where(mt_ok, oxs[safe_mj], 0.0)
        mate_y[orig_rows] = np.where(mt_ok, oys[safe_mj], 0.0)

    # Food scanning via sorted X sliding band
    has_food = np.zeros(n, dtype=bool)
    food_x = np.zeros(n, dtype=np.float64)
    food_y = np.zeros(n, dtype=np.float64)
    food_d2 = np.full(n, np.inf, dtype=np.float64)

    foods = [f for f in env.foods if f.energy > 0.1]
    m_f = len(foods)
    if m_f > 0:
        fx = np.array([f.x for f in foods], dtype=np.float64)
        fy = np.array([f.y for f in foods], dtype=np.float64)
        fe = np.array([f.energy for f in foods], dtype=np.float64)
        fplant = np.array([f.kind == "plant" for f in foods], dtype=bool)
        f_ord = np.argsort(fx, kind="mergesort")
        fxs = fx[f_ord]
        fys = fy[f_ord]
        fes = fe[f_ord]
        fpl = fplant[f_ord]

        pe_s = plant_eff[o_ord]
        me_s = meat_eff[o_ord]

        for s in range(0, n, chunk_rows):
            e = min(n, s + chunk_rows)
            c_max_vr = float(np.max(vrs[s:e]))
            lo_f = int(np.searchsorted(fxs, oxs[s] - c_max_vr, side="left"))
            hi_f = int(np.searchsorted(fxs, oxs[e - 1] + c_max_vr, side="right"))
            if hi_f <= lo_f:
                continue

            c_len = e - s
            oxi = oxs[s:e, None]
            oyi = oys[s:e, None]
            vr2_i = vr2s[s:e, None]
            pe_i = pe_s[s:e, None]
            me_i = me_s[s:e, None]

            best_sc = np.full(c_len, -1.0, dtype=np.float64)
            best_j = np.full(c_len, -1, dtype=np.intp)
            best_fd2 = np.full(c_len, np.inf, dtype=np.float64)

            for js in range(lo_f, hi_f, tile_cols):
                je = min(hi_f, js + tile_cols)
                dx = fxs[js:je][None, :] - oxi
                dy = fys[js:je][None, :] - oyi
                d2 = dx * dx + dy * dy
                eff = np.where(fpl[js:je][None, :], pe_i, me_i)
                valid = (d2 <= vr2_i) & (eff > 0.08)
                if not np.any(valid):
                    continue
                sc = np.where(valid, (fes[js:je][None, :] * eff) / (np.sqrt(d2) + 12.0), -1.0)
                col_b = np.argmax(sc, axis=1)
                val_b = sc[np.arange(c_len), col_b]
                upd = val_b > best_sc
                best_sc = np.where(upd, val_b, best_sc)
                best_j = np.where(upd, js + col_b, best_j)
                best_fd2 = np.where(upd, d2[np.arange(c_len), col_b], best_fd2)

            orig_rows = o_ord[s:e]
            f_ok = best_j >= 0
            has_food[orig_rows] = f_ok
            food_d2[orig_rows] = best_fd2
            safe_fj = np.maximum(0, best_j)
            food_x[orig_rows] = np.where(f_ok, fxs[safe_fj], 0.0)
            food_y[orig_rows] = np.where(f_ok, fys[safe_fj], 0.0)

    sig_int_arr = np.zeros(n, dtype=np.float64)
    sig_dx_arr = np.zeros(n, dtype=np.float64)
    sig_dy_arr = np.zeros(n, dtype=np.float64)
    sig_hits_arr = np.zeros(n, dtype=np.int32)
    comm_on = env.comm_cfg.enabled
    for idx, o in enumerate(living):
        if comm_on and o.policy_override != "canonical_rule_based":
            si, sdx, sdy, sh = env.comm.observe_for_organism(
                o.id, float(ox[idx]), float(oy[idx]), o.genome.communication
            )
            o.last_signal_received = si
            o.last_signal_dir_x = sdx
            o.last_signal_dir_y = sdy
            o.signals_received_count += sh
            sig_int_arr[idx] = si
            sig_dx_arr[idx] = sdx
            sig_dy_arr[idx] = sdy
            sig_hits_arr[idx] = sh
        else:
            o.last_signal_received = 0.0
            o.last_signal_dir_x = 0.0
            o.last_signal_dir_y = 0.0

    return PerceptionBatch(
        living=living,
        ox=ox, oy=oy, vx=vx, vy=vy, vr=vr,
        energy=energy, max_energy=max_energy, health=health, max_health=max_health,
        age=age, max_age=max_age, max_speed=max_speed, acceleration=acceleration,
        body_radius=body_r, thermal_optimum=therm_opt, food_pref=fp,
        explore_angle=exp_ang, prev_move_intensity=prev_mi, memory_retention=mem_ret,
        repro_threshold_energy=repro_thr, repro_cooldown=repro_cd,
        mem_food_x=mem_fx, mem_food_y=mem_fy, mem_food_strength=mem_fstr, has_mem_food=has_mem_f,
        has_food=has_food, food_x=food_x, food_y=food_y, food_dist_sq=food_d2,
        has_threat=has_threat, threat_x=threat_x, threat_y=threat_y, threat_dist_sq=threat_d2,
        has_prey=has_prey, prey_x=prey_x, prey_y=prey_y, prey_dist_sq=prey_d2,
        has_mate=has_mate, mate_x=mate_x, mate_y=mate_y, mate_dist_sq=mate_d2,
        has_herb_centroid=(herb_cnt_out > 0), herb_centroid_x=herb_cx_out, herb_centroid_y=herb_cy_out,
        rep_x=rep_x_out, rep_y=rep_y_out,
        haz_x=haz_x, haz_y=haz_y, has_hazard=has_haz,
        nearby_org_count=nearby_cnt,
        signal_intensity=sig_int_arr, signal_dir_x=sig_dx_arr,
        signal_dir_y=sig_dy_arr, signal_hits=sig_hits_arr,
    )


def _snapshot_from_batch_row(pb: PerceptionBatch, idx: int) -> PerceptionSnapshot:
    return PerceptionSnapshot(
        food_x=float(pb.food_x[idx]) if pb.has_food[idx] else None,
        food_y=float(pb.food_y[idx]) if pb.has_food[idx] else None,
        food_dist_sq=float(pb.food_dist_sq[idx]),
        threat_x=float(pb.threat_x[idx]) if pb.has_threat[idx] else None,
        threat_y=float(pb.threat_y[idx]) if pb.has_threat[idx] else None,
        threat_dist_sq=float(pb.threat_dist_sq[idx]),
        prey_x=float(pb.prey_x[idx]) if pb.has_prey[idx] else None,
        prey_y=float(pb.prey_y[idx]) if pb.has_prey[idx] else None,
        prey_dist_sq=float(pb.prey_dist_sq[idx]),
        mate_x=float(pb.mate_x[idx]) if pb.has_mate[idx] else None,
        mate_y=float(pb.mate_y[idx]) if pb.has_mate[idx] else None,
        mate_dist_sq=float(pb.mate_dist_sq[idx]),
        herbivore_centroid_x=float(pb.herb_centroid_x[idx]) if pb.has_herb_centroid[idx] else None,
        herbivore_centroid_y=float(pb.herb_centroid_y[idx]) if pb.has_herb_centroid[idx] else None,
        territorial_repulsion_x=float(pb.rep_x[idx]),
        territorial_repulsion_y=float(pb.rep_y[idx]),
        haz_x=float(pb.haz_x[idx]),
        haz_y=float(pb.haz_y[idx]),
        has_hazard=bool(pb.has_hazard[idx]),
        nearby_org_count=int(pb.nearby_org_count[idx]),
        signal_intensity=float(pb.signal_intensity[idx]),
        signal_dir_x=float(pb.signal_dir_x[idx]),
        signal_dir_y=float(pb.signal_dir_y[idx]),
        signal_hits=int(pb.signal_hits[idx]),
    )


def build_neural_inputs_batch(
    pb: PerceptionBatch,
    indices: np.ndarray,
    env: Environment,
    config: SimulationConfig,
) -> np.ndarray:
    """Build exact `(B, input_size)` local sensory tensor directly from `PerceptionBatch`."""
    b_len = int(indices.shape[0])
    n_in, _, _ = effective_neural_dims(config.neural, config.communication)
    core_in = config.neural.input_size
    inp = np.zeros((b_len, n_in), dtype=np.float64)
    if b_len == 0:
        return inp

    idx = indices
    ox = pb.ox[idx]
    oy = pb.oy[idx]
    vr = np.maximum(1.0, pb.vr[idx])

    inp[:, 0] = pb.energy[idx] / np.maximum(1.0, pb.max_energy[idx])
    inp[:, 1] = pb.health[idx] / np.maximum(1.0, pb.max_health[idx])
    inp[:, 2] = np.minimum(1.0, pb.age[idx] / np.maximum(1.0, pb.max_age[idx]))

    hf = pb.has_food[idx]
    if np.any(hf):
        df = np.sqrt(np.maximum(0.0, pb.food_dist_sq[idx])) + 1e-6
        inp[hf, 3] = (pb.food_x[idx][hf] - ox[hf]) / df[hf]
        inp[hf, 4] = (pb.food_y[idx][hf] - oy[hf]) / df[hf]
        inp[hf, 5] = np.maximum(0.0, 1.0 - df[hf] / vr[hf])

    ht = pb.has_threat[idx]
    if np.any(ht):
        dt = np.sqrt(np.maximum(0.0, pb.threat_dist_sq[idx])) + 1e-6
        inp[ht, 6] = (pb.threat_x[idx][ht] - ox[ht]) / dt[ht]
        inp[ht, 7] = (pb.threat_y[idx][ht] - oy[ht]) / dt[ht]
        inp[ht, 8] = np.maximum(0.0, 1.0 - dt[ht] / vr[ht])

    hp = pb.has_prey[idx]
    if np.any(hp):
        dp = np.sqrt(np.maximum(0.0, pb.prey_dist_sq[idx])) + 1e-6
        inp[hp, 9] = (pb.prey_x[idx][hp] - ox[hp]) / dp[hp]
        inp[hp, 10] = (pb.prey_y[idx][hp] - oy[hp]) / dp[hp]
        inp[hp, 11] = np.maximum(0.0, 1.0 - dp[hp] / vr[hp])

    hm = pb.has_mate[idx]
    if np.any(hm):
        dm = np.sqrt(np.maximum(0.0, pb.mate_dist_sq[idx])) + 1e-6
        inp[hm, 12] = (pb.mate_x[idx][hm] - ox[hm]) / dm[hm]
        inp[hm, 13] = (pb.mate_y[idx][hm] - oy[hm]) / dm[hm]

    inp[:, 14] = np.where(pb.has_hazard[idx], 1.0, 0.0)
    # Vectorized local temperature lookup matching `env.temperature_at(x, y)`
    tc = np.clip((ox * env._inv_tile).astype(np.intp), 0, env.cols - 1)
    tr = np.clip((oy * env._inv_tile).astype(np.intp), 0, env.rows - 1)
    local_temp = env.ambient_temperature + env.global_temp_shift + env.local_temp_offset[tr, tc]
    t_norm = (local_temp - pb.thermal_optimum[idx]) / 25.0
    inp[:, 15] = np.clip(t_norm, -1.0, 1.0)
    inp[:, 16] = pb.food_pref[idx]
    inp[:, 17] = pb.prev_move_intensity[idx]

    if core_in >= 24:
        hh = pb.has_hazard[idx]
        if np.any(hh):
            hx = pb.haz_x[idx][hh]
            hy = pb.haz_y[idx][hh]
            hn = np.hypot(hx, hy) + 1e-6
            inp[hh, 18] = hx / hn
            inp[hh, 19] = hy / hn

        hmf = pb.has_mem_food[idx]
        if np.any(hmf):
            mx = pb.mem_food_x[idx][hmf] - ox[hmf]
            my = pb.mem_food_y[idx][hmf] - oy[hmf]
            md = np.hypot(mx, my) + 1e-6
            mstr = pb.mem_food_strength[idx][hmf]
            inp[hmf, 20] = (mx / md) * mstr
            inp[hmf, 21] = (my / md) * mstr

        inp[:, 22] = np.minimum(1.0, pb.nearby_org_count[idx] / 12.0)
        repro_ok = (
            (pb.age[idx] >= config.evolution.maturity_age)
            & (pb.repro_cooldown[idx] <= 0)
            & (pb.energy[idx] >= pb.repro_threshold_energy[idx])
        )
        inp[:, 23] = np.where(repro_ok, 1.0, 0.0)

    if config.communication.enabled:
        inp[:, core_in] = pb.signal_intensity[idx]
        inp[:, core_in + 1] = pb.signal_dir_x[idx]
        inp[:, core_in + 2] = pb.signal_dir_y[idx]

    return inp


def compute_intentions_and_move_fast(
    pb: PerceptionBatch,
    env: Environment,
    config: SimulationConfig,
    rng: np.random.Generator,
    evaluator: BatchedNeuralEvaluator,
    *,
    lazy_neural_telemetry: bool = False,
) -> tuple[dict[int, float], dict[int, bool]]:
    """Run Stage 2 (batched neural + rule fallback) and Stage 3 (vectorized physics) over `PerceptionBatch`."""
    living = pb.living
    n = len(living)
    if n == 0:
        return {}, {}

    # Vectorized food memory update
    if config.behavior.enable_food_memory:
        dt = config.fixed_dt
        hf_arr = pb.has_food
        if np.any(hf_arr):
            for idx in np.flatnonzero(hf_arr):
                o = living[int(idx)]
                fx_m = float(pb.food_x[idx])
                fy_m = float(pb.food_y[idx])
                o.memory_food_x = fx_m
                o.memory_food_y = fy_m
                o.memory_food_strength = 1.0
                pb.mem_food_x[idx] = fx_m
                pb.mem_food_y[idx] = fy_m
                pb.mem_food_strength[idx] = 1.0
                pb.has_mem_food[idx] = True
        decay_mask = (~hf_arr) & (pb.mem_food_strength > 0.0)
        if np.any(decay_mask):
            for idx in np.flatnonzero(decay_mask):
                o = living[int(idx)]
                mem_decay = (0.026 - 0.020 * o.genome.memory_retention) * dt
                new_str = max(0.0, o.memory_food_strength - mem_decay)
                if new_str <= 0.02:
                    o.memory_food_x = None
                    o.memory_food_y = None
                    o.memory_food_strength = 0.0
                    pb.mem_food_strength[idx] = 0.0
                    pb.has_mem_food[idx] = False
                else:
                    o.memory_food_strength = new_str
                    pb.mem_food_strength[idx] = new_str

    desired_vx = np.zeros(n, dtype=np.float64)
    desired_vy = np.zeros(n, dtype=np.float64)
    neural_repro: dict[int, float] = {}
    attack_intent: dict[int, bool] = {}

    is_neural_mode = config.behavior.brain_mode == "neural"
    if is_neural_mode:
        neural_indices = [
            idx for idx, o in enumerate(living) if o.policy_override != "canonical_rule_based"
        ]
        rule_indices = [
            idx for idx, o in enumerate(living) if o.policy_override == "canonical_rule_based"
        ]
    else:
        neural_indices = []
        rule_indices = list(range(n))

    # Batched neural branch
    if neural_indices:
        n_idx_arr = np.asarray(neural_indices, dtype=np.intp)
        neural_orgs = [living[i] for i in neural_indices]
        inputs_mat = build_neural_inputs_batch(pb, n_idx_arr, env, config)
        outputs_mat, _, _ = evaluator.evaluate_batch(
            neural_orgs,
            inputs_mat,
            config,
            lazy_telemetry=lazy_neural_telemetry,
        )
        move_x = outputs_mat[:, 0]
        move_y = outputs_mat[:, 1]
        move_int = outputs_mat[:, 2]
        atk_tend = outputs_mat[:, 3]
        rest_tend = outputs_mat[:, 4]
        repro_tend = outputs_mat[:, 5]

        max_spd_n = pb.max_speed[n_idx_arr]
        heading_mode = config.neural.motor_mode == "heading_turn"
        if heading_mode:
            new_ang = (pb.explore_angle[n_idx_arr] + move_x * (math.pi * 0.45)) % (2.0 * math.pi)
            thrust = np.clip((move_y + 1.0) * 0.5 * move_int, 0.0, 1.0)
            spd_n = max_spd_n * thrust
            nvx = np.cos(new_ang) * spd_n
            nvy = np.sin(new_ang) * spd_n
        else:
            norm_m = np.hypot(move_x, move_y)
            spd_n = max_spd_n * move_int
            safe_n = np.where(norm_m > 1e-6, norm_m, 1.0)
            nvx = np.where(norm_m > 1e-6, (move_x / safe_n) * spd_n, 0.0)
            nvy = np.where(norm_m > 1e-6, (move_y / safe_n) * spd_n, 0.0)

        is_resting = rest_tend > 0.76
        desired_vx[n_idx_arr] = np.where(is_resting, 0.0, nvx)
        desired_vy[n_idx_arr] = np.where(is_resting, 0.0, nvy)

        for local_i, row_idx in enumerate(neural_indices):
            o = living[row_idx]
            o._pending_signal_emit = (
                float(outputs_mat[local_i, 6])
                if (config.communication.enabled and outputs_mat.shape[1] > 6)
                else 0.0
            )
            o.prev_move_intensity = float(move_int[local_i])
            neural_repro[o.id] = float(repro_tend[local_i])
            atk = bool(atk_tend[local_i] > 0.48)
            attack_intent[o.id] = atk
            if is_resting[local_i]:
                o.behavior_state = "rest"
            else:
                if heading_mode:
                    o.explore_angle = float(new_ang[local_i])
                o.behavior_state = (
                    "hunt" if (atk and bool(pb.has_prey[row_idx])) else "explore"
                )

    # Rule-based fallback / mixed-opponent subset preserves exact RNG iteration order
    if rule_indices:
        rule_orgs = [living[i] for i in rule_indices]
        rule_perceptions = {living[i].id: _snapshot_from_batch_row(pb, i) for i in rule_indices}
        r_des, _, r_atk = _ref_compute_intentions(
            rule_orgs,
            rule_perceptions,
            env,
            config,
            rng,
        )
        for i in rule_indices:
            oid = living[i].id
            dvx, dvy = r_des.get(oid, (0.0, 0.0))
            desired_vx[i] = dvx
            desired_vy[i] = dvy
            attack_intent[oid] = r_atk.get(oid, False)

    # Stage 3: Vectorized physics steering + passable boundary/water collision
    max_accel_cfg = config.behavior.max_acceleration
    accel = np.minimum(max_accel_cfg, pb.acceleration)
    dvx = desired_vx - pb.vx
    dvy = desired_vy - pb.vy
    dv_len = np.hypot(dvx, dvy)
    clamp_acc = (dv_len > accel) & (dv_len > 1e-9)
    if np.any(clamp_acc):
        scale_a = accel[clamp_acc] / dv_len[clamp_acc]
        dvx[clamp_acc] *= scale_a
        dvy[clamp_acc] *= scale_a

    drag = config.behavior.drag
    new_vx = (pb.vx + dvx) * drag
    new_vy = (pb.vy + dvy) * drag
    spd = np.hypot(new_vx, new_vy)
    over_spd = (spd > pb.max_speed) & (spd > 1e-9)
    if np.any(over_spd):
        scale_s = pb.max_speed[over_spd] / spd[over_spd]
        new_vx[over_spd] *= scale_s
        new_vy[over_spd] *= scale_s

    dt = config.fixed_dt
    old_x = pb.ox
    old_y = pb.oy
    nx = old_x + new_vx * dt
    ny = old_y + new_vy * dt
    w = config.world.width
    h = config.world.height

    lo_x = nx < 3.0
    hi_x = nx > w - 3.0
    if np.any(lo_x):
        nx[lo_x] = 3.0
        new_vx[lo_x] = np.abs(new_vx[lo_x]) * 0.7
    if np.any(hi_x):
        nx[hi_x] = w - 3.0
        new_vx[hi_x] = -np.abs(new_vx[hi_x]) * 0.7

    lo_y = ny < 3.0
    hi_y = ny > h - 3.0
    if np.any(lo_y):
        ny[lo_y] = 3.0
        new_vy[lo_y] = np.abs(new_vy[lo_y]) * 0.7
    if np.any(hi_y):
        ny[hi_y] = h - 3.0
        new_vy[hi_y] = -np.abs(new_vy[hi_y]) * 0.7

    # Vectorized terrain passability check
    inv_t = env._inv_tile
    cols_t = env.cols
    rows_t = env.rows
    pass_xy = (
        (nx >= 0.0) & (nx < w) & (ny >= 0.0) & (ny < h)
        & (env.terrain[np.clip((ny * inv_t).astype(np.intp), 0, rows_t - 1), np.clip((nx * inv_t).astype(np.intp), 0, cols_t - 1)] != TERRAIN_WATER)
    )
    final_x = np.where(pass_xy, nx, old_x)
    final_y = np.where(pass_xy, ny, old_y)

    blocked_mask = ~pass_xy
    if np.any(blocked_mask):
        b_indices = np.flatnonzero(blocked_mask)
        for bi in b_indices:
            nx_b = float(nx[bi])
            ny_b = float(ny[bi])
            ox_b = float(old_x[bi])
            oy_b = float(old_y[bi])
            if env.is_passable(nx_b, oy_b):
                final_x[bi] = nx_b
                new_vy[bi] = -new_vy[bi] * 0.6
            elif env.is_passable(ox_b, ny_b):
                final_y[bi] = ny_b
                new_vx[bi] = -new_vx[bi] * 0.6
            else:
                new_vx[bi] = -new_vx[bi] * 0.7
                new_vy[bi] = -new_vy[bi] * 0.7
                living[int(bi)].explore_angle += math.pi * 0.75

    dists = np.hypot(final_x - old_x, final_y - old_y)
    trail_len = config.analytics.trail_length
    for idx, o in enumerate(living):
        fx_v = float(final_x[idx])
        fy_v = float(final_y[idx])
        o.x = fx_v
        o.y = fy_v
        o.vx = float(new_vx[idx])
        o.vy = float(new_vy[idx])
        o.distance_traveled += float(dists[idx])
        if trail_len > 0:
            if o.trail.maxlen != trail_len:
                from collections import deque
                o.trail = deque(o.trail, maxlen=trail_len)
            o.trail.append((round(fx_v, 1), round(fy_v, 1)))
        elif o.trail:
            o.trail.clear()

    return neural_repro, attack_intent
