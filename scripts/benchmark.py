"""Reproducible EvoWorld V2 performance benchmark and 10,000-tick memory stress test."""

from __future__ import annotations

import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.config import SimulationConfig, WorldConfig
from backend.engine.simulation import SimulationEngine


def benchmark_population(pop_size: int, ticks: int = 80) -> dict:
    """Measure uninstrumented ticks/sec & ms/tick, plus separate peak memory pass."""
    herb = int(pop_size * 0.72)
    omni = int(pop_size * 0.16)
    carn = pop_size - herb - omni

    scale = max(1.0, (pop_size / 500.0) ** 0.5)
    max_pop = max(pop_size + 500, int(pop_size * 1.5))
    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(
            width=round(1600.0 * scale, 1),
            height=round(1000.0 * scale, 1),
            initial_population=herb,
            initial_omnivores=omni,
            initial_predators=carn,
            max_population=max_pop,
            carrying_capacity_soft=min(max_pop, max(pop_size, 500)),
            initial_food=min(10000, pop_size * 2),
            max_food=min(20000, pop_size * 3),
            food_regeneration_rate=min(100.0, max(2.0, pop_size * 0.015)),
        ),
    )

    # 1. Pure uninstrumented timing pass (no tracemalloc slowdown)
    engine = SimulationEngine(cfg)
    engine.run_ticks(5)
    t0 = time.perf_counter()
    res = engine.run_ticks(ticks)
    elapsed = time.perf_counter() - t0

    # 2. Separate traced memory pass (10 ticks)
    tracemalloc.start()
    mem_eng = SimulationEngine(cfg)
    mem_eng.run_ticks(10)
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "target_pop": pop_size,
        "end_pop": res["final_population"],
        "ticks": ticks,
        "elapsed_s": round(elapsed, 4),
        "ms_per_tick": round((elapsed / ticks) * 1000.0, 2),
        "ticks_per_sec": round(ticks / max(1e-6, elapsed), 1),
        "peak_mem_mb": round(peak_mem / (1024 * 1024), 2),
        "cur_mem_mb": round(current_mem / (1024 * 1024), 2),
    }


def stress_test_10k_ticks() -> dict:
    """Run 10,000 ticks uninstrumented verifying bounded memory structures and zero failures."""
    cfg = SimulationConfig(seed=42)
    eng = SimulationEngine(cfg)
    t0 = time.perf_counter()
    res = eng.run_ticks(10000)
    elapsed = time.perf_counter() - t0
    return {
        "ticks": 10000,
        "elapsed_s": round(elapsed, 2),
        "ticks_per_sec": round(10000 / max(1e-6, elapsed), 1),
        "end_pop": res["final_population"],
        "total_births": eng.world.total_births,
        "total_deaths": eng.world.total_deaths,
        "hist_max_gen": eng.world.max_generation_seen,
        "history_len": len(eng.analytics.history),
        "dead_records_len": len(eng.world.dead_records),
        "org_by_id_len": len(eng.world.org_by_id),
    }


def main() -> None:
    print("EvoWorld V2 Simulation Benchmark & 10k-Tick Stress Test")
    print(f"Python: {platform.python_version()} | NumPy: {np.__version__}")
    print(f"Platform: {platform.platform()} | CPU cores: {os.cpu_count()}")
    print("-" * 82)
    for n, ticks in ((100, 120), (500, 80), (1000, 60), (5000, 25)):
        r = benchmark_population(n, ticks=ticks)
        print(
            f"N={r['target_pop']:>5} (end={r['end_pop']:>5}) | "
            f"{r['ticks']:>3} ticks in {r['elapsed_s']:>6.3f}s | "
            f"{r['ms_per_tick']:>6.2f} ms/tick | {r['ticks_per_sec']:>6.1f} ticks/s | "
            f"peak={r['peak_mem_mb']:>5.2f} MB"
        )
    print("-" * 82)
    st = stress_test_10k_ticks()
    print(f"10,000-Tick Stress: {st}")


if __name__ == "__main__":
    main()
