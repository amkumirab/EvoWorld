# EvoWorld Software Architecture

EvoWorld strictly separates the deterministic simulation engine, scientific analytics, persistence, API transport, and browser visualization.

```text
+-------------------------------------------------------------------------+
|                       React + TypeScript Frontend                       |
|  WorldCanvas | Observer Mode | Lost Ages Archive | Recharts Dashboards  |
+------------------------------------+------------------------------------+
                                     | REST + WebSocket (/ws/simulation)
+------------------------------------v------------------------------------+
|                      FastAPI API & Security Layer                       |
|  Host/Origin Middleware | Pre-Handshake WS Guard | Async Loop | Exports |
+------------------------------------v------------------------------------+
|                       SimulationEngine & World                          |
|  Fixed 8-Stage Timestep | Isolated PCG64 Streams | Energy Ledger        |
|  Environment (Terrain, Echo Field, Stellar Cycles)                      |
|  Genetics & Morphology | Behavior / NeuralBrain | CommunicationField    |
|  Metabolism | Reproduction | SpatialHash / CSRGrid2D | Lost Ages        |
+-------------------------------------------------------------------------+
```

## Module Responsibilities

| Directory | Responsibility |
|---|---|
| `backend/engine/` | Core simulation state, fixed-timestep loop (`world.py`, `simulation.py`), configuration validation (`config.py`), isolated `PCG64` streams (`rng.py`), genetics (`genetics.py`), morphology (`morphology.py`), signaling (`communication.py`), stellar epochs (`stellar_cycles.py`), historical archiving (`lost_ages.py`), and metabolism/reproduction/behavior. |
| `backend/engine/kernel/` | Optional computational kernels: column-major `CSRGrid2D` spatial indexing (`spatial_csr.py`) and batched NumPy neural forward pass (`neural_batch.py`). |
| `backend/analytics/` | Bounded time-series collection (`collector.py`), lineage trees (`ancestry.py`), survival/selection metrics (`scientific.py`), and paired statistical tests (`statistics.py`). |
| `backend/persistence/` | Versioned JSON serialization with Schema `4.6.0` and legacy migrations (`serializer.py`), checkpoint replay and isolated timeline branching (`replay.py`), crash-safe long-horizon storage (`long_horizon.py`), and SQLite experiment index (`database.py`). |
| `backend/scenarios/` | 11 scenario presets (`presets.py`), job execution (`experiment_runner.py`), standardized out-of-distribution benchmarks (`generation_benchmark.py`), crash-recoverable campaigns (`research_runner.py`), 13-group ablation studies (`neuroevolution_study.py`), and matched-core-weight communication experiments (`matched_communication.py`). |
| `backend/api/` | FastAPI REST endpoints, WebSocket streaming, loopback-safe `Host`/`Origin` enforcement, and transactional JSON save import and export (`server.py`). |
| `frontend/src/` | Observer design system (`styles/observerTokens.ts`), HTML5 Canvas renderer (`WorldCanvas.tsx`), specimen inspector (`OrganismInspector.tsx`), extinction archive (`LostAgesView.tsx`), analytics/genetics/experiment views, and Vitest integration suite. |

## Key Design Decisions

1. **Decoupled Simulation and Rendering:** `World.step()` executes on a fixed timestep (`fixed_dt = 1.0`). The FastAPI background loop broadcasts WebSocket snapshots while headless experiment runners execute without frame throttling.
2. **Deterministic Multi-Stream RNG:** Independent `numpy.random.PCG64` streams (`terrain`, `genome`, `spawn`, `neural`, `morphology`, `communication`, `mutation`, `environment`, `behavior`) prevent optional subsystems from perturbing baseline draws when disabled.
3. **Reference vs. Optimized Kernels:** `ComputeConfig.reference()` and `ComputeConfig.csr_only()` share column-major traversal and scalar perception. Regression tests compare their canonical state hashes within the same runtime. `ComputeConfig.v4_fast()` uses vectorized NumPy operations and can differ in floating-point rounding. Saves and manifests record execution provenance.
4. **Conserved Stage 8 Energy Accounting:** Environmental inputs, metabolic costs, morphology maintenance, signal emission/reception upkeep, combat, reproduction biomass construction, and external sandbox interventions are tracked in a per-tick ledger (regression checks use `|energy_residual| < 1e-9`).
5. **Bounded Memory:** Time-series history, deceased organism records, Lost Ages events (`800`), extinct lineage records (`300`), and checkpoint retention windows are bounded. Replay can reconstruct ticks reachable from a retained checkpoint through a continuous intervention journal within the configured replay offset.
6. **Transactional Persistence and Legacy Migration:** `export_simulation_state()` captures full IEEE-754 neural weights, RNG bit-generator states, terrain/echo/stellar/communication fields, lineage counters, and Lost Ages records. Malformed save imports fail before mutating the active world. Schema `4.6.0` supports backward migration from historical V1..4.5.0 saves, P2-B, and RC.1 paths.
7. **Local Workstation Security:** Launchers bind to loopback. The API checks the request host and any supplied origin on state-changing HTTP requests and WebSocket handshakes, and checks paths during persisted campaign discovery. See the [security policy](../SECURITY.md).
