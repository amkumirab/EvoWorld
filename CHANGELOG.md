# Changelog

All notable releases, scientific integrity fixes, and architectural milestones in **EvoWorld: Echoes of Extinction** are summarized here.

## [Unreleased]

### Fixed
- Isolate diversity sampling from behavior. Extra views and telemetry frequency no longer steer large populations. Runs exceeding 400 genomes or 300 neural genomes can diverge from older builds that shared the random stream. Retain the original executable for exact historical replication.
- Update the frontend test DOM to use the patched HTML parser. Node.js 22.12 is the minimum supported 22.x version for the frontend toolchain.

## [4.0.0] — EvoWorld: Echoes of Extinction (First Public Release)

### Highlights
- **Observer Mode:** A full-viewport canvas (`O`) with playback and speed controls, a dismissible Observer Briefing, a collapsible Specimen Inspector (`I`) and reduced-motion support. Sandbox controls are disabled in this mode.
- **Ecological & Evolutionary Subsystems (all opt-in, disabled by default):**
  - **The Echo Field:** Mass- and energy-conserving mortality traces biasing plant regeneration location without adding free energy.
  - **The Dying Star:** Four recurring stellar regimes (*The Awakening*, *The Eclipse*, *The Collapse*, *The Rebirth*) with smooth cubic Hermite transitions driven by an isolated `PCG64` schedule stream.
  - **The Living Forms:** Three heritable morphological traits (`ocular_crest`, `chitin_shell`, `thermal_mantle`) coupling low-light vision, armor/agility trade-offs, thermal tolerance, and convex metabolic upkeep.
  - **The First Language:** Neural-only single-channel local pulse communication (`comm_ext_v1`, `21/27 -> H -> 7`) with deterministic 4-stage update ordering, self-exclusion, real emission/sensory upkeep costs, and a matched-core-weight 3-arm experimental runner (`M0` / `M1` / `M2`).
  - **The Lost Ages:** Bounded deterministic world history archive (`800` events, `300` extinct clades) preserving vanished lineage specimens with explicit retained-record vs. evicted verification badges, integrated with Checkpoint Replay and Isolated Timeline Branching.
- **Numerical Determinism & Reproducibility:**
  - Column-major `CSRGrid2D` traversal and scalar perception match the reference path in regression tests comparing canonical state hashes in the same runtime. `v4_fast` retains vectorized computation.
  - Strict Schema `4.6.0` persistence with transactional validation, backward migration covered by archival fixtures from `V1.0..4.5.0`, `P2-B`, and `RC.1` paths (including same-tick founder conservatism), and registered historical read-only source revisions (`V3.1.6..V4.0.0-rc.3`).
- **Local Workstation Security & CI:** Loopback defaults (`127.0.0.1`), `Host` allowlisting (`EVOWORLD_ALLOWED_HOSTS`), allowlist checks on supplied `Origin` headers for mutating HTTP requests and WebSocket handshakes, with rejection before WebSocket upgrade, path-traversal guards, multi-OS GitHub Actions CI (`ubuntu-latest` + `windows-latest`), issue/PR templates, and `CITATION.cff`.

### Earlier Pre-Release Evolution
- **V4.0.0-RC.3:** Fixed three authentic historical save migration regressions across `P2-A`, `P2-B`, and `RC.1` fixtures generated from Git tags; clarified reception-cost confounding in matched communication documentation.
- **V4.0.0-RC.2:** Fixed Linux Tick-2 `csr_only` vs `reference` divergence, hardened specimen phenotype validation and local `Host`/`Origin` WebSocket security, refined Observer Mode and Lost Ages synthesis, and added the matched-core-weight communication protocol.
- **V4.0.0-RC.1:** Hardened archive payload validation, fixed legacy lineage baseline migration, added Observer Mode and Welcome Briefing, and synchronized separated version metadata.
- **V4.0.0-alpha.0 – P2-B:** Introduced batched NumPy neural kernel, CSR spatial grid, bounded long-horizon storage with crash recovery, Echo Field, Dying Star epochs, Living Forms morphology, Observer visual identity, First Language signaling, and The Lost Ages extinction archive.
- **V3.1.x:** Added energy-conserving reproduction accounting, strict multi-stream `PCG64` RNG persistence, deterministic replay/branching, crash-recoverable research campaigns, role-stratified generation benchmarking, and 13-group controlled neuroevolution ablations.
- **V1.0 – V3.0:** Core 2D artificial-life engine, rule-based and recurrent neural agents, FastAPI + WebSocket backend, React/Canvas/Recharts laboratory frontend, genetics/ancestry analytics, and save/load persistence.
