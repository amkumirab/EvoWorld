# EvoWorld: Echoes of Extinction

EvoWorld is a local artificial-life simulator for replaying and comparing seeded digital ecosystems. It records per-tick energy flows and supports paired experiments on traits and signaling.

![EvoWorld Live World and Organism Inspector](docs/screenshots/live_world_inspector.png)

## Objectives

EvoWorld separates an autonomous, deterministic simulation engine from browser-based observation and scientific analytics. It is designed for studying how complex behavior, lineage turnover, and morphological or signaling trade-offs arise from explicit bioenergetic constraints, inheritance, mutation, and environmental pressures rather than scripted outcomes.

## Key Capabilities

- **Observer Mode** (`O`) hides sandbox tools while keeping play, pause, step and speed controls available. The full-viewport canvas includes specimen inspection (`I`), reduced motion and overlays for signals, trails, ecological traces and stellar atmosphere.
- **Genetics, Inheritance, and Natural Selection:** Each organism carries a bounded quantitative genotype governing speed, vision radius, body size, basal metabolic rate, energy capacity, lifespan, reproduction thresholds, aggression, risk tolerance, and diet preference. Asexual cloning and sexual crossover apply bounded mutations subject to explicit phenotype trade-offs.
- **Morphology (`Living Forms`, opt-in):** Three heritable traits (`ocular_crest`, `chitin_shell`, `thermal_mantle`) couple low-light vision extension, armor mitigation versus agility penalties, thermal tolerance, and convex ongoing metabolic maintenance costs.
- **Recurrent Neural Agents and Neuroevolution:** Organisms can operate with rule-based baselines or evolvable feedforward/recurrent neural controllers with optional persistent internal memory and connection-mask evolution.
- **Local Evolutionary Communication (`First Language`, opt-in):** Neural agents can emit bounded, short-lived, attenuated single-channel pulses and sense directional gradients from nearby organisms under real emission and sensory maintenance costs. Emissions exclude the sender itself and follow a deterministic four-stage update order (`Observe -> Decide -> Deduct/Suppress Cost -> Publish`). Experimental pilot runs are strictly exploratory (see [Scientific Model](docs/scientific_model.md) and [Matched Communication Pilot](examples/matched_communication_pilot/README.md)).
- **Stellar Eras (`The Dying Star`, opt-in):** Long-timescale planetary cycles (**The Awakening**, **The Eclipse**, **The Collapse**, **The Rebirth**) shift illumination, ambient temperature, and primary productivity via smooth cubic Hermite transitions driven by an isolated RNG stream.
- **Ecological Memory (`The Echo Field`, opt-in):** Organism mortality deposits finite, decaying, diffusing spatial traces on terrain tiles that gently bias plant regeneration location without creating free energy.
- **The Lost Ages Extinction Archive:** A bounded chronological ledger recording era transitions, lineage emergences and extinctions, trophic role extirpations, global extinctions, demographic peaks and collapses, and trait shifts. Preserves extinct clade specimen snapshots and distinguishes retained authoritative records from evicted ring-buffer entries.
- **Deterministic Replay and Alternative Histories:** Checkpoints and an intervention journal let you reconstruct ticks within retained replay intervals, inspect lineages and fork isolated timelines from retained checkpoints.
- **Scientific Experimentation and Reproducibility:** Built-in scenario presets (11 total), multi-seed batch runs, parameter sweeps, A/B comparisons, 13-group controlled neuroevolution ablation studies, matched-core-weight communication experiments, standardized out-of-distribution arena benchmarks, CSV/JSON exports, and crash-recoverable checkpointing.

## Technology Stack

| Layer | Technologies |
|---|---|
| **Backend & Engine** | Python 3.12+, NumPy, FastAPI, Pydantic v2, Uvicorn, WebSockets, SQLite |
| **Testing & Validation** | Pytest, HTTPX |
| **Frontend** | React, TypeScript, Vite, Tailwind CSS, HTML5 Canvas, Recharts, Lucide Icons |
| **Frontend Testing** | Vitest, Testing Library |

Everything runs locally on CPU with no external APIs, cloud services, or accounts required.

## Architecture Overview

```text
EvoWorld/
├── backend/
│   ├── engine/          # Fixed-timestep simulation, genetics, morphology, communication,
│   │                    # stellar cycles, Echo Field, Lost Ages archive, neural & CSR kernels
│   ├── analytics/       # Time-series snapshots, ancestry, Kaplan-Meier survival, statistics
│   ├── scenarios/       # 11 presets, batch/ablation/matched-comm runners, arena benchmarks
│   ├── persistence/     # Schema 4.6.0 serializer (+ legacy migrations), replay/branching, SQLite
│   ├── api/             # FastAPI REST + WebSocket server with local Host/Origin guards
│   └── tests/           # 171 backend tests + authentic historical migration fixtures
├── frontend/
│   ├── public/          # Application favicon
│   └── src/             # Observer Canvas, Lost Ages archive, Inspector, Dashboards, Labs
├── docs/                # Architecture, scientific model, user guide, and screenshots
├── examples/            # Sample ecosystem configs, headless script, curated pilot outputs
├── scripts/             # Startup scripts (PowerShell/Bash) and reproducible CLI runners
├── .github/             # Multi-OS CI workflow, issue templates, PR template
└── CITATION.cff / CONTRIBUTING.md / SECURITY.md / CHANGELOG.md / LICENSE
```

Detailed module boundaries and design decisions are documented in [docs/architecture.md](docs/architecture.md).

## Installation

### Requirements
- **Python 3.12+**
- **Node.js 22.12 or later in the 22.x series** (the CI series) or **Node.js 24** (verified on Windows), with `npm`

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd frontend
npm ci
cd ..
```

### Linux / macOS (Bash)
```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r backend/requirements.txt
cd frontend
npm ci
cd ..
```

## Running the Application

Both startup scripts bind strictly to loopback (`127.0.0.1:8000` API, `127.0.0.1:5173` frontend).

**Windows:**
```powershell
.\scripts\start.ps1
```

**Linux / macOS:**
```bash
chmod +x scripts/start.sh
./scripts/start.sh
```

Or launch both services manually in separate terminals (with `.venv` activated or via the explicit `.venv` Python executable):
```powershell
# Windows — Terminal 1 (from repository root)
.\.venv\Scripts\python.exe -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8000

# Windows — Terminal 2 (from frontend/)
npm run dev -- --host 127.0.0.1 --port 5173
```
```bash
# Linux / macOS — Terminal 1 (from repository root)
./.venv/bin/python -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8000

# Linux / macOS — Terminal 2 (from frontend/)
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173` in a browser. The API health endpoint is available at `http://127.0.0.1:8000/api/health`.

## Running Tests

With the virtual environment activated (or replacing `python` with `.\.venv\Scripts\python.exe` on Windows / `./.venv/bin/python` on Linux/macOS):

```bash
# Complete backend test suite
python -u -m pytest backend/tests -v --durations=20 -o faulthandler_timeout=120

# Frontend type-check, unit tests, and production bundle
cd frontend
npx tsc --noEmit
npm test
npm run build
```

## Example Experiment

Run a paired matched-core-weight communication experiment (silent core baseline `M0`, emission-cost-only control `M1`, and full signaling `M2`) using the activated virtual environment (or explicit `.venv` Python executable):

```bash
python scripts/run_matched_comm_pilot.py --seeds 42,101,202,303 --ticks 1000 --comm-init matched_random --kernel v4_fast --out research_runs/matched_comm
```

Each seed initializes identical Tick-0 terrain, food, founder positions, genomes, and core neural weights across arms before enabling signal channels, and writes structured CSV and JSON outputs to `--out`. The [archived exploratory pilot](examples/matched_communication_pilot/README.md) comes from `V4.0.0-rc.2-pre1` and is preserved byte for byte. Running the CLI in V4.0.0 produces a new dataset.

A standalone headless comparison script is also available at `examples/run_headless_comparison.py`.

## Known Limitations

- **Numerical determinism boundary:** Regression tests compare canonical state hashes for `ComputeConfig.reference()` and `ComputeConfig.csr_only()` under the same runtime and configuration. Separate tests compare scalar and batched neural outputs with absolute and relative tolerances of `1e-12`. `ComputeConfig.v4_fast()` uses vectorized NumPy operations, and replay and research resume depend on the recorded kernel and numerical environment.
- **Exploratory communication results:** Included small-sample communication pilot data (`n = 4` seeds) is strictly exploratory. Comparing reception-enabled (`M2`) versus reception-disabled (`M1`) arms measures the **combined consequences of available signal information and reception-related metabolic costs**, not the isolated informational benefit of communication. Evolved pulse signaling does not constitute semantic language, symbolic grammar, or consciousness.
- **Bounded historical archives:** Long-running worlds cap retained chronicle events (`800`), extinct lineage records (`300`), and full deceased organism records (`max_dead_records`). Evicted specimens are labeled as structurally validated. Retained specimens can be checked against the original archive record.
- **Integrity vs. authentication:** Unkeyed SHA-256 digests detect accidental corruption, truncation, and schema drift, not malicious local tampering.
- **Local workstation security model:** Run on loopback (`127.0.0.1`) with trusted clients and files. Public hosting is unsupported. See the [security policy](SECURITY.md) for the trust boundary.

## Documentation

- [User & Researcher Guide](docs/user_guide.md)
- [Software Architecture](docs/architecture.md)
- [Scientific Model & Equations](docs/scientific_model.md)
- [Matched Communication Pilot Note](examples/matched_communication_pilot/README.md)
- [Changelog](CHANGELOG.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Citation Metadata](CITATION.cff)

## Maintainer

Independent software and artificial-life research project maintained by **Amirali Mirabzadeh Ardekani**.

## License

Released under the [MIT License](LICENSE).
