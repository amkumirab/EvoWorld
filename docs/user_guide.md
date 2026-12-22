# EvoWorld: Echoes of Extinction — User and Researcher Guide

EvoWorld is a local, deterministic 2D artificial-life and neuroevolution laboratory. Digital organisms forage, evade predators, inherit physical and morphological traits, emit bounded local pulses, and adapt across cosmic environmental regimes under strict per-tick energy conservation.

---

## 1. Installation and Startup

### Requirements
- **Python 3.12+**
- **Node.js 22.12 or later in the 22.x series** (the CI series) or **Node.js 24** (verified on Windows), with `npm`
- Runs locally on CPU with no external APIs, cloud services, or accounts.

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd frontend
npm ci
cd ..
.\scripts\start.ps1
```

### Linux / macOS (Bash)
```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r backend/requirements.txt
cd frontend
npm ci
cd ..
chmod +x scripts/start.sh
./scripts/start.sh
```

Open `http://127.0.0.1:5173`. API health check: `http://127.0.0.1:8000/api/health`.

> **Local security:** The launch scripts bind to `127.0.0.1`. To use a custom frontend port, set `EVOWORLD_ALLOWED_ORIGINS=http://127.0.0.1:<port>` before starting Uvicorn. This replaces the default origin list. See the [security policy](../SECURITY.md) for request checks and file handling.

---

## 2. Observer Mode and Navigation

When opening EvoWorld for the first time, the **Observer Briefing** modal offers two entry points:
- **Explore Echoes:** Loads **Preset 11 (`echoes_first_language`)**—enabling the Echo Field, Dying Star stellar eras, Living Forms morphology, and First Language local signaling—and enters **Observer Mode**. If a simulation has already progressed past Tick 0, EvoWorld asks for confirmation before resetting.
- **Research Laboratory:** Opens the full workspace without modifying the current simulation.

### Observer Mode Controls
Observer Mode clears armed sandbox actions when you enter. You can still play, pause, advance ticks and change simulation speed.
- **Inspect an Organism:** Click any organism on the canvas to open the collapsible **Organism Inspector**, displaying derived phenotype trade-offs, communication pulse counters, neural activations, and heritable genotype values.
- **Overlay Toggles:** Toggle **Signals** (attenuated pulse wavefronts), **Trails**, **Echo** (environmental mortality traces), **Atmos** (stellar era lighting), or **Static** (reduced-motion mode).
- **Camera:** Mouse wheel zooms (`0.15x–4.5x`), click-drag pans, and the bottom-right controls fit the ecosystem view.
- **Keyboard Shortcuts** (disabled while modal dialogs are open):
  - `Space` — Play / Pause
  - `S` — Step `+1` tick
  - `O` — Toggle Observer Mode
  - `I` — Toggle Organism Inspector drawer
  - `T` / `V` — Toggle movement trails / sensory vision radii
  - `Esc` — Clear selection or exit Observer Mode

### The Lost Ages Archive
Open **The Lost Ages** tab to browse the factual chronological synthesis, filter stellar era transitions and population collapses, inspect vanished clade specimens (with verification badges indicating retained exact records versus evicted ring-buffer snapshots), and fork **Alternative Histories** from retained checkpoints. Replay is available within the reconstructable intervals shown by the timeline.

---

## 3. Running Scientific Experiments

### Interactive Experiment Lab
1. Open the **Experiment Lab** tab.
2. Select a scenario preset and review the **Experimental Protocol & Epistemic Scope** summary.
3. Execute a **Multi-Seed Batch**, **Controlled A/B Comparison**, **Parameter Sweep**, or **13-Group Neuroevolution Ablation Study**.
4. Export structured **CSV** or **JSON** datasets for external analysis.

### Headless Matched-Core-Weight Communication CLI
Compare signaling disabled (`M0`), emission-cost-only (`M1`), and full signaling (`M2`) starting from identical Tick-0 terrain, food, founder positions, genomes, and core neural weights per seed (run with `.venv` activated, or substitute `.\.venv\Scripts\python.exe` on Windows / `./.venv/bin/python` on Linux/macOS):

```bash
python scripts/run_matched_comm_pilot.py --seeds 42,101,202,303 --ticks 1000 --comm-init matched_random --kernel v4_fast --out research_runs/matched_comm
```

The [archived exploratory pilot](../examples/matched_communication_pilot/README.md) comes from `V4.0.0-rc.2-pre1`. Running the CLI in V4.0.0 produces a new dataset.

### Saving, Migrating, and Restoring Worlds
Open **Settings -> Save & Restore Ecosystem** to export or import Schema `4.6.0` JSON snapshots. Legacy saves (`V1.0` through `4.5.0`, plus P2-B and RC.1 paths) migrate transparently with non-fabricated import-time baselines (`peak_population_known=False`) and explicit warnings.

---

## 4. Scientific Interpretation Notes
- Each integer seed is one independent statistical unit (`n < 20` seeds = exploratory pilot).
- Reception-enabled (`M2`) vs. reception-disabled (`M1`) comparisons capture the **combined effect of signal information and reception-related metabolic cost**, not pure informational benefit alone.
- Neural complexity reflects active synapse budget and metabolic upkeep, not biological intelligence or consciousness.
- Communication metrics quantify local energetic pulse emission and directional sensing, not symbolic or semantic language.
