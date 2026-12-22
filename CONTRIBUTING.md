# Contributing to EvoWorld

Thank you for your interest in contributing to **EvoWorld: Echoes of Extinction**.

## Local Development Setup

### Prerequisites
- Python 3.12+
- Node.js 22.12 or later in the 22.x series (the CI series) or Node.js 24 (verified on Windows), with `npm`

### Backend
```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### Frontend
```bash
cd frontend
npm ci
cd ..
```

## Running Verification Checks

```bash
# Backend test suite
python -u -m pytest backend/tests -v --durations=20 -o faulthandler_timeout=120

# Frontend type-check, tests, and production build
cd frontend
npx tsc --noEmit
npm test
npm run build
```

## Engineering and Scientific Guidelines

1. **Determinism first:** Simulation dynamics use isolated `numpy.random.PCG64` streams in `backend/engine/rng.py`. Never pull from global NumPy or Python random state inside the engine.
2. **Conserved bioenergetics:** New biological mechanisms that spend, store, or transfer energy must route through the Stage 8 energy ledger and preserve `|energy_residual| < 1e-9` per tick.
3. **Opt-in mechanics:** Any change that alters existing evolutionary trajectories should be disabled by default behind validated configuration fields in `backend/engine/config.py`.
4. **Save schema integrity:** Preserve `SAVE_SCHEMA_VERSION = "4.6.0"` strict validation. If a change requires new persisted state, introduce an explicit schema version bump, deterministic migration, and regression tests using real fixtures.
5. **Line endings:** Keep LF line endings on source files (enforced by `.gitattributes` and `.editorconfig`) because deterministic source fingerprinting hashes backend Python source bytes directly.
6. **Honest reporting:** Distinguish exploratory small-sample runs from confirmatory studies, preserve negative results, and avoid weakening existing assertions.

## Pull Requests

- Keep changes focused on a single defect, experiment, or feature.
- Add regression tests for every bug fix and persistence invariant.
- Include exact test commands and results in your pull request description.
