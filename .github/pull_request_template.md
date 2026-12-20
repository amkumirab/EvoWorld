## Summary
<!-- Summarize the change and why it is needed. -->

## Verification
- [ ] Backend tests pass (`python -u -m pytest backend/tests -v`)
- [ ] Frontend type-check passes (`npx tsc --noEmit` in `frontend/`)
- [ ] Frontend tests pass (`npm test` in `frontend/`)
- [ ] Frontend production build succeeds (`npm run build` in `frontend/`)

## Compatibility and scientific integrity checklist
- [ ] Preserves save schema `4.6.0` compatibility or documents an explicit schema bump and migration
- [ ] Maintains per-tick Stage 8 energy conservation (`|energy_residual| < 1e-9`)
- [ ] Preserves deterministic multi-stream `PCG64` RNG behavior (new mechanics opt-in by default)
- [ ] Does not weaken existing validation checks or test assertions
- [ ] Updates relevant documentation under `README.md` or `docs/`
