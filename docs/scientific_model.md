# EvoWorld Scientific Model & Mathematical Foundations

EvoWorld is an individual-based artificial-life simulation designed to study emergent ecological and evolutionary dynamics from explicit bioenergetic trade-offs, local sensory perception, inheritance, and mutation.

> **Scientific Scope Disclaimer:** EvoWorld is an abstract computational model of evolution and ecology. It does not simulate molecular genetics, physiology, epidemiology, or biological speciation in real organisms.

---

## 1. Genotype-to-Phenotype Mapping & Trade-Offs

Each organism carries a 14-gene scalar vector $\mathbf{g} \in \mathbb{R}^{14}$ bounded within biologically plausible intervals, plus an optional flat neural weight vector $\mathbf{w} \in \mathbb{R}^{216}$.

Explicit structural trade-offs ensure no single extreme genotype can dominate across environments:

1. **Body Size ($s$) vs. Mass & Agility:**
   - Structural health capacity scales linearly: $H_{\max} = 45 + 11 s$.
   - Energy storage is bounded by body structure: $E_{\max} = \min(g_{E}, 140 + 22 s)$.
   - Basal metabolic rate scales super-linearly with normalized mass $m = s / 8$:
     $$C_{\text{basal}} = g_{\text{bmr}} \cdot (0.45 + 0.55 \cdot m^{1.45})$$
   - Acceleration decreases with size: $a = \frac{0.52}{0.65 + 0.35 m}$.
   - Kinetic movement cost grows with both mass and squared velocity:
     $$C_{\text{move}} = 0.018 \cdot m^{1.35} \cdot \|\mathbf{v}\|^2$$

2. **Sensory Range ($r_v$) vs. Maintenance Cost:**
   - Organisms perceive food and other organisms **strictly** within Euclidean distance $d \le r_v$.
   - Continuous sensory upkeep scales super-linearly: $C_{\text{vision}} = 0.0014 \cdot r_v^{1.15}$.

3. **Immunity ($g_{\text{res}}$) vs. Metabolic Upkeep:**
   - Genetic disease resistance reduces infection probability ($1 - 0.88 \, g_{\text{res}}$), lowers mortality, and speeds recovery.
   - Continuous immune upkeep costs $C_{\text{imm}} = 0.045 \cdot g_{\text{res}}^{1.4}$.

4. **Diet Specialization ($p \in [0, 1]$):**
   - `food_preference` maps continuously to herbivore ($p < 0.35$), omnivore ($0.35 \le p \le 0.65$), and carnivore ($p > 0.65$).
   - Convex specialist efficiency trade-off:
     $$\eta_{\text{plant}} = \max(0.05, 0.94 (1 - p)^{0.72}), \qquad \eta_{\text{meat}} = \max(0.05, 0.90 \, p^{0.75})$$
   - Generalists ($p \approx 0.5$) can consume both plants and prey/carrion, but extract less energy per unit than specialists.

5. **Thermal Tolerance ($T_{\text{opt}}$):**
   - Tolerance window width scales slightly with body size: $\Delta T = 7.5 + 0.45 s$.
   - Excess thermal deviation $|T_{\text{local}} - T_{\text{opt}}| - \Delta T > 0$ incurs a penalty $0.008 \, (\Delta T_{\text{excess}})^{1.6}$ per tick.

---

## 2. Energy & Biomass Conservation (V2.1)

Total ecosystem energy at tick $t$ is the exact sum of stored organism energy, organism structural biomass, and world food energy:
$$E_{\text{total}}(t) = \sum_i E_i(t) + \sum_i B_i(t) + F(t)$$

- **Reproduction Construction Conservation:** Offspring initial biomass $B_{\text{child}} = \min(B_{\text{adult}}, 0.55 \, I_{\text{parent}})$ and initial stored energy $E_{\text{child}} = I_{\text{parent}} - B_{\text{child}}$ are funded strictly from parental investment $I_{\text{parent}}$ (plus dissipated overhead).
- **Juvenile Somatic Growth:** Juveniles with $B_i < B_{\text{adult}}$ and energy surplus above $45\%$ convert up to $0.35\,\Delta t$ units per tick 1:1 from $E_i$ into $B_i$ ($\Delta E_i + \Delta B_i = 0$).
- **Per-Tick Residual Check:** Every tick computes
  $$\text{Residual}(t) = \bigl(E_{\text{total}}(t) - E_{\text{total}}(t-1)\bigr) - \bigl(\Delta E_{\text{inputs}} - \Delta E_{\text{losses}}\bigr)$$
  directly from state transitions (plant regeneration, scarcity/sandbox deltas, carrion decay, feeding conversion loss, combat cost, predation unrecovered loss, metabolic expenditure, non-predation death loss, and reproduction dissipation).

---

## 3. Evolutionary Mechanics

- **No Target Fitness Function:** EvoWorld never computes or optimizes toward a predefined ideal genome. Survival and reproductive output emerge strictly from metabolic balance, foraging, predator avoidance/hunting, and reproduction preconditions.
- **Reproduction Preconditions:** An organism may reproduce only when alive, `age >= maturity_age`, `reproduction_cooldown == 0`, `energy >= E_max * reproduction_threshold`, `population < max_population`, and (in `sexual` mode) a compatible mate within sensory range also meets all preconditions.
- **Inheritance & Mutation:** Offspring inherit parental traits (with uniform/blend crossover in sexual/hybrid mode) followed by Gaussian perturbation per gene with probability `mutation_rate` and step scale `mutation_strength * span`, strictly clamped to `GENE_BOUNDS`.

---

## 4. Neuroevolution Architecture (V3, `brain_mode = "neural"`)

When neural mode is enabled, each organism evaluates a NumPy feedforward MLP or Elman recurrent neural network every tick using strictly local sensory inputs:

- **18 Standard / 24 Extended Local Inputs:** energy, health, age; food direction & proximity; threat direction & proximity; prey direction & proximity; mate direction; hazard probe flag; thermal stress; diet preference; previous movement intensity; plus optional extended directional hazard feelers, food memory vector, crowding, and reproduction readiness.
- **Hidden Layer, Recurrence & Persistent Memory:** `hidden_size` $\in [4, 64]$ with $\tanh$ activation; optional Elman recurrent matrix $W_{\text{rec}} \in \mathbb{R}^{H \times H}$ weighted by heritable `memory_retention`, optional explicit persistent memory state $\mathbf{m}_t \in [-1, 1]^M$, and optional evolvable binary synapse masks (`neural_mask`).
- **6 Motor Outputs:** steering `(move_x, move_y)` in either Cartesian or body-relative `heading_turn` coordinates, plus `(move_intensity, attack, rest, reproduce)` via sigmoid $\sigma(z)$. No post-hoc scripted hazard steering overrides neural outputs.
- **Initialization Transparency:** Supports pure `random` Xavier initialization and explicitly documented `behavior_informed` priors seeded on initial hidden units 0..3.

---

## 5. Statistical Definitions, Selection Differentials & Limitations

- **Genetic & Neural Diversity:** Physical diversity measures normalized std across all 17 scalar traits (`GENE_BOUNDS`, including `memory_retention`, `social_affinity`, `foraging_persistence`), tracked separately from synaptic `neural_diversity` and realized action-state `behavioral_diversity`.
- **Selection Differentials ($S$) & Intensity ($i$):** Computed across mature/parental cohorts as parent-offspring-weighted mean minus cohort mean ($S = \bar{z}_w - \bar{z}$, $i = S / \sigma_z$), reported alongside inter-generational shifts ($\bar{z}_{G_{\text{late}}} - \bar{z}_{G_1}$) with explicit observational caveats.
- **Isolated Generation Benchmarking:** Milestone generation archives (`1, 3, 5, 10, 25, 50, 100...`) are evaluated solely in cloned sandbox mini-arenas and never influence natural selection in the primary ecosystem.
- **Trait Correlations & Clusters:** Pearson $r$ and greedy Euclidean genetic/behavioral clusters summarize observed variation and **do not establish causal proof or biological species boundaries**.

---

## 6. Standardized Benchmark Definitions & Sampling Methodology (V3.1.2)

### 6.1 Archive Sampling & Provenance
- **Representative Cohort (`sample_category="representative"`):** Diversity-biased, role-stratified replacement sampling (`diversity_biased_stratified_reservoir` / `diversity_biased_stratified_initial`) driven by a stateless deterministic RNG seeded per `(seed, gen, org_id, seen_candidates)` so archive sampling never mutates primary evolutionary RNG streams. Note: because replacement prioritizes unrepresented ecological roles and lineages before random replacement, it is explicitly documented as diversity-biased stratified sampling rather than equal-probability uniform reservoir sampling.
- **Separate Elite Cohort (`sample_category="elite"`):** Mature individuals achieving highest observed offspring counts (`reproductive_elite`) are archived strictly separately and never mixed into representative cohort means.
- **Sampling State Persistence:** `archive_sampling_state` (`seen_by_gen`, `archived_by_gen`, `elite_by_gen`, `sampling_state_known`, `archive_rng_state`) is persisted verbatim and verified inside `compute_canonical_state_hash()`. Older saves migrated without this block explicitly mark `sampling_state_known = false`.

### 6.2 Arena Replicates, Topologies & Metric Formulas
Every evaluated genome runs using its **own saved neural topology (`brain_config`)** across independent environmental replicate seeds (`replicates=2` by default). Placing $n_s = 3$ symmetric clones inside a single arena constitutes one trial unit (`clones_per_arena=3`), while sample uncertainty ($\text{SD}$, $\text{SE}$) is computed strictly across independent archived organisms ($N_{\text{indep}}$).

- **Food Discovery Efficiency (role-aware):**
  $$\text{FoodDisc} = \min\!\left(1,\;\frac{\text{acquisitions}}{\tau_{\text{role}}}\right)\!\left(1 - 0.5\frac{\bar{t}_{\text{first}}}{T}\right)$$
  where $\text{acquisitions}$ measures plants for herbivores/omnivores ($\tau = 4.5\,n_s$) or kills + carrion for carnivores ($\tau = 2.5\,n_s$).
- **Energy Efficiency:** $\min(2,\; E_{\text{gained}} / \max(1, E_{\text{spent}})) / 2$.
- **Predator Avoidance (starvation-neutralized):**
  $$\text{Evade} = 0.50 \cdot \frac{\bar{a}}{T} + 0.50 \cdot \frac{n_{\text{alive}}(T)}{n_s}$$
  Any non-predation death (including starvation or hazard death) receives zero completion credit on $\frac{n_{\text{alive}}(T)}{n_s}$, ensuring starvation cannot inflate predator avoidance.
- **Hunting Success:** Strictly role-specific: `null` (not applicable) for obligate herbivores; $\min(1,\; \text{kills} / (1.5\,n_s))$ for omnivores and carnivores.
- **Comparable Familiar vs. Unseen Environments & Generalization:**
  Both `familiar_environment_score` and `adaptation_unseen_score` evaluate survival + resource acquisition + end-of-trial persistence via the identical formula:
  $$O = 0.55 \cdot \frac{\bar{a}}{T} + 0.25 \cdot \min\!\left(1,\frac{\text{acquisitions}}{3\,n_s}\right) + 0.20 \cdot \frac{n_{\text{alive}}(T)}{n_s}$$
  yielding `generalization_index` $= \min(2,\; O_{\text{unseen}} / \max(0.05, O_{\text{familiar}}))$.
- **Exploratory Weighted Composite (`composite_exploratory_score`):** Explicitly weighted heuristic summary ($0.22\,\text{Food} + 0.16\,\text{Energy} + 0.20\,\text{Evade} + 0.14\,\text{Repro} + 0.10\,\text{Explore} + 0.18\,\text{Unseen}$); **not** an objective measure of biological fitness or intelligence.

### 6.3 Analytics & Censoring Disclaimers
- **Behavioral States:** `compute_behavioral_diversity()` tracks all 9 engine action states (`explore`, `seek_food`, `seek_memory`, `consume`, `escape`, `hunt`, `rest`, `reproduce`, `avoid_hazard`) plus `other` without silently folding active feeding or reproduction into exploration.
- **Censoring & Truncation:** Living organisms represent right-censored lifetimes/offspring, and retained `dead_records` may be truncated (`total_deaths > len(dead_records)`). Observed trait-outcome surfaces (`observational_trait_outcome_surface`) do not isolate causal selection effects.

---

## 7. Controlled Neuroevolution Ablation Protocol (V3.1.3 Stage B / Phase 5)

To evaluate architectural and sensory factors without confounding physical founders, `backend/scenarios/neuroevolution_study.py` holds ecology, carrying capacity, terrain, initial food distributions, and founder physical alleles fixed across paired seeds (`RandomStreams.from_seed(seed)`):

1. **Ablation Ladder (Groups A–F):**
   - **A (`A_random_feedforward`):** Random feedforward MLP, 18 standard sensors, `memory_size=0`, `connection_evolution=False`.
   - **B (`B_informed_feedforward`):** Same topology with documented weak `behavior_informed` sensorimotor priors.
   - **C (`C_informed_recurrent_no_mem`):** Elman hidden recurrence (`architecture="recurrent"`), `memory_size=0`.
   - **D (`D_informed_recurrent_mem`):** Group C plus 3 persistent internal memory channels (`memory_size=3`).
   - **E (`E_informed_recurrent_mem_conn`):** Group D plus evolvable binary synapse masks (`connection_evolution=True`, density `0.75`).
   - **F (`F_informed_recurrent_mem_conn_ext`):** Group E expanded with 24 extended sensory inputs (`sensory_mode="extended"`).
2. **Mechanistic Controls & Factorial Cells:**
   - `CTRL_rule_based_reference`: Canonical rule-based policy benchmark with identical founder physical genetics.
   - `CTRL_neural_mutation_disabled`: Group F architecture with `neural_mutation_rate=0`, `connection_mutation_rate=0` (isolates physical mutation + initial priors).
   - `CTRL_connection_mutation_disabled`: Group E with `connection_mutation_rate=0` (isolates weight evolution under fixed initial sparse mask).
   - `CTRL_frozen_brain_and_body`: All physical, neural, and connection mutation rates set to `0` (standing-variation selection only).
   - `CTRL_physical_mutation_disabled`: Group F with physical `mutation_rate=0` while neural/connection mutation remains active.
   - `FACT_random_recurrent_mem_ext` & `FACT_informed_feedforward_ext`: Factorial interaction contrasts testing `Init × Architecture+Sensing` and `Recurrence × Extended Sensing`.
3. **Statistical Unit & Epistemic Boundaries:**
   - **Unit of Replication:** Only the simulation seed ($N_{\text{seeds}}$) counts as an independent observation; extinct runs are always retained (`final_population = 0`). Standard deviations and 95% Student-$t$ CIs report `null` when $N_{\text{valid}} < 2$.
   - **Opponent Policy Invariance:** Arena evaluations enforce `policy_override = "canonical_rule_based"` (including zero differential neural metabolic drain on canonical opponents) so Groups A–F face identical deterministic arena opponents.
   - **No Online Learning:** Weights remain immutable after birth; persistent memory and Elman states track transient activation history within an organism's lifetime, whereas genuine evolutionary change occurs solely across inherited generations.
   - **Pilot, smoke and full study scope:** The [V3.1.3 pilot records](../examples/ablation_pilot_results/) contain 104 runs across eight seeds and remain exploratory (`pilot_exploratory_not_confirmatory`). The historical 12-run V3.1.4 smoke run checked pipeline execution and invariants. Its raw outputs are outside this source distribution. The full paired study has not been run, and sample size alone cannot establish confirmatory evidence.
   - **Recorded Pilot Findings (`examples/ablation_pilot_results/`, `n=8` paired seeds, `450` ticks, `pop=56`):** Behavior-informed initialization drove the largest survival/population contrast (`B`: $96.1 \pm 5.8$ vs `A`: $19.0 \pm 4.6$, paired $d_z = 9.92$; `FACT_random_recurrent_mem_ext`: $24.1$). Over `450` ticks ($\sim 4\text{--}5$ generations), sparse connectivity (`E`) increased final population ($106.9$) while lowering standardized arena composite ($0.743$ vs `D` $0.846$), recovered by extended 24-input sensing (`F` $0.802$, unseen $0.846$). Notably, `CTRL_frozen_brain_and_body` ($108.8$, $\Delta_{\text{early}\to\text{late}} = +0.144$) performed similarly to mutating `F` ($108.5$, $+0.135$) on population and early-vs-late delta; this indicates standing-variation sorting rather than de novo weight evolution dominated that exploratory horizon, not that mutating and frozen neural systems are equivalent.

---

## 8. V3.1.4 Scientific Integrity, Conservation & Numerical Verification

1. **Save Schema `3.2.0` & Honest Historical Flagging:** Current-version saves require full neural archive topology metadata (`initial_connection_density`, `neural_metabolic_cost`, `weight_init_std`), `archive_sampling_state` validated separately across `representative` vs. `elite` cohorts, and complete RNG stream state. Genuine V3.1.2/V3.1.3 `(3, 1)` saves migrate cleanly with explicit warnings and `historical_brain_config_incomplete = true` rather than inventing omitted metabolic parameters. Research campaigns enforce `CAMPAIGN_COMPATIBILITY_TAG = "evoworld_research_v2"` and `ABLATION_COMPATIBILITY_TAG = "evoworld_ablation_v1"`.
2. **Full-Precision Energy Residual:** `World.last_energy_ledger["energy_residual"]` is stored as an unrounded float64. The strict `extract_energy_residual()` helper checks the residual in validation paths that use it. Long-horizon metric logging currently records zero when the residual is missing. Historical 12,000-tick runs reported maximum absolute residuals of `6.281e-12` (rule-based) and `1.374e-11` (recurrent neural). Their raw outputs are outside this source distribution.
3. **Opponent Policy Override Inheritance:** Arena canonical rule-based opponents (`policy_override = "canonical_rule_based"`) propagate their override strictly to descendants and decline cross-policy mating inside isolated benchmark arenas, preventing third-generation opponent descendants from switching to the evaluated neural architecture.
4. **Corrected Interpretation of Preserved V3.1.3 Pilot (`examples/ablation_pilot_results/`):**
   - Legacy V3.1.3 pilot files are preserved unmodified with documented caveats: (i) `max_energy_residual` read `0.0` due to the Stage A2 `"residual"` vs `"energy_residual"` key mismatch; (ii) canonical opponent descendants in Trial 3 arenas did not inherit `policy_override` before V3.1.4 A5; and (iii) the exploratory sample (`n=8`, `450` ticks) cannot confirm equivalence between mutating (`F`) and frozen (`C-Frz`) evolution—only that standing variation dominated over `~4–5` generations.
   - `D vs E` is confounded across initial connectivity sparsity (`1.0` -> `0.75`), evolvable topology, and active neural upkeep cost; causal isolation of mask mutation requires the matched contrast `E_informed_recurrent_mem_conn` vs `CTRL_connection_mutation_disabled` (added alongside full provenance & canonical hashes in V3.1.4).

---

## 9. V3.1.5 Provenance Enforcement, Idempotent Persistence & Evidence Discipline

1. **Unkeyed Checksum vs. Authentication Distinction:** Checkpoint `envelope_sha256`, `state_sha256`, and `manifest_sha256` use unkeyed SHA-256 digests solely to detect accidental file corruption, partial writes, or inconsistent metadata, alongside explicit semantic bounds checks (`pop_count == tick + 1`, population caps, extinction consistency). They are not cryptographic authentication against malicious actors with write access to disk.
2. **Runtime Provenance Locking:** `RESEARCH_CODE_VERSION = "3.1.6"`, `compute_source_fingerprint()`, and host Python/NumPy/OS metadata are stored directly inside `manifest.json` at study/campaign creation and verified against runtime checkpoints before resuming work.
3. **Idempotent Migration Diagnostics:** Loading historical V1–V3.1.3 saves isolates migration notes in transient `engine.migration_warnings` without mutating `world.event_log`, ensuring repeated `import -> export -> import` cycles preserve exact canonical hashes.
4. **Evidence Classification Discipline:** Automated classification checks completion status, realized paired initialization parity, active evaluation benchmarks with non-missing late outcomes, sample size, and explicit `preregistered` status. Unregistered 20-seed comparisons remain classified as exploratory within EvoWorld's abstract bioenergetic model and never claim evolved general intelligence.
5. **Deterministic Repeatability vs. Cross-Version Optimization Equivalence:** Within a fixed code revision and runtime environment (`same_environment_deterministic`), physical trajectories, demographic events, neural activations, and sequential vs. multi-worker runs remain bit-identically deterministic (`Phase 6 benchmarks measured on V3.1.4 source revision`). Cross-revision numerical optimizations (such as `inputs.round(4).tolist()` clamping introduced in `V3.1.4`) shift downstream canonical hashes without altering EvoWorld's biological rules.

---

## 10. V3.1.6 Persisted Result Integrity & Per-Session Provenance

1. **Result & Manifest Tamper Detection (`result_sha256`, `manifest_sha256`) & Historical Compatibility:** `study_result.json` carries a `result_sha256` digest verified alongside `manifest_sha256`, metric bounds, `source_fingerprint`, `config_fingerprint`, and manifest-vs-raw-run parity across all result loading, listing, CSV/JSON export, and resume operations. Valid completed `V3.1.5` studies (protected by `manifest_sha256` + 64-hex `source_fingerprint`, verified against cell and `group_summaries` parity) support read-only viewing and export with original provenance preserved (`verified_historical_readonly`), while cross-version resume remains blocked. Pre-checksum legacy manifests lacking `manifest_sha256` are explicitly flagged `unverifiable_legacy` (`UnverifiableLegacyArtifactError`) rather than silently trusted or mislabeled as corrupted. Reconstructing missing results from `manifest.json` is permitted only after full manifest verification succeeds, while preserving original `provenance`. Unkeyed SHA-256 detects accidental corruption and schema/metric tampering; it is not cryptographic authentication.
2. **Immutable Creation Provenance & Numerical Runtime Enforcement:** Original campaign/study creation `provenance` is never overwritten during execution, checkpoint flush, resume, or result assembly. Every start/resume appends a runtime record (`execution_session_index` + host dependency metadata) to `sessions`. Resuming after a numerical dependency change (Python, NumPy, Pydantic, OS/architecture) raises `ResearchCheckpointError` by default; explicit opt-in (`allow_mixed_environment=True`) records the mismatches and marks `reproducibility_guarantee = "mixed_environment_not_bit_identical"`. Mixed-environment opt-in never overrides code/source-revision compatibility.

---

## 11. V3.1.6 Source-Revision Separation, Full Recomputation & Portability Verification

1. **Four-Axis Compatibility Classification (`RESEARCH_CODE_VERSION = "3.1.6"`):** Persisted research artifacts independently report `artifact_integrity`, `source_compatibility`, `runtime_compatibility` (`compatible`, `mixed_environment_requires_opt_in`, `historical_readonly`, `incompatible_source`, `unverifiable`), and `compatible_for_resume` (matching default backend resume behavior without implicit mixed-environment bypass). Documented historical revisions (`V3.1.5`, `V3.1.6-pre-rc1` `97ded039...`, `V3.1.6-rc1` `44ec1e0d...`, and audited `V3.1.6-rc2` `9cacd791...`) verify cleanly as `verified_historical_readonly`, unrecognized checksum-valid revisions receive `unknown_source_revision`, and cross-revision resume remains strictly blocked.
2. **Portable Discovery & Full Result Recomputation Verification:** Unified SQLite + filesystem discovery resolves relocated Windows/POSIX campaign records inside configured `campaigns_root`, merges filesystem-only campaigns, rejects traversal outside root, and validates completed ablation results via recursive finiteness, full `raw_runs`-vs-manifest cell parity, and complete recomputation of `group_summaries`, `paired_comparisons`, `factorial_interactions`, `paired_initialization_report` checks, and `evidence_level` (`SOURCE_FINGERPRINT = a4c1fc9a27e9059c30218c320b74bceac3989f13e25e9348dda09bba7720b6c4`).

---

## 12. V4.0-alpha.1 P0 Reproducibility, Persistence & Recovery Hardening

1. **Kernel parity and provenance (historical schema `4.1.0`):** The alpha.1 comparison reported matching `reference` and `csr_only` canonical hashes for five tested seeds. The batched `v4_fast` kernel can differ in floating-point rounding. The [kernel regression tests](../backend/tests/test_v4_p0_foundations.py) compare scalar and batched neural outputs using `1e-12` absolute and relative tolerances for the tested inputs. The historical schema stores `execution_config` and maps older `(3, 2)` saves to the reference configuration. Compare trajectories within a recorded runtime and execution configuration.
2. **Checkpoint Recovery and Statistical Validation:** Crash/corruption fallback cleanly recovers verified rolling/archival checkpoints from `LongHorizonCheckpointStore` while recording explicit `recovery_events` and rejecting foreign or spoofed backups. Paired inferential tests (`statistics.py`) enforce equal-length or seed-aligned pairs, label seeded bootstrap confidence intervals honestly as `"percentile"` (rather than BCa), and enforce `SeedPartitionPolicy` leakage checks before accepting `preregistered=True` confirmatory ablation studies.

---

## 13. V4.0-alpha.2 Numerical Integrity & P1-A Echo Field Coupling (`4.2.0`)

1. **Path-Free BLAS Provenance & Distinct Failure Taxonomy (`v4.0.0-alpha.2`):** Runtime numerical provenance captures normalized `(backend, version, active_num_threads)` (`blas_identity`) separately for parent vs worker execution while stripping machine-specific installation paths (`filepath`/`filename`), restores parent BLAS settings on exit (`scoped_blas_threads`), rejects complete corrupt JSONL tails in `metrics.jsonl`, and isolates `ForeignCheckpointError` / `IncompatibleCheckpointError` from recoverable accidental corruption (`CheckpointCorruptionError`).
2. **Echo Field Mathematical Formulation (`EchoFieldConfig`, Schema `4.2.0`):** When disabled (`enabled=False`, default), zero array mutations or extra RNG draws occur. When enabled:
   - **Mortality Deposition:** Each organism dying at tile `(r, c)` adds `deposit_weight * body_size` clipped to `[0, max_intensity]`.
   - **Conservative Diffusion & Decay:** Zero-flux edge-flux diffusion (`k = min(0.2, diffusion_rate * dt)`) strictly preserves the pre-decay spatial sum across boundaries, followed by multiplicative decay `max(0, 1 - decay_rate * dt)` and `1e-12` underflow zeroing.
   - **Mass-Conserving Resource Feedback:** `_spawn_single_plant()` weights valid land tile selection probability by `max(0, fertility) * (1 + regeneration_bias * min(1, echo / ref_scale))` while keeping total plant regeneration rate and energy per food item invariant (`max |energy_residual| = 6.359e-12` across 16 historical exploratory pilot runs). The raw outputs are outside this source distribution.

---

## 14. P1-B The Dying Star: Long-Timescale Stellar Regimes (`4.3.0`)

1. **Deterministic Era Schedule (`StellarCycleController`):** Cycles through configured `era_order` (`awakening -> eclipse -> collapse -> rebirth` by default) with isolated `PCG64(schedule_seed)` duration variation (`round(duration * (1 + U[-v, v]))`), optional non-repeating terminal plateau (`repeat_sequence=False`), and smooth cubic Hermite transition ramps (`3u^2 - 2u^3`) over `transition_fraction` of each regime.
2. **Anti-Double-Counting Environmental Composition:** `effective_illumination = base_daylight * stellar_irradiance` is strictly informational/visual; primary plant regeneration multiplies diurnal `light_mod(base_daylight)` cleanly by `stellar_productivity` ONCE (never also by `stellar_irradiance`), and `stellar_temp_offset` sums additively once into `ambient_temperature`.
3. **Historical exploratory 2×2 pilot:** In 16 runs (four conditions × four seeds × 1,400 ticks), the project reported that plant regeneration respected the configured caps and the maximum absolute Stage 8 residual was `7.319e-12`. The raw outputs are outside this source distribution.

---

## 15. Opt-In Heritable Morphology (`Living Forms`, Schema `4.4.0+`)

Implemented in `backend/engine/morphology.py`:
- **Heritable Genotype (`MorphologyGenotype`):** Three bounded investments $m_{\text{oc}}, m_{\text{ch}}, m_{\text{th}} \in [0.0, 1.0]$ backed by isolated `RandomStreams.morphology` (`domain 808`, zero perturbation when `morphology.enabled=False`).
- **Convex Organ Upkeep (Non-Discounted):** $C_{\text{organ}}(m, \kappa) = \kappa(0.55\,m + 0.45\,m^{1.45})$ across Ocular Crest ($\kappa=0.055$), Chitin Shell ($\kappa=0.065$), and Thermal Mantle ($\kappa=0.055$).
- **Functional Trade-Offs:** Low-light Ocular sensing amplification (zero gain in bright daylight $I_{\text{eff}} \ge 0.88$), multiplicative Chitin damage mitigation (capped $< 0.70$, never invulnerable) traded against speed penalty and kinetic cost multiplier, and Thermal Mantle tolerance extension ($+9.0 \cdot m_{\text{th}}^{0.85}\,^\circ\text{C}$) evaluated with reference and optimized kernels. The historical 18-run pilot reported a maximum absolute residual of `8.910e-12`. Its raw outputs are outside this source distribution.

---

## 16. Opt-In Evolutionary Communication (`First Language`, Schema `4.5.0+`)

Implemented in `backend/engine/communication.py`:
- **Intentional Local Signaling (`CommunicationField`):** Strictly separated from passive `EchoField` traces; bounded local `SignalPulse` emission via `comm_ext_v1` neural topology (`+3` inputs `[signal_intensity, signal_dir_x, signal_dir_y]`, `+1` output `[signal_emit]`), `RandomStreams.communication` (`domain 1010`), and heritable `CommunicationGenotype` (`emission_gain`, `receiver_gain`, `range_investment` $\in [0, 1]$).
- **Zero Predefined Meaning & Real Energy Costs:** Pulses attenuate by $(1 - d/R)^{\alpha} \cdot (\tau_{\text{rem}}/\tau_{\text{dur}})$ with strict `emitter_id != org.id` self-exclusion; Stage 3b charges `emission_energy_cost` cleanly (suppressing unaffordable pulses without negative energy) and Stage 6 charges `sensory_maintenance_cost` when `reception_enabled=True`. The earlier 12-run P2-A pilot reported a maximum absolute residual of `9.123e-12`. Its raw outputs are outside this source distribution.

---

## 17. P3.1: Beyond the Awakening (`4.0.0-rc.2`, CSR Scalar Parity & Matched-Core-Weight Communication Protocol)

1. **Tested `reference` and `csr_only` parity (`spatial_csr.py`, `world.py`):**
   - `CSRGrid2D` buckets and queries cells in column-major order (`cx * rows + cy`, `cx` outer / `cy` inner), matching `SpatialHash` cell traversal bit-for-bit across full rebuilds and incremental `remove_many`/`insert` mutations.
   - Any configuration selecting `neural_kernel = "python_ref"` (`ComputeConfig.reference()` and `ComputeConfig.csr_only()`) routes Stage 1 sensory perception through scalar `capture_perceptions()`, eliminating SIMD `libmvec` (`np.arctan2`/`np.cos`/`np.sin`) versus scalar C `libm` (`math.atan2`/`math.cos`/`math.sin`) 1-ULP (`~1e-16`) hazard-vector drift while preserving vectorized BLAS/SIMD throughput in `ComputeConfig.v4_fast()`.
2. **Matched-Core-Weight Communication Protocol (`backend/scenarios/matched_communication.py`):**
   - Eliminates the topology-size initialization covariate by cloning a canonical silent founder cohort (`M0_matched_silent_core`, `core_v1`) into `M1_matched_emit_cost_only` (emission cost active, reception disabled) and `M2_matched_full_signaling` (emission + reception active), expanding `core_v1` weights deterministically via `migrate_neural_weights_to_comm_v1` and sampling only the 3 incoming signal columns, 1 outgoing `signal_emit` row, and `CommunicationGenotype` from a shared isolated `SeedSequence([seed, 77101])` (`all_tick0_parity_passed = True`, `max |energy_residual| = 8.555e-12` across 12 exploratory 1,000-tick runs).
   - **Scientific scope:** Comparing `M2` (reception enabled) against `M1` (reception disabled) captures the **combined consequences of available signal information and reception-related metabolic costs (`sensory_maintenance_cost`)**, not the isolated informational benefit of communication. See [`examples/matched_communication_pilot/README.md`](../examples/matched_communication_pilot/README.md).
