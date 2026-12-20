import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { NeuralVisualizer } from "./components/NeuralVisualizer";
import { OrganismInspector } from "./components/OrganismInspector";
import type { OrganismDetails } from "./types/evoworld";

const mockFrame = {
  tick: 12,
  running: false,
  speed_multiplier: 1,
  tick_ms: 2.4,
  sandbox_modified: false,
  last_error: null,
  world_width: 1600,
  world_height: 1000,
  brain_mode: "rule_based",
  reproduction_mode: "asexual",
  disease_enabled: false,
  environment: {
    ambient_temperature: 20.5,
    daylight: 0.85,
    season_phase: 0.25,
    food_multiplier: 1.0,
    crowding_factor: 1.0,
  },
  metrics: {
    tick: 10,
    population: 120,
    herbivores: 90,
    omnivores: 18,
    carnivores: 12,
    genetic_diversity: 0.34,
    neural_diversity: 0.0,
    current_max_generation: 2,
    historical_max_generation: 2,
    max_generation: 2,
    avg_speed: 3.1,
    avg_body_size: 6.4,
    completed_lifespan_samples: 0,
    avg_completed_lifespan: null,
  },
  energy_ledger: {
    organism_stored_energy: 9500,
    organism_biomass_energy: 8200,
    world_food_energy: 6400,
    feeding_gained: 120,
    predation_gained: 0,
    metabolic_spent: 45,
    reproduction_dissipated: 6,
    carrion_dropped: 0,
  },
  death_causes: { starvation: 2, predation: 1, disease: 0, old_age: 0, hazard: 0 },
  events: [{ tick: 10, kind: "environment", message: "Test event logged" }],
  organisms: [
    {
      id: 1,
      x: 200,
      y: 200,
      vx: 1,
      vy: 0,
      r: 6,
      role: "herbivore",
      strain: "herbivore",
      e: 95,
      me: 160,
      h: 110,
      mh: 110,
      age: 12,
      gen: 1,
      lin: 1,
      st: "seek_food",
      inf: false,
      vr: 90,
      spd: 3.2,
      shp: "oval_grazer",
      elg: 1.1,
      cr: 0.4,
      jaw: 0.2,
      fin: 0.35,
      arm: 0.06,
      hue: 150,
      trl: [[198, 200], [200, 200]],
    },
  ],
  foods: [{ id: 1, x: 220, y: 200, k: 0, e: 30 }],
};

describe("EvoWorld V2 UI", () => {
  beforeEach(() => {
    window.localStorage.setItem("evoworld_rc1_welcome_dismissed", "1");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/api/simulation/state") || url.includes("/api/simulation/step") || url.includes("/api/simulation/reset")) {
          return new Response(JSON.stringify(mockFrame), { status: 200 });
        }
        if (url.includes("/api/simulation/config")) {
          return new Response(
            JSON.stringify({
              seed: 42,
              fixed_dt: 1.0,
              world: { width: 1600, height: 1000, initial_population: 90, initial_omnivores: 18, initial_predators: 12, max_population: 800, carrying_capacity_soft: 500, food_regeneration_rate: 2.4 },
              evolution: { reproduction_mode: "asexual", mutation_rate: 0.18, mutation_strength: 0.12 },
              environment: { base_temperature: 20, temperature_drift_per_1000_ticks: 0, day_night_cycle_enabled: true },
              disease: { enabled: false },
              behavior: { brain_mode: "rule_based", enable_grouping: false, enable_territoriality: false, enable_food_memory: true },
              neural: { input_size: 18, hidden_size: 12, output_size: 6 },
              analytics: { sample_interval_ticks: 10, max_history_points: 1200, max_dead_records: 3000, species_cluster_threshold: 0.42, trail_length: 16 },
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/sandbox/intervene")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              message: "[Sandbox] Introduced 6 predators",
              frame: { ...mockFrame, sandbox_modified: true },
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/analytics/timeseries")) {
          return new Response(JSON.stringify({ tick: 12, death_causes: mockFrame.death_causes, history: [mockFrame.metrics] }), { status: 200 });
        }
        if (url.includes("/api/analytics/traits")) {
          return new Response(JSON.stringify({ distributions: { population: 1, traits: {} }, generations: [] }), { status: 200 });
        }
        if (url.includes("/api/analytics/correlations")) {
          return new Response(JSON.stringify({ sample_size: 0, completed_lifespan_sample_size: 0, disclaimer: "Correlation is not causation.", correlations: [], scatter_samples: [] }), { status: 200 });
        }
        if (url.includes("/api/analytics/survival")) {
          return new Response(JSON.stringify({ total_observed: 1, uncensored_deaths: 0, censored_living: 1, median_survival_age: null, curve: [] }), { status: 200 });
        }
        if (url.includes("/api/analytics/lineages_timeseries")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.includes("/api/analytics/clusters")) {
          return new Response(JSON.stringify({ note: "Not biological species.", cluster_count: 0, clusters: [] }), { status: 200 });
        }
        if (url.includes("/api/scenarios")) {
          return new Response(JSON.stringify([{ id: "stable_selection", name: "1. Stable", description: "Desc", hypothesis: "Hyp", recommended_ticks: 1000, custom_founders_mode: null, config: { evolution: { mutation_rate: 0.18 }, behavior: { brain_mode: "rule_based" } } }]), { status: 200 });
        }
        if (url.includes("/api/experiments/ablation/specs")) {
          return new Response(
            JSON.stringify({
              groups: {
                A_random_feedforward: { group_id: "A_random_feedforward", short_label: "A", name: "A. Random Feedforward", category: "core", description: "Random MLP", hypothesis: "Baseline" },
                CTRL_frozen_brain_and_body: { group_id: "CTRL_frozen_brain_and_body", short_label: "C-Frz", name: "Control: Frozen", category: "control", description: "Frozen control", hypothesis: "Null" },
              },
              profiles: {
                smoke: { profile: "smoke", label: "Smoke", seeds: [42, 101], max_ticks: 120, population_size: 36, eval_seeds: [9101, 9202], eval_max_ticks: 50, group_ids: ["A_random_feedforward", "CTRL_frozen_brain_and_body"], evidence_level: "smoke_sanity_check_only", interpretation_warning: "Smoke check only." },
                pilot: { profile: "pilot", label: "Pilot", seeds: [42, 101, 202, 303, 404, 505, 606, 707], max_ticks: 450, population_size: 56, eval_seeds: [9101, 9202], eval_max_ticks: 85, group_ids: ["A_random_feedforward", "CTRL_frozen_brain_and_body"], evidence_level: "pilot_exploratory_not_confirmatory", interpretation_warning: "Pilot only." },
                full: { profile: "full", label: "Full", seeds: Array.from({ length: 20 }, (_, i) => 42 + i * 100), max_ticks: 1000, population_size: 80, eval_seeds: [9101, 9202, 9303], eval_max_ticks: 110, group_ids: ["A_random_feedforward", "CTRL_frozen_brain_and_body"], evidence_level: "full_multi_seed_research_study", interpretation_warning: "Full study." },
              },
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/experiments/history")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.includes("/api/benchmarks/archive")) {
          return new Response(
            JSON.stringify({
              archive_count: 1,
              archived_generations: [1],
              records: [{ archive_id: "G1_ID1_T0", generation: 1, archived_tick: 0, org_id: 1, lineage_id: 1, role: "herbivore", age_at_archive: 0, offspring_at_archive: 0, brain_config: {} }],
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/replay/timeline")) {
          return new Response(
            JSON.stringify({
              checkpoint_interval: 100,
              checkpoint_count: 1,
              checkpoints: [{ tick: 0, population: 1, max_generation_seen: 1, genetic_diversity: 0.3, neural_diversity: 0.0, total_births: 0, total_deaths: 0, active_lineages: 1, compressed_kb: 4.2 }],
              bookmarks: [],
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/history/lost-ages")) {
          const parsedUrl = new URL(url, "http://localhost");
          const kind = parsedUrl.searchParams.get("kind") ?? "all";
          const allEvents = [
            {
              event_id: 1,
              tick: 0,
              kind: "stellar_era",
              severity: "normal",
              title: "Stellar Dawn: The Awakening",
              detail: "Initial stellar regime awakening.",
              stellar_era: "awakening",
              data: { era: "awakening", irradiance: 1.18 },
              replay_available: true,
              exact_checkpoint: true,
              nearest_checkpoint_tick: 0,
            },
            {
              event_id: 2,
              tick: 42,
              kind: "lineage_extinction",
              severity: "extinction",
              title: "Lineage #7 Extinguished (herbivore)",
              detail: "Lineage #7 ended at T=42 during Collapse.",
              stellar_era: "collapse",
              data: { lineage_id: 7, scope: "lineage_extinction" },
              replay_available: true,
              exact_checkpoint: false,
              nearest_checkpoint_tick: 40,
            },
          ];
          const filteredEvents =
            kind === "all" ? allEvents : allEvents.filter((e) => e.kind === kind);
          return new Response(
            JSON.stringify({
              tick: 60,
              world_id: "w-lost-ages-test",
              migrated_empty: false,
              total_events_recorded: 2,
              total_extinct_lineages: 2,
              active_lineages_count: 5,
              role_counts: { herbivore: 28, omnivore: 6, carnivore: 4 },
              peak_population_seen: 48,
              peak_population_tick: 24,
              species_vs_lineage_note:
                "EvoWorld distinguishes individual ancestral lineage extinctions (lineage_extinction) from functional trophic role extirpation (role_extinction) and total ecosystem collapse (global_extinction).",
              timeline: {
                active_branch_id: "main",
                parent_branch_id: null,
                fork_tick: null,
                earliest_tick: 0,
                latest_tick: 60,
                reconstructable_intervals: [[0, 60]],
                gaps: [],
                checkpoints: [{ tick: 0 }, { tick: 40 }],
                branches: [{ branch_id: "main", parent_branch_id: null, fork_tick: null, active: true }],
              },
              events: filteredEvents,
              extinct_lineages: [
                {
                  lineage_id: 7,
                  parent_lineage_id: 1,
                  founder_role: "herbivore",
                  strain_id: "default",
                  first_observed_tick: 4,
                  last_observed_tick: 42,
                  peak_population: 6,
                  peak_population_tick: 19,
                  total_members: 11,
                  total_generations: 4,
                  total_offspring: 10,
                  cause_of_last_death: "starvation",
                  stellar_era_at_extinction: "collapse",
                  extinction_category: "lineage_extinction",
                  last_organism_id: 77,
                  specimen_retained: true,
                  last_organism: {
                    id: 77,
                    generation: 4,
                    age: 38,
                    role: "herbivore",
                    strain_id: "default",
                    cause_of_death: "starvation",
                    death_tick: 42,
                    offspring_count: 2,
                    render: mockFrame.organisms[0],
                    genetics: { movement_speed: 3.1, body_size: 6.4 },
                    morphology: { ocular_crest: 0.41, chitin_shell: 0.27, thermal_mantle: 0.58 },
                    communication: { emission_gain: 0.62, receiver_gain: 0.71, range_investment: 0.44 },
                    comm_stats: { signals_emitted_count: 5, signals_received_count: 9, comm_energy_spent_total: 0.6 },
                  },
                  replay_available: true,
                  exact_checkpoint: false,
                  nearest_checkpoint_tick: 40,
                },
                {
                  lineage_id: 12,
                  parent_lineage_id: null,
                  founder_role: "carnivore",
                  strain_id: "default",
                  first_observed_tick: 0,
                  last_observed_tick: 55,
                  peak_population: 2,
                  peak_population_tick: 12,
                  total_members: 2,
                  total_generations: 2,
                  total_offspring: 1,
                  cause_of_last_death: "old_age",
                  stellar_era_at_extinction: "rebirth",
                  extinction_category: "lineage_extinction",
                  last_organism_id: null,
                  specimen_retained: false,
                  last_organism: null,
                  replay_available: false,
                  exact_checkpoint: false,
                  nearest_checkpoint_tick: null,
                },
              ],
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/replay/inspect")) {
          return new Response(
            JSON.stringify({
              source_checkpoint_tick: 40,
              target_tick: 42,
              frame: { ...mockFrame, tick: 42 },
              lineages: [],
              organisms_detail: {},
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/replay/restore")) {
          return new Response(
            JSON.stringify({ ...mockFrame, tick: 40 }),
            { status: 200 }
          );
        }
        if (url.includes("/api/analytics/scientific")) {
          return new Response(
            JSON.stringify({
              neural_complexity: { enabled: false },
              behavioral_diversity: { action_state_entropy: 0.5, motor_output_diversity: 0.0 },
              behavioral_clusters: { cluster_count: 1, clusters: [] },
              selection_pressure: { selection_differentials: [], disclaimer: "Observational covariance." },
              fitness_landscape: { cells: [], note: "Empirical surface." },
            }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify({}), { status: 200 });
      })
    );
  });

  it("renders V2 telemetry, sandbox toggle, and tabs", async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/EVOWORLD/i)).toBeInTheDocument();
      expect(screen.getByText("12")).toBeInTheDocument();
    });
    expect(screen.getByText("Sandbox")).toBeInTheDocument();
    expect(screen.getByText("Trails")).toBeInTheDocument();
    expect(screen.getByLabelText("Heatmap Overlay")).toBeInTheDocument();
  });

  it("switches tabs, toggles sandbox interventions, and steps simulation", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByText("+1 Tick")).toBeInTheDocument());

    fireEvent.click(screen.getByText("+1 Tick"));
    await waitFor(() => {
      expect(fetch).toHaveBeenCalledWith("/api/simulation/step", expect.anything());
    });

    fireEvent.click(screen.getByText("Sandbox"));
    await waitFor(() => expect(screen.getByText("+6 Predators")).toBeInTheDocument());
    fireEvent.click(screen.getByText("+6 Predators"));
    await waitFor(() => {
      expect(fetch).toHaveBeenCalledWith("/api/sandbox/intervene", expect.anything());
    });

    fireEvent.click(screen.getByText("Experiment Lab"));
    await waitFor(() => {
      expect(screen.getByText("Parameter Sensitivity Sweep")).toBeInTheDocument();
      expect(screen.getByText(/Controlled Neuroevolution Ablation Study/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Pilot \(8\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Full \(20\)/i)).toBeInTheDocument();

    fireEvent.click(screen.getByText("Genetics Lab"));
    await waitFor(() => {
      expect(screen.getByText("Kaplan-Meier Survival Analysis")).toBeInTheDocument();
      expect(screen.getByText(/Correlation is not causation/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText("Neuro & Replay"));
    await waitFor(() => {
      expect(screen.getByText(/Standardized Behavioral Arena Evaluation/i)).toBeInTheDocument();
    });
  });

  it("drops stale out-of-order WebSocket ticks and recovers gracefully", async () => {
    const sockets: { onopen?: () => void; onmessage?: (ev: { data: string }) => void; close: () => void }[] = [];
    vi.stubGlobal(
      "WebSocket",
      class MockWS {
        onopen?: () => void;
        onmessage?: (ev: { data: string }) => void;
        onclose?: () => void;
        onerror?: () => void;
        constructor() {
          sockets.push(this);
        }
        close() {}
      }
    );

    render(<App />);
    await waitFor(() => expect(screen.getByText("12")).toBeInTheDocument());

    act(() => {
      sockets[0]?.onopen?.();
      // Stale older tick (4 < 12) must be ignored
      sockets[0]?.onmessage?.({ data: JSON.stringify({ ...mockFrame, tick: 4 }) });
    });
    expect(screen.getByText("12")).toBeInTheDocument();

    act(() => {
      // Newer tick (19 >= 12) updates UI cleanly
      sockets[0]?.onmessage?.({ data: JSON.stringify({ ...mockFrame, tick: 19 }) });
    });
    await waitFor(() => expect(screen.getByText("19")).toBeInTheDocument());
  });

  it("renders NeuralVisualizer safely on NaN values, single hidden nodes, recurrence, and rule-based mode", () => {
    const { rerender, container } = render(
      <NeuralVisualizer inputs={[]} hidden={[]} outputs={[]} brainMode="rule_based" />
    );
    expect(screen.getByText(/Rule-based behavioral controller active/i)).toBeInTheDocument();

    rerender(
      <NeuralVisualizer
        inputs={[0.5, Number.NaN]}
        hidden={[Number.NaN]}
        outputs={[0.85]}
        internalMemory={[0.25, Number.NaN]}
        brainMode="neural"
        complexity={{
          total_params: 20,
          active_connections: 14,
          connection_density: 0.7,
          mean_abs_weight: 0.35,
          recurrent: true,
          memory_size: 2,
        }}
      />
    );
    expect(screen.getByText(/Recurrent RNN/i)).toBeInTheDocument();
    expect(container.textContent).not.toContain("NaN");
  });

  it("validates replay bounds and requires two-click confirmation for checkpoint restore", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByText("Neuro & Replay")).toBeInTheDocument());
    fireEvent.click(screen.getByText("Neuro & Replay"));
    await waitFor(() => expect(screen.getByText("Evolution Replay")).toBeInTheDocument());
    fireEvent.click(screen.getByText("Evolution Replay"));

    const tickInput = await screen.findByLabelText(/Historical Tick/i);
    fireEvent.change(tickInput, { target: { value: "999" } });
    fireEvent.click(screen.getByText("Reconstruct Tick"));
    await waitFor(() => {
      expect(screen.getByText(/outside recorded historical replay intervals/i)).toBeInTheDocument();
    });
    expect(fetch).not.toHaveBeenCalledWith("/api/replay/inspect", expect.anything());

    fireEvent.click(screen.getByText("Restore/Branch"));
    expect(screen.getByText("Confirm Restore?")).toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalledWith("/api/replay/restore", expect.anything());

    fireEvent.click(screen.getByText("Confirm Restore?"));
    await waitFor(() => {
      expect(fetch).toHaveBeenCalledWith("/api/replay/restore", expect.anything());
    });
  });

  it("handles Settings reset-required errors and persisted ablation studies with per-study exports & resilient polling", async () => {
    let jobPollCount = 0;
    const baseFetch = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes("/api/simulation/config") && init?.method === "PUT") {
        return new Response(
          JSON.stringify({
            detail: {
              message: "Brain mode switch requires reset.",
              reset_required_fields: ["behavior.brain_mode"],
            },
          }),
          { status: 409 }
        );
      }
      if (url.includes("/api/simulation/reset")) {
        return new Response(JSON.stringify({ ...mockFrame, tick: 0 }), { status: 200 });
      }
      if (url.includes("/api/experiments/ablation/studies/study_done_2/result")) {
        return new Response(
          JSON.stringify({
            study_id: "study_done_2",
            status: "completed",
            evidence_level: "pilot_exploratory_not_confirmatory",
            interpretation_warning: "Exploratory dataset.",
            paired_initialization_verified: true,
            completed_runs: 4,
            scheduled_runs: 4,
            wall_seconds: 1.5,
            group_order: ["A_random_feedforward"],
            group_summaries: {
              A_random_feedforward: {
                short_label: "A",
                name: "A. Random",
                n_completed: 2,
                n_scheduled: 2,
                n_extinct: 0,
                final_population: { mean: 30, median: 30, ci95: 2 },
                historical_max_generation: { mean: 2.0 },
                behavioral_entropy: { mean: 0.25 },
                early_composite_score: { mean: 0.5 },
                late_composite_score: { mean: 0.6 },
                composite_improvement_delta: { mean: 0.1 },
                late_unseen_score: { mean: 0.65 },
              },
            },
            paired_comparisons: [],
          }),
          { status: 200 }
        );
      }
      if (url.includes("/api/experiments/ablation/studies/study_cancelled_1/resume")) {
        return new Response(JSON.stringify({ job_id: "job_resumed_9", study_id: "study_cancelled_1", status: "running" }), { status: 200 });
      }
      if (url.includes("/api/experiments/ablation/studies")) {
        return new Response(
          JSON.stringify([
            {
              study_id: "study_cancelled_1",
              profile: "pilot",
              label: "Interrupted Pilot",
              status: "cancelled",
              completed_cells: 2,
              total_cells: 4,
              max_ticks: 450,
              updated_at: 100,
              manifest_path: "x",
            },
            {
              study_id: "study_done_2",
              profile: "pilot",
              label: "Completed Pilot",
              status: "completed",
              completed_cells: 4,
              total_cells: 4,
              max_ticks: 450,
              evidence_level: "pilot_exploratory_not_confirmatory",
              updated_at: 99,
              manifest_path: "y",
            },
          ]),
          { status: 200 }
        );
      }
      if (url.includes("/api/experiments/jobs/job_resumed_9")) {
        jobPollCount += 1;
        if (jobPollCount === 1) {
          return new Response(JSON.stringify({ detail: "Temporary blip" }), { status: 503 });
        }
        return new Response(
          JSON.stringify({
            job_id: "job_resumed_9",
            kind: "ablation",
            label: "Resume: Interrupted Pilot",
            status: "running",
            completed: 3,
            total: 4,
            progress: 0.75,
            error: null,
            result: null,
          }),
          { status: 200 }
        );
      }
      if (url.includes("/api/experiments/jobs")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.includes("/api/simulation/state")) return new Response(JSON.stringify(mockFrame), { status: 200 });
      if (url.includes("/api/simulation/config")) {
        return new Response(
          JSON.stringify({
            seed: 42,
            fixed_dt: 1.0,
            world: { width: 1600, height: 1000, initial_population: 90, initial_omnivores: 18, initial_predators: 12, max_population: 800, carrying_capacity_soft: 500, food_regeneration_rate: 2.4 },
            evolution: { reproduction_mode: "asexual", mutation_rate: 0.18, mutation_strength: 0.12 },
            environment: { base_temperature: 20, temperature_drift_per_1000_ticks: 0, day_night_cycle_enabled: true },
            disease: { enabled: false },
            behavior: { brain_mode: "rule_based", enable_grouping: false, enable_territoriality: false, enable_food_memory: true },
            neural: { input_size: 18, hidden_size: 12, output_size: 6 },
            analytics: { sample_interval_ticks: 10, max_history_points: 1200, max_dead_records: 3000, species_cluster_threshold: 0.42, trail_length: 16 },
          }),
          { status: 200 }
        );
      }
      if (url.includes("/api/scenarios")) {
        return new Response(JSON.stringify([{ id: "stable_selection", name: "1. Stable", description: "Desc", hypothesis: "Hyp", recommended_ticks: 1000, custom_founders_mode: null, config: { evolution: { mutation_rate: 0.18 }, behavior: { brain_mode: "rule_based" } } }]), { status: 200 });
      }
      if (url.includes("/api/experiments/ablation/specs")) {
        return new Response(
          JSON.stringify({
            groups: {
              A_random_feedforward: { group_id: "A_random_feedforward", short_label: "A", name: "A. Random", category: "core", description: "Random", hypothesis: "Baseline" },
            },
            profiles: {
              smoke: { profile: "smoke", label: "Smoke", seeds: [42, 101], max_ticks: 120, population_size: 36, eval_seeds: [9101], eval_max_ticks: 50, group_ids: ["A_random_feedforward"], evidence_level: "smoke", interpretation_warning: "Smoke" },
              pilot: { profile: "pilot", label: "Pilot", seeds: [42, 101], max_ticks: 450, population_size: 56, eval_seeds: [9101], eval_max_ticks: 85, group_ids: ["A_random_feedforward"], evidence_level: "pilot", interpretation_warning: "Pilot" },
              full: { profile: "full", label: "Full", seeds: [42, 101], max_ticks: 1000, population_size: 80, eval_seeds: [9101], eval_max_ticks: 110, group_ids: ["A_random_feedforward"], evidence_level: "full", interpretation_warning: "Full" },
            },
          }),
          { status: 200 }
        );
      }
      if (url.includes("/api/experiments/history") || url.includes("/api/research/campaigns")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });
    vi.stubGlobal("fetch", baseFetch);

    render(<App />);
    await waitFor(() => expect(screen.getByText("Settings")).toBeInTheDocument());

    fireEvent.click(screen.getByText("Settings"));
    fireEvent.click(await screen.findByText("Apply Live Parameters"));
    await waitFor(() => {
      expect(screen.getByText("Restart World With Changes")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByText("Restart World With Changes"));
    await waitFor(() => {
      expect(baseFetch).toHaveBeenCalledWith("/api/simulation/reset", expect.anything());
    });

    fireEvent.click(screen.getByText("Experiment Lab"));
    await waitFor(() => {
      expect(screen.getByText("Interrupted Pilot")).toBeInTheDocument();
      expect(screen.getByText("Completed Pilot")).toBeInTheDocument();
    });

    fireEvent.click(screen.getAllByText("Load")[1]);
    await waitFor(() => {
      expect(screen.getByText(/Evidence: pilot_exploratory_not_confirmatory/i)).toBeInTheDocument();
    });
    const rawCsvLink = screen.getByText("Raw Seed CSV").closest("a");
    expect(rawCsvLink).toHaveAttribute("href", "/api/experiments/ablation/studies/study_done_2/csv?kind=raw");

    fireEvent.click(screen.getByText("Resume"));
    await waitFor(() => {
      expect(baseFetch).toHaveBeenCalledWith("/api/experiments/ablation/studies/study_cancelled_1/resume", expect.anything());
      expect(screen.getByText(/running ablation job/i)).toBeInTheDocument();
    });
  });

  it("syncs across world_id transitions, rejects delayed old-world/stale-seq frames, and accepts same-tick seq increments", async () => {
    const sockets: {
      url: string;
      onopen?: () => void;
      onmessage?: (ev: { data: string }) => void;
      onclose?: () => void;
      close: () => void;
    }[] = [];

    class MockWebSocket {
      url: string;
      onopen?: () => void;
      onmessage?: (ev: { data: string }) => void;
      onclose?: () => void;
      onerror?: () => void;
      close = vi.fn();
      constructor(url: string) {
        this.url = url;
        sockets.push(this);
      }
    }
    vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket);

    const frameW1 = { ...mockFrame, world_id: "world_alpha_1", frame_seq: 10, tick: 25 };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/api/simulation/state")) return new Response(JSON.stringify(frameW1), { status: 200 });
        if (url.includes("/api/simulation/config")) {
          return new Response(
            JSON.stringify({
              seed: 42,
              fixed_dt: 1.0,
              world: { width: 1600, height: 1000, initial_population: 90, initial_omnivores: 18, initial_predators: 12, max_population: 800, carrying_capacity_soft: 500, food_regeneration_rate: 2.4 },
              evolution: { reproduction_mode: "asexual", mutation_rate: 0.18, mutation_strength: 0.12 },
              environment: { base_temperature: 20, temperature_drift_per_1000_ticks: 0, day_night_cycle_enabled: true },
              disease: { enabled: false },
              behavior: { brain_mode: "rule_based", enable_grouping: false, enable_territoriality: false, enable_food_memory: true },
              neural: { input_size: 18, hidden_size: 12, output_size: 6 },
              analytics: { sample_interval_ticks: 10, max_history_points: 1200, max_dead_records: 3000, species_cluster_threshold: 0.42, trail_length: 16 },
            }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    render(<App />);
    const tickStrong = () => screen.getByText(/^TICK/).querySelector("strong");
    await waitFor(() => {
      expect(tickStrong()).toHaveTextContent("25");
    });

    const ws = sockets[0];
    act(() => {
      ws.onopen?.();
      // Same-tick intervention with higher frame_seq is accepted and updates state
      ws.onmessage?.({
        data: JSON.stringify({ ...frameW1, frame_seq: 11, tick: 25, sandbox_modified: true }),
      });
    });
    expect(screen.getByText("SANDBOX")).toBeInTheDocument();

    // Out-of-order older frame_seq on same world_id is ignored
    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ ...frameW1, frame_seq: 9, tick: 24, sandbox_modified: false }),
      });
    });
    expect(tickStrong()).toHaveTextContent("25");
    expect(screen.getByText("SANDBOX")).toBeInTheDocument();

    // External reset/restart produces new world_id with lower tick (tick 0): must be accepted!
    const frameW2 = { ...mockFrame, world_id: "world_beta_2", frame_seq: 0, tick: 0, sandbox_modified: false };
    act(() => {
      ws.onmessage?.({ data: JSON.stringify(frameW2) });
    });
    await waitFor(() => {
      expect(tickStrong()).toHaveTextContent("0");
    });

    // Delayed late frame belonging to retired world_alpha_1 must be rejected!
    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ ...frameW1, frame_seq: 99, tick: 999 }),
      });
    });
    expect(tickStrong()).toHaveTextContent("0");
  });

  it("retains activeJobId across >5 transient polling errors, shows Retry Now, and recovers when connectivity returns", async () => {
    let pollCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/api/experiments/jobs/job_outage_1")) {
          pollCalls += 1;
          if (pollCalls <= 7) {
            return new Response(JSON.stringify({ detail: "Temporary 503 outage" }), { status: 503 });
          }
          return new Response(
            JSON.stringify({
              job_id: "job_outage_1",
              kind: "ablation",
              label: "Resilient Study",
              status: "completed",
              completed: 2,
              total: 2,
              progress: 1.0,
              error: null,
              result: {
                study_id: "study_recovered_7",
                profile: "smoke",
                status: "completed",
                evidence_level: "smoke_or_underpowered_check",
                interpretation_warning: "Smoke check only.",
                seeds: [42, 101],
                group_order: ["A_random_feedforward"],
                raw_runs: [],
                group_summaries: {},
                paired_comparisons: [],
                factorial_interactions: [],
              },
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/experiments/jobs")) {
          return new Response(
            JSON.stringify([
              {
                job_id: "job_outage_1",
                kind: "ablation",
                label: "Resilient Study",
                status: "running",
                completed: 1,
                total: 2,
                progress: 0.5,
                error: null,
                supports_pause: true,
              },
            ]),
            { status: 200 }
          );
        }
        if (url.includes("/api/simulation/state")) return new Response(JSON.stringify(mockFrame), { status: 200 });
        if (url.includes("/api/simulation/config")) {
          return new Response(
            JSON.stringify({
              seed: 42,
              fixed_dt: 1.0,
              world: { width: 1600, height: 1000, initial_population: 90, initial_omnivores: 18, initial_predators: 12, max_population: 800, carrying_capacity_soft: 500, food_regeneration_rate: 2.4 },
              evolution: { reproduction_mode: "asexual", mutation_rate: 0.18, mutation_strength: 0.12 },
              environment: { base_temperature: 20, temperature_drift_per_1000_ticks: 0, day_night_cycle_enabled: true },
              disease: { enabled: false },
              behavior: { brain_mode: "rule_based", enable_grouping: false, enable_territoriality: false, enable_food_memory: true },
              neural: { input_size: 18, hidden_size: 12, output_size: 6 },
              analytics: { sample_interval_ticks: 10, max_history_points: 1200, max_dead_records: 3000, species_cluster_threshold: 0.42, trail_length: 16 },
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/scenarios")) {
          return new Response(JSON.stringify([{ id: "stable_selection", name: "1. Stable", description: "Desc", hypothesis: "Hyp", recommended_ticks: 1000, custom_founders_mode: null, config: { evolution: { mutation_rate: 0.18 }, behavior: { brain_mode: "rule_based" } } }]), { status: 200 });
        }
        if (url.includes("/api/experiments/ablation/specs")) {
          return new Response(
            JSON.stringify({
              groups: {
                A_random_feedforward: { group_id: "A_random_feedforward", short_label: "A", name: "A. Random", category: "core", description: "Random", hypothesis: "Baseline" },
              },
              profiles: {
                smoke: { profile: "smoke", label: "Smoke", seeds: [42, 101], max_ticks: 120, population_size: 36, eval_seeds: [9101], eval_max_ticks: 50, group_ids: ["A_random_feedforward"], evidence_level: "smoke", interpretation_warning: "Smoke" },
                pilot: { profile: "pilot", label: "Pilot", seeds: [42, 101], max_ticks: 450, population_size: 56, eval_seeds: [9101], eval_max_ticks: 85, group_ids: ["A_random_feedforward"], evidence_level: "pilot", interpretation_warning: "Pilot" },
                full: { profile: "full", label: "Full", seeds: [42, 101], max_ticks: 1000, population_size: 80, eval_seeds: [9101], eval_max_ticks: 110, group_ids: ["A_random_feedforward"], evidence_level: "full", interpretation_warning: "Full" },
              },
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/experiments/ablation/studies/study_v315_done/result")) {
          return new Response(
            JSON.stringify({
              study_id: "study_v315_done",
              profile: "smoke",
              status: "completed",
              historical_readonly: true,
              historical_code_version: "3.1.5",
              compatible_for_resume: false,
              historical_compatibility_notice: "Historical 3.1.5 read-only.",
              evidence_level: "smoke_or_underpowered_check",
              interpretation_warning: "Smoke check only.",
              seeds: [42],
              group_order: ["A_random_feedforward"],
              raw_runs: [],
              group_summaries: {},
              paired_comparisons: [],
              factorial_interactions: [],
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/experiments/ablation/studies")) {
          return new Response(
            JSON.stringify([
              {
                study_id: "study_v315_done",
                profile: "smoke",
                label: "Historical V3.1.5 Study",
                status: "completed",
                integrity_status: "verified_historical_readonly",
                integrity_ok: true,
                compatible_for_resume: false,
                viewable_readonly: true,
                historical_code_version: "3.1.5",
                completed_cells: 1,
                partial_cells: 0,
                total_cells: 1,
                max_ticks: 15,
                evidence_level: "smoke_or_underpowered_check",
                error: "Historical 3.1.5 study verified; read-only viewing supported.",
                updated_at: 110,
                manifest_path: "/tmp/v315.json",
              },
              {
                study_id: "study_corrupt_x",
                profile: "smoke",
                label: "Corrupted Study",
                status: "corrupted",
                integrity_status: "corrupted",
                integrity_ok: false,
                compatible_for_resume: false,
                viewable_readonly: false,
                completed_cells: 0,
                partial_cells: 0,
                total_cells: 0,
                max_ticks: 0,
                evidence_level: null,
                error: "SHA-256 verification failed",
                updated_at: 100,
                manifest_path: "/tmp/m.json",
              },
            ]),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    render(<App />);
    await waitFor(() => expect(screen.getByText("Experiment Lab")).toBeInTheDocument());
    fireEvent.click(screen.getByText("Experiment Lab"));

    // Initial mount reattaches job_outage_1 and sees Retry Now during outage (7 failed polls without clearing job!)
    await waitFor(() => {
      expect(screen.getByText(/retaining job tracking/i)).toBeInTheDocument();
      expect(screen.getByText("Retry Now")).toBeInTheDocument();
      expect(screen.getByText("Corrupted Study")).toBeInTheDocument();
      expect(screen.getByText("Historical V3.1.5 Study")).toBeInTheDocument();
    });

    // Historical V3.1.5 Load succeeds read-only, while Corrupted Load stays disabled
    const loadButtons = screen.getAllByText("Load");
    expect(loadButtons[0]).toBeEnabled();
    expect(loadButtons[1]).toBeDisabled();
    fireEvent.click(loadButtons[0]);
    await waitFor(() => {
      expect(screen.getByText(/Historical 3\.1\.5 \(Read-Only · Resume Blocked\)/i)).toBeInTheDocument();
    });

    // Click Retry Now repeatedly through attempt 7 -> still retained, attempt 8 -> recovers and displays result!
    for (let i = 0; i < 8; i += 1) {
      const btn = screen.queryByText("Retry Now");
      if (!btn) break;
      fireEvent.click(btn);
      await Promise.resolve();
    }

    await waitFor(() => {
      const link = screen.getByText("Raw Seed CSV").closest("a");
      expect(link).toHaveAttribute(
        "href",
        "/api/experiments/ablation/studies/study_recovered_7/csv?kind=raw"
      );
    });
  });

  it("distinguishes verified_historical_readonly, unknown_source_revision, and corrupted states without mislabeling", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/api/simulation/state")) {
          return new Response(JSON.stringify(mockFrame), { status: 200 });
        }
        if (url.includes("/api/simulation/config")) {
          return new Response(JSON.stringify({ seed: 42, fixed_dt: 1.0, world: { width: 1600, height: 1000, initial_population: 90, initial_omnivores: 18, initial_predators: 12, max_population: 800, carrying_capacity_soft: 500, food_regeneration_rate: 2.4 }, evolution: { reproduction_mode: "asexual", mutation_rate: 0.18, mutation_strength: 0.12 }, environment: { base_temperature: 20, temperature_drift_per_1000_ticks: 0, day_night_cycle_enabled: true }, disease: { enabled: false }, behavior: { brain_mode: "rule_based", enable_grouping: false, enable_territoriality: false, enable_food_memory: true }, neural: { input_size: 18, hidden_size: 12, output_size: 6 }, analytics: { sample_interval_ticks: 10, max_history_points: 1200, max_dead_records: 3000, species_cluster_threshold: 0.42, trail_length: 16 } }), { status: 200 });
        }
        if (url.includes("/api/scenarios")) {
          return new Response(JSON.stringify([{ id: "stable_selection", name: "1. Stable", description: "Desc", hypothesis: "Hyp", recommended_ticks: 1000, custom_founders_mode: null, config: { evolution: { mutation_rate: 0.18 }, behavior: { brain_mode: "rule_based" } } }]), { status: 200 });
        }
        if (url.includes("/api/experiments/ablation/specs")) {
          return new Response(JSON.stringify({ groups: {}, profiles: {} }), { status: 200 });
        }
        if (url.includes("/api/experiments/ablation/studies")) {
          return new Response(
            JSON.stringify([
              {
                study_id: "study_hist_97ded039",
                profile: "smoke",
                label: "Historical 3.1.6 Study",
                status: "completed",
                artifact_integrity: "verified",
                integrity_status: "verified_historical_readonly",
                source_compatibility: "historical_compatible_revision",
                integrity_ok: true,
                compatible_for_resume: false,
                viewable_readonly: true,
                historical_code_version: "3.1.6",
                completed_cells: 10,
                partial_cells: 0,
                total_cells: 10,
                max_ticks: 45,
                evidence_level: "smoke_or_underpowered_check",
                error: "Historical 3.1.6 (V3.1.6-pre-rc1) study verified; read-only viewing supported.",
                updated_at: 200,
                manifest_path: "/tmp/h.json",
              },
              {
                study_id: "study_unknown_fp",
                profile: "smoke",
                label: "Unrecognized Source Study",
                status: "unknown_source_revision",
                artifact_integrity: "checksum_valid_unknown_source",
                integrity_status: "unknown_source_revision",
                source_compatibility: "unknown_source_revision",
                integrity_ok: false,
                compatible_for_resume: false,
                viewable_readonly: false,
                historical_code_version: "3.1.6",
                completed_cells: 10,
                partial_cells: 0,
                total_cells: 10,
                max_ticks: 45,
                evidence_level: null,
                error: "Study checksum is valid, but source_fingerprint is not a recognized release revision.",
                updated_at: 190,
                manifest_path: "/tmp/u.json",
              },
            ]),
            { status: 200 }
          );
        }
        if (url.includes("/api/research/campaigns")) {
          return new Response(
            JSON.stringify([
              {
                campaign_id: "camp_unk_rev",
                updated_at: 190,
                label: "Unknown Campaign",
                status: "unknown_source_revision",
                artifact_integrity: "checksum_valid_unknown_source",
                integrity_status: "unknown_source_revision",
                source_compatibility: "unknown_source_revision",
                integrity_ok: false,
                compatible_for_resume: false,
                historical_code_version: "3.1.6",
                completed_seeds: 0,
                total_seeds: 2,
                max_ticks: 40,
                manifest_path: "/tmp/cu.json",
                error: "Unrecognized source revision.",
              },
            ]),
            { status: 200 }
          );
        }
        if (url.includes("/api/analytics/") || url.includes("/api/experiments/history") || url.includes("/api/experiments/jobs")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    render(<App />);
    await waitFor(() => expect(screen.getByText("Experiment Lab")).toBeInTheDocument());
    fireEvent.click(screen.getByText("Experiment Lab"));

    await waitFor(() => {
      expect(screen.getByText("Historical 3.1.6 Study")).toBeInTheDocument();
      expect(screen.getByText("Unrecognized Source Study")).toBeInTheDocument();
      expect(screen.getByText("Unknown Campaign")).toBeInTheDocument();
      expect(screen.getAllByText(/unknown_source_revision/i).length).toBeGreaterThanOrEqual(2);
    });

    const loads = screen.getAllByText("Load");
    expect(loads[0]).toBeEnabled();
    expect(loads[1]).toBeDisabled();
    expect(screen.queryByText("Resume")).toBeNull();
  });

  it("gates mixed-environment resume behind explicit opt-in and renders missing_manifest safely", async () => {
    const calledUrls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        calledUrls.push(url);
        if (url.includes("/api/simulation/state")) {
          return new Response(JSON.stringify(mockFrame), { status: 200 });
        }
        if (url.includes("/api/simulation/config")) {
          return new Response(JSON.stringify({ seed: 42, fixed_dt: 1.0, world: { width: 1600, height: 1000, initial_population: 90, initial_omnivores: 18, initial_predators: 12, max_population: 800, carrying_capacity_soft: 500, food_regeneration_rate: 2.4 }, evolution: { reproduction_mode: "asexual", mutation_rate: 0.18, mutation_strength: 0.12 }, environment: { base_temperature: 20, temperature_drift_per_1000_ticks: 0, day_night_cycle_enabled: true }, disease: { enabled: false }, behavior: { brain_mode: "rule_based", enable_grouping: false, enable_territoriality: false, enable_food_memory: true }, neural: { input_size: 18, hidden_size: 12, output_size: 6 }, analytics: { sample_interval_ticks: 10, max_history_points: 1200, max_dead_records: 3000, species_cluster_threshold: 0.42, trail_length: 16 } }), { status: 200 });
        }
        if (url.includes("/api/scenarios")) {
          return new Response(JSON.stringify([{ id: "stable_selection", name: "1. Stable", description: "Desc", hypothesis: "Hyp", recommended_ticks: 1000, custom_founders_mode: null, config: { evolution: { mutation_rate: 0.18 }, behavior: { brain_mode: "rule_based" } } }]), { status: 200 });
        }
        if (url.includes("/api/experiments/ablation/specs")) {
          return new Response(JSON.stringify({ groups: {}, profiles: {} }), { status: 200 });
        }
        if (url.includes("/api/research/campaigns") && !url.includes("/resume")) {
          return new Response(
            JSON.stringify([
              {
                campaign_id: "camp_win_on_linux",
                updated_at: 300,
                label: "Cross-OS Campaign",
                status: "cancelled",
                artifact_integrity: "verified",
                integrity_status: "verified",
                source_compatibility: "current_source",
                runtime_compatibility: "mixed_environment_requires_opt_in",
                runtime_mismatches: ["platform: created with 'Windows-11', current is 'Linux'"],
                runtime_compatibility_detail: "Explicit opt-in required.",
                integrity_ok: true,
                compatible_for_resume: false,
                compatible_for_mixed_env_resume: true,
                completed_seeds: 1,
                total_seeds: 2,
                max_ticks: 40,
                manifest_path: "/opt/camp_win_on_linux/manifest.json",
                error: "Numerical runtime mismatch.",
              },
              {
                campaign_id: "camp_missing",
                updated_at: 250,
                label: "Deleted Folder Campaign",
                status: "missing_manifest",
                artifact_integrity: "missing_manifest",
                integrity_status: "missing_manifest",
                source_compatibility: "unknown",
                runtime_compatibility: "unknown",
                integrity_ok: false,
                compatible_for_resume: false,
                compatible_for_mixed_env_resume: false,
                completed_seeds: 0,
                total_seeds: 2,
                max_ticks: 40,
                manifest_path: "/opt/camp_missing/manifest.json",
                error: "Manifest missing.",
              },
            ]),
            { status: 200 }
          );
        }
        if (url.includes("/api/research/campaigns/camp_win_on_linux/resume")) {
          return new Response(
            JSON.stringify({ job_id: "job_mixed_1", campaign_id: "camp_win_on_linux", status: "queued" }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    render(<App />);
    await waitFor(() => expect(screen.getByText("Experiment Lab")).toBeInTheDocument());
    fireEvent.click(screen.getByText("Experiment Lab"));

    await waitFor(() => {
      expect(screen.getByText("Cross-OS Campaign")).toBeInTheDocument();
      expect(screen.getByText("(mixed-runtime)")).toBeInTheDocument();
      expect(screen.getByText("Deleted Folder Campaign")).toBeInTheDocument();
      expect(screen.getByText("missing_manifest")).toBeInTheDocument();
    });

    expect(screen.queryByText("Resume")).toBeNull();
    const mixedBtn = screen.getByText("Resume (Mixed Env)");
    fireEvent.click(mixedBtn);

    await waitFor(() => {
      expect(
        calledUrls.some((u) => u.includes("/api/research/campaigns/camp_win_on_linux/resume?allow_mixed_environment=true"))
      ).toBe(true);
    });
  });

  it("toggles optional P1-A Echo Field overlay and displays trace intensity legend telemetry", async () => {
    const echoFrame = {
      ...mockFrame,
      environment: {
        ...mockFrame.environment,
        echo_summary: {
          enabled: true,
          mean_intensity: 0.42,
          max_intensity: 4.85,
          total_intensity: 98.2,
          nonzero_tiles: 36,
          total_tiles: 240,
          spatial_concentration: 0.049,
        },
      },
      heatmaps: {
        rows: 2,
        cols: 2,
        tile_size: 40,
        density: [
          [1, 0],
          [0, 2],
        ],
        food: [
          [2, 1],
          [1, 0],
        ],
        deaths: [
          [0, 1],
          [0, 0],
        ],
        temperature: [
          [20, 20],
          [20, 20],
        ],
        echo: [
          [0.0, 2.4],
          [0.3, 4.85],
        ],
      },
    };
    const heatUrls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        heatUrls.push(url);
        if (url.includes("/api/simulation/state")) {
          return new Response(JSON.stringify(echoFrame), { status: 200 });
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    render(<App />);
    await waitFor(() => expect(screen.getByLabelText("Toggle Echo Field Overlay")).toBeInTheDocument());
    await waitFor(() => expect(screen.getByText(/0\.42 avg \/ 4\.85 peak/)).toBeInTheDocument());

    fireEvent.click(screen.getByLabelText("Toggle Echo Field Overlay"));
    await waitFor(() => {
      expect(heatUrls.some((u) => u.includes("include_heatmaps=true"))).toBe(true);
    });
  });

  it("renders Dying Star era observatory panel, recorded timeline, and atmospheric toggle", async () => {
    const stellarFrame = {
      ...mockFrame,
      environment: {
        ...mockFrame.environment,
        ambient_temperature: 14.2,
        echo_summary: {
          enabled: true,
          mean_intensity: 0.35,
          max_intensity: 3.2,
          total_intensity: 50.0,
          nonzero_tiles: 18,
          total_tiles: 240,
          spatial_concentration: 0.064,
        },
        stellar_summary: {
          enabled: true,
          current_era: "eclipse",
          era_label: "The Eclipse",
          era_index: 1,
          cycle_number: 0,
          elapsed_in_era: 120,
          era_duration: 260,
          era_progress: 0.4615,
          next_era: "collapse",
          next_era_label: "The Collapse",
          ticks_until_transition: 140,
          stellar_irradiance: 0.58,
          stellar_temp_offset: -5.0,
          stellar_productivity: 0.72,
          effective_illumination: 0.493,
          ambient_temperature: 14.2,
          repeat_sequence: true,
          era_history: [
            {
              tick: 0,
              time: 0,
              segment_index: 0,
              cycle_number: 0,
              from_era: null,
              to_era: "awakening",
              label: "The Awakening",
              kind: "era_start",
            },
            {
              tick: 320,
              time: 320,
              segment_index: 1,
              cycle_number: 0,
              from_era: "awakening",
              to_era: "eclipse",
              label: "The Eclipse",
              kind: "era_transition",
            },
          ],
        },
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/simulation/state")) {
          return new Response(JSON.stringify(stellarFrame), { status: 200 });
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    render(<App />);
    const eraPanel = await waitFor(() => screen.getByTestId("stellar-era-panel"));
    expect(eraPanel).toHaveTextContent("The Eclipse");
    expect(eraPanel).toHaveTextContent("Next: The Collapse in 140t");
    expect(eraPanel).toHaveTextContent("0.72x");
    expect(eraPanel).toHaveTextContent("14.2°C");
    expect(eraPanel).toHaveTextContent("[t=320] The Eclipse");

    const atmoBtn = screen.getByLabelText("Toggle Atmospheric Rendering");
    expect(atmoBtn.className).toContain("border-[#E9E5DF]/45");
    expect(atmoBtn.className).toContain("text-[#E9E5DF]");
    fireEvent.click(atmoBtn);
    await waitFor(() => expect(atmoBtn.className).toContain("text-[#9A9690]"));
    expect(screen.getByText(/Echoes of Extinction/i)).toBeInTheDocument();

    const motionBtn = screen.getByLabelText("Toggle Reduced Motion");
    expect(motionBtn).toHaveAttribute("aria-pressed", "false");
    expect(document.querySelector(".reduced-motion")).toBeNull();
    fireEvent.click(motionBtn);
    await waitFor(() => expect(motionBtn).toHaveAttribute("aria-pressed", "true"));
    expect(document.querySelector(".reduced-motion")).not.toBeNull();
  });

  it("renders Blood Red crisis-era styling on stellar-era-panel during collapse", async () => {
    const collapseFrame = {
      ...mockFrame,
      tick: 620,
      environment: {
        ...mockFrame.environment,
        ambient_temperature: 9.4,
        stellar_summary: {
          enabled: true,
          current_era: "collapse",
          era_label: "The Collapse",
          era_index: 2,
          cycle_number: 0,
          elapsed_in_era: 90,
          era_duration: 180,
          era_progress: 0.5,
          next_era: "rebirth",
          next_era_label: "The Rebirth",
          ticks_until_transition: 90,
          stellar_irradiance: 0.32,
          stellar_temp_offset: -8.5,
          stellar_productivity: 0.42,
          effective_illumination: 0.27,
          ambient_temperature: 9.4,
          repeat_sequence: true,
          era_history: [
            {
              tick: 530,
              time: 530,
              segment_index: 2,
              cycle_number: 0,
              from_era: "eclipse",
              to_era: "collapse",
              label: "The Collapse",
              kind: "era_transition",
            },
          ],
        },
      },
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/simulation/state")) {
          return new Response(JSON.stringify(collapseFrame), { status: 200 });
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    render(<App />);
    const eraPanel = await waitFor(() => screen.getByTestId("stellar-era-panel"));
    expect(eraPanel).toHaveTextContent("The Collapse");
    expect(eraPanel.className).toContain("border-[#A6192E]");
    expect(eraPanel.className).toContain("bg-[#11090C]");
  });

  it("renders Living Forms Morphology inspector breakdown and settings controls", async () => {
    const sampleMorphOrg: OrganismDetails = {
      id: 42,
      alive: true,
      x: 150,
      y: 120,
      vx: 1.1,
      vy: -0.4,
      energy: 112.5,
      max_energy: 180,
      health: 95,
      max_health: 115,
      age: 45,
      max_age: 2400,
      generation: 3,
      parent_ids: [18],
      lineage_id: 7,
      strain_id: "default",
      offspring_count: 2,
      behavior_state: "forage",
      role: "herbivore",
      infected: false,
      infection_ticks: 0,
      kills: 0,
      food_eaten: 14,
      energy_gained_total: 240,
      energy_spent_total: 127.5,
      distance_traveled: 310,
      mutations_from_parent: 1,
      cause_of_death: null,
      death_tick: null,
      reproduction_cooldown: 0,
      trail: [],
      memory_food: null,
      genome: {
        movement_speed: 3.1,
        vision_radius: 90,
        body_size: 6.5,
        pattern_hue: 165,
      },
      phenotype: {
        body_shape: "oval_grazer",
        elongation: 1.2,
        armor_reduction: 0.24,
        vision_radius: 90,
        body_radius: 6.5,
        max_speed: 2.75,
        sensory_crest_scale: 0.42,
        jaw_scale: 0.25,
        fin_scale: 0.35,
      },
      morphology: {
        enabled: true,
        genotype: { ocular_crest: 0.72, chitin_shell: 0.54, thermal_mantle: 0.61 },
        phenotype: {
          ocular_crest: 0.72,
          chitin_shell: 0.54,
          thermal_mantle: 0.61,
          base_armor_reduction: 0.05,
          chitin_armor_bonus: 0.17,
          effective_armor_reduction: 0.22,
          chitin_speed_penalty_fraction: 0.11,
          effective_max_speed: 2.75,
          chitin_move_cost_multiplier: 1.14,
          effective_move_cost_factor: 0.02,
          mantle_tolerance_bonus: 5.9,
          effective_thermal_tolerance_width: 16.3,
          ocular_maintenance_cost: 0.037,
          chitin_maintenance_cost: 0.031,
          mantle_maintenance_cost: 0.030,
          total_maintenance_cost: 0.098,
        },
        environmental: {
          effective_illumination: 0.22,
          low_light_activation: 0.75,
          base_vision_radius: 90,
          effective_vision_radius: 115.6,
          ocular_vision_bonus: 25.6,
        },
        lineage_history: {
          parents: [
            {
              id: 18,
              available: true,
              generation: 2,
              alive: false,
              morphology: { ocular_crest: 0.65, chitin_shell: 0.50, thermal_mantle: 0.58 },
            },
          ],
          offspring: [
            {
              id: 71,
              generation: 4,
              alive: true,
              morphology: { ocular_crest: 0.74, chitin_shell: 0.55, thermal_mantle: 0.60 },
            },
          ],
          retained_dead_records: 12,
        },
      },
      neural_inputs: [],
      neural_hidden: [],
      neural_outputs: [],
    };

    render(
      <OrganismInspector
        organism={sampleMorphOrg}
        brainMode="neural"
        compareOrganism={null}
        onPinForCompare={() => {}}
        trackSelected={false}
        onToggleTrack={() => {}}
        onSelectOrganism={() => {}}
        onOpenAncestry={() => {}}
      />
    );

    const morphSec = screen.getByTestId("inspector-morphology-section");
    expect(morphSec).toHaveTextContent("Living Morphology");
    expect(morphSec).toHaveTextContent("Ocular Crest");
    expect(morphSec).toHaveTextContent("0.720");
    expect(morphSec).toHaveTextContent("Chitin Shell");
    expect(morphSec).toHaveTextContent("Thermal Mantle");
    expect(morphSec).toHaveTextContent("115.6");
    expect(morphSec).toHaveTextContent("#18(0.65/0.50/0.58)");
    expect(morphSec).toHaveTextContent("#71(0.74/0.55/0.60)");
    expect(screen.getByLabelText("Organism morphology specimen preview")).toBeInTheDocument();
  });

  it("renders P2-A communication inspector section, signal overlay toggle, and 21-in/7-out neural visualizer", async () => {
    const commOrg: OrganismDetails = {
      id: 91,
      alive: true,
      x: 180,
      y: 220,
      vx: 1.1,
      vy: -0.3,
      energy: 112.0,
      max_energy: 165.0,
      health: 96.0,
      max_health: 100.0,
      age: 42,
      max_age: 1800,
      generation: 3,
      parent_ids: [14],
      lineage_id: 14,
      strain_id: "herbivore",
      offspring_count: 1,
      behavior_state: "explore",
      role: "herbivore",
      infected: false,
      infection_ticks: 0,
      kills: 0,
      food_eaten: 4,
      energy_gained_total: 88,
      energy_spent_total: 42,
      distance_traveled: 140,
      mutations_from_parent: 2,
      cause_of_death: null,
      death_tick: null,
      reproduction_cooldown: 0,
      trail: [],
      memory_food: null,
      genome: {
        movement_speed: 3.1,
        vision_radius: 90,
        body_size: 6.5,
      },
      phenotype: {
        body_shape: "oval_grazer",
        elongation: 1.2,
        armor_reduction: 0.1,
        vision_radius: 90,
        body_radius: 6.5,
        max_speed: 3.1,
      },
      communication: {
        enabled: true,
        supported: true,
        reception_enabled: true,
        genotype: {
          emission_gain: 0.64,
          receiver_gain: 0.78,
          range_investment: 0.52,
        },
        effective_radius: 79.68,
        current_emission_intensity: 0.62,
        signals_emitted_count: 7,
        signals_received_count: 12,
        last_signal_emitted: 0.62,
        received_signal_intensity: 0.41,
        received_dir_x: 0.35,
        received_dir_y: -0.21,
        emit_suppressed: false,
        comm_energy_spent_total: 0.84,
      },
      neural_inputs: Array.from({ length: 21 }, (_, idx) => (idx >= 18 ? 0.5 : 0.1)),
      neural_hidden: Array.from({ length: 6 }, () => 0.2),
      neural_outputs: [0.3, -0.2, 0.7, 0.1, 0.05, 0.4, 0.85],
    };

    render(
      <OrganismInspector
        organism={commOrg}
        brainMode="neural"
        compareOrganism={null}
        onPinForCompare={() => {}}
        trackSelected={false}
        onToggleTrack={() => {}}
        onSelectOrganism={() => {}}
        onOpenAncestry={() => {}}
      />
    );

    const commSec = screen.getByTestId("inspector-communication-section");
    expect(commSec).toHaveTextContent("Communication");
    expect(commSec).toHaveTextContent("7 total");
    expect(commSec).toHaveTextContent("12 hits");
    expect(commSec).toHaveTextContent("0.640");
    expect(commSec).toHaveTextContent("0.780");
    expect(commSec).toHaveTextContent("0.520");

    render(
      <NeuralVisualizer
        inputs={commOrg.neural_inputs}
        hidden={commOrg.neural_hidden}
        outputs={commOrg.neural_outputs}
        brainMode="neural"
        complexity={{
          total_params: 100,
          active_connections: 90,
          connection_density: 0.9,
          mean_abs_weight: 0.3,
          recurrent: true,
          memory_size: 2,
        }}
      />
    );
    expect(screen.getByText("Sig Int")).toBeInTheDocument();
    expect(screen.getByText(/Sig Emit \(0\.85\)/)).toBeInTheDocument();

    render(<App />);
    const sigToggle = await screen.findByLabelText("Toggle Communication Signals Overlay");
    expect(sigToggle).toBeInTheDocument();
    fireEvent.click(sigToggle);
  });

  it("renders The Lost Ages archive with specimens, unretained notices, filtering, and Alternative Histories", async () => {
    render(<App />);
    const lostTab = await screen.findByRole("button", { name: /The Lost Ages/i });
    fireEvent.click(lostTab);

    const view = await screen.findByTestId("lost-ages-view");
    expect(view).toBeInTheDocument();
    expect(await screen.findByText(/Archive of Vanished Lineages/i)).toBeInTheDocument();
    expect(screen.getAllByText("Lineage #7").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("Lineage #12").length).toBeGreaterThanOrEqual(1);

    // Click Lineage #7 card explicitly
    fireEvent.click(screen.getAllByText("Lineage #7")[0]);
    const linPanel = await screen.findByTestId("selected-lineage-panel");
    expect(linPanel).toHaveTextContent("Last Retained Specimen #77");
    expect(linPanel).toHaveTextContent("0.410");
    expect(linPanel).toHaveTextContent("0.620");

    // Inspect Alternative History inline reconstruction
    const inspectBtn = screen.getByRole("button", { name: /Inspect Historical World @ T=42/i });
    fireEvent.click(inspectBtn);
    const preview = await screen.findByTestId("replay-inline-preview");
    expect(preview).toHaveTextContent("Reconstructed Snapshot T=42");

    // Fork Branch from nearest checkpoint
    const forkBtn = screen.getByRole("button", { name: /Fork Branch @ T=40/i });
    fireEvent.click(forkBtn);
    expect(await screen.findByText(/Forked active timeline from checkpoint T=40/i)).toBeInTheDocument();

    // Non-retained specimen (#12) clearly displays honest unavailable notice
    fireEvent.click(screen.getAllByText("Lineage #12")[0]);
    expect(await screen.findByText(/Terminal specimen geometry was not retained/i)).toBeInTheDocument();

    // Event kind filtering
    fireEvent.change(screen.getByLabelText("Filter event kind"), {
      target: { value: "stellar_era" },
    });
    await waitFor(() => {
      expect(screen.getByText(/World Chronicle \(1\)/i)).toBeInTheDocument();
    });
  });

  it("renders first-time WelcomeModal with safe overwrite confirm and enters/exits Observer Mode", async () => {
    window.localStorage.removeItem("evoworld_rc1_welcome_dismissed");
    render(<App />);

    // First-time Welcome briefing shows both entry points cleanly
    const modal = await screen.findByTestId("welcome-modal");
    expect(modal).toBeInTheDocument();
    expect(modal).toHaveTextContent("Echo Field");
    expect(modal).toHaveTextContent("Dying Star");
    expect(modal).toHaveTextContent("Living Forms");
    expect(modal).toHaveTextContent("First Language");
    expect(modal).toHaveTextContent("Lost Ages");
    expect(modal).toHaveTextContent("Alternative Histories");

    // Wait for mockFrame (tick=12) to load -> Explore Echoes asks explicit overwrite confirmation
    await waitFor(() => expect(screen.getByText("12")).toBeInTheDocument());
    fireEvent.click(screen.getByTestId("welcome-explore-echoes"));
    expect(await screen.findByTestId("welcome-overwrite-confirm")).toBeInTheDocument();

    // Confirm loading Echoes preset -> dismisses modal and enters Observer Mode cleanly
    fireEvent.click(screen.getByRole("button", { name: /Confirm & Load Echoes/i }));
    await waitFor(() => expect(screen.queryByTestId("welcome-modal")).not.toBeInTheDocument());
    expect(window.localStorage.getItem("evoworld_rc1_welcome_dismissed")).toBe("1");

    const obsView = await screen.findByTestId("observer-mode-view");
    expect(obsView).toBeInTheDocument();

    // Collapsible Inspector inside Observer Mode
    fireEvent.click(screen.getByTestId("toggle-observer-inspector"));
    expect(screen.getByText(/Click any organism on the Live World canvas/i)).toBeInTheDocument();

    // Exit Observer Mode back to Scientific Workspace and reopen Guide cleanly
    fireEvent.click(screen.getByTestId("exit-observer-mode"));
    await waitFor(() => expect(screen.queryByTestId("observer-mode-view")).not.toBeInTheDocument());

    fireEvent.click(screen.getByTestId("open-welcome-guide"));
    expect(await screen.findByTestId("welcome-modal")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("welcome-research-lab"));
    await waitFor(() => expect(screen.queryByTestId("welcome-modal")).not.toBeInTheDocument());
  });

  it("keeps WelcomeModal open on failed preset load, blocks background shortcuts, and clears armed Sandbox in Observer Mode", async () => {
    window.localStorage.removeItem("evoworld_rc1_welcome_dismissed");
    const fetchSpy = vi.fn(async (url: string) => {
      if (url.includes("/api/simulation/reset")) {
        return new Response(JSON.stringify({ detail: "Preset reset rejected by server" }), { status: 500 });
      }
      if (url.includes("/api/simulation/state")) {
        return new Response(JSON.stringify({ ...mockFrame, tick: 0 }), { status: 200 });
      }
      if (url.includes("/api/simulation/step")) {
        return new Response(JSON.stringify({ ...mockFrame, tick: 1 }), { status: 200 });
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchSpy);

    render(<App />);
    const modal = await screen.findByTestId("welcome-modal");
    expect(modal).toBeInTheDocument();

    // Background world-mutating keyboard shortcuts ('s', 'Space', 'o') must be suppressed while WelcomeModal is open
    fireEvent.keyDown(window, { key: "s" });
    fireEvent.keyDown(window, { code: "Space", key: " " });
    fireEvent.keyDown(window, { key: "o" });
    expect(fetchSpy).not.toHaveBeenCalledWith("/api/simulation/step", expect.anything());
    expect(screen.queryByTestId("observer-mode-view")).not.toBeInTheDocument();

    // Failed Explore Echoes MUST keep WelcomeModal open, show error banner, and NOT enter Observer Mode
    fireEvent.click(screen.getByTestId("welcome-explore-echoes"));
    const errBanner = await screen.findByTestId("welcome-error-banner");
    expect(errBanner).toHaveTextContent(/Preset reset rejected by server|500/i);
    expect(screen.getByTestId("welcome-modal")).toBeInTheDocument();
    expect(screen.queryByTestId("observer-mode-view")).not.toBeInTheDocument();
    expect(window.localStorage.getItem("evoworld_rc1_welcome_dismissed")).toBeNull();

    // Dismiss to laboratory, arm Sandbox click-spawn, then enter Observer Mode -> armed Sandbox state must clear
    fireEvent.click(screen.getByTestId("welcome-research-lab"));
    await waitFor(() => expect(screen.queryByTestId("welcome-modal")).not.toBeInTheDocument());

    fireEvent.click(screen.getByText("Sandbox"));
    fireEvent.click(await screen.findByText("Click-Spawn Herbivore"));
    expect(screen.getByText(/Sandbox Click-Spawn Active/i)).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("toggle-observer-mode"));
    const obsView = await screen.findByTestId("observer-mode-view");
    expect(obsView).toHaveTextContent(/Observation Only/i);
    expect(screen.queryByText(/Sandbox Click-Spawn Active/i)).not.toBeInTheDocument();

    // Exiting Observer Mode leaves Sandbox click-spawn disarmed and drawer closed
    fireEvent.click(screen.getByTestId("exit-observer-mode"));
    await waitFor(() => expect(screen.queryByTestId("observer-mode-view")).not.toBeInTheDocument());
    expect(screen.queryByText(/Sandbox Click-Spawn Active/i)).not.toBeInTheDocument();
  });
});
