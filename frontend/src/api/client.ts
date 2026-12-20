import type {
  AncestryTree,
  HistoryPoint,
  LineageSummary,
  LostAgesPayload,
  OrganismDetails,
  ScenarioPreset,
  SimulationConfig,
  SimulationFrame,
  TraitDistribution,
} from "../types/evoworld";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getState: (includeTerrain = true, includeHeatmaps = false) =>
    req<SimulationFrame>(
      `/api/simulation/state?include_terrain=${includeTerrain}&include_heatmaps=${includeHeatmaps}`
    ),
  getConfig: () => req<SimulationConfig>("/api/simulation/config"),
  start: () => req<{ running: boolean; tick: number }>("/api/simulation/start", { method: "POST" }),
  pause: () => req<{ running: boolean; tick: number }>("/api/simulation/pause", { method: "POST" }),
  step: (ticks = 1) =>
    req<SimulationFrame>("/api/simulation/step", {
      method: "POST",
      body: JSON.stringify({ ticks }),
    }),
  setSpeed: (speed_multiplier: number) =>
    req<{ speed_multiplier: number }>("/api/simulation/speed", {
      method: "POST",
      body: JSON.stringify({ speed_multiplier }),
    }),
  reset: (params: { config?: SimulationConfig; scenario_id?: string }) =>
    req<SimulationFrame>("/api/simulation/reset", {
      method: "POST",
      body: JSON.stringify(params),
    }),
  updateConfig: (cfg: SimulationConfig, allowReset = false) =>
    req<{ config: SimulationConfig; applied: Record<string, string[]>; reset_performed: boolean }>(
      `/api/simulation/config?allow_reset=${allowReset}`,
      {
        method: "PUT",
        body: JSON.stringify(cfg),
      }
    ),
  sandboxIntervene: (body: {
    action:
      | "spawn_organism"
      | "spawn_food"
      | "introduce_predators"
      | "trigger_outbreak"
      | "set_temperature"
      | "trigger_scarcity";
    x?: number;
    y?: number;
    role?: "herbivore" | "omnivore" | "carnivore";
    count?: number;
    temperature?: number;
    food_multiplier?: number;
  }) =>
    req<{ status: string; message: string; frame: SimulationFrame }>("/api/sandbox/intervene", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  inspectOrganism: (id: number) => req<OrganismDetails>(`/api/organisms/${id}`),

  getTimeseries: () =>
    req<{ tick: number; death_causes: Record<string, number>; history: HistoryPoint[] }>(
      "/api/analytics/timeseries"
    ),
  getTraits: () =>
    req<{
      distributions: { population: number; traits: Record<string, TraitDistribution> };
      generations: Record<string, number | null>[];
    }>("/api/analytics/traits"),
  getCorrelations: () =>
    req<{
      sample_size: number;
      completed_lifespan_sample_size: number;
      disclaimer: string;
      correlations: { trait: string; r_lifespan: number; r_offspring: number }[];
      scatter_samples: Record<string, number | string | boolean>[];
    }>("/api/analytics/correlations"),
  getSurvival: () =>
    req<{
      total_observed: number;
      uncensored_deaths: number;
      censored_living: number;
      median_survival_age: number | null;
      note?: string;
      curve: { age: number; survival_prob: number; at_risk: number }[];
    }>("/api/analytics/survival"),
  getLineageTimeseries: () =>
    req<{ tick: number; shares: Record<string, number> }[]>("/api/analytics/lineages_timeseries"),
  getClusters: () =>
    req<{
      note: string;
      threshold: number;
      cluster_count: number;
      clusters: {
        cluster_id: number;
        count: number;
        roles: Record<string, number>;
        representative_id: number;
        avg_speed: number;
        avg_body_size: number;
        avg_food_preference: number;
      }[];
    }>("/api/analytics/clusters"),

  getLineages: () =>
    req<{
      total_lineages: number;
      active_count: number;
      extinct_count: number;
      dominant: LineageSummary[];
      extinct: LineageSummary[];
    }>("/api/ancestry/lineages"),
  getAncestryTree: (params: { focus_org_id?: number; lineage_id?: number }) => {
    const q = new URLSearchParams();
    if (params.focus_org_id !== undefined) q.set("focus_org_id", String(params.focus_org_id));
    if (params.lineage_id !== undefined) q.set("lineage_id", String(params.lineage_id));
    return req<AncestryTree>(`/api/ancestry/tree?${q.toString()}`);
  },
  getLostAges: (params?: { kind?: string; role?: string; era?: string; search?: string }) => {
    const q = new URLSearchParams();
    if (params?.kind && params.kind !== "all") q.set("kind", params.kind);
    if (params?.role && params.role !== "all") q.set("role", params.role);
    if (params?.era && params.era !== "all") q.set("era", params.era);
    if (params?.search && params.search.trim()) q.set("search", params.search.trim());
    const suffix = q.toString();
    return req<LostAgesPayload>(`/api/history/lost-ages${suffix ? `?${suffix}` : ""}`);
  },

  getScenarios: () => req<ScenarioPreset[]>("/api/scenarios"),
  runExperiment: (body: {
    label: string;
    scenario_id?: string;
    config?: SimulationConfig;
    ticks: number;
    seeds: number[];
  }) =>
    req<Record<string, unknown>>("/api/experiments/run", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  submitBatchJob: (body: {
    label: string;
    scenario_id?: string;
    config?: SimulationConfig;
    ticks: number;
    seeds: number[];
  }) =>
    req<{ job_id: string; status: string }>("/api/experiments/jobs/batch", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  submitSweepJob: (body: {
    label: string;
    scenario_id?: string;
    config?: SimulationConfig;
    param_path: string;
    values: (number | string | boolean)[];
    ticks: number;
    seeds: number[];
  }) =>
    req<{ job_id: string; status: string }>("/api/experiments/jobs/sweep", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  listJobs: () =>
    req<
      {
        job_id: string;
        kind: string;
        label: string;
        resource_key?: string | null;
        status:
          | "queued"
          | "running"
          | "pausing"
          | "paused"
          | "cancelling"
          | "cancelled"
          | "completed"
          | "failed";
        completed: number;
        total: number;
        progress: number;
        details?: Record<string, unknown>;
        error: string | null;
        supports_pause?: boolean;
      }[]
    >("/api/experiments/jobs"),
  getJobStatus: (jobId: string) =>
    req<{
      job_id: string;
      kind: string;
      label: string;
      status:
        | "queued"
        | "running"
        | "pausing"
        | "paused"
        | "cancelling"
        | "cancelled"
        | "completed"
        | "failed";
      completed: number;
      total: number;
      progress: number;
      details?: {
        campaign_id?: string;
        completed_seeds?: number;
        total_seeds?: number;
        completed_ticks?: number;
        total_ticks?: number;
      };
      error: string | null;
      result: Record<string, unknown> | null;
      supports_pause?: boolean;
    }>(`/api/experiments/jobs/${jobId}`),
  cancelJob: (jobId: string) =>
    req<{ job_id: string; cancelled: boolean }>(`/api/experiments/jobs/${jobId}/cancel`, {
      method: "POST",
    }),
  pauseJob: (jobId: string) =>
    req<{ job_id: string; status: string }>(`/api/experiments/jobs/${jobId}/pause`, {
      method: "POST",
    }),
  resumeJob: (jobId: string) =>
    req<{ job_id: string; status: string }>(`/api/experiments/jobs/${jobId}/resume`, {
      method: "POST",
    }),
  submitResearchJob: (body: {
    label: string;
    scenario_id?: string;
    config?: SimulationConfig;
    seeds: number[];
    max_ticks: number;
    target_generation?: number | null;
    parallel_workers: number;
    checkpoint_interval?: number;
    evaluate_benchmarks?: boolean;
  }) =>
    req<{ job_id: string; status: string }>("/api/research/jobs", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getResearchCampaigns: () =>
    req<
      {
        campaign_id: string;
        updated_at: number;
        label: string;
        status: string;
        integrity_status?: string;
        artifact_integrity?: string;
        source_compatibility?: string;
        runtime_compatibility?: string;
        runtime_mismatches?: string[];
        runtime_compatibility_detail?: string | null;
        integrity_ok?: boolean;
        compatible_for_resume?: boolean;
        compatible_for_mixed_env_resume?: boolean;
        manifest_discovery_status?: string;
        historical_code_version?: string | null;
        completed_seeds: number;
        total_seeds: number;
        max_ticks: number;
        manifest_path: string;
        error: string | null;
      }[]
    >("/api/research/campaigns"),
  resumeResearchCampaign: (campaignId: string, allowMixedEnvironment = false) =>
    req<{ job_id: string; campaign_id: string; status: string }>(
      `/api/research/campaigns/${encodeURIComponent(campaignId)}/resume${
        allowMixedEnvironment ? "?allow_mixed_environment=true" : ""
      }`,
      { method: "POST" }
    ),
  compareExperiments: (body: {
    label_a: string;
    label_b: string;
    config_a: SimulationConfig;
    config_b: SimulationConfig;
    custom_founders_mode_a?: string | null;
    custom_founders_mode_b?: string | null;
    ticks: number;
    seeds: number[];
  }) =>
    req<Record<string, unknown>>("/api/experiments/compare", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getExperimentHistory: () =>
    req<
      {
        id: number;
        created_at: number;
        kind: string;
        label: string;
        ticks: number;
        num_runs: number;
        wall_seconds: number;
        summary: Record<string, unknown>;
      }[]
    >("/api/experiments/history"),

  exportSave: () => req<Record<string, unknown>>("/api/saves/export"),
  importSave: (payload: Record<string, unknown>) =>
    req<SimulationFrame>("/api/saves/import", {
      method: "POST",
      body: JSON.stringify({ payload }),
    }),

  getScientificAnalytics: (xTrait = "movement_speed", yTrait = "body_size") =>
    req<Record<string, unknown>>(
      `/api/analytics/scientific?x_trait=${encodeURIComponent(xTrait)}&y_trait=${encodeURIComponent(yTrait)}`
    ),
  getBenchmarkArchive: () =>
    req<{
      archive_count: number;
      archived_generations: number[];
      records: {
        archive_id: string;
        generation: number;
        archived_tick: number;
        org_id: number;
        lineage_id: number;
        role: string;
        age_at_archive: number;
        offspring_at_archive: number;
        brain_config: Record<string, unknown>;
      }[];
    }>("/api/benchmarks/archive"),
  evaluateBenchmarks: (body: {
    eval_seed?: number;
    eval_seeds?: number[];
    replicates?: number;
    target_generations?: number[] | null;
    max_per_generation?: number;
    max_ticks_per_trial?: number;
  }) =>
    req<Record<string, unknown>>("/api/benchmarks/evaluate", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getReplayTimeline: () =>
    req<{
      active_branch_id?: string;
      parent_branch_id?: string | null;
      fork_tick?: number | null;
      earliest_tick?: number;
      latest_tick?: number;
      continuous_from_tick?: number;
      max_replay_offset?: number;
      reconstructable_intervals?: [number, number][];
      gaps?: [number, number][];
      history_coverage_complete?: boolean;
      checkpoint_interval: number;
      checkpoint_count: number;
      checkpoints: {
        tick: number;
        branch_id?: string;
        population: number;
        max_generation_seen: number;
        genetic_diversity: number;
        neural_diversity: number;
        total_births: number;
        total_deaths: number;
        active_lineages: number;
        compressed_kb: number;
      }[];
      bookmarks: {
        tick: number;
        kind: string;
        message: string;
        population: number;
        max_generation_seen: number;
        branch_id?: string;
      }[];
      branches?: {
        branch_id: string;
        parent_branch_id: string | null;
        fork_tick: number | null;
        seed: number;
        earliest_tick: number;
        latest_tick: number;
        checkpoint_count: number;
        active: boolean;
      }[];
    }>("/api/replay/timeline"),
  captureCheckpoint: () =>
    req<{ tick: number; population: number; max_generation_seen: number; compressed_kb: number }>(
      "/api/replay/checkpoint",
      { method: "POST" }
    ),
  inspectReplay: (target_tick: number) =>
    req<{
      source_checkpoint_tick: number;
      target_tick: number;
      frame: SimulationFrame;
      lineages: Record<string, unknown>[];
      organisms_detail: Record<string, OrganismDetails>;
    }>("/api/replay/inspect", {
      method: "POST",
      body: JSON.stringify({ target_tick }),
    }),
  restoreCheckpoint: (body: {
    checkpoint_tick: number;
    branch_seed?: number | null;
    config_patch?: Record<string, unknown> | null;
  }) =>
    req<SimulationFrame>("/api/replay/restore", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  compareBrains: (body: {
    org_id_a?: number;
    org_id_b?: number;
    archive_id_a?: string;
    archive_id_b?: string;
  }) =>
    req<Record<string, unknown>>("/api/replay/compare", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getAblationSpecs: () =>
    req<{
      groups: Record<
        string,
        {
          group_id: string;
          short_label: string;
          name: string;
          category: string;
          description: string;
          hypothesis: string;
        }
      >;
      profiles: Record<
        string,
        {
          profile: string;
          label: string;
          seeds: number[];
          max_ticks: number;
          population_size: number;
          eval_seeds: number[];
          eval_max_ticks: number;
          group_ids: string[];
          evidence_level: string;
          interpretation_warning: string;
        }
      >;
    }>("/api/experiments/ablation/specs"),
  submitAblationJob: (body: {
    profile: "smoke" | "pilot" | "full";
    group_ids?: string[];
    seeds?: number[];
    max_ticks?: number;
    population_size?: number;
    eval_seeds?: number[];
    eval_max_ticks?: number;
    evaluate_benchmarks?: boolean;
    parallel_workers?: number;
  }) =>
    req<{ job_id: string; status: string }>("/api/experiments/jobs/ablation", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  listAblationStudies: () =>
    req<
      {
        study_id: string;
        profile: string;
        label: string;
        status: string;
        integrity_status?: string;
        artifact_integrity?: string;
        source_compatibility?: string;
        runtime_compatibility?: string;
        runtime_mismatches?: string[];
        runtime_compatibility_detail?: string | null;
        integrity_ok?: boolean;
        compatible_for_resume?: boolean;
        compatible_for_mixed_env_resume?: boolean;
        viewable_readonly?: boolean;
        historical_code_version?: string | null;
        reproducibility_guarantee?: string;
        completed_cells: number;
        partial_cells?: number;
        total_cells: number;
        max_ticks: number;
        evidence_level?: string | null;
        error?: string | null;
        updated_at: number;
        manifest_path: string;
      }[]
    >("/api/experiments/ablation/studies"),
  resumeAblationStudy: (studyId: string, allowMixedEnvironment = false) =>
    req<{ job_id: string; study_id: string; status: string }>(
      `/api/experiments/ablation/studies/${encodeURIComponent(studyId)}/resume${
        allowMixedEnvironment ? "?allow_mixed_environment=true" : ""
      }`,
      { method: "POST" }
    ),
  getAblationStudyResult: (studyId: string) =>
    req<Record<string, unknown>>(
      `/api/experiments/ablation/studies/${encodeURIComponent(studyId)}/result`
    ),
  ablationStudyCsvUrl: (studyId: string | undefined, kind: "raw" | "summary") =>
    studyId
      ? `/api/experiments/ablation/studies/${encodeURIComponent(studyId)}/csv?kind=${kind}`
      : `/api/experiments/ablation/last/csv?kind=${kind}`,
  ablationStudyJsonUrl: (studyId: string | undefined) =>
    studyId
      ? `/api/experiments/ablation/studies/${encodeURIComponent(studyId)}/json`
      : `/api/experiments/ablation/last/json`,
};
