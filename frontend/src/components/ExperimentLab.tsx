import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Beaker,
  CheckCircle2,
  Download,
  FlaskConical,
  History,
  Play,
  Pause,
  Scale,
  Sliders,
  XCircle,
} from "lucide-react";
import { api } from "../api/client";
import { OBSERVER_CHART_CHROME } from "../styles/observerTokens";
import type { ScenarioPreset, SimulationConfig } from "../types/evoworld";

interface ExperimentLabProps {
  onApplyScenarioToLive: (scenarioId: string) => Promise<void>;
  liveConfig: SimulationConfig | null;
}

interface AggStat {
  mean: number;
  std: number;
  ci95?: number;
  min: number;
  max: number;
}

interface BatchResult {
  label: string;
  cancelled?: boolean;
  total_wall_seconds: number;
  aggregated: {
    num_runs: number;
    seeds: number[];
    ticks: number;
    extinction_runs: number;
    final_population: AggStat;
    total_births: AggStat;
    current_max_generation?: AggStat;
    historical_max_generation?: AggStat;
    max_generation: AggStat;
    genetic_diversity: AggStat;
    neural_diversity?: AggStat;
    avg_speed: AggStat;
    avg_body_size: AggStat;
    avg_vision: AggStat;
    avg_disease_resistance: AggStat;
    avg_temp_tolerance: AggStat;
  };
  runs: {
    seed: number;
    final_tick: number;
    final_population: number;
    strain_counts?: Record<string, number>;
    total_births: number;
    total_deaths: number;
    current_max_generation?: number;
    historical_max_generation?: number;
    max_generation: number;
    genetic_diversity: number;
    neural_diversity?: number;
    avg_speed: number;
    avg_body_size: number;
    ticks_per_second: number;
    extinct: boolean;
  }[];
  timeseries_summary: {
    tick: number;
    population_mean: number;
    population_std: number;
    diversity_mean: number;
    speed_mean: number;
    body_size_mean: number;
  }[];
}

interface SweepResult {
  param_path: string;
  values: (number | string | boolean)[];
  seeds: number[];
  ticks: number;
  total_wall_seconds: number;
  points: {
    value: number | string | boolean;
    extinction_runs: number;
    final_population_mean: number;
    final_population_std: number;
    final_population_ci95: number;
    genetic_diversity_mean: number;
    historical_max_gen_mean: number;
    avg_speed_mean: number;
    avg_body_size_mean: number;
  }[];
}

interface CompareResult {
  seeds: number[];
  ticks: number;
  parameter_differences: { parameter: string; value_a: unknown; value_b: unknown }[];
  initialization_parity: {
    seed: number;
    terrain_identical: boolean;
    physical_founders_identical: boolean;
  }[];
  experiment_a: BatchResult;
  experiment_b: BatchResult;
  comparison: Record<
    string,
    {
      a_mean: number;
      a_std: number;
      a_ci95?: number;
      b_mean: number;
      b_std: number;
      b_ci95?: number;
      diff_b_minus_a: number;
    }
  >;
}

export const ExperimentLab: React.FC<ExperimentLabProps> = ({
  onApplyScenarioToLive,
  liveConfig,
}) => {
  const [scenarios, setScenarios] = useState<ScenarioPreset[]>([]);
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>("stable_selection");
  const [ticks, setTicks] = useState<number>(600);
  const [seedsInput, setSeedsInput] = useState<string>("42, 101, 202");
  const [mutationRateOverride, setMutationRateOverride] = useState<number>(0.18);
  const [brainModeOverride, setBrainModeOverride] = useState<"rule_based" | "neural">("rule_based");

  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobProgress, setJobProgress] = useState<{
    completed: number;
    total: number;
    progress: number;
    kind: string;
    status: string;
    details?: {
      campaign_id?: string;
      completed_seeds?: number;
      total_seeds?: number;
      completed_ticks?: number;
      total_ticks?: number;
    };
  } | null>(null);

  const [runningCompare, setRunningCompare] = useState(false);
  const [batchResult, setBatchResult] = useState<BatchResult | null>(null);
  const [sweepResult, setSweepResult] = useState<SweepResult | null>(null);
  const [researchResult, setResearchResult] = useState<Record<string, unknown> | null>(null);
  const [campaigns, setCampaigns] = useState<
    {
      campaign_id: string;
      updated_at: number;
      label: string;
      status: string;
      completed_seeds: number;
      total_seeds: number;
      max_ticks: number;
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
      error: string | null;
    }[]
  >([]);
  const [parallelWorkers, setParallelWorkers] = useState<number>(2);
  const [targetGenLimit, setTargetGenLimit] = useState<string>("");
  const [compareResult, setCompareResult] = useState<CompareResult | null>(null);
  const [historyRows, setHistoryRows] = useState<
    { id: number; kind: string; label: string; ticks: number; num_runs: number; wall_seconds: number }[]
  >([]);

  const [compareMode, setCompareMode] = useState<"mutation" | "brain">("mutation");
  const [sweepParam, setSweepParam] = useState<string>("evolution.mutation_rate");
  const [sweepValuesInput, setSweepValuesInput] = useState<string>("0.04, 0.12, 0.25, 0.45");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // V3.1.3 Controlled Neuroevolution Ablation Study State
  const [ablationSpecs, setAblationSpecs] = useState<{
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
  } | null>(null);
  const [ablationProfile, setAblationProfile] = useState<"smoke" | "pilot" | "full">("pilot");
  const [ablationGroups, setAblationGroups] = useState<string[]>([]);
  const [ablationSeedsInput, setAblationSeedsInput] = useState<string>("42, 101, 202, 303, 404, 505, 606, 707");
  const [ablationTicks, setAblationTicks] = useState<number>(450);
  const [ablationPop, setAblationPop] = useState<number>(56);
  const [ablationBenchmarks, setAblationBenchmarks] = useState<boolean>(true);
  const [ablationResult, setAblationResult] = useState<Record<string, unknown> | null>(null);
  const [ablationStudies, setAblationStudies] = useState<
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
    }[]
  >([]);
  const [pollWarning, setPollWarning] = useState<string | null>(null);
  const [submittingJob, setSubmittingJob] = useState(false);

  const submittingRef = useRef(false);
  const pollSeqRef = useRef(0);
  const latestAppliedPollSeqRef = useRef(0);
  const manualPollTriggerRef = useRef<(() => void) | null>(null);

  const refreshHistory = useCallback(() => {
    api
      .getExperimentHistory()
      .then((rows) => setHistoryRows(rows))
      .catch(() => {});
    if (typeof api.getResearchCampaigns === "function") {
      api
        .getResearchCampaigns()
        .then((rows) => setCampaigns(rows))
        .catch(() => {});
    }
    if (typeof api.listAblationStudies === "function") {
      api
        .listAblationStudies()
        .then((rows) => setAblationStudies(rows))
        .catch(() => {});
    }
  }, []);

  const reattachActiveJob = useCallback(async () => {
    if (typeof api.listJobs !== "function") return;
    try {
      const jobs = await api.listJobs();
      const live = jobs.find((j) =>
        ["queued", "running", "pausing", "paused", "cancelling"].includes(j.status)
      );
      if (live) {
        setActiveJobId(live.job_id);
        setJobProgress({
          completed: live.completed,
          total: live.total,
          progress: live.progress,
          kind: live.kind,
          status: live.status,
          details: live.details as typeof jobProgress extends infer T
            ? T extends { details?: infer D }
              ? D
              : never
            : never,
        });
      }
    } catch {
      // transient outage while checking active jobs
    }
  }, []);

  useEffect(() => {
    api.getScenarios().then((list) => {
      setScenarios(list);
      if (list.length > 0) {
        setMutationRateOverride(list[0].config.evolution.mutation_rate);
        setBrainModeOverride(list[0].config.behavior.brain_mode);
      }
    });
    refreshHistory();
    reattachActiveJob();
    if (typeof api.getAblationSpecs === "function") {
      api
        .getAblationSpecs()
        .then((specs) => {
          setAblationSpecs(specs);
          const prof = specs.profiles?.pilot;
          if (prof) {
            setAblationGroups(prof.group_ids);
            setAblationSeedsInput(prof.seeds.join(", "));
            setAblationTicks(prof.max_ticks);
            setAblationPop(prof.population_size);
          }
        })
        .catch(() => {});
    }
  }, [refreshHistory, reattachActiveJob]);

  // Poll active background job reliably across transient outages, never clearing activeJobId prematurely
  useEffect(() => {
    if (!activeJobId) {
      setPollWarning(null);
      manualPollTriggerRef.current = null;
      return;
    }
    let alive = true;
    let consecutiveErrors = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;
    latestAppliedPollSeqRef.current = pollSeqRef.current;

    const scheduleNext = (delayMs: number) => {
      if (!alive) return;
      if (timer !== null) clearTimeout(timer);
      timer = setTimeout(() => {
        void pollOnce();
      }, delayMs);
    };

    const pollOnce = async () => {
      if (!alive) return;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      const seq = ++pollSeqRef.current;
      try {
        const st = await api.getJobStatus(activeJobId);
        if (!alive || seq < latestAppliedPollSeqRef.current) return;
        latestAppliedPollSeqRef.current = seq;
        const hadErrors = consecutiveErrors > 0;
        consecutiveErrors = 0;
        setPollWarning(null);
        setJobProgress({
          completed: st.completed,
          total: st.total,
          progress: st.progress,
          kind: st.kind,
          status: st.status,
          details: st.details,
        });
        if (st.status === "completed" || st.status === "cancelled") {
          setActiveJobId(null);
          if (st.result) {
            if (st.kind === "batch") setBatchResult(st.result as unknown as BatchResult);
            if (st.kind === "sweep") setSweepResult(st.result as unknown as SweepResult);
            if (st.kind === "research") setResearchResult(st.result);
            if (st.kind === "ablation") setAblationResult(st.result);
          }
          refreshHistory();
          return;
        }
        if (st.status === "failed") {
          setActiveJobId(null);
          setErrorMsg(st.error ?? "Background experiment failed");
          refreshHistory();
          return;
        }
        if (hadErrors) {
          refreshHistory();
        }
        scheduleNext(350);
      } catch (err) {
        if (!alive || seq < latestAppliedPollSeqRef.current) return;
        const msg = err instanceof Error ? err.message : "Failed polling job";
        if (msg.includes("404") || msg.toLowerCase().includes("not found")) {
          // Definitive server-side missing job (e.g. backend restarted cleanly): refresh persisted studies for Resume
          latestAppliedPollSeqRef.current = seq;
          setActiveJobId(null);
          setPollWarning(null);
          setErrorMsg(
            `Job ${activeJobId} is no longer active on the server (server may have restarted). Check Persisted Studies / Campaigns below to resume.`
          );
          refreshHistory();
          void reattachActiveJob();
          return;
        }
        consecutiveErrors += 1;
        const backoffMs = Math.min(5000, 350 * Math.pow(1.4, Math.min(8, consecutiveErrors - 1)));
        setPollWarning(
          `Transient connectivity error polling job ${activeJobId} (attempt ${consecutiveErrors}: ${msg}) — retaining job tracking and retrying...`
        );
        scheduleNext(Math.round(backoffMs));
      }
    };

    const triggerNow = () => {
      void pollOnce();
    };
    manualPollTriggerRef.current = triggerNow;
    window.addEventListener("online", triggerNow);
    void pollOnce();
    return () => {
      alive = false;
      manualPollTriggerRef.current = null;
      window.removeEventListener("online", triggerNow);
      if (timer !== null) clearTimeout(timer);
    };
  }, [activeJobId, refreshHistory, reattachActiveJob]);

  const selectedPreset = scenarios.find((s) => s.id === selectedScenarioId);

  const handleSelectScenario = (id: string) => {
    setSelectedScenarioId(id);
    const p = scenarios.find((s) => s.id === id);
    if (p) {
      setMutationRateOverride(p.config.evolution.mutation_rate);
      setBrainModeOverride(p.config.behavior.brain_mode);
      setTicks(Math.min(1200, p.recommended_ticks));
    }
  };

  const parseSeeds = (): number[] => {
    const parsed = seedsInput
      .split(",")
      .map((s) => parseInt(s.trim(), 10))
      .filter((n) => Number.isFinite(n) && n >= 0);
    return parsed.length > 0 ? parsed.slice(0, 50) : [42, 101, 202];
  };

  const handleRunBatch = async () => {
    if (!selectedPreset || activeJobId || submittingRef.current) return;
    submittingRef.current = true;
    setSubmittingJob(true);
    setErrorMsg(null);
    try {
      const cfg = structuredClone(selectedPreset.config);
      cfg.evolution.mutation_rate = mutationRateOverride;
      cfg.behavior.brain_mode = brainModeOverride;
      const job = await api.submitBatchJob({
        label: selectedPreset.name,
        scenario_id: selectedPreset.id,
        config: cfg,
        ticks,
        seeds: parseSeeds(),
      });
      setJobProgress({
        completed: 0,
        total: parseSeeds().length,
        progress: 0,
        kind: "batch",
        status: "running",
      });
      setActiveJobId(job.job_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to submit batch job");
    } finally {
      submittingRef.current = false;
      setSubmittingJob(false);
    }
  };

  const handleRunSweep = async () => {
    if (!selectedPreset || activeJobId || submittingRef.current) return;
    setErrorMsg(null);
    const values = sweepValuesInput
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n));
    if (values.length < 2) {
      setErrorMsg("Provide at least 2 numeric sweep values separated by commas.");
      return;
    }
    submittingRef.current = true;
    setSubmittingJob(true);
    try {
      const cfg = structuredClone(selectedPreset.config);
      cfg.behavior.brain_mode = brainModeOverride;
      const seeds = parseSeeds().slice(0, 8);
      const job = await api.submitSweepJob({
        label: `Sweep ${sweepParam}`,
        scenario_id: selectedPreset.id,
        config: cfg,
        param_path: sweepParam,
        values,
        ticks,
        seeds,
      });
      setJobProgress({
        completed: 0,
        total: values.length * seeds.length,
        progress: 0,
        kind: "sweep",
        status: "running",
      });
      setActiveJobId(job.job_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to submit sweep job");
    } finally {
      submittingRef.current = false;
      setSubmittingJob(false);
    }
  };

  const handleCancelJob = async () => {
    if (!activeJobId) return;
    await api.cancelJob(activeJobId);
  };

  const handlePauseResumeJob = async () => {
    if (!activeJobId || !jobProgress) return;
    setErrorMsg(null);
    try {
      if (jobProgress.status === "paused" || jobProgress.status === "pausing") {
        await api.resumeJob(activeJobId);
      } else {
        await api.pauseJob(activeJobId);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed updating job state");
    }
  };

  const handleResumeSavedCampaign = async (campaignId: string, allowMixedEnvironment = false) => {
    if (activeJobId) return;
    setErrorMsg(null);
    try {
      const job = await api.resumeResearchCampaign(campaignId, allowMixedEnvironment);
      setJobProgress({
        completed: 0,
        total: 1,
        progress: 0,
        kind: "research",
        status: job.status,
      });
      setActiveJobId(job.job_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to resume interrupted campaign");
    }
  };

  const handleResumeSavedAblationStudy = async (studyId: string, allowMixedEnvironment = false) => {
    if (activeJobId || submittingRef.current) return;
    submittingRef.current = true;
    setSubmittingJob(true);
    setErrorMsg(null);
    try {
      const job = await api.resumeAblationStudy(studyId, allowMixedEnvironment);
      setJobProgress({
        completed: 0,
        total: 1,
        progress: 0,
        kind: "ablation",
        status: job.status,
      });
      setActiveJobId(job.job_id);
      refreshHistory();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to resume persisted ablation study");
    } finally {
      submittingRef.current = false;
      setSubmittingJob(false);
    }
  };

  const handleLoadSavedAblationResult = async (studyId: string) => {
    setErrorMsg(null);
    try {
      const res = await api.getAblationStudyResult(studyId);
      setAblationResult(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed loading persisted study results");
    }
  };

  const handleSelectAblationProfile = (profKey: "smoke" | "pilot" | "full") => {
    setAblationProfile(profKey);
    const p = ablationSpecs?.profiles?.[profKey];
    if (p) {
      setAblationGroups(p.group_ids);
      setAblationSeedsInput(p.seeds.join(", "));
      setAblationTicks(p.max_ticks);
      setAblationPop(p.population_size);
    }
  };

  const handleToggleAblationGroup = (gid: string) => {
    setAblationGroups((prev) =>
      prev.includes(gid) ? prev.filter((x) => x !== gid) : [...prev, gid]
    );
  };

  const handleRunAblationStudy = async () => {
    if (activeJobId || submittingRef.current || ablationGroups.length === 0) return;
    setErrorMsg(null);
    const parsedSeeds = ablationSeedsInput
      .split(",")
      .map((s) => parseInt(s.trim(), 10))
      .filter((n) => Number.isFinite(n) && n >= 0);
    if (parsedSeeds.length === 0 || new Set(parsedSeeds).size !== parsedSeeds.length) {
      setErrorMsg("Provide distinct non-negative paired simulation seeds for the ablation study.");
      return;
    }
    submittingRef.current = true;
    setSubmittingJob(true);
    try {
      const job = await api.submitAblationJob({
        profile: ablationProfile,
        group_ids: ablationGroups,
        seeds: parsedSeeds,
        max_ticks: ablationTicks,
        population_size: ablationPop,
        evaluate_benchmarks: ablationBenchmarks,
        parallel_workers: parallelWorkers,
      });
      setJobProgress({
        completed: 0,
        total: ablationGroups.length * parsedSeeds.length,
        progress: 0,
        kind: "ablation",
        status: job.status,
      });
      setActiveJobId(job.job_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to submit controlled ablation study");
    } finally {
      submittingRef.current = false;
      setSubmittingJob(false);
    }
  };

  const handleRunResearchCampaign = async () => {
    if (!selectedPreset || activeJobId || submittingRef.current) return;
    submittingRef.current = true;
    setSubmittingJob(true);
    setErrorMsg(null);
    try {
      const cfg = structuredClone(selectedPreset.config);
      cfg.evolution.mutation_rate = mutationRateOverride;
      cfg.behavior.brain_mode = brainModeOverride;
      const seeds = parseSeeds();
      const parsedGen = targetGenLimit.trim() ? Number(targetGenLimit.trim()) : null;
      const job = await api.submitResearchJob({
        label: `Research: ${selectedPreset.name}`,
        scenario_id: selectedPreset.id,
        config: cfg,
        seeds,
        max_ticks: ticks,
        target_generation: parsedGen !== null && parsedGen >= 2 ? parsedGen : null,
        parallel_workers: parallelWorkers,
        checkpoint_interval: 500,
        evaluate_benchmarks: brainModeOverride === "neural",
      });
      setJobProgress({
        completed: 0,
        total: seeds.length,
        progress: 0,
        kind: "research",
        status: "running",
      });
      setActiveJobId(job.job_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to start research campaign");
    } finally {
      submittingRef.current = false;
      setSubmittingJob(false);
    }
  };

  const handleRunCompare = async () => {
    const baseCfg = structuredClone(selectedPreset?.config ?? liveConfig);
    if (!baseCfg) return;
    setErrorMsg(null);
    setRunningCompare(true);
    try {
      const cfgA = structuredClone(baseCfg);
      const cfgB = structuredClone(baseCfg);
      let labelA = "Control (A)";
      let labelB = "Treatment (B)";
      if (compareMode === "mutation") {
        cfgA.evolution.mutation_rate = 0.05;
        cfgB.evolution.mutation_rate = 0.45;
        labelA = "Low Mutation (0.05)";
        labelB = "High Mutation (0.45)";
      } else {
        cfgA.behavior.brain_mode = "rule_based";
        cfgB.behavior.brain_mode = "neural";
        labelA = "Rule-Based Behavior";
        labelB = "Evolved Neural Brains";
      }
      const mode = selectedPreset?.custom_founders_mode ?? null;
      const res = (await api.compareExperiments({
        label_a: labelA,
        label_b: labelB,
        config_a: cfgA,
        config_b: cfgB,
        custom_founders_mode_a: mode,
        custom_founders_mode_b: mode,
        ticks,
        seeds: parseSeeds(),
      })) as unknown as CompareResult;
      setCompareResult(res);
      refreshHistory();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Comparison failed");
    } finally {
      setRunningCompare(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-[#E9E5DF] tracking-wide flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-[#A6192E]" /> Experiment Laboratory
          </h2>
          <p className="text-xs text-[#9A9690]">
            Reproducible multi-seed experiments, parameter sweeps, background progress &amp;
            cancellation, and controlled A/B hypothesis testing.
          </p>
        </div>
        {batchResult && (
          <a
            href="/api/experiments/export/csv"
            className="px-3 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5 text-[#E9E5DF]" /> Export Batch CSV
          </a>
        )}
      </div>

      {errorMsg && (
        <div className="p-3 rounded-[2px] bg-[#1E0A0F] border border-[#A6192E]/70 text-xs text-[#F2B8C0]">
          {errorMsg}
        </div>
      )}
      {pollWarning && (
        <div className="p-2.5 rounded-[2px] bg-[#1A140D] border border-[#B88C54]/50 text-xs text-[#D8B27C] flex flex-wrap items-center justify-between gap-2">
          <span>{pollWarning}</span>
          <button
            type="button"
            onClick={() => manualPollTriggerRef.current?.()}
            className="px-2.5 py-1 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#B88C54]/60 text-[#E9E5DF] text-[11px] font-semibold"
          >
            Retry Now
          </button>
        </div>
      )}

      {/* Active Background Job Progress */}
      {activeJobId && jobProgress && (
        <div className="lab-card p-3 flex flex-wrap items-center justify-between gap-3 border-[#A6192E]/60">
          <div className="flex-1 min-w-[220px] space-y-1">
            <div className="flex justify-between text-xs tabular-nums">
              <span className="text-[#E9E5DF] font-medium uppercase tracking-wide">
                {jobProgress.status} {jobProgress.kind} job
                {jobProgress.details?.total_seeds !== undefined
                  ? ` · ${jobProgress.details.completed_seeds ?? 0}/${jobProgress.details.total_seeds} seeds (${jobProgress.details.completed_ticks ?? jobProgress.completed}/${jobProgress.details.total_ticks ?? jobProgress.total} ticks)`
                  : ` (${jobProgress.completed}/${jobProgress.total})`}
              </span>
              <span className="font-mono text-[#E9E5DF]">
                {Math.round(jobProgress.progress * 100)}%
              </span>
            </div>
            <div className="h-1.5 bg-[#29292E] rounded-[1px] overflow-hidden">
              <div
                className="h-full bg-[#A6192E] transition-all"
                style={{ width: `${Math.round(jobProgress.progress * 100)}%` }}
              />
            </div>
          </div>
          <div className="flex items-center gap-2">
            {(jobProgress.kind === "research" || jobProgress.kind === "ablation") && (
              <button
                type="button"
                disabled={jobProgress.status === "pausing" || jobProgress.status === "cancelling"}
                onClick={handlePauseResumeJob}
                className="px-3 py-1.5 rounded-[2px] bg-[#1A140D] hover:bg-[#241B12] disabled:opacity-50 border border-[#B88C54]/50 text-xs text-[#D8B27C] flex items-center gap-1"
              >
                {jobProgress.status === "paused" ? (
                  <>
                    <Play className="w-3.5 h-3.5" /> Resume
                  </>
                ) : jobProgress.status === "pausing" ? (
                  "Pausing..."
                ) : (
                  <>
                    <Pause className="w-3.5 h-3.5" /> Pause
                  </>
                )}
              </button>
            )}
            <button
              type="button"
              disabled={jobProgress.status === "cancelling"}
              onClick={handleCancelJob}
              className="px-3 py-1.5 rounded-[2px] bg-[#1E0A0F] hover:bg-[#2B1017] disabled:opacity-50 border border-[#A6192E]/70 text-xs text-[#F2B8C0] flex items-center gap-1"
            >
              <XCircle className="w-3.5 h-3.5" /> {jobProgress.status === "cancelling" ? "Cancelling..." : "Cancel"}
            </button>
          </div>
        </div>
      )}

      {/* Scenario Cards + Experiment Controls */}
      {selectedPreset && (
        <div
          data-testid="experiment-protocol-summary"
          className="lab-card p-3.5 border-[#29292E] space-y-2 text-xs"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#29292E] pb-2">
            <div className="flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-[#A6192E]" />
              <span className="font-semibold uppercase tracking-wide text-[#E9E5DF]">
                Experimental Protocol &amp; Epistemic Scope
              </span>
            </div>
            <span
              className={`px-2 py-0.5 rounded-[2px] border font-mono text-[10px] uppercase ${
                parseSeeds().length >= 20
                  ? "bg-[#16161B] border-[#E9E5DF]/50 text-[#E9E5DF]"
                  : "bg-[#11090C] border-[#A6192E]/70 text-[#E9E5DF]"
              }`}
            >
              {parseSeeds().length >= 20
                ? `Multi-Seed Study (n=${parseSeeds().length} seeds)`
                : `Exploratory Pilot (n=${parseSeeds().length} < 20 seeds)`}
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5 text-[11px]">
            <div className="lab-panel p-2.5 space-y-1">
              <div className="text-[10px] font-mono uppercase text-[#9A9690]">
                Research Question &amp; Hypothesis
              </div>
              <div className="text-[#E9E5DF] font-medium">{selectedPreset.name}</div>
              <p className="text-[#9A9690] leading-relaxed">{selectedPreset.hypothesis}</p>
            </div>
            <div className="lab-panel p-2.5 space-y-1 font-mono text-[11px]">
              <div className="text-[10px] uppercase text-[#9A9690]">
                Scheduled Design &amp; Controls
              </div>
              <div>
                Paired Seeds: <span className="text-[#E9E5DF]">{parseSeeds().join(", ")}</span> (n=
                {parseSeeds().length})
              </div>
              <div>
                Horizon: <span className="text-[#E9E5DF]">{ticks} ticks</span> · Workers:{" "}
                <span className="text-[#E9E5DF]">{parallelWorkers}</span>
              </div>
              <div>
                Controller: <span className="text-[#E9E5DF]">{brainModeOverride}</span> · Mut Rate:{" "}
                <span className="text-[#E9E5DF]">{mutationRateOverride.toFixed(2)}</span>
              </div>
            </div>
            <div className="lab-panel p-2.5 space-y-1 text-[#9A9690]">
              <div className="text-[10px] font-mono uppercase text-[#9A9690]">
                Statistical &amp; Confounder Boundaries
              </div>
              <p className="leading-relaxed">
                Each integer seed is one independent experimental unit. Topology-changing signaling
                contrasts require matched core neural weights (<code className="text-[#E9E5DF]">run_matched_comm_pilot.py</code>)
                so Tick-0 core networks are identical across silent, emit-cost, and full-signaling arms.
              </p>
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lab-card p-4 lg:col-span-2 space-y-2.5">
          <h3 className="text-sm font-semibold text-[#E9E5DF]">Scientific Scenario Presets</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {scenarios.map((sc) => {
              const active = sc.id === selectedScenarioId;
              return (
                <button
                  key={sc.id}
                  type="button"
                  onClick={() => handleSelectScenario(sc.id)}
                  className={`text-left p-2.5 rounded-[2px] border transition ${
                    active
                      ? "bg-[#16161B] border-[#A6192E] text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:border-[#3A3A42] hover:text-[#E9E5DF]"
                  }`}
                >
                  <div className={`text-xs font-semibold ${active ? "text-[#E9E5DF]" : "text-[#E9E5DF]/90"}`}>
                    {sc.name}
                  </div>
                  <div className="text-[11px] text-[#9A9690] mt-0.5 line-clamp-2">
                    {sc.description}
                  </div>
                </button>
              );
            })}
          </div>
          {selectedPreset && (
            <div className="lab-panel p-3 text-xs space-y-1">
              <div className="text-[#A6192E] font-semibold uppercase tracking-wider text-[10px]">
                Experimental Hypothesis
              </div>
              <p className="text-[#E9E5DF]/90">{selectedPreset.hypothesis}</p>
            </div>
          )}
        </div>

        <div className="lab-card p-4 space-y-3">
          <h3 className="text-sm font-semibold text-[#E9E5DF]">Batch Run Configuration</h3>
          <div className="space-y-2.5 text-xs">
            <label className="block">
              <span className="text-[#9A9690]">Simulation Duration (ticks)</span>
              <input
                type="number"
                min={50}
                max={15000}
                value={ticks}
                onChange={(e) => setTicks(Number(e.target.value))}
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2.5 py-1.5 font-mono tabular-nums text-[#E9E5DF]"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Random Seeds (comma-separated)</span>
              <input
                type="text"
                value={seedsInput}
                onChange={(e) => setSeedsInput(e.target.value)}
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2.5 py-1.5 font-mono text-[#E9E5DF]"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">
                Mutation Rate:{" "}
                <span className="font-mono tabular-nums text-[#E9E5DF]">{mutationRateOverride.toFixed(2)}</span>
              </span>
              <input
                type="range"
                min={0}
                max={0.8}
                step={0.02}
                value={mutationRateOverride}
                onChange={(e) => setMutationRateOverride(Number(e.target.value))}
                className="mt-1 w-full accent-[#A6192E]"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Behavior Architecture</span>
              <select
                value={brainModeOverride}
                onChange={(e) => setBrainModeOverride(e.target.value as "rule_based" | "neural")}
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2.5 py-1.5 text-[#E9E5DF]"
              >
                <option value="rule_based">Rule-Based Sensory System</option>
                <option value="neural">Evolved NumPy Neural Brain (18-12-6)</option>
              </select>
            </label>
            <div className="grid grid-cols-2 gap-2">
              <label className="block">
                <span className="text-[#9A9690]">Parallel Workers</span>
                <input
                  type="number"
                  min={1}
                  max={16}
                  value={parallelWorkers}
                  onChange={(e) => setParallelWorkers(Number(e.target.value))}
                  className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono tabular-nums text-[#E9E5DF]"
                />
              </label>
              <label className="block">
                <span className="text-[#9A9690]">Target Gen (opt)</span>
                <input
                  type="number"
                  min={2}
                  placeholder="none"
                  value={targetGenLimit}
                  onChange={(e) => setTargetGenLimit(e.target.value)}
                  className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono tabular-nums text-[#E9E5DF]"
                />
              </label>
            </div>
          </div>

          <div className="space-y-2 pt-2">
            <button
              type="button"
              disabled={Boolean(activeJobId)}
              onClick={handleRunBatch}
              className="w-full py-2 rounded-[2px] bg-[#E9E5DF] hover:bg-white disabled:opacity-50 text-[#09090B] font-semibold text-xs flex items-center justify-center gap-1.5"
            >
              <Beaker className="w-4 h-4" />
              {activeJobId ? "Job In Progress..." : "Run Multi-Seed Batch"}
            </button>
            <button
              type="button"
              disabled={Boolean(activeJobId)}
              onClick={handleRunResearchCampaign}
              className="w-full py-2 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#E9E5DF]/40 disabled:opacity-50 text-[#E9E5DF] font-semibold text-xs flex items-center justify-center gap-1.5"
            >
              <Sliders className="w-3.5 h-3.5 text-[#A6192E]" /> Parallel Research Campaign
            </button>
            <button
              type="button"
              onClick={() => onApplyScenarioToLive(selectedScenarioId)}
              className="w-full py-2 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] text-[#E9E5DF] text-xs flex items-center justify-center gap-1.5"
            >
              <Play className="w-3.5 h-3.5 text-[#A6192E]" /> Load Into Live World
            </button>
          </div>
        </div>
      </div>

      {/* Batch Experiment Results */}
      {batchResult && (
        <div className="lab-card p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[#E9E5DF]">
                Batch Results: {batchResult.label}
              </h3>
              <p className="text-xs text-[#9A9690] tabular-nums">
                Runs: {batchResult.aggregated.num_runs} seeds ({batchResult.aggregated.seeds.join(", ")}) ·{" "}
                {batchResult.aggregated.ticks} ticks · Completed in {batchResult.total_wall_seconds}s ·
                Extinctions: {batchResult.aggregated.extinction_runs}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
            <div className="lab-panel p-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Final Pop (Mean ± Std · 95% CI)</div>
              <div className="font-mono tabular-nums text-sm text-[#E9E5DF]">
                {batchResult.aggregated.final_population.mean.toFixed(1)} ±{" "}
                {batchResult.aggregated.final_population.std.toFixed(1)}{" "}
                {batchResult.aggregated.final_population.ci95 != null
                  ? `(CI ±${batchResult.aggregated.final_population.ci95.toFixed(1)})`
                  : "(CI N/A, n=1)"}
              </div>
            </div>
            <div className="lab-panel p-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Hist Max Gen (Mean ± Std)</div>
              <div className="font-mono tabular-nums text-sm text-[#E9E5DF]">
                {batchResult.aggregated.max_generation.mean.toFixed(1)} ±{" "}
                {batchResult.aggregated.max_generation.std.toFixed(1)}
              </div>
            </div>
            <div className="lab-panel p-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Diversity (Mean ± Std)</div>
              <div className="font-mono tabular-nums text-sm text-[#E9E5DF]">
                {batchResult.aggregated.genetic_diversity.mean.toFixed(3)} ±{" "}
                {batchResult.aggregated.genetic_diversity.std.toFixed(3)}
              </div>
            </div>
            <div className="lab-panel p-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Avg Speed (Mean ± Std)</div>
              <div className="font-mono tabular-nums text-sm text-[#B8A58B]">
                {batchResult.aggregated.avg_speed.mean.toFixed(2)} ±{" "}
                {batchResult.aggregated.avg_speed.std.toFixed(2)}
              </div>
            </div>
          </div>

          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={batchResult.timeseries_summary}>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis dataKey="tick" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line isAnimationActive={false} type="monotone" dataKey="population_mean" stroke="#E9E5DF" dot={false} strokeWidth={2} name="Mean Population" />
                <Line isAnimationActive={false} type="monotone" dataKey="population_std" stroke="#9A9690" dot={false} strokeDasharray="4 4" name="Pop Std Across Seeds" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Parameter Sensitivity Sweep */}
      <div className="lab-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#E9E5DF] flex items-center gap-1.5">
              <Sliders className="w-4 h-4 text-[#A6192E]" /> Parameter Sensitivity Sweep
            </h3>
            <p className="text-xs text-[#9A9690]">
              Sweep a parameter across multiple values with multi-seed replication.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              value={sweepParam}
              onChange={(e) => {
                const val = e.target.value;
                setSweepParam(val);
                if (val === "evolution.mutation_rate") setSweepValuesInput("0.04, 0.12, 0.25, 0.45");
                if (val === "world.food_regeneration_rate") setSweepValuesInput("1.0, 2.0, 3.0, 4.5");
                if (val === "environment.base_temperature") setSweepValuesInput("8, 16, 24, 34");
              }}
              className="bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1.5 text-[#E9E5DF]"
            >
              <option value="evolution.mutation_rate">evolution.mutation_rate</option>
              <option value="world.food_regeneration_rate">world.food_regeneration_rate</option>
              <option value="environment.base_temperature">environment.base_temperature</option>
            </select>
            <input
              type="text"
              value={sweepValuesInput}
              onChange={(e) => setSweepValuesInput(e.target.value)}
              className="bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1.5 font-mono w-44 text-[#E9E5DF]"
            />
            <button
              type="button"
              disabled={Boolean(activeJobId)}
              onClick={handleRunSweep}
              className="px-3 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#E9E5DF]/50 disabled:opacity-50 text-[#E9E5DF] font-semibold"
            >
              Run Sweep
            </button>
          </div>
        </div>

        {sweepResult && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pt-2">
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={sweepResult.points}>
                  <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                  <XAxis dataKey="value" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                  <YAxis yAxisId="pop" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                  <YAxis yAxisId="div" orientation="right" domain={[0, 1]} stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                  <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line isAnimationActive={false} yAxisId="pop" type="monotone" dataKey="final_population_mean" stroke="#14b8a6" strokeWidth={2} name="Final Pop Mean" />
                  <Line isAnimationActive={false} yAxisId="div" type="monotone" dataKey="genetic_diversity_mean" stroke="#a78bfa" strokeWidth={2} name="Diversity Mean" />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left font-mono tabular-nums">
                <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px]">
                  <tr>
                    <th className="py-1.5 px-2">{sweepResult.param_path}</th>
                    <th className="py-1.5 px-2">Pop (Mean ± CI95)</th>
                    <th className="py-1.5 px-2">Diversity</th>
                    <th className="py-1.5 px-2">Extinct</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#29292E]/70">
                  {sweepResult.points.map((pt, i) => (
                    <tr key={i} className="hover:bg-[#16161B]">
                      <td className="py-1.5 px-2 text-[#E9E5DF]">{String(pt.value)}</td>
                      <td className="py-1.5 px-2">
                        {pt.final_population_mean.toFixed(1)}{" "}
                        {pt.final_population_ci95 != null
                          ? `± ${pt.final_population_ci95.toFixed(1)}`
                          : "(n=1)"}
                      </td>
                      <td className="py-1.5 px-2">{pt.genetic_diversity_mean.toFixed(3)}</td>
                      <td className="py-1.5 px-2 text-[#A6192E]">{pt.extinction_runs}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Controlled A/B Experiment Comparison */}
      <div className="lab-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#E9E5DF] flex items-center gap-1.5">
              <Scale className="w-4 h-4 text-[#A6192E]" /> Controlled A/B Comparison
            </h3>
            <p className="text-xs text-[#9A9690]">
              Isolated RNG streams guarantee bit-identical terrain and initial physical genomes across seeds.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={compareMode}
              onChange={(e) => setCompareMode(e.target.value as "mutation" | "brain")}
              className="bg-[#09090B] border border-[#29292E] rounded-[2px] px-2.5 py-1.5 text-xs text-[#E9E5DF]"
            >
              <option value="mutation">Low (0.05) vs High (0.45) Mutation</option>
              <option value="brain">Rule-Based vs Evolved Neural Brain</option>
            </select>
            <button
              type="button"
              disabled={runningCompare}
              onClick={handleRunCompare}
              className="px-3 py-1.5 rounded-[2px] bg-[#E9E5DF] hover:bg-white disabled:opacity-50 text-[#09090B] font-semibold text-xs"
            >
              {runningCompare ? "Comparing..." : "Run A/B Comparison"}
            </button>
          </div>
        </div>

        {compareResult && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              {compareResult.initialization_parity.map((p) => (
                <span
                  key={p.seed}
                  className="px-2 py-1 rounded-[2px] bg-[#16161B] border border-[#E9E5DF]/40 text-[#E9E5DF] flex items-center gap-1 font-mono tabular-nums"
                >
                  <CheckCircle2 className="w-3 h-3 text-[#E9E5DF]" /> Seed {p.seed}:{" "}
                  {p.physical_founders_identical && p.terrain_identical
                    ? "Exact Initial Parity"
                    : "Modified"}
                </span>
              ))}
              {compareResult.parameter_differences.map((d) => (
                <span
                  key={d.parameter}
                  className="px-2 py-1 rounded-[2px] bg-[#09090B] border border-[#29292E] text-[#9A9690] font-mono"
                >
                  Δ {d.parameter}: {String(d.value_a)} &rarr; {String(d.value_b)}
                </span>
              ))}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px]">
                  <tr>
                    <th className="py-1.5 px-2">
                      Metric ({compareResult.seeds.length} seeds, {compareResult.ticks} ticks)
                    </th>
                    <th className="py-1.5 px-2">{compareResult.experiment_a.label}</th>
                    <th className="py-1.5 px-2">{compareResult.experiment_b.label}</th>
                    <th className="py-1.5 px-2">Delta (B − A)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#29292E]/70 font-mono tabular-nums">
                  {Object.entries(compareResult.comparison).map(([metric, row]) => (
                    <tr key={metric} className="hover:bg-[#16161B]">
                      <td className="py-1.5 px-2 text-[#E9E5DF]">{metric}</td>
                      <td className="py-1.5 px-2">
                        {row.a_mean.toFixed(3)} ± {row.a_std.toFixed(3)}
                      </td>
                      <td className="py-1.5 px-2">
                        {row.b_mean.toFixed(3)} ± {row.b_std.toFixed(3)}
                      </td>
                      <td
                        className={`py-1.5 px-2 ${
                          row.diff_b_minus_a >= 0 ? "text-[#E9E5DF]" : "text-[#A6192E]"
                        }`}
                      >
                        {row.diff_b_minus_a >= 0 ? "+" : ""}
                        {row.diff_b_minus_a.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Controlled Neuroevolution Ablation Study (Groups A-F, Controls & Factorial) */}
      <div className="lab-card p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#E9E5DF] flex items-center gap-1.5">
              <FlaskConical className="w-4 h-4 text-[#A6192E]" /> Controlled Neuroevolution Ablation Study (A–F &amp; Controls)
            </h3>
            <p className="text-xs text-[#9A9690]">
              Paired-seed ablation ladder isolating initialization, hidden recurrence, internal memory, connection evolution, 24-input sensing, and mutation-frozen controls. No online synaptic learning occurs within lifetimes.
            </p>
          </div>
          <div className="flex items-center gap-1.5 text-xs">
            {(["smoke", "pilot", "full"] as const).map((pKey) => (
              <button
                key={pKey}
                type="button"
                onClick={() => handleSelectAblationProfile(pKey)}
                className={`px-2.5 py-1 rounded-[2px] border capitalize transition ${
                  ablationProfile === pKey
                    ? "bg-[#16161B] border-[#A6192E] text-[#E9E5DF] font-semibold"
                    : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                }`}
              >
                {pKey === "smoke" ? "Smoke (2)" : pKey === "pilot" ? "Pilot (8)" : "Full (20)"}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-4 gap-2.5 text-xs">
          <label className="block sm:col-span-2">
            <span className="text-[#9A9690]">Paired Seeds (comma-separated)</span>
            <input
              type="text"
              value={ablationSeedsInput}
              onChange={(e) => setAblationSeedsInput(e.target.value)}
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2.5 py-1.5 font-mono text-[#E9E5DF]"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Duration (ticks)</span>
            <input
              type="number"
              min={20}
              max={10000}
              value={ablationTicks}
              onChange={(e) => setAblationTicks(Math.max(20, Number(e.target.value) || 20))}
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2.5 py-1.5 font-mono tabular-nums text-[#E9E5DF]"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Initial Pop Size</span>
            <input
              type="number"
              min={12}
              max={500}
              value={ablationPop}
              onChange={(e) => setAblationPop(Math.max(12, Number(e.target.value) || 12))}
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2.5 py-1.5 font-mono tabular-nums text-[#E9E5DF]"
            />
          </label>
        </div>

        {ablationSpecs && (
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#9A9690]">
              <span>Selected Conditions ({ablationGroups.length})</span>
              <label className="flex items-center gap-1.5 text-[#E9E5DF] cursor-pointer">
                <input
                  type="checkbox"
                  checked={ablationBenchmarks}
                  onChange={(e) => setAblationBenchmarks(e.target.checked)}
                />
                Include Early vs Late Independent Arena Benchmarks
              </label>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {Object.values(ablationSpecs.groups).map((g) => {
                const active = ablationGroups.includes(g.group_id);
                return (
                  <button
                    key={g.group_id}
                    type="button"
                    title={`${g.name}: ${g.description}`}
                    onClick={() => handleToggleAblationGroup(g.group_id)}
                    className={`px-2 py-1 rounded-[2px] text-[11px] font-mono border transition ${
                      active
                        ? g.category === "core"
                          ? "bg-[#16161B] border-[#E9E5DF]/70 text-[#E9E5DF]"
                          : g.category === "control"
                          ? "bg-[#1A140D] border-[#B88C54]/70 text-[#D8B27C]"
                          : "bg-[#16161B] border-[#A6192E]/80 text-[#E9E5DF]"
                        : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                    }`}
                  >
                    {g.short_label} · {g.name.replace(/^(Control: |Factorial: )/, "")}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            disabled={Boolean(activeJobId) || submittingJob || ablationGroups.length === 0}
            onClick={handleRunAblationStudy}
            className="px-4 py-2 rounded-[2px] bg-[#E9E5DF] hover:bg-white disabled:opacity-50 text-[#09090B] font-semibold text-xs flex items-center gap-1.5"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            {activeJobId || submittingJob ? "Study Job Active..." : `Run Controlled Ablation (${ablationProfile})`}
          </button>

          {ablationResult && (() => {
            const sid = ablationResult.study_id ? String(ablationResult.study_id) : undefined;
            const rawHref = typeof api.ablationStudyCsvUrl === "function" ? api.ablationStudyCsvUrl(sid, "raw") : "/api/experiments/ablation/last/csv?kind=raw";
            const sumHref = typeof api.ablationStudyCsvUrl === "function" ? api.ablationStudyCsvUrl(sid, "summary") : "/api/experiments/ablation/last/csv?kind=summary";
            const jsonHref = typeof api.ablationStudyJsonUrl === "function" ? api.ablationStudyJsonUrl(sid) : "/api/experiments/ablation/last/json";
            return (
              <div className="flex flex-wrap gap-2 text-xs">
                <a
                  href={rawHref}
                  className="px-2.5 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-[#E9E5DF] flex items-center gap-1"
                >
                  <Download className="w-3 h-3" /> Raw Seed CSV
                </a>
                <a
                  href={sumHref}
                  className="px-2.5 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-[#E9E5DF] flex items-center gap-1"
                >
                  <Download className="w-3 h-3" /> Summary CSV
                </a>
                <a
                  href={jsonHref}
                  className="px-2.5 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-[#E9E5DF] flex items-center gap-1"
                >
                  <Download className="w-3 h-3 text-[#A6192E]" /> Study JSON
                </a>
              </div>
            );
          })()}
        </div>

        {ablationStudies.length > 0 && (
          <div className="lab-panel p-3 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-[#E9E5DF]">
                Persisted Ablation Studies ({ablationStudies.length})
              </span>
              <span className="text-[11px] text-[#9A9690]">
                Resume interrupted/crashed runs or inspect study-specific exports
              </span>
            </div>
            <div className="space-y-1.5 max-h-40 overflow-y-auto">
              {ablationStudies.map((st) => {
                const isCorrupted = st.status === "corrupted" || st.integrity_status === "corrupted";
                const isUnknownSource =
                  st.status === "unknown_source_revision" || st.integrity_status === "unknown_source_revision";
                const isUnverifiable =
                  st.status === "legacy_unverifiable" || st.integrity_status === "unverifiable_legacy";
                const isHistoricalReadonly = st.integrity_status === "verified_historical_readonly";
                const isMixedRuntime =
                  st.runtime_compatibility === "mixed_environment_requires_opt_in" &&
                  st.compatible_for_mixed_env_resume === true &&
                  st.status !== "completed" &&
                  !isCorrupted &&
                  !isUnknownSource &&
                  !isUnverifiable &&
                  !isHistoricalReadonly;
                const canLoad = st.viewable_readonly ?? (!isCorrupted && !isUnverifiable && !isUnknownSource);
                const canResume =
                  (st.compatible_for_resume ??
                    (st.status !== "completed" &&
                      !isCorrupted &&
                      !isUnknownSource &&
                      !isUnverifiable &&
                      !isHistoricalReadonly &&
                      !isMixedRuntime)) &&
                  st.status !== "completed" &&
                  !activeJobId &&
                  !submittingJob;
                return (
                  <div
                    key={st.study_id}
                    className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 rounded-[2px] bg-[#09090B] border border-[#29292E] text-[11px] font-mono tabular-nums"
                  >
                    <div className="min-w-0 flex-1">
                      <span className="text-[#E9E5DF] font-semibold">{st.label}</span>
                      <span className="ml-2 text-[#9A9690]">
                        [{st.study_id}] · {st.completed_cells}/{st.total_cells} cells · {st.max_ticks}t ·{" "}
                        <span
                          className={
                            isCorrupted
                              ? "text-[#A6192E]"
                              : isUnknownSource
                              ? "text-[#D8B27C]"
                              : isUnverifiable
                              ? "text-[#D8B27C]"
                              : isHistoricalReadonly
                              ? "text-[#B8A58B]"
                              : st.status === "completed"
                              ? "text-emerald-400"
                              : st.status === "failed"
                              ? "text-[#A6192E]"
                              : "text-[#D8B27C]"
                          }
                        >
                          {st.status}
                          {isHistoricalReadonly
                            ? ` (${st.historical_code_version ?? "historical"} read-only)`
                            : isUnknownSource
                            ? ` (${st.historical_code_version ?? "unrecognized revision"})`
                            : ""}
                        </span>
                        {st.evidence_level ? ` · ${st.evidence_level}` : ""}
                      </span>
                      {st.error && (
                        <div
                          className={`text-[10px] truncate ${
                            isHistoricalReadonly && !isCorrupted && !isUnverifiable && !isUnknownSource
                              ? "text-[#9A9690]"
                              : isUnknownSource
                              ? "text-[#D8B27C]"
                              : "text-[#F2B8C0]"
                          }`}
                        >
                          {st.error}
                        </div>
                      )}
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        disabled={!canLoad}
                        onClick={() => handleLoadSavedAblationResult(st.study_id)}
                        className="px-2 py-1 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] disabled:opacity-40 border border-[#29292E] text-[#E9E5DF]"
                      >
                        Load
                      </button>
                      {st.status !== "completed" &&
                        st.compatible_for_resume !== false &&
                        !isCorrupted &&
                        !isUnknownSource &&
                        !isUnverifiable &&
                        !isHistoricalReadonly &&
                        !isMixedRuntime && (
                        <button
                          type="button"
                          disabled={!canResume}
                          onClick={() => handleResumeSavedAblationStudy(st.study_id, false)}
                          className="px-2 py-1 rounded-[2px] bg-[#1A140D] hover:bg-[#241B12] disabled:opacity-40 border border-[#B88C54]/50 text-[#D8B27C] flex items-center gap-1"
                        >
                          <Play className="w-3 h-3" /> Resume
                        </button>
                      )}
                      {isMixedRuntime && (
                        <button
                          type="button"
                          disabled={Boolean(activeJobId) || submittingJob}
                          title={st.runtime_compatibility_detail ?? "Runtime mismatch: explicit non-bit-identical opt-in"}
                          onClick={() => handleResumeSavedAblationStudy(st.study_id, true)}
                          className="px-2 py-1 rounded-[2px] bg-[#1A140D] hover:bg-[#241B12] disabled:opacity-40 border border-[#B88C54]/50 text-[#D8B27C] flex items-center gap-1"
                        >
                          <Play className="w-3 h-3" /> Resume (Mixed Env)
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {ablationResult && (
          <div className="space-y-4 pt-2 border-t border-[#29292E]">
            <div className="p-2.5 rounded-[2px] bg-[#1A140D] border border-[#B88C54]/45 text-[11px] text-[#D8B27C] flex flex-wrap items-center justify-between gap-2">
              <div className="space-y-0.5">
                <div>
                  <span className="inline-block mr-2 px-1.5 py-0.5 rounded-[2px] bg-[#09090B] border border-[#29292E] font-mono text-[10px] text-[#E9E5DF]">
                    Evidence: {String(ablationResult.evidence_level ?? "unspecified")}
                  </span>
                  {Boolean(ablationResult.historical_readonly) && (
                    <span className="inline-block mr-2 px-1.5 py-0.5 rounded-[2px] bg-[#16161B] border border-[#29292E] font-mono text-[10px] text-[#B8A58B]">
                      Historical {String(ablationResult.historical_code_version ?? "")} (Read-Only · Resume Blocked)
                    </span>
                  )}
                  <span>
                    {ablationResult.historical_compatibility_notice
                      ? `${String(ablationResult.historical_compatibility_notice)} `
                      : ""}
                    {String(ablationResult.interpretation_warning ?? "")}
                  </span>
                </div>
              </div>
              <span className="font-mono tabular-nums text-[#E9E5DF]">
                Paired Init Parity: {ablationResult.paired_initialization_verified ? "Verified" : "Mismatch"} ·{" "}
                {String(ablationResult.completed_runs)}/{String(ablationResult.scheduled_runs)} runs ({String(ablationResult.wall_seconds)}s)
              </span>
            </div>

            {(() => {
              const order = (ablationResult.group_order as string[] | undefined) ?? [];
              const summaries = (ablationResult.group_summaries as Record<string, Record<string, unknown>> | undefined) ?? {};
              const chartRows = order.map((gid) => {
                const gs = summaries[gid] ?? {};
                const fp = (gs.final_population as Record<string, number | null> | undefined) ?? {};
                const lc = (gs.late_composite_score as Record<string, number | null> | undefined) ?? {};
                const lu = (gs.late_unseen_score as Record<string, number | null> | undefined) ?? {};
                return {
                  label: String(gs.short_label ?? gid),
                  final_pop: fp.mean ?? 0,
                  late_composite: lc.mean != null ? Number((lc.mean * 100).toFixed(1)) : 0,
                  late_unseen: lu.mean != null ? Number((lu.mean * 100).toFixed(1)) : 0,
                };
              });
              const pairs = (ablationResult.paired_comparisons as Record<string, unknown>[] | undefined) ?? [];
              return (
                <>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartRows}>
                        <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                        <XAxis dataKey="label" stroke={OBSERVER_CHART_CHROME.axisStroke} tick={{ fontSize: 10 }} />
                        <YAxis stroke={OBSERVER_CHART_CHROME.axisStroke} tick={{ fontSize: 10 }} />
                        <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Bar dataKey="final_pop" name="Mean Final Pop" fill="#14b8a6" />
                        <Bar dataKey="late_composite" name="Late Arena Composite (x100)" fill="#10b981" />
                        <Bar dataKey="late_unseen" name="Late Unseen OOD (x100)" fill="#f59e0b" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-[11px] font-mono tabular-nums text-left">
                      <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px]">
                        <tr>
                          <th className="py-1.5 px-2">Group</th>
                          <th className="py-1.5 px-2">n (Extinct)</th>
                          <th className="py-1.5 px-2">Final Pop Mean (Med · 95% CI)</th>
                          <th className="py-1.5 px-2">Max Gen</th>
                          <th className="py-1.5 px-2">Beh Entropy</th>
                          <th className="py-1.5 px-2">Early→Late Comp</th>
                          <th className="py-1.5 px-2">Late Unseen</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#29292E]/70">
                        {order.map((gid) => {
                          const gs = summaries[gid] ?? {};
                          const fp = (gs.final_population as Record<string, number | null>) ?? {};
                          const mg = (gs.historical_max_generation as Record<string, number | null>) ?? {};
                          const be = (gs.behavioral_entropy as Record<string, number | null>) ?? {};
                          const ec = (gs.early_composite_score as Record<string, number | null>) ?? {};
                          const lc = (gs.late_composite_score as Record<string, number | null>) ?? {};
                          const dc = (gs.composite_improvement_delta as Record<string, number | null>) ?? {};
                          const lu = (gs.late_unseen_score as Record<string, number | null>) ?? {};
                          return (
                            <tr key={gid} className="hover:bg-[#16161B]">
                              <td className="py-1.5 px-2 text-[#E9E5DF]">{String(gs.short_label)} · {String(gs.name)}</td>
                              <td className="py-1.5 px-2">
                                {String(gs.n_completed)}/{String(gs.n_scheduled)} ({String(gs.n_extinct)} ext)
                              </td>
                              <td className="py-1.5 px-2">
                                {fp.mean != null ? fp.mean.toFixed(1) : "N/A"} (med {fp.median != null ? fp.median.toFixed(1) : "N/A"} · {fp.ci95 != null ? `±${fp.ci95.toFixed(1)}` : "CI n<2"})
                              </td>
                              <td className="py-1.5 px-2">{mg.mean != null ? mg.mean.toFixed(2) : "N/A"}</td>
                              <td className="py-1.5 px-2">{be.mean != null ? be.mean.toFixed(3) : "N/A"}</td>
                              <td className="py-1.5 px-2">
                                {ec.mean != null ? ec.mean.toFixed(3) : "—"} → {lc.mean != null ? lc.mean.toFixed(3) : "—"}{" "}
                                {dc.mean != null ? `(${dc.mean >= 0 ? "+" : ""}${dc.mean.toFixed(3)})` : ""}
                              </td>
                              <td className="py-1.5 px-2 text-[#B8A58B]">{lu.mean != null ? lu.mean.toFixed(3) : "—"}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>

                  {pairs.length > 0 && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11px] font-mono tabular-nums text-left">
                        <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px]">
                          <tr>
                            <th className="py-1.5 px-2">Paired Seed Contrast</th>
                            <th className="py-1.5 px-2">Pairs</th>
                            <th className="py-1.5 px-2">Δ Pop (95% CI, dz)</th>
                            <th className="py-1.5 px-2">Δ Late Comp (95% CI, dz)</th>
                            <th className="py-1.5 px-2">Δ Unseen OOD (95% CI, dz)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#29292E]/70">
                          {pairs.map((pc) => {
                            const metrics = (pc.metrics as Record<string, Record<string, number | null>>) ?? {};
                            const mp = metrics.final_population ?? {};
                            const mc = metrics.late_composite_score ?? {};
                            const mu = metrics.late_unseen_score ?? {};
                            const fmt = (m: Record<string, number | null>) =>
                              `${m.mean_diff != null ? (m.mean_diff >= 0 ? "+" : "") + m.mean_diff.toFixed(2) : "—"} (${
                                m.ci95 != null ? `±${m.ci95.toFixed(2)}` : "CI n<2"
                              }, dz=${m.cohens_dz != null ? m.cohens_dz.toFixed(2) : "—"})`;
                            return (
                              <tr key={String(pc.contrast)} className="hover:bg-[#16161B]">
                                <td className="py-1 px-2 text-[#E9E5DF]">{String(pc.contrast)}</td>
                                <td className="py-1 px-2">{String(pc.n_paired_seeds)}</td>
                                <td className="py-1 px-2 text-[#E9E5DF]">{fmt(mp)}</td>
                                <td className="py-1 px-2 text-[#E9E5DF]">{fmt(mc)}</td>
                                <td className="py-1 px-2 text-[#B8A58B]">{fmt(mu)}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              );
            })()}
          </div>
        )}
      </div>

      {/* Automated Parallel Research Campaign Summary */}
      {researchResult && (
        <div className="lab-card p-4 space-y-3 border-[#E9E5DF]/40">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[#E9E5DF]">
                {String(researchResult.label ?? "Research Campaign")}{" "}
                <span className="text-xs font-mono text-[#9A9690]">
                  [{String(researchResult.status ?? (researchResult.cancelled ? "cancelled" : "completed"))}]
                </span>
              </h3>
              <p className="text-[11px] font-mono tabular-nums text-[#9A9690]">
                Backend: {String((researchResult.resources as Record<string, unknown>)?.backend)} | Wall:{" "}
                {String((researchResult.resources as Record<string, unknown>)?.wall_seconds)}s | Parent/Worker CPU:{" "}
                {String((researchResult.resources as Record<string, unknown>)?.parent_cpu_seconds ?? 0)}s /{" "}
                {String((researchResult.resources as Record<string, unknown>)?.worker_cpu_seconds ?? 0)}s | Tree Peak RSS:{" "}
                {(researchResult.resources as Record<string, unknown>)?.peak_process_tree_rss_mb != null
                  ? `${String((researchResult.resources as Record<string, unknown>)?.peak_process_tree_rss_mb)} MB`
                  : "Unavailable"}{" "}
                | Ticks: {String((researchResult.resources as Record<string, unknown>)?.total_simulated_ticks ?? 0)} | TPS:{" "}
                {String((researchResult.resources as Record<string, unknown>)?.aggregate_ticks_per_second ?? 0)}
              </p>
              {Array.isArray(researchResult.partial_runs) && researchResult.partial_runs.length > 0 && (
                <p className="text-[11px] text-[#D8B27C] mt-1">
                  Preserved {Array.isArray(researchResult.runs) ? researchResult.runs.length : 0} completed seed(s) and{" "}
                  {researchResult.partial_runs.length} interrupted seed checkpoint(s). Resume campaign below to finish cleanly.
                </p>
              )}
            </div>
            <a
              href="/api/research/last/csv"
              className="px-3 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" /> Export Research CSV
            </a>
          </div>
        </div>
      )}

      {/* Resumable & Saved Research Campaigns (Persistent Across Restarts) */}
      {campaigns.length > 0 && (
        <div className="lab-card p-4 space-y-2">
          <h3 className="text-sm font-semibold text-[#E9E5DF] flex items-center gap-1.5">
            <Sliders className="w-4 h-4 text-[#A6192E]" /> Research Campaigns &amp; Recovery Manifests
          </h3>
          <div className="overflow-x-auto max-h-44">
            <table className="w-full text-xs text-left font-mono tabular-nums">
              <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px]">
                <tr>
                  <th className="py-1.5 px-2">Campaign ID</th>
                  <th className="py-1.5 px-2">Label</th>
                  <th className="py-1.5 px-2">Status</th>
                  <th className="py-1.5 px-2">Seeds</th>
                  <th className="py-1.5 px-2 text-right">Recovery</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#29292E]/70">
                {campaigns.slice(0, 10).map((c) => {
                  const isBlocked =
                    c.status === "corrupted" ||
                    c.status === "missing_manifest" ||
                    c.status === "legacy_unverifiable" ||
                    c.status === "unknown_source_revision" ||
                    c.integrity_ok === false ||
                    c.compatible_for_resume === false;
                  const canResume = c.status !== "completed" && c.status !== "running" && !isBlocked;
                  const isMixedEnvCampaign =
                    c.status !== "completed" &&
                    c.status !== "running" &&
                    c.integrity_ok !== false &&
                    c.source_compatibility === "current_source" &&
                    c.runtime_compatibility === "mixed_environment_requires_opt_in" &&
                    c.compatible_for_mixed_env_resume === true;
                  return (
                    <tr key={c.campaign_id} className="hover:bg-[#16161B]">
                      <td className="py-1 px-2 text-[#E9E5DF]">{c.campaign_id}</td>
                      <td className="py-1 px-2 font-sans text-[#E9E5DF]">
                        {c.label}
                        {c.integrity_status === "verified_historical_readonly" && (
                          <span className="ml-1.5 text-[10px] text-[#9A9690] font-mono">(read-only)</span>
                        )}
                        {isMixedEnvCampaign && (
                          <span
                            className="ml-1.5 text-[10px] text-[#D8B27C] font-mono"
                            title={c.runtime_compatibility_detail ?? undefined}
                          >
                            (mixed-runtime)
                          </span>
                        )}
                      </td>
                      <td
                        className={`py-1 px-2 uppercase ${
                          c.status === "corrupted" || c.status === "missing_manifest"
                            ? "text-[#A6192E]"
                            : c.status === "unknown_source_revision" || c.status === "legacy_unverifiable"
                            ? "text-[#D8B27C]"
                            : c.status === "completed"
                            ? "text-emerald-400"
                            : "text-[#9A9690]"
                        }`}
                      >
                        {c.status}
                      </td>
                      <td className="py-1 px-2">
                        {c.completed_seeds}/{c.total_seeds}
                      </td>
                      <td className="py-1 px-2 text-right">
                        {canResume ? (
                          <button
                            type="button"
                            disabled={Boolean(activeJobId)}
                            onClick={() => handleResumeSavedCampaign(c.campaign_id, false)}
                            className="px-2 py-0.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] disabled:opacity-40 border border-[#E9E5DF]/50 text-[#E9E5DF]"
                          >
                            Resume
                          </button>
                        ) : isMixedEnvCampaign ? (
                          <button
                            type="button"
                            disabled={Boolean(activeJobId)}
                            title={c.runtime_compatibility_detail ?? "Explicit non-bit-identical opt-in required"}
                            onClick={() => handleResumeSavedCampaign(c.campaign_id, true)}
                            className="px-2 py-0.5 rounded-[2px] bg-[#1A140D] hover:bg-[#241B12] disabled:opacity-40 border border-[#B88C54]/50 text-[#D8B27C]"
                          >
                            Resume (Mixed Env)
                          </button>
                        ) : (
                          <span className="text-[#9A9690]">—</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Persisted SQLite Experiment History */}
      {historyRows.length > 0 && (
        <div className="lab-card p-4">
          <h3 className="text-sm font-semibold text-[#E9E5DF] mb-2 flex items-center gap-1.5">
            <History className="w-4 h-4 text-[#A6192E]" /> Saved Experiment History (SQLite)
          </h3>
          <div className="overflow-x-auto max-h-48">
            <table className="w-full text-xs text-left font-mono tabular-nums">
              <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px]">
                <tr>
                  <th className="py-1.5 px-2">ID</th>
                  <th className="py-1.5 px-2">Kind</th>
                  <th className="py-1.5 px-2">Label</th>
                  <th className="py-1.5 px-2">Ticks</th>
                  <th className="py-1.5 px-2">Runs</th>
                  <th className="py-1.5 px-2">Wall (s)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#29292E]/70">
                {historyRows.slice(0, 10).map((row) => (
                  <tr key={row.id} className="hover:bg-[#16161B]">
                    <td className="py-1 px-2 text-[#E9E5DF]">#{row.id}</td>
                    <td className="py-1 px-2 uppercase text-[#9A9690]">{row.kind}</td>
                    <td className="py-1 px-2 font-sans text-[#E9E5DF]">{row.label}</td>
                    <td className="py-1 px-2">{row.ticks}</td>
                    <td className="py-1 px-2">{row.num_runs}</td>
                    <td className="py-1 px-2">{row.wall_seconds}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
