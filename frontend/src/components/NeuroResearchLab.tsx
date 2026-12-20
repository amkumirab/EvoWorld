import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Bookmark,
  Brain,
  Camera,
  GitBranch,
  History,
  Play,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import { OBSERVER_CHART_CHROME } from "../styles/observerTokens";
import type { SimulationFrame } from "../types/evoworld";

interface NeuroResearchLabProps {
  frame: SimulationFrame | null;
  worldEpoch?: number;
  onStateRestored: () => Promise<void>;
}

const LANDSCAPE_TRAITS = [
  "movement_speed",
  "body_size",
  "vision_radius",
  "basal_metabolic_rate",
  "aggression",
  "food_preference",
  "memory_retention",
  "social_affinity",
  "foraging_persistence",
];

export const NeuroResearchLab: React.FC<NeuroResearchLabProps> = ({
  frame,
  worldEpoch = 0,
  onStateRestored,
}) => {
  const [subView, setSubView] = useState<"benchmarks" | "replay" | "scientific">("benchmarks");
  const [archive, setArchive] = useState<
    {
      archive_id: string;
      generation: number;
      archived_tick: number;
      org_id: number;
      lineage_id: number;
      role: string;
      age_at_archive: number;
      offspring_at_archive: number;
    }[]
  >([]);
  const [benchResult, setBenchResult] = useState<Record<string, unknown> | null>(null);
  const [runningBench, setRunningBench] = useState(false);
  const [benchReplicates, setBenchReplicates] = useState<number>(2);
  const [benchEvalSeedsInput, setBenchEvalSeedsInput] = useState<string>("");

  const [compareA, setCompareA] = useState<string>("");
  const [compareB, setCompareB] = useState<string>("");
  const [brainComp, setBrainComp] = useState<Record<string, unknown> | null>(null);

  const [timeline, setTimeline] = useState<{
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
    }[];
  } | null>(null);
  const [replayTick, setReplayTick] = useState<number>(0);
  const [replaySnapshot, setReplaySnapshot] = useState<Record<string, unknown> | null>(null);
  const [branchSeedInput, setBranchSeedInput] = useState<string>("");
  const [pendingRestoreTick, setPendingRestoreTick] = useState<number | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [xTrait, setXTrait] = useState<string>("movement_speed");
  const [yTrait, setYTrait] = useState<string>("body_size");
  const [sciData, setSciData] = useState<Record<string, unknown> | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [arch, tl, sci] = await Promise.all([
        api.getBenchmarkArchive(),
        api.getReplayTimeline(),
        api.getScientificAnalytics(xTrait, yTrait),
      ]);
      setArchive(arch.records);
      if (arch.records.length > 0 && !compareA) {
        setCompareA(arch.records[0].archive_id);
        setCompareB(arch.records[arch.records.length - 1].archive_id);
      }
      setTimeline(tl);
      if (tl.checkpoints.length > 0 && replayTick === 0) {
        setReplayTick(tl.checkpoints[tl.checkpoints.length - 1].tick);
      }
      setSciData(sci);
    } catch {
      // ignore transient error
    }
  }, [xTrait, yTrait, compareA, replayTick]);

  useEffect(() => {
    refreshAll();
  }, [refreshAll, frame?.tick ? Math.floor(frame.tick / 20) : 0]);

  // Clear stale inspection/benchmark UI artifacts whenever the primary simulation resets or imports
  useEffect(() => {
    if (worldEpoch > 0) {
      setReplaySnapshot(null);
      setBrainComp(null);
      setBenchResult(null);
      setPendingRestoreTick(null);
      setReplayTick(0);
    }
  }, [worldEpoch]);

  const handleEvaluateGenerations = async () => {
    setRunningBench(true);
    setErrorMsg(null);
    try {
      const parsedSeeds = benchEvalSeedsInput
        .split(",")
        .map((s) => s.trim())
        .filter((s) => s.length > 0)
        .map((s) => Number(s));
      if (parsedSeeds.some((n) => !Number.isInteger(n) || n < 0)) {
        setErrorMsg("Evaluation seeds must be non-negative integers separated by commas.");
        setRunningBench(false);
        return;
      }
      if (parsedSeeds.length > 0 && new Set(parsedSeeds).size !== parsedSeeds.length) {
        setErrorMsg("Duplicate evaluation seeds are not allowed; each replicate requires an independent seed.");
        setRunningBench(false);
        return;
      }
      const res = await api.evaluateBenchmarks({
        max_ticks_per_trial: 120,
        max_per_generation: 2,
        replicates: benchReplicates,
        ...(parsedSeeds.length > 0 ? { eval_seeds: parsedSeeds } : {}),
      });
      setBenchResult(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Benchmark evaluation failed");
    } finally {
      setRunningBench(false);
    }
  };

  const handleCompareArchive = async () => {
    if (!compareA || !compareB) return;
    setErrorMsg(null);
    try {
      const res = await api.compareBrains({ archive_id_a: compareA, archive_id_b: compareB });
      setBrainComp(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Archive comparison failed");
    }
  };

  const handleCaptureCheckpoint = async () => {
    setErrorMsg(null);
    try {
      const cp = await api.captureCheckpoint();
      setStatusMsg(`Captured checkpoint at tick ${cp.tick} (${cp.compressed_kb} KB compressed).`);
      await refreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to capture checkpoint");
    }
  };

  const isTickInReconstructableBounds = (t: number): boolean => {
    if (!timeline || timeline.checkpoints.length === 0) return false;
    const intervals = timeline.reconstructable_intervals ?? [
      [
        timeline.earliest_tick ?? timeline.checkpoints[0].tick,
        timeline.latest_tick ?? timeline.checkpoints[timeline.checkpoints.length - 1].tick,
      ],
    ];
    return intervals.some(([lo, hi]) => t >= lo && t <= hi);
  };

  const handleInspectReplay = async (tickToInspect?: number) => {
    const target = tickToInspect ?? replayTick;
    setErrorMsg(null);
    if (!Number.isInteger(target) || target < 0) {
      setErrorMsg("Historical replay tick must be a non-negative integer.");
      return;
    }
    if (timeline && timeline.checkpoints.length > 0 && !isTickInReconstructableBounds(target)) {
      const boundsStr = (timeline.reconstructable_intervals ?? [])
        .map(([lo, hi]) => `[${lo}..${hi}]`)
        .join(", ");
      setErrorMsg(
        `Tick ${target} lies outside recorded historical replay intervals ${boundsStr || "[unavailable]"} (future forecasting cannot inspect unrecorded ticks here).`
      );
      return;
    }
    try {
      const res = await api.inspectReplay(target);
      setReplaySnapshot(res as unknown as Record<string, unknown>);
      setReplayTick(target);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Replay inspection failed");
    }
  };

  const handleRestoreCheckpoint = async (cpTick: number) => {
    if (pendingRestoreTick !== cpTick) {
      setPendingRestoreTick(cpTick);
      return;
    }
    setPendingRestoreTick(null);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const parsedSeed = branchSeedInput.trim() ? Number(branchSeedInput.trim()) : null;
      await api.restoreCheckpoint({
        checkpoint_tick: cpTick,
        branch_seed: parsedSeed !== null && Number.isFinite(parsedSeed) ? parsedSeed : null,
      });
      await onStateRestored();
      setStatusMsg(
        parsedSeed !== null
          ? `Branched live simulation from checkpoint tick ${cpTick} with seed ${parsedSeed}.`
          : `Restored live simulation deterministically to checkpoint tick ${cpTick}.`
      );
      await refreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Checkpoint restore failed");
    }
  };

  const benchRows = (benchResult?.results as Record<string, number | null>[] | undefined) ?? [];
  const benchWarnings = (benchResult?.warnings as string[] | undefined) ?? [];
  const g1Comp = benchResult?.g1_comparison as
    | {
        baseline_generation: number;
        baseline_is_gen1?: boolean;
        latest_generation: number;
        composite_delta: number;
        foraging_delta: number;
        evasion_delta: number;
        unseen_adaptation_delta: number;
        generalization_delta: number;
      }
    | undefined;
  const replayFrame = replaySnapshot?.frame as SimulationFrame | undefined;
  const sciNeural = (sciData?.neural_complexity as Record<string, unknown> | undefined) ?? {};
  const sciBehDiv = (sciData?.behavioral_diversity as Record<string, unknown> | undefined) ?? {};
  const sciSel = (sciData?.selection_pressure as Record<string, unknown> | undefined) ?? {};
  const selDiffs = (sciSel.selection_differentials as Record<string, number | string>[] | undefined) ?? [];
  const landscape = (sciData?.fitness_landscape as Record<string, unknown> | undefined) ?? {};
  const landscapeCells = (landscape.cells as Record<string, number | null>[] | undefined) ?? [];
  const behClusters = ((sciData?.behavioral_clusters as Record<string, unknown> | undefined)?.clusters as Record<string, unknown>[] | undefined) ?? [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-[#E9E5DF] tracking-wide flex items-center gap-2">
            <Brain className="w-4 h-4 text-[#A6192E]" /> Neuroevolution Benchmarks, Replay &amp; Scientific Analysis
          </h2>
          <p className="text-xs text-[#9A9690]">
            Isolated generation evaluation arenas, deterministic checkpoint replay &amp; branching, neural complexity, and selection differentials.
          </p>
        </div>

        <div className="flex gap-1 bg-[#09090B] border border-[#29292E] rounded-[2px] p-1 text-xs">
          <button
            type="button"
            onClick={() => { setSubView("benchmarks"); setStatusMsg(null); }}
            className={`px-2.5 py-1 rounded-[2px] transition border-b-2 ${
              subView === "benchmarks"
                ? "bg-[#16161B] border-[#A6192E] text-[#E9E5DF] font-semibold"
                : "border-transparent text-[#9A9690] hover:text-[#E9E5DF]"
            }`}
          >
            Generation Benchmarks
          </button>
          <button
            type="button"
            onClick={() => { setSubView("replay"); setStatusMsg(null); }}
            className={`px-2.5 py-1 rounded-[2px] transition border-b-2 ${
              subView === "replay"
                ? "bg-[#16161B] border-[#A6192E] text-[#E9E5DF] font-semibold"
                : "border-transparent text-[#9A9690] hover:text-[#E9E5DF]"
            }`}
          >
            Evolution Replay
          </button>
          <button
            type="button"
            onClick={() => { setSubView("scientific"); setStatusMsg(null); }}
            className={`px-2.5 py-1 rounded-[2px] transition border-b-2 ${
              subView === "scientific"
                ? "bg-[#16161B] border-[#A6192E] text-[#E9E5DF] font-semibold"
                : "border-transparent text-[#9A9690] hover:text-[#E9E5DF]"
            }`}
          >
            Complexity &amp; Landscape
          </button>
        </div>
      </div>

      {statusMsg && (
        <div className="p-2.5 rounded-[2px] bg-[#16161B] border border-[#E9E5DF]/40 text-xs text-[#E9E5DF]">
          {statusMsg}
        </div>
      )}
      {errorMsg && (
        <div className="p-2.5 rounded-[2px] bg-[#1E0A0F] border border-[#A6192E]/70 text-xs text-[#F2B8C0]">
          {errorMsg}
        </div>
      )}

      {/* 1. GENERATION BENCHMARKING */}
      {subView === "benchmarks" && (
        <div className="space-y-4">
          <div className="lab-card p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[#E9E5DF] flex items-center gap-1.5">
                  <Sparkles className="w-4 h-4 text-[#A6192E]" /> Standardized Behavioral Arena Evaluation
                </h3>
                <p className="text-[11px] text-[#9A9690] tabular-nums">
                  {archive.length} representative genomes archived across milestone generations (G1, G3, G5, G10, G25, G50, G100...).
                  Evaluation uses isolated mini-arenas and never alters primary ecosystem selection.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <label className="text-[11px] text-[#9A9690] flex items-center gap-1">
                  Replicates
                  <input
                    type="number"
                    min={1}
                    max={10}
                    value={benchReplicates}
                    onChange={(e) => setBenchReplicates(Math.max(1, Math.min(10, Number(e.target.value) || 1)))}
                    className="w-14 bg-[#09090B] border border-[#29292E] rounded-[2px] px-1.5 py-1 text-xs text-[#E9E5DF] font-mono tabular-nums"
                  />
                </label>
                <label className="text-[11px] text-[#9A9690] flex items-center gap-1">
                  Eval Seeds
                  <input
                    type="text"
                    placeholder="auto (9001,10001...)"
                    value={benchEvalSeedsInput}
                    onChange={(e) => setBenchEvalSeedsInput(e.target.value)}
                    className="w-36 bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 text-xs text-[#E9E5DF] font-mono"
                  />
                </label>
                <button
                  type="button"
                  disabled={runningBench || archive.length === 0}
                  onClick={handleEvaluateGenerations}
                  className="px-3.5 py-1.5 rounded-[2px] bg-[#E9E5DF] hover:bg-white disabled:opacity-50 text-[#09090B] font-semibold text-xs flex items-center gap-1.5"
                >
                  <Play className="w-3.5 h-3.5" />
                  {runningBench ? "Evaluating Arenas..." : "Evaluate Archived Generations"}
                </button>
              </div>
            </div>

            {g1Comp && (
              <div className="space-y-2">
                {g1Comp.baseline_is_gen1 === false && (
                  <div className="p-2 rounded-[2px] bg-[#1A140D] border border-[#B88C54]/45 text-[11px] text-[#D8B27C]">
                    Generation 1 is absent from archived samples; delta uses earliest archived cohort G{g1Comp.baseline_generation} rather than true G1.
                  </div>
                )}
                {benchWarnings.length > 0 && g1Comp.baseline_is_gen1 !== false && (
                  <div className="text-[11px] text-[#9A9690]">{benchWarnings.join(" ")}</div>
                )}
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs font-mono tabular-nums">
                  <div className="lab-panel p-2">
                    <div className="text-[10px] text-[#9A9690]">
                      Exploratory Delta (G{g1Comp.latest_generation} - G{g1Comp.baseline_generation})
                    </div>
                    <div className={g1Comp.composite_delta >= 0 ? "text-[#E9E5DF]" : "text-[#A6192E]"}>
                      {g1Comp.composite_delta >= 0 ? "+" : ""}{g1Comp.composite_delta.toFixed(4)}
                    </div>
                  </div>
                  <div className="lab-panel p-2">
                    <div className="text-[10px] text-[#9A9690]">Foraging Delta</div>
                    <div className="text-[#E9E5DF]">
                      {g1Comp.foraging_delta >= 0 ? "+" : ""}{g1Comp.foraging_delta.toFixed(4)}
                    </div>
                  </div>
                  <div className="lab-panel p-2">
                    <div className="text-[10px] text-[#9A9690]">Evasion Delta</div>
                    <div className="text-[#E9E5DF]">
                      {g1Comp.evasion_delta >= 0 ? "+" : ""}{g1Comp.evasion_delta.toFixed(4)}
                    </div>
                  </div>
                  <div className="lab-panel p-2">
                    <div className="text-[10px] text-[#9A9690]">Unseen Adapt Delta</div>
                    <div className="text-[#B8A58B]">
                      {g1Comp.unseen_adaptation_delta >= 0 ? "+" : ""}{g1Comp.unseen_adaptation_delta.toFixed(4)}
                    </div>
                  </div>
                  <div className="lab-panel p-2">
                    <div className="text-[10px] text-[#9A9690]">Generalization Delta</div>
                    <div className="text-[#E9E5DF]">
                      {g1Comp.generalization_delta >= 0 ? "+" : ""}{g1Comp.generalization_delta.toFixed(4)}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {benchRows.length > 0 && (
              <>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={benchRows}>
                      <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                      <XAxis dataKey="generation" stroke={OBSERVER_CHART_CHROME.axisStroke} tick={{ fontSize: 10 }} tickFormatter={(g) => `G${g}`} />
                      <YAxis stroke={OBSERVER_CHART_CHROME.axisStroke} tick={{ fontSize: 10 }} domain={[0, 1]} />
                      <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line type="monotone" dataKey="composite_benchmark_score" name="Composite" stroke="#14b8a6" strokeWidth={2} />
                      <Line type="monotone" dataKey="food_discovery_efficiency" name="Foraging" stroke="#10b981" strokeWidth={1.8} />
                      <Line type="monotone" dataKey="predator_avoidance" name="Predator Avoidance" stroke="#38bdf8" strokeWidth={1.8} />
                      <Line type="monotone" dataKey="adaptation_unseen_score" name="Unseen Adaptation" stroke="#f59e0b" strokeWidth={1.8} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-[11px] font-mono tabular-nums">
                    <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px] tracking-wider">
                      <tr>
                        <th className="py-1.5 text-left">Gen</th>
                        <th className="py-1.5 text-right">n</th>
                        <th className="py-1.5 text-right">Foraging</th>
                        <th className="py-1.5 text-right">Energy Eff</th>
                        <th className="py-1.5 text-right">Evasion</th>
                        <th className="py-1.5 text-right">Hunting</th>
                        <th className="py-1.5 text-right">Repro</th>
                        <th className="py-1.5 text-right">Unseen</th>
                        <th className="py-1.5 text-right">Gen Index</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#29292E]/70">
                      {benchRows.map((r) => (
                        <tr key={String(r.generation)} className="hover:bg-[#16161B]">
                          <td className="py-1 text-[#E9E5DF]">G{String(r.generation)}</td>
                          <td className="py-1 text-right">
                            {String(r.samples_evaluated)}
                            {r.replicates_per_genome != null ? ` (${String(r.replicates_per_genome)}x)` : ""}
                            {r.food_discovery_efficiency_std == null ? " [no SD: n<2]" : ""}
                          </td>
                          <td className="py-1 text-right">{r.food_discovery_efficiency != null ? Number(r.food_discovery_efficiency).toFixed(3) : "N/A"}</td>
                          <td className="py-1 text-right">{r.energy_efficiency != null ? Number(r.energy_efficiency).toFixed(3) : "N/A"}</td>
                          <td className="py-1 text-right">{r.predator_avoidance != null ? Number(r.predator_avoidance).toFixed(3) : "N/A"}</td>
                          <td className="py-1 text-right">{r.hunting_success != null ? Number(r.hunting_success).toFixed(3) : "N/A"}</td>
                          <td className="py-1 text-right">{r.reproductive_success != null ? Number(r.reproductive_success).toFixed(3) : "N/A"}</td>
                          <td className="py-1 text-right text-[#B8A58B]">{r.adaptation_unseen_score != null ? Number(r.adaptation_unseen_score).toFixed(3) : "N/A"}</td>
                          <td className="py-1 text-right">{r.generalization_index != null ? Number(r.generalization_index).toFixed(3) : "N/A"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>

          {/* Genome & Neural Brain Comparison Across Archived Generations */}
          <div className="lab-card p-4 space-y-3">
            <h3 className="text-sm font-semibold text-[#E9E5DF]">
              Cross-Generation Genome &amp; Neural Weight Comparison
            </h3>
            <div className="flex flex-wrap items-end gap-3 text-xs">
              <label className="flex-1 min-w-[200px]">
                <span className="text-[#9A9690]">Baseline Archive</span>
                <select
                  value={compareA}
                  onChange={(e) => setCompareA(e.target.value)}
                  className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1.5 font-mono text-[#E9E5DF]"
                >
                  {archive.map((a) => (
                    <option key={a.archive_id} value={a.archive_id}>
                      {a.archive_id} ({a.role})
                    </option>
                  ))}
                </select>
              </label>
              <label className="flex-1 min-w-[200px]">
                <span className="text-[#9A9690]">Target Archive</span>
                <select
                  value={compareB}
                  onChange={(e) => setCompareB(e.target.value)}
                  className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1.5 font-mono text-[#E9E5DF]"
                >
                  {archive.map((a) => (
                    <option key={a.archive_id} value={a.archive_id}>
                      {a.archive_id} ({a.role})
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                disabled={!compareA || !compareB}
                onClick={handleCompareArchive}
                className="px-3.5 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-[#E9E5DF] font-semibold"
              >
                Compare Genomes &amp; Brains
              </button>
            </div>

            {brainComp && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                <div className="lab-panel p-3 font-mono tabular-nums space-y-1">
                  <div className="text-[#E9E5DF] font-semibold uppercase tracking-wider text-[11px]">Structural Distance Summary</div>
                  <div>
                    Physical Euclidean Distance:{" "}
                    <span className="text-[#E9E5DF]">{String(brainComp.physical_euclidean_distance)}</span>
                  </div>
                  {(brainComp.neural_comparison as Record<string, unknown>).compatible ? (
                    <>
                      <div>
                        Weight Cosine Similarity:{" "}
                        <span className="text-[#E9E5DF]">
                          {String((brainComp.neural_comparison as Record<string, unknown>).cosine_similarity)}
                        </span>
                      </div>
                      <div>
                        Neural L2 / RMS Diff:{" "}
                        <span className="text-[#B8A58B]">
                          {String((brainComp.neural_comparison as Record<string, unknown>).l2_distance)} /{" "}
                          {String((brainComp.neural_comparison as Record<string, unknown>).rms_weight_diff)}
                        </span>
                      </div>
                    </>
                  ) : (
                    <div className="text-[#9A9690]">Rule-based or mismatched neural parameter sizes.</div>
                  )}
                </div>

                <div className="lab-panel p-3 max-h-40 overflow-y-auto font-mono tabular-nums text-[11px]">
                  <div className="text-[#E9E5DF] font-semibold mb-1">Largest Gene Deltas (B - A)</div>
                  {((brainComp.trait_diffs as Record<string, unknown>[]) ?? []).slice(0, 8).map((d) => (
                    <div key={String(d.gene)} className="flex justify-between">
                      <span className="text-[#9A9690]">{String(d.gene)}</span>
                      <span>
                        {String(d.value_a)} &rarr; {String(d.value_b)} (
                        {Number(d.delta) >= 0 ? "+" : ""}
                        {String(d.delta)})
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* 2. EVOLUTION REPLAY */}
      {subView === "replay" && (
        <div className="space-y-4">
          <div className="lab-card p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[#E9E5DF] flex items-center gap-1.5">
                  <History className="w-4 h-4 text-[#A6192E]" /> Checkpoint Timeline &amp; Deterministic Replay
                </h3>
                <p className="text-[11px] text-[#9A9690]">
                  Compressed checkpoints enable exact deterministic tick reconstruction, historical inspection, and evolutionary branching.
                </p>
              </div>
              <button
                type="button"
                onClick={handleCaptureCheckpoint}
                className="px-3 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1.5"
              >
                <Camera className="w-3.5 h-3.5 text-[#A6192E]" /> Capture Checkpoint Now
              </button>
            </div>

            {timeline && timeline.checkpoints.length > 0 && (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono tabular-nums bg-[#09090B] border border-[#29292E] rounded-[2px] px-2.5 py-1.5 text-[#E9E5DF]">
                  <span>
                    Branch: <strong className="text-[#E9E5DF]">{timeline.active_branch_id ?? "main"}</strong>
                    {timeline.parent_branch_id ? ` (forked from ${timeline.parent_branch_id}@${timeline.fork_tick ?? 0})` : ""}
                  </span>
                  <span>
                    Replay Coverage:{" "}
                    <strong className={timeline.gaps && timeline.gaps.length > 0 ? "text-[#B88C54]" : "text-[#E9E5DF]"}>
                      {(timeline.reconstructable_intervals ?? [
                        [timeline.earliest_tick ?? timeline.checkpoints[0].tick, timeline.latest_tick ?? timeline.checkpoints[timeline.checkpoints.length - 1].tick],
                      ])
                        .map(([lo, hi]) => `[${lo}..${hi}]`)
                        .join(", ")}
                    </strong>
                    {timeline.gaps && timeline.gaps.length > 0 && (
                      <span className="text-[#B88C54] ml-2">
                        (Gaps: {timeline.gaps.map(([glo, ghi]) => `[${glo}..${ghi}]`).join(", ")})
                      </span>
                    )}
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <label className="flex items-center gap-2">
                    <span className="text-[#9A9690]">Historical Tick:</span>
                    <input
                      type="number"
                      min={timeline.earliest_tick ?? timeline.checkpoints[0].tick}
                      max={timeline.latest_tick ?? timeline.checkpoints[timeline.checkpoints.length - 1].tick}
                      value={replayTick}
                      onChange={(e) => setReplayTick(Number(e.target.value))}
                      className="w-24 bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono tabular-nums"
                    />
                  </label>
                  <button
                    type="button"
                    onClick={() => handleInspectReplay()}
                    className="px-3 py-1 rounded-[2px] bg-[#E9E5DF] hover:bg-white text-[#09090B] font-semibold"
                  >
                    Reconstruct Tick
                  </button>
                  <label className="flex items-center gap-1.5 ml-auto">
                    <span className="text-[#9A9690]">Branch Seed (opt):</span>
                    <input
                      type="number"
                      placeholder="same seed"
                      value={branchSeedInput}
                      onChange={(e) => setBranchSeedInput(e.target.value)}
                      className="w-28 bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono tabular-nums"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="lab-panel p-3 max-h-60 overflow-y-auto">
                    <div className="text-xs font-semibold text-[#E9E5DF] mb-2">
                      Stored Checkpoints ({timeline.checkpoints.length})
                    </div>
                    <table className="w-full text-[11px] font-mono tabular-nums">
                      <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px]">
                        <tr>
                          <th className="py-1 text-left">Tick</th>
                          <th className="py-1 text-right">Pop</th>
                          <th className="py-1 text-right">MaxGen</th>
                          <th className="py-1 text-right">KB</th>
                          <th className="py-1 text-right">Actions</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#29292E]/70">
                        {timeline.checkpoints.map((cp) => (
                          <tr key={cp.tick} className="hover:bg-[#16161B]">
                            <td className="py-1 text-[#E9E5DF]">t={cp.tick}</td>
                            <td className="py-1 text-right">{cp.population}</td>
                            <td className="py-1 text-right">G{cp.max_generation_seen}</td>
                            <td className="py-1 text-right">{cp.compressed_kb}</td>
                            <td className="py-1 text-right space-x-1">
                              <button
                                type="button"
                                onClick={() => handleInspectReplay(cp.tick)}
                                className="px-1.5 py-0.5 rounded-[2px] bg-[#16161B] border border-[#29292E] text-[#E9E5DF] hover:bg-[#1E1E24]"
                              >
                                View
                              </button>
                                <button
                                  type="button"
                                  onClick={() => handleRestoreCheckpoint(cp.tick)}
                                  className={`px-1.5 py-0.5 rounded-[2px] inline-flex items-center gap-0.5 ${
                                    pendingRestoreTick === cp.tick
                                      ? "bg-[#A6192E] text-[#E9E5DF] font-semibold"
                                      : "bg-[#16161B] border border-[#29292E] text-[#B8A58B] hover:text-[#E9E5DF]"
                                  }`}
                                  title="Restore or branch from this checkpoint"
                                >
                                  <RotateCcw className="w-2.5 h-2.5" />
                                  {pendingRestoreTick === cp.tick ? "Confirm Restore?" : "Restore/Branch"}
                                </button>
                                {pendingRestoreTick === cp.tick && (
                                  <button
                                    type="button"
                                    onClick={() => setPendingRestoreTick(null)}
                                    className="px-1 py-0.5 rounded-[2px] bg-[#16161B] border border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF] text-[10px]"
                                  >
                                    No
                                  </button>
                                )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="lab-panel p-3 max-h-60 overflow-y-auto space-y-1.5">
                    <div className="text-xs font-semibold text-[#E9E5DF] flex items-center gap-1.5">
                      <Bookmark className="w-3.5 h-3.5 text-[#A6192E]" /> Evolutionary Event Bookmarks
                    </div>
                    {timeline.bookmarks.length === 0 ? (
                      <div className="text-[11px] text-[#9A9690]">Advance simulation to record milestone bookmarks.</div>
                    ) : (
                      timeline.bookmarks.slice().reverse().slice(0, 25).map((b, i) => (
                        <button
                          key={`${b.tick}-${i}`}
                          type="button"
                          onClick={() => handleInspectReplay(b.tick)}
                          className="w-full text-left text-[11px] p-1.5 rounded-[2px] bg-[#09090B] hover:border-[#A6192E]/70 border border-[#29292E] flex justify-between gap-2"
                        >
                          <span className="text-[#E9E5DF] truncate">{b.message}</span>
                          <span className="font-mono text-[#B8A58B] shrink-0 tabular-nums">t={b.tick}</span>
                        </button>
                      ))
                    )}
                  </div>
                </div>
              </div>
            )}

            {replayFrame && (
              <div className="lab-panel p-3 space-y-2">
                <div className="flex flex-wrap justify-between items-center text-xs">
                  <span className="font-semibold text-[#E9E5DF] flex items-center gap-1.5">
                    <GitBranch className="w-3.5 h-3.5 text-[#A6192E]" /> Deterministic Replay State at Tick {replayFrame.tick}
                  </span>
                  <span className="font-mono tabular-nums text-[#9A9690]">
                    Pop: {replayFrame.organisms.length} | Source Checkpoint: t={String(replaySnapshot?.source_checkpoint_tick)}
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 max-h-36 overflow-y-auto text-[11px] font-mono tabular-nums">
                  {replayFrame.organisms.slice(0, 12).map((o) => (
                    <div key={o.id} className="p-1.5 rounded-[2px] bg-[#09090B] border border-[#29292E]">
                      <div className="text-[#E9E5DF]">#{o.id} G{o.gen} ({o.role})</div>
                      <div className="text-[#9A9690]">E:{o.e.toFixed(0)} Age:{o.age} [{o.st}]</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* 3. SCIENTIFIC COMPLEXITY, SELECTION DIFFERENTIALS & FITNESS LANDSCAPE */}
      {subView === "scientific" && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="lab-card p-3">
              <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Neural Params / Density</div>
              <div className="text-base font-mono font-semibold text-[#E9E5DF] tabular-nums">
                {sciNeural.enabled
                  ? `${String(sciNeural.mean_total_params)} / ${(Number(sciNeural.mean_connection_density ?? 1) * 100).toFixed(1)}%`
                  : "Rule-Based"}
              </div>
            </div>
            <div className="lab-card p-3">
              <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Action State Entropy</div>
              <div className="text-base font-mono font-semibold text-[#E9E5DF] tabular-nums">
                {Number(sciBehDiv.action_state_entropy ?? 0).toFixed(3)}
              </div>
            </div>
            <div className="lab-card p-3">
              <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Motor Output Diversity</div>
              <div className="text-base font-mono font-semibold text-[#E9E5DF] tabular-nums">
                {Number(sciBehDiv.motor_output_diversity ?? 0).toFixed(3)}
              </div>
            </div>
            <div className="lab-card p-3">
              <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Behavioral Clusters</div>
              <div className="text-base font-mono font-semibold text-[#B8A58B] tabular-nums">
                {behClusters.length} groups
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="lab-card p-4 space-y-2.5">
              <h3 className="text-sm font-semibold text-[#E9E5DF] flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-[#A6192E]" /> Observational Selection Differentials &amp; Gen Shifts
              </h3>
              <p className="text-[11px] text-[#9A9690]">
                {String(sciSel.disclaimer ?? "Observational selection differentials measure covariance, not causal proof.")}
              </p>
              <div className="max-h-64 overflow-y-auto pr-1">
                <table className="w-full text-[11px] font-mono tabular-nums">
                  <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px]">
                    <tr>
                      <th className="py-1 text-left">Trait</th>
                      <th className="py-1 text-right">Pop Mean</th>
                      <th className="py-1 text-right">Diff (S)</th>
                      <th className="py-1 text-right">Intensity (i)</th>
                      <th className="py-1 text-right">G_late - G1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#29292E]/70">
                    {selDiffs.map((d) => (
                      <tr key={String(d.trait)} className="hover:bg-[#16161B]">
                        <td className="py-1 text-[#E9E5DF]">{String(d.trait)}</td>
                        <td className="py-1 text-right">{Number(d.mean_population).toFixed(3)}</td>
                        <td className="py-1 text-right">{Number(d.selection_differential) >= 0 ? "+" : ""}{Number(d.selection_differential).toFixed(3)}</td>
                        <td className={`py-1 text-right ${Math.abs(Number(d.selection_intensity)) > 0.2 ? "text-[#A6192E]" : "text-[#9A9690]"}`}>
                          {Number(d.selection_intensity) >= 0 ? "+" : ""}{Number(d.selection_intensity).toFixed(3)}
                        </td>
                        <td className="py-1 text-right text-[#B8A58B]">
                          {d.gen_shift_latest_minus_g1 != null
                            ? `${Number(d.gen_shift_latest_minus_g1) >= 0 ? "+" : ""}${Number(d.gen_shift_latest_minus_g1).toFixed(3)}`
                            : "N/A (no G1)"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="lab-card p-4 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-[#E9E5DF]">
                  Empirical Realized Offspring Surface
                </h3>
                <div className="flex gap-1.5 text-[11px]">
                  <select
                    value={xTrait}
                    onChange={(e) => setXTrait(e.target.value)}
                    className="bg-[#09090B] border border-[#29292E] rounded-[2px] px-1.5 py-1 text-[#E9E5DF]"
                  >
                    {LANDSCAPE_TRAITS.map((t) => (
                      <option key={t} value={t}>{t}</option>
                    ))}
                  </select>
                  <span className="text-[#9A9690] self-center">vs</span>
                  <select
                    value={yTrait}
                    onChange={(e) => setYTrait(e.target.value)}
                    className="bg-[#09090B] border border-[#29292E] rounded-[2px] px-1.5 py-1 text-[#E9E5DF]"
                  >
                    {LANDSCAPE_TRAITS.map((t) => (
                      <option key={t} value={t}>{t}</option>
                    ))}
                  </select>
                </div>
              </div>
              <p className="text-[11px] text-[#9A9690]">{String(landscape.note ?? "")}</p>
              <div className="grid grid-cols-7 gap-1 pt-1">
                {landscapeCells.map((c) => {
                  const off = Number(c.mean_offspring ?? 0);
                  const cnt = Number(c.count ?? 0);
                  const alpha = cnt === 0 ? 0.1 : Math.min(0.85, 0.2 + off * 0.25);
                  return (
                    <div
                      key={`${c.ix}-${c.iy}`}
                      title={`${xTrait}=${c.x_center}, ${yTrait}=${c.y_center} | n=${cnt}, mean offspring=${off}`}
                      className="h-7 rounded-[2px] border border-[#29292E] flex items-center justify-center text-[10px] font-mono tabular-nums text-[#E9E5DF]"
                      style={{
                        backgroundColor:
                          cnt === 0 ? "#09090B" : `rgba(166, 25, 46, ${alpha.toFixed(2)})`,
                      }}
                    >
                      {cnt > 0 ? off.toFixed(1) : "·"}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
