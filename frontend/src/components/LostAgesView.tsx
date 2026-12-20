import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Clock,
  Eye,
  GitBranch,
  History,
  Radio,
  RefreshCw,
  Search,
  Skull,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import { OBSERVER_ROLE_COLORS, OBSERVER_TOKENS } from "../styles/observerTokens";
import type {
  ExtinctLineageRecord,
  LostAgesPayload,
  RenderOrganism,
  SimulationFrame,
  WorldHistoryEvent,
} from "../types/evoworld";
import { drawProceduralOrganism } from "./WorldCanvas";

interface LostAgesViewProps {
  liveFrame: SimulationFrame | null;
  worldEpoch: number;
  onBranchRestored: (restoredFrame: SimulationFrame) => void;
}

const EVENT_KIND_OPTIONS: { value: string; label: string }[] = [
  { value: "all", label: "All Events" },
  { value: "stellar_era", label: "Stellar Eras" },
  { value: "lineage_extinction", label: "Lineage Extinctions" },
  { value: "role_extinction", label: "Role Extirpations" },
  { value: "global_extinction", label: "Global Extinctions" },
  { value: "population_collapse", label: "Population Collapses" },
  { value: "population_peak", label: "Population Peaks" },
  { value: "lineage_emergence", label: "Lineage Emergence" },
  { value: "morphology_shift", label: "Morphology Shifts" },
  { value: "communication_trend", label: "Signaling Trends" },
];

const ERA_OPTIONS: { value: string; label: string }[] = [
  { value: "all", label: "All Stellar Eras" },
  { value: "awakening", label: "Awakening" },
  { value: "eclipse", label: "Eclipse" },
  { value: "collapse", label: "Collapse" },
  { value: "rebirth", label: "Rebirth" },
  { value: "disabled", label: "No Stellar Cycle" },
];

const ROLE_OPTIONS: { value: string; label: string }[] = [
  { value: "all", label: "All Roles" },
  { value: "herbivore", label: "Herbivore" },
  { value: "omnivore", label: "Omnivore" },
  { value: "carnivore", label: "Carnivore" },
];

function isCrisisOrExtinctionEvent(ev: WorldHistoryEvent): boolean {
  return (
    ev.severity === "crisis" ||
    ev.severity === "extinction" ||
    ev.kind === "lineage_extinction" ||
    ev.kind === "role_extinction" ||
    ev.kind === "global_extinction" ||
    ev.kind === "population_collapse"
  );
}

function formatTraitLabel(key: string): string {
  return key.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());
}

interface ArchivalExhibitItem {
  id: string;
  tag: string;
  tone: "normal" | "crisis";
  summary: string;
}

function synthesizeArchivalNarrative(payload: LostAgesPayload | null): ArchivalExhibitItem[] {
  if (!payload) return [];
  const items: ArchivalExhibitItem[] = [];
  const evs = payload.events ?? [];
  const extinct = payload.extinct_lineages ?? [];

  if (payload.migrated_empty) {
    items.push({
      id: "baseline",
      tag: "Incomplete Pre-Baseline History",
      tone: "normal",
      summary: `Observation baseline established at T=${payload.baseline_tick ?? payload.tick} from a pre-chronicle save. Earlier extinct lineages and lifetime population peaks remain unrecorded rather than fabricated.`,
    });
  } else {
    const founding = evs.find((e) => e.kind === "lineage_emergence" && typeof e.data?.population === "number");
    if (founding) {
      items.push({
        id: "founding",
        tag: `Founding · T=${founding.tick}`,
        tone: "normal",
        summary: `${String(founding.data.population)} founder organisms across ${String(founding.data.lineage_count)} ancestral lineages initialized under stellar regime '${founding.stellar_era}'.`,
      });
    }
  }

  const collapses = evs.filter((e) => e.kind === "population_collapse");
  const stellarCollapses = evs.filter((e) => e.kind === "stellar_era" && e.stellar_era === "collapse");
  const globalExt = evs.find((e) => e.kind === "global_extinction");
  if (collapses.length > 0 || stellarCollapses.length > 0 || globalExt) {
    const worst = collapses.reduce<WorldHistoryEvent | null>((acc, cur) => {
      const curPct = Number(cur.data?.drop_pct ?? 0);
      const accPct = acc ? Number(acc.data?.drop_pct ?? 0) : -1;
      return curPct > accPct ? cur : acc;
    }, null);
    const parts: string[] = [];
    if (stellarCollapses.length > 0) {
      parts.push(`${stellarCollapses.length} stellar Collapse regime transition(s) recorded`);
    }
    if (worst) {
      parts.push(
        `steepest demographic contraction -${Number(worst.data?.drop_pct ?? 0).toFixed(1)}% (${String(
          worst.data?.from_population
        )} → ${String(worst.data?.to_population)}) at T=${worst.tick}`
      );
    }
    if (globalExt) {
      parts.push(`followed by total biosphere extinction at T=${globalExt.tick}`);
    } else if (payload.active_lineages_count > 0 && (collapses.length > 0 || stellarCollapses.length > 0)) {
      parts.push(`${payload.active_lineages_count} surviving lineage(s) currently persist at T=${payload.tick}`);
    }
    items.push({
      id: "bottleneck",
      tag: globalExt ? "Biosphere Termination" : "Selective Bottlenecks",
      tone: "crisis",
      summary: `${parts.join("; ")}.`,
    });
  }

  if (extinct.length > 0) {
    const dominant = extinct.reduce((best, cur) => {
      if (cur.total_generations !== best.total_generations) {
        return cur.total_generations > best.total_generations ? cur : best;
      }
      return cur.total_members > best.total_members ? cur : best;
    }, extinct[0]);
    const span = Math.max(0, dominant.last_observed_tick - dominant.first_observed_tick);
    items.push({
      id: "dominant_extinct",
      tag: `Deepest Vanished Clade · #${dominant.lineage_id}`,
      tone: "crisis",
      summary: `Lineage #${dominant.lineage_id} (${dominant.founder_role}, strain '${dominant.strain_id}') persisted ${span} ticks (T=${dominant.first_observed_tick}→T=${dominant.last_observed_tick}), reaching G${dominant.total_generations} across ${dominant.total_members} member(s) before terminal loss (${dominant.cause_of_last_death ?? "unknown"}, era '${dominant.stellar_era_at_extinction}').`,
    });
  }

  const morphShifts = evs.filter((e) => e.kind === "morphology_shift");
  const commTrends = evs.filter((e) => e.kind === "communication_trend");
  if (morphShifts.length > 0 || commTrends.length > 0) {
    const segs: string[] = [];
    if (morphShifts.length > 0) {
      const lastM = morphShifts[morphShifts.length - 1];
      segs.push(`latest morphological shift at T=${lastM.tick}: ${lastM.detail}`);
    }
    if (commTrends.length > 0) {
      const lastC = commTrends[commTrends.length - 1];
      segs.push(
        `latest signaling trend at T=${lastC.tick}: ${lastC.detail} (measures pulse traffic/gain, not semantic language)`
      );
    }
    items.push({
      id: "adaptation_deltas",
      tag: "Measured Phenotypic & Signaling Deltas",
      tone: "normal",
      summary: segs.join(" · "),
    });
  }

  return items;
}

function SpecimenCanvas({
  organism,
  size = 76,
  highlightCrisis = false,
}: {
  organism: RenderOrganism | null;
  size?: number;
  highlightCrisis?: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !organism) return;
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = OBSERVER_TOKENS.obsidian;
    ctx.fillRect(0, 0, size, size);

    // Subtle specimen measurement reticle
    ctx.strokeStyle = "rgba(41, 41, 46, 0.7)";
    ctx.lineWidth = 0.75;
    ctx.beginPath();
    ctx.moveTo(size / 2, 4);
    ctx.lineTo(size / 2, size - 4);
    ctx.moveTo(4, size / 2);
    ctx.lineTo(size - 4, size / 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size * 0.34, 0, Math.PI * 2);
    ctx.stroke();

    // Scale real organism body cleanly into archival viewport
    const r = Math.max(4, organism.r || 6);
    const scale = (size * 0.25) / r;
    ctx.save();
    ctx.translate(size / 2, size / 2);
    ctx.scale(scale, scale);
    ctx.rotate(-0.35);
    drawProceduralOrganism(ctx, organism);
    ctx.restore();
  }, [organism, size]);

  if (!organism) {
    return (
      <div
        style={{ width: size, height: size }}
        className={`shrink-0 flex flex-col items-center justify-center text-center bg-[#09090B] border rounded-[2px] p-1 ${
          highlightCrisis ? "border-[#A6192E]/50" : "border-[#29292E]"
        }`}
      >
        <Skull className="w-4 h-4 text-[#9A9690] mb-1" />
        <span className="text-[9px] leading-tight text-[#9A9690] font-mono">
          No Specimen
        </span>
      </div>
    );
  }

  return (
    <canvas
      ref={canvasRef}
      style={{ width: size, height: size }}
      className={`shrink-0 rounded-[2px] border bg-[#09090B] ${
        highlightCrisis ? "border-[#A6192E]/60" : "border-[#29292E]"
      }`}
    />
  );
}

export function LostAgesView({
  liveFrame,
  worldEpoch,
  onBranchRestored,
}: LostAgesViewProps) {
  const [payload, setPayload] = useState<LostAgesPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [kindFilter, setKindFilter] = useState<string>("all");
  const [roleFilter, setRoleFilter] = useState<string>("all");
  const [eraFilter, setEraFilter] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");

  const [selectedMode, setSelectedMode] = useState<"event" | "lineage">("lineage");
  const [selectedEventId, setSelectedEventId] = useState<number | null>(null);
  const [selectedLineageId, setSelectedLineageId] = useState<number | null>(null);

  // Alternative Histories (Replay & Branching)
  const [replayPreview, setReplayPreview] = useState<{
    target_tick: number;
    source_checkpoint_tick: number;
    frame: SimulationFrame;
  } | null>(null);
  const [replayLoading, setReplayLoading] = useState<boolean>(false);
  const [replayError, setReplayError] = useState<string | null>(null);
  const [branchSeedInput, setBranchSeedInput] = useState<string>("");
  const [branchBusy, setBranchBusy] = useState<boolean>(false);
  const [branchNotice, setBranchNotice] = useState<string | null>(null);

  const fetchArchive = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getLostAges({
        kind: kindFilter,
        role: roleFilter,
        era: eraFilter,
        search: searchQuery,
      });
      setPayload(res);
      setSelectedLineageId((prev) => {
        if (prev !== null && res.extinct_lineages.some((r) => r.lineage_id === prev)) {
          return prev;
        }
        return res.extinct_lineages.length > 0
          ? res.extinct_lineages[res.extinct_lineages.length - 1].lineage_id
          : null;
      });
      setSelectedEventId((prev) => {
        if (prev !== null && res.events.some((e) => e.event_id === prev)) {
          return prev;
        }
        return res.events.length > 0 ? res.events[res.events.length - 1].event_id : null;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Lost Ages archive");
    } finally {
      setLoading(false);
    }
  }, [kindFilter, roleFilter, eraFilter, searchQuery]);

  useEffect(() => {
    fetchArchive();
  }, [fetchArchive, worldEpoch]);

  const selfForkResetRef = useRef<boolean>(false);

  // Clear stale replay inspection preview on external epoch / reset
  useEffect(() => {
    setReplayPreview(null);
    setReplayError(null);
    if (selfForkResetRef.current) {
      selfForkResetRef.current = false;
    } else {
      setBranchNotice(null);
    }
  }, [worldEpoch]);

  const selectedLineage: ExtinctLineageRecord | null = useMemo(() => {
    if (!payload || selectedLineageId === null) return null;
    return payload.extinct_lineages.find((r) => r.lineage_id === selectedLineageId) ?? null;
  }, [payload, selectedLineageId]);

  const selectedEvent: WorldHistoryEvent | null = useMemo(() => {
    if (!payload || selectedEventId === null) return null;
    return payload.events.find((e) => e.event_id === selectedEventId) ?? null;
  }, [payload, selectedEventId]);

  const activeTarget = useMemo(() => {
    if (selectedMode === "lineage" && selectedLineage) {
      return {
        label: `Lineage #${selectedLineage.lineage_id}`,
        tick: selectedLineage.last_observed_tick,
        replayAvailable: selectedLineage.replay_available,
        exactCheckpoint: selectedLineage.exact_checkpoint,
        nearestCheckpointTick: selectedLineage.nearest_checkpoint_tick,
      };
    }
    if (selectedMode === "event" && selectedEvent) {
      return {
        label: selectedEvent.title,
        tick: selectedEvent.tick,
        replayAvailable: selectedEvent.replay_available,
        exactCheckpoint: selectedEvent.exact_checkpoint,
        nearestCheckpointTick: selectedEvent.nearest_checkpoint_tick,
      };
    }
    if (selectedEvent) {
      return {
        label: selectedEvent.title,
        tick: selectedEvent.tick,
        replayAvailable: selectedEvent.replay_available,
        exactCheckpoint: selectedEvent.exact_checkpoint,
        nearestCheckpointTick: selectedEvent.nearest_checkpoint_tick,
      };
    }
    if (selectedLineage) {
      return {
        label: `Lineage #${selectedLineage.lineage_id}`,
        tick: selectedLineage.last_observed_tick,
        replayAvailable: selectedLineage.replay_available,
        exactCheckpoint: selectedLineage.exact_checkpoint,
        nearestCheckpointTick: selectedLineage.nearest_checkpoint_tick,
      };
    }
    return null;
  }, [selectedMode, selectedLineage, selectedEvent]);

  const handleInspectHistoricalTick = async (tick: number) => {
    setReplayLoading(true);
    setReplayError(null);
    setBranchNotice(null);
    try {
      const res = await api.inspectReplay(tick);
      setReplayPreview({
        target_tick: res.target_tick,
        source_checkpoint_tick: res.source_checkpoint_tick,
        frame: res.frame,
      });
    } catch (err) {
      setReplayError(err instanceof Error ? err.message : "Historical inspection failed");
    } finally {
      setReplayLoading(false);
    }
  };

  const handleForkBranch = async (checkpointTick: number) => {
    setBranchBusy(true);
    setReplayError(null);
    setBranchNotice(null);
    try {
      const parsedSeed = branchSeedInput.trim() ? Number(branchSeedInput.trim()) : null;
      const body: { checkpoint_tick: number; branch_seed?: number | null } = {
        checkpoint_tick: checkpointTick,
      };
      if (parsedSeed !== null && Number.isFinite(parsedSeed) && parsedSeed >= 0) {
        body.branch_seed = Math.floor(parsedSeed);
      }
      const restored = await api.restoreCheckpoint(body);
      setReplayPreview(null);
      selfForkResetRef.current = true;
      setBranchNotice(
        `Forked active timeline from checkpoint T=${checkpointTick}${
          body.branch_seed !== undefined ? ` (seed ${body.branch_seed})` : " (deterministic seed)"
        }.`
      );
      onBranchRestored(restored);
      await fetchArchive();
    } catch (err) {
      setReplayError(err instanceof Error ? err.message : "Failed to fork branch");
    } finally {
      setBranchBusy(false);
    }
  };

  const timelineMin = payload?.timeline.earliest_tick ?? 0;
  const timelineMax = Math.max(timelineMin + 1, payload?.timeline.latest_tick ?? payload?.tick ?? 1);

  return (
    <div data-testid="lost-ages-view" className="space-y-4 text-[#E9E5DF]">
      {/* Archival Header & Biosphere Ledger */}
      <div className="lab-card p-4 space-y-3 border-[#29292E]">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <History className="w-4 h-4 text-[#A6192E]" />
              <h2 className="text-sm font-semibold tracking-wide uppercase text-[#E9E5DF]">
                The Lost Ages — Archive of Vanished Lineages
              </h2>
              {payload?.timeline?.active_branch_id && (
                <span className="px-2 py-0.5 rounded-[2px] text-[10px] font-mono bg-[#09090B] border border-[#29292E] text-[#9A9690]">
                  branch: {payload.timeline.active_branch_id}
                  {payload.timeline.fork_tick !== null
                    ? ` (fork @ T=${payload.timeline.fork_tick})`
                    : ""}
                </span>
              )}
            </div>
            <p className="text-xs text-[#9A9690] mt-1">
              {payload?.species_vs_lineage_note ??
                "Chronological ledger of actual recorded evolutionary transitions, clades lost to selection, and surviving morphological specimens."}
            </p>
          </div>

          <button
            type="button"
            onClick={fetchArchive}
            disabled={loading}
            className="px-3 py-1.5 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] hover:border-[#E9E5DF]/50 text-xs flex items-center gap-1.5 text-[#E9E5DF] disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh Chronicle
          </button>
        </div>

        {/* Summary Counters */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs">
          <div className="lab-panel p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">World Tick</div>
            <div className="font-mono text-base tabular-nums text-[#E9E5DF]">
              {payload?.tick ?? liveFrame?.tick ?? 0}
            </div>
          </div>
          <div className="lab-panel p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Events Logged</div>
            <div className="font-mono text-base tabular-nums text-[#E9E5DF]">
              {payload?.total_events_recorded ?? 0}
            </div>
          </div>
          <div className="lab-panel p-2.5 border-[#A6192E]/40">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">
              Extinct Lineages
            </div>
            <div className="font-mono text-base tabular-nums text-[#A6192E]">
              {payload?.total_extinct_lineages ?? 0}
            </div>
          </div>
          <div className="lab-panel p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">
              Active Lineages
            </div>
            <div className="font-mono text-base tabular-nums text-[#E9E5DF]">
              {payload?.active_lineages_count ?? 0}
            </div>
          </div>
          <div className="lab-panel p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">
              {payload?.peak_population_known === false ? "Obs Peak (Baseline)" : "Peak Population"}
            </div>
            <div className="font-mono text-base tabular-nums text-[#E9E5DF]">
              {payload?.peak_population_seen ?? 0}{" "}
              <span className="text-[10px] text-[#9A9690]">
                @ T{payload?.peak_population_tick ?? 0}
              </span>
            </div>
          </div>
          <div className="lab-panel p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Living Roles</div>
            <div className="font-mono text-xs tabular-nums text-[#E9E5DF] mt-1">
              H:{payload?.role_counts?.herbivore ?? 0} · O:{payload?.role_counts?.omnivore ?? 0} · C:
              {payload?.role_counts?.carnivore ?? 0}
            </div>
          </div>
        </div>

        {/* Honest migration or error banner */}
        {payload?.migrated_empty && (
          <div className="p-2.5 rounded-[2px] bg-[#09090B] border border-[#29292E] text-xs text-[#9A9690] flex items-center gap-2">
            <AlertTriangle className="w-3.5 h-3.5 text-[#E9E5DF] shrink-0" />
            <span>
              Restored from a historical save format prior to Lost Ages recording. Past extinct clades
              and pre-migration chronicle events are empty rather than fabricated; new history records
              from this tick forward.
            </span>
          </div>
        )}
        {error && (
          <div className="p-2.5 rounded-[2px] bg-[#16080B] border border-[#A6192E] text-xs text-[#E9E5DF]">
            Archive Error: {error}
          </div>
        )}

        {/* Deterministic Factual Archival Synthesis (derived strictly from recorded events & extinct records) */}
        {(() => {
          const digest = synthesizeArchivalNarrative(payload);
          if (digest.length === 0) return null;
          return (
            <div
              data-testid="lost-ages-chronicle-digest"
              className="p-3 rounded-[2px] bg-[#09090B] border border-[#29292E] space-y-2"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono uppercase tracking-wider text-[#9A9690]">
                <span>Archival Synthesis (Measured Chronicle Records Only)</span>
                <span>No inferred motives · Lineage ≠ Biological Species</span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs">
                {digest.map((item) => (
                  <div
                    key={item.id}
                    className={`p-2 rounded-[2px] border ${
                      item.tone === "crisis"
                        ? "bg-[#11090C] border-[#A6192E]/45"
                        : "bg-[#111114] border-[#29292E]"
                    }`}
                  >
                    <div
                      className={`text-[10px] font-mono uppercase tracking-wider mb-0.5 ${
                        item.tone === "crisis" ? "text-[#A6192E]" : "text-[#E9E5DF]"
                      }`}
                    >
                      {item.tag}
                    </div>
                    <p className="text-[11px] text-[#9A9690] leading-relaxed">{item.summary}</p>
                  </div>
                ))}
              </div>
            </div>
          );
        })()}
      </div>

      {/* Filter & Search Bar */}
      <div className="lab-card p-3 flex flex-wrap items-center gap-2.5 text-xs">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-3.5 h-3.5 text-[#9A9690] absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            aria-label="Search archive"
            placeholder="Search tick, lineage #ID, cause, role, era..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full pl-8 pr-2.5 py-1.5 bg-[#09090B] border border-[#29292E] rounded-[2px] text-xs text-[#E9E5DF] placeholder-[#9A9690]/70"
          />
        </div>
        <select
          aria-label="Filter event kind"
          value={kindFilter}
          onChange={(e) => setKindFilter(e.target.value)}
          className="px-2.5 py-1.5 bg-[#09090B] border border-[#29292E] rounded-[2px] text-xs text-[#E9E5DF]"
        >
          {EVENT_KIND_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        <select
          aria-label="Filter role"
          value={roleFilter}
          onChange={(e) => setRoleFilter(e.target.value)}
          className="px-2.5 py-1.5 bg-[#09090B] border border-[#29292E] rounded-[2px] text-xs text-[#E9E5DF]"
        >
          {ROLE_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        <select
          aria-label="Filter stellar era"
          value={eraFilter}
          onChange={(e) => setEraFilter(e.target.value)}
          className="px-2.5 py-1.5 bg-[#09090B] border border-[#29292E] rounded-[2px] text-xs text-[#E9E5DF]"
        >
          {ERA_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
      </div>

      {/* Interactive Chronological Timeline Strip */}
      <div className="lab-card p-3 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span className="font-semibold tracking-wide uppercase text-[#E9E5DF] flex items-center gap-1.5">
            <Clock className="w-3.5 h-3.5 text-[#9A9690]" />
            Chronological Era & Event Axis
          </span>
          <div className="flex items-center gap-3 text-[10px] font-mono text-[#9A9690]">
            <span>
              <span className="inline-block w-2 h-2 bg-[#E9E5DF] mr-1" />
              Normal / Milestone
            </span>
            <span>
              <span className="inline-block w-2 h-2 bg-[#A6192E] mr-1" />
              Extinction / Collapse / Crisis
            </span>
            <span>
              [C] Checkpoints: {payload?.timeline.checkpoints.length ?? 0}
            </span>
          </div>
        </div>

        <div className="relative h-12 bg-[#09090B] border border-[#29292E] rounded-[2px] overflow-hidden">
          {/* Reconstructable interval highlight */}
          {(payload?.timeline.reconstructable_intervals ?? []).map(([a, b], idx) => {
            const left = Math.max(0, ((a - timelineMin) / (timelineMax - timelineMin)) * 100);
            const width = Math.max(
              0.5,
              ((Math.max(a, b) - a) / (timelineMax - timelineMin)) * 100
            );
            return (
              <div
                key={`int-${idx}`}
                title={`Reconstructable interval T=${a}..${b}`}
                style={{ left: `${left}%`, width: `${width}%` }}
                className="absolute bottom-0 h-1.5 bg-[#29292E]"
              />
            );
          })}

          {/* Checkpoint markers */}
          {(payload?.timeline.checkpoints ?? []).map((cp) => {
            const pct = Math.max(
              0.5,
              Math.min(99.5, ((cp.tick - timelineMin) / (timelineMax - timelineMin)) * 100)
            );
            return (
              <div
                key={`cp-${cp.tick}`}
                title={`Saved Checkpoint @ T=${cp.tick}`}
                style={{ left: `${pct}%` }}
                className="absolute top-0 bottom-1.5 w-px bg-[#E9E5DF]/20 pointer-events-none"
              />
            );
          })}

          {/* Event pins */}
          {(payload?.events ?? []).map((ev) => {
            const pct = Math.max(
              1,
              Math.min(99, ((ev.tick - timelineMin) / (timelineMax - timelineMin)) * 100)
            );
            const crisis = isCrisisOrExtinctionEvent(ev);
            const selected = selectedMode === "event" && selectedEventId === ev.event_id;
            return (
              <button
                key={`pin-${ev.event_id}`}
                type="button"
                title={`T=${ev.tick} · ${ev.title}`}
                onClick={() => {
                  setSelectedMode("event");
                  setSelectedEventId(ev.event_id);
                  setReplayPreview(null);
                  setReplayError(null);
                }}
                style={{ left: `${pct}%` }}
                className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 transition-transform ${
                  selected ? "scale-150 z-20 ring-1 ring-[#E9E5DF]" : "hover:scale-125 z-10"
                } ${
                  crisis
                    ? "w-2 h-5 bg-[#A6192E]"
                    : ev.kind === "stellar_era"
                    ? "w-1.5 h-6 bg-[#E9E5DF]/75"
                    : "w-1.5 h-3.5 bg-[#9A9690]/85"
                } rounded-[1px]`}
              />
            );
          })}
        </div>

        <div className="flex justify-between text-[10px] font-mono tabular-nums text-[#9A9690]">
          <span>T={timelineMin}</span>
          <span>
            Reconstructable:{" "}
            {payload?.timeline.reconstructable_intervals?.length
              ? payload.timeline.reconstructable_intervals
                  .map(([a, b]) => `[${a}–${b}]`)
                  .join(", ")
              : "None"}
          </span>
          <span>T={timelineMax}</span>
        </div>
      </div>

      {/* Main Split Grid: Chronicle + Extinct Archive (left 7 cols) | Specimen & Alternative History (right 5 cols) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <div className="xl:col-span-7 space-y-4">
          {/* Extinct Lineage Archive Cards */}
          <div className="lab-card p-3 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold tracking-wide uppercase text-[#E9E5DF] flex items-center gap-1.5">
                <Skull className="w-3.5 h-3.5 text-[#A6192E]" />
                Extinct Lineages ({payload?.extinct_lineages.length ?? 0})
              </span>
              <span className="text-[10px] font-mono text-[#9A9690]">
                Procedural specimens from retained terminal organisms
              </span>
            </div>

            {!payload || payload.extinct_lineages.length === 0 ? (
              <div className="lab-panel p-6 text-center text-xs text-[#9A9690]">
                No extinct lineages recorded matching the current filters yet.
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 max-h-[430px] overflow-y-auto pr-1">
                {payload.extinct_lineages
                  .slice()
                  .reverse()
                  .map((rec) => {
                    const selected =
                      selectedMode === "lineage" && selectedLineageId === rec.lineage_id;
                    const roleColor =
                      OBSERVER_ROLE_COLORS[rec.founder_role] ?? OBSERVER_TOKENS.bone;
                    return (
                      <button
                        key={rec.lineage_id}
                        type="button"
                        onClick={() => {
                          setSelectedMode("lineage");
                          setSelectedLineageId(rec.lineage_id);
                          setReplayPreview(null);
                          setReplayError(null);
                        }}
                        className={`text-left p-2.5 rounded-[2px] border transition-colors flex gap-2.5 ${
                          selected
                            ? "bg-[#16161B] border-[#E9E5DF]"
                            : "bg-[#09090B] border-[#29292E] hover:border-[#A6192E]/70"
                        }`}
                      >
                        <SpecimenCanvas
                          organism={rec.last_organism?.render ?? null}
                          size={72}
                          highlightCrisis={rec.total_members >= 2}
                        />
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="flex items-center justify-between gap-1">
                            <span className="font-mono text-xs font-semibold text-[#E9E5DF]">
                              Lineage #{rec.lineage_id}
                            </span>
                            <span
                              style={{ color: roleColor }}
                              className="text-[10px] uppercase font-mono tracking-wider"
                            >
                              {rec.founder_role}
                            </span>
                          </div>
                          <div className="text-[10px] font-mono tabular-nums text-[#9A9690]">
                            T{rec.first_observed_tick} → T{rec.last_observed_tick} ·{" "}
                            {rec.peak_population_known === false ? "Obs Peak" : "Peak"}{" "}
                            <span className="text-[#E9E5DF]">{rec.peak_population}</span> · Max G
                            {rec.total_generations}
                          </div>
                          {rec.peak_population_known === false && (
                            <div className="text-[9px] font-mono text-[#9A9690]">
                              Legacy baseline @ T{rec.peak_population_tick} (lifetime peak unknown)
                            </div>
                          )}
                          <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                            <span
                              className={`px-1.5 py-0.5 rounded-[2px] border font-mono ${
                                rec.stellar_era_at_extinction === "collapse"
                                  ? "bg-[#A6192E]/20 border-[#A6192E] text-[#E9E5DF]"
                                  : "bg-[#111114] border-[#29292E] text-[#9A9690]"
                              }`}
                            >
                              {rec.stellar_era_at_extinction}
                            </span>
                            <span className="px-1.5 py-0.5 rounded-[2px] bg-[#111114] border border-[#29292E] text-[#9A9690] font-mono truncate max-w-[130px]">
                              {rec.cause_of_last_death ?? "unknown"}
                            </span>
                            {!rec.replay_available && (
                              <span className="text-[9px] font-mono text-[#9A9690]/80">
                                no replay
                              </span>
                            )}
                          </div>
                        </div>
                      </button>
                    );
                  })}
              </div>
            )}
          </div>

          {/* Chronological Event Ledger */}
          <div className="lab-card p-3 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold tracking-wide uppercase text-[#E9E5DF]">
                World Chronicle ({payload?.events.length ?? 0})
              </span>
              <span className="text-[10px] font-mono text-[#9A9690]">Newest first</span>
            </div>

            {!payload || payload.events.length === 0 ? (
              <div className="lab-panel p-5 text-center text-xs text-[#9A9690]">
                No recorded events match the active filters.
              </div>
            ) : (
              <div className="space-y-1.5 max-h-[300px] overflow-y-auto pr-1">
                {payload.events
                  .slice()
                  .reverse()
                  .map((ev) => {
                    const crisis = isCrisisOrExtinctionEvent(ev);
                    const selected = selectedMode === "event" && selectedEventId === ev.event_id;
                    return (
                      <button
                        key={ev.event_id}
                        type="button"
                        onClick={() => {
                          setSelectedMode("event");
                          setSelectedEventId(ev.event_id);
                          setReplayPreview(null);
                          setReplayError(null);
                        }}
                        className={`w-full text-left p-2 rounded-[2px] border text-xs transition-colors ${
                          selected
                            ? "bg-[#16161B] border-[#E9E5DF]"
                            : crisis
                            ? "bg-[#11090C] border-[#A6192E]/50 hover:border-[#A6192E]"
                            : "bg-[#09090B] border-[#29292E] hover:border-[#E9E5DF]/50"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2 min-w-0">
                            <span className="font-mono text-[11px] tabular-nums text-[#E9E5DF]">
                              [T={ev.tick}]
                            </span>
                            <span
                              className={`text-[10px] font-mono uppercase px-1.5 py-0.5 rounded-[2px] border ${
                                crisis
                                  ? "border-[#A6192E] text-[#E9E5DF] bg-[#A6192E]/20"
                                  : "border-[#29292E] text-[#9A9690] bg-[#111114]"
                              }`}
                            >
                              {ev.kind}
                            </span>
                            <span className="font-medium text-[#E9E5DF] truncate">{ev.title}</span>
                          </div>
                          <span className="text-[10px] font-mono text-[#9A9690]">
                            {ev.stellar_era}
                          </span>
                        </div>
                        <p className="text-[11px] text-[#9A9690] mt-1 leading-relaxed">
                          {ev.detail}
                        </p>
                      </button>
                    );
                  })}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Selected Specimen / Event Inspector + Alternative Histories */}
        <div className="xl:col-span-5 space-y-4">
          {selectedMode === "lineage" && selectedLineage ? (
            <div data-testid="selected-lineage-panel" className="lab-card p-4 space-y-3">
              <div className="flex items-start gap-3">
                <SpecimenCanvas
                  organism={selectedLineage.last_organism?.render ?? null}
                  size={96}
                  highlightCrisis
                />
                <div className="flex-1 min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center justify-between gap-1">
                    <h3 className="text-sm font-semibold font-mono text-[#E9E5DF]">
                      Lineage #{selectedLineage.lineage_id}
                    </h3>
                    <span className="px-2 py-0.5 rounded-[2px] text-[10px] font-mono uppercase bg-[#A6192E]/20 border border-[#A6192E] text-[#E9E5DF]">
                      {selectedLineage.extinction_category}
                    </span>
                  </div>
                  <div className="text-xs text-[#9A9690]">
                    Role: <span className="text-[#E9E5DF]">{selectedLineage.founder_role}</span> ·
                    Strain: <span className="text-[#E9E5DF] font-mono">{selectedLineage.strain_id}</span>
                    {selectedLineage.parent_lineage_id !== null
                      ? ` · Parent Clade #${selectedLineage.parent_lineage_id}`
                      : " · Founding Clade"}
                  </div>
                  <div className="text-[11px] font-mono tabular-nums text-[#9A9690]">
                    Observed T{selectedLineage.first_observed_tick} – T
                    {selectedLineage.last_observed_tick} · Peak{" "}
                    {selectedLineage.peak_population} (@ T{selectedLineage.peak_population_tick})
                  </div>
                  <div className="text-[11px] font-mono tabular-nums text-[#9A9690]">
                    Members: {selectedLineage.total_members} · Generations:{" "}
                    {selectedLineage.total_generations} · Offspring:{" "}
                    {selectedLineage.total_offspring}
                  </div>
                </div>
              </div>

              {selectedLineage.specimen_retained && selectedLineage.last_organism ? (
                <>
                  {/* Specimen Integrity & Provenance Banner */}
                  <div className="flex flex-wrap items-center justify-between gap-1.5 px-2.5 py-1.5 rounded-[2px] bg-[#09090B] border border-[#29292E] text-[10px] font-mono">
                    <span className="text-[#9A9690]">
                      Last Retained Specimen #{selectedLineage.last_organism.id} · Era:{" "}
                      <strong className="text-[#E9E5DF]">{selectedLineage.stellar_era_at_extinction}</strong>
                    </span>
                    <span
                      data-testid="specimen-verification-badge"
                      className={`px-1.5 py-0.5 rounded-[2px] border ${
                        selectedLineage.specimen_verification_status === "verified_against_retained_record"
                          ? "bg-[#16161B] border-[#E9E5DF]/45 text-[#E9E5DF]"
                          : "bg-[#111114] border-[#29292E] text-[#9A9690]"
                      }`}
                    >
                      {selectedLineage.specimen_verification_status === "verified_against_retained_record"
                        ? "Verified vs Retained Dead Record"
                        : "Archived Snapshot (Dead Record Rotated)"}
                    </span>
                  </div>

                  {/* Tier 1: Measured Heritable Genotype */}
                  <div className="lab-panel p-2.5 space-y-2">
                    <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-[#9A9690] border-b border-[#29292E] pb-1">
                      <span>1. Measured Heritable Genotype</span>
                      <span className="font-mono">Allelic Values</span>
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-x-3 gap-y-1 text-[11px] font-mono tabular-nums">
                      {Object.entries(selectedLineage.last_organism.genetics).map(([k, v]) => (
                        <div key={k} className="flex justify-between gap-1">
                          <span className="text-[#9A9690] truncate">{formatTraitLabel(k)}</span>
                          <span className="text-[#E9E5DF]">{v}</span>
                        </div>
                      ))}
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1.5 border-t border-[#29292E]/70 text-[11px]">
                      <div>
                        <div className="text-[10px] uppercase tracking-wider text-[#9A9690] flex items-center gap-1 mb-0.5">
                          <Sparkles className="w-3 h-3 text-[#E9E5DF]" />
                          Morphology Loci
                        </div>
                        {selectedLineage.last_organism.morphology ? (
                          <div className="space-y-0.5 font-mono tabular-nums">
                            <div className="flex justify-between">
                              <span className="text-[#9A9690]">Ocular Crest</span>
                              <span>{selectedLineage.last_organism.morphology.ocular_crest.toFixed(3)}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-[#9A9690]">Chitin Shell</span>
                              <span>{selectedLineage.last_organism.morphology.chitin_shell.toFixed(3)}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-[#9A9690]">Thermal Mantle</span>
                              <span>{selectedLineage.last_organism.morphology.thermal_mantle.toFixed(3)}</span>
                            </div>
                          </div>
                        ) : (
                          <div className="text-[#9A9690] font-mono text-[10px]">Morphology disabled</div>
                        )}
                      </div>

                      <div>
                        <div className="text-[10px] uppercase tracking-wider text-[#9A9690] flex items-center gap-1 mb-0.5">
                          <Radio className="w-3 h-3 text-[#E9E5DF]" />
                          Signaling Gains
                        </div>
                        {selectedLineage.last_organism.communication ? (
                          <div className="space-y-0.5 font-mono tabular-nums">
                            <div className="flex justify-between">
                              <span className="text-[#9A9690]">Emission Gain</span>
                              <span>{selectedLineage.last_organism.communication.emission_gain.toFixed(3)}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-[#9A9690]">Receiver Gain</span>
                              <span>{selectedLineage.last_organism.communication.receiver_gain.toFixed(3)}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-[#9A9690]">Range Invest</span>
                              <span>{selectedLineage.last_organism.communication.range_investment.toFixed(3)}</span>
                            </div>
                          </div>
                        ) : (
                          <div className="text-[#9A9690] font-mono text-[10px]">Signaling disabled</div>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Tier 2: Derived Phenotype & Bioenergetic Trade-offs */}
                  <div className="lab-panel p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-[#9A9690] border-b border-[#29292E] pb-1">
                      <span>2. Derived Phenotype &amp; Trade-offs</span>
                      <span className="font-mono">{selectedLineage.last_organism.render.shp}</span>
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-x-3 gap-y-1 text-[11px] font-mono tabular-nums">
                      <div className="flex justify-between">
                        <span className="text-[#9A9690]">Radius</span>
                        <span>{selectedLineage.last_organism.render.r}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[#9A9690]">Max Speed</span>
                        <span>{selectedLineage.last_organism.render.spd}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[#9A9690]">Base Vision</span>
                        <span>{selectedLineage.last_organism.render.vr}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[#9A9690]">Armor Mitig.</span>
                        <span>{Math.round((selectedLineage.last_organism.render.arm ?? 0) * 100)}%</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[#9A9690]">Energy Cap</span>
                        <span>{selectedLineage.last_organism.render.me}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[#9A9690]">Max Health</span>
                        <span>{selectedLineage.last_organism.render.mh}</span>
                      </div>
                    </div>
                  </div>

                  {/* Tier 3: Observed Lifecycle & Signaling Statistics */}
                  <div className="lab-panel p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-[#9A9690] border-b border-[#29292E] pb-1">
                      <span>3. Observed Lifecycle &amp; Signaling</span>
                      <span className="font-mono text-[#A6192E]">
                        {selectedLineage.last_organism.cause_of_death ?? "unknown"}
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] font-mono tabular-nums">
                      <div className="flex justify-between">
                        <span className="text-[#9A9690]">Terminal Gen / Age</span>
                        <span>
                          G{selectedLineage.last_organism.generation} · {selectedLineage.last_organism.age}t
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[#9A9690]">Realized Offspring</span>
                        <span>{selectedLineage.last_organism.offspring_count}</span>
                      </div>
                      {selectedLineage.last_organism.comm_stats && (
                        <>
                          <div className="flex justify-between">
                            <span className="text-[#9A9690]">Pulses Tx / Rx</span>
                            <span>
                              {selectedLineage.last_organism.comm_stats.signals_emitted_count} /{" "}
                              {selectedLineage.last_organism.comm_stats.signals_received_count}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-[#9A9690]">Signal Energy</span>
                            <span>
                              -{selectedLineage.last_organism.comm_stats.comm_energy_spent_total.toFixed(3)}
                            </span>
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                </>
              ) : (
                <div className="lab-panel p-3 text-xs text-[#9A9690]">
                  <span data-testid="specimen-verification-badge" className="font-mono text-[#E9E5DF] block mb-1">
                    Specimen Not Retained
                  </span>
                  Terminal specimen geometry was not retained in this record. No specimen traits
                  have been fabricated.
                </div>
              )}
            </div>
          ) : selectedEvent ? (
            <div data-testid="selected-event-panel" className="lab-card p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs text-[#E9E5DF]">[T={selectedEvent.tick}]</span>
                <span
                  className={`px-2 py-0.5 rounded-[2px] text-[10px] font-mono uppercase border ${
                    isCrisisOrExtinctionEvent(selectedEvent)
                      ? "bg-[#A6192E]/20 border-[#A6192E] text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690]"
                  }`}
                >
                  {selectedEvent.kind} · {selectedEvent.severity}
                </span>
              </div>
              <h3 className="text-sm font-semibold text-[#E9E5DF]">{selectedEvent.title}</h3>
              <p className="text-xs text-[#9A9690] leading-relaxed">{selectedEvent.detail}</p>
              <div className="lab-panel p-2.5 text-[11px] font-mono space-y-1">
                <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">
                  Recorded Telemetry Payload
                </div>
                <pre className="whitespace-pre-wrap break-all text-[#E9E5DF]/85 text-[10px]">
                  {JSON.stringify(selectedEvent.data, null, 2)}
                </pre>
              </div>
            </div>
          ) : (
            <div className="lab-card p-6 text-center text-xs text-[#9A9690]">
              Select any archived event or extinct lineage to inspect historical details and branch
              options.
            </div>
          )}

          {/* Alternative Histories (Replay & Branching Integration) */}
          <div data-testid="alternative-histories-panel" className="lab-card p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wide text-[#E9E5DF] flex items-center gap-1.5">
                <GitBranch className="w-3.5 h-3.5 text-[#E9E5DF]" />
                Alternative Histories
              </span>
              {activeTarget && (
                <span className="text-[10px] font-mono text-[#9A9690]">
                  {activeTarget.label} @ T={activeTarget.tick}
                </span>
              )}
            </div>

            {!activeTarget ? (
              <p className="text-xs text-[#9A9690]">
                Select an event or extinct lineage to inspect historical state or branch the
                timeline.
              </p>
            ) : (
              <div className="space-y-2.5">
                {activeTarget.replayAvailable ? (
                  <div className="lab-panel p-2.5 text-xs space-y-2 border-[#29292E]">
                    <div className="flex items-center justify-between">
                      <span className="text-[#E9E5DF] font-mono text-[11px]">
                        Historical State Available @ T={activeTarget.tick}
                      </span>
                      {activeTarget.nearestCheckpointTick !== null && (
                        <span className="text-[10px] font-mono text-[#9A9690]">
                          Checkpoint T={activeTarget.nearestCheckpointTick}
                        </span>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => handleInspectHistoricalTick(activeTarget.tick)}
                      disabled={replayLoading}
                      className="w-full py-1.5 px-3 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#E9E5DF]/40 text-xs text-[#E9E5DF] flex items-center justify-center gap-1.5 disabled:opacity-50"
                    >
                      <Eye className="w-3.5 h-3.5" />
                      {replayLoading
                        ? "Reconstructing..."
                        : `Inspect Historical World @ T=${activeTarget.tick}`}
                    </button>
                  </div>
                ) : (
                  <div className="lab-panel p-2.5 text-xs text-[#9A9690] border-[#29292E]">
                    Historical State Unavailable for exact T={activeTarget.tick} (outside active
                    checkpoint & journal window).
                  </div>
                )}

                {activeTarget.nearestCheckpointTick !== null && (
                  <div className="lab-panel p-2.5 space-y-2 border-[#29292E]">
                    <div className="text-[11px] font-mono text-[#9A9690]">
                      Fork isolated timeline from nearest retained checkpoint (T=
                      {activeTarget.nearestCheckpointTick}):
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        type="number"
                        min={0}
                        placeholder="Optional new seed (blank = deterministic)"
                        value={branchSeedInput}
                        onChange={(e) => setBranchSeedInput(e.target.value)}
                        className="flex-1 min-w-[160px] px-2.5 py-1.5 bg-[#09090B] border border-[#29292E] rounded-[2px] text-xs font-mono text-[#E9E5DF]"
                      />
                      <button
                        type="button"
                        onClick={() => handleForkBranch(activeTarget.nearestCheckpointTick!)}
                        disabled={branchBusy}
                        className="px-3 py-1.5 rounded-[2px] bg-[#A6192E]/25 hover:bg-[#A6192E]/40 border border-[#A6192E] text-xs text-[#E9E5DF] flex items-center gap-1.5 disabled:opacity-50"
                      >
                        <GitBranch className="w-3.5 h-3.5" />
                        {branchBusy
                          ? "Forking..."
                          : `Fork Branch @ T=${activeTarget.nearestCheckpointTick}`}
                      </button>
                    </div>
                  </div>
                )}

                {branchNotice && (
                  <div className="p-2 rounded-[2px] bg-[#09090B] border border-[#E9E5DF]/50 text-xs text-[#E9E5DF]">
                    {branchNotice}
                  </div>
                )}
                {replayError && (
                  <div className="p-2 rounded-[2px] bg-[#16080B] border border-[#A6192E] text-xs text-[#E9E5DF]">
                    {replayError}
                  </div>
                )}

                {replayPreview && (
                  <div
                    data-testid="replay-inline-preview"
                    className="lab-panel p-3 space-y-2 border-[#E9E5DF]/40 text-xs"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[#E9E5DF] font-semibold">
                        Reconstructed Snapshot T={replayPreview.target_tick}
                      </span>
                      <span className="text-[10px] font-mono text-[#9A9690]">
                        via Checkpoint T={replayPreview.source_checkpoint_tick}
                      </span>
                    </div>
                    <div className="grid grid-cols-3 gap-2 font-mono text-[11px] tabular-nums">
                      <div>
                        Pop:{" "}
                        <strong className="text-[#E9E5DF]">
                          {replayPreview.frame.organisms.length}
                        </strong>
                      </div>
                      <div>
                        Food:{" "}
                        <strong className="text-[#E9E5DF]">
                          {replayPreview.frame.foods.length}
                        </strong>
                      </div>
                      <div>
                        Temp:{" "}
                        <strong className="text-[#E9E5DF]">
                          {replayPreview.frame.environment.ambient_temperature.toFixed(1)}°C
                        </strong>
                      </div>
                    </div>
                    {replayPreview.frame.environment.stellar_summary?.enabled && (
                      <div className="text-[10px] font-mono text-[#9A9690]">
                        Stellar Regime:{" "}
                        {replayPreview.frame.environment.stellar_summary.era_label} (
                        {replayPreview.frame.environment.stellar_summary.stellar_productivity.toFixed(
                          2
                        )}
                        x prod)
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
export default LostAgesView;
