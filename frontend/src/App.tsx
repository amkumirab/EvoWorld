import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Brain,
  Bug,
  Compass,
  Dna,
  Eye,
  FastForward,
  Flame,
  FlaskConical,
  GitBranch,
  Globe,
  HelpCircle,
  History,
  Layers,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  PlusCircle,
  Radio,
  RotateCcw,
  Route,
  Settings as SettingsIcon,
  Sparkles,
  StepForward,
  Thermometer,
  Wrench,
} from "lucide-react";
import { api } from "./api/client";
import { AncestryView } from "./components/AncestryView";
import { EvolutionDashboard } from "./components/EvolutionDashboard";
import { ExperimentLab } from "./components/ExperimentLab";
import { GeneticsLab } from "./components/GeneticsLab";
import { LostAgesView } from "./components/LostAgesView";
import { NeuroResearchLab } from "./components/NeuroResearchLab";
import { OrganismInspector } from "./components/OrganismInspector";
import { SettingsView } from "./components/SettingsView";
import { WelcomeModal } from "./components/WelcomeModal";
import { WorldCanvas } from "./components/WorldCanvas";
import type {
  HeatmapData,
  HeatmapMode,
  OrganismDetails,
  RenderSettings,
  SimulationConfig,
  SimulationFrame,
  TerrainSummary,
} from "./types/evoworld";

type TabId = "live" | "dashboard" | "genetics" | "ancestry" | "lost_ages" | "experiments" | "neuro" | "settings";

const TABS: { id: TabId; label: string; icon: React.ReactNode }[] = [
  { id: "live", label: "Live World", icon: <Globe className="w-3.5 h-3.5" /> },
  { id: "dashboard", label: "Evolution Dashboard", icon: <BarChart3 className="w-3.5 h-3.5" /> },
  { id: "genetics", label: "Genetics Lab", icon: <Dna className="w-3.5 h-3.5" /> },
  { id: "ancestry", label: "Ancestry", icon: <GitBranch className="w-3.5 h-3.5" /> },
  { id: "lost_ages", label: "The Lost Ages", icon: <History className="w-3.5 h-3.5" /> },
  { id: "experiments", label: "Experiment Lab", icon: <FlaskConical className="w-3.5 h-3.5" /> },
  { id: "neuro", label: "Neuro & Replay", icon: <Brain className="w-3.5 h-3.5" /> },
  { id: "settings", label: "Settings", icon: <SettingsIcon className="w-3.5 h-3.5" /> },
];

const SPEEDS = [0.5, 1, 2, 5, 10];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("live");
  const [frame, setFrame] = useState<SimulationFrame | null>(null);
  const [terrain, setTerrain] = useState<TerrainSummary | null>(null);
  const [heatmaps, setHeatmaps] = useState<HeatmapData | null>(null);
  const [config, setConfig] = useState<SimulationConfig | null>(null);
  const [selectedOrgId, setSelectedOrgId] = useState<number | null>(null);
  const [inspectedOrg, setInspectedOrg] = useState<OrganismDetails | null>(null);
  const [selectionNotice, setSelectionNotice] = useState<string | null>(null);
  const [compareOrg, setCompareOrg] = useState<OrganismDetails | null>(null);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [wsError, setWsError] = useState<string | null>(null);
  const [worldEpoch, setWorldEpoch] = useState<number>(0);

  const [sandboxOpen, setSandboxOpen] = useState<boolean>(false);
  const [sandboxClickAction, setSandboxClickAction] = useState<
    "off" | "herbivore" | "carnivore" | "food"
  >("off");
  const [observerMode, setObserverMode] = useState<boolean>(false);
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(true);
  const [observerInspectorOpen, setObserverInspectorOpen] = useState<boolean>(false);
  const [welcomeOpen, setWelcomeOpen] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("evoworld_rc1_welcome_dismissed") !== "1";
    } catch {
      return false;
    }
  });

  const dismissWelcome = useCallback(() => {
    setWelcomeOpen(false);
    try {
      window.localStorage.setItem("evoworld_rc1_welcome_dismissed", "1");
    } catch {
      // ignore storage errors
    }
  }, []);

  const [renderSettings, setRenderSettings] = useState<RenderSettings>(() => {
    const prefersReduced =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    return {
      showVisionRadius: false,
      showEnergyBars: true,
      showTerrainGrid: false,
      showDayNightTint: true,
      showAtmosphere: true,
      showCommunication: true,
      reducedMotion: prefersReduced,
      showTrails: false,
      trackSelected: false,
      heatmapMode: "off",
    };
  });

  const wsRef = useRef<WebSocket | null>(null);
  const lastWorldIdRef = useRef<string | null>(null);
  const retiredWorldIdsRef = useRef<Set<string>>(new Set());
  const lastFrameSeqRef = useRef<number>(-1);
  const lastTickRef = useRef<number>(-1);
  const epochRef = useRef<number>(0);

  const syncFrame = useCallback((next: SimulationFrame, allowRegression = false) => {
    const prevWorldId = lastWorldIdRef.current;
    const nextWorldId = next.world_id;

    if (nextWorldId) {
      if (nextWorldId !== prevWorldId) {
        if (!allowRegression && retiredWorldIdsRef.current.has(nextWorldId)) {
          return;
        }
        if (prevWorldId !== null) {
          retiredWorldIdsRef.current.add(prevWorldId);
          if (retiredWorldIdsRef.current.size > 64) {
            const first = retiredWorldIdsRef.current.values().next().value;
            if (first !== undefined) retiredWorldIdsRef.current.delete(first);
          }
          // World switched externally (backend restart, another-tab reset, branch restore, save import)
          setSelectedOrgId(null);
          setInspectedOrg(null);
          setSelectionNotice(null);
          setCompareOrg(null);
          setSandboxClickAction("off");
          epochRef.current += 1;
          setWorldEpoch(epochRef.current);
          api
            .getConfig()
            .then((cfg) => setConfig(cfg))
            .catch(() => {});
          if (!next.terrain) {
            api
              .getState(true, false)
              .then((full) => {
                if (full.world_id === nextWorldId && full.terrain) {
                  setTerrain(full.terrain);
                }
              })
              .catch(() => {});
          }
        }
        lastWorldIdRef.current = nextWorldId;
        lastFrameSeqRef.current = typeof next.frame_seq === "number" ? next.frame_seq : -1;
        lastTickRef.current = next.tick;
        setFrame(next);
        if (next.terrain) setTerrain(next.terrain);
        if (next.heatmaps) setHeatmaps(next.heatmaps);
        return;
      }

      if (typeof next.frame_seq === "number" && lastFrameSeqRef.current >= 0) {
        if (!allowRegression && next.frame_seq < lastFrameSeqRef.current) {
          return;
        }
        if (!allowRegression && next.frame_seq === lastFrameSeqRef.current && next.tick < lastTickRef.current) {
          return;
        }
        lastFrameSeqRef.current = next.frame_seq;
      } else if (!allowRegression && next.tick < lastTickRef.current) {
        return;
      }
      lastTickRef.current = next.tick;
      setFrame(next);
      if (next.terrain) setTerrain(next.terrain);
      if (next.heatmaps) setHeatmaps(next.heatmaps);
      return;
    }

    if (!allowRegression && next.tick < lastTickRef.current) {
      return;
    }
    lastTickRef.current = next.tick;
    setFrame(next);
    if (next.terrain) setTerrain(next.terrain);
    if (next.heatmaps) setHeatmaps(next.heatmaps);
  }, []);

  const loadInitial = useCallback(async (allowRegression = true) => {
    try {
      const [st, cfg] = await Promise.all([api.getState(true, false), api.getConfig()]);
      syncFrame(st, allowRegression);
      setConfig(cfg);
      setWsError(null);
      if (allowRegression) {
        epochRef.current += 1;
        setWorldEpoch(epochRef.current);
      }
    } catch {
      // backend may still be starting
    }
  }, [syncFrame]);

  useEffect(() => {
    loadInitial(true);
  }, [loadInitial]);

  // WebSocket live stream with clean timer teardown and exponential backoff
  useEffect(() => {
    let alive = true;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let retryDelayMs = 1000;
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/simulation`;

    const connect = () => {
      if (!alive) return;
      try {
        const ws = new WebSocket(wsUrl);
        wsRef.current = ws;
        ws.onopen = () => {
          if (alive) {
            retryDelayMs = 1000;
            setWsConnected(true);
            setWsError(null);
          }
        };
        ws.onmessage = (ev) => {
          if (!alive) return;
          try {
            const payload = JSON.parse(ev.data);
            if (payload.type === "error") {
              setWsError(payload.detail ?? "WebSocket error");
              return;
            }
            const simFrame = payload as SimulationFrame;
            syncFrame(simFrame, false);
          } catch {
            // ignore non-JSON
          }
        };
        ws.onclose = () => {
          if (alive) {
            setWsConnected(false);
            const delay = retryDelayMs;
            retryDelayMs = Math.min(5000, Math.round(retryDelayMs * 1.6));
            reconnectTimer = setTimeout(connect, delay);
          }
        };
        ws.onerror = () => {
          ws.close();
        };
      } catch {
        setWsConnected(false);
      }
    };

    connect();
    return () => {
      alive = false;
      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, [syncFrame]);

  // Poll heatmaps only when heatmap overlay is active
  useEffect(() => {
    if (renderSettings.heatmapMode === "off") return;
    let cancelled = false;
    api
      .getState(false, true)
      .then((st) => {
        if (!cancelled && st.heatmaps) setHeatmaps(st.heatmaps);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [renderSettings.heatmapMode, frame?.tick ? Math.floor(frame.tick / 5) : 0]);

  // Poll inspected organism details and preserve context if organism disappears
  useEffect(() => {
    if (selectedOrgId === null) {
      setInspectedOrg(null);
      setSelectionNotice(null);
      return;
    }
    let cancelled = false;
    api
      .inspectOrganism(selectedOrgId)
      .then((d) => {
        if (!cancelled) {
          setInspectedOrg(d);
          setSelectionNotice(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setInspectedOrg(null);
          const msg = err instanceof Error ? err.message : "";
          setSelectionNotice(
            `Organism #${selectedOrgId} is no longer in live or retained history records${msg ? ` (${msg})` : ""}.`
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedOrgId, frame?.tick ? Math.floor(frame.tick / 3) : 0]);

  const handleToggleRun = useCallback(async () => {
    if (!frame) return;
    try {
      if (frame.running) {
        await api.pause();
      } else {
        await api.start();
      }
      const st = await api.getState(false);
      syncFrame(st, false);
      setWsError(null);
    } catch (err) {
      setWsError(err instanceof Error ? err.message : "Failed toggling simulation state");
    }
  }, [frame, syncFrame]);

  const handleStep = useCallback(async (ticks: number) => {
    try {
      const st = await api.step(ticks);
      syncFrame(st, false);
      setWsError(null);
    } catch (err) {
      setWsError(err instanceof Error ? err.message : "Failed stepping simulation");
    }
  }, [syncFrame]);

  const enterObserverMode = useCallback(() => {
    setSandboxClickAction("off");
    setSandboxOpen(false);
    setActiveTab("live");
    setObserverMode(true);
  }, []);

  // Keyboard shortcuts when not focused in inputs or blocked by active modal dialogs
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (welcomeOpen) {
        if (e.key === "Escape") {
          e.preventDefault();
          dismissWelcome();
        }
        return;
      }
      if (document.querySelector('[role="dialog"][aria-modal="true"]')) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        handleToggleRun();
      } else if (e.key === "s" || e.key === "S") {
        handleStep(1);
      } else if (e.key === "v" || e.key === "V") {
        setRenderSettings((s) => ({ ...s, showVisionRadius: !s.showVisionRadius }));
      } else if (e.key === "t" || e.key === "T") {
        setRenderSettings((s) => ({ ...s, showTrails: !s.showTrails }));
      } else if (e.key === "o" || e.key === "O") {
        if (observerMode) {
          setObserverMode(false);
        } else {
          enterObserverMode();
        }
      } else if (e.key === "i" || e.key === "I") {
        if (observerMode) {
          setObserverInspectorOpen((v) => !v);
        } else {
          setInspectorOpen((v) => !v);
        }
      } else if (e.key === "Escape") {
        if (selectedOrgId !== null || sandboxClickAction !== "off") {
          setSelectedOrgId(null);
          setSandboxClickAction("off");
        } else if (observerMode) {
          setObserverMode(false);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleToggleRun, handleStep, observerMode, enterObserverMode, welcomeOpen, dismissWelcome, selectedOrgId, sandboxClickAction]);

  const handleReset = async (scenarioId?: string, opts?: { rethrow?: boolean }) => {
    try {
      const st = await api.reset({ scenario_id: scenarioId });
      syncFrame(st, true);
      epochRef.current += 1;
      setWorldEpoch(epochRef.current);
      setSelectedOrgId(null);
      setSelectionNotice(null);
      setCompareOrg(null);
      setSandboxClickAction("off");
      setWsError(null);
      const cfg = await api.getConfig();
      setConfig(cfg);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed resetting simulation";
      setWsError(message);
      if (opts?.rethrow) {
        throw err instanceof Error ? err : new Error(message);
      }
    }
  };

  const handleResetWithConfig = async (cfg: SimulationConfig) => {
    const st = await api.reset({ config: cfg });
    syncFrame(st, true);
    epochRef.current += 1;
    setWorldEpoch(epochRef.current);
    setSelectedOrgId(null);
    setSelectionNotice(null);
    setCompareOrg(null);
    setWsError(null);
    setConfig(await api.getConfig());
  };

  const handleSpeed = async (spd: number) => {
    try {
      await api.setSpeed(spd);
      setFrame((prev) => (prev ? { ...prev, speed_multiplier: spd } : prev));
    } catch (err) {
      setWsError(err instanceof Error ? err.message : "Failed changing simulation speed");
    }
  };

  const handleSandboxClickWorld = async (wx: number, wy: number) => {
    if (sandboxClickAction === "off") return;
    try {
      const res =
        sandboxClickAction === "food"
          ? await api.sandboxIntervene({ action: "spawn_food", x: wx, y: wy, count: 5 })
          : await api.sandboxIntervene({
              action: "spawn_organism",
              x: wx,
              y: wy,
              role: sandboxClickAction,
              count: 1,
            });
      syncFrame(res.frame, false);
    } catch (err) {
      setWsError(err instanceof Error ? err.message : "Sandbox intervention failed");
    }
  };

  const metrics = frame?.metrics as Record<string, number> | undefined;
  const herbCount =
    metrics?.herbivores ?? frame?.organisms.filter((o) => o.role === "herbivore").length ?? 0;
  const omniCount =
    metrics?.omnivores ?? frame?.organisms.filter((o) => o.role === "omnivore").length ?? 0;
  const carnCount =
    metrics?.carnivores ?? frame?.organisms.filter((o) => o.role === "carnivore").length ?? 0;

  return (
    <div
      className={`min-h-screen flex flex-col bg-[#09090B] text-[#E9E5DF] overflow-x-hidden ${
        renderSettings.reducedMotion ? "reduced-motion" : ""
      }`}
    >
      {/* Minimalist Observer Header (hidden while in immersive Observer Mode) */}
      {!(observerMode && activeTab === "live") && (
      <header className="border-b border-[#29292E] bg-[#09090B] px-3 py-2 flex flex-wrap items-center justify-between gap-2 min-w-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-7 h-7 rounded-[2px] bg-[#111114] border border-[#29292E] flex items-center justify-center shrink-0 relative">
            <Dna className="w-4 h-4 text-[#E9E5DF]" />
            <span className="absolute -top-0.5 -right-0.5 w-1.5 h-1.5 bg-[#A6192E]" />
          </div>
          <div className="min-w-0">
            <h1 className="text-xs sm:text-sm font-semibold tracking-[0.12em] uppercase text-[#E9E5DF] truncate">
              EVOWORLD <span className="text-[#9A9690] font-normal tracking-wider">Echoes of Extinction</span>
            </h1>
            <div className="flex items-center gap-1.5 text-[11px] text-[#9A9690]">
              <span
                className={`inline-block w-1.5 h-1.5 rounded-full ${
                  wsConnected ? "bg-[#E9E5DF]" : "bg-[#A6192E]"
                }`}
              />
              <span>{wsConnected ? "Live Stream Connected" : "REST Sync"}</span>
              <span>·</span>
              <span className="font-mono text-[#E9E5DF]/80">
                {frame?.brain_mode === "neural" ? "Neural Brain" : "Rule-Based"}
              </span>
              <span>·</span>
              <span className="font-mono text-[#E9E5DF]/80">{frame?.reproduction_mode ?? "asexual"}</span>
            </div>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="flex flex-wrap items-center gap-1 min-w-0" aria-label="Main Laboratory Views">
          {TABS.map((t) => {
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setActiveTab(t.id)}
                className={`px-2 py-1 rounded-[2px] text-xs font-medium flex items-center gap-1 whitespace-nowrap border ${
                  active
                    ? "bg-[#16161B] text-[#E9E5DF] border-[#A6192E]"
                    : "text-[#9A9690] hover:text-[#E9E5DF] hover:bg-[#111114] border-transparent"
                }`}
              >
                {t.icon}
                <span>{t.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Live Telemetry & Mode Controls */}
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <div className="flex items-center gap-2.5 text-xs font-mono tabular-nums bg-[#111114] border border-[#29292E] rounded-[2px] px-2.5 py-1">
            {frame?.sandbox_modified && (
              <span className="px-1.5 py-0.5 rounded-[2px] bg-[#A6192E]/25 border border-[#A6192E] text-[#E9E5DF] text-[10px]">
                SANDBOX
              </span>
            )}
            <span className="text-[#9A9690]">
              TICK <strong className="text-[#E9E5DF]">{frame?.tick ?? 0}</strong>
            </span>
            <span className="text-[#9A9690]">
              POP <strong className="text-[#E9E5DF]">{frame?.organisms.length ?? 0}</strong>
            </span>
            <span className="text-[#9A9690] flex items-center gap-1">
              <Thermometer
                className={`w-3.5 h-3.5 ${
                  frame?.environment?.stellar_summary?.current_era === "collapse"
                    ? "text-[#A6192E]"
                    : "text-[#9A9690]"
                }`}
              />
              <strong className="text-[#E9E5DF]">
                {frame?.environment.ambient_temperature.toFixed(1) ?? "20.0"}°C
              </strong>
            </span>
          </div>
          <button
            type="button"
            data-testid="toggle-observer-mode"
            onClick={enterObserverMode}
            title="Enter Immersive Observer Mode (O)"
            className="px-2 py-1 rounded-[2px] bg-[#111114] hover:bg-[#16161B] border border-[#29292E] hover:border-[#E9E5DF]/60 text-[11px] font-medium text-[#E9E5DF] flex items-center gap-1"
          >
            <Compass className="w-3.5 h-3.5 text-[#A6192E]" />
            <span>Observer Mode</span>
          </button>
          <button
            type="button"
            data-testid="open-welcome-guide"
            onClick={() => setWelcomeOpen(true)}
            title="Open EvoWorld Briefing & Quick Entry"
            aria-label="Open Guide"
            className="p-1.5 rounded-[2px] bg-[#111114] hover:bg-[#16161B] border border-[#29292E] hover:border-[#E9E5DF]/50 text-[#9A9690] hover:text-[#E9E5DF]"
          >
            <HelpCircle className="w-3.5 h-3.5" />
          </button>
        </div>
      </header>
      )}

      {(frame?.last_error || wsError) && (
        <div className="mx-4 mt-3 p-2.5 rounded-[2px] bg-[#A6192E]/15 border border-[#A6192E] text-xs text-[#E9E5DF] flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-[#A6192E] shrink-0" />
          <span>Engine/Transport Error: {frame?.last_error ?? wsError}</span>
        </div>
      )}

      {/* Main Content Area */}
      <main className={`flex-1 w-full mx-auto ${observerMode && activeTab === "live" ? "p-2 sm:p-3 max-w-none" : "p-4 max-w-[1720px]"}`}>
        {activeTab === "live" && observerMode && (
          <div data-testid="observer-mode-view" className="space-y-2.5">
            {/* Immersive Minimal Observer HUD with Embedded Cosmic Era Progress Axis */}
            <div className="lab-card px-3 pt-2 pb-2.5 space-y-1.5 bg-[#09090B]/95 border-[#29292E]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2.5 text-xs">
                  <span className="font-semibold tracking-[0.14em] uppercase text-[#E9E5DF] flex items-center gap-1.5">
                    <Compass className="w-3.5 h-3.5 text-[#A6192E]" />
                    Observer
                  </span>
                  <span className="px-1.5 py-0.5 rounded-[2px] border border-[#29292E] bg-[#111114] text-[10px] font-mono uppercase tracking-wider text-[#9A9690]">
                    Observation Only
                  </span>
                  <span className="font-mono tabular-nums text-[11px] text-[#9A9690]">
                    T<strong className="text-[#E9E5DF]">{frame?.tick ?? 0}</strong> · Pop{" "}
                    <strong className="text-[#E9E5DF]">{frame?.organisms.length ?? 0}</strong>{" "}
                    <span className="text-[#9A9690]">
                      (H:{herbCount} O:{omniCount} C:{carnCount})
                    </span>
                    {metrics && (
                      <span>
                        {" "}· Clades <strong className="text-[#E9E5DF]">{metrics.active_lineages ?? 0}</strong> ·
                        Deaths <strong className="text-[#A6192E]">{metrics.total_deaths ?? 0}</strong>
                      </span>
                    )}
                  </span>
                  {frame?.environment?.stellar_summary?.enabled && (
                    <span
                      className={`px-2 py-0.5 rounded-[2px] border text-[10px] font-mono tabular-nums ${
                        frame.environment.stellar_summary.current_era === "collapse"
                          ? "bg-[#A6192E]/25 border-[#A6192E] text-[#E9E5DF]"
                          : "bg-[#111114] border-[#29292E] text-[#E9E5DF]/85"
                      }`}
                    >
                      {frame.environment.stellar_summary.era_label} · Cyc{" "}
                      {frame.environment.stellar_summary.cycle_number + 1} ·{" "}
                      {frame.environment.ambient_temperature.toFixed(1)}°C · Illum{" "}
                      {Math.round(frame.environment.stellar_summary.effective_illumination * 100)}%
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1.5 text-xs">
                  <button
                    type="button"
                    onClick={handleToggleRun}
                    className={`px-2.5 py-1 rounded-[2px] text-[11px] font-semibold flex items-center gap-1 border ${
                      frame?.running
                        ? "bg-[#A6192E] border-[#A6192E] text-[#E9E5DF]"
                        : "bg-[#E9E5DF] border-[#E9E5DF] text-[#09090B]"
                    }`}
                  >
                    {frame?.running ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                    {frame?.running ? "Pause" : "Play"}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleStep(50)}
                    className="px-2 py-1 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] text-[11px] text-[#E9E5DF]"
                  >
                    +50
                  </button>
                  {SPEEDS.map((spd) => (
                    <button
                      key={`obs-spd-${spd}`}
                      type="button"
                      onClick={() => handleSpeed(spd)}
                      className={`px-1.5 py-1 rounded-[2px] text-[11px] font-mono tabular-nums border ${
                        frame?.speed_multiplier === spd
                          ? "bg-[#16161B] text-[#E9E5DF] border-[#E9E5DF]/50"
                          : "bg-[#09090B] text-[#9A9690] hover:text-[#E9E5DF] border-[#29292E]"
                      }`}
                    >
                      {spd}x
                    </button>
                  ))}
                  <span className="h-3.5 w-px bg-[#29292E] mx-0.5 hidden sm:inline-block" />
                  <button
                    type="button"
                    onClick={() =>
                      setRenderSettings((s) => ({
                        ...s,
                        showCommunication: !(s.showCommunication ?? true),
                      }))
                    }
                    aria-pressed={Boolean(renderSettings.showCommunication ?? true)}
                    className={`px-2 py-1 rounded-[2px] border text-[11px] flex items-center gap-1 ${
                      renderSettings.showCommunication ?? true
                        ? "bg-[#16161B] border-[#E9E5DF]/45 text-[#E9E5DF]"
                        : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                    }`}
                  >
                    <Radio className="w-3 h-3" /> Signals
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setRenderSettings((s) => ({ ...s, showTrails: !s.showTrails }))
                    }
                    aria-pressed={Boolean(renderSettings.showTrails)}
                    className={`px-2 py-1 rounded-[2px] border text-[11px] ${
                      renderSettings.showTrails
                        ? "bg-[#16161B] border-[#E9E5DF]/45 text-[#E9E5DF]"
                        : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                    }`}
                  >
                    Trails
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setRenderSettings((s) => ({
                        ...s,
                        heatmapMode: s.heatmapMode === "echo" ? "off" : "echo",
                      }))
                    }
                    aria-pressed={renderSettings.heatmapMode === "echo"}
                    className={`px-2 py-1 rounded-[2px] border text-[11px] ${
                      renderSettings.heatmapMode === "echo"
                        ? "bg-[#16161B] border-[#B88C54] text-[#E9E5DF]"
                        : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                    }`}
                  >
                    Echo
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setRenderSettings((s) => ({
                        ...s,
                        showAtmosphere: !(s.showAtmosphere ?? true),
                      }))
                    }
                    aria-pressed={Boolean(renderSettings.showAtmosphere ?? true)}
                    className={`px-2 py-1 rounded-[2px] border text-[11px] ${
                      renderSettings.showAtmosphere ?? true
                        ? "bg-[#16161B] border-[#E9E5DF]/45 text-[#E9E5DF]"
                        : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                    }`}
                  >
                    Atmos
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setRenderSettings((s) => ({ ...s, reducedMotion: !s.reducedMotion }))
                    }
                    aria-label="Toggle Reduced Motion"
                    aria-pressed={Boolean(renderSettings.reducedMotion)}
                    className="px-2 py-1 rounded-[2px] bg-[#09090B] border border-[#29292E] text-[11px] text-[#9A9690] hover:text-[#E9E5DF]"
                  >
                    {renderSettings.reducedMotion ? "Static" : "Motion"}
                  </button>
                  <button
                    type="button"
                    data-testid="toggle-observer-inspector"
                    onClick={() => setObserverInspectorOpen((v) => !v)}
                    className={`px-2 py-1 rounded-[2px] border text-[11px] flex items-center gap-1 ${
                      observerInspectorOpen
                        ? "bg-[#16161B] border-[#E9E5DF]/50 text-[#E9E5DF]"
                        : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                    }`}
                  >
                    {observerInspectorOpen ? (
                      <PanelRightClose className="w-3.5 h-3.5" />
                    ) : (
                      <PanelRightOpen className="w-3.5 h-3.5" />
                    )}
                    Inspector
                  </button>
                  <button
                    type="button"
                    data-testid="exit-observer-mode"
                    onClick={() => setObserverMode(false)}
                    className="px-2.5 py-1 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#A6192E]/80 text-[11px] text-[#E9E5DF] font-medium"
                  >
                    Exit Observer (Esc)
                  </button>
                </div>
              </div>

              {frame?.environment?.stellar_summary?.enabled && (() => {
                const st = frame.environment.stellar_summary!;
                const pct = Math.max(0, Math.min(100, Math.round(st.era_progress * 100)));
                const isCrisis = st.current_era === "collapse";
                return (
                  <div className="flex items-center gap-2 text-[10px] font-mono text-[#9A9690]">
                    <span className="shrink-0 tabular-nums">
                      {st.era_label} ({pct}%)
                    </span>
                    <div className="flex-1 h-1 bg-[#16161B] border border-[#29292E] rounded-[1px] overflow-hidden">
                      <div
                        className="h-full"
                        style={{
                          width: `${pct}%`,
                          backgroundColor: isCrisis
                            ? "#A6192E"
                            : st.current_era === "eclipse"
                            ? "#6E6A64"
                            : "#E9E5DF",
                        }}
                      />
                    </div>
                    {st.next_era_label && st.ticks_until_transition !== null && (
                      <span className="shrink-0 tabular-nums">
                        → {st.next_era_label} in {Math.round(st.ticks_until_transition)}t
                      </span>
                    )}
                  </div>
                );
              })()}
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
              <div
                className={`${
                  observerInspectorOpen ? "xl:col-span-8" : "xl:col-span-12"
                } h-[calc(100vh-110px)] min-h-[540px]`}
              >
                <WorldCanvas
                  frame={frame}
                  terrain={terrain}
                  heatmaps={heatmaps}
                  selectedOrgId={selectedOrgId}
                  selectedDetails={inspectedOrg}
                  onSelectOrganism={(id) => {
                    setSelectedOrgId(id);
                    if (id !== null) setObserverInspectorOpen(true);
                  }}
                  onCanvasClickWorld={undefined}
                  sandboxClickMode={false}
                  renderSettings={renderSettings}
                />
              </div>
              {observerInspectorOpen && (
                <div className="xl:col-span-4 h-[calc(100vh-110px)] min-h-[540px]">
                  <OrganismInspector
                    organism={inspectedOrg}
                    brainMode={frame?.brain_mode}
                    selectionNotice={selectionNotice}
                    compareOrganism={compareOrg}
                    onPinForCompare={(org) => setCompareOrg(org)}
                    trackSelected={renderSettings.trackSelected}
                    onToggleTrack={() =>
                      setRenderSettings((s) => ({ ...s, trackSelected: !s.trackSelected }))
                    }
                    onSelectOrganism={(id) => setSelectedOrgId(id)}
                    onOpenAncestry={(id) => {
                      setSelectedOrgId(id);
                      setObserverMode(false);
                      setActiveTab("ancestry");
                    }}
                  />
                </div>
              )}
            </div>
          </div>
        )}

        {activeTab === "live" && !observerMode && (
          <div className="space-y-3">
            {/* Control Strip */}
            <div className="lab-card p-2.5 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={handleToggleRun}
                  className={`px-3 py-1 rounded-[2px] text-xs font-semibold flex items-center gap-1.5 border ${
                    frame?.running
                      ? "bg-[#A6192E] hover:bg-[#C9243B] border-[#A6192E] text-[#E9E5DF]"
                      : "bg-[#E9E5DF] hover:bg-white border-[#E9E5DF] text-[#09090B]"
                  }`}
                >
                  {frame?.running ? (
                    <>
                      <Pause className="w-3.5 h-3.5" /> Pause
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5" /> Start
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => handleStep(1)}
                  className="px-2.5 py-1 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1"
                  title="Single Tick Step (S)"
                >
                  <StepForward className="w-3.5 h-3.5 text-[#E9E5DF]" /> +1 Tick
                </button>
                <button
                  type="button"
                  onClick={() => handleStep(50)}
                  className="px-2.5 py-1 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1"
                  title="Advance 50 Ticks"
                >
                  <FastForward className="w-3.5 h-3.5 text-[#9A9690]" /> +50
                </button>
                <button
                  type="button"
                  onClick={() => handleReset()}
                  className="px-2.5 py-1 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1"
                >
                  <RotateCcw className="w-3.5 h-3.5 text-[#A6192E]" /> Restart
                </button>

                <div className="h-5 w-px bg-[#29292E] mx-1" />

                <span className="text-[11px] text-[#9A9690] mr-1">Speed:</span>
                {SPEEDS.map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    onClick={() => handleSpeed(spd)}
                    className={`px-2 py-1 rounded-[2px] text-[11px] font-mono tabular-nums border ${
                      frame?.speed_multiplier === spd
                        ? "bg-[#16161B] text-[#E9E5DF] border-[#E9E5DF]/50"
                        : "bg-[#09090B] text-[#9A9690] hover:text-[#E9E5DF] border-[#29292E]"
                    }`}
                  >
                    {spd}x
                  </button>
                ))}
              </div>

              {/* Trophic Counts & Quick Overlays */}
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <div className="flex items-center gap-2 font-mono tabular-nums text-[11px] mr-1">
                  <span className="text-[#E9E5DF]">H:{herbCount}</span>
                  <span className="text-[#B8A58B]">O:{omniCount}</span>
                  <span className="text-[#A6192E] font-semibold">C:{carnCount}</span>
                  <span className="text-[#9A9690]">Food:{frame?.foods.length ?? 0}</span>
                  <span className="text-[#9A9690]">
                    Day:{Math.round((frame?.environment.daylight ?? 1) * 100)}%
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() =>
                    setRenderSettings((s) => ({ ...s, showVisionRadius: !s.showVisionRadius }))
                  }
                  title="Toggle Vision Radii (V)"
                  className={`px-2 py-1 rounded-[2px] text-[11px] flex items-center gap-1 border ${
                    renderSettings.showVisionRadius
                      ? "bg-[#16161B] border-[#E9E5DF]/50 text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                  }`}
                >
                  <Eye className="w-3 h-3" /> Vision
                </button>

                <button
                  type="button"
                  onClick={() => setRenderSettings((s) => ({ ...s, showTrails: !s.showTrails }))}
                  title="Toggle Trails (T)"
                  className={`px-2 py-1 rounded-[2px] text-[11px] flex items-center gap-1 border ${
                    renderSettings.showTrails
                      ? "bg-[#16161B] border-[#E9E5DF]/50 text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                  }`}
                >
                  <Route className="w-3 h-3" /> Trails
                </button>

                <button
                  type="button"
                  onClick={() =>
                    setRenderSettings((s) => ({
                      ...s,
                      showAtmosphere: !(s.showAtmosphere ?? true),
                    }))
                  }
                  aria-label="Toggle Atmospheric Rendering"
                  className={`px-2 py-1 rounded-[2px] text-[11px] flex items-center gap-1 border ${
                    renderSettings.showAtmosphere ?? true
                      ? "bg-[#16161B] border-[#E9E5DF]/45 text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                  }`}
                >
                  <Sparkles className="w-3 h-3" /> Atmosphere
                </button>

                <button
                  type="button"
                  onClick={() =>
                    setRenderSettings((s) => ({
                      ...s,
                      heatmapMode: s.heatmapMode === "echo" ? "off" : "echo",
                    }))
                  }
                  aria-label="Toggle Echo Field Overlay"
                  className={`px-2 py-1 rounded-[2px] text-[11px] flex items-center gap-1 border ${
                    renderSettings.heatmapMode === "echo"
                      ? "bg-[#16161B] border-[#B88C54] text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                  }`}
                >
                  <span
                    className="w-2 h-2 inline-block"
                    style={{ backgroundColor: "#B88C54" }}
                  />{" "}
                  Echo
                </button>

                <button
                  type="button"
                  onClick={() =>
                    setRenderSettings((s) => ({
                      ...s,
                      showCommunication: !(s.showCommunication ?? true),
                    }))
                  }
                  aria-label="Toggle Communication Signals Overlay"
                  className={`px-2 py-1 rounded-[2px] text-[11px] flex items-center gap-1 border ${
                    renderSettings.showCommunication ?? true
                      ? "bg-[#16161B] border-[#E9E5DF]/45 text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                  }`}
                >
                  <Radio className="w-3 h-3" /> Signals
                </button>

                <button
                  type="button"
                  onClick={() =>
                    setRenderSettings((s) => ({
                      ...s,
                      reducedMotion: !s.reducedMotion,
                    }))
                  }
                  aria-label="Toggle Reduced Motion"
                  aria-pressed={Boolean(renderSettings.reducedMotion)}
                  title="Reduce motion and atmosphere vignette transitions"
                  className={`px-2 py-1 rounded-[2px] text-[11px] border ${
                    renderSettings.reducedMotion
                      ? "bg-[#16161B] border-[#E9E5DF]/50 text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                  }`}
                >
                  {renderSettings.reducedMotion ? "Static" : "Motion"}
                </button>

                <div className="flex items-center gap-1 bg-[#09090B] border border-[#29292E] rounded-[2px] px-1.5 py-0.5 text-[11px]">
                  <Layers className="w-3 h-3 text-[#9A9690]" />
                  <select
                    aria-label="Heatmap Overlay"
                    value={renderSettings.heatmapMode}
                    onChange={(e) =>
                      setRenderSettings((s) => ({
                        ...s,
                        heatmapMode: e.target.value as HeatmapMode,
                      }))
                    }
                    className="bg-transparent text-[#E9E5DF] focus:outline-none"
                  >
                    <option value="off" className="bg-[#09090B]">Heatmap: Off</option>
                    <option value="echo" className="bg-[#09090B]">Echo Field</option>
                    <option value="food" className="bg-[#09090B]">Food Density</option>
                    <option value="density" className="bg-[#09090B]">Pop Density</option>
                    <option value="deaths" className="bg-[#09090B]">Deaths</option>
                    <option value="temperature" className="bg-[#09090B]">Temperature</option>
                  </select>
                </div>

                <button
                  type="button"
                  onClick={() => setSandboxOpen((v) => !v)}
                  className={`px-2 py-1 rounded-[2px] text-[11px] flex items-center gap-1 border ${
                    sandboxOpen
                      ? "bg-[#A6192E]/25 border-[#A6192E] text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                  }`}
                >
                  <Wrench className="w-3 h-3" /> Sandbox
                </button>
                <button
                  type="button"
                  onClick={() => setInspectorOpen((v) => !v)}
                  title="Collapse or Expand Scientific Inspector Sidebar (I)"
                  className={`px-2 py-1 rounded-[2px] text-[11px] flex items-center gap-1 border ${
                    inspectorOpen
                      ? "bg-[#16161B] border-[#E9E5DF]/40 text-[#E9E5DF]"
                      : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                  }`}
                >
                  {inspectorOpen ? (
                    <PanelRightClose className="w-3 h-3" />
                  ) : (
                    <PanelRightOpen className="w-3 h-3" />
                  )}
                  Inspector
                </button>
              </div>
            </div>

            {/* Optional Interactive Sandbox Interventions Drawer */}
            {sandboxOpen && (
              <div className="lab-card p-2.5 border-[#B88C54]/45 bg-[#1A140D] flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-[#B8A58B] mr-1">
                    Sandbox Interventions (Logged · Non-Controlled):
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      setSandboxClickAction((m) => (m === "herbivore" ? "off" : "herbivore"))
                    }
                    className={`px-2 py-1 rounded-[2px] border text-[11px] flex items-center gap-1 ${
                      sandboxClickAction === "herbivore"
                        ? "bg-[#16161B] border-[#E9E5DF] text-[#E9E5DF]"
                        : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                    }`}
                  >
                    <PlusCircle className="w-3 h-3" /> Click-Spawn Herbivore
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setSandboxClickAction((m) => (m === "carnivore" ? "off" : "carnivore"))
                    }
                    className={`px-2 py-1 rounded-[2px] border text-[11px] flex items-center gap-1 ${
                      sandboxClickAction === "carnivore"
                        ? "bg-[#A6192E]/25 border-[#A6192E] text-[#E9E5DF]"
                        : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                    }`}
                  >
                    <PlusCircle className="w-3 h-3" /> Click-Spawn Predator
                  </button>
                  <button
                    type="button"
                    onClick={() => setSandboxClickAction((m) => (m === "food" ? "off" : "food"))}
                    className={`px-2 py-1 rounded-[2px] border text-[11px] flex items-center gap-1 ${
                      sandboxClickAction === "food"
                        ? "bg-[#16161B] border-[#B88C54] text-[#E9E5DF]"
                        : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
                    }`}
                  >
                    <PlusCircle className="w-3 h-3" /> Click-Spawn Food
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      const r = await api.sandboxIntervene({
                        action: "introduce_predators",
                        count: 6,
                      });
                      syncFrame(r.frame, false);
                    }}
                    className="px-2 py-1 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] hover:border-[#A6192E]/70 text-[#E9E5DF] text-[11px]"
                  >
                    +6 Predators
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      const r = await api.sandboxIntervene({
                        action: "trigger_outbreak",
                        count: 10,
                      });
                      syncFrame(r.frame, false);
                    }}
                    className="px-2 py-1 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] hover:border-[#A6192E]/70 text-[#E9E5DF] text-[11px] flex items-center gap-1"
                  >
                    <Bug className="w-3 h-3 text-[#A6192E]" /> Outbreak
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      const r = await api.sandboxIntervene({
                        action: "set_temperature",
                        temperature: 34.0,
                      });
                      syncFrame(r.frame, false);
                    }}
                    className="px-2 py-1 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] text-[#B8A58B] hover:text-[#E9E5DF] text-[11px] flex items-center gap-1"
                  >
                    <Flame className="w-3 h-3 text-[#B88C54]" /> Heatwave (34°C)
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      const r = await api.sandboxIntervene({
                        action: "trigger_scarcity",
                        food_multiplier: 0.3,
                      });
                      syncFrame(r.frame, false);
                    }}
                    className="px-2 py-1 rounded-[2px] bg-[#09090B] hover:bg-[#16161B] border border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF] text-[11px]"
                  >
                    Scarcity Shock
                  </button>
                </div>
              </div>
            )}

            {/* Canvas + Collapsible Organism Inspector Grid */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
              <div className={`${inspectorOpen ? "xl:col-span-8" : "xl:col-span-12"} h-[420px] sm:h-[520px] xl:h-[600px]`}>
                <WorldCanvas
                  frame={frame}
                  terrain={terrain}
                  heatmaps={heatmaps}
                  selectedOrgId={selectedOrgId}
                  selectedDetails={inspectedOrg}
                  onSelectOrganism={setSelectedOrgId}
                  onCanvasClickWorld={handleSandboxClickWorld}
                  sandboxClickMode={sandboxClickAction !== "off"}
                  renderSettings={renderSettings}
                />
              </div>

              {inspectorOpen && (
              <div className="xl:col-span-4 h-[460px] sm:h-[520px] xl:h-[600px]">
                <OrganismInspector
                  organism={inspectedOrg}
                  brainMode={frame?.brain_mode}
                  selectionNotice={selectionNotice}
                  compareOrganism={compareOrg}
                  onPinForCompare={(org) => setCompareOrg(org)}
                  trackSelected={renderSettings.trackSelected}
                  onToggleTrack={() =>
                    setRenderSettings((s) => ({ ...s, trackSelected: !s.trackSelected }))
                  }
                  onSelectOrganism={(id) => setSelectedOrgId(id)}
                  onOpenAncestry={(id) => {
                    setSelectedOrgId(id);
                    setActiveTab("ancestry");
                  }}
                />
              </div>
              )}
            </div>

            {/* Observer Stellar Era Telemetry Strip */}
            {frame?.environment?.stellar_summary?.enabled && (
              <div
                data-testid="stellar-era-panel"
                className={`lab-card p-3 space-y-2 border ${
                  frame.environment.stellar_summary.current_era === "collapse"
                    ? "bg-[#11090C] border-[#A6192E]"
                    : "bg-[#111114] border-[#29292E]"
                }`}
              >
                {(() => {
                  const st = frame.environment.stellar_summary!;
                  const isCrisis = st.current_era === "collapse";
                  const badgeStyle =
                    st.current_era === "awakening"
                      ? "bg-[#E9E5DF]/10 border-[#E9E5DF]/40 text-[#E9E5DF]"
                      : st.current_era === "eclipse"
                      ? "bg-[#09090B] border-[#29292E] text-[#9A9690]"
                      : isCrisis
                      ? "bg-[#A6192E]/25 border-[#A6192E] text-[#E9E5DF]"
                      : "bg-[#16161B] border-[#E9E5DF]/30 text-[#E9E5DF]";
                  const barFill = isCrisis
                    ? "#A6192E"
                    : st.current_era === "eclipse"
                    ? "#6E6A64"
                    : "#E9E5DF";
                  const pct = Math.max(0, Math.min(100, Math.round(st.era_progress * 100)));
                  const history = st.era_history ?? [];
                  return (
                    <>
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className={`px-2 py-0.5 rounded-[2px] border font-semibold tracking-wide ${badgeStyle}`}>
                            {st.era_label}
                          </span>
                          <span className="text-[11px] font-mono tabular-nums text-[#9A9690]">
                            Cycle {st.cycle_number + 1} · {Math.round(st.elapsed_in_era)}/{Math.round(st.era_duration)}t ({pct}%)
                          </span>
                          <span className="text-[11px] text-[#E9E5DF]/80 tabular-nums">
                            {st.next_era_label && st.ticks_until_transition !== null
                              ? `Next: ${st.next_era_label} in ${Math.round(st.ticks_until_transition)}t`
                              : "Terminal epoch plateau"}
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-3 font-mono tabular-nums text-[11px] text-[#9A9690]">
                          <span>
                            Illum:{" "}
                            <strong className="text-[#E9E5DF]">
                              {Math.round(st.effective_illumination * 100)}%
                            </strong>
                          </span>
                          <span>
                            Temp:{" "}
                            <strong className={isCrisis ? "text-[#A6192E]" : "text-[#E9E5DF]"}>
                              {st.ambient_temperature.toFixed(1)}°C
                            </strong>
                          </span>
                          <span>
                            Prod:{" "}
                            <strong className={isCrisis ? "text-[#A6192E]" : "text-[#E9E5DF]"}>
                              {st.stellar_productivity.toFixed(2)}x
                            </strong>
                          </span>
                        </div>
                      </div>
                      <div className="w-full h-1 rounded-[1px] bg-[#29292E] overflow-hidden">
                        <div
                          className="h-full transition-all"
                          style={{ width: `${pct}%`, backgroundColor: barFill }}
                        />
                      </div>
                      {history.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono tabular-nums text-[#9A9690]">
                          <span>Era Timeline:</span>
                          {history.slice(-6).map((h, idx) => (
                            <span
                              key={`${h.segment_index}-${idx}`}
                              className={`px-1.5 py-0.5 rounded-[2px] bg-[#09090B] border ${
                                h.to_era === "collapse"
                                  ? "border-[#A6192E]/70 text-[#E9E5DF]"
                                  : "border-[#29292E] text-[#E9E5DF]/80"
                              }`}
                            >
                              [t={h.tick}] {h.label}
                            </span>
                          ))}
                        </div>
                      )}
                    </>
                  );
                })()}
              </div>
            )}

            {/* Bottom Live Console & Snapshot Metrics */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="lab-card p-3 lg:col-span-2">
                <div className="text-xs font-semibold text-[#E9E5DF] mb-1.5 flex items-center justify-between">
                  <span className="flex items-center gap-1.5 tracking-wide">
                    <Activity className="w-3.5 h-3.5 text-[#A6192E]" /> Ecosystem Event Log
                  </span>
                  <span className="text-[10px] text-[#9A9690] font-mono">
                    Keys: Space=Play/Pause · S=+1 Tick · V=Vision · T=Trails · Esc=Clear
                  </span>
                </div>
                <div className="h-24 overflow-y-auto font-mono text-[11px] space-y-1 text-[#9A9690] bg-[#09090B] p-2 rounded-[2px] border border-[#29292E]">
                  {frame?.events && frame.events.length > 0 ? (
                    frame.events
                      .slice()
                      .reverse()
                      .map((ev, i) => (
                        <div key={i}>
                          <span className="text-[#E9E5DF]">[t={ev.tick}]</span>{" "}
                          <span className="uppercase text-[10px] text-[#A6192E] mr-1">
                            [{ev.kind}]
                          </span>
                          <span className="text-[#E9E5DF]/85">{ev.message}</span>
                        </div>
                      ))
                  ) : (
                    <div className="text-[#9A9690]">
                      Ecosystem initialized. Press Start (Space) or +1/+50 Tick to observe evolution.
                    </div>
                  )}
                </div>
              </div>

              <div className="lab-card p-3 grid grid-cols-2 gap-2 text-xs">
                <div className="lab-panel p-2">
                  <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">Phys / Neural Div</div>
                  <div className="font-mono text-sm text-[#E9E5DF] tabular-nums">
                    {(metrics?.genetic_diversity ?? 0).toFixed(3)} /{" "}
                    {(metrics?.neural_diversity ?? 0).toFixed(2)}
                  </div>
                </div>
                <div className="lab-panel p-2">
                  <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">Hist / Cur Max Gen</div>
                  <div className="font-mono text-sm text-[#E9E5DF] tabular-nums">
                    G{metrics?.historical_max_generation ?? 1} / G
                    {metrics?.current_max_generation ?? 1}
                  </div>
                </div>
                <div className="lab-panel p-2">
                  <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">Avg Speed / Size</div>
                  <div className="font-mono text-sm text-[#E9E5DF] tabular-nums">
                    {(metrics?.avg_speed ?? 0).toFixed(2)} /{" "}
                    {(metrics?.avg_body_size ?? 0).toFixed(1)}
                  </div>
                </div>
                <div className="lab-panel p-2">
                  <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">Tick Time</div>
                  <div className="font-mono text-sm text-[#E9E5DF] tabular-nums">
                    {frame?.tick_ms?.toFixed(2) ?? "0.00"} ms
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {activeTab === "dashboard" && <EvolutionDashboard frame={frame} />}
        {activeTab === "genetics" && <GeneticsLab />}
        {activeTab === "ancestry" && (
          <AncestryView
            focusOrgId={selectedOrgId}
            onSelectOrganism={(id) => {
              setSelectedOrgId(id);
              setActiveTab("live");
            }}
          />
        )}
        {activeTab === "lost_ages" && (
          <LostAgesView
            liveFrame={frame}
            worldEpoch={worldEpoch}
            onBranchRestored={(restoredFrame) => {
              syncFrame(restoredFrame, true);
              epochRef.current += 1;
              setWorldEpoch(epochRef.current);
              setSelectedOrgId(null);
              setSelectionNotice(null);
              setCompareOrg(null);
            }}
          />
        )}
        {activeTab === "experiments" && (
          <ExperimentLab
            liveConfig={config}
            onApplyScenarioToLive={async (scenarioId) => {
              await handleReset(scenarioId);
              setActiveTab("live");
            }}
          />
        )}
        {activeTab === "neuro" && (
          <NeuroResearchLab
            frame={frame}
            worldEpoch={worldEpoch}
            onStateRestored={() => loadInitial(true)}
          />
        )}
        {activeTab === "settings" && (
          <SettingsView
            config={config}
            renderSettings={renderSettings}
            onChangeRenderSettings={setRenderSettings}
            onConfigUpdated={async () => setConfig(await api.getConfig())}
            onResetWithConfig={handleResetWithConfig}
            onStateImported={async () => {
              setSelectedOrgId(null);
              setSelectionNotice(null);
              setCompareOrg(null);
              await loadInitial(true);
            }}
          />
        )}
      </main>

      <WelcomeModal
        open={welcomeOpen}
        existingWorldActive={(frame?.tick ?? 0) > 0 || Boolean(frame?.sandbox_modified)}
        currentTick={frame?.tick ?? 0}
        onExploreEchoes={async () => {
          await handleReset("echoes_first_language", { rethrow: true });
          enterObserverMode();
          dismissWelcome();
        }}
        onEnterLaboratory={dismissWelcome}
        onDismiss={dismissWelcome}
      />
    </div>
  );
}

export default App;
