import React, { useEffect, useState } from "react";
import { Download, RotateCcw, Save, Settings, Upload } from "lucide-react";
import { api } from "../api/client";
import type { HeatmapMode, RenderSettings, SimulationConfig } from "../types/evoworld";

interface SettingsViewProps {
  config: SimulationConfig | null;
  renderSettings: RenderSettings;
  onChangeRenderSettings: (next: RenderSettings) => void;
  onConfigUpdated: () => Promise<void>;
  onResetWithConfig: (cfg: SimulationConfig) => Promise<void>;
  onStateImported: () => Promise<void>;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  config,
  renderSettings,
  onChangeRenderSettings,
  onConfigUpdated,
  onResetWithConfig,
  onStateImported,
}) => {
  const [draft, setDraft] = useState<SimulationConfig | null>(config);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [resetPromptFields, setResetPromptFields] = useState<string[] | null>(null);

  useEffect(() => {
    if (config) setDraft(structuredClone(config));
  }, [config]);

  if (!draft) {
    return <div className="text-xs text-[#9A9690]">Loading configuration...</div>;
  }

  const applyLive = async () => {
    setError(null);
    setStatus(null);
    setResetPromptFields(null);
    const numFields: [string, number][] = [
      ["seed", draft.seed],
      ["carrying_capacity_soft", draft.world.carrying_capacity_soft],
      ["width", draft.world.width],
      ["height", draft.world.height],
      ["max_population", draft.world.max_population],
      ["food_regeneration_rate", draft.world.food_regeneration_rate],
      ["hidden_size", draft.neural.hidden_size],
      ["memory_size", draft.neural.memory_size ?? 0],
      ["base_temperature", draft.environment.base_temperature],
    ];
    const badField = numFields.find(([, val]) => !Number.isFinite(val));
    if (badField) {
      setError(`Invalid non-finite numeric input for '${badField[0]}'.`);
      return;
    }
    try {
      const res = await api.updateConfig(draft, false);
      await onConfigUpdated();
      const changed = [
        ...(res.applied.immediate ?? []),
        ...(res.applied.next_tick ?? []),
      ];
      setStatus(
        changed.length > 0
          ? `Applied live updates: ${changed.join(", ")}`
          : "No parameter changes detected."
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Invalid configuration";
      if (msg.includes("reset_required_fields")) {
        try {
          const parsed = JSON.parse(msg);
          setResetPromptFields(parsed.reset_required_fields ?? ["architecture"]);
          setError(parsed.message ?? "Requested changes require restarting the simulation.");
          return;
        } catch {
          // fall through
        }
      }
      setError(msg);
    }
  };

  const resetWorld = async () => {
    setError(null);
    setStatus(null);
    setResetPromptFields(null);
    try {
      await onResetWithConfig(draft);
      setStatus("Simulation restarted with updated configuration.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reset simulation");
    }
  };

  const handleExportSave = async () => {
    try {
      const data = await api.exportSave();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `evoworld_v2_save_tick_${data.tick ?? 0}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setStatus("Complete V2 simulation snapshot exported.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed");
    }
  };

  const handleImportSave = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    setStatus(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      await api.importSave(parsed);
      await onStateImported();
      setStatus(`Restored simulation from ${file.name}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Malformed or incompatible save file");
    } finally {
      e.target.value = "";
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-[#E9E5DF] tracking-wide flex items-center gap-2">
            <Settings className="w-4 h-4 text-[#A6192E]" /> Laboratory Settings &amp; V2 Persistence
          </h2>
          <p className="text-xs text-[#9A9690]">
            Immediate, next-tick, and reset-required parameters are strictly classified and validated.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={handleExportSave}
            className="px-3 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5 text-[#E9E5DF]" /> Save Snapshot JSON
          </button>
          <label className="px-3 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1.5 cursor-pointer">
            <Upload className="w-3.5 h-3.5 text-[#A6192E]" /> Load Snapshot JSON
            <input type="file" accept=".json,application/json" onChange={handleImportSave} className="hidden" />
          </label>
        </div>
      </div>

      {status && (
        <div className="p-2.5 rounded-[2px] bg-[#16161B] border border-[#E9E5DF]/40 text-xs text-[#E9E5DF]">
          {status}
        </div>
      )}
      {error && (
        <div className="p-2.5 rounded-[2px] bg-[#1E0A0F] border border-[#A6192E]/70 text-xs text-[#F2B8C0] space-y-2">
          <div>{error}</div>
          {resetPromptFields && (
            <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-[#A6192E]/40">
              <span className="font-mono text-[11px]">
                Reset-required: {resetPromptFields.join(", ")}
              </span>
              <button
                type="button"
                onClick={resetWorld}
                className="px-2.5 py-1 rounded-[2px] bg-[#A6192E] hover:bg-[#C9243B] text-[#E9E5DF] font-semibold flex items-center gap-1"
              >
                <RotateCcw className="w-3 h-3" /> Restart World With Changes
              </button>
            </div>
          )}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
        {/* World & Population */}
        <div className="lab-card p-4 space-y-2.5">
          <h3 className="text-sm font-semibold text-[#E9E5DF] tracking-wide uppercase">World &amp; Carrying Capacity</h3>
          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="text-[#9A9690]">Random Seed (Reset)</span>
              <input
                type="number"
                value={draft.seed}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v)) setDraft({ ...draft, seed: v });
                }}
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Soft Cap (Immediate)</span>
              <input
                type="number"
                value={draft.world.carrying_capacity_soft}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v)) {
                    setDraft({
                      ...draft,
                      world: { ...draft.world, carrying_capacity_soft: v },
                    });
                  }
                }}
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="text-[#9A9690]">Width (Reset)</span>
              <input
                type="number"
                value={draft.world.width}
                onChange={(e) =>
                  setDraft({ ...draft, world: { ...draft.world, width: Number(e.target.value) } })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Height (Reset)</span>
              <input
                type="number"
                value={draft.world.height}
                onChange={(e) =>
                  setDraft({ ...draft, world: { ...draft.world, height: Number(e.target.value) } })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <label className="block">
              <span className="text-[#9A9690]">Herbivores</span>
              <input
                type="number"
                value={draft.world.initial_population}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    world: { ...draft.world, initial_population: Number(e.target.value) },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Omnivores</span>
              <input
                type="number"
                value={draft.world.initial_omnivores}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    world: { ...draft.world, initial_omnivores: Number(e.target.value) },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Carnivores</span>
              <input
                type="number"
                value={draft.world.initial_predators}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    world: { ...draft.world, initial_predators: Number(e.target.value) },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="text-[#9A9690]">Max Population</span>
              <input
                type="number"
                value={draft.world.max_population}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    world: { ...draft.world, max_population: Number(e.target.value) },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Food Regen / Tick</span>
              <input
                type="number"
                step="0.2"
                value={draft.world.food_regeneration_rate}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    world: { ...draft.world, food_regeneration_rate: Number(e.target.value) },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
          </div>
        </div>

        {/* Evolution & Behavior */}
        <div className="lab-card p-4 space-y-2.5">
          <h3 className="text-sm font-semibold text-[#E9E5DF] tracking-wide uppercase">Evolution &amp; Behavior</h3>
          <label className="block">
            <span className="text-[#9A9690]">Reproduction Mode (Next Tick)</span>
            <select
              value={draft.evolution.reproduction_mode}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  evolution: {
                    ...draft.evolution,
                    reproduction_mode: e.target.value as "asexual" | "sexual" | "hybrid",
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1"
            >
              <option value="asexual">Asexual</option>
              <option value="sexual">Sexual (Mate Required)</option>
              <option value="hybrid">Hybrid</option>
            </select>
          </label>
          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="text-[#9A9690]">Mutation Rate</span>
              <input
                type="number"
                step="0.02"
                min={0}
                max={1}
                value={draft.evolution.mutation_rate}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    evolution: { ...draft.evolution, mutation_rate: Number(e.target.value) },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Mutation Strength</span>
              <input
                type="number"
                step="0.02"
                min={0}
                max={1}
                value={draft.evolution.mutation_strength}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    evolution: { ...draft.evolution, mutation_strength: Number(e.target.value) },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <label className="block">
              <span className="text-[#9A9690]">Brain Mode (Reset)</span>
              <select
                value={draft.behavior.brain_mode}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    behavior: {
                      ...draft.behavior,
                      brain_mode: e.target.value as "rule_based" | "neural",
                    },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1"
              >
                <option value="rule_based">Rule-Based</option>
                <option value="neural">Neural Brain</option>
              </select>
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Init Mode (Reset)</span>
              <select
                value={draft.neural.init_mode ?? "random"}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    neural: {
                      ...draft.neural,
                      init_mode: e.target.value as "random" | "behavior_informed",
                    },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1"
              >
                <option value="random">Random</option>
                <option value="behavior_informed">Behavior-Informed</option>
              </select>
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Hidden Nodes (Reset)</span>
              <input
                type="number"
                min={4}
                max={64}
                value={draft.neural.hidden_size}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v)) {
                    setDraft({
                      ...draft,
                      neural: { ...draft.neural, hidden_size: v },
                    });
                  }
                }}
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="text-[#9A9690]">Architecture (Reset)</span>
              <select
                value={draft.neural.architecture ?? "feedforward"}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    neural: {
                      ...draft.neural,
                      architecture: e.target.value as "feedforward" | "recurrent",
                    },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1"
              >
                <option value="feedforward">Feedforward MLP</option>
                <option value="recurrent">Recurrent RNN</option>
              </select>
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Sensory (Reset)</span>
              <select
                value={draft.neural.sensory_mode ?? "standard"}
                onChange={(e) => {
                  const sm = e.target.value as "standard" | "extended";
                  setDraft({
                    ...draft,
                    neural: {
                      ...draft.neural,
                      sensory_mode: sm,
                      input_size: sm === "extended" ? 24 : 18,
                    },
                  });
                }}
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1"
              >
                <option value="standard">Standard (18)</option>
                <option value="extended">Extended (24)</option>
              </select>
            </label>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <label className="block">
              <span className="text-[#9A9690]">Motor (Reset)</span>
              <select
                value={draft.neural.motor_mode ?? "cartesian"}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    neural: {
                      ...draft.neural,
                      motor_mode: e.target.value as "cartesian" | "heading_turn",
                    },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1"
              >
                <option value="cartesian">Cartesian</option>
                <option value="heading_turn">Heading Turn</option>
              </select>
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Memory Slots</span>
              <input
                type="number"
                min={0}
                max={6}
                value={draft.neural.memory_size ?? 0}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    neural: { ...draft.neural, memory_size: Number(e.target.value) },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Neural Mut Rate</span>
              <input
                type="number"
                step="0.02"
                min={0}
                max={1}
                placeholder="auto"
                value={draft.evolution.neural_mutation_rate ?? ""}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    evolution: {
                      ...draft.evolution,
                      neural_mutation_rate:
                        e.target.value === "" ? null : Number(e.target.value),
                    },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
          </div>
          <label className="flex items-center gap-2 pt-0.5">
            <input
              type="checkbox"
              checked={Boolean(draft.neural.connection_evolution)}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  neural: { ...draft.neural, connection_evolution: e.target.checked },
                })
              }
            />
            <span>Enable Connection Mask Evolution (Reset)</span>
          </label>
          <div className="flex flex-col gap-1.5 pt-1">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={draft.behavior.enable_grouping}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    behavior: { ...draft.behavior, enable_grouping: e.target.checked },
                  })
                }
              />
              <span>Enable Herbivore Grouping</span>
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={draft.behavior.enable_territoriality}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    behavior: { ...draft.behavior, enable_territoriality: e.target.checked },
                  })
                }
              />
              <span>Enable Aggressive Territoriality</span>
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={draft.behavior.enable_food_memory}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    behavior: { ...draft.behavior, enable_food_memory: e.target.checked },
                  })
                }
              />
              <span>Enable Recent Food Memory</span>
            </label>
          </div>
        </div>

        {/* Environment, Disease & Rendering */}
        <div className="lab-card p-4 space-y-2.5">
          <h3 className="text-sm font-semibold text-[#E9E5DF] tracking-wide uppercase">Environment, Disease &amp; Canvas</h3>
          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="text-[#9A9690]">Base Temp (°C)</span>
              <input
                type="number"
                value={draft.environment.base_temperature}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    environment: {
                      ...draft.environment,
                      base_temperature: Number(e.target.value),
                    },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-[#9A9690]">Warming / 1k ticks</span>
              <input
                type="number"
                step="0.5"
                value={draft.environment.temperature_drift_per_1000_ticks}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    environment: {
                      ...draft.environment,
                      temperature_drift_per_1000_ticks: Number(e.target.value),
                    },
                  })
                }
                className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
              />
            </label>
          </div>

          <label className="flex items-center gap-2 pt-1">
            <input
              type="checkbox"
              checked={draft.disease.enabled}
              onChange={(e) =>
                setDraft({ ...draft, disease: { ...draft.disease, enabled: e.target.checked } })
              }
            />
            <span>Enable Pathogen Transmission (disabling clears active infections)</span>
          </label>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={draft.environment.day_night_cycle_enabled}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  environment: { ...draft.environment, day_night_cycle_enabled: e.target.checked },
                })
              }
            />
            <span>Day/Night Cycle</span>
          </label>

          <div className="border-t border-[#29292E] pt-2 space-y-1.5">
            <div className="text-[#E9E5DF] font-semibold">Canvas Rendering Overlays</div>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={renderSettings.showVisionRadius}
                onChange={(e) =>
                  onChangeRenderSettings({ ...renderSettings, showVisionRadius: e.target.checked })
                }
              />
              <span>Show All Vision Radii</span>
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={renderSettings.showTrails}
                onChange={(e) =>
                  onChangeRenderSettings({ ...renderSettings, showTrails: e.target.checked })
                }
              />
              <span>Show Movement Trails</span>
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={renderSettings.showEnergyBars}
                onChange={(e) =>
                  onChangeRenderSettings({ ...renderSettings, showEnergyBars: e.target.checked })
                }
              />
              <span>Show Organism Energy Bars</span>
            </label>
            <label className="flex items-center gap-2">
              <span className="text-[#9A9690]">Heatmap Overlay:</span>
              <select
                value={renderSettings.heatmapMode}
                onChange={(e) =>
                  onChangeRenderSettings({
                    ...renderSettings,
                    heatmapMode: e.target.value as HeatmapMode,
                  })
                }
                className="bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-0.5 text-[#E9E5DF]"
              >
                <option value="off">Off</option>
                <option value="food">Food Density</option>
                <option value="density">Population Density</option>
                <option value="deaths">Mortality Hotspots</option>
                <option value="temperature">Temperature Field</option>
              </select>
            </label>
          </div>
        </div>
      </div>

      <div className="lab-card p-4 space-y-2.5 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-[#E9E5DF] tracking-wide uppercase">
            Living Morphology (P1-C Heritable Organs)
          </h3>
          <span className="text-[11px] text-[#9A9690]">
            Structural enablement, init &amp; functional costs require restart; freeze/mutation update live.
          </span>
        </div>
        <div className="flex flex-wrap gap-4 pt-1">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              aria-label="Enable Morphology Evolution"
              checked={Boolean(draft.morphology?.enabled)}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  morphology: {
                    ...(draft.morphology ?? {
                      enabled: false,
                      frozen: false,
                      init_mode: "balanced_variation",
                      init_mean: 0.28,
                      init_std: 0.14,
                      mutation_rate: null,
                      mutation_strength: null,
                      ocular_vision_bonus_max: 0.45,
                      ocular_low_light_midpoint: 0.55,
                      ocular_maintenance_cost: 0.055,
                      chitin_armor_bonus_max: 0.3,
                      chitin_speed_penalty_max: 0.22,
                      chitin_movement_cost_max: 0.28,
                      chitin_maintenance_cost: 0.065,
                      mantle_tolerance_bonus_max: 9.0,
                      mantle_maintenance_cost: 0.055,
                    }),
                    enabled: e.target.checked,
                  },
                })
              }
            />
            <span>Enable Morphology Evolution (Reset)</span>
          </label>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              aria-label="Freeze Morphology Evolution"
              checked={Boolean(draft.morphology?.frozen)}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  morphology: {
                    ...(draft.morphology ?? {
                      enabled: false,
                      frozen: false,
                      init_mode: "balanced_variation",
                      init_mean: 0.28,
                      init_std: 0.14,
                      mutation_rate: null,
                      mutation_strength: null,
                      ocular_vision_bonus_max: 0.45,
                      ocular_low_light_midpoint: 0.55,
                      ocular_maintenance_cost: 0.055,
                      chitin_armor_bonus_max: 0.3,
                      chitin_speed_penalty_max: 0.22,
                      chitin_movement_cost_max: 0.28,
                      chitin_maintenance_cost: 0.065,
                      mantle_tolerance_bonus_max: 9.0,
                      mantle_maintenance_cost: 0.055,
                    }),
                    frozen: e.target.checked,
                  },
                })
              }
            />
            <span>Freeze Morphology Mutations (Live)</span>
          </label>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-2 pt-1">
          <label className="block">
            <span className="text-[#9A9690]">Init Distribution (Reset)</span>
            <select
              aria-label="Morphology Initial Distribution"
              value={draft.morphology?.init_mode ?? "balanced_variation"}
              onChange={(e) =>
                draft.morphology &&
                setDraft({
                  ...draft,
                  morphology: {
                    ...draft.morphology,
                    init_mode: e.target.value as "zero" | "balanced_variation" | "uniform",
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1"
            >
              <option value="balanced_variation">Balanced Variation</option>
              <option value="zero">Zero Investment</option>
              <option value="uniform">Uniform [0, 1]</option>
            </select>
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Morph Mut Rate (Live)</span>
            <input
              type="number"
              step="0.02"
              min={0}
              max={1}
              placeholder="auto"
              value={draft.morphology?.mutation_rate ?? ""}
              onChange={(e) =>
                draft.morphology &&
                setDraft({
                  ...draft,
                  morphology: {
                    ...draft.morphology,
                    mutation_rate: e.target.value === "" ? null : Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Ocular Bonus Max (Reset)</span>
            <input
              type="number"
              step="0.05"
              min={0}
              max={1.2}
              value={draft.morphology?.ocular_vision_bonus_max ?? 0.45}
              onChange={(e) =>
                draft.morphology &&
                setDraft({
                  ...draft,
                  morphology: {
                    ...draft.morphology,
                    ocular_vision_bonus_max: Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Ocular Upkeep (Reset)</span>
            <input
              type="number"
              step="0.005"
              min={0}
              max={0.5}
              value={draft.morphology?.ocular_maintenance_cost ?? 0.055}
              onChange={(e) =>
                draft.morphology &&
                setDraft({
                  ...draft,
                  morphology: {
                    ...draft.morphology,
                    ocular_maintenance_cost: Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Chitin Armor Max (Reset)</span>
            <input
              type="number"
              step="0.02"
              min={0}
              max={0.55}
              value={draft.morphology?.chitin_armor_bonus_max ?? 0.3}
              onChange={(e) =>
                draft.morphology &&
                setDraft({
                  ...draft,
                  morphology: {
                    ...draft.morphology,
                    chitin_armor_bonus_max: Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Chitin Upkeep (Reset)</span>
            <input
              type="number"
              step="0.005"
              min={0}
              max={0.5}
              value={draft.morphology?.chitin_maintenance_cost ?? 0.065}
              onChange={(e) =>
                draft.morphology &&
                setDraft({
                  ...draft,
                  morphology: {
                    ...draft.morphology,
                    chitin_maintenance_cost: Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Mantle +°C Max (Reset)</span>
            <input
              type="number"
              step="0.5"
              min={0}
              max={20}
              value={draft.morphology?.mantle_tolerance_bonus_max ?? 9.0}
              onChange={(e) =>
                draft.morphology &&
                setDraft({
                  ...draft,
                  morphology: {
                    ...draft.morphology,
                    mantle_tolerance_bonus_max: Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Mantle Upkeep (Reset)</span>
            <input
              type="number"
              step="0.005"
              min={0}
              max={0.5}
              value={draft.morphology?.mantle_maintenance_cost ?? 0.055}
              onChange={(e) =>
                draft.morphology &&
                setDraft({
                  ...draft,
                  morphology: {
                    ...draft.morphology,
                    mantle_maintenance_cost: Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
        </div>
      </div>

      {/* P2-A Communication Settings */}
      <div className="lab-card p-4 space-y-2.5 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-[#E9E5DF] tracking-wide uppercase">
            P2-A: Evolutionary Communication (The First Language)
          </h3>
          <span className="text-[11px] text-[#9A9690]">
            Neural mode only · bounded local pulses without pre-assigned meanings
          </span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              aria-label="Enable Evolutionary Communication"
              checked={Boolean(draft.communication?.enabled)}
              onChange={(e) => {
                const baseComm = draft.communication ?? {
                  enabled: false,
                  reception_enabled: true,
                  max_intensity: 1.0,
                  transmission_radius: 140.0,
                  attenuation_power: 1.5,
                  signal_duration_ticks: 4,
                  emission_threshold: 0.5,
                  emission_energy_cost: 0.14,
                  sensory_maintenance_cost: 0.015,
                  max_active_signals: 1500,
                  init_gain_mean: 1.0,
                  init_gain_std: 0.25,
                  mutation_rate: null,
                  mutation_strength: null,
                  frozen: false,
                };
                setDraft({
                  ...draft,
                  behavior: e.target.checked
                    ? { ...draft.behavior, brain_mode: "neural" }
                    : draft.behavior,
                  communication: {
                    ...baseComm,
                    enabled: e.target.checked,
                  },
                });
              }}
            />
            <span>Enable Signal Channel (Reset, auto-selects Neural)</span>
          </label>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              aria-label="Enable Signal Reception"
              checked={Boolean(draft.communication?.reception_enabled ?? true)}
              onChange={(e) =>
                draft.communication &&
                setDraft({
                  ...draft,
                  communication: {
                    ...draft.communication,
                    reception_enabled: e.target.checked,
                  },
                })
              }
            />
            <span>Enable Signal Reception (Reset)</span>
          </label>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              aria-label="Freeze Communication Evolution"
              checked={Boolean(draft.communication?.frozen)}
              onChange={(e) =>
                draft.communication &&
                setDraft({
                  ...draft,
                  communication: {
                    ...draft.communication,
                    frozen: e.target.checked,
                  },
                })
              }
            />
            <span>Freeze Comm Parameters (Live)</span>
          </label>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-2 pt-1">
          <label className="block">
            <span className="text-[#9A9690]">Transmission Radius (Reset)</span>
            <input
              type="number"
              step="10"
              min={25}
              max={350}
              value={draft.communication?.transmission_radius ?? 140}
              onChange={(e) =>
                draft.communication &&
                setDraft({
                  ...draft,
                  communication: {
                    ...draft.communication,
                    transmission_radius: Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Pulse Lifetime Ticks (Reset)</span>
            <input
              type="number"
              step="1"
              min={1}
              max={12}
              value={draft.communication?.signal_duration_ticks ?? 4}
              onChange={(e) =>
                draft.communication &&
                setDraft({
                  ...draft,
                  communication: {
                    ...draft.communication,
                    signal_duration_ticks: Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Emission Energy Cost (Reset)</span>
            <input
              type="number"
              step="0.02"
              min={0}
              max={5}
              value={draft.communication?.emission_energy_cost ?? 0.14}
              onChange={(e) =>
                draft.communication &&
                setDraft({
                  ...draft,
                  communication: {
                    ...draft.communication,
                    emission_energy_cost: Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
          <label className="block">
            <span className="text-[#9A9690]">Comm Mut Rate (Live)</span>
            <input
              type="number"
              step="0.02"
              min={0}
              max={1}
              placeholder="auto"
              value={draft.communication?.mutation_rate ?? ""}
              onChange={(e) =>
                draft.communication &&
                setDraft({
                  ...draft,
                  communication: {
                    ...draft.communication,
                    mutation_rate: e.target.value === "" ? null : Number(e.target.value),
                  },
                })
              }
              className="mt-1 w-full bg-[#09090B] border border-[#29292E] rounded-[2px] px-2 py-1 font-mono"
            />
          </label>
        </div>
      </div>

      <div className="flex flex-wrap gap-3">
        <button
          type="button"
          onClick={applyLive}
          className="px-4 py-2 rounded-[2px] bg-[#E9E5DF] hover:bg-white text-[#09090B] font-semibold text-xs flex items-center gap-1.5"
        >
          <Save className="w-3.5 h-3.5" /> Apply Live Parameters
        </button>
        <button
          type="button"
          onClick={resetWorld}
          className="px-4 py-2 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] hover:border-[#A6192E]/70 text-[#E9E5DF] font-semibold text-xs"
        >
          Restart World With Settings
        </button>
      </div>
    </div>
  );
};
