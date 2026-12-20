import React, { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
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
import { Download, Radio, Zap } from "lucide-react";
import { api } from "../api/client";
import { OBSERVER_CHART_CHROME } from "../styles/observerTokens";
import type { HistoryPoint, SimulationFrame } from "../types/evoworld";

interface EvolutionDashboardProps {
  frame: SimulationFrame | null;
}

export const EvolutionDashboard: React.FC<EvolutionDashboardProps> = ({ frame }) => {
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [deathCauses, setDeathCauses] = useState<Record<string, number>>({});
  const [generations, setGenerations] = useState<Record<string, number | null>[]>([]);

  const refresh = async () => {
    try {
      const [ts, tr] = await Promise.all([api.getTimeseries(), api.getTraits()]);
      setHistory(ts.history);
      setDeathCauses(ts.death_causes);
      setGenerations(tr.generations);
    } catch {
      // transient skip
    }
  };

  useEffect(() => {
    refresh();
  }, [frame?.tick ? Math.floor(frame.tick / 15) : 0]);

  const deathData = Object.entries(deathCauses).map(([cause, count]) => ({
    cause,
    count,
  }));

  const latest = history[history.length - 1];
  const liveMetrics = (frame?.metrics as HistoryPoint | undefined) ?? latest;
  const ledger = frame?.energy_ledger ?? {};

  return (
    <div className="space-y-4">
      {/* Top KPI Row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 flex-1">
          <div className="lab-card p-3">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Population</div>
            <div className="text-lg font-mono font-semibold text-[#E9E5DF] tabular-nums">
              {frame?.organisms.length ?? liveMetrics?.population ?? 0}
            </div>
          </div>
          <div className="lab-card p-3">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Hist / Cur Max Gen</div>
            <div className="text-lg font-mono font-semibold text-[#E9E5DF] tabular-nums">
              G{liveMetrics?.historical_max_generation ?? 1} / G{liveMetrics?.current_max_generation ?? 1}
            </div>
          </div>
          <div className="lab-card p-3">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Phys / Neural Div</div>
            <div className="text-lg font-mono font-semibold text-[#E9E5DF] tabular-nums">
              {(liveMetrics?.genetic_diversity ?? 0).toFixed(3)} /{" "}
              {(liveMetrics?.neural_diversity ?? 0).toFixed(2)}
            </div>
          </div>
          <div className="lab-card p-3">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">
              Completed Lifespan (n={liveMetrics?.completed_lifespan_samples ?? 0})
            </div>
            <div className="text-lg font-mono font-semibold text-[#E9E5DF] tabular-nums">
              {liveMetrics?.avg_completed_lifespan != null
                ? `${liveMetrics.avg_completed_lifespan.toFixed(0)}t`
                : "N/A"}
            </div>
          </div>
          <div className="lab-card p-3">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Births / Deaths</div>
            <div className="text-lg font-mono font-semibold text-[#E9E5DF] tabular-nums">
              <span className="text-[#E9E5DF]">{liveMetrics?.total_births ?? 0}</span>
              {" / "}
              <span className="text-[#A6192E]">{liveMetrics?.total_deaths ?? 0}</span>
            </div>
          </div>
          <div className="lab-card p-3">
            <div className="text-[10px] uppercase tracking-wider text-[#9A9690]">Active Lineages</div>
            <div className="text-lg font-mono font-semibold text-[#B8A58B] tabular-nums">
              {liveMetrics?.active_lineages ?? 0}
            </div>
          </div>
        </div>

        <div className="flex gap-2">
          <a
            href="/api/analytics/export/csv"
            className="px-3 py-2 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5 text-[#E9E5DF]" /> CSV
          </a>
          <a
            href="/api/analytics/export/json"
            className="px-3 py-2 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5 text-[#A6192E]" /> JSON
          </a>
        </div>
      </div>

      {/* Ecosystem Energy & Biomass Ledger */}
      <div className="lab-card p-3.5">
        <div className="text-xs font-semibold text-[#E9E5DF] mb-2 flex items-center gap-1.5 uppercase tracking-wide">
          <Zap className="w-3.5 h-3.5 text-[#A6192E]" /> Conserved Energy & Biomass Ledger (Last Tick)
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2 text-xs font-mono tabular-nums">
          <div className="lab-panel p-2">
            <div className="text-[10px] text-[#9A9690]">Stored Energy</div>
            <div className="text-[#E9E5DF]">{(ledger.organism_stored_energy ?? 0).toFixed(0)}</div>
          </div>
          <div className="lab-panel p-2">
            <div className="text-[10px] text-[#9A9690]">Biomass Pool</div>
            <div className="text-[#E9E5DF]">{(ledger.organism_biomass_energy ?? 0).toFixed(0)}</div>
          </div>
          <div className="lab-panel p-2">
            <div className="text-[10px] text-[#9A9690]">World Food E</div>
            <div className="text-[#E9E5DF]">{(ledger.world_food_energy ?? 0).toFixed(0)}</div>
          </div>
          <div className="lab-panel p-2">
            <div className="text-[10px] text-[#9A9690]">Feeding Gain</div>
            <div className="text-[#E9E5DF]">+{(ledger.feeding_gained ?? 0).toFixed(1)}</div>
          </div>
          <div className="lab-panel p-2">
            <div className="text-[10px] text-[#9A9690]">Predation Gain</div>
            <div className="text-[#B8A58B]">+{(ledger.predation_gained ?? 0).toFixed(1)}</div>
          </div>
          <div className="lab-panel p-2">
            <div className="text-[10px] text-[#9A9690]">Metabolic Spend</div>
            <div className="text-[#A6192E]">-{(ledger.metabolic_spent ?? 0).toFixed(1)}</div>
          </div>
          <div className="lab-panel p-2">
            <div className="text-[10px] text-[#9A9690]">Repro Dissipated</div>
            <div className="text-[#9A9690]">{(ledger.reproduction_dissipated ?? 0).toFixed(1)}</div>
          </div>
          <div className="lab-panel p-2">
            <div className="text-[10px] text-[#9A9690]">Carrion Drop</div>
            <div className="text-[#B8A58B]">{(ledger.carrion_dropped ?? 0).toFixed(1)}</div>
          </div>
        </div>
      </div>

      {/* Main Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="lab-card p-4">
          <h3 className="text-sm font-semibold text-[#E9E5DF] mb-2">
            Trophic Population & Resource Dynamics
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis dataKey="tick" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Area isAnimationActive={false} type="monotone" dataKey="herbivores" stackId="1" stroke="#10b981" fill="#10b981" fillOpacity={0.35} name="Herbivores" />
                <Area isAnimationActive={false} type="monotone" dataKey="omnivores" stackId="1" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.35} name="Omnivores" />
                <Area isAnimationActive={false} type="monotone" dataKey="carnivores" stackId="1" stroke="#f43f5e" fill="#f43f5e" fillOpacity={0.4} name="Carnivores" />
                <Line isAnimationActive={false} type="monotone" dataKey="food_count" stroke="#38bdf8" dot={false} strokeWidth={1.5} name="Food Units" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lab-card p-4">
          <h3 className="text-sm font-semibold text-[#E9E5DF] mb-2">
            Trait Evolution Trends (Population Means)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis dataKey="tick" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis yAxisId="left" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis yAxisId="right" orientation="right" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line isAnimationActive={false} yAxisId="left" type="monotone" dataKey="avg_speed" stroke="#2dd4bf" dot={false} strokeWidth={2} name="Avg Speed" />
                <Line isAnimationActive={false} yAxisId="left" type="monotone" dataKey="avg_body_size" stroke="#f59e0b" dot={false} strokeWidth={2} name="Avg Size" />
                <Line isAnimationActive={false} yAxisId="right" type="monotone" dataKey="avg_vision" stroke="#38bdf8" dot={false} strokeWidth={2} name="Avg Vision" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lab-card p-4">
          <h3 className="text-sm font-semibold text-[#E9E5DF] mb-2">
            Genetic & Neural Diversity, Immunity & Thermal Adaptation
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis dataKey="tick" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis yAxisId="norm" domain={[0, 1]} stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis yAxisId="temp" orientation="right" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line isAnimationActive={false} yAxisId="norm" type="monotone" dataKey="genetic_diversity" stroke="#a78bfa" dot={false} strokeWidth={2} name="Physical Div" />
                <Line isAnimationActive={false} yAxisId="norm" type="monotone" dataKey="neural_diversity" stroke="#38bdf8" dot={false} strokeWidth={1.8} name="Neural Div" />
                <Line isAnimationActive={false} yAxisId="norm" type="monotone" dataKey="avg_disease_resistance" stroke="#34d399" dot={false} strokeWidth={2} name="Immunity" />
                <Line isAnimationActive={false} yAxisId="temp" type="monotone" dataKey="avg_temp_tolerance" stroke="#fb923c" dot={false} strokeWidth={2} name="Temp Opt (°C)" />
                <Line isAnimationActive={false} yAxisId="temp" type="monotone" dataKey="ambient_temp" stroke="#f43f5e" strokeDasharray="4 4" dot={false} strokeWidth={1.5} name="Ambient °C" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lab-card p-4">
          <h3 className="text-sm font-semibold text-[#E9E5DF] mb-2">
            Causes of Death & Birth/Death Rates
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={deathData}>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis dataKey="cause" interval={0} stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={10} />
                <YAxis stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={10} />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Bar isAnimationActive={false} dataKey="count" fill="#A6192E" radius={[2, 2, 0, 0]} name="Deaths" />
              </BarChart>
            </ResponsiveContainer>

            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis dataKey="tick" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={10} />
                <YAxis stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={10} />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Line isAnimationActive={false} type="monotone" dataKey="births_window" stroke="#10b981" dot={false} name="Births/win" />
                <Line isAnimationActive={false} type="monotone" dataKey="deaths_window" stroke="#f43f5e" dot={false} name="Deaths/win" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Evolutionary Communication Summary (when active) */}
      {(frame?.environment?.communication_summary?.enabled || liveMetrics?.communication_enabled) && (
        <div data-testid="dashboard-communication-card" className="lab-card p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-[#E9E5DF] flex items-center gap-1.5">
              <Radio className="w-4 h-4 text-[#E9E5DF]" /> Evolutionary Communication (Local Pulses)
            </h3>
            <div className="flex flex-wrap gap-3 text-xs font-mono tabular-nums text-[#9A9690]">
              <span>
                Active Pulses:{" "}
                <strong className="text-[#E9E5DF]">
                  {frame?.environment?.communication_summary?.active_signals_count ??
                    liveMetrics?.active_signals_count ??
                    0}
                </strong>
              </span>
              <span>
                Emitted/t:{" "}
                <strong className="text-[#E9E5DF]">{liveMetrics?.signals_per_tick ?? 0}</strong>
              </span>
              <span>
                Total Emitted:{" "}
                <strong className="text-[#E9E5DF]">
                  {frame?.environment?.communication_summary?.total_signals_emitted ??
                    liveMetrics?.signals_emitted_total ??
                    0}
                </strong>
              </span>
              <span>
                Comm E/t:{" "}
                <strong className="text-[#B8A58B]">
                  {(liveMetrics?.comm_energy_per_tick ?? 0).toFixed(2)}
                </strong>
              </span>
            </div>
          </div>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis dataKey="tick" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis yAxisId="cnt" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis
                  yAxisId="gain"
                  orientation="right"
                  domain={[0, 1]}
                  stroke={OBSERVER_CHART_CHROME.axisStroke}
                  fontSize={11}
                />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  isAnimationActive={false}
                  yAxisId="cnt"
                  type="monotone"
                  dataKey="signals_per_tick"
                  stroke="#E9E5DF"
                  dot={false}
                  strokeWidth={2}
                  name="Signals / Tick"
                />
                <Line
                  isAnimationActive={false}
                  yAxisId="gain"
                  type="monotone"
                  dataKey="mean_emission_gain"
                  stroke="#B88C54"
                  dot={false}
                  strokeWidth={1.8}
                  name="Mean Emission Gain"
                />
                <Line
                  isAnimationActive={false}
                  yAxisId="gain"
                  type="monotone"
                  dataKey="mean_receiver_gain"
                  stroke="#38bdf8"
                  dot={false}
                  strokeWidth={1.8}
                  name="Mean Receiver Gain"
                />
                <Line
                  isAnimationActive={false}
                  yAxisId="gain"
                  type="monotone"
                  dataKey="mean_range_investment"
                  stroke="#9A9690"
                  dot={false}
                  strokeDasharray="3 3"
                  strokeWidth={1.5}
                  name="Mean Range Invest"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Generational Comparison Table */}
      <div className="lab-card p-4">
        <h3 className="text-sm font-semibold text-[#E9E5DF] mb-2">
          Generational Trait Comparison
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px] tracking-wider">
              <tr>
                <th className="py-2 px-2">Gen</th>
                <th className="py-2 px-2">Total (Living)</th>
                <th className="py-2 px-2">Avg Speed</th>
                <th className="py-2 px-2">Avg Size</th>
                <th className="py-2 px-2">Avg Vision</th>
                <th className="py-2 px-2">Avg Immunity</th>
                <th className="py-2 px-2">Avg Offspring</th>
                <th className="py-2 px-2">Completed Lifespan</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#29292E]/70 font-mono tabular-nums">
              {generations.slice(-10).map((g) => (
                <tr key={String(g.generation)} className="hover:bg-[#16161B]">
                  <td className="py-1.5 px-2 text-[#E9E5DF]">G{g.generation}</td>
                  <td className="py-1.5 px-2">
                    {g.count} ({g.living})
                  </td>
                  <td className="py-1.5 px-2">{g.avg_speed}</td>
                  <td className="py-1.5 px-2">{g.avg_body_size}</td>
                  <td className="py-1.5 px-2">{g.avg_vision}</td>
                  <td className="py-1.5 px-2">{g.avg_disease_resistance}</td>
                  <td className="py-1.5 px-2 text-[#B8A58B]">{g.avg_offspring}</td>
                  <td className="py-1.5 px-2">
                    {g.avg_completed_lifespan != null ? `${g.avg_completed_lifespan}t` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Scientific Metric Definitions & Epistemic Boundaries */}
      <div
        data-testid="scientific-metric-definitions"
        className="lab-card p-4 space-y-2.5 border-[#29292E] text-xs"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#29292E] pb-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-[#E9E5DF]">
            Metric Definitions &amp; Scientific Interpretation Boundaries
          </h3>
          <span className="text-[10px] font-mono text-[#9A9690]">
            Observational &amp; Conserved-Energy Laboratory Definitions
          </span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-2.5 text-[11px] text-[#9A9690]">
          <div className="lab-panel p-2.5 space-y-1">
            <div className="font-semibold text-[#E9E5DF]">Population, Lifespan &amp; Extinction</div>
            <p className="leading-relaxed">
              Census counts living organisms at tick end. <strong className="text-[#E9E5DF]">Completed Lifespan</strong>{" "}
              excludes living right-censored organisms; Kaplan-Meier curves in Genetics Lab handle censoring explicitly.
            </p>
          </div>
          <div className="lab-panel p-2.5 space-y-1">
            <div className="font-semibold text-[#E9E5DF]">Realized Offspring &amp; Selection</div>
            <p className="leading-relaxed">
              EvoWorld imposes no external fitness score. Realized offspring and selection differentials reflect
              emergent survival and energy capture under finite carrying capacity and genetic drift.
            </p>
          </div>
          <div className="lab-panel p-2.5 space-y-1">
            <div className="font-semibold text-[#E9E5DF]">Diversity &amp; Neural Complexity ≠ Intelligence</div>
            <p className="leading-relaxed">
              Physical/neural diversity measure normalized trait and synapse SD. Active synapse density measures
              controller parameter budget and metabolic cost—never general intelligence or consciousness.
            </p>
          </div>
          <div className="lab-panel p-2.5 space-y-1">
            <div className="font-semibold text-[#E9E5DF]">Metabolic Ledger &amp; Signaling ≠ Language</div>
            <p className="leading-relaxed">
              All metabolism, organ upkeep, reproduction, and signal emissions obey Stage 8 energy conservation.
              Signal counts measure attenuated local pulse coupling, not symbolic or semantic language.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
