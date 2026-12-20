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
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, RefreshCw } from "lucide-react";
import { api } from "../api/client";
import { OBSERVER_CHART_CHROME } from "../styles/observerTokens";
import type { TraitDistribution } from "../types/evoworld";

const LINEAGE_PALETTE = ["#14b8a6", "#10b981", "#38bdf8", "#f59e0b", "#a78bfa", "#f43f5e"];

export const GeneticsLab: React.FC = () => {
  const [traits, setTraits] = useState<Record<string, TraitDistribution>>({});
  const [selectedTrait, setSelectedTrait] = useState<string>("movement_speed");
  const [corrData, setCorrData] = useState<{
    sample_size: number;
    completed_lifespan_sample_size: number;
    disclaimer: string;
    correlations: { trait: string; r_lifespan: number; r_offspring: number }[];
    scatter_samples: Record<string, number | string | boolean>[];
  } | null>(null);
  const [survival, setSurvival] = useState<{
    total_observed: number;
    uncensored_deaths: number;
    censored_living: number;
    median_survival_age: number | null;
    note?: string;
    curve: { age: number; survival_prob: number; at_risk: number }[];
  } | null>(null);
  const [lineageSeries, setLineageSeries] = useState<{ tick: number; shares: Record<string, number> }[]>([]);
  const [clusters, setClusters] = useState<{
    note: string;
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
  } | null>(null);

  const load = async () => {
    try {
      const [tRes, cRes, sRes, lRes, clRes] = await Promise.all([
        api.getTraits(),
        api.getCorrelations(),
        api.getSurvival(),
        api.getLineageTimeseries(),
        api.getClusters(),
      ]);
      setTraits(tRes.distributions.traits);
      setCorrData(cRes);
      setSurvival(sRes);
      setLineageSeries(lRes);
      setClusters(clRes);
    } catch {
      // ignore transient error
    }
  };

  useEffect(() => {
    load();
  }, []);

  const traitKeys = Object.keys(traits);
  const activeDist = traits[selectedTrait];
  const histBars =
    activeDist?.bins.map((b) => ({
      range: `${b.start.toFixed(1)}–${b.end.toFixed(1)}`,
      count: b.count,
    })) ?? [];

  // Flatten top lineage shares for chart
  const lineageKeys = Array.from(
    new Set(lineageSeries.flatMap((pt) => Object.keys(pt.shares)))
  ).slice(0, 6);
  const lineageChartRows = lineageSeries.map((pt) => ({
    tick: pt.tick,
    ...Object.fromEntries(lineageKeys.map((k) => [k, Math.round((pt.shares[k] ?? 0) * 1000) / 10])),
  }));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-[#E9E5DF] tracking-wide">Genetics & Survival Laboratory</h2>
          <p className="text-xs text-[#9A9690]">
            Fixed-bound gene distributions, censored Kaplan-Meier survival analysis, lineage shares,
            and trait correlations.
          </p>
        </div>
        <button
          type="button"
          onClick={load}
          className="px-3 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1.5"
        >
          <RefreshCw className="w-3.5 h-3.5 text-[#E9E5DF]" /> Refresh Analysis
        </button>
      </div>

      {/* Gene Distribution Histogram */}
      <div className="lab-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-sm font-semibold text-[#E9E5DF]">
              Gene Histogram (Fixed Bounds):
            </span>
            <select
              value={selectedTrait}
              onChange={(e) => setSelectedTrait(e.target.value)}
              className="bg-[#09090B] border border-[#29292E] rounded-[2px] px-2.5 py-1 text-xs text-[#E9E5DF]"
            >
              {(traitKeys.length > 0 ? traitKeys : ["movement_speed"]).map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </div>
          {activeDist && (
            <div className="flex flex-wrap gap-4 text-xs font-mono tabular-nums text-[#E9E5DF]">
              <span>Mean: {activeDist.mean.toFixed(3)}</span>
              <span>Std: {activeDist.std.toFixed(3)}</span>
              <span>Min: {activeDist.min.toFixed(3)}</span>
              <span>Max: {activeDist.max.toFixed(3)}</span>
            </div>
          )}
        </div>

        <div className="h-60">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={histBars}>
              <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
              <XAxis dataKey="range" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={10} />
              <YAxis stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
              <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
              <Bar isAnimationActive={false} dataKey="count" fill="#14b8a6" radius={[2, 2, 0, 0]} name="Organisms" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Kaplan-Meier Survival + Lineage Frequency Over Time */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="lab-card p-4 space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#E9E5DF]">
              Kaplan-Meier Survival Analysis
            </h3>
            <span className="text-[11px] font-mono tabular-nums text-[#E9E5DF]">
              Median: {survival?.median_survival_age != null ? `${survival.median_survival_age} ticks` : "N/A"}
            </span>
          </div>
          <p className="text-[11px] text-[#9A9690] tabular-nums">
            Observed deaths: {survival?.uncensored_deaths ?? 0} · Right-censored living:{" "}
            {survival?.censored_living ?? 0}
          </p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={survival?.curve ?? []}>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis dataKey="age" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis domain={[0, 1]} stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Line
                  isAnimationActive={false}
                  type="stepAfter"
                  dataKey="survival_prob"
                  stroke="#10b981"
                  dot={false}
                  strokeWidth={2}
                  name="Survival P(T > t)"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lab-card p-4 space-y-2">
          <h3 className="text-sm font-semibold text-[#E9E5DF]">
            Dominant Lineage Frequency Over Time (%)
          </h3>
          <p className="text-[11px] text-[#9A9690]">
            Percentage share of living population across top active founder lineages.
          </p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={lineageChartRows}>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis dataKey="tick" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                {lineageKeys.map((k, idx) => (
                  <Area
                    key={k}
                    isAnimationActive={false}
                    type="monotone"
                    dataKey={k}
                    stackId="1"
                    stroke={LINEAGE_PALETTE[idx % LINEAGE_PALETTE.length]}
                    fill={LINEAGE_PALETTE[idx % LINEAGE_PALETTE.length]}
                    fillOpacity={0.35}
                  />
                ))}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Correlation Analysis + Scatter */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="lab-card p-4 space-y-2">
          <h3 className="text-sm font-semibold text-[#E9E5DF]">
            Trait Correlations (Pearson r, n={corrData?.sample_size ?? 0}, deceased=
            {corrData?.completed_lifespan_sample_size ?? 0})
          </h3>
          {corrData?.disclaimer && (
            <div className="flex items-start gap-2 text-[11px] text-[#D8B27C] bg-[#1A140D] border border-[#B88C54]/45 rounded-[2px] p-2">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-[#B88C54]" />
              <span>{corrData.disclaimer}</span>
            </div>
          )}
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={corrData?.correlations ?? []} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis type="number" domain={[-1, 1]} stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={10} />
                <YAxis type="category" dataKey="trait" interval={0} width={135} stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={10} />
                <Tooltip contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar isAnimationActive={false} dataKey="r_lifespan" fill="#38bdf8" name="r vs Completed Lifespan" />
                <Bar isAnimationActive={false} dataKey="r_offspring" fill="#10b981" name="r vs Offspring" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lab-card p-4 space-y-2">
          <h3 className="text-sm font-semibold text-[#E9E5DF]">
            Scatter: Body Size vs Age (Living & Deceased)
          </h3>
          <p className="text-[11px] text-[#9A9690]">
            Sampled organisms showing morphological size spread against observed age.
          </p>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" stroke={OBSERVER_CHART_CHROME.gridStroke} />
                <XAxis type="number" dataKey="body_size" name="Body Size" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <YAxis type="number" dataKey="age" name="Age (ticks)" stroke={OBSERVER_CHART_CHROME.axisStroke} fontSize={11} />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} contentStyle={OBSERVER_CHART_CHROME.tooltipStyle} />
                <Scatter isAnimationActive={false} name="Organisms" data={corrData?.scatter_samples ?? []} fill="#2dd4bf" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Genetic Similarity Clusters */}
      <div className="lab-card p-4 space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-[#E9E5DF]">
            Genotype Similarity Clusters ({clusters?.cluster_count ?? 0}{" "}
            {(clusters?.cluster_count ?? 0) === 1 ? "group" : "groups"})
          </h3>
        </div>
        {clusters?.note && (
          <p className="text-[11px] text-[#9A9690] bg-[#09090B] border border-[#29292E] rounded-[2px] p-2">
            {clusters.note}
          </p>
        )}
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px] tracking-wider">
              <tr>
                <th className="py-1.5 px-2">Cluster</th>
                <th className="py-1.5 px-2">Size</th>
                <th className="py-1.5 px-2">Roles</th>
                <th className="py-1.5 px-2">Avg Speed</th>
                <th className="py-1.5 px-2">Avg Size</th>
                <th className="py-1.5 px-2">Avg Carnivory</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#29292E]/70 font-mono tabular-nums">
              {clusters?.clusters.map((cl) => (
                <tr key={cl.cluster_id} className="hover:bg-[#16161B]">
                  <td className="py-1.5 px-2 text-[#E9E5DF]">C{cl.cluster_id}</td>
                  <td className="py-1.5 px-2">{cl.count}</td>
                  <td className="py-1.5 px-2 text-[#9A9690]">
                    {Object.entries(cl.roles)
                      .map(([r, c]) => `${r}:${c}`)
                      .join(", ")}
                  </td>
                  <td className="py-1.5 px-2">{cl.avg_speed}</td>
                  <td className="py-1.5 px-2">{cl.avg_body_size}</td>
                  <td className="py-1.5 px-2">{cl.avg_food_preference}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
