import React, { useEffect, useState } from "react";
import { GitBranch, RefreshCw } from "lucide-react";
import { api } from "../api/client";
import { OBSERVER_ROLE_COLORS } from "../styles/observerTokens";
import type { AncestryTree, LineageSummary } from "../types/evoworld";

interface AncestryViewProps {
  focusOrgId: number | null;
  onSelectOrganism: (id: number) => void;
}

export const AncestryView: React.FC<AncestryViewProps> = ({
  focusOrgId,
  onSelectOrganism,
}) => {
  const [lineages, setLineages] = useState<{
    total_lineages: number;
    active_count: number;
    extinct_count: number;
    dominant: LineageSummary[];
    extinct: LineageSummary[];
  } | null>(null);
  const [tree, setTree] = useState<AncestryTree | null>(null);
  const [selectedLineage, setSelectedLineage] = useState<number | undefined>(undefined);

  const load = async (lineageId?: number, orgId?: number | null) => {
    try {
      const [linRes, treeRes] = await Promise.all([
        api.getLineages(),
        api.getAncestryTree({
          lineage_id: lineageId,
          focus_org_id: lineageId === undefined && orgId ? orgId : undefined,
        }),
      ]);
      setLineages(linRes);
      setTree(treeRes);
    } catch {
      // ignore transient error
    }
  };

  useEffect(() => {
    load(selectedLineage, focusOrgId);
  }, [focusOrgId, selectedLineage]);

  // Layout tree nodes by generation rows
  const byGen = new Map<number, typeof tree extends null ? never : NonNullable<typeof tree>["nodes"]>();
  tree?.nodes.forEach((n) => {
    const arr = byGen.get(n.generation) ?? [];
    arr.push(n);
    byGen.set(n.generation, arr);
  });
  const genKeys = Array.from(byGen.keys()).sort((a, b) => a - b);

  const posMap = new Map<number, { x: number; y: number }>();
  const rowHeight = 76;
  const colSpacing = 92;
  let maxCols = 1;
  genKeys.forEach((gk, rIdx) => {
    const row = byGen.get(gk) ?? [];
    maxCols = Math.max(maxCols, row.length);
    row.forEach((node, cIdx) => {
      posMap.set(node.id, {
        x: 70 + cIdx * colSpacing,
        y: 44 + rIdx * rowHeight,
      });
    });
  });

  const svgWidth = Math.max(680, maxCols * colSpacing + 120);
  const svgHeight = Math.max(320, genKeys.length * rowHeight + 70);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-[#E9E5DF] tracking-wide flex items-center gap-2">
            <GitBranch className="w-4 h-4 text-[#A6192E]" /> Lineage & Ancestry Explorer
          </h2>
          <p className="text-xs text-[#9A9690] tabular-nums">
            Active: {lineages?.active_count ?? 0} · Extinct: {lineages?.extinct_count ?? 0} · Total:{" "}
            {lineages?.total_lineages ?? 0}
          </p>
        </div>
        <button
          type="button"
          onClick={() => load(selectedLineage, focusOrgId)}
          className="px-3 py-1.5 rounded-[2px] bg-[#16161B] hover:bg-[#1E1E24] border border-[#29292E] text-xs text-[#E9E5DF] flex items-center gap-1.5"
        >
          <RefreshCw className="w-3.5 h-3.5 text-[#E9E5DF]" /> Refresh Tree
        </button>
      </div>

      {/* Interactive SVG Family Tree */}
      <div className="lab-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <span className="text-sm font-semibold text-[#E9E5DF]">
            Interactive Family Tree ({tree?.nodes.length ?? 0} nodes)
          </span>
          <span className="text-[11px] text-[#9A9690]">
            Click any node to inspect organism · Solid = living · Dashed = deceased
          </span>
        </div>
        <div className="overflow-auto max-h-[380px] bg-[#050507] border border-[#29292E] rounded-[2px]">
          {tree && tree.nodes.length > 0 ? (
            <svg width={svgWidth} height={svgHeight} className="block">
              {tree.edges.map((e, idx) => {
                const s = posMap.get(e.source);
                const t = posMap.get(e.target);
                if (!s || !t) return null;
                return (
                  <line
                    key={idx}
                    x1={s.x}
                    y1={s.y}
                    x2={t.x}
                    y2={t.y}
                    stroke="#29292E"
                    strokeWidth={1.5}
                  />
                );
              })}
              {tree.nodes.map((n) => {
                const pos = posMap.get(n.id);
                if (!pos) return null;
                const fill = OBSERVER_ROLE_COLORS[n.role] ?? "#E9E5DF";
                return (
                  <g
                    key={n.id}
                    transform={`translate(${pos.x}, ${pos.y})`}
                    onClick={() => onSelectOrganism(n.id)}
                    className="cursor-pointer"
                  >
                    <circle
                      r={n.is_focus ? 18 : 14}
                      fill="#09090B"
                      stroke={n.is_focus ? "#A6192E" : fill}
                      strokeWidth={n.is_focus ? 3 : 1.75}
                      strokeDasharray={n.alive ? undefined : "3 2"}
                    />
                    <text
                      textAnchor="middle"
                      dy="3"
                      fill="#E9E5DF"
                      fontSize="10"
                      fontFamily="monospace"
                    >
                      #{n.id}
                    </text>
                    <text
                      textAnchor="middle"
                      dy="26"
                      fill="#9A9690"
                      fontSize="9"
                      fontFamily="monospace"
                    >
                      G{n.generation} · off:{n.offspring_count}
                    </text>
                  </g>
                );
              })}
            </svg>
          ) : (
            <div className="p-8 text-center text-xs text-[#9A9690]">
              Run the simulation for a few generations or select an organism to build a tree.
            </div>
          )}
        </div>
      </div>

      {/* Dominant & Extinct Lineages */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="lab-card p-4">
          <h3 className="text-sm font-semibold text-[#E9E5DF] mb-2">Dominant Active Lineages</h3>
          <div className="overflow-x-auto max-h-64">
            <table className="w-full text-xs text-left">
              <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px] tracking-wider">
                <tr>
                  <th className="py-1.5 px-2">Lineage</th>
                  <th className="py-1.5 px-2">Role</th>
                  <th className="py-1.5 px-2">Living</th>
                  <th className="py-1.5 px-2">Total</th>
                  <th className="py-1.5 px-2">Max Gen</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#29292E]/70 font-mono tabular-nums">
                {lineages?.dominant.map((l) => (
                  <tr
                    key={l.lineage_id}
                    onClick={() => setSelectedLineage(l.lineage_id)}
                    className={`cursor-pointer hover:bg-[#16161B] ${
                      selectedLineage === l.lineage_id ? "bg-[#16161B]" : ""
                    }`}
                  >
                    <td className="py-1.5 px-2 text-[#E9E5DF]">#{l.lineage_id}</td>
                    <td className="py-1.5 px-2 text-[#9A9690]">{l.founder_role}</td>
                    <td className="py-1.5 px-2 text-[#E9E5DF]">{l.living_count}</td>
                    <td className="py-1.5 px-2">{l.total_members}</td>
                    <td className="py-1.5 px-2">G{l.max_generation}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="lab-card p-4">
          <h3 className="text-sm font-semibold text-[#A6192E] mb-2">Extinct Lineages</h3>
          <div className="overflow-x-auto max-h-64">
            <table className="w-full text-xs text-left">
              <thead className="text-[#9A9690] border-b border-[#29292E] uppercase text-[10px] tracking-wider">
                <tr>
                  <th className="py-1.5 px-2">Lineage</th>
                  <th className="py-1.5 px-2">Role</th>
                  <th className="py-1.5 px-2">Members</th>
                  <th className="py-1.5 px-2">Max Gen</th>
                  <th className="py-1.5 px-2">Extinct Tick</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#29292E]/70 font-mono tabular-nums">
                {lineages?.extinct.map((l) => (
                  <tr
                    key={l.lineage_id}
                    onClick={() => setSelectedLineage(l.lineage_id)}
                    className={`cursor-pointer hover:bg-[#16161B] ${
                      selectedLineage === l.lineage_id ? "bg-[#16161B]" : ""
                    }`}
                  >
                    <td className="py-1.5 px-2 text-[#9A9690]">#{l.lineage_id}</td>
                    <td className="py-1.5 px-2 text-[#9A9690]">{l.founder_role}</td>
                    <td className="py-1.5 px-2">{l.total_members}</td>
                    <td className="py-1.5 px-2">G{l.max_generation}</td>
                    <td className="py-1.5 px-2 text-[#A6192E]">{l.extinct_tick ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
