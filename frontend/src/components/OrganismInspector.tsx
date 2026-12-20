import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Brain,
  Crosshair,
  Dna,
  Eye,
  Flame,
  GitBranch,
  Heart,
  Radio,
  Scale,
  Shield,
  ShieldAlert,
  Skull,
  Zap,
} from "lucide-react";
import type { OrganismDetails, RenderOrganism } from "../types/evoworld";
import { NeuralVisualizer } from "./NeuralVisualizer";
import { drawProceduralOrganism } from "./WorldCanvas";

interface OrganismInspectorProps {
  organism: OrganismDetails | null;
  brainMode?: "rule_based" | "neural" | string;
  selectionNotice?: string | null;
  compareOrganism: OrganismDetails | null;
  onPinForCompare: (org: OrganismDetails | null) => void;
  trackSelected: boolean;
  onToggleTrack: () => void;
  onSelectOrganism: (id: number) => void;
  onOpenAncestry: (id: number) => void;
}

const GENE_META: { key: string; label: string; min: number; max: number }[] = [
  { key: "movement_speed", label: "Speed", min: 0.8, max: 7.5 },
  { key: "vision_radius", label: "Vision", min: 25, max: 180 },
  { key: "body_size", label: "Body Size", min: 3, max: 16 },
  { key: "basal_metabolic_rate", label: "Basal Metab.", min: 0.06, max: 0.9 },
  { key: "max_energy", label: "Energy Cap", min: 60, max: 360 },
  { key: "lifespan", label: "Lifespan", min: 600, max: 6500 },
  { key: "reproduction_threshold", label: "Repro Thresh", min: 0.42, max: 0.88 },
  { key: "reproduction_investment", label: "Repro Invest", min: 0.18, max: 0.52 },
  { key: "aggression", label: "Aggression", min: 0, max: 1 },
  { key: "risk_tolerance", label: "Risk Tol.", min: 0, max: 1 },
  { key: "exploration_tendency", label: "Explore", min: 0, max: 1 },
  { key: "food_preference", label: "Carnivory", min: 0, max: 1 },
  { key: "temperature_tolerance", label: "Temp Opt °C", min: -5, max: 42 },
  { key: "disease_resistance", label: "Immunity", min: 0, max: 1 },
  { key: "memory_retention", label: "Mem Retent.", min: 0, max: 1 },
  { key: "social_affinity", label: "Sociality", min: 0, max: 1 },
  { key: "foraging_persistence", label: "Persistence", min: 0, max: 1 },
];

const OrganismPreviewCanvas: React.FC<{ organism: OrganismDetails }> = ({ organism }) => {
  const previewRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = previewRef.current;
    if (!canvas) return;
    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = canvas.getContext("2d");
    } catch {
      return;
    }
    if (!ctx) return;
    const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    const w = 156;
    const h = 84;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#050507";
    ctx.fillRect(0, 0, w, h);

    // Minimal Observer specimen reticle hairline
    ctx.strokeStyle = "#29292E";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    const phen = organism.phenotype ?? {};
    const m = organism.morphology;
    const renderOrg: RenderOrganism = {
      id: organism.id,
      x: 0,
      y: 0,
      vx: 1,
      vy: 0,
      r: Number(phen.body_radius ?? 7),
      role: organism.role,
      strain: organism.strain_id,
      e: organism.energy,
      me: organism.max_energy,
      h: organism.health,
      mh: organism.max_health,
      age: organism.age,
      gen: organism.generation,
      lin: organism.lineage_id,
      st: organism.behavior_state,
      inf: organism.infected,
      vr: Number(phen.vision_radius ?? 80),
      spd: Number(phen.max_speed ?? 3),
      shp: String(phen.body_shape ?? "oval_grazer"),
      elg: Number(phen.elongation ?? 1.15),
      cr: Number(phen.sensory_crest_scale ?? 0.4),
      jaw: Number(phen.jaw_scale ?? 0.3),
      fin: Number(phen.fin_scale ?? 0.4),
      arm: Number(phen.armor_reduction ?? 0.05),
      hue: Number(organism.genome?.pattern_hue ?? 160),
      morph_on: Boolean(m?.enabled),
      oc: Number(m?.phenotype?.ocular_crest ?? 0),
      ch: Number(m?.phenotype?.chitin_shell ?? 0),
      th: Number(m?.phenotype?.thermal_mantle ?? 0),
    };
    const scaleFactor = 2.6;
    ctx.save();
    ctx.translate(w / 2 - 4, h / 2);
    ctx.scale(scaleFactor, scaleFactor);
    drawProceduralOrganism(ctx, renderOrg);
    ctx.restore();
  }, [organism]);

  return (
    <canvas
      ref={previewRef}
      aria-label="Organism morphology specimen preview"
      className="w-[156px] h-[84px] rounded-[2px] border border-[#29292E] bg-[#050507] shrink-0"
    />
  );
};

export const OrganismInspector: React.FC<OrganismInspectorProps> = ({
  organism,
  brainMode,
  selectionNotice = null,
  compareOrganism,
  onPinForCompare,
  trackSelected,
  onToggleTrack,
  onSelectOrganism,
  onOpenAncestry,
}) => {
  const [subTab, setSubTab] = useState<"overview" | "neural" | "compare">("overview");

  if (!organism) {
    return (
      <div className="lab-card p-5 h-full flex flex-col items-center justify-center text-center text-[#9A9690]">
        <Dna className="w-10 h-10 text-[#A6192E]/70 mb-2.5" />
        <p className="text-sm font-semibold text-[#E9E5DF] tracking-wide uppercase">Organism Inspector</p>
        {selectionNotice ? (
          <p className="text-xs text-[#B8A58B] mt-1.5 max-w-[260px]">{selectionNotice}</p>
        ) : (
          <p className="text-xs text-[#9A9690] mt-1.5 max-w-[260px]">
            Click any organism on the Live World canvas to inspect its morphology, 17-gene genome,
            energy ledger, lineage, neural brain activations, or compare two organisms side-by-side.
          </p>
        )}
      </div>
    );
  }

  const energyPct = Math.min(100, (organism.energy / Math.max(1, organism.max_energy)) * 100);
  const healthPct = Math.min(100, (organism.health / Math.max(1, organism.max_health)) * 100);

  return (
    <div className="lab-card p-3.5 h-full flex flex-col text-xs overflow-hidden">
      {/* Header */}
      <div className="flex items-start justify-between border-b border-[#29292E] pb-2.5 shrink-0">
        <div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono text-sm font-semibold tracking-wider text-[#E9E5DF] tabular-nums">
              ORG #{organism.id}
            </span>
            <span
              className={`px-1.5 py-0.5 rounded-[2px] text-[10px] uppercase font-semibold tracking-wider border ${
                organism.role === "herbivore"
                  ? "bg-[#E9E5DF]/10 text-[#E9E5DF] border-[#E9E5DF]/30"
                  : organism.role === "carnivore"
                  ? "bg-[#A6192E]/25 text-[#E9E5DF] border-[#A6192E]"
                  : "bg-[#B8A58B]/15 text-[#E9E5DF] border-[#B8A58B]/40"
              }`}
            >
              {organism.role}
            </span>
            {organism.strain_id !== "default" && (
              <span className="px-1.5 py-0.5 rounded-[2px] text-[10px] bg-[#09090B] border border-[#29292E] text-[#9A9690] font-mono">
                {organism.strain_id}
              </span>
            )}
            {!organism.alive && (
              <span className="px-1.5 py-0.5 rounded-[2px] text-[10px] bg-[#A6192E]/30 border border-[#A6192E] text-[#E9E5DF] flex items-center gap-1">
                <Skull className="w-3 h-3" /> {organism.cause_of_death ?? "deceased"}
              </span>
            )}
          </div>
          <p className="text-[11px] text-[#9A9690] mt-1 font-mono tabular-nums">
            G{organism.generation} · Lin #{organism.lineage_id} ·{" "}
            <span className="text-[#E9E5DF]">{organism.behavior_state}</span>
          </p>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onToggleTrack}
            title="Track organism camera"
            className={`px-2 py-1 rounded-[2px] border text-[11px] flex items-center gap-1 ${
              trackSelected
                ? "bg-[#E9E5DF]/15 border-[#E9E5DF] text-[#E9E5DF]"
                : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
            }`}
          >
            <Crosshair className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={() => onPinForCompare(organism)}
            title="Pin for side-by-side comparison"
            className={`px-2 py-1 rounded-[2px] border text-[11px] flex items-center gap-1 ${
              compareOrganism?.id === organism.id
                ? "bg-[#A6192E]/25 border-[#A6192E] text-[#E9E5DF]"
                : "bg-[#09090B] border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF]"
            }`}
          >
            <Scale className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={() => onOpenAncestry(organism.id)}
            title="Open ancestry tree"
            className="px-2 py-1 rounded-[2px] bg-[#09090B] hover:border-[#E9E5DF]/50 text-[#E9E5DF] border border-[#29292E] flex items-center gap-1 text-[11px]"
          >
            <GitBranch className="w-3 h-3" />
          </button>
        </div>
      </div>

      {/* Sub-navigation tabs */}
      <div className="flex gap-1 py-2 shrink-0 border-b border-[#29292E]">
        <button
          type="button"
          onClick={() => setSubTab("overview")}
          className={`px-2 py-1 rounded-[2px] text-[11px] font-medium border ${
            subTab === "overview"
              ? "bg-[#16161B] border-[#E9E5DF]/40 text-[#E9E5DF]"
              : "border-transparent text-[#9A9690] hover:text-[#E9E5DF]"
          }`}
        >
          Overview & Genome
        </button>
        <button
          type="button"
          onClick={() => setSubTab("neural")}
          className={`px-2 py-1 rounded-[2px] text-[11px] font-medium border flex items-center gap-1 ${
            subTab === "neural"
              ? "bg-[#16161B] border-[#A6192E] text-[#E9E5DF]"
              : "border-transparent text-[#9A9690] hover:text-[#E9E5DF]"
          }`}
        >
          <Brain className="w-3 h-3" /> Neural Brain
        </button>
        <button
          type="button"
          onClick={() => setSubTab("compare")}
          className={`px-2 py-1 rounded-[2px] text-[11px] font-medium border flex items-center gap-1 ${
            subTab === "compare"
              ? "bg-[#16161B] border-[#E9E5DF]/40 text-[#E9E5DF]"
              : "border-transparent text-[#9A9690] hover:text-[#E9E5DF]"
          }`}
        >
          <Scale className="w-3 h-3" /> Compare {compareOrganism ? `(#${compareOrganism.id})` : ""}
        </button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto pt-2.5 space-y-3 pr-1">
        {subTab === "overview" && (
          <>
            {/* P1-C Specimen & Living Morphology Section */}
            <div
              data-testid="inspector-morphology-section"
              className="rounded-[2px] border border-[#29292E] bg-[#09090B] p-2.5 space-y-2"
            >
              <div className="flex items-start justify-between gap-2.5">
                <OrganismPreviewCanvas organism={organism} />
                <div className="flex-1 min-w-0 space-y-1.5 text-[10px]">
                  <div className="flex items-center justify-between border-b border-[#29292E]/70 pb-1">
                    <span className="font-semibold tracking-wide uppercase text-[#E9E5DF]">
                      1. Derived Phenotype &amp; Living Morphology
                    </span>
                    <span className="font-mono text-[#9A9690]">
                      {organism.morphology?.enabled ? "Active" : "Disabled"}
                    </span>
                  </div>
                  {organism.morphology?.enabled ? (
                    <>
                      {[
                        {
                          label: "Ocular Crest",
                          val: organism.morphology.phenotype.ocular_crest,
                          color: "bg-[#E9E5DF]",
                          icon: <Eye className="w-3 h-3 text-[#E9E5DF]" />,
                        },
                        {
                          label: "Chitin Shell",
                          val: organism.morphology.phenotype.chitin_shell,
                          color: "bg-[#9A9690]",
                          icon: <Shield className="w-3 h-3 text-[#9A9690]" />,
                        },
                        {
                          label: "Thermal Mantle",
                          val: organism.morphology.phenotype.thermal_mantle,
                          color: "bg-[#A6192E]",
                          icon: <Flame className="w-3 h-3 text-[#A6192E]" />,
                        },
                      ].map((tr) => (
                        <div key={tr.label}>
                          <div className="flex justify-between text-[#E9E5DF]">
                            <span className="flex items-center gap-1">
                              {tr.icon}
                              {tr.label}
                            </span>
                            <span className="font-mono tabular-nums">{tr.val.toFixed(3)}</span>
                          </div>
                          <div className="h-1 bg-[#29292E] rounded-[1px] overflow-hidden">
                            <div
                              className={`h-full ${tr.color}`}
                              style={{ width: `${Math.min(100, tr.val * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </>
                  ) : (
                    <p className="text-[#9A9690] leading-snug">
                      Morphology evolution disabled in this world (legacy baseline geometry only).
                    </p>
                  )}
                </div>
              </div>

              {organism.morphology?.enabled && (
                <div className="grid grid-cols-2 gap-1.5 text-[10px] pt-1.5 border-t border-[#29292E]">
                  <div className="bg-[#111114] border border-[#29292E]/70 px-2 py-1 rounded-[2px]">
                    <div className="text-[#9A9690] uppercase tracking-wider text-[9px]">Effective Vision</div>
                    <div className="font-mono text-[#E9E5DF] tabular-nums">
                      {organism.morphology.environmental.effective_vision_radius.toFixed(1)}{" "}
                      <span className="text-[#9A9690]">
                        (base {organism.morphology.environmental.base_vision_radius.toFixed(0)},
                        illum {Math.round(organism.morphology.environmental.effective_illumination * 100)}%)
                      </span>
                    </div>
                  </div>
                  <div className="bg-[#111114] border border-[#29292E]/70 px-2 py-1 rounded-[2px]">
                    <div className="text-[#9A9690] uppercase tracking-wider text-[9px]">Armor &amp; Agility</div>
                    <div className="font-mono text-[#E9E5DF] tabular-nums">
                      +{Math.round(organism.morphology.phenotype.chitin_armor_bonus * 100)}% arm ·{" "}
                      -{Math.round(organism.morphology.phenotype.chitin_speed_penalty_fraction * 100)}% spd
                    </div>
                  </div>
                  <div className="bg-[#111114] border border-[#29292E]/70 px-2 py-1 rounded-[2px]">
                    <div className="text-[#9A9690] uppercase tracking-wider text-[9px]">Thermal Window</div>
                    <div className="font-mono text-[#E9E5DF] tabular-nums">
                      ±{organism.morphology.phenotype.effective_thermal_tolerance_width.toFixed(1)}°C{" "}
                      <span className="text-[#9A9690]">
                        (+{organism.morphology.phenotype.mantle_tolerance_bonus.toFixed(1)}°C)
                      </span>
                    </div>
                  </div>
                  <div className="bg-[#111114] border border-[#29292E]/70 px-2 py-1 rounded-[2px]">
                    <div className="text-[#9A9690] uppercase tracking-wider text-[9px]">Morph Upkeep / t</div>
                    <div className="font-mono text-[#A6192E] font-semibold tabular-nums">
                      -{organism.morphology.phenotype.total_maintenance_cost.toFixed(4)}
                    </div>
                  </div>
                  <div className="col-span-2 bg-[#111114] border border-[#29292E]/70 px-2 py-1 rounded-[2px] flex flex-wrap items-center justify-between gap-1 text-[10px]">
                    <span className="text-[#9A9690]">Lineage Morph:</span>
                    {organism.morphology.lineage_history?.parents?.length ? (
                      <span className="font-mono text-[#E9E5DF] tabular-nums">
                        Parents:{" "}
                        {organism.morphology.lineage_history.parents
                          .map((p) =>
                            p.available && p.morphology
                              ? `#${p.id}(${p.morphology.ocular_crest.toFixed(2)}/${p.morphology.chitin_shell.toFixed(2)}/${p.morphology.thermal_mantle.toFixed(2)})`
                              : `#${p.id}(unavailable)`
                          )
                          .join(", ")}
                      </span>
                    ) : (
                      <span className="text-[#9A9690]">Founder (no historical parent)</span>
                    )}
                    {organism.morphology.lineage_history?.offspring &&
                      organism.morphology.lineage_history.offspring.length > 0 && (
                        <span className="font-mono text-[#E9E5DF] tabular-nums">
                          Offspring ({organism.morphology.lineage_history.offspring.length}):{" "}
                          {organism.morphology.lineage_history.offspring
                            .slice(0, 3)
                            .map((c) =>
                              c.morphology
                                ? `#${c.id}(${c.morphology.ocular_crest.toFixed(2)}/${c.morphology.chitin_shell.toFixed(2)}/${c.morphology.thermal_mantle.toFixed(2)})`
                                : `#${c.id}`
                            )
                            .join(", ")}
                        </span>
                      )}
                  </div>
                </div>
              )}
            </div>

            {/* P2-A Communication Telemetry & Heritable Parameters */}
            <div
              data-testid="inspector-communication-section"
              className="p-2.5 bg-[#09090B] border border-[#29292E] rounded-[2px] space-y-2"
            >
              <div className="flex items-center justify-between border-b border-[#29292E]/70 pb-1">
                <span className="font-semibold tracking-wide uppercase text-[#E9E5DF] flex items-center gap-1.5 text-[11px]">
                  <Radio className="w-3.5 h-3.5 text-[#E9E5DF]" /> 2. Observed Communication &amp; Lifecycle
                </span>
                <span className="font-mono text-[10px] text-[#9A9690]">
                  {organism.communication?.enabled
                    ? organism.communication.reception_enabled
                      ? "Pulses (Tx + Rx)"
                      : "Emit-Only Control"
                    : organism.communication?.supported === false
                    ? "Unsupported (Rule-Based)"
                    : "Disabled"}
                </span>
              </div>

              {organism.communication?.enabled && organism.communication.genotype ? (
                <>
                  <div className="grid grid-cols-2 gap-1.5 text-[10px]">
                    <div className="bg-[#111114] border border-[#29292E]/70 px-2 py-1 rounded-[2px]">
                      <div className="text-[#9A9690] uppercase tracking-wider text-[9px]">Emitted Signals</div>
                      <div className="font-mono text-[#E9E5DF] tabular-nums">
                        {Number(organism.communication.signals_emitted_count ?? 0)} total ·{" "}
                        {Number(organism.communication.last_signal_emitted ?? 0).toFixed(2)} now
                        {Number(organism.communication.effective_radius ?? 0) > 0 && (
                          <span className="text-[#9A9690]">
                            {" "}· r={Number(organism.communication.effective_radius).toFixed(0)}
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="bg-[#111114] border border-[#29292E]/70 px-2 py-1 rounded-[2px]">
                      <div className="text-[#9A9690] uppercase tracking-wider text-[9px]">Received Signal</div>
                      <div className="font-mono text-[#E9E5DF] tabular-nums">
                        {Number(organism.communication.received_signal_intensity ?? 0).toFixed(2)} (
                        {Number(organism.communication.received_dir_x ?? 0).toFixed(2)},{" "}
                        {Number(organism.communication.received_dir_y ?? 0).toFixed(2)}) ·{" "}
                        {Number(organism.communication.signals_received_count ?? 0)} hits
                      </div>
                    </div>
                    <div className="bg-[#111114] border border-[#29292E]/70 px-2 py-1 rounded-[2px]">
                      <div className="text-[#9A9690] uppercase tracking-wider text-[9px]">Comm Energy Spent</div>
                      <div className="font-mono text-[#B8A58B] tabular-nums">
                        -{Number(organism.communication.comm_energy_spent_total ?? 0).toFixed(3)}
                      </div>
                    </div>
                    <div className="bg-[#111114] border border-[#29292E]/70 px-2 py-1 rounded-[2px]">
                      <div className="text-[#9A9690] uppercase tracking-wider text-[9px]">Emission Status</div>
                      <div
                        className={`font-mono tabular-nums ${
                          organism.communication.emit_suppressed
                            ? "text-[#A6192E]"
                            : "text-[#E9E5DF]"
                        }`}
                      >
                        {organism.communication.emit_suppressed
                          ? "Suppressed (Low Energy)"
                          : Number(organism.communication.last_signal_emitted ?? 0) > 0
                          ? "Emitting Pulse"
                          : "Silent"}
                      </div>
                    </div>
                  </div>
                  <div className="space-y-1 text-[10px]">
                    {[
                      { label: "Emission Gain", val: organism.communication.genotype.emission_gain },
                      { label: "Receiver Gain", val: organism.communication.genotype.receiver_gain },
                      { label: "Range Invest", val: organism.communication.genotype.range_investment },
                    ].map((cg) => (
                      <div key={cg.label}>
                        <div className="flex justify-between text-[#E9E5DF]">
                          <span>{cg.label}</span>
                          <span className="font-mono tabular-nums">{cg.val.toFixed(3)}</span>
                        </div>
                        <div className="h-1 bg-[#29292E] rounded-[1px] overflow-hidden">
                          <div
                            className="h-full bg-[#E9E5DF]/80"
                            style={{ width: `${Math.min(100, cg.val * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <p className="text-[10px] text-[#9A9690] leading-snug">
                  {organism.communication?.supported === false
                    ? "Rule-based controllers do not carry an evolvable neural signaling channel."
                    : "Evolutionary signaling is disabled in this world configuration."}
                </p>
              )}
            </div>

            <div className="space-y-2">
              <div>
                <div className="flex justify-between text-[11px] mb-0.5">
                  <span className="text-[#9A9690] flex items-center gap-1">
                    <Zap className="w-3 h-3 text-[#E9E5DF]" /> Energy
                  </span>
                  <span className="font-mono text-[#E9E5DF] tabular-nums">
                    {organism.energy.toFixed(1)} / {organism.max_energy.toFixed(0)}
                  </span>
                </div>
                <div className="h-1 bg-[#29292E] rounded-[1px] overflow-hidden">
                  <div className="h-full bg-[#E9E5DF]" style={{ width: `${energyPct}%` }} />
                </div>
              </div>

              <div>
                <div className="flex justify-between text-[11px] mb-0.5">
                  <span className="text-[#9A9690] flex items-center gap-1">
                    <Heart className="w-3 h-3 text-[#A6192E]" /> Health
                  </span>
                  <span className="font-mono text-[#E9E5DF] tabular-nums">
                    {organism.health.toFixed(1)} / {organism.max_health.toFixed(0)}
                  </span>
                </div>
                <div className="h-1 bg-[#29292E] rounded-[1px] overflow-hidden">
                  <div className="h-full bg-[#A6192E]" style={{ width: `${healthPct}%` }} />
                </div>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              <div className="lab-panel p-2">
                <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">Age / Max</div>
                <div className="font-mono text-[#E9E5DF] tabular-nums">
                  {organism.age}/{organism.max_age}
                </div>
              </div>
              <div className="lab-panel p-2">
                <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">Offspring</div>
                <div className="font-mono text-[#E9E5DF] tabular-nums">{organism.offspring_count}</div>
              </div>
              <div className="lab-panel p-2">
                <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">Food / Kills</div>
                <div className="font-mono text-[#E9E5DF] tabular-nums">
                  {organism.food_eaten} / {organism.kills}
                </div>
              </div>
              <div className="lab-panel p-2">
                <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">E Gained</div>
                <div className="font-mono text-[#E9E5DF] tabular-nums">{organism.energy_gained_total.toFixed(0)}</div>
              </div>
              <div className="lab-panel p-2">
                <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">E Spent</div>
                <div className="font-mono text-[#B8A58B] tabular-nums">{organism.energy_spent_total.toFixed(0)}</div>
              </div>
              <div className="lab-panel p-2">
                <div className="text-[10px] text-[#9A9690] uppercase tracking-wider">Armor</div>
                <div className="font-mono text-[#E9E5DF] tabular-nums">
                  {Math.round(Number(organism.phenotype.armor_reduction ?? 0) * 100)}%
                </div>
              </div>
            </div>

            {organism.infected && (
              <div className="px-2.5 py-1.5 rounded-[2px] bg-[#A6192E]/15 border border-[#A6192E]/50 text-[#E9E5DF] flex items-center gap-1.5">
                <ShieldAlert className="w-3.5 h-3.5 text-[#A6192E]" />
                Infected ({organism.infection_ticks} ticks)
              </div>
            )}

            <div className="flex items-center justify-between text-[11px] bg-[#09090B] px-2.5 py-1.5 rounded-[2px] border border-[#29292E]">
              <span className="text-[#9A9690]">Parents:</span>
              {organism.parent_ids.length === 0 ? (
                <span className="text-[#9A9690] font-mono">Founder</span>
              ) : (
                <div className="flex gap-1.5">
                  {organism.parent_ids.map((pid) => (
                    <button
                      key={pid}
                      type="button"
                      onClick={() => onSelectOrganism(pid)}
                      className="font-mono text-[#E9E5DF] hover:text-[#A6192E] hover:underline"
                    >
                      #{pid}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div>
              <div className="text-[11px] font-semibold text-[#E9E5DF] mb-1.5 flex items-center gap-1.5 uppercase tracking-wider">
                <Activity className="w-3.5 h-3.5 text-[#A6192E]" /> 3. Measured Heritable Genotype (17 Core Alleles)
              </div>
              <div className="grid grid-cols-2 gap-x-3 gap-y-1.5">
                {GENE_META.map((g) => {
                  const raw = Number(organism.genome[g.key] ?? 0);
                  const pct = Math.max(0, Math.min(100, ((raw - g.min) / (g.max - g.min)) * 100));
                  return (
                    <div key={g.key}>
                      <div className="flex justify-between text-[10px] text-[#9A9690]">
                        <span>{g.label}</span>
                        <span className="font-mono text-[#E9E5DF] tabular-nums">{raw.toFixed(2)}</span>
                      </div>
                      <div className="h-1 bg-[#29292E] rounded-[1px] overflow-hidden">
                        <div className="h-full bg-[#E9E5DF]/75" style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </>
        )}

        {subTab === "neural" && (
          <div className="space-y-2">
            <p className="text-[11px] text-[#9A9690]">
              Live activations from this organism&apos;s inherited NumPy brain ({organism.neural_inputs.length} sensory inputs &rarr;
              hidden layer &rarr; {organism.neural_outputs.length} motor outputs).
            </p>
            <NeuralVisualizer
              inputs={organism.neural_inputs}
              hidden={organism.neural_hidden}
              outputs={organism.neural_outputs}
              internalMemory={organism.internal_memory}
              brainMode={brainMode}
              complexity={organism.neural_complexity}
            />
          </div>
        )}

        {subTab === "compare" && (
          <div className="space-y-2">
            {!compareOrganism ? (
              <div className="p-3 bg-[#09090B] border border-[#29292E] rounded-[2px] text-[#9A9690] text-[11px]">
                Click the <strong className="text-[#E9E5DF]">Scale</strong> icon in the header to
                pin <span className="font-mono text-[#E9E5DF]">#{organism.id}</span> as Organism A,
                then select another organism on the canvas to compare side-by-side.
              </div>
            ) : (
              <div className="space-y-2">
                <div className="flex justify-between items-center text-[11px]">
                  <span className="font-mono text-[#B8A58B]">
                    A: #{compareOrganism.id} ({compareOrganism.role})
                  </span>
                  <span className="font-mono text-[#E9E5DF]">
                    B: #{organism.id} ({organism.role})
                  </span>
                </div>
                <table className="w-full text-[11px] font-mono tabular-nums">
                  <thead className="text-[#9A9690] border-b border-[#29292E]">
                    <tr>
                      <th className="py-1 text-left">Trait / Metric</th>
                      <th className="py-1 text-right">A</th>
                      <th className="py-1 text-right">B</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#29292E]/70">
                    <tr>
                      <td className="py-1 text-[#9A9690]">Generation</td>
                      <td className="py-1 text-right">G{compareOrganism.generation}</td>
                      <td className="py-1 text-right">G{organism.generation}</td>
                    </tr>
                    <tr>
                      <td className="py-1 text-[#9A9690]">Offspring</td>
                      <td className="py-1 text-right">{compareOrganism.offspring_count}</td>
                      <td className="py-1 text-right">{organism.offspring_count}</td>
                    </tr>
                    {GENE_META.map((g) => {
                      const va = Number(compareOrganism.genome[g.key] ?? 0);
                      const vb = Number(organism.genome[g.key] ?? 0);
                      return (
                        <tr key={g.key}>
                          <td className="py-1 text-[#9A9690]">{g.label}</td>
                          <td className="py-1 text-right">{va.toFixed(2)}</td>
                          <td className="py-1 text-right text-[#E9E5DF]">{vb.toFixed(2)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
