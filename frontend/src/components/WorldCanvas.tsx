import React, { useEffect, useRef, useState } from "react";
import { Maximize2, Minimize2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import type {
  HeatmapData,
  OrganismDetails,
  RenderOrganism,
  RenderSettings,
  SimulationFrame,
  TerrainSummary,
} from "../types/evoworld";

interface WorldCanvasProps {
  frame: SimulationFrame | null;
  terrain: TerrainSummary | null;
  heatmaps: HeatmapData | null;
  selectedOrgId: number | null;
  selectedDetails: OrganismDetails | null;
  onSelectOrganism: (id: number | null) => void;
  onCanvasClickWorld?: (wx: number, wy: number) => void;
  sandboxClickMode?: boolean;
  renderSettings: RenderSettings;
}

import {
  ERA_ATMOSPHERE_STYLES,
  OBSERVER_ROLE_COLORS,
  OBSERVER_TERRAIN_PALETTE,
  OBSERVER_TOKENS,
} from "../styles/observerTokens";

const TERRAIN_COLORS = OBSERVER_TERRAIN_PALETTE;
const ROLE_COLORS = OBSERVER_ROLE_COLORS;

export function drawProceduralOrganism(ctx: CanvasRenderingContext2D, o: RenderOrganism) {
  const morphOn = Boolean(o.morph_on);
  const oc = Math.max(0, Math.min(1, o.oc ?? 0));
  const ch = Math.max(0, Math.min(1, o.ch ?? 0));
  const th = Math.max(0, Math.min(1, o.th ?? 0));

  const roleColor = ROLE_COLORS[o.role] ?? OBSERVER_TOKENS.bone;
  const elg = o.elg ?? 1.15;
  const cr = o.cr ?? 0.4;
  const jaw = o.jaw ?? 0.3;
  const fin = o.fin ?? 0.4;
  const arm = o.arm ?? 0.05;
  const hue = o.hue ?? 160;
  const r = o.r;

  // 1. P1-C Thermal Mantle: restrained Bone/Ochre translucent outer thermal envelope
  if (morphOn && th > 0.02) {
    const pad = r * (0.28 + th * 0.52);
    const rxM = r * elg * 1.04 + pad;
    const ryM = r * 0.96 + pad;
    ctx.fillStyle = `rgba(233, 229, 223, ${(0.04 + th * 0.11).toFixed(3)})`;
    ctx.beginPath();
    ctx.ellipse(0, 0, rxM, ryM, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = `rgba(200, 168, 120, ${(0.28 + th * 0.44).toFixed(3)})`;
    ctx.lineWidth = 0.75 + th * 1.0;
    ctx.setLineDash([Math.max(2, r * 0.45), Math.max(1.5, r * 0.28)]);
    ctx.beginPath();
    ctx.ellipse(0, 0, rxM * 0.97, ryM * 0.97, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // 2. Armor contour / Chitin Shell: high-contrast Obsidian + Ash/Bone segmented carapace border
  if (morphOn && ch > 0.02) {
    const shellThick = 1.0 + ch * 2.5;
    ctx.strokeStyle = OBSERVER_TOKENS.obsidian;
    ctx.lineWidth = shellThick + 1.2;
    ctx.beginPath();
    ctx.ellipse(0, 0, r * elg * 1.02 + 0.8, r * 0.92 + 0.8, 0, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle =
      o.role === "carnivore"
        ? `rgba(233, 229, 223, ${(0.45 + ch * 0.42).toFixed(3)})`
        : `rgba(154, 150, 144, ${(0.52 + ch * 0.44).toFixed(3)})`;
    ctx.lineWidth = shellThick;
    ctx.beginPath();
    ctx.ellipse(0, 0, r * elg * 1.02 + 0.8, r * 0.92 + 0.8, 0, 0, Math.PI * 2);
    ctx.stroke();
  } else if (!morphOn && arm >= 0.12) {
    ctx.strokeStyle = "rgba(233, 229, 223, 0.28)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.ellipse(0, 0, r * elg + 1.4, r * 0.92 + 1.4, 0, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Movement propulsion fins proportional to movement_speed
  if (fin > 0.15) {
    const finLen = r * (0.45 + fin * 0.55);
    ctx.fillStyle = morphOn ? "rgba(41, 41, 46, 0.92)" : "rgba(154, 150, 144, 0.42)";
    ctx.beginPath();
    ctx.moveTo(-r * 0.2, -r * 0.65);
    ctx.lineTo(-r * 0.85, -r * 0.65 - finLen * 0.5);
    ctx.lineTo(-r * 0.65, -r * 0.3);
    ctx.closePath();
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(-r * 0.2, r * 0.65);
    ctx.lineTo(-r * 0.85, r * 0.65 + finLen * 0.5);
    ctx.lineTo(-r * 0.65, r * 0.3);
    ctx.closePath();
    ctx.fill();
  }

  // Main genetically controlled cosmic body silhouette + crisp Obsidian separation contour
  ctx.fillStyle = roleColor;
  ctx.strokeStyle = "rgba(9, 9, 11, 0.88)";
  ctx.lineWidth = 0.85;
  if (o.shp === "predator_dart" || o.role === "carnivore") {
    ctx.beginPath();
    ctx.moveTo(r * (1.18 * elg), 0);
    ctx.lineTo(-r * 0.75, -r * 0.82);
    ctx.lineTo(-r * 0.42, 0);
    ctx.lineTo(-r * 0.75, r * 0.82);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (o.shp === "hex_forager" || o.role === "omnivore") {
    ctx.beginPath();
    ctx.moveTo(r * (1.04 * elg), 0);
    ctx.lineTo(r * 0.35, -r * 0.85);
    ctx.lineTo(-r * 0.8, -r * 0.68);
    ctx.lineTo(-r * elg * 0.85, 0);
    ctx.lineTo(-r * 0.8, r * 0.68);
    ctx.lineTo(r * 0.35, r * 0.85);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else {
    ctx.beginPath();
    ctx.ellipse(0, 0, r * elg * 0.96, r * 0.88, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Directional anterior heading spine so locomotion orientation reads immediately at every zoom level
  ctx.strokeStyle = o.role === "carnivore" ? "rgba(233, 229, 223, 0.72)" : "rgba(9, 9, 11, 0.72)";
  ctx.lineWidth = Math.max(0.8, r * 0.11);
  ctx.beginPath();
  ctx.moveTo(-r * 0.42, 0);
  ctx.lineTo(r * elg * 0.84, 0);
  ctx.stroke();

  // Chitin dorsal plates
  if (morphOn && ch > 0.12) {
    const segCount = Math.max(1, Math.min(3, Math.round(1 + ch * 2)));
    ctx.strokeStyle =
      o.role === "carnivore"
        ? `rgba(233, 229, 223, ${(0.28 + ch * 0.42).toFixed(3)})`
        : `rgba(9, 9, 11, ${(0.45 + ch * 0.4).toFixed(3)})`;
    ctx.lineWidth = 0.8 + ch * 0.75;
    for (let sIdx = 0; sIdx < segCount; sIdx++) {
      const sx = r * elg * (0.28 - sIdx * 0.34);
      const sy = r * 0.62 * (1 - sIdx * 0.12);
      ctx.beginPath();
      ctx.arc(sx, 0, sy, -Math.PI * 0.44, Math.PI * 0.44);
      ctx.stroke();
    }
  }

  // Minimal Obsidian & clade core mark
  ctx.fillStyle = "rgba(9, 9, 11, 0.76)";
  ctx.beginPath();
  ctx.ellipse(-r * 0.15, 0, r * 0.4, r * 0.24, 0, 0, Math.PI * 2);
  ctx.fill();

  if (morphOn) {
    ctx.fillStyle =
      o.role === "carnivore"
        ? "rgba(233, 229, 223, 0.55)"
        : `hsla(${hue}, 38%, 72%, 0.52)`;
    ctx.beginPath();
    ctx.ellipse(-r * 0.12, 0, r * 0.22, r * 0.13, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Sensory filaments / Ocular Crest in clean Bone White & restrained mineral glow
  if (morphOn) {
    const crestSpan = r * (0.25 + cr * 0.4 + oc * 1.15);
    const crestSpread = r * (0.3 + oc * 0.55);
    ctx.strokeStyle = oc > 0.2 ? OBSERVER_TOKENS.bone : "rgba(233, 229, 223, 0.6)";
    ctx.lineWidth = 0.85 + oc * 1.05;
    ctx.beginPath();
    ctx.moveTo(r * 0.45, -r * 0.25);
    ctx.quadraticCurveTo(
      r * 0.6 + crestSpan * 0.5,
      -crestSpread,
      r * 0.5 + crestSpan,
      -crestSpread * 0.85
    );
    ctx.moveTo(r * 0.45, r * 0.25);
    ctx.quadraticCurveTo(
      r * 0.6 + crestSpan * 0.5,
      crestSpread,
      r * 0.5 + crestSpan,
      crestSpread * 0.85
    );
    if (oc >= 0.45) {
      ctx.moveTo(r * elg * 0.65, 0);
      ctx.lineTo(r * elg * 0.65 + crestSpan * 0.85, 0);
    }
    ctx.stroke();

    if (oc > 0.08) {
      const tipR = 0.85 + oc * 1.45;
      ctx.fillStyle = o.role === "carnivore" ? OBSERVER_TOKENS.crimsonBright : OBSERVER_TOKENS.bone;
      ctx.beginPath();
      ctx.arc(r * 0.5 + crestSpan, -crestSpread * 0.85, tipR, 0, Math.PI * 2);
      ctx.arc(r * 0.5 + crestSpan, crestSpread * 0.85, tipR, 0, Math.PI * 2);
      ctx.fill();
    }
  } else {
    const antLen = r * (0.35 + cr * 0.75);
    ctx.strokeStyle = "rgba(233, 229, 223, 0.65)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(r * 0.55, -r * 0.28);
    ctx.lineTo(r * 0.55 + antLen, -r * 0.45);
    ctx.moveTo(r * 0.55, r * 0.28);
    ctx.lineTo(r * 0.55 + antLen, r * 0.45);
    ctx.stroke();
  }

  // Feeding mandibles when aggressive / carnivorous
  if (jaw > 0.42) {
    const jLen = r * (0.25 + jaw * 0.45);
    ctx.strokeStyle = o.role === "carnivore" ? OBSERVER_TOKENS.bone : OBSERVER_TOKENS.crimsonBright;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(r * elg * 0.85, -r * 0.22);
    ctx.lineTo(r * elg * 0.85 + jLen, -r * 0.08);
    ctx.moveTo(r * elg * 0.85, r * 0.22);
    ctx.lineTo(r * elg * 0.85 + jLen, r * 0.08);
    ctx.stroke();
  }
}

export const WorldCanvas: React.FC<WorldCanvasProps> = ({
  frame,
  terrain,
  heatmaps,
  selectedOrgId,
  selectedDetails,
  onSelectOrganism,
  onCanvasClickWorld,
  sandboxClickMode = false,
  renderSettings,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const terrainCacheRef = useRef<HTMLCanvasElement | null>(null);

  const [camera, setCamera] = useState<{ x: number; y: number; scale: number }>({
    x: 0,
    y: 0,
    scale: 0.55,
  });
  const [isFullscreen, setIsFullscreen] = useState(false);
  const dragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    camX: number;
    camY: number;
    moved: boolean;
  }>({
    active: false,
    startX: 0,
    startY: 0,
    camX: 0,
    camY: 0,
    moved: false,
  });

  const fitToView = () => {
    const container = containerRef.current;
    if (!container || !frame) return;
    const rect = container.getBoundingClientRect();
    const sx = (rect.width - 24) / frame.world_width;
    const sy = (rect.height - 24) / frame.world_height;
    const scale = Math.max(0.15, Math.min(2.5, Math.min(sx, sy)));
    setCamera({
      scale,
      x: (rect.width - frame.world_width * scale) / 2,
      y: (rect.height - frame.world_height * scale) / 2,
    });
  };

  useEffect(() => {
    if (frame) {
      fitToView();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frame?.world_width, frame?.world_height]);

  // Keep canvas sized and fitted cleanly when container dimensions settle or resize
  useEffect(() => {
    const container = containerRef.current;
    if (!container || typeof ResizeObserver === "undefined") return;
    let fittedOnce = false;
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      if (entry.contentRect.width > 200 && entry.contentRect.height > 200 && !fittedOnce && frame) {
        fittedOnce = true;
        fitToView();
      }
    });
    ro.observe(container);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [Boolean(frame)]);

  // Smooth camera tracking when trackSelected is enabled
  useEffect(() => {
    if (!renderSettings.trackSelected || selectedOrgId === null || !frame || !containerRef.current) {
      return;
    }
    const target = frame.organisms.find((o) => o.id === selectedOrgId);
    if (!target) return;
    const rect = containerRef.current.getBoundingClientRect();
    setCamera((prev) => ({
      ...prev,
      x: rect.width / 2 - target.x * prev.scale,
      y: rect.height / 2 - target.y * prev.scale,
    }));
  }, [frame, selectedOrgId, renderSettings.trackSelected]);

  // Cache offscreen terrain bitmap
  useEffect(() => {
    if (!terrain || !frame) return;
    const off = document.createElement("canvas");
    off.width = Math.ceil(frame.world_width);
    off.height = Math.ceil(frame.world_height);
    const ctx = off.getContext("2d");
    if (!ctx) return;

    const ts = terrain.tile_size;
    for (let r = 0; r < terrain.rows; r++) {
      for (let c = 0; c < terrain.cols; c++) {
        const t = terrain.terrain[r][c];
        ctx.fillStyle = TERRAIN_COLORS[t] ?? TERRAIN_COLORS[0];
        ctx.fillRect(c * ts, r * ts, ts + 0.5, ts + 0.5);
        if (t === 1) {
          ctx.strokeStyle = "rgba(233, 229, 223, 0.045)";
          ctx.lineWidth = 0.75;
          ctx.strokeRect(c * ts + 0.5, r * ts + 0.5, ts - 1, ts - 1);
        } else if (t === 2) {
          ctx.fillStyle = "rgba(41, 41, 46, 0.30)";
          ctx.fillRect(c * ts, r * ts, ts, ts);
          ctx.strokeStyle = "rgba(154, 150, 144, 0.16)";
          ctx.lineWidth = 0.9;
          ctx.strokeRect(c * ts + 1, r * ts + 1, ts - 2, ts - 2);
        } else if (t === 3) {
          ctx.strokeStyle = "rgba(154, 150, 144, 0.12)";
          ctx.lineWidth = 0.75;
          ctx.strokeRect(c * ts + 1, r * ts + 1, ts - 2, ts - 2);
        } else if (t === 4) {
          ctx.strokeStyle = "rgba(166, 25, 46, 0.48)";
          ctx.lineWidth = 1;
          ctx.strokeRect(c * ts + 2, r * ts + 2, ts - 4, ts - 4);
        }
      }
    }
    terrainCacheRef.current = off;
  }, [terrain, frame?.world_width, frame?.world_height]);

  // Main Canvas render pass
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container || !frame) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = container.getBoundingClientRect();
    const cw = Math.max(100, Math.floor(rect.width));
    const ch = Math.max(100, Math.floor(rect.height));

    if (canvas.width !== Math.floor(cw * dpr) || canvas.height !== Math.floor(ch * dpr)) {
      canvas.width = Math.floor(cw * dpr);
      canvas.height = Math.floor(ch * dpr);
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = OBSERVER_TOKENS.void;
    ctx.fillRect(0, 0, cw, ch);

    ctx.translate(camera.x, camera.y);
    ctx.scale(camera.scale, camera.scale);

    if (terrainCacheRef.current) {
      ctx.drawImage(terrainCacheRef.current, 0, 0);
    } else {
      ctx.fillStyle = OBSERVER_TOKENS.obsidian;
      ctx.fillRect(0, 0, frame.world_width, frame.world_height);
    }

    // Observer Era-dependent environmental atmosphere (subtle Bone illumination / Obsidian dark / Blood Red crisis)
    const stellar = frame.environment.stellar_summary;
    if ((renderSettings.showAtmosphere ?? true) && stellar?.enabled) {
      const irr = Math.max(0.1, Math.min(2.0, stellar.stellar_irradiance));
      const spec = ERA_ATMOSPHERE_STYLES[stellar.current_era];
      if (spec) {
        ctx.fillStyle = spec.fillRgba(irr, stellar.era_progress);
        ctx.fillRect(0, 0, frame.world_width, frame.world_height);
        if (spec.isCrisis && !renderSettings.reducedMotion) {
          ctx.strokeStyle = "rgba(166, 25, 46, 0.55)";
          ctx.lineWidth = 8 / camera.scale;
          ctx.strokeRect(0, 0, frame.world_width, frame.world_height);
        }
      }
    }

    // Optional spatial heatmap overlay
    if (renderSettings.heatmapMode !== "off" && heatmaps) {
      const ts = heatmaps.tile_size;
      const grid = heatmaps[renderSettings.heatmapMode];
      if (grid) {
        let maxV = 1;
        let minV = 0;
        if (renderSettings.heatmapMode === "temperature") {
          minV = -5;
          maxV = 45;
        } else {
          for (const row of grid) {
            for (const v of row) {
              if (v > maxV) maxV = v;
            }
          }
        }
        for (let r = 0; r < heatmaps.rows; r++) {
          for (let c = 0; c < heatmaps.cols; c++) {
            const val = grid[r][c];
            const norm = Math.max(0, Math.min(1, (val - minV) / Math.max(1e-5, maxV - minV)));
            if (norm <= 0.02 && renderSettings.heatmapMode !== "temperature") continue;
            if (renderSettings.heatmapMode === "food") {
              ctx.fillStyle = `rgba(16, 185, 129, ${(norm * 0.42).toFixed(3)})`;
            } else if (renderSettings.heatmapMode === "density") {
              ctx.fillStyle = `rgba(56, 189, 248, ${(norm * 0.48).toFixed(3)})`;
            } else if (renderSettings.heatmapMode === "deaths") {
              ctx.fillStyle = `rgba(108, 48, 61, ${(norm * 0.62).toFixed(3)})`;
            } else if (renderSettings.heatmapMode === "echo") {
              ctx.fillStyle = `rgba(204, 156, 97, ${(norm * 0.65).toFixed(3)})`;
            } else {
              ctx.fillStyle = `rgba(249, 115, 22, ${(norm * 0.42).toFixed(3)})`;
            }
            ctx.fillRect(c * ts, r * ts, ts, ts);
          }
        }
      }
    }

    if (renderSettings.showTerrainGrid) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.06)";
      ctx.lineWidth = 1 / camera.scale;
      const step = 120;
      ctx.beginPath();
      for (let x = 0; x <= frame.world_width; x += step) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, frame.world_height);
      }
      for (let y = 0; y <= frame.world_height; y += step) {
        ctx.moveTo(0, y);
        ctx.lineTo(frame.world_width, y);
      }
      ctx.stroke();
    }

    ctx.strokeStyle = OBSERVER_TOKENS.ash;
    ctx.lineWidth = 1.5 / camera.scale;
    ctx.strokeRect(0, 0, frame.world_width, frame.world_height);

    if (renderSettings.showDayNightTint) {
      const darkness = Math.max(0, 1 - frame.environment.daylight) * 0.26;
      if (darkness > 0.01) {
        ctx.fillStyle = `rgba(5, 5, 7, ${darkness.toFixed(3)})`;
        ctx.fillRect(0, 0, frame.world_width, frame.world_height);
      }
    }

    // Foods
    for (let i = 0; i < frame.foods.length; i++) {
      const f = frame.foods[i];
      if (f.k === 0) {
        ctx.fillStyle = "rgba(233, 229, 223, 0.58)";
        ctx.beginPath();
        ctx.arc(f.x, f.y, 2.3, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = OBSERVER_TOKENS.crimsonBright;
        ctx.fillRect(f.x - 2.4, f.y - 2.4, 4.8, 4.8);
      }
    }

    // Optional movement trails (Observer Bone / Ochre / Crimson palette)
    if (renderSettings.showTrails) {
      for (let i = 0; i < frame.organisms.length; i++) {
        const o = frame.organisms[i];
        if (!o.trl || o.trl.length < 2) continue;
        const isSel = o.id === selectedOrgId;
        ctx.strokeStyle = isSel
          ? "rgba(233, 229, 223, 0.82)"
          : o.role === "carnivore"
          ? "rgba(166, 25, 46, 0.36)"
          : o.role === "omnivore"
          ? "rgba(184, 165, 139, 0.26)"
          : "rgba(233, 229, 223, 0.20)";
        ctx.lineWidth = isSel ? 2.0 / camera.scale : 1.1 / camera.scale;
        ctx.beginPath();
        ctx.moveTo(o.trl[0][0], o.trl[0][1]);
        for (let k = 1; k < o.trl.length; k++) {
          ctx.lineTo(o.trl[k][0], o.trl[k][1]);
        }
        ctx.stroke();
      }
    }

    // Remembered food marker for selected organism
    if (selectedDetails?.memory_food) {
      const mf = selectedDetails.memory_food;
      ctx.strokeStyle = "rgba(233, 229, 223, 0.62)";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.25 / camera.scale;
      ctx.beginPath();
      ctx.arc(mf.x, mf.y, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Optional bounded communication pulse rings (Observer Bone White / Ochre; distinct from Echo Field)
    const commSummary = frame.environment.communication_summary;
    if ((renderSettings.showCommunication ?? true) && commSummary?.enabled && commSummary.signals?.length) {
      for (let i = 0; i < commSummary.signals.length; i++) {
        const sig = commSummary.signals[i];
        const ageFrac = Math.max(0, Math.min(1, sig.age_frac));
        const ringR = renderSettings.reducedMotion
          ? Math.max(6, sig.r * 0.45)
          : Math.max(6, sig.r * (0.22 + 0.78 * ageFrac));
        const alpha = Math.max(0.08, Math.min(0.60, sig.i * (1 - 0.52 * ageFrac) * 0.58));
        const isSelSig = selectedOrgId !== null && sig.eid === selectedOrgId;
        ctx.strokeStyle = isSelSig
          ? `rgba(184, 140, 84, ${Math.min(0.84, alpha + 0.22).toFixed(3)})`
          : `rgba(233, 229, 223, ${alpha.toFixed(3)})`;
        ctx.lineWidth = (isSelSig ? 1.7 : 1.05) / camera.scale;
        ctx.beginPath();
        ctx.arc(sig.x, sig.y, ringR, 0, Math.PI * 2);
        ctx.stroke();
        // Faint maximum-radius boundary hairline so bounded local pulse horizon is readable
        if (isSelSig) {
          ctx.strokeStyle = "rgba(184, 140, 84, 0.22)";
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.arc(sig.x, sig.y, sig.r, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
    }

    // Organisms
    for (let i = 0; i < frame.organisms.length; i++) {
      const o = frame.organisms[i];
      const isSelected = o.id === selectedOrgId;
      const angle = Math.atan2(o.vy, o.vx);

      if (renderSettings.showVisionRadius || isSelected) {
        ctx.strokeStyle = isSelected
          ? "rgba(233, 229, 223, 0.62)"
          : "rgba(154, 150, 144, 0.11)";
        ctx.lineWidth = isSelected ? 1.4 / camera.scale : 1 / camera.scale;
        ctx.beginPath();
        ctx.arc(o.x, o.y, o.vr, 0, Math.PI * 2);
        ctx.stroke();

        if (isSelected) {
          ctx.fillStyle = "rgba(233, 229, 223, 0.05)";
          ctx.beginPath();
          ctx.moveTo(o.x, o.y);
          ctx.arc(o.x, o.y, o.vr, angle - 0.55, angle + 0.55);
          ctx.closePath();
          ctx.fill();
        }
      }

      // Real-time action state halo (Observer palette)
      if (o.st === "hunt") {
        ctx.strokeStyle = "rgba(201, 36, 59, 0.72)";
        ctx.lineWidth = 1.35;
        ctx.beginPath();
        ctx.arc(o.x, o.y, o.r + 2.8, 0, Math.PI * 2);
        ctx.stroke();
      } else if (o.st === "escape") {
        ctx.strokeStyle = "rgba(233, 229, 223, 0.52)";
        ctx.setLineDash([2.5, 2.5]);
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(o.x, o.y, o.r + 2.8, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      } else if (o.st === "reproduce") {
        ctx.strokeStyle = "rgba(216, 195, 165, 0.75)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(o.x, o.y, o.r + 3.4, 0, Math.PI * 2);
        ctx.stroke();
      }

      if (o.inf) {
        ctx.strokeStyle = OBSERVER_TOKENS.crimsonBright;
        ctx.setLineDash([3, 2]);
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(o.x, o.y, o.r + 4.4, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      if (renderSettings.heatmapMode === "echo" || frame.environment.echo_summary?.enabled) {
        ctx.strokeStyle = OBSERVER_TOKENS.obsidian;
        ctx.lineWidth = Math.max(1.3, 1.8 / camera.scale);
        ctx.beginPath();
        ctx.arc(o.x, o.y, o.r + 1.0, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.save();
      ctx.translate(o.x, o.y);
      ctx.rotate(angle);
      drawProceduralOrganism(ctx, o);
      ctx.restore();

      if (renderSettings.showEnergyBars) {
        const bw = o.r * 2.2;
        const pct = Math.max(0, Math.min(1, o.e / Math.max(1, o.me)));
        ctx.fillStyle = "rgba(9, 9, 11, 0.88)";
        ctx.fillRect(o.x - bw / 2, o.y - o.r - 6, bw, 2.5);
        ctx.fillStyle = pct > 0.32 ? OBSERVER_TOKENS.bone : OBSERVER_TOKENS.crimsonBright;
        ctx.fillRect(o.x - bw / 2, o.y - o.r - 6, bw * pct, 2.5);
      }

      if (isSelected) {
        if (o.comm_on && (o.rc ?? 0) > 0.02) {
          const rx = o.rx ?? 0;
          const ry = o.ry ?? 0;
          const mag = Math.hypot(rx, ry);
          if (mag > 0.02) {
            const scaleVec = 22 + Math.min(18, (o.rc ?? 0) * 18);
            ctx.strokeStyle = "rgba(233, 229, 223, 0.65)";
            ctx.setLineDash([3, 2]);
            ctx.lineWidth = 1.2 / camera.scale;
            ctx.beginPath();
            ctx.moveTo(o.x, o.y);
            ctx.lineTo(o.x + (rx / mag) * scaleVec, o.y + (ry / mag) * scaleVec);
            ctx.stroke();
            ctx.setLineDash([]);
          }
        }
        // Precision Observer tracking reticle (Bone White ring + Blood Red cardinal ticks)
        const retR = o.r + 6.5;
        ctx.strokeStyle = OBSERVER_TOKENS.bone;
        ctx.lineWidth = 1.7 / camera.scale;
        ctx.beginPath();
        ctx.arc(o.x, o.y, retR, 0, Math.PI * 2);
        ctx.stroke();

        const tickLen = Math.max(3.5 / camera.scale, 2.5);
        ctx.strokeStyle = OBSERVER_TOKENS.crimson;
        ctx.lineWidth = 1.7 / camera.scale;
        ctx.beginPath();
        ctx.moveTo(o.x - retR - tickLen, o.y);
        ctx.lineTo(o.x - retR + tickLen * 0.4, o.y);
        ctx.moveTo(o.x + retR - tickLen * 0.4, o.y);
        ctx.lineTo(o.x + retR + tickLen, o.y);
        ctx.moveTo(o.x, o.y - retR - tickLen);
        ctx.lineTo(o.x, o.y - retR + tickLen * 0.4);
        ctx.moveTo(o.x, o.y + retR - tickLen * 0.4);
        ctx.lineTo(o.x, o.y + retR + tickLen);
        ctx.stroke();
      }
    }

    ctx.restore();
  }, [frame, heatmaps, camera, selectedOrgId, selectedDetails, renderSettings]);

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    setCamera((prev) => {
      const nextScale = Math.max(0.15, Math.min(4.5, prev.scale * factor));
      const ratio = nextScale / prev.scale;
      return {
        scale: nextScale,
        x: mx - (mx - prev.x) * ratio,
        y: my - (my - prev.y) * ratio,
      };
    });
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    dragRef.current = {
      active: true,
      startX: e.clientX,
      startY: e.clientY,
      camX: camera.x,
      camY: camera.y,
      moved: false,
    };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.active) return;
    const dx = e.clientX - dragRef.current.startX;
    const dy = e.clientY - dragRef.current.startY;
    if (Math.hypot(dx, dy) > 4) {
      dragRef.current.moved = true;
    }
    setCamera((prev) => ({
      ...prev,
      x: dragRef.current.camX + dx,
      y: dragRef.current.camY + dy,
    }));
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    if (wasMoved || !frame || !canvasRef.current) return;

    const rect = canvasRef.current.getBoundingClientRect();
    const wx = (e.clientX - rect.left - camera.x) / camera.scale;
    const wy = (e.clientY - rect.top - camera.y) / camera.scale;

    if (sandboxClickMode && onCanvasClickWorld) {
      onCanvasClickWorld(wx, wy);
      return;
    }

    let bestId: number | null = null;
    let bestDist = Infinity;
    for (const o of frame.organisms) {
      const d = Math.hypot(o.x - wx, o.y - wy);
      if (d <= Math.max(12 / camera.scale, o.r + 6) && d < bestDist) {
        bestDist = d;
        bestId = o.id;
      }
    }
    onSelectOrganism(bestId);
  };

  const toggleFullscreen = async () => {
    if (!containerRef.current) return;
    if (!document.fullscreenElement) {
      await containerRef.current.requestFullscreen?.();
      setIsFullscreen(true);
    } else {
      await document.exitFullscreen?.();
      setIsFullscreen(false);
    }
  };

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full min-h-[520px] rounded-[2px] overflow-hidden border border-[#29292E] bg-[#050507]"
    >
      <canvas
        ref={canvasRef}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          dragRef.current.active = false;
        }}
        aria-label="EvoWorld 2D Ecosystem Simulation Canvas"
        className={`w-full h-full block ${sandboxClickMode ? "cursor-cell" : "cursor-crosshair"}`}
      />

      {/* Minimal Observer Legend */}
      <div className="absolute top-3 left-3 flex flex-wrap items-center gap-3 px-3 py-1.5 rounded-[2px] bg-[#09090B]/92 border border-[#29292E] text-[11px] text-[#E9E5DF] backdrop-blur-sm pointer-events-none">
        <span className="flex items-center gap-1.5">
          <span className="w-2 h-2 rounded-full bg-[#E9E5DF] inline-block" /> Herbivore
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-2 h-2 rotate-45 bg-[#B8A58B] inline-block" /> Omnivore
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-2 h-2 bg-[#A6192E] inline-block" /> Carnivore
        </span>
        <span className="flex items-center gap-1.5 text-[#9A9690]">
          <span className="w-1.5 h-1.5 rounded-full bg-[#E9E5DF]/70 inline-block" /> Plant
        </span>
        <span className="flex items-center gap-1.5 text-[#9A9690]">
          <span className="w-1.5 h-1.5 bg-[#C9243B] inline-block" /> Carrion
        </span>
        {(renderSettings.heatmapMode === "echo" || frame?.environment?.echo_summary?.enabled) && (
          <span
            className="flex items-center gap-1.5 pl-2 border-l border-[#29292E] tabular-nums text-[#E9E5DF]"
            title="P1-A Echo Field trace intensity"
          >
            <span
              className="w-2 h-2 inline-block"
              style={{ backgroundColor: "#B88C54" }}
            />
            <span>
              Echo ({frame?.environment?.echo_summary?.enabled ? "Active" : "Off"}):{" "}
              {(frame?.environment?.echo_summary?.mean_intensity ?? 0).toFixed(2)} avg /{" "}
              {(frame?.environment?.echo_summary?.max_intensity ?? 0).toFixed(2)} peak
            </span>
          </span>
        )}
      </div>

      {sandboxClickMode && (
        <div className="absolute top-12 left-3 px-2.5 py-1 rounded-[2px] bg-[#A6192E]/25 border border-[#A6192E] text-[11px] text-[#E9E5DF] pointer-events-none">
          Sandbox Click-Spawn Active — Click terrain to spawn
        </div>
      )}

      {/* Camera toolbar */}
      <div className="absolute bottom-3 right-3 flex items-center gap-1 bg-[#09090B]/92 border border-[#29292E] rounded-[2px] p-1 backdrop-blur-sm">
        <button
          type="button"
          onClick={() => setCamera((c) => ({ ...c, scale: Math.min(4.5, c.scale * 1.2) }))}
          title="Zoom In"
          aria-label="Zoom In"
          className="p-1.5 text-[#9A9690] hover:text-[#E9E5DF] hover:bg-[#29292E]/60 rounded-[2px]"
        >
          <ZoomIn className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={() => setCamera((c) => ({ ...c, scale: Math.max(0.15, c.scale * 0.83) }))}
          title="Zoom Out"
          aria-label="Zoom Out"
          className="p-1.5 text-[#9A9690] hover:text-[#E9E5DF] hover:bg-[#29292E]/60 rounded-[2px]"
        >
          <ZoomOut className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={fitToView}
          title="Fit World (F)"
          aria-label="Fit World"
          className="p-1.5 text-[#9A9690] hover:text-[#E9E5DF] hover:bg-[#29292E]/60 rounded-[2px]"
        >
          <RotateCcw className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={toggleFullscreen}
          title="Fullscreen"
          aria-label="Toggle Fullscreen"
          className="p-1.5 text-[#9A9690] hover:text-[#E9E5DF] hover:bg-[#29292E]/60 rounded-[2px]"
        >
          {isFullscreen ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
        </button>
      </div>
    </div>
  );
};
