import type { OrganismDetails } from "../types/evoworld";

/** Fixed anatomical inputs. Animation state deliberately has a separate lifetime. */
export interface Form {
  version: 1;
  seed: number;
  shape: string;
  radius: number;
  elongation: number;
  jaw: number;
  fin: number;
  crest: number;
  ocular: number;
  shell: number;
  mantle: number;
  hue: number;
  armor: number;
}

export type Motion = { alive: boolean; speed: number; behavior: string; age: number; health: number };

export function describe(o: OrganismDetails): Form | null {
  const p = o.phenotype;
  if (!p || !p.body_shape || !o.genome || !("pattern_hue" in o.genome)) return null;
  const m = o.morphology?.enabled ? o.morphology.phenotype : null;
  const f: Form = {
    version: 1, seed: o.appearance?.cosmetic_seed ?? 0,
    shape: String(p.body_shape), radius: Number(p.body_radius), elongation: Number(p.elongation),
    jaw: Number(p.jaw_scale), fin: Number(p.fin_scale), crest: Number(p.sensory_crest_scale),
    ocular: m?.ocular_crest ?? 0, shell: m?.chitin_shell ?? 0, mantle: m?.thermal_mantle ?? 0,
    hue: Number(o.genome.pattern_hue), armor: Number(p.armor_reduction),
  };
  return Object.values(f).every(v => typeof v === "string" || Number.isFinite(v)) ? f : null;
}

export function motion(o: OrganismDetails): Motion {
  return {
    alive: o.alive, speed: Math.min(1, Math.hypot(o.vx, o.vy) / Math.max(0.01, Number(o.phenotype.max_speed))),
    behavior: o.behavior_state, age: o.age / Math.max(1, o.max_age), health: o.health / Math.max(1, o.max_health),
  };
}

export const dimensions = [
  ["radius", "Radius"], ["elongation", "Elongation"], ["jaw", "Jaw"], ["fin", "Fins"],
  ["crest", "Sensory crest"], ["ocular", "Ocular crest"], ["shell", "Chitin shell"], ["mantle", "Thermal mantle"],
] as const;
