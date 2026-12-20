/**
 * Centralized Observer Visual Identity tokens for EvoWorld: Echoes of Extinction (P1-D.0).
 * Palette: Obsidian Black (#09090B), Bone White (#E9E5DF), Blood Red (#A6192E), Ash Gray (#29292E).
 */

export const OBSERVER_TOKENS = {
  obsidian: "#09090B",
  void: "#050507",
  surface: "#111114",
  surfaceElevated: "#16161B",
  bone: "#E9E5DF",
  boneMuted: "#9A9690",
  crimson: "#A6192E",
  crimsonBright: "#C9243B",
  ash: "#29292E",
  ashHover: "#3A3A42",
  echoOchre: "#B88C54",
} as const;

export const OBSERVER_CHART_CHROME = {
  gridStroke: "#29292E",
  axisStroke: "#9A9690",
  tooltipStyle: {
    backgroundColor: "#111114",
    borderColor: "#29292E",
    color: "#E9E5DF",
    borderRadius: "2px",
    fontSize: 11,
  },
  legendStyle: {
    fontSize: 11,
    color: "#9A9690",
  },
} as const;

export const OBSERVER_TERRAIN_PALETTE: Record<number, string> = {
  0: "#09090B", // plain (Obsidian Void)
  1: "#121716", // fertile (subtle organic mineral slate)
  2: "#0E141B", // water (deep obsidian basin)
  3: "#13110F", // arid basin
  4: "#1E0A0F", // hazard (subtle dark crimson trace)
};

export const OBSERVER_ROLE_COLORS: Record<string, string> = {
  herbivore: "#E9E5DF", // Bone White
  omnivore: "#B8A58B", // Mineral Warm Bone
  carnivore: "#A6192E", // Blood Red
};

export interface EraAtmosphereSpec {
  fillRgba: (irradiance: number, progress: number) => string;
  badgeText: string;
  accentHex: string;
  isCrisis?: boolean;
}

export const ERA_ATMOSPHERE_STYLES: Record<string, EraAtmosphereSpec> = {
  awakening: {
    fillRgba: (irr) => {
      const a = Math.min(0.085, Math.max(0.02, (irr - 0.8) * 0.1));
      return `rgba(233, 229, 223, ${a.toFixed(3)})`; // subtle Bone White illumination
    },
    badgeText: "STABLE ILLUMINATION",
    accentHex: OBSERVER_TOKENS.bone,
  },
  eclipse: {
    fillRgba: (irr) => {
      const a = Math.min(0.42, Math.max(0.16, (1.1 - irr) * 0.45));
      return `rgba(5, 5, 7, ${a.toFixed(3)})`; // deep Obsidian darkness
    },
    badgeText: "DARK ECLIPSE",
    accentHex: OBSERVER_TOKENS.boneMuted,
  },
  collapse: {
    fillRgba: (irr) => {
      const a = Math.min(0.24, Math.max(0.09, (1.0 - irr) * 0.28));
      return `rgba(166, 25, 46, ${a.toFixed(3)})`; // restrained Blood Red stellar crisis
    },
    badgeText: "STELLAR CRISIS",
    accentHex: OBSERVER_TOKENS.crimson,
    isCrisis: true,
  },
  rebirth: {
    fillRgba: (_irr, progress) => {
      const a = Math.min(0.065, Math.max(0.015, progress * 0.065));
      return `rgba(233, 229, 223, ${a.toFixed(3)})`; // quiet Bone illumination return
    },
    badgeText: "REBIRTH RECOVERY",
    accentHex: OBSERVER_TOKENS.bone,
  },
};
