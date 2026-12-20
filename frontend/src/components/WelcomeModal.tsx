import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, Compass, FlaskConical, X } from "lucide-react";

interface WelcomeModalProps {
  open: boolean;
  existingWorldActive: boolean;
  currentTick: number;
  onExploreEchoes: () => Promise<void>;
  onEnterLaboratory: () => void;
  onDismiss: () => void;
}

const CONCEPTS: { title: string; subtitle: string; detail: string }[] = [
  {
    title: "Echo Field",
    subtitle: "Environmental Memory",
    detail:
      "Mortality leaves persistent spatial traces that diffuse and gently bias future plant regeneration without creating free energy.",
  },
  {
    title: "Dying Star",
    subtitle: "Cosmic Selective Eras",
    detail:
      "Recurring Awakening, Eclipse, Collapse, and Rebirth regimes shift illumination, climate stress, and productivity across generations.",
  },
  {
    title: "Living Forms",
    subtitle: "Functional Morphology",
    detail:
      "Heritable Ocular Crests, Chitin Shells, and Thermal Mantles evolve under continuous survival-versus-maintenance trade-offs.",
  },
  {
    title: "First Language",
    subtitle: "Evolutionary Signaling",
    detail:
      "Optional local pulses let neural lineages evolve emission intensity and reception sensitivity with real bioenergetic costs and zero preset semantics.",
  },
  {
    title: "Lost Ages",
    subtitle: "Chronicle & Fossil Archive",
    detail:
      "A bounded deterministic ledger preserving extinct lineages, collapse events, and morphological traits of vanished clades.",
  },
  {
    title: "Alternative Histories",
    subtitle: "Replay & Branching",
    detail:
      "Inspect reconstructed past states and fork isolated branches from retained checkpoints using the same or a new RNG seed.",
  },
];

export function WelcomeModal({
  open,
  existingWorldActive,
  currentTick,
  onExploreEchoes,
  onEnterLaboratory,
  onDismiss,
}: WelcomeModalProps) {
  const [confirmOverwrite, setConfirmOverwrite] = useState(false);
  const [busy, setBusy] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const activeRef = useRef(existingWorldActive);

  useEffect(() => {
    activeRef.current = existingWorldActive;
  }, [existingWorldActive]);

  useEffect(() => {
    if (!open) {
      setConfirmOverwrite(false);
      setErrMsg(null);
      setBusy(false);
    }
  }, [open]);

  if (!open) return null;

  const triggerExplore = async (confirmed: boolean) => {
    if ((existingWorldActive || activeRef.current) && !confirmed) {
      setConfirmOverwrite(true);
      setErrMsg(null);
      return;
    }
    setBusy(true);
    setErrMsg(null);
    try {
      await onExploreEchoes();
      setConfirmOverwrite(false);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Failed loading Echoes preset");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      data-testid="welcome-modal"
      role="dialog"
      aria-modal="true"
      aria-labelledby="welcome-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-[2px] p-4 overflow-y-auto"
    >
      <div className="w-full max-w-3xl bg-[#09090B] border border-[#29292E] rounded-[2px] shadow-2xl p-5 sm:p-6 space-y-5 text-[#E9E5DF]">
        <div className="flex items-start justify-between gap-3 border-b border-[#29292E] pb-3.5">
          <div>
            <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#A6192E]">
              V4.0.0 · Echoes of Extinction
            </div>
            <h2
              id="welcome-modal-title"
              className="text-base sm:text-lg font-semibold tracking-[0.08em] uppercase text-[#E9E5DF] mt-0.5"
            >
              Observer Briefing &amp; Laboratory Entry
            </h2>
            <p className="text-xs text-[#9A9690] mt-1">
              Build a world. Let life write its history. Autonomous evolution driven by finite energy conservation, inheritance, and cosmic environmental pressure.
            </p>
          </div>
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss Welcome"
            className="p-1.5 rounded-[2px] bg-[#111114] border border-[#29292E] hover:border-[#E9E5DF]/50 text-[#9A9690] hover:text-[#E9E5DF]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Core Ecosystem & Research Subsystems */}
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2.5 text-xs">
          {CONCEPTS.map((c) => (
            <div key={c.title} className="bg-[#111114] border border-[#29292E] rounded-[2px] p-3 space-y-1">
              <div className="flex items-center justify-between gap-1">
                <span className="font-semibold text-[#E9E5DF]">{c.title}</span>
                <span className="text-[9px] font-mono uppercase text-[#9A9690]">{c.subtitle}</span>
              </div>
              <p className="text-[11px] leading-relaxed text-[#9A9690]">{c.detail}</p>
            </div>
          ))}
        </div>

        {confirmOverwrite && (
          <div
            data-testid="welcome-overwrite-confirm"
            className="p-3 rounded-[2px] bg-[#16080B] border border-[#A6192E] text-xs space-y-2"
          >
            <div className="flex items-center gap-2 text-[#E9E5DF] font-medium">
              <AlertTriangle className="w-4 h-4 text-[#A6192E] shrink-0" />
              <span>
                Active simulation state detected (Tick {currentTick}). Loading the First Language preset will replace the current ecosystem.
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => triggerExplore(true)}
                disabled={busy}
                className="px-3 py-1 rounded-[2px] bg-[#A6192E] hover:bg-[#C9243B] text-[#E9E5DF] font-semibold text-xs disabled:opacity-50"
              >
                {busy ? "Loading..." : "Confirm & Load Echoes"}
              </button>
              <button
                type="button"
                onClick={() => setConfirmOverwrite(false)}
                className="px-3 py-1 rounded-[2px] bg-[#09090B] border border-[#29292E] text-[#9A9690] hover:text-[#E9E5DF] text-xs"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {errMsg && (
          <div
            data-testid="welcome-error-banner"
            role="alert"
            className="p-2.5 rounded-[2px] bg-[#16080B] border border-[#A6192E] text-xs text-[#E9E5DF]"
          >
            {errMsg}
          </div>
        )}

        {/* Two Primary Entry Points */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
          <button
            type="button"
            data-testid="welcome-explore-echoes"
            onClick={() => triggerExplore(false)}
            disabled={busy}
            className="text-left p-3.5 rounded-[2px] bg-[#111114] hover:bg-[#16161B] border border-[#A6192E]/70 hover:border-[#A6192E] transition-colors space-y-1 disabled:opacity-50"
          >
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#E9E5DF]">
              <Compass className="w-4 h-4 text-[#A6192E]" />
              Explore Echoes
            </div>
            <p className="text-[11px] text-[#9A9690]">
              Explicitly load Preset 11 (Echo Field, Dying Star, Living Forms & First Language) and launch Observer mode.
            </p>
          </button>

          <button
            type="button"
            data-testid="welcome-research-lab"
            onClick={onEnterLaboratory}
            className="text-left p-3.5 rounded-[2px] bg-[#111114] hover:bg-[#16161B] border border-[#29292E] hover:border-[#E9E5DF]/60 transition-colors space-y-1"
          >
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#E9E5DF]">
              <FlaskConical className="w-4 h-4 text-[#E9E5DF]" />
              Research Laboratory
            </div>
            <p className="text-[11px] text-[#9A9690]">
              Open the full scientific workbench, analytics charts, ablation experiments, and persistence tools without resetting.
            </p>
          </button>
        </div>
      </div>
    </div>
  );
}
export default WelcomeModal;
