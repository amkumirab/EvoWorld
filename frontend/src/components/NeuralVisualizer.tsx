import React from "react";

interface NeuralVisualizerProps {
  inputs: number[];
  hidden: number[];
  outputs: number[];
  internalMemory?: number[];
  brainMode?: "rule_based" | "neural" | string;
  complexity?: {
    total_params: number;
    active_connections: number;
    connection_density: number;
    mean_abs_weight: number;
    recurrent: boolean;
    memory_size: number;
  } | null;
}

const INPUT_NAMES = [
  "Energy",
  "Health",
  "Age",
  "Food dX",
  "Food dY",
  "Food Prox",
  "Threat dX",
  "Threat dY",
  "Threat Prox",
  "Prey dX",
  "Prey dY",
  "Prey Prox",
  "Mate dX",
  "Mate dY",
  "Hazard",
  "Thermal",
  "Diet Bias",
  "Prev Move",
  "Haz dX",
  "Haz dY",
  "Mem dX",
  "Mem dY",
  "Crowding",
  "Repro OK",
];

const OUTPUT_NAMES = ["Move X", "Move Y", "Speed", "Attack", "Rest", "Repro", "Sig Emit"];

function getInputLabel(idx: number, totalInputs: number): string {
  if (totalInputs === 21 && idx >= 18) {
    return ["Sig Int", "Sig dX", "Sig dY"][idx - 18] ?? `I${idx}`;
  }
  if (totalInputs === 27 && idx >= 24) {
    return ["Sig Int", "Sig dX", "Sig dY"][idx - 24] ?? `I${idx}`;
  }
  return INPUT_NAMES[idx] ?? `I${idx}`;
}

const safeNum = (v: unknown): number => {
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
};

function actColor(raw: number): string {
  const val = safeNum(raw);
  if (val > 0.05) {
    const a = Math.min(1, 0.25 + Math.abs(val) * 0.75);
    return `rgba(233, 229, 223, ${a.toFixed(2)})`;
  }
  if (val < -0.05) {
    const a = Math.min(1, 0.28 + Math.abs(val) * 0.72);
    return `rgba(166, 25, 46, ${a.toFixed(2)})`;
  }
  return "rgba(154, 150, 144, 0.35)";
}

export const NeuralVisualizer: React.FC<NeuralVisualizerProps> = ({
  inputs,
  hidden,
  outputs,
  internalMemory = [],
  brainMode,
  complexity = null,
}) => {
  if (brainMode === "rule_based" && inputs.length === 0) {
    return (
      <div className="text-[11px] text-[#9A9690] p-3 bg-[#09090B] rounded-[2px] border border-[#29292E]">
        Rule-based behavioral controller active — evolved neural network parameters are disabled for this organism.
      </div>
    );
  }
  if (inputs.length === 0 || outputs.length === 0) {
    return (
      <div className="text-[11px] text-[#9A9690] p-3 bg-[#09090B] rounded-[2px] border border-[#29292E]">
        Advance the simulation at least 1 tick in neural mode to record live sensory activations.
      </div>
    );
  }

  const hCount = Math.max(1, hidden.length);
  const svgH = Math.max(260, Math.max(inputs.length, hCount, outputs.length) * 14 + 28);
  const inX = 78;
  const hidX = 166;
  const outX = 248;

  const layerY = (i: number, count: number, pad: number) =>
    count <= 1 ? svgH / 2 : pad + (i * (svgH - pad * 2)) / (count - 1);
  const inY = (i: number) => layerY(i, inputs.length, 16);
  const hidY = (i: number) => layerY(i, hCount, 24);
  const outY = (i: number) => layerY(i, outputs.length, 36);

  return (
    <div className="bg-[#050507] border border-[#29292E] rounded-[2px] p-2 space-y-1.5">
      {complexity && (
        <div className="flex flex-wrap gap-1.5 text-[10px] font-mono tabular-nums px-1">
          <span className="px-1.5 py-0.5 rounded-[2px] bg-[#16161B] border border-[#29292E] text-[#E9E5DF]">
            {complexity.recurrent ? "Recurrent RNN" : "Feedforward MLP"}
          </span>
          <span className="px-1.5 py-0.5 rounded-[2px] bg-[#16161B] border border-[#29292E] text-[#B8A58B]">
            Active {complexity.active_connections}/{complexity.total_params} (
            {(safeNum(complexity.connection_density) * 100).toFixed(0)}%)
          </span>
          {internalMemory.length > 0 && (
            <span className="px-1.5 py-0.5 rounded-[2px] bg-[#16161B] border border-[#29292E] text-[#9A9690]">
              Mem [{internalMemory.map((m) => safeNum(m).toFixed(2)).join(", ")}]
            </span>
          )}
        </div>
      )}
      <div className="flex justify-between text-[10px] text-[#9A9690] mb-1 px-1">
        <span>Inputs ({inputs.length})</span>
        <span>Hidden ({hidden.length})</span>
        <span>Outputs ({outputs.length})</span>
      </div>
      <svg viewBox={`0 0 360 ${svgH}`} className="w-full h-auto" role="img" aria-label="Organism neural network activation diagram">
        {/* Synaptic links weighted subtly by product of connected activations */}
        {inputs.map((rawIv, ii) => {
          const iv = safeNum(rawIv);
          return hidden.map((rawHv, hi) => {
            const hv = safeNum(rawHv);
            const strength = Math.abs(iv * hv);
            if (strength < 0.08) return null;
            return (
              <line
                key={`ih-${ii}-${hi}`}
                x1={inX}
                y1={inY(ii)}
                x2={hidX}
                y2={hidY(hi)}
                stroke={iv * hv >= 0 ? "#E9E5DF" : "#A6192E"}
                strokeOpacity={Math.min(0.5, strength * 0.6)}
                strokeWidth={0.9}
              />
            );
          });
        })}
        {hidden.map((rawHv, hi) => {
          const hv = safeNum(rawHv);
          return outputs.map((rawOv, oi) => {
            const ov = safeNum(rawOv);
            const strength = Math.abs(hv * ov);
            if (strength < 0.08) return null;
            return (
              <line
                key={`ho-${hi}-${oi}`}
                x1={hidX}
                y1={hidY(hi)}
                x2={outX}
                y2={outY(oi)}
                stroke={hv * ov >= 0 ? "#E9E5DF" : "#A6192E"}
                strokeOpacity={Math.min(0.65, strength * 0.7)}
                strokeWidth={1.1}
              />
            );
          });
        })}

        {/* Elman recurrent hidden self-feedback visual loop */}
        {complexity?.recurrent && hidden.length > 0 && (
          <path
            d={`M ${hidX - 10} ${hidY(0) - 6} C ${hidX - 24} ${hidY(0) - 22}, ${hidX + 24} ${hidY(0) - 22}, ${hidX + 10} ${hidY(0) - 6}`}
            fill="none"
            stroke="#B88C54"
            strokeWidth={1.1}
            strokeDasharray="2 2"
            opacity={0.75}
          >
            <title>Elman hidden recurrence feedback loop</title>
          </path>
        )}

        {/* Input Nodes */}
        {inputs.map((rawV, i) => {
          const v = safeNum(rawV);
          return (
            <g key={`in-${i}`}>
              <text x={inX - 9} y={inY(i) + 3} textAnchor="end" fontSize="8" fill="#9A9690" fontFamily="monospace">
                {getInputLabel(i, inputs.length)}
              </text>
              <circle cx={inX} cy={inY(i)} r={4.2} fill={actColor(v)} stroke="#29292E" strokeWidth={0.8}>
                <title>{`${getInputLabel(i, inputs.length)}: ${v.toFixed(3)}`}</title>
              </circle>
            </g>
          );
        })}

        {/* Hidden Nodes */}
        {hidden.map((rawV, i) => {
          const v = safeNum(rawV);
          return (
            <circle
              key={`hid-${i}`}
              cx={hidX}
              cy={hidY(i)}
              r={5}
              fill={actColor(v)}
              stroke="#29292E"
              strokeWidth={0.9}
            >
              <title>{`H${i}: ${v.toFixed(3)}`}</title>
            </circle>
          );
        })}

        {/* Output Nodes */}
        {outputs.map((rawV, i) => {
          const v = safeNum(rawV);
          return (
            <g key={`out-${i}`}>
              <circle cx={outX} cy={outY(i)} r={5.5} fill={actColor(v)} stroke="#E9E5DF" strokeWidth={0.9}>
                <title>{`${OUTPUT_NAMES[i] ?? `O${i}`}: ${v.toFixed(3)}`}</title>
              </circle>
              <text x={outX + 10} y={outY(i) + 3} textAnchor="start" fontSize="8.5" fill="#E9E5DF" fontFamily="monospace">
                {OUTPUT_NAMES[i] ?? `O${i}`} ({v.toFixed(2)})
              </text>
            </g>
          );
        })}
      </svg>
      <div className="text-[10px] text-[#9A9690] px-1">
        Edge brightness reflects live pre/post activation co-activity; bone = excitatory, crimson = inhibitory.
      </div>
    </div>
  );
};
