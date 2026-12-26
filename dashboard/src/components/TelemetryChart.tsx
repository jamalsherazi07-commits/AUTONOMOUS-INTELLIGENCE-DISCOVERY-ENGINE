import { useState } from "react";
import type { AnomalyEpisode } from "../types";

interface Props {
  series: Record<string, number[]>;
  anomalyScore: number[];
  anomalies: AnomalyEpisode[];
  referenceEndIdx: number;
  faultStartStep?: number | null;
}

const LINE_COLORS = ["#38bdf8", "#34d399", "#fbbf24", "#f472b6"];

export function TelemetryChart({
  series,
  anomalyScore,
  anomalies,
  referenceEndIdx,
  faultStartStep,
}: Props) {
  const vars = Object.keys(series);
  const [selectedVars, setSelectedVars] = useState<string[]>(
    vars.slice(0, 3)
  );

  const n = anomalyScore.length || (vars[0] ? series[vars[0]].length : 0);
  const width = 880;
  const height = 270;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const toX = (idx: number) => padL + (idx / Math.max(n - 1, 1)) * plotW;

  const toggleVar = (v: string) => {
    setSelectedVars((prev) =>
      prev.includes(v)
        ? prev.length > 1
          ? prev.filter((x) => x !== v)
          : prev
        : [...prev.slice(-3), v]
    );
  };

  // Normalize selected channels to [0, 1] for crisp multi-unit overlay
  const buildPolyline = (vals: number[]) => {
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const span = max - min || 1;
    return vals
      .map((v, i) => {
        const y = padT + plotH - ((v - min) / span) * plotH;
        return `${toX(i).toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };

  const maxAnom = Math.max(...anomalyScore, 2.0);
  const anomPath = anomalyScore
    .map((v, i) => {
      const y = padT + plotH - (Math.min(v, maxAnom) / maxAnom) * (plotH * 0.45);
      return `${toX(i).toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3>Normalized Process Telemetry &amp; Anomaly Envelope</h3>
          <p className="muted">
            Dashed line = reference model boundary (step {referenceEndIdx}); red bands = detected anomaly episodes
          </p>
        </div>
        <div className="chip-row">
          {vars.map((v) => {
            const active = selectedVars.includes(v);
            return (
              <button
                key={v}
                type="button"
                className={`chip ${active ? "chip-active" : ""}`}
                onClick={() => toggleVar(v)}
              >
                {v}
              </button>
            );
          })}
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg">
        {/* Anomaly episode bands */}
        {anomalies.map((ep) => {
          const x1 = toX(ep.start_idx);
          const x2 = toX(ep.end_idx);
          return (
            <rect
              key={ep.episode_id}
              x={x1}
              y={padT}
              width={Math.max(4, x2 - x1)}
              height={plotH}
              fill="rgba(239, 68, 68, 0.16)"
              stroke="rgba(239, 68, 68, 0.5)"
              strokeWidth={1}
            />
          );
        })}

        {/* Reference end line */}
        <line
          x1={toX(referenceEndIdx)}
          y1={padT}
          x2={toX(referenceEndIdx)}
          y2={padT + plotH}
          stroke="#94a3b8"
          strokeDasharray="5 4"
          strokeWidth={1.3}
        />

        {/* Ground truth fault onset marker (when revealed in benchmark/demo mode) */}
        {faultStartStep != null && (
          <line
            x1={toX(faultStartStep)}
            y1={padT}
            x2={toX(faultStartStep)}
            y2={padT + plotH}
            stroke="#f59e0b"
            strokeDasharray="3 3"
            strokeWidth={1.5}
          />
        )}

        {/* Anomaly severity score trace */}
        {anomPath && (
          <polyline fill="none" stroke="rgba(248, 113, 113, 0.6)" strokeWidth={1.5} points={anomPath} />
        )}

        {/* Selected variable traces */}
        {selectedVars.map((v, idx) => {
          const vals = series[v];
          if (!vals) return null;
          return (
            <polyline
              key={v}
              fill="none"
              stroke={LINE_COLORS[idx % LINE_COLORS.length]}
              strokeWidth={2}
              points={buildPolyline(vals)}
            />
          );
        })}

        <line x1={padL} y1={padT + plotH} x2={width - padR} y2={padT + plotH} stroke="#334155" />
        <text x={padL} y={height - 6} fill="#94a3b8" fontSize="11">
          t = 0
        </text>
        <text x={toX(referenceEndIdx) + 4} y={padT + 12} fill="#cbd5e1" fontSize="10">
          Ref End ({referenceEndIdx})
        </text>
        <text x={width - padR - 45} y={height - 6} fill="#94a3b8" fontSize="11">
          t = {n - 1}
        </text>
      </svg>

      <div className="legend-row" style={{ marginTop: 8 }}>
        {selectedVars.map((v, idx) => (
          <span key={v} className="legend-item">
            <span
              className="dot"
              style={{ backgroundColor: LINE_COLORS[idx % LINE_COLORS.length] }}
            />
            {v}
          </span>
        ))}
        <span className="legend-item">
          <span className="dot" style={{ backgroundColor: "#f87171" }} /> Anomaly Score
        </span>
      </div>
    </div>
  );
}
