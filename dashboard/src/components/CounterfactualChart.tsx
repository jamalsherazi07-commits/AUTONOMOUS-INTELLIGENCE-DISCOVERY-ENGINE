import { useState } from "react";
import { api } from "../api";
import type { CounterfactualResult } from "../types";

interface Props {
  variables: string[];
  initialResult: CounterfactualResult | null;
}

export function CounterfactualChart({ variables, initialResult }: Props) {
  const [interventionVar, setInterventionVar] = useState(
    initialResult?.intervention_var ?? variables[0] ?? "pump_speed"
  );
  const [targetVar, setTargetVar] = useState(
    initialResult?.target_var ?? variables[1] ?? "feed_flow"
  );
  const [delta, setDelta] = useState<number>(initialResult?.intervention_delta ?? 80);
  const [horizon, setHorizon] = useState<number>(initialResult?.horizon ?? 16);
  const [result, setResult] = useState<CounterfactualResult | null>(initialResult);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.runCounterfactual({
        intervention_var: interventionVar,
        intervention_delta: delta,
        target_var: targetVar,
        horizon,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Counterfactual query failed");
    } finally {
      setLoading(false);
    }
  };

  const active = result ?? initialResult;

  // Build SVG path
  const width = 640;
  const height = 220;
  const pad = 28;
  const vals = active
    ? [
        ...active.factual_trajectory,
        ...active.counterfactual_lower_90,
        ...active.counterfactual_upper_90,
      ]
    : [0, 1];
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = maxV - minV || 1;
  const nPts = active ? active.factual_trajectory.length : 2;
  const toX = (i: number) => pad + (i / Math.max(nPts - 1, 1)) * (width - 2 * pad);
  const toY = (v: number) => pad + (height - 2 * pad) * (1 - (v - minV) / span);

  const toLine = (arr: number[]) =>
    arr.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");

  const bandPolygon = active
    ? [
        ...active.counterfactual_upper_90.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`),
        ...active.counterfactual_lower_90
          .slice()
          .reverse()
          .map(
            (v, idx) =>
              `${toX(active.counterfactual_lower_90.length - 1 - idx).toFixed(1)},${toY(v).toFixed(1)}`
          ),
      ].join(" ")
    : "";

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3>Counterfactual Simulation: Abduction-Action-Prediction</h3>
          <p className="muted">
            Monte Carlo do(X += delta) rollout with 90% uncertainty band &amp; sensitivity ranking
          </p>
        </div>
      </div>

      <div className="form-row">
        <label>
          Intervention do(X)
          <select value={interventionVar} onChange={(e) => setInterventionVar(e.target.value)}>
            {variables.map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
        </label>
        <label>
          Delta
          <input
            type="number"
            step="any"
            value={delta}
            onChange={(e) => setDelta(Number(e.target.value))}
          />
        </label>
        <label>
          Target Variable
          <select value={targetVar} onChange={(e) => setTargetVar(e.target.value)}>
            {variables.map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
        </label>
        <label>
          Horizon
          <input
            type="number"
            min={5}
            max={48}
            value={horizon}
            onChange={(e) => setHorizon(Number(e.target.value))}
          />
        </label>
        <button type="button" className="btn-primary" onClick={handleRun} disabled={loading}>
          {loading ? "Simulating..." : "Run do(X) Rollout"}
        </button>
      </div>
      {error && <p className="error-text">{error}</p>}

      {active && (
        <div className="panel-grid-2" style={{ marginTop: 14 }}>
          <div>
            <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg">
              <polygon points={bandPolygon} fill="rgba(56, 189, 248, 0.16)" />
              <polyline
                fill="none"
                stroke="#94a3b8"
                strokeDasharray="5 4"
                strokeWidth={2}
                points={toLine(active.factual_trajectory)}
              />
              <polyline
                fill="none"
                stroke="#38bdf8"
                strokeWidth={2.5}
                points={toLine(active.counterfactual_mean)}
              />
            </svg>
            <div className="kv-grid" style={{ marginTop: 8 }}>
              <div>
                <span className="kv-label">Mean Causal Effect</span>
                <span className="kv-val">{active.mean_causal_effect.toFixed(4)}</span>
              </div>
              <div>
                <span className="kv-label">Peak Causal Effect</span>
                <span className="kv-val">{active.peak_causal_effect.toFixed(4)}</span>
              </div>
            </div>
          </div>
          <div>
            <h4>Target Sensitivity Ranking ({active.target_var})</h4>
            <div className="bar-list">
              {Object.entries(active.sensitivity_ranking)
                .slice(0, 6)
                .map(([name, val]) => (
                  <div key={name} className="bar-row">
                    <span className="bar-name">{name}</span>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.min(100, val * 100)}%` }}
                      />
                    </div>
                    <span className="bar-val">{val.toFixed(3)}</span>
                  </div>
                ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
