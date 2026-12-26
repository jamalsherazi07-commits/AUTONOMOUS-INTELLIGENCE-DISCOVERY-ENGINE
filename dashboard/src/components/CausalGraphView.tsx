import { useState } from "react";
import type { CausalEdge, CausalGraph, EntityCluster } from "../types";

interface Props {
  causalGraph: CausalGraph;
  entities: EntityCluster[];
}

const ENTITY_COLORS = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#60a5fa"];

export function CausalGraphView({ causalGraph, entities }: Props) {
  const [selectedEdge, setSelectedEdge] = useState<CausalEdge | null>(
    causalGraph.edges[0] ?? null
  );

  const nodes = causalGraph.nodes;
  const width = 760;
  const height = 430;
  const cx = width / 2;
  const cy = height / 2;
  const rx = 285;
  const ry = 165;

  const nodeEntityColor: Record<string, string> = {};
  entities.forEach((ent, idx) => {
    const c = ENTITY_COLORS[idx % ENTITY_COLORS.length];
    ent.variables.forEach((v) => {
      nodeEntityColor[v] = c;
    });
  });

  const positions: Record<string, { x: number; y: number }> = {};
  nodes.forEach((n, idx) => {
    const angle = (2 * Math.PI * idx) / Math.max(nodes.length, 1) - Math.PI / 2;
    positions[n] = {
      x: cx + rx * Math.cos(angle),
      y: cy + ry * Math.sin(angle),
    };
  });

  return (
    <div className="panel-grid-2">
      <div className="card">
        <div className="card-header">
          <div>
            <h3>Discovered Causal &amp; Feedback Topology</h3>
            <p className="muted">
              Lagged MCI conditional independence ({causalGraph.edges.length} edges,{" "}
              {causalGraph.feedback_cycles.length} feedback cycle(s))
            </p>
          </div>
          <div className="legend-row">
            <span className="legend-item">
              <span className="dot dot-cyan" /> Physical Causal Edge
            </span>
            <span className="legend-item">
              <span className="dot dot-amber" /> Feedback Loop
            </span>
          </div>
        </div>

        <svg viewBox={`0 0 ${width} ${height}`} className="graph-svg">
          <defs>
            <marker
              id="arrow-causal"
              markerWidth="8"
              markerHeight="8"
              refX="20"
              refY="4"
              orient="auto"
            >
              <path d="M0,0 L8,4 L0,8 Z" fill="#38bdf8" />
            </marker>
            <marker
              id="arrow-feedback"
              markerWidth="8"
              markerHeight="8"
              refX="20"
              refY="4"
              orient="auto"
            >
              <path d="M0,0 L8,4 L0,8 Z" fill="#f59e0b" />
            </marker>
          </defs>

          {causalGraph.edges.map((edge, idx) => {
            const p1 = positions[edge.source];
            const p2 = positions[edge.target];
            if (!p1 || !p2) return null;
            const dx = p2.x - p1.x;
            const dy = p2.y - p1.y;
            const dist = Math.hypot(dx, dy) || 1;
            const nx = -dy / dist;
            const ny = dx / dist;
            const curveOffset = edge.is_feedback_cycle ? 24 : 10;
            const mx = (p1.x + p2.x) / 2 + nx * curveOffset;
            const my = (p1.y + p2.y) / 2 + ny * curveOffset;
            const isSelected =
              selectedEdge?.source === edge.source &&
              selectedEdge?.target === edge.target &&
              selectedEdge?.lag === edge.lag;
            const stroke = edge.is_feedback_cycle ? "#f59e0b" : "#38bdf8";

            return (
              <g
                key={`${edge.source}-${edge.target}-${edge.lag}-${idx}`}
                onClick={() => setSelectedEdge(edge)}
                style={{ cursor: "pointer" }}
              >
                <path
                  d={`M ${p1.x} ${p1.y} Q ${mx} ${my} ${p2.x} ${p2.y}`}
                  fill="none"
                  stroke={stroke}
                  strokeWidth={isSelected ? 3.2 : 1.3 + edge.confidence * 1.6}
                  strokeDasharray={edge.is_feedback_cycle ? "6 4" : undefined}
                  strokeOpacity={isSelected ? 1 : 0.72}
                  markerEnd={
                    edge.is_feedback_cycle ? "url(#arrow-feedback)" : "url(#arrow-causal)"
                  }
                />
              </g>
            );
          })}

          {nodes.map((node) => {
            const pos = positions[node];
            const color = nodeEntityColor[node] ?? "#94a3b8";
            return (
              <g key={node}>
                <circle
                  cx={pos.x}
                  cy={pos.y}
                  r={14}
                  fill="#0f172a"
                  stroke={color}
                  strokeWidth={2.5}
                />
                <text
                  x={pos.x}
                  y={pos.y + 26}
                  textAnchor="middle"
                  fill="#e2e8f0"
                  fontSize="11"
                  fontWeight="600"
                >
                  {node}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="card">
        <h3>Edge &amp; Cycle Inspector</h3>
        {selectedEdge ? (
          <div className="inspector-box">
            <div className="edge-title">
              <span>{selectedEdge.source}</span>
              <span className="arrow-text">──(lag {selectedEdge.lag})──▶</span>
              <span>{selectedEdge.target}</span>
            </div>
            <div className="kv-grid">
              <div>
                <span className="kv-label">Partial Corr</span>
                <span className="kv-val">{selectedEdge.partial_corr.toFixed(4)}</span>
              </div>
              <div>
                <span className="kv-label">FDR q-value</span>
                <span className="kv-val">{selectedEdge.q_value.toExponential(2)}</span>
              </div>
              <div>
                <span className="kv-label">Confidence</span>
                <span className="kv-val">{(selectedEdge.confidence * 100).toFixed(1)}%</span>
              </div>
              <div>
                <span className="kv-label">Feedback Cycle</span>
                <span className="kv-val">
                  {selectedEdge.is_feedback_cycle ? "Yes (Cyclic)" : "No"}
                </span>
              </div>
            </div>
            <p className="muted" style={{ marginTop: 10 }}>
              {selectedEdge.notes}
            </p>
          </div>
        ) : (
          <p className="muted">Click an edge to inspect partial correlation and significance.</p>
        )}

        <h4 style={{ marginTop: 18 }}>Discovered Subsystem Entities</h4>
        <div className="entity-list">
          {entities.map((ent, idx) => (
            <div key={ent.entity_id} className="entity-pill">
              <span
                className="dot"
                style={{ backgroundColor: ENTITY_COLORS[idx % ENTITY_COLORS.length] }}
              />
              <div>
                <strong>{ent.name}</strong>{" "}
                <span className="muted">(cohesion {ent.cohesion_score.toFixed(2)})</span>
                <div className="muted small">{ent.variables.join(", ")}</div>
              </div>
            </div>
          ))}
        </div>

        <h4 style={{ marginTop: 16 }}>Causal Assumptions</h4>
        <ul className="compact-list">
          {causalGraph.assumptions.map((a, i) => (
            <li key={i}>{a}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}
