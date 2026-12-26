import { useEffect, useState } from "react";
import { api } from "./api";
import { CausalGraphView } from "./components/CausalGraphView";
import { CounterfactualChart } from "./components/CounterfactualChart";
import { TelemetryChart } from "./components/TelemetryChart";
import type {
  ExperimentResult,
  FullBenchmarkReport,
  KnowledgeVersion,
  ScenarioMeta,
  SimulationInvestigationResponse,
} from "./types";

type TabId =
  | "overview"
  | "causal"
  | "hypotheses"
  | "experiments"
  | "verification"
  | "benchmark";

export default function App() {
  const [scenarios, setScenarios] = useState<ScenarioMeta[]>([]);
  const [selectedScenario, setSelectedScenario] = useState<string>("sensor_drift");
  const [seed, setSeed] = useState<number>(42);
  const [tab, setTab] = useState<TabId>("overview");
  const [data, setData] = useState<SimulationInvestigationResponse | null>(null);
  const [versions, setVersions] = useState<KnowledgeVersion[]>([]);
  const [benchmark, setBenchmark] = useState<FullBenchmarkReport | null>(null);
  const [expResults, setExpResults] = useState<Record<string, ExperimentResult>>({});
  const [loading, setLoading] = useState<boolean>(false);
  const [benchLoading, setBenchLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const runInvestigation = async (scen = selectedScenario, s = seed) => {
    setLoading(true);
    setError(null);
    try {
      const resp = await api.investigateSimulation({
        scenario: scen,
        n_steps: 820,
        fault_start_step: 560,
        fault_magnitude: 1.0,
        seed: s,
        reference_end_idx: 520,
      });
      setData(resp);
      const vers = await api.listVersions();
      setVersions(vers);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run AETHER investigation");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    api
      .getScenarios()
      .then((list) => {
        setScenarios(list);
      })
      .catch(() => {});
    void runInvestigation("sensor_drift", 42);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleRunBenchmark = async () => {
    setBenchLoading(true);
    setError(null);
    try {
      const res = await api.runBenchmark(seed);
      setBenchmark(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Benchmark execution failed");
    } finally {
      setBenchLoading(false);
    }
  };

  const handleExecuteExp = async (actionId: string) => {
    setError(null);
    try {
      const res = await api.executeExperiment(actionId);
      setExpResults((prev) => ({ ...prev, [actionId]: res }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Experiment execution blocked");
    }
  };

  const handleRollback = async (versionId: string) => {
    setError(null);
    try {
      await api.rollbackVersion(versionId, "Operator rollback from Discovery Console");
      const vers = await api.listVersions();
      setVersions(vers);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Rollback failed");
    }
  };

  const report = data?.report;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-badge">Æ</div>
          <div>
            <h1>JK AETHER</h1>
            <p className="muted">Autonomous Intelligence &amp; Discovery Engine · v0.1</p>
          </div>
        </div>

        <div className="controls-bar">
          <select
            value={selectedScenario}
            onChange={(e) => setSelectedScenario(e.target.value)}
            aria-label="Plant Scenario"
          >
            {(scenarios.length > 0
              ? scenarios
              : [
                  { id: "healthy_baseline", description: "Healthy Baseline" },
                  { id: "sensor_drift", description: "Sensor Drift" },
                  { id: "equipment_degradation", description: "Equipment Degradation" },
                  { id: "operating_regime_shift", description: "Operating Regime Shift" },
                  { id: "structural_coupling_change", description: "Structural Coupling Change" },
                ]
            ).map((s) => (
              <option key={s.id} value={s.id}>
                {s.id}
              </option>
            ))}
          </select>
          <input
            type="number"
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value))}
            style={{ width: 80 }}
            title="Random Seed"
          />
          <button
            type="button"
            className="btn-primary"
            onClick={() => runInvestigation(selectedScenario, seed)}
            disabled={loading}
          >
            {loading ? "Discovering..." : "Run Closed-Loop Discovery"}
          </button>
          <span className="safety-pill">READ-ONLY EXTERNAL GUARD ACTIVE</span>
        </div>
      </header>

      <nav className="tab-nav">
        {(
          [
            ["overview", "Overview & Telemetry"],
            ["causal", "Discovery & Causal Graph"],
            ["hypotheses", "Competing Hypotheses"],
            ["experiments", "EIG & Counterfactuals"],
            ["verification", "Verification & Knowledge"],
            ["benchmark", "Ground-Truth Benchmark"],
          ] as [TabId, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            className={`tab-btn ${tab === id ? "tab-active" : ""}`}
            onClick={() => setTab(id)}
          >
            {label}
          </button>
        ))}
      </nav>

      {error && <div className="error-banner">{error}</div>}

      {report && (
        <main className="main-content">
          <section className="exec-banner">
            <div>
              <span className="eyebrow">EXECUTIVE DISCOVERY REPORT</span>
              <p className="exec-text">{report.executive_summary}</p>
            </div>
            <div className={`status-badge status-${report.audit_report.status}`}>
              {report.audit_report.status.toUpperCase()}
            </div>
          </section>

          {tab === "overview" && data && (
            <div className="stack">
              <div className="kpi-grid">
                <div className="kpi-card">
                  <span className="kpi-label">Selected World Model</span>
                  <strong className="kpi-value">{report.world_model.selected_model_name}</strong>
                  <span className="muted small">Lag order L={report.world_model.lag_order}</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Causal Edges (FDR)</span>
                  <strong className="kpi-value">{report.causal_graph.edges.length}</strong>
                  <span className="muted small">
                    {report.causal_graph.feedback_cycles.length} feedback cycle(s)
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Anomaly Episodes</span>
                  <strong className="kpi-value">{report.anomalies.length}</strong>
                  <span className="muted small">
                    {report.anomalies[0]
                      ? `Onset step ${report.anomalies[0].start_idx}`
                      : "Nominal operation"}
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Top Hypothesis</span>
                  <strong className="kpi-value">
                    {report.hypotheses[0]?.category ?? "nominal"}
                  </strong>
                  <span className="muted small">
                    {report.hypotheses[0]
                      ? `P = ${(report.hypotheses[0].posterior_probability * 100).toFixed(1)}%`
                      : "No active fault"}
                  </span>
                </div>
              </div>

              <TelemetryChart
                series={data.telemetry.series}
                anomalyScore={data.telemetry.anomaly_score}
                anomalies={report.anomalies}
                referenceEndIdx={data.telemetry.reference_end_idx}
                faultStartStep={data.ground_truth?.fault_start_step}
              />

              <div className="card">
                <h3>Adaptive World-Model Selection (Held-Out Validation)</h3>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Candidate Model</th>
                      <th>Norm RMSE</th>
                      <th>R²</th>
                      <th>Gaussian NLL</th>
                      <th>BIC</th>
                      <th>90% Coverage</th>
                      <th>Epistemic Share</th>
                      <th>Composite</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.world_model.candidates.map((c) => (
                      <tr key={c.model_name} className={c.is_selected ? "row-selected" : ""}>
                        <td>
                          <strong>{c.model_name}</strong>{" "}
                          {c.is_selected && <span className="tag-selected">SELECTED</span>}
                        </td>
                        <td>{c.rmse.toFixed(4)}</td>
                        <td>{c.r2.toFixed(4)}</td>
                        <td>{c.nll.toFixed(4)}</td>
                        <td>{c.bic.toFixed(1)}</td>
                        <td>{(c.coverage_90 * 100).toFixed(1)}%</td>
                        <td>{(c.epistemic_share * 100).toFixed(1)}%</td>
                        <td>{c.composite_score.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {tab === "causal" && (
            <div className="stack">
              <CausalGraphView
                causalGraph={report.causal_graph}
                entities={report.system_graph.entities}
              />
              <div className="card">
                <h3>FDR-Controlled Lagged Causal Edges</h3>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Source</th>
                      <th>Target</th>
                      <th>Lag</th>
                      <th>Partial r</th>
                      <th>q-value (FDR)</th>
                      <th>Confidence</th>
                      <th>Mechanism / Notes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.causal_graph.edges.map((e, i) => (
                      <tr key={`${e.source}-${e.target}-${i}`}>
                        <td>{e.source}</td>
                        <td>{e.target}</td>
                        <td>t-{e.lag}</td>
                        <td>{e.partial_corr.toFixed(4)}</td>
                        <td>{e.q_value.toExponential(2)}</td>
                        <td>{(e.confidence * 100).toFixed(1)}%</td>
                        <td>{e.notes}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {tab === "hypotheses" && (
            <div className="stack">
              {report.hypotheses.length === 0 ? (
                <div className="card">
                  <h3>No Fault Hypotheses Required</h3>
                  <p className="muted">
                    All signals remained inside calibrated predictive uncertainty bounds.
                  </p>
                </div>
              ) : (
                <div className="hyp-grid">
                  {report.hypotheses.map((h) => (
                    <div key={h.hypothesis_id} className="card hyp-card">
                      <div className="card-header">
                        <div>
                          <span className="eyebrow">{h.category}</span>
                          <h3>{h.title}</h3>
                        </div>
                        <div className="prob-badge">
                          {(h.posterior_probability * 100).toFixed(1)}%
                        </div>
                      </div>
                      <p className="muted">{h.mechanism_summary}</p>
                      <div className="bar-track" style={{ margin: "10px 0" }}>
                        <div
                          className="bar-fill"
                          style={{ width: `${h.posterior_probability * 100}%` }}
                        />
                      </div>

                      <div className="ev-section">
                        <h4 className="text-green">Supporting Evidence ({h.supporting_evidence.length})</h4>
                        {h.supporting_evidence.map((ev) => (
                          <div key={ev.evidence_id} className="ev-item ev-sup">
                            {ev.description}
                          </div>
                        ))}
                      </div>

                      <div className="ev-section">
                        <h4 className="text-red">Contradicting Evidence ({h.contradicting_evidence.length})</h4>
                        {h.contradicting_evidence.map((ev) => (
                          <div key={ev.evidence_id} className="ev-item ev-con">
                            {ev.description}
                          </div>
                        ))}
                      </div>

                      <p className="small muted" style={{ marginTop: 10 }}>
                        <strong>Falsification Test:</strong> {h.falsification_test}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {tab === "experiments" && (
            <div className="stack">
              <div className="card">
                <h3>Expected Information Gain (EIG) Active Experimentation</h3>
                <p className="muted">
                  Exact Gaussian D-optimal EIG = 0.5 · ln det(I + σ⁻² Xₐ Σ_Θ Xₐᵀ). Read-only
                  observations are always safe; perturbations run strictly inside the isolated simulator.
                </p>
                <table className="data-table" style={{ marginTop: 12 }}>
                  <thead>
                    <tr>
                      <th>Experiment Action</th>
                      <th>Mode</th>
                      <th>EIG (nats)</th>
                      <th>Targets</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.recommended_experiments.map((a) => {
                      const ran = expResults[a.action_id];
                      return (
                        <tr key={a.action_id}>
                          <td>
                            <strong>{a.name}</strong>
                            <div className="muted small">{a.description}</div>
                            {ran && (
                              <div className="small text-cyan">{ran.observations_summary}</div>
                            )}
                          </td>
                          <td>
                            <span
                              className={`mode-pill ${
                                a.mode === "read_only_observation" ? "mode-ro" : "mode-sim"
                              }`}
                            >
                              {a.mode}
                            </span>
                          </td>
                          <td>
                            <strong>{a.expected_information_gain.toFixed(3)}</strong>
                          </td>
                          <td>{a.target_variables.join(", ")}</td>
                          <td>
                            <button
                              type="button"
                              className="btn-secondary"
                              onClick={() => handleExecuteExp(a.action_id)}
                            >
                              Execute
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <CounterfactualChart
                variables={report.quality_report.variable_profiles.map((p) => p.name)}
                initialResult={report.counterfactuals[0] ?? null}
              />
            </div>
          )}

          {tab === "verification" && (
            <div className="stack">
              <div className="panel-grid-2">
                <div className="card">
                  <h3>Independent Verification Gate</h3>
                  <p className="muted small">
                    Dataset SHA-256: <code>{report.audit_report.dataset_sha256.slice(0, 20)}...</code>
                  </p>
                  <div className="stack" style={{ marginTop: 12 }}>
                    {report.audit_report.checks.map((c) => (
                      <div key={c.check_name} className="check-row">
                        <span className={c.passed ? "badge-pass" : "badge-fail"}>
                          {c.passed ? "PASS" : "FAIL"}
                        </span>
                        <div>
                          <strong>{c.check_name}</strong>{" "}
                          <span className="muted small">({c.threshold})</span>
                          <div className="muted small">{c.details}</div>
                        </div>
                      </div>
                    ))}
                  </div>
                  <h4 style={{ marginTop: 16 }}>Known Limitations</h4>
                  <ul className="compact-list">
                    {report.audit_report.limitations.map((l, idx) => (
                      <li key={idx}>{l}</li>
                    ))}
                  </ul>
                </div>

                <div className="card">
                  <h3>Drift Monitor &amp; Knowledge Versions</h3>
                  {report.drift_report && (
                    <div className="inspector-box" style={{ marginBottom: 14 }}>
                      <div className="kv-grid">
                        <div>
                          <span className="kv-label">Drift Detected</span>
                          <span className="kv-val">
                            {report.drift_report.drift_detected ? "YES" : "NO"}
                          </span>
                        </div>
                        <div>
                          <span className="kv-label">Max PSI</span>
                          <span className="kv-val">{report.drift_report.psi_max.toFixed(3)}</span>
                        </div>
                        <div>
                          <span className="kv-label">RMSE Ratio</span>
                          <span className="kv-val">{report.drift_report.rmse_ratio.toFixed(3)}</span>
                        </div>
                      </div>
                      <p className="small muted" style={{ marginTop: 8 }}>
                        {report.drift_report.recommendation}
                      </p>
                    </div>
                  )}

                  <h4>Versioned Knowledge Lineage ({versions.length})</h4>
                  <div className="stack" style={{ marginTop: 8 }}>
                    {versions.slice(0, 6).map((v) => (
                      <div key={v.version_id} className="version-row">
                        <div>
                          <strong>{v.version_id}</strong>{" "}
                          <span className="muted small">({v.world_model_name})</span>
                          <div className="muted small">{v.summary}</div>
                        </div>
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => handleRollback(v.version_id)}
                        >
                          Rollback
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {tab === "benchmark" && (
            <div className="card">
              <div className="card-header">
                <div>
                  <h3>5-Scenario Ground-Truth Scientific Benchmark</h3>
                  <p className="muted">
                    Evaluates blinded discovery, world modeling, causal F1, anomaly F1 &amp; delay,
                    hypothesis classification, EIG, and rollback integrity.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn-primary"
                  onClick={handleRunBenchmark}
                  disabled={benchLoading}
                >
                  {benchLoading ? "Running 5 Scenarios..." : "Run Full Benchmark"}
                </button>
              </div>

              {benchmark && (
                <div className="stack" style={{ marginTop: 14 }}>
                  <div className="kpi-grid">
                    <div className="kpi-card">
                      <span className="kpi-label">Mean Causal F1</span>
                      <strong className="kpi-value">{benchmark.mean_causal_f1.toFixed(3)}</strong>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Mean Anomaly F1</span>
                      <strong className="kpi-value">{benchmark.mean_anomaly_f1.toFixed(3)}</strong>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Hypothesis Accuracy</span>
                      <strong className="kpi-value">
                        {(benchmark.hypothesis_accuracy * 100).toFixed(0)}%
                      </strong>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Mean World-Model R²</span>
                      <strong className="kpi-value">{benchmark.mean_world_model_r2.toFixed(3)}</strong>
                    </div>
                  </div>

                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Scenario</th>
                        <th>World Model</th>
                        <th>R²</th>
                        <th>Causal F1</th>
                        <th>Anomaly F1</th>
                        <th>Delay (steps)</th>
                        <th>True -&gt; Predicted Fault</th>
                        <th>EIG</th>
                      </tr>
                    </thead>
                    <tbody>
                      {benchmark.scenarios.map((s) => (
                        <tr key={s.scenario}>
                          <td>{s.scenario}</td>
                          <td>{s.world_model_selected}</td>
                          <td>{s.world_model_r2.toFixed(3)}</td>
                          <td>{s.causal_edge_f1.toFixed(3)}</td>
                          <td>{s.anomaly_f1.toFixed(3)}</td>
                          <td>{s.detection_delay_steps ?? "-"}</td>
                          <td>
                            {s.true_fault_category
                              ? `${s.true_fault_category} -> ${s.predicted_fault_category} (${
                                  s.hypothesis_correct ? "PASS" : "MISS"
                                })`
                              : "nominal"}
                          </td>
                          <td>{s.top_eig_nats.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </main>
      )}
    </div>
  );
}
