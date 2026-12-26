import type {
  CounterfactualResult,
  ExperimentResult,
  FullBenchmarkReport,
  KnowledgeVersion,
  ScenarioMeta,
  SimulationInvestigationResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getScenarios: () => requestJson<ScenarioMeta[]>("/api/scenarios"),

  investigateSimulation: (params: {
    scenario: string;
    n_steps: number;
    fault_start_step: number;
    fault_magnitude: number;
    seed: number;
    reference_end_idx: number;
  }) =>
    requestJson<SimulationInvestigationResponse>("/api/investigate/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...params, execute_top_experiment: true, reveal_ground_truth: true }),
    }),

  runCounterfactual: (params: {
    intervention_var: string;
    intervention_delta: number;
    target_var: string;
    horizon: number;
  }) =>
    requestJson<CounterfactualResult>("/api/counterfactual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...params, monte_carlo_runs: 80 }),
    }),

  executeExperiment: (actionId: string) =>
    requestJson<ExperimentResult>(`/api/experiment/execute/${encodeURIComponent(actionId)}`, {
      method: "POST",
    }),

  runBenchmark: (seed = 42) => requestJson<FullBenchmarkReport>(`/api/benchmark?seed=${seed}`),

  listVersions: () => requestJson<KnowledgeVersion[]>("/api/knowledge/versions"),

  rollbackVersion: (versionId: string, reason: string) =>
    requestJson<KnowledgeVersion>(`/api/knowledge/rollback/${encodeURIComponent(versionId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reason }),
    }),
};
