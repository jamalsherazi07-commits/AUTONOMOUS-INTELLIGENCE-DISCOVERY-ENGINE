export interface ScenarioMeta {
  id: string;
  description: string;
}

export interface SignalProfile {
  name: string;
  variable_type: string;
  inferred_role: string;
  n_samples: number;
  missing_fraction: number;
  flatline_fraction: number;
  mean: number;
  std: number;
  is_stationary: boolean;
  quality_score: number;
}

export interface DataQualityReport {
  dataset_id: string;
  dataset_sha256: string;
  n_samples: number;
  n_variables: number;
  cadence_seconds: number;
  timestamp_regularity: number;
  overall_quality_score: number;
  warnings: string[];
  variable_profiles: SignalProfile[];
}

export interface EntityCluster {
  entity_id: string;
  name: string;
  variables: string[];
  cohesion_score: number;
  inferred_subsystem_type: string;
}

export interface DependencyEdge {
  source: string;
  target: string;
  pearson: number;
  spearman: number;
  mutual_info: number;
  best_lag: number;
  max_cross_corr: number;
  strength: number;
}

export interface SystemGraph {
  variables: string[];
  entities: EntityCluster[];
  edges: DependencyEdge[];
}

export interface WorldModelCandidateMetrics {
  model_name: string;
  rmse: number;
  mae: number;
  r2: number;
  nll: number;
  bic: number;
  coverage_90: number;
  epistemic_share: number;
  composite_score: number;
  is_selected: boolean;
  selection_notes: string;
}

export interface WorldModelSummary {
  selected_model_name: string;
  target_variables: string[];
  lag_order: number;
  candidates: WorldModelCandidateMetrics[];
  residual_std_by_var: Record<string, number>;
  forecast_horizon: number;
}

export interface CausalEdge {
  source: string;
  target: string;
  lag: number;
  partial_corr: number;
  p_value: number;
  q_value: number;
  confidence: number;
  mechanism_type: string;
  is_feedback_cycle: boolean;
  is_control_mediated: boolean;
  notes: string;
}

export interface CausalGraph {
  nodes: string[];
  edges: CausalEdge[];
  feedback_cycles: string[][];
  control_loops_detected: string[];
  algorithm_used: string;
  assumptions: string[];
  notears_top_edges: { source: string; target: string; weight: number }[];
}

export interface AnomalyEpisode {
  episode_id: string;
  start_idx: number;
  end_idx: number;
  start_time: string;
  end_time: string;
  peak_score: number;
  mean_score: number;
  severity: string;
  affected_variables: string[];
  residual_contributions: Record<string, number>;
  detectors_triggered: string[];
  summary: string;
}

export interface EvidenceItem {
  evidence_id: string;
  description: string;
  metric_name: string;
  metric_value: number;
  threshold: number;
  direction: "SUPPORTS" | "CONTRADICTS" | "NEUTRAL";
  source_reference: string;
}

export interface Hypothesis {
  hypothesis_id: string;
  episode_id: string;
  category: string;
  title: string;
  mechanism_summary: string;
  target_variables: string[];
  prior_probability: number;
  posterior_probability: number;
  likelihood_score: number;
  supporting_evidence: EvidenceItem[];
  contradicting_evidence: EvidenceItem[];
  falsification_test: string;
  recommended_verification: string;
}

export interface ExperimentAction {
  action_id: string;
  name: string;
  mode: "read_only_observation" | "sandbox_perturbation";
  target_variables: string[];
  description: string;
  expected_information_gain: number;
  uncertainty_before: number;
  expected_uncertainty_after: number;
  cost: number;
  distinguishes_hypotheses: string[];
  safety_approved: boolean;
  perturbation_delta: Record<string, number>;
}

export interface ExperimentResult {
  action_id: string;
  mode: string;
  realized_information_gain: number;
  uncertainty_before: number;
  uncertainty_after: number;
  observations_summary: string;
  updated_hypothesis_probs: Record<string, number>;
}

export interface CounterfactualResult {
  intervention_var: string;
  intervention_delta: number;
  target_var: string;
  horizon: number;
  factual_trajectory: number[];
  counterfactual_mean: number[];
  counterfactual_lower_90: number[];
  counterfactual_upper_90: number[];
  mean_causal_effect: number;
  peak_causal_effect: number;
  sensitivity_ranking: Record<string, number>;
}

export interface VerificationCheck {
  check_name: string;
  passed: boolean;
  score: number;
  threshold: string;
  details: string;
}

export interface AuditReport {
  audit_id: string;
  status: string;
  claim_type: string;
  dataset_sha256: string;
  model_version: string;
  random_seed: number;
  checks: VerificationCheck[];
  assumptions: string[];
  limitations: string[];
  timestamp_utc: string;
}

export interface DriftReport {
  drift_detected: boolean;
  psi_max: number;
  psi_by_variable: Record<string, number>;
  rmse_ratio: number;
  affected_variables: string[];
  recommendation: string;
}

export interface KnowledgeVersion {
  version_id: string;
  parent_version_id: string | null;
  created_at_utc: string;
  status: string;
  world_model_name: string;
  causal_edge_count: number;
  entity_count: number;
  validation_score: number;
  dataset_sha256: string;
  summary: string;
  rolled_back_from: string | null;
}

export interface InvestigationReport {
  investigation_id: string;
  dataset_id: string;
  created_at_utc: string;
  quality_report: DataQualityReport;
  system_graph: SystemGraph;
  world_model: WorldModelSummary;
  causal_graph: CausalGraph;
  anomalies: AnomalyEpisode[];
  hypotheses: Hypothesis[];
  recommended_experiments: ExperimentAction[];
  experiment_results: ExperimentResult[];
  counterfactuals: CounterfactualResult[];
  audit_report: AuditReport;
  drift_report: DriftReport | null;
  knowledge_version: KnowledgeVersion | null;
  executive_summary: string;
}

export interface SimulationInvestigationResponse {
  report: InvestigationReport;
  telemetry: {
    timestamps: string[];
    series: Record<string, number[]>;
    anomaly_score: number[];
    lag_offset: number;
    reference_end_idx: number;
  };
  ground_truth: {
    scenario: string;
    true_fault_category: string | null;
    fault_start_step: number | null;
    fault_affected_variables: string[];
    notes: string;
  } | null;
}

export interface ScenarioBenchmarkResult {
  scenario: string;
  true_fault_category: string | null;
  predicted_fault_category: string | null;
  top1_hypothesis_prob: number | null;
  hypothesis_correct: boolean | null;
  anomaly_precision: number;
  anomaly_recall: number;
  anomaly_f1: number;
  detection_delay_steps: number | null;
  causal_edge_precision: number;
  causal_edge_recall: number;
  causal_edge_f1: number;
  entity_ari: number;
  world_model_selected: string;
  world_model_rmse: number;
  baseline_rmse: number;
  world_model_r2: number;
  coverage_90: number;
  top_eig_nats: number;
  drift_detected: boolean;
  audit_status: string;
}

export interface FullBenchmarkReport {
  scenarios: ScenarioBenchmarkResult[];
  mean_causal_f1: number;
  mean_anomaly_f1: number;
  hypothesis_accuracy: number;
  mean_world_model_r2: number;
  rollback_verified: boolean;
  overall_passed: boolean;
}
