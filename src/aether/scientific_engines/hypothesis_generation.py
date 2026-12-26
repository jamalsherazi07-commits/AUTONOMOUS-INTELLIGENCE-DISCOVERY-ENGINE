"""Engine 05 — Competing Mechanistic Hypothesis Generation & Evidence Attribution."""

from __future__ import annotations

import numpy as np

from aether.core.types import (
    AnomalyEpisode,
    CausalGraph,
    EvidenceItem,
    Hypothesis,
    HypothesisCategory,
    SignalDataset,
    SignalProfile,
    VariableRole,
)
from aether.world_model.graph_engine import DynamicGraphEngine


def _softmax(scores: list[float]) -> list[float]:
    arr = np.asarray(scores, dtype=float)
    arr = arr - np.max(arr)
    exps = np.exp(arr)
    probs = exps / np.sum(exps)
    return [float(p) for p in probs]


def generate_competing_hypotheses(
    episode: AnomalyEpisode,
    dataset: SignalDataset,
    causal_graph: CausalGraph,
    profiles: list[SignalProfile],
    diagnostics: dict[str, np.ndarray],
    reference_end_idx: int | None = None,
) -> list[Hypothesis]:
    """Generate and score competing mechanistic explanations for an anomaly episode.

    Evaluates four mechanistic classes with explicit supporting & contradicting evidence:
      H1: Sensor calibration drift (localized sensor divergence without causal propagation)
      H2: Equipment degradation (coherent multi-state/controller stress & variance growth without exogenous shift)
      H3: Operating regime shift (upstream exogenous driver/setpoint shift precedes/drives response)
      H4: Structural coupling change (pairwise partial/cross-correlation topology shift)
    """
    df = dataset.dataframe
    cols = dataset.signal_columns
    col_idx = {c: i for i, c in enumerate(cols)}
    lag = int(diagnostics["lag_offset"][0])
    z_res = diagnostics["z_residuals"]

    s_abs = episode.start_idx
    e_abs = episode.end_idx
    s_rel = max(0, s_abs - lag)
    e_rel = min(len(z_res) - 1, e_abs - lag)

    ref_end = reference_end_idx if reference_end_idx is not None else max(lag + 20, s_abs)
    ref_end = min(ref_end, s_abs) if s_abs > lag + 25 else max(lag + 25, int(len(df) * 0.55))

    raw = df[cols].to_numpy(dtype=float)
    ref_vals = raw[:ref_end]
    ep_vals = raw[s_abs : e_abs + 1]
    pre_ep_vals = raw[max(0, s_abs - 25) : s_abs]

    ref_mean = np.mean(ref_vals, axis=0)
    ref_std = np.maximum(np.std(ref_vals, axis=0), 1e-6)
    ep_mean_shift_z = np.abs(np.mean(ep_vals, axis=0) - ref_mean) / ref_std
    ep_std_ratio = np.std(ep_vals, axis=0) / ref_std

    # Pre-onset driver shift check (did root/exogenous drivers shift just before or at onset?)
    role_map = {p.name: p.inferred_role for p in profiles}
    graph_eng = DynamicGraphEngine.from_causal_graph(causal_graph)
    exo_vars = [
        c
        for c in cols
        if role_map.get(c) in (VariableRole.SETPOINT, VariableRole.CONTROL_ACTUATOR, VariableRole.DISTURBANCE_PROXY)
        or len(graph_eng.parents(c)) == 0
    ]
    # Exclude feedback-loop controllers (which have causal parents!) from pure exogenous drivers
    pure_exo_vars = [c for c in exo_vars if len(graph_eng.parents(c)) == 0] or exo_vars

    exo_shift_max = max(
        [float(ep_mean_shift_z[col_idx[v]]) for v in pure_exo_vars if v in col_idx],
        default=0.0,
    )

    # Top residual variable(s) and causal propagation analysis
    contrib_sorted = sorted(
        episode.residual_contributions.items(), key=lambda kv: kv[1], reverse=True
    )
    primary_var, top_share = contrib_sorted[0]
    p_idx = col_idx[primary_var]
    primary_children = graph_eng.children(primary_var)
    primary_parents = graph_eng.parents(primary_var)

    # Check if primary variable exhibits monotonic trend inside episode (characteristic of sensor drift)
    ep_primary = ep_vals[:, p_idx]
    if len(ep_primary) >= 5:
        t_axis = np.arange(len(ep_primary), dtype=float)
        slope_corr = float(np.corrcoef(t_axis, ep_primary)[0, 1]) if np.std(ep_primary) > 1e-9 else 0.0
    else:
        slope_corr = 0.0

    # Check whether causal children respond proportionally to primary variable shift
    child_shift_max = max(
        [float(ep_mean_shift_z[col_idx[ch]]) for ch in primary_children if ch in col_idx],
        default=0.0,
    )
    parent_shift_max = max(
        [float(ep_mean_shift_z[col_idx[pa]]) for pa in primary_parents if pa in col_idx],
        default=0.0,
    )
    primary_shift = float(ep_mean_shift_z[p_idx])

    # Check controller effort escalation (actuators WITH parents responding to physical states)
    feedback_controllers = [
        c
        for c in cols
        if role_map.get(c) == VariableRole.CONTROL_ACTUATOR and len(graph_eng.parents(c)) > 0
    ]
    ctrl_effort_shift = max(
        [float(ep_mean_shift_z[col_idx[c]]) for c in feedback_controllers],
        default=0.0,
    )

    # Check residual variance escalation (mechanical/process wear)
    ep_res_std = np.std(z_res[s_rel : e_rel + 1], axis=0)
    max_res_var_growth = float(np.max(ep_res_std))

    # Check structural correlation matrix shift on linearly detrended episode values
    # (detrending prevents monotonic single-sensor calibration drift from masquerading as network rewiring)
    if len(ep_vals) >= 8:
        t_ep = np.arange(len(ep_vals), dtype=float)[:, None]
        t_ep_c = t_ep - np.mean(t_ep)
        denom_t = float(np.sum(t_ep_c ** 2)) + 1e-12
        slopes = (t_ep_c.T @ (ep_vals - np.mean(ep_vals, axis=0))) / denom_t
        ep_detrended = ep_vals - np.mean(ep_vals, axis=0) - t_ep_c * slopes
        ref_detrended = ref_vals - np.mean(ref_vals, axis=0)
        ref_corr = np.corrcoef(ref_detrended.T)
        ep_corr = np.corrcoef(ep_detrended.T)
    else:
        ref_corr = np.corrcoef(ref_vals.T)
        ep_corr = ref_corr
    ref_corr = np.nan_to_num(ref_corr, nan=0.0)
    ep_corr = np.nan_to_num(ep_corr, nan=0.0)
    np.fill_diagonal(ref_corr, 0.0)
    np.fill_diagonal(ep_corr, 0.0)
    corr_diff = np.abs(ep_corr - ref_corr)
    max_corr_delta = float(np.max(corr_diff))
    # Mean correlation shift excluding primary drift variable (isolates multi-node structural rewiring)
    mask = np.ones_like(corr_diff, dtype=bool)
    np.fill_diagonal(mask, False)
    mean_corr_delta = float(np.mean(corr_diff[mask]))
    top_pair_flat = int(np.argmax(corr_diff))
    r_i, r_j = divmod(top_pair_flat, len(cols))
    rewired_pair = (cols[r_i], cols[r_j])

    # ---- Score H1: Sensor Calibration Drift ----
    # High residual share on 1 sensor + monotonic drift + low parent shift + uncoupled children
    propagation_ratio = child_shift_max / max(primary_shift, 0.5)
    non_ramp_rewiring = max(0.0, max_corr_delta - 0.45) if abs(slope_corr) < 0.55 else 0.0
    h1_score = (
        3.6 * max(0.0, top_share - 0.35)
        + 1.8 * max(0.0, abs(slope_corr) - 0.55)
        + 1.8 * max(0.0, 0.65 - propagation_ratio)
        - 1.6 * max(0.0, exo_shift_max - 1.2)
        - 1.2 * max(0.0, ctrl_effort_shift - 1.0)
        - 1.8 * non_ramp_rewiring
    )

    h1_sup: list[EvidenceItem] = []
    h1_con: list[EvidenceItem] = []
    if top_share >= 0.45:
        h1_sup.append(
            EvidenceItem(
                evidence_id="ev_h1_localization",
                description=f"Residual energy heavily localized on '{primary_var}' ({top_share:.1%}).",
                metric_name="top_residual_share",
                metric_value=round(top_share, 4),
                threshold=0.45,
                direction="SUPPORTS",
                source_reference=f"{episode.episode_id}:{primary_var}",
            )
        )
    else:
        h1_con.append(
            EvidenceItem(
                evidence_id="ev_h1_diffuse",
                description=f"Residuals distributed across multiple sensors (top share {top_share:.1%}).",
                metric_name="top_residual_share",
                metric_value=round(top_share, 4),
                threshold=0.45,
                direction="CONTRADICTS",
                source_reference=episode.episode_id,
            )
        )
    if abs(slope_corr) >= 0.60:
        h1_sup.append(
            EvidenceItem(
                evidence_id="ev_h1_monotonic",
                description=f"'{primary_var}' shows sustained monotonic calibration-like trend (r={slope_corr:+.2f}).",
                metric_name="episode_trend_corr",
                metric_value=round(slope_corr, 4),
                threshold=0.60,
                direction="SUPPORTS",
                source_reference=f"{episode.episode_id}:{primary_var}",
            )
        )
    if primary_children and propagation_ratio < 0.6:
        h1_sup.append(
            EvidenceItem(
                evidence_id="ev_h1_no_propagation",
                description=f"Causal children ({', '.join(primary_children[:2])}) did not shift proportionally (ratio={propagation_ratio:.2f}).",
                metric_name="child_propagation_ratio",
                metric_value=round(propagation_ratio, 4),
                threshold=0.60,
                direction="SUPPORTS",
                source_reference="causal_graph",
            )
        )
    elif primary_children:
        h1_con.append(
            EvidenceItem(
                evidence_id="ev_h1_propagated",
                description=f"Downstream causal children shifted alongside '{primary_var}' (ratio={propagation_ratio:.2f}).",
                metric_name="child_propagation_ratio",
                metric_value=round(propagation_ratio, 4),
                threshold=0.60,
                direction="CONTRADICTS",
                source_reference="causal_graph",
            )
        )
    if non_ramp_rewiring > 0.0:
        h1_con.append(
            EvidenceItem(
                evidence_id="ev_h1_rewired_non_ramp",
                description=(
                    f"Detrended correlation flipped sharply (delta={max_corr_delta:.2f}) without "
                    f"monotonic drift trend (r={slope_corr:+.2f}), pointing to structural change."
                ),
                metric_name="non_ramp_corr_delta",
                metric_value=round(max_corr_delta, 4),
                threshold=0.45,
                direction="CONTRADICTS",
                source_reference="correlation_delta_matrix",
            )
        )
    if exo_shift_max >= 1.5:
        h1_con.append(
            EvidenceItem(
                evidence_id="ev_h1_exo_active",
                description=f"Exogenous input shifted ({exo_shift_max:.2f} sigma), inconsistent with pure sensor drift.",
                metric_name="exogenous_shift_z",
                metric_value=round(exo_shift_max, 4),
                threshold=1.5,
                direction="CONTRADICTS",
                source_reference="exogenous_drivers",
            )
        )

    # ---- Score H2: Equipment Degradation ----
    # Coherent multi-state / controller stress & noise growth without exogenous driver shift
    multi_var_count = len(episode.affected_variables)
    h2_score = (
        1.2 * min(multi_var_count, 4) * 0.45
        + 1.35 * max(0.0, ctrl_effort_shift - 0.6)
        + 0.9 * max(0.0, max_res_var_growth - 1.3)
        - 1.8 * max(0.0, exo_shift_max - 1.4)
        - 1.0 * max(0.0, top_share - 0.72)
    )
    h2_sup: list[EvidenceItem] = []
    h2_con: list[EvidenceItem] = []
    if ctrl_effort_shift >= 0.8:
        h2_sup.append(
            EvidenceItem(
                evidence_id="ev_h2_ctrl_comp",
                description=f"Feedback actuator effort shifted ({ctrl_effort_shift:.2f} sigma) compensating for physical degradation.",
                metric_name="feedback_actuator_shift_z",
                metric_value=round(ctrl_effort_shift, 4),
                threshold=0.80,
                direction="SUPPORTS",
                source_reference="feedback_control_loop",
            )
        )
    else:
        h2_con.append(
            EvidenceItem(
                evidence_id="ev_h2_no_ctrl_comp",
                description="Closed-loop control actuators remained near baseline effort.",
                metric_name="feedback_actuator_shift_z",
                metric_value=round(ctrl_effort_shift, 4),
                threshold=0.80,
                direction="CONTRADICTS",
                source_reference="feedback_control_loop",
            )
        )
    if max_res_var_growth >= 1.5:
        h2_sup.append(
            EvidenceItem(
                evidence_id="ev_h2_noise_growth",
                description=f"Innovation dispersion expanded to {max_res_var_growth:.2f}x baseline (wear/fouling signature).",
                metric_name="residual_std_growth",
                metric_value=round(max_res_var_growth, 4),
                threshold=1.50,
                direction="SUPPORTS",
                source_reference=episode.episode_id,
            )
        )
    if exo_shift_max < 1.2:
        h2_sup.append(
            EvidenceItem(
                evidence_id="ev_h2_no_exo",
                description=f"Exogenous feed/drivers unchanged ({exo_shift_max:.2f} sigma), ruling out external load step.",
                metric_name="exogenous_shift_z",
                metric_value=round(exo_shift_max, 4),
                threshold=1.20,
                direction="SUPPORTS",
                source_reference="exogenous_drivers",
            )
        )
    else:
        h2_con.append(
            EvidenceItem(
                evidence_id="ev_h2_exo_present",
                description=f"Exogenous drivers shifted concurrently ({exo_shift_max:.2f} sigma).",
                metric_name="exogenous_shift_z",
                metric_value=round(exo_shift_max, 4),
                threshold=1.20,
                direction="CONTRADICTS",
                source_reference="exogenous_drivers",
            )
        )

    # ---- Score H3: Operating Regime Shift ----
    # Exogenous drivers shifted >= 1.5 sigma and downstream variables co-shifted
    h3_score = (
        2.3 * max(0.0, exo_shift_max - 0.9)
        + 0.7 * min(multi_var_count, 4) * 0.35
        - 1.4 * max(0.0, 1.0 - exo_shift_max)
    )
    h3_sup: list[EvidenceItem] = []
    h3_con: list[EvidenceItem] = []
    if exo_shift_max >= 1.5:
        h3_sup.append(
            EvidenceItem(
                evidence_id="ev_h3_exo_shift",
                description=f"Upstream driver/setpoint shifted by {exo_shift_max:.2f} sigma during episode.",
                metric_name="exogenous_shift_z",
                metric_value=round(exo_shift_max, 4),
                threshold=1.50,
                direction="SUPPORTS",
                source_reference="exogenous_drivers",
            )
        )
    else:
        h3_con.append(
            EvidenceItem(
                evidence_id="ev_h3_stable_drivers",
                description=f"Exogenous operating inputs shifted only {exo_shift_max:.2f} sigma (< 1.5 sigma threshold).",
                metric_name="exogenous_shift_z",
                metric_value=round(exo_shift_max, 4),
                threshold=1.50,
                direction="CONTRADICTS",
                source_reference="exogenous_drivers",
            )
        )

    # ---- Score H4: Structural Coupling Change (Bypass / Leak / Topology Shift) ----
    # Compute correlation shift excluding the single suspect sensor when single-sensor drift is strong
    non_primary_diff = corr_diff.copy()
    non_primary_diff[p_idx, :] = 0.0
    non_primary_diff[:, p_idx] = 0.0
    non_primary_max_delta = float(np.max(non_primary_diff))
    is_single_sensor_drift_profile = (
        top_share >= 0.60 and abs(slope_corr) >= 0.65 and propagation_ratio < 0.45
    )
    effective_corr_delta = non_primary_max_delta if is_single_sensor_drift_profile else max_corr_delta

    h4_score = (
        2.5 * max(0.0, effective_corr_delta - 0.35)
        + 1.8 * max(0.0, mean_corr_delta - 0.14)
        - 1.2 * max(0.0, exo_shift_max - 1.5)
        - 2.2 * (1.0 if is_single_sensor_drift_profile else 0.0)
        - 0.8 * max(0.0, ctrl_effort_shift - 1.8)
    )
    h4_sup: list[EvidenceItem] = []
    h4_con: list[EvidenceItem] = []
    if max_corr_delta >= 0.40:
        h4_sup.append(
            EvidenceItem(
                evidence_id="ev_h4_corr_shift",
                description=(
                    f"Correlation structure shifted by {max_corr_delta:.2f} between "
                    f"'{rewired_pair[0]}' and '{rewired_pair[1]}'."
                ),
                metric_name="max_correlation_delta",
                metric_value=round(max_corr_delta, 4),
                threshold=0.40,
                direction="SUPPORTS",
                source_reference="correlation_delta_matrix",
            )
        )
    else:
        h4_con.append(
            EvidenceItem(
                evidence_id="ev_h4_stable_corr",
                description=f"Cross-variable correlation structure largely preserved (max delta={max_corr_delta:.2f}).",
                metric_name="max_correlation_delta",
                metric_value=round(max_corr_delta, 4),
                threshold=0.40,
                direction="CONTRADICTS",
                source_reference="correlation_delta_matrix",
            )
        )
    if exo_shift_max >= 1.5:
        h4_con.append(
            EvidenceItem(
                evidence_id="ev_h4_exo_confound",
                description="Exogenous operating shift can alter linear correlations without topology change.",
                metric_name="exogenous_shift_z",
                metric_value=round(exo_shift_max, 4),
                threshold=1.50,
                direction="CONTRADICTS",
                source_reference="exogenous_drivers",
            )
        )

    probs = _softmax([h1_score, h2_score, h3_score, h4_score])

    hypotheses = [
        Hypothesis(
            hypothesis_id=f"{episode.episode_id}_H1",
            episode_id=episode.episode_id,
            category=HypothesisCategory.SENSOR_DRIFT,
            title=f"Sensor Calibration Drift on {primary_var}",
            mechanism_summary=(
                f"Measurement offset/drift on '{primary_var}' without true upstream or downstream "
                "physical state propagation."
            ),
            target_variables=[primary_var],
            prior_probability=0.25,
            posterior_probability=round(probs[0], 4),
            likelihood_score=round(h1_score, 4),
            supporting_evidence=h1_sup,
            contradicting_evidence=h1_con,
            falsification_test=(
                f"Disproved if causal children ({', '.join(primary_children[:2]) or 'downstream units'}) "
                "exhibit coherent physical shifts matching the apparent drift."
            ),
            recommended_verification=(
                f"Compare '{primary_var}' against physical state balance from parents ({', '.join(primary_parents[:2])}) "
                "and inspect redundant sensor / calibration log."
            ),
        ),
        Hypothesis(
            hypothesis_id=f"{episode.episode_id}_H2",
            episode_id=episode.episode_id,
            category=HypothesisCategory.EQUIPMENT_DEGRADATION,
            title="Progressive Equipment / Heat-Transfer Degradation",
            mechanism_summary=(
                "Internal physical parameter degradation (e.g., fouling, valve/bearing wear) forcing "
                "feedback compensation and elevated innovation variance."
            ),
            target_variables=list(episode.affected_variables[:4]),
            prior_probability=0.25,
            posterior_probability=round(probs[1], 4),
            likelihood_score=round(h2_score, 4),
            supporting_evidence=h2_sup,
            contradicting_evidence=h2_con,
            falsification_test=(
                "Disproved if exogenous drivers stepped prior to onset or if world-model parameters "
                "remain stationary under new operating conditions."
            ),
            recommended_verification=(
                "Inspect maintenance records, actuator duty trend, and high-frequency vibration spectrum."
            ),
        ),
        Hypothesis(
            hypothesis_id=f"{episode.episode_id}_H3",
            episode_id=episode.episode_id,
            category=HypothesisCategory.OPERATING_REGIME_SHIFT,
            title="Exogenous Operating Regime / Throughput Shift",
            mechanism_summary=(
                "Upstream feed conditions or process setpoints transitioned to an operating regime "
                "outside the historical training envelope."
            ),
            target_variables=pure_exo_vars[:3],
            prior_probability=0.25,
            posterior_probability=round(probs[2], 4),
            likelihood_score=round(h3_score, 4),
            supporting_evidence=h3_sup,
            contradicting_evidence=h3_con,
            falsification_test=(
                "Disproved if root exogenous drivers remained stationary within +/-1.5 sigma of baseline."
            ),
            recommended_verification=(
                "Verify batch recipe / setpoint schedule and evaluate world-model re-calibration on new regime."
            ),
        ),
        Hypothesis(
            hypothesis_id=f"{episode.episode_id}_H4",
            episode_id=episode.episode_id,
            category=HypothesisCategory.STRUCTURAL_COUPLING_CHANGE,
            title=f"Novel Structural Coupling ({rewired_pair[0]} <-> {rewired_pair[1]})",
            mechanism_summary=(
                "Emerging physical path (e.g., internal bypass, leak, or cross-unit coupling) altering "
                "inter-variable conditional dependencies."
            ),
            target_variables=list(rewired_pair),
            prior_probability=0.25,
            posterior_probability=round(probs[3], 4),
            likelihood_score=round(h4_score, 4),
            supporting_evidence=h4_sup,
            contradicting_evidence=h4_con,
            falsification_test=(
                "Disproved if partial correlations across non-drifting pairs match baseline within +/-0.20."
            ),
            recommended_verification=(
                "Run causal re-identification on post-onset window or execute safe sandbox step perturbation."
            ),
        ),
    ]
    hypotheses.sort(key=lambda h: h.posterior_probability, reverse=True)
    return hypotheses
