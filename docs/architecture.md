# JK AETHER — System & Scientific Architecture Specification

## 1. Architectural Decision Record (ADR-001): Industrial Specialization Over a Domain-Agnostic Core

JK AETHER targets **industrial process discovery first** (Option A) while isolating all domain physics, tag naming conventions, and connector protocols outside the mathematical core (enabling Option B expansion).

### Dependency Rule
```
integrations/ & environments/  ──▶  core/ (ports & domain-agnostic types)
api/ & dashboard/              ──▶  core/ + knowledge/ + verification/
scientific_engines/            ──▶  core/ + world_model/ (NO industrial imports)
discovery/ & world_model/      ──▶  core/ (NO industrial imports)
```

---

## 2. Closed-Loop Scientific Pipeline

```
Data Sources (CSV / Parquet / Read-Only OPC-UA / ThingsBoard / Simulated Plant)
   │
   ▼
[01] Discovery Engine      ──▶ SignalDataset, DataQualityReport, EntityClusters, SystemGraph
   │
   ▼
[02] World Model Engine    ──▶ Competing candidates (Persistence, VARX, BayesianStateSpace, NARX)
   │                           Selected on out-of-time RMSE, NLL, BIC, and 90% coverage calibration
   ▼
[03] Causal Engine         ──▶ Lagged PCMCI-style CI pruning + BH-FDR + feedback/intervention flags
   │
   ▼
[04] Anomaly Engine        ──▶ Residual Mahalanobis + CUSUM change-point + Isolation Forest episodes
   │
   ▼
[05] Hypothesis Engine     ──▶ Competing mechanistic hypotheses (Drift vs Degradation vs Regime vs Coupling)
   │                           Each with supporting evidence, contradicting evidence, falsification test
   ▼
[06] Experiment Engine     ──▶ Closed-form Bayesian Expected Information Gain:
   │                           EIG(a) = 0.5 * ln det(I + Sigma_Theta * X_a^T * X_a / sigma^2)
   │                           Strict split: READ_ONLY_OBSERVATION vs SANDBOX_PERTURBATION
   ▼
[07] Counterfactual Engine ──▶ Abduction-Action-Prediction do(X=x) & Monte Carlo sensitivity
   │
   ▼
[Verification Gate]        ──▶ Out-of-sample skill vs baseline, residual whiteness, calibration, SHA-256 audit
   │
   ▼
[08] Knowledge Evolution   ──▶ Versioned KnowledgeGraph & ModelRegistry with drift detection & rollback
```

---

## 3. Mathematical Foundations

### 3.1 Adaptive World Model Selection
Given multivariate state $y_t \in \mathbb{R}^d$ and exogenous/control inputs $u_t \in \mathbb{R}^m$:
- **Bayesian State-Space Model**: Each target channel $j$ models
  $$y_{t,j} = w_j^\top \phi(y_{t-1:t-L}, u_{t-1:t-L}) + \epsilon_{t,j}, \quad w_j \sim \mathcal{N}(\mu_j, \Sigma_j), \quad \epsilon_{t,j} \sim \mathcal{N}(0, \sigma_j^2)$$
  producing predictive distribution $\mathcal{N}(\mu_j^\top \phi_*, \sigma_j^2 + \phi_*^\top \Sigma_j \phi_*)$ that naturally separates **epistemic** ($\phi_*^\top \Sigma_j \phi_*$) from **aleatoric** ($\sigma_j^2$) uncertainty.

### 3.2 Time-Series Causal Discovery Under Feedback
Industrial plants contain closed-loop controllers ($T_{\text{reactor}} \to u_{\text{valve}} \to F_{\text{coolant}} \to T_{\text{reactor}}$). Static DAG learners break under autocorrelation and feedback. Engine 03:
1. Standardizes every signal to zero mean, unit variance to eliminate physical unit-scale bias.
2. Tests lagged partial correlations $\rho(X_{t-\tau}, Y_t \mid S)$ for $\tau \in \{1, \dots, \tau_{\max}\}$ with iterative conditioning set expansion and Benjamini–Hochberg FDR control.
3. Detects bidirectional feedback cycles ($X \to^+ Y$ and $Y \to^+ X$ across lags) and marks controller-mediated edges explicitly rather than forcing invalid acyclic cuts.

### 3.3 Expected Information Gain (EIG)
For candidate experimental or observational batch design matrix $X_a$ and current posterior covariance $\Sigma_\Theta$:
$$\mathrm{EIG}(a) = H(\Theta \mid D) - \mathbb{E}_{y\mid a, D}[H(\Theta \mid D, a, y)] = \frac{1}{2} \ln \det\left(I + \sigma^{-2} X_a \Sigma_\Theta X_a^\top\right)$$
Read-only deployments restrict `action_mode` to `READ_ONLY_OBSERVATION`; `SANDBOX_PERTURBATION` requires an isolated simulator or explicitly authorized testbench.

---

## 4. Safety & Orchestration Boundaries
- **Read-Only Industrial Gate:** `ReadOnlyConfig` guarantees no external integration exposes write primitives; any attempt raises `ReadOnlyViolationError`.
- **Orchestrator Independence:** `core.orchestration` defines an explicit `Orchestrator` protocol (`LongGraphAdapter` ready) while keeping every scientific computation pure, stateless/functional, and deterministic given a random seed.
