<div align="center">

# JK AETHER
### Autonomous Intelligence & Discovery Engine

*Not an AI that merely retrieves patterns — an autonomous scientific system that investigates unfamiliar dynamic environments, infers causal mechanisms, tests competing hypotheses, designs high-information experiments, and evolves verified knowledge.*

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![TypeScript + React](https://img.shields.io/badge/Console-React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](dashboard/package.json)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](src/aether/api/app.py)
[![Safety Boundary](https://img.shields.io/badge/External%20Boundary-Strictly%20Read--Only-10B981)](src/aether/integrations/industrial_readonly.py)
[![Benchmark](https://img.shields.io/badge/Ground--Truth%20Benchmark-5%2F5%20Verified-0284C7)](src/aether/benchmark/evaluator.py)

</div>

---

## Engineering Philosophy

JK AETHER is built around five non-negotiable engineering disciplines:

1. **Architecture before implementation** — Domain-agnostic scientific engines (`core`, `discovery`, `world_model`, `scientific_engines`, `verification`, `knowledge`) are strictly decoupled from industrial plant physics, protocol connectors, and external graph orchestrators.
2. **Mathematical correctness before AI magic** — Closed-form Empirical Bayes inference, unit-standardized lagged conditional independence under feedback control, Benjamini–Hochberg FDR correction, and Gaussian D-optimal Expected Information Gain drive every conclusion. LLMs never invent mathematical conclusions or mutate the world model directly.
3. **Testing before features** — Every capability is benchmarked against a hidden-truth nonlinear closed-loop simulator alongside adversarial verification unit tests.
4. **Evidence before claims** — No finding enters the validated knowledge store without dataset SHA-256 provenance, held-out skill gains over a persistence baseline, calibration checks, residual whiteness checks, supporting *and* contradicting evidence, and explicit limitations.
5. **Reliability before autonomy** — External industrial connectors enforce a hard read-only boundary (`ReadOnlyViolationError`); versioned snapshots support deterministic rollback under distribution shift.

---

## Closed-Loop Architecture

```mermaid
flowchart TD
    DS["Data Sources<br/>CSV · Read-Only OPC-UA · ThingsBoard · JK-Plant-Sim"] --> E1
    E1["01 · Environment Discovery<br/>Validation · Stationarity · Mutual Info · Entity Clustering"] --> E2
    E2["02 · Adaptive World Model<br/>Persistence vs VARX vs BayesianStateSpace vs NARX"] --> E3
    E3["03 · Causal Discovery<br/>Lagged MCI · BH-FDR · Feedback Cycles · NOTEARS Check"] --> E4
    E2 --> E4["04 · Anomaly & Novelty<br/>Prediction Residuals · CUSUM · Isolation Forest · Robust Mahalanobis"]
    E4 --> E5["05 · Competing Hypotheses<br/>Sensor Drift vs Degradation vs Regime Shift vs Coupling Change"]
    E3 --> E5
    E5 --> E6["06 · Active Experimentation<br/>Exact Gaussian D-Optimal EIG · Read-Only vs Sandbox Split"]
    E2 --> E7["07 · Simulation & Counterfactuals<br/>Abduction-Action-Prediction do(X) · Monte Carlo Sensitivity"]
    E6 --> VG
    E7 --> VG{"Independent Verification Gate<br/>Skill · Calibration · Whiteness · Power · Read-Only Audit"}
    VG -- Validated --> E8["08 · Knowledge Evolution<br/>PSI/RMSE Drift Monitor · SQLite/JSON Snapshots · Rollback"]
    VG -- Rejected --> REJ["Quarantined / Blocked Promotion"]
```

---

## Core Engines & Mathematical Foundations

| # | Engine | Module | Core Methods |
|---|--------|--------|--------------|
| **01** | **Environment Discovery** | [`aether.discovery`](src/aether/discovery) | Timestamp regularity, ADF stationarity testing, role/type inference, Miller–Madow mutual information, lagged cross-correlation, agglomerative subsystem clustering |
| **02** | **World Model & Selection** | [`aether.world_model`](src/aether/world_model) | Out-of-time model competition across `PersistenceBaseline`, `LinearVARX`, `BayesianStateSpace`, and `NonlinearNARX` scored by RMSE, $R^2$, Gaussian NLL, BIC, and 90% coverage |
| **03** | **Causal Discovery** | [`causal_discovery.py`](src/aether/scientific_engines/causal_discovery.py) | Unit-standardized lagged MCI conditional independence pruning, Benjamini–Hochberg FDR control, cyclic control-loop identification, and whitened NOTEARS diagnostics |
| **04** | **Anomaly & Novelty** | [`anomaly_detection.py`](src/aether/scientific_engines/anomaly_detection.py) | Calibrated 1-step innovation z-scores, two-sided tabular CUSUM change-point detection, deterministic Isolation Forest, and MAD-trimmed Mahalanobis distance |
| **05** | **Hypothesis Generation** | [`hypothesis_generation.py`](src/aether/scientific_engines/hypothesis_generation.py) | Causal-graph-aware scoring across `sensor_drift`, `equipment_degradation`, `operating_regime_shift`, and `structural_coupling_change` with explicit falsification criteria |
| **06** | **Experimentation & EIG** | [`active_learning.py`](src/aether/scientific_engines/active_learning.py) | Exact Bayesian D-optimal Expected Information Gain with hard safety gating between `READ_ONLY_OBSERVATION` and `SANDBOX_PERTURBATION` |
| **07** | **Counterfactuals** | [`counterfactuals.py`](src/aether/scientific_engines/counterfactuals.py) | Abduction–Action–Prediction `do(X += delta)` Monte Carlo trajectory rollouts with 90% predictive intervals and sensitivity ranking |
| **08** | **Verification & Evolution** | [`verification`](src/aether/verification) · [`knowledge`](src/aether/knowledge) | 5-gate verification audit (`AuditReport`), PSI + residual RMSE drift detection, immutable version snapshots, and deterministic rollback |

### Key Formulations

- **Bayesian Predictive Uncertainty (`BayesianStateSpaceModel`):** Empirical Bayes evidence maximization learns posterior weights $\mu_j$, parameter covariance $\Sigma_j$, and aleatoric noise variance $\sigma_j^2$ per channel, decomposing predictive variance into epistemic ($\phi_*^\top \Sigma_j \phi_*$) and aleatoric ($\sigma_j^2$) components.
- **Expected Information Gain (`compute_eig_score`):**
  $$\mathrm{EIG}(a) = H(\Theta \mid D) - \mathbb{E}_{y\mid a, D}[H(\Theta \mid D, a, y)] = \frac{1}{2} \ln \det\!\left(I + \sigma^{-2} X_a \Sigma_\Theta X_a^\top\right)$$
- **Closed-Loop Causal Awareness:** Standard static DAG learners break under industrial PID feedback ($T_{\text{rx}} \to u_{\text{cool}} \to F_{\text{cool}} \to T_{\text{rx}}$). Engine 03 conditions on autoregressive histories and surviving parent sets across lags and flags feedback cycles explicitly rather than forcing invalid acyclic cuts.

---

## Verified Ground-Truth Benchmark (`v0.1`)

Evaluated by [`run_industrial_benchmark`](src/aether/benchmark/evaluator.py) against **JK-Plant-Sim** — a blinded 11-sensor, 4-subsystem nonlinear thermal-fluid process plant with active PI cooling feedback and 4 injected physical fault mechanisms (`seed=42`, `n_steps=820`, `reference_end_idx=520`, `fault_start_step=560`):

| Scenario (Blinded Discovery) | Selected World Model | Held-Out $R^2$ | Causal F1 | Anomaly F1 | Detection Delay | True $\rightarrow$ Diagnosed Fault | Top EIG (nats) | Audit |
|---|---|---:|---:|---:|---:|---|---:|---|
| `healthy_baseline` | `BayesianStateSpace` | `0.934` | `0.828` | `1.000` | — | `nominal -> none` | `3.07` | `validated` |
| `sensor_drift` | `BayesianStateSpace` | `0.934` | `0.828` | `0.978` | `11` steps | `sensor_drift -> sensor_drift` | `4.49` | `validated` |
| `equipment_degradation` | `BayesianStateSpace` | `0.934` | `0.828` | `0.980` | `10` steps | `equipment_degradation -> equipment_degradation` | `7.13` | `validated` |
| `operating_regime_shift` | `BayesianStateSpace` | `0.934` | `0.828` | `1.000` | `0` steps | `operating_regime_shift -> operating_regime_shift` | `3.54` | `validated` |
| `structural_coupling_change` | `BayesianStateSpace` | `0.934` | `0.828` | `1.000` | `0` steps | `structural_coupling_change -> structural_coupling_change` | `5.15` | `validated` |

- **Mean Causal F1:** `0.828` | **Mean Anomaly F1:** `0.990` | **Fault Hypothesis Accuracy:** `100.0%` | **Mean $R^2$:** `0.934` | **Knowledge Rollback:** Verified
- **Pure NumPy/SciPy Scientific Core:** Regression, Empirical Bayes inference, Isolation Forest, Mahalanobis covariance, mutual information, and ARI scoring are implemented natively in pure NumPy/SciPy to avoid platform C-extension DLL restrictions and guarantee inspectable math.

---

## Industrial Safety Boundary

- **External Read-Only Enforcement:** [`ReadOnlyOpcUaAdapter`](src/aether/integrations/industrial_readonly.py), [`ReadOnlyThingsBoardAdapter`](src/aether/integrations/industrial_readonly.py), and [`CsvTimeSeriesAdapter`](src/aether/integrations/csv_parquet.py) enforce `read_only=True`; any attempt to invoke tag writes or setpoint updates raises `ReadOnlyViolationError`.
- **Experimentation Isolation:** Active perturbations (`ExperimentMode.SANDBOX_PERTURBATION`) are blocked unless connected explicitly to an isolated simulator with `allow_sandbox_perturbations=True`.
- **Verification Before Promotion:** [`KnowledgeStore.promote`](src/aether/knowledge/versioning.py) refuses to promote any discovery whose `AuditReport` status is `REJECTED` (such as underpowered sample sizes or uncalibrated models), raising `VerificationError`.

---

## Repository Structure

```text
├── docs/
│   └── architecture.md              # System & mathematical specification (ADR-001)
├── src/aether/
│   ├── core/                        # Domain-agnostic types, ports, config, event bus, orchestration & LongGraph adapter
│   ├── discovery/                   # Engine 01: Ingestion, profiling, mutual info, entity resolution
│   ├── world_model/                 # Engine 02: VARX, BayesianStateSpace, NARX, model selection, graph queries
│   ├── scientific_engines/          # Engines 03–07: Causal MCI, anomalies, hypotheses, EIG, counterfactuals
│   ├── verification/                # Independent 5-check VerificationGate & AuditReport
│   ├── knowledge/                   # Engine 08: PSI/RMSE drift monitor, SQLite/JSON versioning & rollback
│   ├── environments/industrial_plant/ # JK-Plant-Sim nonlinear closed-loop simulator & hidden ground truth
│   ├── integrations/                # Read-only CSV, OPC-UA, and ThingsBoard connector boundaries
│   ├── benchmark/                   # 5-scenario ground-truth benchmark evaluator
│   ├── api/                         # FastAPI REST endpoints
│   └── cli.py                       # Typer + Rich CLI (`python -m aether ...`)
├── dashboard/                       # React 18 + TypeScript + Vite interactive Discovery Console
└── tests/                           # Unit & integration test suite
```

---

## Scope: Implemented (`v0.1`) vs. 24-Week Roadmap

To maintain strict transparency between working software and planned production extensions:

- **Implemented & Verified in `v0.1`:** All 8 closed-loop scientific engines, pure-Python/NumPy/SciPy statistical & Bayesian algorithms, `LongGraphOrchestratorAdapter` node registry, `JK-Plant-Sim` closed-loop simulator, 5-scenario ground-truth benchmark, FastAPI server, React + TypeScript console, SQLite + JSON versioned knowledge store with rollback, and read-only connector boundaries.
- **Planned Roadmap (Phases 5–7 Infrastructure Scale-Out):** Live network transport clients for `opcua` / `ThingsBoard` brokers, distributed backends (`TimescaleDB`, `Neo4j`, `Redis Streams`, `MLflow`, `Qdrant`) behind the existing [`ports.py`](src/aether/core/ports.py) storage protocols, LLM-assisted natural-language reporting layered strictly over verified `InvestigationReport` payloads, and multi-site Docker deployment.

---

## Quick Start

### 1. Python Environment & Verification
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .

# Run full unit & API integration tests
pytest -v

# Run 5-scenario ground-truth scientific benchmark
python -m aether benchmark

# Run single investigation from CLI
python -m aether investigate --scenario equipment_degradation
```

### 2. FastAPI Backend & React Discovery Console
```powershell
# Terminal 1: Start API server
python -m aether serve --port 8000

# Terminal 2: Start React + TypeScript UI
cd dashboard
npm install
npm run dev
```

> **Windows Path Tip:** If cloning into a directory whose path contains `&`, Windows `cmd.exe` splits `.cmd` shims. Invoke Vite/TypeScript via `node` directly from the repo root:
> `node dashboard/node_modules/vite/bin/vite.js dashboard --port 5173`
