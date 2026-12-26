"""Physically grounded nonlinear closed-loop industrial plant simulator.

Models a 4-unit continuous process plant:
  1. Feed & Pumping (pump_speed, feed_flow, pump_current, feed_temp)
  2. Preheater Heat Exchanger (preheater_steam_valve, preheater_outlet_temp)
  3. CSTR Reactor with Closed-Loop PI Cooling (reactor_temp, coolant_valve_cmd,
     coolant_flow, reactor_pressure)
  4. Product Compressor (compressor_vibration)

Provides exact hidden ground-truth causal edges, subsystem clusters,
fault onset intervals, and safe sandboxed intervention execution for active
experimental design.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from aether.core.types import HypothesisCategory, SignalDataset


class FaultScenario(str, Enum):
    HEALTHY_BASELINE = "healthy_baseline"
    SENSOR_DRIFT = "sensor_drift"
    EQUIPMENT_DEGRADATION = "equipment_degradation"
    OPERATING_REGIME_SHIFT = "operating_regime_shift"
    STRUCTURAL_COUPLING_CHANGE = "structural_coupling_change"


class PlantSimulationConfig(BaseModel):
    n_steps: int = 800
    cadence_seconds: float = 10.0
    seed: int = 42
    scenario: FaultScenario = FaultScenario.HEALTHY_BASELINE
    fault_start_step: int = 560
    fault_magnitude: float = 1.0
    reactor_setpoint_c: float = 82.0
    include_metadata_hints: bool = False


class IndustrialPlantGroundTruth(BaseModel):
    """Exact underlying plant configuration hidden from AETHER during discovery."""

    scenario: FaultScenario
    true_fault_category: HypothesisCategory | None
    fault_start_step: int | None
    fault_end_step: int | None
    fault_affected_variables: list[str]
    true_subsystems: dict[str, list[str]]
    true_causal_edges: list[tuple[str, str, int]]
    closed_loop_cycles: list[list[str]]
    notes: str


class IndustrialPlantSimulator:
    """Discrete-time (10 s cadence) nonlinear dynamic plant with PI feedback control."""

    TRUE_SUBSYSTEMS: dict[str, list[str]] = {
        "feed_pump": ["pump_speed", "feed_flow", "pump_current", "feed_temp"],
        "preheater_hx": ["preheater_steam_valve", "preheater_outlet_temp"],
        "cstr_reactor": [
            "reactor_temp",
            "coolant_valve_cmd",
            "coolant_flow",
            "reactor_pressure",
        ],
        "product_compressor": ["compressor_vibration"],
    }

    TRUE_CAUSAL_EDGES: list[tuple[str, str, int]] = [
        ("pump_speed", "feed_flow", 1),
        ("pump_speed", "pump_current", 1),
        ("feed_flow", "pump_current", 1),
        ("reactor_pressure", "pump_current", 1),
        ("feed_temp", "preheater_outlet_temp", 1),
        ("preheater_steam_valve", "preheater_outlet_temp", 1),
        ("feed_flow", "preheater_outlet_temp", 1),
        ("preheater_outlet_temp", "reactor_temp", 1),
        ("feed_flow", "reactor_temp", 1),
        ("coolant_flow", "reactor_temp", 1),
        ("reactor_temp", "coolant_valve_cmd", 1),
        ("coolant_valve_cmd", "coolant_flow", 1),
        ("reactor_temp", "reactor_pressure", 1),
        ("feed_flow", "reactor_pressure", 1),
        ("reactor_pressure", "compressor_vibration", 1),
        ("feed_flow", "compressor_vibration", 1),
    ]

    UNITS: dict[str, str] = {
        "pump_speed": "rpm",
        "feed_flow": "m3/h",
        "pump_current": "A",
        "feed_temp": "C",
        "preheater_steam_valve": "%",
        "preheater_outlet_temp": "C",
        "coolant_valve_cmd": "%",
        "coolant_flow": "m3/h",
        "reactor_temp": "C",
        "reactor_pressure": "bar",
        "compressor_vibration": "mm/s",
    }

    def __init__(self, config: PlantSimulationConfig | None = None) -> None:
        self.config = config or PlantSimulationConfig()

    def simulate(
        self,
        external_interventions: dict[str, np.ndarray] | None = None,
    ) -> tuple[SignalDataset, IndustrialPlantGroundTruth]:
        """Run plant physics and return (blinded SignalDataset, hidden GroundTruth)."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        n = cfg.n_steps
        f_start = min(max(cfg.fault_start_step, 50), n - 20)

        # Allocate physical state arrays
        pump_speed = np.zeros(n)
        feed_flow = np.zeros(n)
        pump_current = np.zeros(n)
        feed_temp = np.zeros(n)
        steam_valve = np.zeros(n)
        preheat_temp = np.zeros(n)
        coolant_cmd = np.zeros(n)
        coolant_flow = np.zeros(n)
        reactor_temp = np.zeros(n)
        reactor_pressure = np.zeros(n)
        comp_vibration = np.zeros(n)

        # Initial steady operating state
        pump_speed[0] = 1450.0
        feed_flow[0] = 28.5
        feed_temp[0] = 25.0
        steam_valve[0] = 46.0
        preheat_temp[0] = 56.0
        coolant_cmd[0] = 52.0
        coolant_flow[0] = 24.0
        reactor_temp[0] = cfg.reactor_setpoint_c
        reactor_pressure[0] = 4.6
        pump_current[0] = 38.0
        comp_vibration[0] = 2.1

        integral_err = 0.0
        base_time = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        timestamps = [
            (base_time + timedelta(seconds=i * cfg.cadence_seconds)).isoformat()
            for i in range(n)
        ]

        # Exogenous excitation schedule (persistent excitation helps system ID)
        speed_driver = 1450.0 + 45.0 * np.sin(np.linspace(0, 6.0 * np.pi, n))
        # Periodic smooth valve transition & feed temperature excitation
        steam_driver = 46.0 + 5.5 * np.tanh(3.5 * np.sin(np.linspace(0, 5.0 * np.pi, n)))
        feed_temp_driver = 25.0 + 2.2 * np.sin(np.linspace(0, 3.5 * np.pi, n) + 0.7)

        if cfg.scenario == FaultScenario.OPERATING_REGIME_SHIFT:
            mag = cfg.fault_magnitude
            speed_driver[f_start:] += 260.0 * mag
            feed_temp_driver[f_start:] += 6.5 * mag
            steam_driver[f_start:] += 10.0 * mag

        interventions = external_interventions or {}

        for t in range(1, n):
            # Exogenous drivers + realistic sensor/process micro-excitation
            pump_speed[t] = (
                0.75 * pump_speed[t - 1]
                + 0.25 * speed_driver[t]
                + rng.normal(0.0, 6.0)
            )
            feed_temp[t] = (
                0.85 * feed_temp[t - 1]
                + 0.15 * feed_temp_driver[t]
                + rng.normal(0.0, 0.25)
            )
            steam_valve[t] = np.clip(
                0.72 * steam_valve[t - 1]
                + 0.28 * steam_driver[t]
                + rng.normal(0.0, 0.6),
                10.0,
                95.0,
            )

            # Optional sandbox interventions (override exogenous actuators)
            if "pump_speed" in interventions:
                pump_speed[t] += float(interventions["pump_speed"][t])
            if "preheater_steam_valve" in interventions:
                steam_valve[t] = np.clip(
                    steam_valve[t] + float(interventions["preheater_steam_valve"][t]),
                    5.0,
                    98.0,
                )
            if "feed_temp" in interventions:
                feed_temp[t] += float(interventions["feed_temp"][t])

            # 1. Feed flow follows pump speed with hydraulic inertia
            target_flow = 0.0195 * pump_speed[t - 1] + 0.2
            feed_flow[t] = (
                0.55 * feed_flow[t - 1]
                + 0.45 * target_flow
                + rng.normal(0.0, 0.22)
            )

            # 2. Preheater outlet temperature (first-order thermal balance)
            hx_gain = 0.72 * steam_valve[t - 1] - 0.34 * (feed_flow[t - 1] - 28.0)
            target_preheat = feed_temp[t - 1] + hx_gain
            preheat_temp[t] = (
                0.68 * preheat_temp[t - 1]
                + 0.32 * target_preheat
                + rng.normal(0.0, 0.22)
            )

            # 3. Cooling jacket fouling degradation modifier
            fouling_factor = 1.0
            if (
                cfg.scenario == FaultScenario.EQUIPMENT_DEGRADATION
                and t >= f_start
            ):
                progress = min(1.0, (t - f_start) / 90.0)
                fouling_factor = max(0.38, 1.0 - 0.52 * cfg.fault_magnitude * progress)

            # 4. CSTR Reactor energy balance
            exothermic_heat = 0.26 * feed_flow[t - 1]
            cooling_removal = 0.48 * fouling_factor * coolant_flow[t - 1]
            ambient_loss = 0.04 * (reactor_temp[t - 1] - 22.0)
            target_rx_temp = (
                0.42 * preheat_temp[t - 1]
                + 66.5
                + exothermic_heat
                - cooling_removal
                - ambient_loss
            )
            reactor_temp[t] = (
                0.66 * reactor_temp[t - 1]
                + 0.34 * target_rx_temp
                + rng.normal(0.0, 0.18)
            )

            # 5. Closed-loop PI cooling controller: reactor_temp -> coolant_valve_cmd
            err = reactor_temp[t - 1] - cfg.reactor_setpoint_c
            integral_err = np.clip(integral_err + 0.12 * err, -30.0, 30.0)
            pi_cmd = 52.0 + 3.8 * err + 0.65 * integral_err
            coolant_cmd[t] = float(
                np.clip(
                    0.50 * coolant_cmd[t - 1] + 0.50 * pi_cmd + rng.normal(0.0, 0.35),
                    5.0,
                    98.0,
                )
            )
            if "coolant_valve_cmd" in interventions:
                coolant_cmd[t] = float(
                    np.clip(
                        coolant_cmd[t] + float(interventions["coolant_valve_cmd"][t]),
                        5.0,
                        98.0,
                    )
                )

            # 6. Coolant flow valve response
            coolant_flow[t] = (
                0.52 * coolant_flow[t - 1]
                + 0.48 * (0.46 * coolant_cmd[t - 1])
                + rng.normal(0.0, 0.18)
            )

            # 7. Reactor pressure (thermal expansion + throughput load)
            coupling_leak = 0.0
            if (
                cfg.scenario == FaultScenario.STRUCTURAL_COUPLING_CHANGE
                and t >= f_start
            ):
                coupling_leak = 0.045 * cfg.fault_magnitude * feed_flow[t - 1]

            target_pressure = (
                1.05
                + 0.032 * reactor_temp[t - 1]
                + 0.058 * feed_flow[t - 1]
                - coupling_leak
            )
            reactor_pressure[t] = (
                0.60 * reactor_pressure[t - 1]
                + 0.40 * target_pressure
                + rng.normal(0.0, 0.012)
            )

            # 8. Pump electrical current (speed^1.3 + flow + backpressure)
            target_current = (
                10.5
                + 0.011 * pump_speed[t - 1]
                + 0.28 * feed_flow[t - 1]
                + 0.95 * reactor_pressure[t - 1]
            )
            pump_current[t] = (
                0.58 * pump_current[t - 1]
                + 0.42 * target_current
                + rng.normal(0.0, 0.18)
            )

            # 9. Product compressor vibration
            bearing_wear = 0.0
            vib_noise_scale = 0.018
            if (
                cfg.scenario == FaultScenario.EQUIPMENT_DEGRADATION
                and t >= f_start
            ):
                prog = min(1.0, (t - f_start) / 80.0)
                bearing_wear = 1.65 * cfg.fault_magnitude * prog
                vib_noise_scale = 0.018 + 0.16 * prog * cfg.fault_magnitude

            bypass_vib = 0.0
            if (
                cfg.scenario == FaultScenario.STRUCTURAL_COUPLING_CHANGE
                and t >= f_start
            ):
                bypass_vib = 0.055 * cfg.fault_magnitude * feed_flow[t - 1]

            target_vib = (
                0.35
                + 0.36 * reactor_pressure[t - 1]
                + 0.042 * feed_flow[t - 1]
                + bearing_wear
                + bypass_vib
            )
            comp_vibration[t] = (
                0.55 * comp_vibration[t - 1]
                + 0.45 * target_vib
                + rng.normal(0.0, vib_noise_scale)
            )

        # Measurement layer (sensor calibration drift happens AFTER physical state!)
        obs_preheat = preheat_temp.copy()
        if cfg.scenario == FaultScenario.SENSOR_DRIFT:
            drift_ramp = np.zeros(n)
            drift_ramp[f_start:] = (
                0.11 * cfg.fault_magnitude * np.arange(1, n - f_start + 1)
            )
            obs_preheat = obs_preheat + np.minimum(drift_ramp, 14.0 * cfg.fault_magnitude)

        df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "pump_speed": np.round(pump_speed, 4),
                "feed_flow": np.round(feed_flow, 4),
                "pump_current": np.round(pump_current, 4),
                "feed_temp": np.round(feed_temp, 4),
                "preheater_steam_valve": np.round(steam_valve, 4),
                "preheater_outlet_temp": np.round(obs_preheat, 4),
                "coolant_valve_cmd": np.round(coolant_cmd, 4),
                "coolant_flow": np.round(coolant_flow, 4),
                "reactor_temp": np.round(reactor_temp, 4),
                "reactor_pressure": np.round(reactor_pressure, 4),
                "compressor_vibration": np.round(comp_vibration, 4),
            }
        )

        control_vars = (
            ["pump_speed", "preheater_steam_valve", "coolant_valve_cmd"]
            if cfg.include_metadata_hints
            else []
        )

        dataset = SignalDataset(
            dataset_id=f"jk_plant_{cfg.scenario.value}_seed{cfg.seed}",
            dataframe=df,
            timestamp_col="timestamp",
            control_variables=control_vars,
            units=dict(self.UNITS) if cfg.include_metadata_hints else {},
            metadata={
                "source": "JK-Plant-Sim-v1",
                "scenario_blinded": True,
                "cadence_seconds": cfg.cadence_seconds,
            },
        )

        ground_truth = self._build_ground_truth(cfg, f_start, n)
        return dataset, ground_truth

    def _build_ground_truth(
        self,
        cfg: PlantSimulationConfig,
        f_start: int,
        n: int,
    ) -> IndustrialPlantGroundTruth:
        edges = list(self.TRUE_CAUSAL_EDGES)
        if cfg.scenario == FaultScenario.HEALTHY_BASELINE:
            return IndustrialPlantGroundTruth(
                scenario=cfg.scenario,
                true_fault_category=None,
                fault_start_step=None,
                fault_end_step=None,
                fault_affected_variables=[],
                true_subsystems=dict(self.TRUE_SUBSYSTEMS),
                true_causal_edges=edges,
                closed_loop_cycles=[
                    ["reactor_temp", "coolant_valve_cmd", "coolant_flow"]
                ],
                notes="Healthy multi-regime baseline with active PI cooling loop.",
            )

        mapping: dict[FaultScenario, tuple[HypothesisCategory, list[str], str]] = {
            FaultScenario.SENSOR_DRIFT: (
                HypothesisCategory.SENSOR_DRIFT,
                ["preheater_outlet_temp"],
                "Measurement-only positive drift on preheater_outlet_temp; physical reactor & upstream steam unchanged.",
            ),
            FaultScenario.EQUIPMENT_DEGRADATION: (
                HypothesisCategory.EQUIPMENT_DEGRADATION,
                [
                    "reactor_temp",
                    "coolant_valve_cmd",
                    "coolant_flow",
                    "compressor_vibration",
                ],
                "Simultaneous cooling jacket fouling (reduced UA) and compressor bearing wear.",
            ),
            FaultScenario.OPERATING_REGIME_SHIFT: (
                HypothesisCategory.OPERATING_REGIME_SHIFT,
                [
                    "pump_speed",
                    "feed_flow",
                    "feed_temp",
                    "preheater_steam_valve",
                    "reactor_pressure",
                ],
                "Exogenous throughput and feed temperature shift to a higher operating load.",
            ),
            FaultScenario.STRUCTURAL_COUPLING_CHANGE: (
                HypothesisCategory.STRUCTURAL_COUPLING_CHANGE,
                ["feed_flow", "reactor_pressure", "compressor_vibration"],
                "Novel bypass coupling between feed_flow, reactor_pressure drop, and compressor_vibration.",
            ),
        }
        cat, affected, notes = mapping[cfg.scenario]
        return IndustrialPlantGroundTruth(
            scenario=cfg.scenario,
            true_fault_category=cat,
            fault_start_step=f_start,
            fault_end_step=n - 1,
            fault_affected_variables=affected,
            true_subsystems=dict(self.TRUE_SUBSYSTEMS),
            true_causal_edges=edges,
            closed_loop_cycles=[["reactor_temp", "coolant_valve_cmd", "coolant_flow"]],
            notes=notes,
        )

    def run_sandbox_perturbation(
        self,
        perturbation_delta: dict[str, float],
        window_start: int = 420,
        duration_steps: int = 40,
    ) -> SignalDataset:
        """Execute an active perturbation inside the isolated simulator sandbox."""
        interventions: dict[str, np.ndarray] = {}
        end = min(self.config.n_steps, window_start + duration_steps)
        for var, delta in perturbation_delta.items():
            arr = np.zeros(self.config.n_steps)
            arr[window_start:end] = delta
            interventions[var] = arr
        dataset, _ = self.simulate(external_interventions=interventions)
        return dataset
