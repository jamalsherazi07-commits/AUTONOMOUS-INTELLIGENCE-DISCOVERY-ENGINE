"""Rich CLI for Project JK AETHER."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aether import __version__
from aether.benchmark.evaluator import run_industrial_benchmark
from aether.core.configuration import AetherConfig
from aether.core.orchestration import AetherInvestigationEngine
from aether.environments.industrial_plant.simulator import (
    FaultScenario,
    IndustrialPlantSimulator,
    PlantSimulationConfig,
)
from aether.integrations.csv_parquet import CsvTimeSeriesAdapter

app = typer.Typer(
    name="aether",
    help="Project JK AETHER — Autonomous Intelligence & Discovery Engine CLI",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Display JK AETHER version."""
    console.print(f"[bold cyan]JK AETHER[/bold cyan] v{__version__}")


@app.command()
def benchmark(seed: int = typer.Option(42, help="Random seed for plant simulation.")) -> None:
    """Run the 5-scenario ground-truth industrial benchmark across all 7 capabilities."""
    console.print(Panel.fit("[bold cyan]JK AETHER — Ground-Truth Scientific Benchmark[/bold cyan]"))
    report = run_industrial_benchmark(seed=seed)

    table = Table(title="Scenario Results (Blinded Discovery vs Ground Truth)")
    table.add_column("Scenario", style="cyan")
    table.add_column("World Model", style="green")
    table.add_column("R2")
    table.add_column("Causal F1")
    table.add_column("Anom F1")
    table.add_column("Delay")
    table.add_column("True / Predicted Fault")
    table.add_column("EIG (nats)")
    table.add_column("Audit")

    for s in report.scenarios:
        fault_str = (
            f"{s.true_fault_category} -> {s.predicted_fault_category} ({'OK' if s.hypothesis_correct else 'MISS'})"
            if s.true_fault_category
            else "nominal -> none"
        )
        table.add_row(
            s.scenario,
            s.world_model_selected,
            f"{s.world_model_r2:.3f}",
            f"{s.causal_edge_f1:.3f}",
            f"{s.anomaly_f1:.3f}",
            str(s.detection_delay_steps) if s.detection_delay_steps is not None else "-",
            fault_str,
            f"{s.top_eig_nats:.2f}",
            s.audit_status,
        )
    console.print(table)
    console.print(
        f"[bold]Summary:[/bold] Causal F1={report.mean_causal_f1:.3f} | "
        f"Anomaly F1={report.mean_anomaly_f1:.3f} | "
        f"Hypothesis Acc={report.hypothesis_accuracy:.1%} | "
        f"Mean R2={report.mean_world_model_r2:.3f} | "
        f"Rollback Verified={report.rollback_verified} | "
        f"PASSED={report.overall_passed}"
    )
    if not report.overall_passed:
        raise typer.Exit(code=1)


@app.command()
def investigate(
    scenario: FaultScenario = typer.Option(
        FaultScenario.SENSOR_DRIFT,
        help="Simulated plant scenario (used when --csv is omitted).",
    ),
    csv: Optional[Path] = typer.Option(None, help="Path to a CSV telemetry dataset."),
    output: Optional[Path] = typer.Option(None, help="Write JSON InvestigationReport to file."),
    seed: int = typer.Option(42, help="Random seed."),
) -> None:
    """Run a closed-loop AETHER investigation on a simulated plant or CSV file."""
    cfg = AetherConfig(random_seed=seed)
    engine = AetherInvestigationEngine(config=cfg)

    sim: IndustrialPlantSimulator | None = None
    if csv is not None:
        dataset = CsvTimeSeriesAdapter(csv).fetch_observations()
        ref_end = int(dataset.n_samples * 0.65)
    else:
        sim = IndustrialPlantSimulator(
            PlantSimulationConfig(scenario=scenario, seed=seed, include_metadata_hints=False)
        )
        dataset, _ = sim.simulate()
        ref_end = 520

    report = engine.run_investigation(
        dataset,
        reference_end_idx=ref_end,
        sandbox_simulator=sim,
        execute_top_experiment=sim is not None,
    )
    console.print(Panel(report.executive_summary, title="Executive Discovery Summary", style="green"))

    if report.hypotheses:
        h_table = Table(title="Competing Hypotheses")
        h_table.add_column("ID")
        h_table.add_column("Category")
        h_table.add_column("Posterior")
        h_table.add_column("Title")
        for h in report.hypotheses[:4]:
            h_table.add_row(h.hypothesis_id, h.category.value, f"{h.posterior_probability:.1%}", h.title)
        console.print(h_table)

    if output is not None:
        output.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
        console.print(f"Saved full report to {output}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
) -> None:
    """Launch the JK AETHER FastAPI server."""
    uvicorn.run("aether.api.app:app", host=host, port=port, reload=False)
