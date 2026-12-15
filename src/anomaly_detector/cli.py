"""CLI del proyecto — construida con Typer + Rich."""

from __future__ import annotations
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from . import __version__
from .core.compare import ComparisonResult, compare_detectors
from .core.result import DetectionResult
from .detectors import get_detector
from .detectors.base import Detector
from .report.writer import write_csv
from .sources.csv import CSVSource
from .sources.sql import SQLSource, SQLSourceError

load_dotenv()

app = typer.Typer(
    name="anomaly-detector",
    help="Detector estadístico de anomalías en series temporales.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"anomaly-detector [bold cyan]{__version__}[/bold cyan]")
        raise typer.Exit()


@app.callback()
def _main(
    version: Optional[bool] = typer.Option(
        None, "--version", "-v",
        callback=_version_callback, is_eager=True,
    ),
) -> None:
    """Detector estadístico de anomalías en series temporales."""


def _run_detector(series, method, threshold, period, series_label, output):
    detector_kwargs: dict = {"threshold": threshold}
    if method == "stl" and period is not None:
        detector_kwargs["period"] = period
    try:
        detector = get_detector(method, **detector_kwargs)
    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)

    console.print(
        f"Ejecutando [bold cyan]{method.upper()}[/bold cyan] sobre "
        f"[italic]{series_label}[/italic] ({len(series)} puntos)…"
    )
    try:
        result = detector.detect(series)
    except NotImplementedError as e:
        console.print(f"[yellow]{e}[/yellow]")
        raise typer.Exit(code=2)
    except Exception as e:
        console.print(f"[bold red]Error en detección:[/bold red] {e}")
        raise typer.Exit(code=1)

    console.print()
    console.print(f"[bold]{result.summary()}[/bold]")

    if result.anomalies:
        table = Table(title="Top anomalías", show_lines=False)
        table.add_column("Timestamp", style="cyan")
        table.add_column("Valor", justify="right")
        table.add_column("Esperado", justify="right", style="dim")
        table.add_column("Score", justify="right", style="magenta")
        table.add_column("Componente", style="yellow")
        table.add_column("Explicación")
        top = sorted(result.anomalies, key=lambda a: a.score, reverse=True)[:10]
        for anom in top:
            table.add_row(
                str(anom.timestamp.date() if hasattr(anom.timestamp, "date") else anom.timestamp),
                f"{anom.value:.2f}",
                f"{anom.expected:.2f}" if anom.expected is not None else "—",
                f"{anom.score:.2f}",
                anom.component or "—",
                anom.explanation,
            )
        console.print(table)

    if output is not None:
        write_csv(result, output)
        console.print(f"\nEscritas a [bold green]{output}[/bold green]")
    return result


@app.command()
def detect(
    input_csv: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    column: str = typer.Option(..., "--column", "-c"),
    method: str = typer.Option("mad", "--method", "-m"),
    timestamp_column: str = typer.Option("timestamp", "--timestamp-column", "-t"),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
    threshold: float = typer.Option(3.5, "--threshold"),
    period: Optional[int] = typer.Option(None, "--period", "-p"),
) -> None:
    """Detecta anomalías en la columna --column de un CSV."""
    source = CSVSource(path=input_csv, timestamp_column=timestamp_column, value_column=column)
    try:
        series = source.load()
    except Exception as e:
        console.print(f"[bold red]Error cargando el CSV:[/bold red] {e}")
        raise typer.Exit(code=1)
    _run_detector(series, method, threshold, period, column, output)


@app.command("detect-sql")
def detect_sql(
    method: str = typer.Option("mad", "--method", "-m"),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
    threshold: float = typer.Option(3.5, "--threshold"),
    period: Optional[int] = typer.Option(None, "--period", "-p"),
    fill_gaps: Optional[float] = typer.Option(None, "--fill-gaps"),
) -> None:
    """Detecta anomalías leyendo la serie desde una BBDD SQL."""
    try:
        source = SQLSource.from_env(fill_gaps_with=fill_gaps)
    except SQLSourceError as e:
        console.print(f"[bold red]Configuración inválida:[/bold red] {e}")
        raise typer.Exit(code=1)
    console.print(f"Conectando a [dim]{source._safe_url()}[/dim] y ejecutando la query…")
    try:
        series = source.load()
    except SQLSourceError as e:
        console.print(f"[bold red]{e}[/bold red]")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[bold red]Error cargando de SQL:[/bold red] {e}")
        raise typer.Exit(code=1)
    label = source.value_column
    _run_detector(series, method, threshold, period, label, output)


def _build_detectors(methods_str, threshold, period, contamination):
    detectors = []
    for raw in methods_str.split(","):
        m = raw.strip().lower()
        if m == "mad":
            detectors.append(get_detector("mad", threshold=threshold))
        elif m == "stl":
            kwargs = {"threshold": threshold}
            if period is not None:
                kwargs["period"] = period
            detectors.append(get_detector("stl", **kwargs))
        elif m == "iforest":
            detectors.append(get_detector("iforest", contamination=contamination))
        elif not m:
            continue
        else:
            raise ValueError(f"Método desconocido: '{m}'. Disponibles: mad, stl, iforest.")
    if not detectors:
        raise ValueError("No se seleccionó ningún método.")
    return detectors


def _render_comparison(comparison):
    summary = Table(title="Resumen por método", show_lines=False)
    summary.add_column("Método", style="cyan bold")
    summary.add_column("Anomalías", justify="right")
    summary.add_column("Tasa", justify="right")
    for name, result in comparison.results.items():
        summary.add_row(name.upper(), str(len(result.anomalies)), f"{result.anomaly_rate:.2%}")
    console.print(summary)

    if len(comparison.results) >= 2:
        jm = comparison.jaccard_matrix()
        jt = Table(title="Acuerdo entre métodos (Jaccard)", show_lines=False)
        jt.add_column("", style="dim")
        for name in jm.columns:
            jt.add_column(name.upper(), justify="right")
        for name in jm.index:
            row = [name.upper()]
            for other in jm.columns:
                val = jm.loc[name, other]
                if name == other:
                    row.append(f"[dim]{val:.2f}[/dim]")
                else:
                    color = "green" if val > 0.5 else "yellow" if val > 0.2 else "red"
                    row.append(f"[{color}]{val:.2f}[/{color}]")
            jt.add_row(*row)
        console.print(jt)

    coverage = comparison.coverage_counts()
    if not coverage.empty:
        ct = Table(title="Distribución de consenso", show_lines=False)
        ct.add_column("Nº de métodos que lo detectan", style="cyan")
        ct.add_column("Nº de anomalías", justify="right")
        for n_methods, n_anomalies in coverage.items():
            ct.add_row(str(int(n_methods)), str(int(n_anomalies)))
        console.print(ct)

    n_methods = len(comparison.results)
    if n_methods >= 2:
        consensus = comparison.consensus_anomalies(min_methods=n_methods)
        if not consensus.empty:
            title = f"Anomalías detectadas por los {n_methods} métodos"
            ct = Table(title=title, show_lines=False)
            ct.add_column("Timestamp", style="cyan")
            ct.add_column("Valor", justify="right")
            for name in comparison.results:
                ct.add_column(f"{name.upper()} score", justify="right", style="magenta")
            for _, row in consensus.iterrows():
                ts = row["timestamp"]
                cells = [
                    str(ts.date() if hasattr(ts, "date") else ts),
                    f"{row['value']:.2f}" if pd.notna(row["value"]) else "—",
                ]
                for name in comparison.results:
                    s = row.get(f"{name}_score")
                    cells.append(f"{s:.2f}" if pd.notna(s) else "—")
                ct.add_row(*cells)
            console.print(ct)


@app.command()
def compare(
    input_csv: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    column: str = typer.Option(..., "--column", "-c"),
    methods: str = typer.Option("mad,stl,iforest", "--methods"),
    timestamp_column: str = typer.Option("timestamp", "--timestamp-column", "-t"),
    threshold: float = typer.Option(3.5, "--threshold"),
    period: Optional[int] = typer.Option(None, "--period", "-p"),
    contamination: float = typer.Option(0.05, "--contamination"),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
) -> None:
    """Compara varios detectores sobre la misma serie."""
    source = CSVSource(path=input_csv, timestamp_column=timestamp_column, value_column=column)
    try:
        series = source.load()
    except Exception as e:
        console.print(f"[bold red]Error cargando el CSV:[/bold red] {e}")
        raise typer.Exit(code=1)
    try:
        detectors = _build_detectors(methods, threshold, period, contamination)
    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)
    console.print(
        f"Comparando [bold cyan]{', '.join(d.name for d in detectors)}[/bold cyan] "
        f"sobre [italic]{column}[/italic] ({len(series)} puntos)…"
    )
    try:
        comparison = compare_detectors(series, detectors)
    except NotImplementedError as e:
        console.print(f"[yellow]{e}[/yellow]")
        raise typer.Exit(code=2)
    except Exception as e:
        console.print(f"[bold red]Error en comparativa:[/bold red] {e}")
        raise typer.Exit(code=1)
    console.print()
    _render_comparison(comparison)
    if output is not None:
        comparison.wide_table().to_csv(output, index=False)
        console.print(f"\nTabla comparativa escrita a [bold green]{output}[/bold green]")


if __name__ == "__main__":
    app()
