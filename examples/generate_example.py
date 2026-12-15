"""Genera dos CSVs de ejemplo con anomalías conocidas.

Uso:
    python examples/generate_example.py

Crea:
    - ventas_ejemplo.csv    Serie realista con tendencia + estacionalidad
                            semanal. Aquí MAD se queda corto y STL brilla.
    - sensor_ejemplo.csv    Serie casi estacionaria con outliers claros.
                            Aquí MAD funciona bien como baseline.

Los dos ejemplos ilustran el punto pedagógico del proyecto: qué método
elegir depende de la forma de la serie.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd


def generate_ventas() -> pd.DataFrame:
    """Ventas diarias con tendencia + estacionalidad semanal + anomalías."""
    rng = np.random.default_rng(42)
    n = 180
    dates = pd.date_range("2026-01-01", periods=n, freq="D")

    trend = np.linspace(80, 130, n)                            # temporada alcista
    seasonal = 15 * np.sin(2 * np.pi * (np.arange(n) - 2) / 7) # ciclo semanal
    noise = rng.normal(0, 4, n)

    values = trend + seasonal + noise

    # Anomalías fuertes: MAD debería atrapar 2-3 con default; STL las 4.
    values[45]  += 90   # promo sorpresa en día laborable
    values[100] -= 80   # rotura de stock grave
    values[155] += 75   # Black Friday
    values[170] -= 45   # incidencia parcial — la "sutil": la que MAD dejará escapar
                        # porque coincide con día bajo de la semana

    return pd.DataFrame({"fecha": dates, "ventas": np.round(values, 2)})


def generate_sensor() -> pd.DataFrame:
    """Temperatura de un sensor: serie plana con outliers claros — dominio MAD."""
    rng = np.random.default_rng(11)
    n = 300
    timestamps = pd.date_range("2026-01-01 00:00", periods=n, freq="h")

    # Serie plana en 22°C ± 0.5°C
    values = 22.0 + rng.normal(0, 0.5, n)

    # Picos de sensor: valores absurdos por lecturas defectuosas
    values[60]  = 35.0  # subida imposible en una hora
    values[130] =  8.0  # caída absurda
    values[210] = 40.0  # pico extremo
    values[280] =  5.0

    return pd.DataFrame({"timestamp": timestamps, "temperatura": np.round(values, 2)})


if __name__ == "__main__":
    out_dir = Path(__file__).parent

    df_ventas = generate_ventas()
    ventas_path = out_dir / "ventas_ejemplo.csv"
    df_ventas.to_csv(ventas_path, index=False)
    print(f"✓ {ventas_path.name} — {len(df_ventas)} filas, "
          "anomalías en índices 45, 100, 155, 170")
    print("  MAD atrapará las 3 fuertes; la sutil (170) requiere STL.")

    df_sensor = generate_sensor()
    sensor_path = out_dir / "sensor_ejemplo.csv"
    df_sensor.to_csv(sensor_path, index=False)
    print(f"✓ {sensor_path.name} — {len(df_sensor)} filas, "
          "anomalías en índices 60, 130, 210, 280")
    print("  Serie plana: MAD las atrapa todas sin problema.")
