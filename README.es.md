# anomaly-detector

*[English version](README.md)*

Detector estadístico de anomalías en series temporales. Explica **por qué** cada punto es una anomalía, no solo si lo es.

Consume una serie desde CSV o base de datos (SQLite, PostgreSQL, Firebird…), aplica métodos estadísticos robustos y devuelve los outliers con su explicación: cuánto se aleja el punto de lo esperado, qué componente de la serie (tendencia, estacionalidad o residuo) es responsable y con qué grado de certeza.

## Métodos

| Método | Cuándo usarlo |
|--------|---------------|
| **MAD** (Median Absolute Deviation) | Baseline robusta, series sin estacionalidad clara |
| **STL** (Seasonal-Trend decomposition using LOESS) | Series con tendencia y estacionalidad: el detector "estrella" |
| **Isolation Forest** | Paradigma no paramétrico (ML), para comparar con los métodos estadísticos |

La idea clave: STL quita primero la tendencia y la estacionalidad. El residuo que queda es aproximadamente simétrico alrededor de cero, así que ahí MAD sí cumple sus supuestos y detecta tanto subidas como bajadas.

El comando `compare` ejecuta varios métodos sobre la misma serie y mide cuánto coinciden (Jaccard). El **consenso** entre métodos con supuestos distintos es la señal más fuerte de que una anomalía es real.

## Instalación

```bash
pip install -e .                  # MAD y STL
pip install -e ".[iforest]"       # + Isolation Forest
pip install -e ".[sql]"           # + bases de datos
pip install -e ".[dev]"           # + tests
```

## Uso rápido

```bash
# STL sobre ventas con tendencia y estacionalidad semanal
anomaly-detector detect examples/ventas_ejemplo.csv -c ventas -t fecha -m stl

# MAD sobre un sensor (serie plana)
anomaly-detector detect examples/sensor_ejemplo.csv -c temperatura -t timestamp -m mad

# Comparar los tres métodos
anomaly-detector compare examples/ventas_ejemplo.csv -c ventas -t fecha --methods mad,stl,iforest

# Guardar las anomalías en otro CSV
anomaly-detector detect examples/ventas_ejemplo.csv -c ventas -t fecha -m stl -o anomalias.csv

# Desde una base de datos (configura antes el .env a partir de .env.example)
anomaly-detector detect-sql -m stl
```

Los CSV de ejemplo son **sintéticos**, con anomalías conocidas. Se regeneran con `python examples/generate_example.py`.

## Arquitectura

```
sources/   ← de dónde vienen los datos (CSV, SQL)
    │
    ▼
core/      ← modelo interno (pandas.Series normalizada) y resultado
    │
    ▼
detectors/ ← con qué método (MAD, STL, Isolation Forest)
    │
    ▼
report/    ← cómo se devuelve el resultado (CSV, Markdown)
```

Tres capas independientes, cada una con una interfaz mínima (`DataSource`, `Detector`, writer). Añadir un método o una fuente nueva es una clase nueva, no un rediseño.

## Roadmap

- [x] Detectores MAD, STL e Isolation Forest
- [x] CLI con `detect`, `detect-sql` y `compare`
- [ ] API FastAPI + frontend ligero para explorar la serie con las anomalías graficadas
- [ ] Prophet, para series con eventos y estacionalidad múltiple
- [ ] Informe estadístico automático con gráficos

## Licencia

Todos los derechos reservados. Escríbeme si quieres usarlo.
