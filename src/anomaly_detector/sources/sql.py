"""Fuente SQL — Firebird, PostgreSQL, SQLite... con manejo dual de driver.

Requiere el extra [sql]:
    pip install "anomaly-detector[sql]"

URLs típicas:
    sqlite:///path/to/db.sqlite
    postgresql://user:pass@host/db
    firebird+firebird://user:password@localhost:3050/C:/path/to/database.fdb

Diseño:
    - Firebird se conecta con `firebirdsql` directo (driver puro Python,
      no requiere fbclient.dll instalado en el sistema). Es el mismo
      driver que usa dbwhisperer.
    - Cualquier otro motor (SQLite, PostgreSQL, MySQL...) va vía SQLAlchemy.
    - `from_env()` construye la fuente leyendo variables de entorno —
      evita meter credenciales en la línea de comandos.

Seguridad:
    - Nunca metas credenciales en la línea de comandos: van en .env,
      que ya está en .gitignore.
    - Usa parámetros con `params` si necesitas filtros dinámicos, no
      concatenación de strings.
"""

from __future__ import annotations
import os
from typing import Any
from urllib.parse import urlparse, unquote

import pandas as pd

from ..core.series import normalize_series
from .base import DataSource


class SQLSourceError(RuntimeError):
    """Error específico de configuración o ejecución de la fuente SQL."""


class SQLSource(DataSource):
    """Lee una serie temporal desde una BBDD SQL vía SQLAlchemy.

    Args:
        connection_url: URL de SQLAlchemy.
        query: SELECT que devuelve dos columnas: timestamp y valor.
        timestamp_column: nombre de la columna timestamp en el resultado.
        value_column: nombre de la columna valor en el resultado.
        params: parámetros para el binding de la query (opcional).
    """

    def __init__(
        self,
        connection_url: str,
        query: str,
        timestamp_column: str,
        value_column: str,
        params: dict[str, Any] | None = None,
        fill_gaps_with: float | None = None,
    ):
        """
        Args:
            fill_gaps_with: si no es None, reindexa la serie a frecuencia
                diaria y rellena los huecos con este valor. Útil cuando
                un día sin datos significa "cero actividad" (retail,
                sensores que solo publican cuando hay evento), no
                "dato faltante".
        """
        self.connection_url = connection_url
        self.query = query
        self.timestamp_column = timestamp_column
        self.value_column = value_column
        self.params = params or {}
        self.fill_gaps_with = fill_gaps_with

    @classmethod
    def from_env(
        cls,
        env_prefix: str = "ANOMALY_",
        fill_gaps_with: float | None = None,
    ) -> SQLSource:
        """Construye la fuente leyendo variables de entorno.

        Espera:
            ANOMALY_DB_URL              — connection string SQLAlchemy
            ANOMALY_SQL_QUERY           — SELECT con dos columnas
            ANOMALY_SQL_TIMESTAMP_COL   — nombre col timestamp (default: primera)
            ANOMALY_SQL_VALUE_COL       — nombre col valor (default: segunda)

        Args:
            fill_gaps_with: si se pasa, reindexa a diario y rellena huecos
                con este valor (típicamente 0 para retail / conteos).

        Lanza SQLSourceError si falta alguna obligatoria.
        """
        url = os.getenv(f"{env_prefix}DB_URL")
        query = os.getenv(f"{env_prefix}SQL_QUERY")
        ts_col = os.getenv(f"{env_prefix}SQL_TIMESTAMP_COL", "fecha")
        val_col = os.getenv(f"{env_prefix}SQL_VALUE_COL", "valor")

        missing = [
            name for name, val in
            [(f"{env_prefix}DB_URL", url), (f"{env_prefix}SQL_QUERY", query)]
            if not val
        ]
        if missing:
            raise SQLSourceError(
                f"Faltan variables de entorno obligatorias: {', '.join(missing)}. "
                "¿Está cargado el .env? Copia .env.example a .env y ajústalo."
            )

        return cls(
            connection_url=url,          # type: ignore[arg-type]
            query=query,                 # type: ignore[arg-type]
            timestamp_column=ts_col,
            value_column=val_col,
            fill_gaps_with=fill_gaps_with,
        )

    def _is_firebird(self) -> bool:
        """¿La URL apunta a un Firebird?"""
        return urlparse(self.connection_url).scheme.lower().startswith("firebird")

    def load(self) -> pd.Series:
        try:
            df = self._load_firebird() if self._is_firebird() else self._load_sqlalchemy()
        except SQLSourceError:
            raise
        except Exception as e:
            raise SQLSourceError(
                f"Error ejecutando la query contra {self._safe_url()}: {e}"
            ) from e

        # Validación: las columnas esperadas están en el resultado.
        # Firebird devuelve nombres en mayúsculas por defecto — normalizamos
        # comparando en minúsculas y remapeando si hace falta.
        col_map = {c.lower(): c for c in df.columns}
        for wanted in (self.timestamp_column, self.value_column):
            if wanted not in df.columns and wanted.lower() not in col_map:
                raise SQLSourceError(
                    f"La columna '{wanted}' no está en el resultado de la query. "
                    f"Columnas devueltas: {list(df.columns)}. "
                    "Ajusta ANOMALY_SQL_TIMESTAMP_COL / ANOMALY_SQL_VALUE_COL "
                    "en el .env, o usa alias en la query (SELECT ... AS fecha)."
                )
        ts_col = self.timestamp_column if self.timestamp_column in df.columns \
            else col_map[self.timestamp_column.lower()]
        val_col = self.value_column if self.value_column in df.columns \
            else col_map[self.value_column.lower()]

        if df.empty:
            raise SQLSourceError(
                "La query no devolvió filas. Revisa el rango de fechas o los "
                "filtros — no hay serie que analizar."
            )

        timestamps = pd.to_datetime(df[ts_col])
        series = pd.Series(
            df[val_col].values,
            index=timestamps,
            name=self.value_column,
        )
        series = normalize_series(series)

        # Relleno de huecos: reindexamos a frecuencia diaria y rellenamos.
        # Ojo con la semántica — solo tiene sentido si el valor por defecto
        # representa "no pasó nada" (ventas = 0), no "no lo sé" (temperatura).
        if self.fill_gaps_with is not None:
            full_index = pd.date_range(series.index.min(), series.index.max(), freq="D")
            series = series.reindex(full_index).fillna(self.fill_gaps_with)
            series.name = self.value_column

        return series

    def _load_firebird(self) -> pd.DataFrame:
        """Conecta con firebirdsql (puro Python) y ejecuta la query."""
        try:
            import firebirdsql  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(
                "firebirdsql no está instalado. "
                "Ejecuta: pip install firebirdsql"
            ) from e

        parsed = urlparse(self.connection_url)
        if not parsed.username or not parsed.password:
            raise SQLSourceError(
                "La URL de Firebird debe incluir usuario y contraseña: "
                "firebird+firebird://user:password@host:port/ruta/a/la/bbdd.fdb"
            )
        # Windows: la ruta viene con leading slash extra ("/C:/path/to/database.fdb")
        # y con `:` codificado como %3A. Lo limpiamos.
        db_path = unquote(parsed.path).lstrip("/")

        conn = firebirdsql.connect(
            host=parsed.hostname or "localhost",
            port=parsed.port or 3050,
            database=db_path,
            user=unquote(parsed.username),
            password=unquote(parsed.password),
            charset="UTF8",
        )
        try:
            cursor = conn.cursor()
            cursor.execute(self.query)
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
        finally:
            conn.close()

        return pd.DataFrame(rows, columns=columns)

    def _load_sqlalchemy(self) -> pd.DataFrame:
        """Conecta con SQLAlchemy (para SQLite, Postgres, MySQL, etc.)."""
        try:
            from sqlalchemy import create_engine, text  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(
                "El extra [sql] no está instalado. "
                "Instala con: pip install 'anomaly-detector[sql]'"
            ) from e

        engine = create_engine(self.connection_url)
        with engine.connect() as conn:
            return pd.read_sql(text(self.query), conn, params=self.params)

    def _safe_url(self) -> str:
        """URL con la password enmascarada, para logs/errores."""
        try:
            parsed = urlparse(self.connection_url)
            if parsed.password:
                netloc = parsed.netloc.replace(parsed.password, "***")
                return parsed._replace(netloc=netloc).geturl()
            return self.connection_url
        except Exception:
            return "<url oculta>"
