"""Fuentes de datos: CSV y SQL (Firebird, PostgreSQL, SQLite...)."""

from .base import DataSource
from .csv import CSVSource

__all__ = ["DataSource", "CSVSource"]
