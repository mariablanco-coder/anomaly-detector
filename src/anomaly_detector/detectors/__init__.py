"""Detectores estadísticos y ML. Cada uno implementa la interfaz `Detector`."""

from .base import Detector
from .iforest import IForestDetector
from .mad import MADDetector
from .stl import STLDetector

__all__ = ["Detector", "IForestDetector", "MADDetector", "STLDetector"]


def get_detector(name: str, **kwargs: object) -> Detector:
    """Factory: crea un detector por su nombre corto."""
    registry: dict[str, type[Detector]] = {
        "mad": MADDetector,
        "stl": STLDetector,
        "iforest": IForestDetector,
    }
    if name not in registry:
        raise ValueError(
            f"Detector desconocido: '{name}'. Disponibles: {list(registry)}"
        )
    return registry[name](**kwargs)
