"""anomaly-detector — detector estadístico de anomalías en series temporales."""

__version__ = "0.1.0"

from .core.result import Anomaly, DetectionResult
from .core.series import load_series_from_csv
from .detectors.iforest import IForestDetector
from .detectors.mad import MADDetector
from .detectors.stl import STLDetector

__all__ = [
    "Anomaly",
    "DetectionResult",
    "IForestDetector",
    "load_series_from_csv",
    "MADDetector",
    "STLDetector",
    "__version__",
]
