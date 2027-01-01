"""Preserve downlink.<module> imports and python -m entry points after grouping.
Folders are search paths, not additional package names. No import starts a job.
"""
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent
_MODULE_DIRS = ('01_model', '02_learning', '03_experiments', '04_reliability', '05_runtime', '06_checks', '90_history')
__path__.extend(str(_ROOT / folder) for folder in _MODULE_DIRS)
