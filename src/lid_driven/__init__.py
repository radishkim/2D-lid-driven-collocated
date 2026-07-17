"""Collocated-grid lid-driven cavity solver."""

from .config import SimulationConfig
from .solver import run_simulation

__all__ = ["SimulationConfig", "run_simulation"]
