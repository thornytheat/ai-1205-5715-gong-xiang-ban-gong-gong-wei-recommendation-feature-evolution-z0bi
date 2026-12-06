"""Welford desk-density normalization subpackage."""

from cowork_desk_feats.desk_density_norm.contracts import (
    DensityNormReport,
    MetricWelfordStats,
    NormalizedDensityRow,
    OccupancyObservation,
)
from cowork_desk_feats.desk_density_norm.service import DeskDensityNormService

__all__ = [
    "DensityNormReport",
    "DeskDensityNormService",
    "MetricWelfordStats",
    "NormalizedDensityRow",
    "OccupancyObservation",
]
