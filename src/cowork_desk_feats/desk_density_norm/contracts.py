"""Contracts for Welford desk-density normalization and generation-keyed scaler cache."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class OccupancyObservation:
    """Single coworking park desk/suite occupancy or spatial density measurement."""

    park_id: str
    metric_name: str
    value: float
    desk_type: str = "hot_desk"
    observed_ts: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OccupancyObservation:
        metric = raw.get("metric_name") or raw.get("metric") or "hot_desk_occupancy_ratio"
        return cls(
            park_id=str(raw["park_id"]),
            metric_name=str(metric),
            value=float(raw["value"]),
            desk_type=str(raw.get("desk_type", "hot_desk")),
            observed_ts=str(raw.get("observed_ts", "")),
        )


@dataclass(frozen=True)
class MetricWelfordStats:
    """Numerically stable summary statistics for a single density metric."""

    metric_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_safe: float
    is_zero_variance: bool
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MetricWelfordStats:
        return cls(
            metric_name=str(raw["metric_name"]),
            count=int(raw["count"]),
            mean=float(raw["mean"]),
            m2=float(raw["m2"]),
            variance=float(raw["variance"]),
            std_safe=float(raw["std_safe"]),
            is_zero_variance=bool(raw["is_zero_variance"]),
            reason_code=str(raw["reason_code"]),
        )


@dataclass(frozen=True)
class NormalizedDensityRow:
    """Normalized occupancy observation with zero-variance protection flag."""

    park_id: str
    metric_name: str
    raw_value: float
    z_score: float
    generation_id: str
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DensityNormReport:
    """Batch normalization output with cache provenance and diagnostic flags."""

    generation_id: str
    generation_hash: str
    cache_key: str
    cache_hit: bool
    stats_by_metric: dict[str, MetricWelfordStats]
    normalized_rows: tuple[NormalizedDensityRow, ...] = field(default_factory=tuple)
    collapsed_metrics: tuple[str, ...] = field(default_factory=tuple)
    cache_write_rejected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "generation_hash": self.generation_hash,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "stats_by_metric": {k: v.to_dict() for k, v in self.stats_by_metric.items()},
            "normalized_rows": [r.to_dict() for r in self.normalized_rows],
            "collapsed_metrics": list(self.collapsed_metrics),
            "cache_write_rejected": self.cache_write_rejected,
        }
