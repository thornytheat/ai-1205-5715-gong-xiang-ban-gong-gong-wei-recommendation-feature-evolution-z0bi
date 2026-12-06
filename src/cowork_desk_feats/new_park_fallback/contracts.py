"""Contracts for new coworking campus cold-start similarity bridge and OOD rejection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CampusAmenityProfile:
    """Physical and amenity feature profile of a coworking park."""

    park_id: str
    city: str
    cbd_tier: float
    metro_walk_min: float
    total_desks: int
    warm_bookings: int
    historical_ctr: float
    hot_desk_occupancy_ratio: float
    phone_booth_density: float
    monitor_4k_ratio: float
    fiber_bandwidth_log_score: float
    private_suite_ratio: float

    def feature_vector(self) -> tuple[float, ...]:
        return (
            float(self.cbd_tier),
            float(self.metro_walk_min),
            float(self.hot_desk_occupancy_ratio),
            float(self.phone_booth_density),
            float(self.monitor_4k_ratio),
            float(self.fiber_bandwidth_log_score),
            float(self.private_suite_ratio),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CampusAmenityProfile:
        return cls(
            park_id=str(raw["park_id"]),
            city=str(raw.get("city", "Unknown")),
            cbd_tier=float(raw.get("cbd_tier", 2.0)),
            metro_walk_min=float(raw.get("metro_walk_min", 6.0)),
            total_desks=int(raw.get("total_desks", 200)),
            warm_bookings=int(raw.get("warm_bookings", 0)),
            historical_ctr=float(raw.get("historical_ctr", 0.0)),
            hot_desk_occupancy_ratio=float(raw.get("hot_desk_occupancy_ratio", 0.5)),
            phone_booth_density=float(raw.get("phone_booth_density", 0.04)),
            monitor_4k_ratio=float(raw.get("monitor_4k_ratio", 0.5)),
            fiber_bandwidth_log_score=float(raw.get("fiber_bandwidth_log_score", 0.95)),
            private_suite_ratio=float(raw.get("private_suite_ratio", 0.3)),
        )


@dataclass(frozen=True)
class AnchorMatch:
    """Weighted mature anchor campus selected for a cold-start park."""

    anchor_park_id: str
    raw_cosine_similarity: float
    calibrated_weight: float
    anchor_ctr: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ColdParkFallbackDecision:
    """Cold-start fallback CTR, calibrated confidence, and OOD rejection decision."""

    park_id: str
    generation_id: str
    fallback_tier: str
    estimated_ctr: float
    raw_confidence: float
    calibrated_confidence: float
    ood_distance: float
    is_ood: bool
    reason_code: str
    anchors: tuple[AnchorMatch, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "park_id": self.park_id,
            "generation_id": self.generation_id,
            "fallback_tier": self.fallback_tier,
            "estimated_ctr": self.estimated_ctr,
            "raw_confidence": self.raw_confidence,
            "calibrated_confidence": self.calibrated_confidence,
            "ood_distance": self.ood_distance,
            "is_ood": self.is_ood,
            "reason_code": self.reason_code,
            "anchors": [a.to_dict() for a in self.anchors],
        }


@dataclass(frozen=True)
class MatureAnchorIndex:
    """Cached mature campus reference statistics keyed by view generation."""

    generation_id: str
    generation_hash: str
    cache_key: str
    cache_hit: bool
    centroid_mean: tuple[float, ...]
    centroid_std: tuple[float, ...]
    global_prior_ctr: float
    anchors: tuple[CampusAmenityProfile, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "generation_hash": self.generation_hash,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "centroid_mean": list(self.centroid_mean),
            "centroid_std": list(self.centroid_std),
            "global_prior_ctr": self.global_prior_ctr,
            "anchors": [a.to_dict() for a in self.anchors],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], cache_hit: bool = True) -> MatureAnchorIndex:
        return cls(
            generation_id=str(raw["generation_id"]),
            generation_hash=str(raw["generation_hash"]),
            cache_key=str(raw["cache_key"]),
            cache_hit=cache_hit,
            centroid_mean=tuple(float(x) for x in raw["centroid_mean"]),
            centroid_std=tuple(float(x) for x in raw["centroid_std"]),
            global_prior_ctr=float(raw["global_prior_ctr"]),
            anchors=tuple(CampusAmenityProfile.from_dict(a) for a in raw["anchors"]),
        )
