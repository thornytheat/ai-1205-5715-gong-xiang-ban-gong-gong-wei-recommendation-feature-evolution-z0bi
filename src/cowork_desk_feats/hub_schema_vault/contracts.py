"""Public contracts for feature-view generation registry and cross-generation bridging."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FeatureSlotSpec:
    """Explicit schema contract for a single coworking ranking feature slot."""

    name: str
    dtype: str = "float64"
    default_value: float = 0.0
    unit: str = "ratio"
    min_value: float | None = None
    max_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FeatureSlotSpec:
        return cls(
            name=str(raw["name"]),
            dtype=str(raw.get("dtype", "float64")),
            default_value=float(raw.get("default_value", 0.0)),
            unit=str(raw.get("unit", "ratio")),
            min_value=float(raw["min_value"]) if raw.get("min_value") is not None else None,
            max_value=float(raw["max_value"]) if raw.get("max_value") is not None else None,
        )


@dataclass(frozen=True)
class BridgeTransformRule:
    """Cross-generation feature transformation rule mapping legacy slots to target slots."""

    source_slot: str
    target_slot: str
    transform: str = "affine"
    scale: float = 1.0
    offset: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BridgeTransformRule:
        return cls(
            source_slot=str(raw["source_slot"]),
            target_slot=str(raw["target_slot"]),
            transform=str(raw.get("transform", "affine")),
            scale=float(raw.get("scale", 1.0)),
            offset=float(raw.get("offset", 0.0)),
        )


@dataclass(frozen=True)
class FeatureViewGeneration:
    """Versioned coworking feature-view definition with half-open effective window."""

    generation_id: str
    view_family: str
    schema_version: int
    effective_from: str
    effective_until: str | None = None
    parent_generation_id: str | None = None
    slots: tuple[FeatureSlotSpec, ...] = ()
    bridge_rules: tuple[BridgeTransformRule, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "view_family": self.view_family,
            "schema_version": self.schema_version,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "parent_generation_id": self.parent_generation_id,
            "slots": [s.to_dict() for s in self.slots],
            "bridge_rules": [r.to_dict() for r in self.bridge_rules],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FeatureViewGeneration:
        return cls(
            generation_id=str(raw["generation_id"]),
            view_family=str(raw.get("view_family", "cowork_desk_rank")),
            schema_version=int(raw["schema_version"]),
            effective_from=str(raw["effective_from"]),
            effective_until=str(raw["effective_until"]) if raw.get("effective_until") is not None else None,
            parent_generation_id=(
                str(raw["parent_generation_id"]) if raw.get("parent_generation_id") is not None else None
            ),
            slots=tuple(FeatureSlotSpec.from_dict(s) for s in raw.get("slots", ())),
            bridge_rules=tuple(BridgeTransformRule.from_dict(r) for r in raw.get("bridge_rules", ())),
        )


@dataclass(frozen=True)
class WindowConflictReport:
    """Diagnostic details when two view generations share an overlapping [start, end) window."""

    has_conflict: bool
    reason_code: str
    existing_generation_id: str | None = None
    candidate_generation_id: str | None = None
    overlap_interval: tuple[str, str | None] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ViewActivationReceipt:
    """Persisted WAL receipt returned after switching or rolling back a view generation."""

    view_family: str
    active_generation_id: str
    previous_generation_id: str | None
    generation_hash: str
    optimistic_ver: int
    invalidated_cache_count: int
    reason_code: str
    updated_at: str
    retained_cache_count: int = 0
    foreign_untouched_count: int = 0
    coexisting_generations: tuple[str, ...] = field(default_factory=tuple)
    retained_generation_ids: tuple[str, ...] = field(default_factory=tuple)
    drained_generation_ids: tuple[str, ...] = field(default_factory=tuple)
    capped_out_generation_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_family": self.view_family,
            "active_generation_id": self.active_generation_id,
            "previous_generation_id": self.previous_generation_id,
            "generation_hash": self.generation_hash,
            "optimistic_ver": self.optimistic_ver,
            "invalidated_cache_count": self.invalidated_cache_count,
            "reason_code": self.reason_code,
            "updated_at": self.updated_at,
            "retained_cache_count": self.retained_cache_count,
            "foreign_untouched_count": self.foreign_untouched_count,
            "coexisting_generations": list(self.coexisting_generations),
            "retained_generation_ids": list(self.retained_generation_ids),
            "drained_generation_ids": list(self.drained_generation_ids),
            "capped_out_generation_ids": list(self.capped_out_generation_ids),
        }


@dataclass(frozen=True)
class BridgedFeatureFrame:
    """Output of cross-generation feature bridging onto target schema slots."""

    target_generation_id: str
    source_generation_id: str
    values: dict[str, float]
    applied_rules: tuple[str, ...] = ()
    missing_slots: tuple[str, ...] = ()
    reason_code: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationSummary:
    """Lightweight view metadata exposed to downstream modules and HTTP APIs."""

    view_family: str
    generation_id: str
    schema_version: int
    effective_from: str
    effective_until: str | None
    generation_hash: str
    optimistic_ver: int
    slot_names: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
