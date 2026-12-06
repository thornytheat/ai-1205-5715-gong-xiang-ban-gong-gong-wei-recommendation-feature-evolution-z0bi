"""Contracts for batch-invariant coworking desk vector packing and padded sequence masks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DeskFeatureInputRow:
    """Single candidate coworking desk/team ranking row prior to batch packing."""

    row_id: str
    park_id: str
    numeric_features: tuple[float, ...]
    amenity_tags: tuple[str, ...] = ()
    slot_mask: tuple[int, ...] = ()
    oof_conv_prior: float = 0.0
    cold_park_ctr: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "park_id": self.park_id,
            "numeric_features": list(self.numeric_features),
            "amenity_tags": list(self.amenity_tags),
            "slot_mask": list(self.slot_mask),
            "oof_conv_prior": self.oof_conv_prior,
            "cold_park_ctr": self.cold_park_ctr,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DeskFeatureInputRow:
        nums = tuple(float(x) for x in raw.get("numeric_features", ()))
        raw_mask = raw.get("slot_mask")
        if raw_mask is None:
            mask = tuple(1 for _ in nums)
        else:
            mask = tuple(1 if int(m) > 0 else 0 for m in raw_mask)
        return cls(
            row_id=str(raw["row_id"]),
            park_id=str(raw["park_id"]),
            numeric_features=nums,
            amenity_tags=tuple(str(t) for t in raw.get("amenity_tags", ())),
            slot_mask=mask,
            oof_conv_prior=float(raw.get("oof_conv_prior", 0.0)),
            cold_park_ctr=float(raw.get("cold_park_ctr", 0.0)),
        )


@dataclass(frozen=True)
class AssembledVectorRow:
    """Packed dense ranking feature vector for a single candidate row."""

    row_id: str
    park_id: str
    dense_vector: tuple[float, ...]
    valid_seq_len: int
    padded_seq_len: int
    seq_mask: tuple[int, ...]
    vector_norm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AssembledBatchPacket:
    """Complete assembled batch with cache provenance and invariance diagnostics."""

    generation_id: str
    generation_hash: str
    cache_key: str
    cache_hit: bool
    batch_size: int
    padded_seq_len: int
    output_dim: int
    rows: tuple[AssembledVectorRow, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "generation_hash": self.generation_hash,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "batch_size": self.batch_size,
            "padded_seq_len": self.padded_seq_len,
            "output_dim": self.output_dim,
            "rows": [r.to_dict() for r in self.rows],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], cache_hit: bool = True) -> AssembledBatchPacket:
        rows = tuple(
            AssembledVectorRow(
                row_id=str(r["row_id"]),
                park_id=str(r["park_id"]),
                dense_vector=tuple(float(v) for v in r["dense_vector"]),
                valid_seq_len=int(r["valid_seq_len"]),
                padded_seq_len=int(r["padded_seq_len"]),
                seq_mask=tuple(int(m) for m in r["seq_mask"]),
                vector_norm=float(r["vector_norm"]),
            )
            for r in raw.get("rows", ())
        )
        return cls(
            generation_id=str(raw["generation_id"]),
            generation_hash=str(raw["generation_hash"]),
            cache_key=str(raw["cache_key"]),
            cache_hit=cache_hit,
            batch_size=int(raw["batch_size"]),
            padded_seq_len=int(raw["padded_seq_len"]),
            output_dim=int(raw["output_dim"]),
            rows=rows,
        )


@dataclass(frozen=True)
class BatchInvarianceCheckResult:
    """Verification report comparing batch=1 vs mixed-length padded batch=N vectors."""

    passed: bool
    max_abs_diff: float
    tolerance: float
    checked_rows: int
    batch_size: int
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
