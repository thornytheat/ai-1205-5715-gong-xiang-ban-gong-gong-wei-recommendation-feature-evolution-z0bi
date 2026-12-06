"""Contracts for team booking Out-Of-Fold (OOF) encoding and temporal leakage shield."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class BookingEventRecord:
    """Enterprise team coworking booking event used for historical OOF encoding."""

    booking_id: str
    team_id: str
    park_id: str
    desk_type: str
    seat_count: int
    event_ts: str
    split: str = "train"
    converted: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BookingEventRecord:
        return cls(
            booking_id=str(raw["booking_id"]),
            team_id=str(raw["team_id"]),
            park_id=str(raw["park_id"]),
            desk_type=str(raw.get("desk_type", "hot_desk")),
            seat_count=int(raw.get("seat_count", 1)),
            event_ts=str(raw["event_ts"]),
            split=str(raw.get("split", "train")).lower(),
            converted=int(raw.get("converted", 0)),
        )


@dataclass(frozen=True)
class LeakageViolation:
    """Recorded temporal or split-boundary contamination blocked by the OOF shield."""

    booking_id: str
    split: str
    event_ts: str
    cutoff_ts: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BookingEncodedSample:
    """Leakage-free encoded team/park target features for a booking event."""

    booking_id: str
    team_id: str
    park_id: str
    split: str
    fold_id: int
    team_oof_conv_rate: float
    park_oof_conv_rate: float
    historical_avg_seats: float
    leakage_blocked: bool
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OOFShieldReport:
    """Complete OOF encoding and temporal leakage audit summary."""

    cutoff_ts: str
    num_folds: int
    global_train_prior: float
    fit_sample_count: int
    blocked_count: int
    encoded_samples: tuple[BookingEncodedSample, ...] = field(default_factory=tuple)
    violations: tuple[LeakageViolation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cutoff_ts": self.cutoff_ts,
            "num_folds": self.num_folds,
            "global_train_prior": self.global_train_prior,
            "fit_sample_count": self.fit_sample_count,
            "blocked_count": self.blocked_count,
            "encoded_samples": [s.to_dict() for s in self.encoded_samples],
            "violations": [v.to_dict() for v in self.violations],
        }
