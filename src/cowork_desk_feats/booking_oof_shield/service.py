"""Service facade for booking OOF target encoding and temporal leakage guard."""

from __future__ import annotations

from typing import Any, Iterable

from cowork_desk_feats.booking_oof_shield.contracts import BookingEventRecord, OOFShieldReport
from cowork_desk_feats.booking_oof_shield.oof_shield import compute_oof_and_temporal_shield


class BookingOOFShieldService:
    """Provides leakage-free OOF team/park booking encoders and temporal boundary audits."""

    def __init__(
        self,
        num_folds: int = 5,
        smoothing_weight: float = 8.0,
        seed: int = 5715,
    ) -> None:
        self.num_folds = int(num_folds)
        self.smoothing_weight = float(smoothing_weight)
        self.seed = int(seed)

    def encode_bookings(
        self,
        records: Iterable[BookingEventRecord | dict[str, Any]],
        cutoff_ts: str,
        strict_reject_contaminated_fit: bool = False,
    ) -> OOFShieldReport:
        parsed = [
            rec if isinstance(rec, BookingEventRecord) else BookingEventRecord.from_dict(rec)
            for rec in records
        ]
        return compute_oof_and_temporal_shield(
            records=parsed,
            cutoff_ts=cutoff_ts,
            num_folds=self.num_folds,
            smoothing_weight=self.smoothing_weight,
            seed=self.seed,
            strict_reject_contaminated_fit=strict_reject_contaminated_fit,
        )

    def audit_leakage(
        self,
        records: Iterable[BookingEventRecord | dict[str, Any]],
        cutoff_ts: str,
    ) -> dict[str, Any]:
        report = self.encode_bookings(records, cutoff_ts=cutoff_ts)
        return {
            "cutoff_ts": report.cutoff_ts,
            "fit_sample_count": report.fit_sample_count,
            "blocked_count": report.blocked_count,
            "global_train_prior": report.global_train_prior,
            "violations": [v.to_dict() for v in report.violations],
        }
