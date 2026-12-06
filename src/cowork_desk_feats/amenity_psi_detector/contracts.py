"""Contracts for amenity distribution PSI monitoring and degenerate-slice safe metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AmenityPSIBucketDetail:
    """Per-bin PSI contribution for a coworking space amenity feature."""

    bucket_index: int
    baseline_prob: float
    current_prob: float
    psi_contribution: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AmenityPSIResult:
    """Drift assessment for one coworking space amenity feature."""

    feature_name: str
    psi_score: float
    js_divergence: float
    alert_level: str
    is_degenerate: bool
    reason_code: str
    bucket_details: tuple[AmenityPSIBucketDetail, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "psi_score": self.psi_score,
            "js_divergence": self.js_divergence,
            "alert_level": self.alert_level,
            "is_degenerate": self.is_degenerate,
            "reason_code": self.reason_code,
            "bucket_details": [b.to_dict() for b in self.bucket_details],
        }


@dataclass(frozen=True)
class SliceMetricReport:
    """Safe classification/ranking evaluation on a coworking query or park slice."""

    slice_name: str
    total_samples: int
    positive_count: int
    negative_count: int
    precision: float
    recall: float
    f1: float
    pr_auc: float
    raw_accuracy: float
    is_degenerate: bool
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AmenityDriftSummary:
    """Aggregated PSI drift and multi-slice safe evaluation report."""

    feature_reports: tuple[AmenityPSIResult, ...]
    slice_reports: tuple[SliceMetricReport, ...]
    macro_f1: float
    macro_pr_auc: float
    empty_slice_count: int
    all_negative_bucket_count: int
    alert_features: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_reports": [f.to_dict() for f in self.feature_reports],
            "slice_reports": [s.to_dict() for s in self.slice_reports],
            "macro_f1": self.macro_f1,
            "macro_pr_auc": self.macro_pr_auc,
            "empty_slice_count": self.empty_slice_count,
            "all_negative_bucket_count": self.all_negative_bucket_count,
            "alert_features": list(self.alert_features),
        }
