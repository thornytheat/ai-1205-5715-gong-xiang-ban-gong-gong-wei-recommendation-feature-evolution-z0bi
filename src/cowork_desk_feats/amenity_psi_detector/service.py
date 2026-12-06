"""Service facade for coworking amenity PSI drift and safe slice evaluation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from cowork_desk_feats.amenity_psi_detector.amenity_psi import (
    compute_safe_psi,
    evaluate_slice_safe,
)
from cowork_desk_feats.amenity_psi_detector.contracts import (
    AmenityDriftSummary,
    AmenityPSIResult,
    SliceMetricReport,
)
from cowork_desk_feats.core.hub_sqlite import ReasonCode


class AmenityPSIDetectorService:
    """Monitors amenity feature drift and evaluates imbalanced/empty slices safely."""

    def __init__(
        self,
        eps_floor: float = 1e-6,
        warn_threshold: float = 0.15,
        alert_threshold: float = 0.25,
    ) -> None:
        self.eps_floor = float(eps_floor)
        self.warn_threshold = float(warn_threshold)
        self.alert_threshold = float(alert_threshold)

    def check_feature_psi(
        self,
        feature_name: str,
        baseline_weights: Sequence[float],
        current_weights: Sequence[float],
    ) -> AmenityPSIResult:
        return compute_safe_psi(
            feature_name=feature_name,
            baseline_weights=baseline_weights,
            current_weights=current_weights,
            eps_floor=self.eps_floor,
            warn_threshold=self.warn_threshold,
            alert_threshold=self.alert_threshold,
        )

    def evaluate_slice(
        self,
        slice_name: str,
        y_true: Sequence[int],
        y_score: Sequence[float],
        threshold: float = 0.5,
    ) -> SliceMetricReport:
        return evaluate_slice_safe(
            slice_name=slice_name,
            y_true=y_true,
            y_score=y_score,
            threshold=threshold,
        )

    def evaluate_drift_and_slices(
        self,
        baseline_buckets: Mapping[str, Sequence[float]],
        current_buckets: Mapping[str, Sequence[float]],
        slices: Mapping[str, Mapping[str, Any]] | None = None,
        threshold: float = 0.5,
    ) -> AmenityDriftSummary:
        feature_reports: list[AmenityPSIResult] = []
        for feat_name in sorted(set(baseline_buckets.keys()) | set(current_buckets.keys())):
            base_w = baseline_buckets.get(feat_name, ())
            curr_w = current_buckets.get(feat_name, ())
            feature_reports.append(self.check_feature_psi(feat_name, base_w, curr_w))

        slice_reports: list[SliceMetricReport] = []
        for slice_name, data in sorted((slices or {}).items()):
            slice_reports.append(
                self.evaluate_slice(
                    slice_name=slice_name,
                    y_true=data.get("y_true", ()),
                    y_score=data.get("y_score", ()),
                    threshold=threshold,
                )
            )

        non_empty = [s for s in slice_reports if s.total_samples > 0]
        macro_f1 = (sum(s.f1 for s in non_empty) / len(non_empty)) if non_empty else 0.0
        macro_pr_auc = (sum(s.pr_auc for s in non_empty) / len(non_empty)) if non_empty else 0.0
        empty_cnt = sum(1 for s in slice_reports if s.reason_code == ReasonCode.EMPTY_SLICE)
        all_neg_cnt = sum(1 for s in slice_reports if s.reason_code == ReasonCode.ALL_NEGATIVE_BUCKET)
        alerts = tuple(f.feature_name for f in feature_reports if f.alert_level == "alert")

        return AmenityDriftSummary(
            feature_reports=tuple(feature_reports),
            slice_reports=tuple(slice_reports),
            macro_f1=round(macro_f1, 8),
            macro_pr_auc=round(macro_pr_auc, 8),
            empty_slice_count=empty_cnt,
            all_negative_bucket_count=all_neg_cnt,
            alert_features=alerts,
        )
