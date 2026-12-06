"""Independent unit tests for amenity_psi_detector."""

from __future__ import annotations

import math
import unittest

from cowork_desk_feats.amenity_psi_detector import AmenityPSIDetectorService
from cowork_desk_feats.core.hub_sqlite import ReasonCode


class TestAmenityPSIDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = AmenityPSIDetectorService(eps_floor=1e-6, warn_threshold=0.15, alert_threshold=0.25)

    def test_identical_distributions_yield_zero_psi_and_js(self) -> None:
        """Identical baseline and current amenity buckets give PSI=0 and ok status."""
        dist = [0.2, 0.3, 0.25, 0.15, 0.1]
        res = self.svc.check_feature_psi("phone_booth_density", dist, dist)
        self.assertFalse(res.is_degenerate)
        self.assertAlmostEqual(res.psi_score, 0.0, places=7)
        self.assertAlmostEqual(res.js_divergence, 0.0, places=7)
        self.assertEqual(res.alert_level, "ok")
        self.assertEqual(res.reason_code, ReasonCode.OK)

    def test_shifted_distribution_triggers_alert_and_stays_finite(self) -> None:
        """Significant amenity shift with zero-count bins uses eps_floor and triggers alert."""
        base = [0.50, 0.30, 0.15, 0.05, 0.0]
        curr = [0.05, 0.10, 0.25, 0.35, 0.25]
        res = self.svc.check_feature_psi("monitor_4k_ratio", base, curr)
        self.assertTrue(math.isfinite(res.psi_score))
        self.assertGreater(res.psi_score, 0.25)
        self.assertEqual(res.alert_level, "alert")

    def test_empty_and_zero_sum_psi_buckets_do_not_divide_by_zero(self) -> None:
        """All-zero or empty PSI distributions return EMPTY_SLICE without crash."""
        res_zero = self.svc.check_feature_psi("empty_bins", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        self.assertTrue(res_zero.is_degenerate)
        self.assertEqual(res_zero.psi_score, 0.0)
        self.assertEqual(res_zero.reason_code, ReasonCode.EMPTY_SLICE)

        res_empty = self.svc.check_feature_psi("missing_bins", [], [])
        self.assertTrue(res_empty.is_degenerate)
        self.assertEqual(res_empty.reason_code, ReasonCode.EMPTY_SLICE)

    def test_all_negative_slice_reports_degenerate_and_zero_pr_auc(self) -> None:
        """All-negative slice avoids 0/0 crash and flags ALL_NEGATIVE_BUCKET."""
        rep = self.svc.evaluate_slice(
            "cold_park_all_neg",
            y_true=[0, 0, 0, 0, 0],
            y_score=[0.05, 0.12, 0.2, 0.01, 0.33],
            threshold=0.5,
        )
        self.assertTrue(rep.is_degenerate)
        self.assertEqual(rep.reason_code, ReasonCode.ALL_NEGATIVE_BUCKET)
        self.assertEqual(rep.pr_auc, 0.0)
        self.assertEqual(rep.f1, 0.0)
        self.assertEqual(rep.raw_accuracy, 1.0)

    def test_empty_query_slice_handled_safely(self) -> None:
        """Empty slice with zero rows returns EMPTY_SLICE cleanly."""
        rep = self.svc.evaluate_slice("zero_rows_slice", y_true=[], y_score=[])
        self.assertTrue(rep.is_degenerate)
        self.assertEqual(rep.total_samples, 0)
        self.assertEqual(rep.reason_code, ReasonCode.EMPTY_SLICE)

    def test_pr_auc_and_macro_aggregation_across_mixed_slices(self) -> None:
        """Multi-slice summary tracks empty_slice_count, all_negative_bucket_count, and PR-AUC."""
        summary = self.svc.evaluate_drift_and_slices(
            baseline_buckets={"fiber_tier": [0.4, 0.4, 0.2]},
            current_buckets={"fiber_tier": [0.1, 0.3, 0.6]},
            slices={
                "healthy_park": {"y_true": [1, 1, 0, 0], "y_score": [0.9, 0.8, 0.2, 0.1]},
                "all_neg_park": {"y_true": [0, 0, 0], "y_score": [0.1, 0.2, 0.3]},
                "empty_park": {"y_true": [], "y_score": []},
            },
        )
        self.assertEqual(summary.empty_slice_count, 1)
        self.assertEqual(summary.all_negative_bucket_count, 1)
        self.assertEqual(summary.alert_features, ("fiber_tier",))
        healthy = [s for s in summary.slice_reports if s.slice_name == "healthy_park"][0]
        self.assertAlmostEqual(healthy.pr_auc, 1.0, places=6)
        self.assertAlmostEqual(healthy.f1, 1.0, places=6)
