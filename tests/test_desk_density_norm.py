"""Independent unit tests for desk_density_norm."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from cowork_desk_feats.core.hub_sqlite import ReasonCode
from cowork_desk_feats.desk_density_norm import DeskDensityNormService, OccupancyObservation
from cowork_desk_feats.desk_density_norm.density_scaler import (
    WelfordAccumulator,
    decimal_reference_stats,
    naive_one_pass_variance,
)


class TestDeskDensityNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "density.sqlite"
        self.svc = DeskDensityNormService(self.db_path, eps=1e-8, zero_var_threshold=1e-12)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_welford_avoids_large_offset_catastrophic_cancellation(self) -> None:
        """Large offset 1e9 + tiny perturbation beats naive E[x^2]-E[x]^2 against Decimal."""
        values = [1_000_000_000.0 + 1e-4 * i for i in range(1, 21)]
        naive_var = naive_one_pass_variance(values)
        # Naive one-pass moment loses all mantissa precision and produces negative/wrong variance
        self.assertTrue(naive_var <= 0.0 or abs(naive_var - 3.325e-7) > 1e-3)

        obs = [
            OccupancyObservation(park_id=f"p_{i}", metric_name="floor_offset_mm", value=v)
            for i, v in enumerate(values)
        ]
        report = self.svc.fit_and_normalize(obs, generation_id="gen_v2", generation_hash="h_v2")
        stat = report.stats_by_metric["floor_offset_mm"]
        ref_mean, ref_var, ref_std = decimal_reference_stats(values, eps=1e-8)

        self.assertGreater(stat.variance, 0.0)
        self.assertAlmostEqual(stat.mean, ref_mean, places=6)
        self.assertAlmostEqual(stat.variance, ref_var, places=9)
        self.assertAlmostEqual(stat.std_safe, ref_std, places=6)
        self.assertTrue(all(math.isfinite(r.z_score) for r in report.normalized_rows))

        # At 1e6 offset, Welford matches Decimal reference to < 1e-10
        vals_1e6 = [1_000_000.0 + 1e-4 * i for i in range(1, 21)]
        obs_1e6 = [
            OccupancyObservation(park_id=f"p6_{i}", metric_name="floor_offset_m", value=v)
            for i, v in enumerate(vals_1e6)
        ]
        rep_1e6 = self.svc.fit_and_normalize(obs_1e6, generation_id="gen_v2", generation_hash="h_v2_6")
        _, ref_var_6, ref_std_6 = decimal_reference_stats(vals_1e6, eps=1e-8)
        self.assertAlmostEqual(rep_1e6.stats_by_metric["floor_offset_m"].variance, ref_var_6, places=10)
        self.assertAlmostEqual(rep_1e6.stats_by_metric["floor_offset_m"].std_safe, ref_std_6, places=9)

    def test_zero_variance_constant_feature_collapses_safely(self) -> None:
        """Constant occupancy rows yield finite z_score=0.0 and ZERO_VARIANCE_COLLAPSED."""
        obs = [
            OccupancyObservation(park_id=f"park_{i}", metric_name="hot_desk_occupancy_ratio", value=0.42)
            for i in range(6)
        ]
        report = self.svc.fit_and_normalize(obs, generation_id="gen_v2", generation_hash="h_v2")
        stat = report.stats_by_metric["hot_desk_occupancy_ratio"]
        self.assertTrue(stat.is_zero_variance)
        self.assertEqual(stat.reason_code, ReasonCode.ZERO_VARIANCE_COLLAPSED)
        self.assertIn("hot_desk_occupancy_ratio", report.collapsed_metrics)
        for row in report.normalized_rows:
            self.assertEqual(row.z_score, 0.0)
            self.assertEqual(row.reason_code, ReasonCode.ZERO_VARIANCE_COLLAPSED)

    def test_welford_parallel_merge_matches_single_pass(self) -> None:
        """Chan's parallel Welford merge reproduces single-pass mean and variance within 1e-12."""
        left_vals = [0.45, 0.62, 0.78, 0.51, 0.89]
        right_vals = [0.33, 0.71, 0.64, 0.92]
        acc_all = WelfordAccumulator("desk_ratio")
        acc_all.update_many(left_vals + right_vals)

        acc_l = WelfordAccumulator("desk_ratio")
        acc_l.update_many(left_vals)
        acc_r = WelfordAccumulator("desk_ratio")
        acc_r.update_many(right_vals)
        merged = acc_l.merge(acc_r)

        s_all = acc_all.finalize()
        s_merged = merged.finalize()
        self.assertEqual(s_all.count, s_merged.count)
        self.assertAlmostEqual(s_all.mean, s_merged.mean, places=12)
        self.assertAlmostEqual(s_all.variance, s_merged.variance, places=12)

    def test_empty_observations_handled_safely(self) -> None:
        """Empty observation stream produces empty report without division by zero."""
        report = self.svc.fit_and_normalize([], generation_id="gen_v2", generation_hash="h_v2")
        self.assertEqual(report.stats_by_metric, {})
        self.assertEqual(report.normalized_rows, ())

    def test_generation_hash_change_invalidates_scaler_cache(self) -> None:
        """Switching generation_hash invalidates prior scaler cache and triggers recompute."""
        obs = [
            OccupancyObservation(park_id="p1", metric_name="hot_desk_occupancy_ratio", value=0.55),
            OccupancyObservation(park_id="p2", metric_name="hot_desk_occupancy_ratio", value=0.85),
        ]
        r1 = self.svc.fit_and_normalize(obs, generation_id="gen_v1", generation_hash="hash_v1", use_cache=True)
        self.assertFalse(r1.cache_hit)
        r2 = self.svc.fit_and_normalize(obs, generation_id="gen_v1", generation_hash="hash_v1", use_cache=True)
        self.assertTrue(r2.cache_hit)

        inv_cnt = self.svc.invalidate_cache(active_generation_hash="hash_v2")
        self.assertEqual(inv_cnt, 1)
        r3 = self.svc.fit_and_normalize(obs, generation_id="gen_v2", generation_hash="hash_v2", use_cache=True)
        self.assertFalse(r3.cache_hit)
        entries = self.svc.get_cache_entries()
        stale_cnt = sum(1 for e in entries if e["status"] == "stale")
        self.assertEqual(stale_cnt, 1)

    def test_single_observation_treated_as_zero_variance(self) -> None:
        """Single sample n=1 safely collapses variance without zero division."""
        obs = [OccupancyObservation(park_id="solo", metric_name="booth_ratio", value=0.07)]
        report = self.svc.fit_and_normalize(obs, generation_id="gen_v2", generation_hash="h_solo")
        self.assertTrue(report.stats_by_metric["booth_ratio"].is_zero_variance)
        self.assertEqual(report.normalized_rows[0].z_score, 0.0)
