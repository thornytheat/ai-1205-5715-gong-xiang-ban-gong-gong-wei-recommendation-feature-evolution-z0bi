"""Independent unit tests for new_park_fallback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cowork_desk_feats.core.hub_sqlite import ReasonCode
from cowork_desk_feats.new_park_fallback import CampusAmenityProfile, NewParkFallbackService


def _mature_parks() -> list[CampusAmenityProfile]:
    return [
        CampusAmenityProfile("park_sh_1", "Shanghai", 1.0, 4.5, 480, 340, 0.245, 0.77, 0.066, 0.72, 1.06, 0.38),
        CampusAmenityProfile("park_bj_2", "Beijing", 1.0, 6.0, 520, 295, 0.218, 0.66, 0.044, 0.58, 0.97, 0.31),
        CampusAmenityProfile("park_sz_3", "Shenzhen", 1.0, 3.5, 410, 410, 0.289, 0.83, 0.078, 0.81, 1.09, 0.44),
        CampusAmenityProfile("park_hz_4", "Hangzhou", 2.0, 9.5, 310, 148, 0.162, 0.51, 0.033, 0.45, 0.91, 0.26),
        CampusAmenityProfile("park_cd_5", "Chengdu", 2.0, 7.0, 360, 192, 0.194, 0.70, 0.054, 0.62, 1.02, 0.35),
    ]


class TestNewParkFallback(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "cold_park.sqlite"
        self.svc = NewParkFallbackService(
            self.db_path,
            min_warm_bookings=12,
            temperature=1.65,
            ood_z_threshold=4.25,
            min_calibrated_confidence=0.35,
            top_k_anchors=3,
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_in_distribution_cold_park_bridges_to_anchors(self) -> None:
        """In-distribution newly opened campus receives anchor-weighted CTR fallback."""
        index = self.svc.build_index(_mature_parks(), generation_id="gen_v2", generation_hash="h_v2")
        cold_park = CampusAmenityProfile(
            "park_sh_new", "Shanghai", 1.2, 5.0, 300, 1, 0.0, 0.75, 0.064, 0.70, 1.05, 0.37
        )
        dec = self.svc.resolve_cold_park(cold_park, index)
        self.assertFalse(dec.is_ood)
        self.assertEqual(dec.fallback_tier, "ANCHOR_PARK_BRIDGED")
        self.assertEqual(dec.reason_code, ReasonCode.COLD_PARK_BRIDGED)
        self.assertGreater(dec.calibrated_confidence, 0.35)
        self.assertEqual(len(dec.anchors), 3)

    def test_ood_synthetic_campus_triggers_rejection_gate(self) -> None:
        """Wild out-of-distribution campus triggers OOD_CAMPUS_REJECTED instead of high-conf bridge."""
        index = self.svc.build_index(_mature_parks(), generation_id="gen_v2", generation_hash="h_v2")
        ood_park = CampusAmenityProfile(
            "park_ood_pod", "Remote", 9.0, 140.0, 12, 0, 0.0, 0.99, 0.92, 0.0, 0.15, 0.98
        )
        dec = self.svc.resolve_cold_park(ood_park, index)
        self.assertTrue(dec.is_ood)
        self.assertEqual(dec.fallback_tier, "GLOBAL_PRIOR_FALLBACK")
        self.assertEqual(dec.reason_code, ReasonCode.OOD_CAMPUS_REJECTED)
        self.assertGreater(dec.ood_distance, 4.25)
        self.assertAlmostEqual(dec.estimated_ctr, index.global_prior_ctr, places=7)

    def test_temperature_scaling_reduces_expected_calibration_error(self) -> None:
        """Temperature scaling reduces ECE on overconfident uncalibrated logits."""
        logits = [3.2, -2.8, 2.5, -2.1, 2.9, -3.0, 1.8, -1.9, 2.7, -2.4]
        labels = [1, 0, 0, 0, 1, 1, 1, 0, 0, 0]
        cal = self.svc.calibrate_temperature(logits, labels)
        self.assertGreater(cal["best_temperature"], 1.0)
        self.assertLess(cal["ece_after"], cal["ece_before"])

    def test_warm_campus_uses_direct_historical_ctr(self) -> None:
        """Mature campus with warm_bookings >= min_warm_bookings returns WARM_PARK_DIRECT."""
        parks = _mature_parks()
        index = self.svc.build_index(parks, generation_id="gen_v2", generation_hash="h_v2")
        dec = self.svc.resolve_cold_park(parks[0], index)
        self.assertEqual(dec.fallback_tier, "WARM_PARK_DIRECT")
        self.assertEqual(dec.reason_code, ReasonCode.WARM_PARK_DIRECT)
        self.assertAlmostEqual(dec.estimated_ctr, parks[0].historical_ctr, places=6)

    def test_index_cache_hit_and_generation_invalidation(self) -> None:
        """Anchor index hits cache on same generation and invalidates on view switch."""
        parks = _mature_parks()
        idx1 = self.svc.build_index(parks, generation_id="gen_v1", generation_hash="h_v1", use_cache=True)
        self.assertFalse(idx1.cache_hit)
        idx2 = self.svc.build_index(parks, generation_id="gen_v1", generation_hash="h_v1", use_cache=True)
        self.assertTrue(idx2.cache_hit)

        inv = self.svc.invalidate_cache(active_generation_hash="h_v2")
        self.assertEqual(inv, 1)
        idx3 = self.svc.build_index(parks, generation_id="gen_v2", generation_hash="h_v2", use_cache=True)
        self.assertFalse(idx3.cache_hit)

    def test_low_confidence_boundary_falls_back_to_global_prior(self) -> None:
        """High min_calibrated_confidence threshold forces safe fallback to global prior."""
        strict_svc = NewParkFallbackService(
            self.db_path,
            min_warm_bookings=12,
            temperature=2.5,
            ood_z_threshold=20.0,
            min_calibrated_confidence=0.95,
        )
        index = strict_svc.build_index(_mature_parks(), generation_id="gen_v2", generation_hash="h_v2", use_cache=False)
        cold_park = CampusAmenityProfile(
            "park_border", "Wuhan", 2.0, 8.0, 260, 0, 0.0, 0.58, 0.045, 0.55, 0.99, 0.30
        )
        dec = strict_svc.resolve_cold_park(cold_park, index)
        self.assertTrue(dec.is_ood)
        self.assertEqual(dec.reason_code, ReasonCode.OOD_CAMPUS_REJECTED)
        self.assertAlmostEqual(dec.estimated_ctr, index.global_prior_ctr, places=7)
