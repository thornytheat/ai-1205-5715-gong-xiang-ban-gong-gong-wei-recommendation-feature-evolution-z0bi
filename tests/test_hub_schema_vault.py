"""Independent unit tests for hub_schema_vault."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cowork_desk_feats.core.hub_sqlite import (
    CycleDependencyError,
    ReasonCode,
    StaleGenerationError,
    WindowOverlapError,
)
from cowork_desk_feats.hub_schema_vault import (
    BridgeTransformRule,
    FeatureSlotSpec,
    FeatureViewGeneration,
    HubSchemaVaultService,
)


def _sample_v1() -> FeatureViewGeneration:
    return FeatureViewGeneration(
        generation_id="gen_v1_legacy_desk",
        view_family="cowork_desk_rank",
        schema_version=1,
        effective_from="2026-09-01T00:00:00Z",
        effective_until="2026-11-15T00:00:00Z",
        slots=(
            FeatureSlotSpec(name="open_desk_ratio_pct", default_value=50.0, unit="percent"),
            FeatureSlotSpec(name="fiber_mbps_tier", default_value=1000.0, unit="mbps"),
        ),
        bridge_rules=(
            BridgeTransformRule(
                source_slot="open_desk_ratio_pct",
                target_slot="hot_desk_occupancy_ratio",
                transform="affine",
                scale=0.01,
                offset=0.0,
            ),
            BridgeTransformRule(
                source_slot="fiber_mbps_tier",
                target_slot="fiber_bandwidth_log_score",
                transform="log1p_scale",
                scale=0.14,
                offset=0.0,
            ),
        ),
    )


def _sample_v2() -> FeatureViewGeneration:
    return FeatureViewGeneration(
        generation_id="gen_v2_unified_desk",
        view_family="cowork_desk_rank",
        schema_version=2,
        effective_from="2026-11-15T00:00:00Z",
        effective_until=None,
        parent_generation_id="gen_v1_legacy_desk",
        slots=(
            FeatureSlotSpec(name="hot_desk_occupancy_ratio", default_value=0.5, unit="ratio"),
            FeatureSlotSpec(name="fiber_bandwidth_log_score", default_value=0.96, unit="log_unit"),
            FeatureSlotSpec(name="phone_booth_density", default_value=0.04, unit="per_desk"),
        ),
    )


class TestHubSchemaVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "vault.sqlite"
        self.svc = HubSchemaVaultService(self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_adjacent_half_open_windows_and_point_resolution(self) -> None:
        """Half-open [start, end) allows adjacent boundaries without overlap."""
        self.svc.register_generation(_sample_v1(), strict_window=True)
        self.svc.register_generation(_sample_v2(), strict_window=True)

        at_boundary_before = self.svc.resolve_at("cowork_desk_rank", "2026-11-14T23:59:59Z")
        at_exact_cutover = self.svc.resolve_at("cowork_desk_rank", "2026-11-15T00:00:00Z")
        self.assertIsNotNone(at_boundary_before)
        self.assertEqual(at_boundary_before.generation_id, "gen_v1_legacy_desk")
        self.assertIsNotNone(at_exact_cutover)
        self.assertEqual(at_exact_cutover.generation_id, "gen_v2_unified_desk")

    def test_overlapping_effective_windows_rejected(self) -> None:
        """Overlapping effective window [2026-11-10, 2026-11-20) raises WindowOverlapError."""
        self.svc.register_generation(_sample_v1(), strict_window=True)
        overlapping = FeatureViewGeneration(
            generation_id="gen_v2_overlap",
            view_family="cowork_desk_rank",
            schema_version=2,
            effective_from="2026-11-10T00:00:00Z",
            effective_until="2026-11-20T00:00:00Z",
        )
        with self.assertRaises(WindowOverlapError) as ctx:
            self.svc.register_generation(overlapping, strict_window=True)
        self.assertEqual(ctx.exception.reason_code, ReasonCode.EFFECTIVE_WINDOW_OVERLAP)

    def test_wal_optimistic_version_rejects_stale_commit(self) -> None:
        """SQLite WAL optimistic locking rejects stale expected_version commits."""
        self.svc.register_generation(_sample_v1(), strict_window=True)
        self.svc.register_generation(_sample_v2(), strict_window=True)

        receipt1 = self.svc.switch_generation("cowork_desk_rank", "gen_v1_legacy_desk", expected_version=0)
        self.assertEqual(receipt1.optimistic_ver, 1)

        with self.assertRaises(StaleGenerationError) as ctx:
            self.svc.switch_generation("cowork_desk_rank", "gen_v2_unified_desk", expected_version=0)
        self.assertEqual(ctx.exception.reason_code, ReasonCode.STALE_VERSION_CONFLICT)

        receipt2 = self.svc.switch_generation("cowork_desk_rank", "gen_v2_unified_desk", expected_version=1)
        self.assertEqual(receipt2.optimistic_ver, 2)
        self.assertEqual(receipt2.previous_generation_id, "gen_v1_legacy_desk")

    def test_cross_generation_bridge_transform_and_slot_default(self) -> None:
        """Bridges v1 open_desk_ratio_pct and fiber_mbps_tier onto v2 slots with defaults."""
        v1 = _sample_v1()
        v2 = _sample_v2()
        bridged = self.svc.bridge_record(
            v1,
            v2,
            {"open_desk_ratio_pct": 76.0, "fiber_mbps_tier": 2000.0},
        )
        self.assertAlmostEqual(bridged.values["hot_desk_occupancy_ratio"], 0.76, places=6)
        self.assertGreater(bridged.values["fiber_bandwidth_log_score"], 1.0)
        self.assertAlmostEqual(bridged.values["phone_booth_density"], 0.04, places=6)
        self.assertEqual(bridged.missing_slots, ("phone_booth_density",))

    def test_lineage_cycle_detection_rejects_circular_parent(self) -> None:
        """Circular parent_generation_id lineage raises CycleDependencyError."""
        self.svc.register_generation(_sample_v1(), strict_window=True)
        self.svc.register_generation(_sample_v2(), strict_window=True)
        cyclic_v1 = FeatureViewGeneration(
            generation_id="gen_v1_legacy_desk",
            view_family="cowork_desk_rank",
            schema_version=1,
            effective_from="2026-09-01T00:00:00Z",
            effective_until="2026-11-15T00:00:00Z",
            parent_generation_id="gen_v2_unified_desk",
        )
        with self.assertRaises(CycleDependencyError) as ctx:
            self.svc.register_generation(cyclic_v1, strict_window=True)
        self.assertEqual(ctx.exception.reason_code, ReasonCode.SCHEMA_CYCLE_DETECTED)

    def test_rollback_generation_updates_active_pointer(self) -> None:
        """Switching from v2 back to v1 cleanly updates active pointer and increments version."""
        self.svc.register_generation(_sample_v1(), strict_window=True)
        self.svc.register_generation(_sample_v2(), strict_window=True)
        self.svc.switch_generation("cowork_desk_rank", "gen_v1_legacy_desk", expected_version=0)
        self.svc.switch_generation("cowork_desk_rank", "gen_v2_unified_desk", expected_version=1)
        rb = self.svc.rollback_generation("cowork_desk_rank", "gen_v1_legacy_desk", expected_version=2)
        self.assertEqual(rb.active_generation_id, "gen_v1_legacy_desk")
        self.assertEqual(rb.optimistic_ver, 3)
        active = self.svc.get_active_generation("cowork_desk_rank")
        self.assertIsNotNone(active)
        self.assertEqual(active.generation_id, "gen_v1_legacy_desk")
