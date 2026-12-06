"""Concurrency, multi-family, and multi-generation coexistence lifecycle tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cowork_desk_feats.core.cache_coexistence import (
    CoexistencePolicy,
    pin_cache_entry,
    sweep_expired_coexistence,
)
from cowork_desk_feats.core.hub_sqlite import ActivatedGenerationImmutableError, ReasonCode
from cowork_desk_feats.desk_density_norm import DeskDensityNormService, OccupancyObservation
from cowork_desk_feats.hub_schema_vault import (
    BridgeTransformRule,
    FeatureSlotSpec,
    FeatureViewGeneration,
    HubSchemaVaultService,
)
from cowork_desk_feats.pipeline import CoworkFeaturePipeline, load_json_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "sample_data"

FAMILY_A = "cowork_desk_rank"
FAMILY_B = "cowork_suite_rank"


def _gen_a(gen_id: str, version: int, start: str, end: str | None) -> FeatureViewGeneration:
    return FeatureViewGeneration(
        generation_id=gen_id,
        view_family=FAMILY_A,
        schema_version=version,
        effective_from=start,
        effective_until=end,
        slots=(
            FeatureSlotSpec(name="hot_desk_occupancy_ratio", default_value=0.5),
            FeatureSlotSpec(name="phone_booth_density", default_value=0.04),
        ),
        bridge_rules=(
            BridgeTransformRule(
                source_slot="open_desk_ratio_pct",
                target_slot="hot_desk_occupancy_ratio",
                transform="affine",
                scale=0.01,
            ),
        ),
    )


def _gen_b(gen_id: str, version: int, start: str, end: str | None) -> FeatureViewGeneration:
    return FeatureViewGeneration(
        generation_id=gen_id,
        view_family=FAMILY_B,
        schema_version=version,
        effective_from=start,
        effective_until=end,
        slots=(
            FeatureSlotSpec(name="suite_occupancy_ratio", default_value=0.5),
            FeatureSlotSpec(name="private_suite_ratio", default_value=0.3),
        ),
    )


def _obs(generation_hash_seed: str) -> list[OccupancyObservation]:
    return [
        OccupancyObservation(park_id="p1", metric_name=f"metric_{generation_hash_seed}", value=0.55),
        OccupancyObservation(park_id="p2", metric_name=f"metric_{generation_hash_seed}", value=0.85),
        OccupancyObservation(park_id="p3", metric_name=f"metric_{generation_hash_seed}", value=0.40),
    ]


class TestMultiFamilyConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "coexist.sqlite"
        self.vault = HubSchemaVaultService(self.db_path)
        self.density = DeskDensityNormService(self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _seed_two_families(self) -> tuple[str, str]:
        self.vault.register_generation(_gen_a("a_v1", 1, "2026-09-01T00:00:00Z", "2026-11-15T00:00:00Z"))
        self.vault.register_generation(_gen_a("a_v2", 2, "2026-11-15T00:00:00Z", None))
        self.vault.register_generation(_gen_b("b_v1", 1, "2026-09-01T00:00:00Z", "2026-11-15T00:00:00Z"))
        self.vault.register_generation(_gen_b("b_v2", 2, "2026-11-15T00:00:00Z", None))

        a1 = self.vault.switch_generation(FAMILY_A, "a_v1", 0)
        b1 = self.vault.switch_generation(FAMILY_B, "b_v1", 0)
        return a1.generation_hash, b1.generation_hash

    def test_switching_family_a_does_not_invalidate_family_b_caches(self) -> None:
        """Family B's valid caches stay valid/stale-free when family A switches generations."""
        self._seed_two_families()
        active_a = self.vault.get_active_generation(FAMILY_A)
        active_b = self.vault.get_active_generation(FAMILY_B)
        assert active_a is not None and active_b is not None

        self.density.fit_and_normalize(_obs("a"), generation=active_a, use_cache=True)
        self.density.fit_and_normalize(_obs("b"), generation=active_b, use_cache=True)

        before_b = [
            e for e in self.density.get_cache_entries()
            if e["generation_id"] == "b_v1"
        ]
        self.assertEqual(len(before_b), 1)
        self.assertEqual(before_b[0]["status"], "valid")

        # Family A switches v1 -> v2; must not touch family B.
        receipt = self.vault.switch_generation(FAMILY_A, "a_v2", expected_version=1)
        self.assertEqual(receipt.reason_code in (ReasonCode.OK, ReasonCode.CACHE_COEXISTENCE_RETAINED), True)
        self.assertGreaterEqual(receipt.foreign_untouched_count, 1)  # foreign rows seen and skipped
        self.assertEqual(receipt.invalidated_cache_count, 1)

        b_entries = [e for e in self.density.get_cache_entries() if e["generation_id"] == "b_v1"]
        self.assertEqual(len(b_entries), 1)
        self.assertEqual(b_entries[0]["status"], "valid",
                         "family B cache must not be mislabelled stale by a family A cutover")

        # Family-B reconcile remains clean.
        from cowork_desk_feats.desk_feat_audit import DeskFeatAuditService
        rep_b = DeskFeatAuditService(self.db_path).reconcile_generation(FAMILY_B)
        self.assertTrue(rep_b.is_consistent)
        self.assertEqual(rep_b.obsolete_valid_entries, 0)

    def test_family_scoped_invalidate_fallback_never_crosses_family(self) -> None:
        """An explicit family-scoped invalidation call leaves the other family valid."""
        self._seed_two_families()
        active_a = self.vault.get_active_generation(FAMILY_A)
        active_b = self.vault.get_active_generation(FAMILY_B)
        assert active_a is not None and active_b is not None
        self.density.fit_and_normalize(_obs("a"), generation=active_a, use_cache=True)
        self.density.fit_and_normalize(_obs("b"), generation=active_b, use_cache=True)

        a2 = self.vault.get_generation_spec(FAMILY_A, "a_v2")
        assert a2 is not None
        from cowork_desk_feats.hub_schema_vault.vault_wal import compute_generation_hash
        inv = self.density.invalidate_cache(
            compute_generation_hash(a2), view_family=FAMILY_A
        )
        self.assertEqual(inv, 1)
        b_status = [e["status"] for e in self.density.get_cache_entries() if e["generation_id"] == "b_v1"]
        self.assertEqual(b_status, ["valid"])


class TestCoexistencePolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "coexist2.sqlite"
        self.vault = HubSchemaVaultService(self.db_path)
        self.density = DeskDensityNormService(self.db_path)
        self.vault.register_generation(_gen_a("a_v1", 1, "2026-09-01T00:00:00Z", "2026-11-15T00:00:00Z"))
        self.vault.register_generation(_gen_a("a_v2", 2, "2026-11-15T00:00:00Z", None))
        self.active_v1 = self.vault.switch_generation(FAMILY_A, "a_v1", 0)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_default_policy_drains_old_generation_with_zero_residue(self) -> None:
        """Default (no retention, no grace) cutover leaves zero old-generation valid residue."""
        active = self.vault.get_active_generation(FAMILY_A)
        assert active is not None
        self.density.fit_and_normalize(_obs("a"), generation=active, use_cache=True)

        receipt = self.vault.switch_generation(FAMILY_A, "a_v2", expected_version=1)
        self.assertEqual(receipt.invalidated_cache_count, 1)
        self.assertEqual(receipt.retained_cache_count, 0)

        entries = self.density.get_cache_entries()
        old_valid = [e for e in entries if e["generation_id"] == "a_v1" and e["status"] == "valid"]
        self.assertEqual(old_valid, [])
        stale_old = [e for e in entries if e["generation_id"] == "a_v1" and e["status"] == "stale"]
        self.assertEqual(len(stale_old), 1)

    def test_retention_policy_keeps_old_generation_valid_then_drains_on_sweep(self) -> None:
        """A retention window protects the old generation briefly, then the sweep drains it."""
        active = self.vault.get_active_generation(FAMILY_A)
        assert active is not None
        self.density.fit_and_normalize(_obs("a"), generation=active, use_cache=True)

        policy = CoexistencePolicy(retention_seconds=3600, max_coexisting_generations=2)
        receipt = self.vault.switch_generation(
            FAMILY_A, "a_v2", expected_version=1, coexistence_policy=policy
        )
        self.assertEqual(receipt.retained_cache_count, 1)
        self.assertEqual(receipt.invalidated_cache_count, 0)
        self.assertEqual(receipt.reason_code, ReasonCode.CACHE_COEXISTENCE_RETAINED)
        self.assertIn("a_v1", receipt.coexisting_generations)

        old_valid = [
            e for e in self.density.get_cache_entries()
            if e["generation_id"] == "a_v1" and e["status"] == "valid"
        ]
        self.assertEqual(len(old_valid), 1)

        # Draining the lease with a zero-retention policy drains the old entry.
        plan = sweep_expired_coexistence(
            self.db_path,
            view_family=FAMILY_A,
            policy=CoexistencePolicy(retention_seconds=0, max_coexisting_generations=2),
        )
        self.assertEqual(plan.drained_cache_count, 1)
        old_valid = [
            e for e in self.density.get_cache_entries()
            if e["generation_id"] == "a_v1" and e["status"] == "valid"
        ]
        self.assertEqual(old_valid, [])

    def test_composite_cap_admits_n_minus_one_old_generations(self) -> None:
        """The coexistence cap bounds how many old generations may stay valid at once."""
        self.tmp_dir.cleanup()
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "cap.sqlite"
        self.vault = HubSchemaVaultService(self.db_path)
        self.density = DeskDensityNormService(self.db_path)
        self.vault.register_generation(_gen_a("a_v1", 1, "2026-09-01T00:00:00Z", "2026-10-15T00:00:00Z"))
        self.vault.register_generation(_gen_a("a_v2", 2, "2026-10-15T00:00:00Z", "2026-11-15T00:00:00Z"))
        self.vault.register_generation(_gen_a("a_v3", 3, "2026-11-15T00:00:00Z", None))
        policy = CoexistencePolicy(retention_seconds=3600, max_coexisting_generations=2)
        for idx, target in enumerate(("a_v1", "a_v2", "a_v3")):
            active = self.vault.get_active_generation(FAMILY_A)
            version = active.optimistic_ver if active is not None else 0
            self.vault.switch_generation(
                FAMILY_A, target, expected_version=version, coexistence_policy=policy
            )
            cur = self.vault.get_active_generation(FAMILY_A)
            assert cur is not None
            self.density.fit_and_normalize(
                _obs(f"m{idx}"), generation=cur, use_cache=True
            )

        # Active now a_v3; both a_v1 and a_v2 caches are still valid from the retention
        # window. Switching back with a cap of 2 may retain only the newest old (a_v2).
        receipt = self.vault.switch_generation(
            FAMILY_A, "a_v1", expected_version=3, coexistence_policy=policy
        )
        self.assertEqual(receipt.retained_cache_count, 1)
        self.assertEqual(receipt.invalidated_cache_count, 1)
        self.assertEqual(len(receipt.coexisting_generations), 2)

    def test_read_grace_policy_retains_recently_read_old_generation(self) -> None:
        """A read within the in-flight grace window is retained; zero grace disables it."""
        active = self.vault.get_active_generation(FAMILY_A)
        assert active is not None
        report = self.density.fit_and_normalize(_obs("grace"), generation=active, use_cache=True)
        # Hit the cache once so last_read_at is recorded.
        again = self.density.fit_and_normalize(_obs("grace"), generation=active, use_cache=True)
        self.assertTrue(again.cache_hit)

        policy = CoexistencePolicy(
            retention_seconds=0, in_flight_grace_seconds=600, max_coexisting_generations=2
        )
        receipt = self.vault.switch_generation(
            FAMILY_A, "a_v2", expected_version=1, coexistence_policy=policy
        )
        self.assertEqual(receipt.retained_cache_count, 1)
        self.assertEqual(receipt.reason_code, ReasonCode.CACHE_COEXISTENCE_RETAINED)

        # A zero-grace policy on the next sweep drains the old entry.
        plan = sweep_expired_coexistence(
            self.db_path,
            view_family=FAMILY_A,
            policy=CoexistencePolicy(retention_seconds=0, in_flight_grace_seconds=0),
        )
        self.assertEqual(plan.drained_cache_count, 1)


class TestCutoverLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "lifecycle.sqlite"
        self.bookings = load_json_dataset(SAMPLE_DIR / "cowork_bookings_stream.json")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_switch_retry_is_idempotent_and_does_not_add_version(self) -> None:
        """Retrying a switch that already landed replays without bumping optimistic_ver."""
        pipeline = _pipeline_with_samples(self.db_path)
        first = pipeline.switch_view_and_propagate(FAMILY_A, "gen_v1_legacy_desk", 0)
        self.assertEqual(first["activation_receipt"]["optimistic_ver"], 1)
        self.assertFalse(first["cutover_receipt"]["is_retry"])

        # Replay the completed write with the same expected version.
        replay = pipeline.switch_view_and_propagate(FAMILY_A, "gen_v1_legacy_desk", 0)
        self.assertEqual(replay["activation_receipt"]["optimistic_ver"], 1)
        self.assertEqual(replay["activation_receipt"]["reason_code"], ReasonCode.IDEMPOTENT_REPLAY)
        self.assertTrue(replay["cutover_receipt"]["is_retry"])
        self.assertTrue(replay["cutover_receipt"]["version_unchanged"])

        active = pipeline.schema_vault.get_active_generation(FAMILY_A)
        assert active is not None
        self.assertEqual(active.optimistic_ver, 1)

    def test_activated_generation_cannot_be_rewritten_in_place(self) -> None:
        """Re-registering an activated generation with new content is rejected."""
        pipeline = _pipeline_with_samples(self.db_path)
        pipeline.switch_view_and_propagate(FAMILY_A, "gen_v1_legacy_desk", 0)
        mutated = FeatureViewGeneration.from_dict(self.bookings["view_generation_v1"])
        mutated = FeatureViewGeneration(
            generation_id=mutated.generation_id,
            view_family=mutated.view_family,
            schema_version=mutated.schema_version,
            effective_from=mutated.effective_from,
            effective_until=mutated.effective_until,
            slots=(FeatureSlotSpec(name="open_desk_ratio_pct", default_value=42.0),),
        )
        with self.assertRaises(ActivatedGenerationImmutableError) as ctx:
            pipeline.schema_vault.register_generation(mutated)
        self.assertEqual(ctx.exception.reason_code, ReasonCode.ACTIVATED_GENERATION_IMMUTABLE)

    def test_late_old_batch_cannot_resurrect_drained_cache(self) -> None:
        """A write for a superseded generation is rejected, keeping zero old residue."""
        pipeline = _pipeline_with_samples(self.db_path)
        pipeline.switch_view_and_propagate(FAMILY_A, "gen_v1_legacy_desk", 0)
        v1 = pipeline.schema_vault.get_active_generation(FAMILY_A)
        assert v1 is not None
        pipeline.density_norm.fit_and_normalize(_obs("late"), generation=v1, use_cache=True)

        pipeline.switch_view_and_propagate(
            FAMILY_A, "gen_v2_unified_desk", expected_version=v1.optimistic_ver
        )
        # Late old-generation batch after cutover.
        report = pipeline.density_norm.fit_and_normalize(
            _obs("late"), generation_id=v1.generation_id,
            generation_hash=v1.generation_hash, use_cache=True,
        )
        self.assertTrue(report.cache_write_rejected)

        entries = pipeline.density_norm.get_cache_entries()
        old_valid = [
            e for e in entries
            if e["generation_id"] == v1.generation_id and e["status"] == "valid"
        ]
        self.assertEqual(old_valid, [], "late old batch must not resurrect a drained cache")

        rep = pipeline.audit.reconcile_generation(FAMILY_A)
        self.assertTrue(rep.is_consistent)
        self.assertEqual(rep.obsolete_valid_entries, 0)

    def test_cutover_receipt_exposes_coexistence_and_foreign_isolation(self) -> None:
        """The cutover receipt records coexistence scope and leaves the other family untouched."""
        pipeline = _pipeline_with_samples(self.db_path)
        pipeline.switch_view_and_propagate(FAMILY_A, "gen_v1_legacy_desk", 0)

        # Warm a family-A old-generation cache, then seed a second family's active cache.
        v1 = pipeline.schema_vault.get_active_generation(FAMILY_A)
        assert v1 is not None
        pipeline.density_norm.fit_and_normalize(_obs("family_a"), generation=v1, use_cache=True)

        pipeline.schema_vault.register_generation(_gen_b("b_v1", 1, "2026-09-01T00:00:00Z", None))
        pipeline.switch_view_and_propagate(FAMILY_B, "b_v1", 0)
        active_b = pipeline.schema_vault.get_active_generation(FAMILY_B)
        assert active_b is not None
        pipeline.density_norm.fit_and_normalize(
            [OccupancyObservation(park_id="bp", metric_name="suite_metric", value=0.6),
             OccupancyObservation(park_id="bp2", metric_name="suite_metric", value=0.9)],
            generation=active_b, use_cache=True,
        )

        result = pipeline.switch_view_and_propagate(
            FAMILY_A, "gen_v2_unified_desk", expected_version=1
        )
        cut = result["cutover_receipt"]
        self.assertTrue(cut["zero_residue_verified"])
        self.assertEqual(cut["reconciliation"]["obsolete_valid_entries"], 0)
        self.assertEqual(cut["coexistence"]["drained_cache_count"], 1)
        self.assertEqual(cut["coexistence"]["foreign_untouched_count"], 1)
        self.assertFalse(cut["coexistence"]["in_flight_protected"])
        b_entries = [e for e in pipeline.density_norm.get_cache_entries()
                     if e["generation_id"] == "b_v1"]
        self.assertEqual(b_entries[0]["status"], "valid")

    def test_in_flight_pin_protects_old_generation_across_cutover(self) -> None:
        """An in-flight old-generation read pinned before cutover remains valid, then drains."""
        pipeline = _pipeline_with_samples(self.db_path)
        pipeline.switch_view_and_propagate(FAMILY_A, "gen_v1_legacy_desk", 0)
        v1 = pipeline.schema_vault.get_active_generation(FAMILY_A)
        assert v1 is not None
        report = pipeline.density_norm.fit_and_normalize(_obs("flight"), generation=v1, use_cache=True)
        self.assertFalse(report.cache_hit)

        # Simulate an in-flight request pinning the old entry.
        pinned = pin_cache_entry(
            pipeline.db_path,
            stage_name="desk_density_norm",
            cache_key=report.cache_key,
            ttl_seconds=30,
        )
        self.assertTrue(pinned)

        result = pipeline.switch_view_and_propagate(
            FAMILY_A, "gen_v2_unified_desk", expected_version=v1.optimistic_ver
        )
        cut = result["cutover_receipt"]
        self.assertTrue(cut["coexistence"]["in_flight_protected"])
        self.assertEqual(cut["coexistence"]["retained_cache_count"], 1)

        # The in-flight reader can still hit the old entry within its lease.
        replay = pipeline.density_norm.fit_and_normalize(
            _obs("flight"), generation_id=v1.generation_id,
            generation_hash=v1.generation_hash, use_cache=True,
        )
        self.assertTrue(replay.cache_hit)

        from cowork_desk_feats.core.cache_coexistence import CoexistencePolicy
        later = "2030-01-01T00:00:00Z"
        plan = sweep_expired_coexistence(
            pipeline.db_path,
            view_family=FAMILY_A,
            policy=CoexistencePolicy(retention_seconds=0, max_coexisting_generations=2),
            now=later,
        )
        self.assertEqual(plan.drained_cache_count, 1)
        rep = pipeline.audit.reconcile_generation(FAMILY_A)
        self.assertTrue(rep.is_consistent)
        self.assertEqual(rep.obsolete_valid_entries, 0)


def _pipeline_with_samples(db_path: Path) -> CoworkFeaturePipeline:
    """Build a pipeline with both sample generations registered."""
    pipeline = CoworkFeaturePipeline(db_path=db_path)
    bookings = load_json_dataset(SAMPLE_DIR / "cowork_bookings_stream.json")
    pipeline.schema_vault.register_generation(
        FeatureViewGeneration.from_dict(bookings["view_generation_v1"])
    )
    pipeline.schema_vault.register_generation(
        FeatureViewGeneration.from_dict(bookings["view_generation_v2"])
    )
    return pipeline


if __name__ == "__main__":
    unittest.main()
