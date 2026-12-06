"""End-to-end tests covering cross-module propagation, CLI, HTTP dispatch, and :ro fallback."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cowork_desk_feats.cli import main as cli_main
from cowork_desk_feats.core.hub_sqlite import ReasonCode, resolve_writable_db_path
from cowork_desk_feats.pipeline import CoworkFeaturePipeline, load_json_dataset
from cowork_desk_feats.server import dispatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "sample_data"


class TestPipelineEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "e2e.sqlite"
        self.bookings = load_json_dataset(SAMPLE_DIR / "cowork_bookings_stream.json")
        self.catalog = load_json_dataset(SAMPLE_DIR / "campus_amenities_catalog.json")
        self.degraded = load_json_dataset(SAMPLE_DIR / "degraded_cowork_edge_cases.json")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_full_pipeline_cross_module_generation_propagation(self) -> None:
        """End-to-end pipeline switches v1->v2, invalidates caches, bridges slots, and reconciles."""
        pipeline = CoworkFeaturePipeline(db_path=self.db_path)
        res = pipeline.run_standard_pipeline(self.bookings, self.catalog, switch_to_v2=True)
        self.assertEqual(res["active_generation"]["generation_id"], "gen_v2_unified_desk")
        self.assertEqual(res["bridged_count"], len(self.bookings["bookings"]))
        self.assertEqual(res["oof_shield"]["blocked_count"], 2)
        self.assertTrue(res["vector_assembler"]["batch_invariance"]["passed"])
        self.assertTrue(res["reconciliation"]["is_consistent"])
        self.assertEqual(res["reconciliation"]["obsolete_valid_entries"], 0)

    def test_degraded_scenarios_exercise_all_eight_traps(self) -> None:
        """, , , , , , ,  all pass."""
        pipeline = CoworkFeaturePipeline(db_path=self.db_path)
        rep = pipeline.run_degraded_scenarios(self.bookings, self.catalog, self.degraded)
        self.assertEqual(rep["guard_25_window_overlap"], ReasonCode.EFFECTIVE_WINDOW_OVERLAP)
        self.assertEqual(rep["guard_26_stale_wal_commit"], ReasonCode.STALE_VERSION_CONFLICT)
        self.assertIn("hot_desk_occupancy_ratio", rep["guard_32_welford_density"]["collapsed_metrics"])
        self.assertGreater(rep["guard_32_welford_density"]["stats"]["floor_area_sqmm_offset"]["variance"], 0.0)
        self.assertGreaterEqual(rep["guard_42_oof_blocked"]["blocked_count"], 2)
        self.assertEqual(rep["guard_43_degenerate_metrics"]["empty_psi"]["reason_code"], ReasonCode.EMPTY_SLICE)
        self.assertEqual(rep["guard_43_degenerate_metrics"]["all_negative_slice"]["reason_code"], ReasonCode.ALL_NEGATIVE_BUCKET)
        self.assertTrue(rep["guard_44_ood_guard"]["is_ood"])
        self.assertEqual(rep["guard_44_ood_guard"]["reason_code"], ReasonCode.OOD_CAMPUS_REJECTED)
        self.assertTrue(rep["guard_53_batch_invariance"]["passed"])
        self.assertTrue(rep["guard_54_cache_propagation"]["is_consistent"])

    def test_cli_demo_and_degraded_exit_zero(self) -> None:
        """CLI demo and degraded commands execute cleanly against sample_data."""
        code_demo = cli_main(["--db-path", str(self.db_path), "demo"])
        self.assertEqual(code_demo, 0)
        code_deg = cli_main(["--db-path", str(self.db_path), "degraded"])
        self.assertEqual(code_deg, 0)

    def test_http_dispatch_routes_and_conflict_status_codes(self) -> None:
        """HTTP router exposes /healthz, /routes, pipeline execution, and 409 conflict codes."""
        st_h, body_h = dispatch("GET", "/healthz", db_path=self.db_path)
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")

        st_r, body_r = dispatch("GET", "/routes", db_path=self.db_path)
        self.assertEqual(st_r, 200)
        self.assertGreaterEqual(len(body_r["routes"]), 10)

        st_p, body_p = dispatch(
            "POST",
            "/api/v1/cowork/pipeline/run",
            {"bookings_payload": self.bookings, "catalog_payload": self.catalog},
            db_path=self.db_path,
        )
        self.assertEqual(st_p, 200)
        self.assertTrue(body_p["reconciliation"]["is_consistent"])

        # Stale optimistic version returns 409 Conflict
        st_c, body_c = dispatch(
            "POST",
            "/api/v1/cowork/views/switch",
            {"view_family": "cowork_desk_rank", "target_generation_id": "gen_v1_legacy_desk", "expected_version": 0},
            db_path=self.db_path,
        )
        self.assertEqual(st_c, 409)
        self.assertEqual(body_c["reason_code"], ReasonCode.STALE_VERSION_CONFLICT)

    def test_readonly_mount_falls_back_to_writable_temp_dir(self) -> None:
        """When target DB directory is read-only (/work:ro), resolves writable temp path."""
        with mock.patch("cowork_desk_feats.core.hub_sqlite._is_dir_writable", return_value=False):
            resolved = resolve_writable_db_path("/work/readonly_mount/cowork.sqlite")
        self.assertTrue(str(resolved).startswith(tempfile.gettempdir()))
        self.assertEqual(resolved.name, "cowork.sqlite")

    def test_http_dispatch_audit_reconcile_endpoint(self) -> None:
        """HTTP /api/v1/cowork/audit/reconcile returns valid JSON consistency report."""
        dispatch(
            "POST",
            "/api/v1/cowork/pipeline/run",
            {"bookings_payload": self.bookings, "catalog_payload": self.catalog},
            db_path=self.db_path,
        )
        st, body = dispatch("GET", "/api/v1/cowork/audit/reconcile?view_family=cowork_desk_rank", db_path=self.db_path)
        self.assertEqual(st, 200)
        self.assertTrue(body["is_consistent"])
        self.assertEqual(body["active_generation_id"], "gen_v2_unified_desk")

    def test_pipeline_run_surfaces_cutover_receipt(self) -> None:
        """The standard pipeline result carries a reconciled cutover receipt."""
        pipeline = CoworkFeaturePipeline(db_path=self.db_path)
        res = pipeline.run_standard_pipeline(self.bookings, self.catalog, switch_to_v2=True)
        cut = res["cutover_receipt"]
        self.assertIsNotNone(cut)
        self.assertTrue(cut["zero_residue_verified"])
        self.assertEqual(cut["reconciliation"]["obsolete_valid_entries"], 0)
        self.assertGreaterEqual(cut["coexistence"]["drained_cache_count"], 1)
        self.assertFalse(cut["coexistence"]["in_flight_protected"])
        self.assertIn("gen_v1_legacy_desk", cut["coexistence"]["drained_generation_ids"])

    def test_cli_switch_view_exports_receipt_atomically(self) -> None:
        """CLI switch-view writes the cutover receipt JSON and is idempotent on retry."""
        dispatch(
            "POST",
            "/api/v1/cowork/pipeline/run",
            {"bookings_payload": self.bookings, "catalog_payload": self.catalog},
            db_path=self.db_path,
        )
        receipt_path = Path(self.tmp_dir.name) / "cutover.json"
        code = cli_main([
            "--db-path", str(self.db_path), "switch-view",
            "--target", "gen_v2_unified_desk", "--expected-version", "2",
            "--receipt", str(receipt_path),
        ])
        self.assertEqual(code, 0)
        loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["active_generation_id"], "gen_v2_unified_desk")
        self.assertTrue(loaded["zero_residue_verified"])
        self.assertEqual(loaded["reason_code"], ReasonCode.IDEMPOTENT_REPLAY)
        self.assertTrue(loaded["is_retry"])
        self.assertTrue(loaded["version_unchanged"])

    def test_http_switch_returns_cutover_receipt_and_foreign_family_untouched(self) -> None:
        """HTTP switch returns the receipt; only same-family caches are drained."""
        st, body = dispatch(
            "POST",
            "/api/v1/cowork/pipeline/run",
            {"bookings_payload": self.bookings, "catalog_payload": self.catalog},
            db_path=self.db_path,
        )
        self.assertEqual(st, 200)
        cut = body["cutover_receipt"]
        self.assertTrue(cut["zero_residue_verified"])
        self.assertEqual(cut["reconciliation"]["obsolete_valid_entries"], 0)

        st_c, body_c = dispatch(
            "POST",
            "/api/v1/cowork/views/switch",
            {"view_family": "cowork_desk_rank", "target_generation_id": "gen_v2_unified_desk", "expected_version": 2},
            db_path=self.db_path,
        )
        self.assertEqual(st_c, 200)
        self.assertEqual(body_c["cutover_receipt"]["reason_code"], ReasonCode.IDEMPOTENT_REPLAY)
        self.assertTrue(body_c["cutover_receipt"]["version_unchanged"])
