"""Independent unit tests for desk_feat_audit."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from cowork_desk_feats.core.hub_sqlite import ReasonCode, connect_wal, utc_now_iso
from cowork_desk_feats.desk_feat_audit import DeskFeatAuditService


class TestDeskFeatAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "audit.sqlite"
        self.svc = DeskFeatAuditService(self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_record_and_query_audit_receipts(self) -> None:
        """Records generation switch events and queries them in reverse chronological order."""
        r1 = self.svc.record_event(
            event_type="VIEW_GENERATION_SWITCH",
            view_family="cowork_desk_rank",
            generation_id="gen_v1",
            generation_hash="h_v1",
            reason_code=ReasonCode.OK,
            affected_stages=("desk_density_norm",),
            details={"optimistic_ver": 1},
        )
        r2 = self.svc.record_event(
            event_type="VIEW_GENERATION_SWITCH",
            view_family="cowork_desk_rank",
            generation_id="gen_v2",
            generation_hash="h_v2",
            reason_code=ReasonCode.STALE_CACHE_INVALIDATED,
            affected_stages=("desk_density_norm", "new_park_fallback", "cowork_vector_assembler"),
            details={"optimistic_ver": 2},
        )
        receipts = self.svc.list_receipts(view_family="cowork_desk_rank", limit=10)
        self.assertEqual(len(receipts), 2)
        self.assertEqual(receipts[0].receipt_id, r2.receipt_id)
        self.assertEqual(receipts[1].receipt_id, r1.receipt_id)

    def test_reconcile_detects_obsolete_valid_cache_entries(self) -> None:
        """Reconciliation flags valid cache entries belonging to obsolete generation_hash."""
        now = utc_now_iso()
        with connect_wal(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO active_view_pointer (view_family, active_generation_id, generation_hash, optimistic_ver, updated_at)
                VALUES ('cowork_desk_rank', 'gen_v2', 'hash_v2', 2, ?)
                """,
                (now,),
            )
            conn.execute(
                """
                INSERT INTO stage_cache_entries (stage_name, cache_key, generation_id, generation_hash, config_hash, payload_json, status, updated_at)
                VALUES ('desk_density_norm', 'k_old', 'gen_v1', 'hash_v1', 'c1', '{}', 'valid', ?)
                """,
                (now,),
            )

        rep_bad = self.svc.reconcile_generation("cowork_desk_rank", auto_repair_stale=False)
        self.assertFalse(rep_bad.is_consistent)
        self.assertEqual(rep_bad.obsolete_valid_entries, 1)

        rep_fixed = self.svc.reconcile_generation("cowork_desk_rank", auto_repair_stale=True)
        self.assertTrue(rep_fixed.is_consistent)
        self.assertEqual(rep_fixed.obsolete_valid_entries, 0)

    def test_reconcile_clean_when_all_caches_match_active_hash(self) -> None:
        """Reconciliation reports consistent=True when active caches match active_generation_hash."""
        now = utc_now_iso()
        with connect_wal(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO active_view_pointer (view_family, active_generation_id, generation_hash, optimistic_ver, updated_at)
                VALUES ('cowork_desk_rank', 'gen_v2', 'hash_v2', 2, ?)
                """,
                (now,),
            )
            for stage in ("desk_density_norm", "new_park_fallback", "cowork_vector_assembler"):
                conn.execute(
                    """
                    INSERT INTO stage_cache_entries (stage_name, cache_key, generation_id, generation_hash, config_hash, payload_json, status, updated_at)
                    VALUES (?, ?, 'gen_v2', 'hash_v2', 'c2', '{}', 'valid', ?)
                    """,
                    (stage, f"key_{stage}", now),
                )

        rep = self.svc.reconcile_generation("cowork_desk_rank")
        self.assertTrue(rep.is_consistent)
        self.assertEqual(rep.reason_code, ReasonCode.GENERATION_RECONCILED)

    def test_export_snapshot_atomic_writes_valid_json(self) -> None:
        """Atomic snapshot export produces readable JSON containing reconciliation and receipts."""
        self.svc.record_event(
            event_type="PIPELINE_RUN_COMPLETE",
            view_family="cowork_desk_rank",
            generation_id="gen_v2",
            generation_hash="h_v2",
            reason_code=ReasonCode.OK,
            affected_stages=("desk_density_norm",),
        )
        out_path = Path(self.tmp_dir.name) / "audit_snapshot.json"
        written = self.svc.export_snapshot(out_path, view_family="cowork_desk_rank")
        self.assertTrue(written.is_file())
        loaded = json.loads(written.read_text(encoding="utf-8"))
        self.assertIn("reconciliation", loaded)
        self.assertEqual(len(loaded["receipts"]), 1)

    def test_filter_receipts_by_event_type(self) -> None:
        """Event type filter isolates matching audit records cleanly."""
        self.svc.record_event("EVENT_A", "cowork_desk_rank", "g1", "h1", ReasonCode.OK, ())
        self.svc.record_event("EVENT_B", "cowork_desk_rank", "g1", "h1", ReasonCode.OK, ())
        only_b = self.svc.list_receipts(view_family="cowork_desk_rank", event_type="EVENT_B")
        self.assertEqual(len(only_b), 1)
        self.assertEqual(only_b[0].event_type, "EVENT_B")

    def test_wal_journal_mode_enabled_on_db(self) -> None:
        """Audit SQLite persistence operates in WAL mode."""
        self.svc.record_event("INIT", "cowork_desk_rank", "g1", "h1", ReasonCode.OK, ())
        conn = sqlite3.connect(str(self.db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(str(mode).lower(), "wal")
