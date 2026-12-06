"""SQLite WAL audit receipt persistence, generation reconciliation, and atomic export."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Sequence

from cowork_desk_feats.core.hub_sqlite import (
    ReasonCode,
    connect_wal,
    utc_now_iso,
    write_json_atomic,
)
from cowork_desk_feats.desk_feat_audit.contracts import (
    AuditReceiptRecord,
    GenerationReconciliationReport,
    StageCacheAuditStatus,
)

MONITORED_STAGES = (
    "desk_density_norm",
    "new_park_fallback",
    "cowork_vector_assembler",
)


def append_audit_receipt(
    db_path: str | Path | None,
    event_type: str,
    view_family: str,
    generation_id: str,
    generation_hash: str,
    reason_code: str,
    affected_stages: Sequence[str],
    details: dict[str, Any] | None = None,
) -> AuditReceiptRecord:
    """Persist an immutable audit receipt into SQLite WAL."""
    receipt_id = f"rcpt_{uuid.uuid4().hex[:16]}"
    now = utc_now_iso()
    stages_tuple = tuple(str(s) for s in affected_stages)
    detail_map = dict(details or {})

    with connect_wal(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO audit_receipts (
                    receipt_id, event_type, view_family, generation_id, generation_hash,
                    reason_code, affected_stages_json, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt_id,
                    event_type,
                    view_family,
                    generation_id,
                    generation_hash,
                    reason_code,
                    json.dumps(list(stages_tuple), ensure_ascii=False),
                    json.dumps(detail_map, sort_keys=True, ensure_ascii=False),
                    now,
                ),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    return AuditReceiptRecord(
        receipt_id=receipt_id,
        event_type=event_type,
        view_family=view_family,
        generation_id=generation_id,
        generation_hash=generation_hash,
        reason_code=reason_code,
        affected_stages=stages_tuple,
        details=detail_map,
        created_at=now,
    )


def query_audit_receipts(
    db_path: str | Path | None,
    view_family: str | None = None,
    event_type: str | None = None,
    limit: int = 100,
) -> list[AuditReceiptRecord]:
    """Query recent audit receipts filtered by view_family and/or event_type."""
    clauses: list[str] = []
    params: list[Any] = []
    if view_family:
        clauses.append("view_family = ?")
        params.append(view_family)
    if event_type:
        clauses.append("event_type = ?")
        params.append(event_type)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT receipt_id, event_type, view_family, generation_id, generation_hash,
               reason_code, affected_stages_json, details_json, created_at
        FROM audit_receipts
        {where_sql}
        ORDER BY rowid DESC
        LIMIT ?
    """
    params.append(max(1, int(limit)))

    with connect_wal(db_path) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()

    return [
        AuditReceiptRecord(
            receipt_id=str(row["receipt_id"]),
            event_type=str(row["event_type"]),
            view_family=str(row["view_family"]),
            generation_id=str(row["generation_id"]),
            generation_hash=str(row["generation_hash"]),
            reason_code=str(row["reason_code"]),
            affected_stages=tuple(json.loads(row["affected_stages_json"])),
            details=json.loads(row["details_json"]),
            created_at=str(row["created_at"]),
        )
        for row in rows
    ]


def reconcile_generation_caches(
    db_path: str | Path | None,
    view_family: str = "cowork_desk_rank",
    auto_repair_stale: bool = False,
) -> GenerationReconciliationReport:
    """Verify downstream cache generation hashes against active_view_pointer."""
    now = utc_now_iso()
    with connect_wal(db_path) as conn:
        ptr = conn.execute(
            """
            SELECT active_generation_id, generation_hash, optimistic_ver
            FROM active_view_pointer
            WHERE view_family = ?
            """,
            (view_family,),
        ).fetchone()

        active_gen_id = str(ptr["active_generation_id"]) if ptr is not None else None
        active_gen_hash = str(ptr["generation_hash"]) if ptr is not None else None
        optimistic_ver = int(ptr["optimistic_ver"]) if ptr is not None else 0

        if auto_repair_stale and active_gen_hash is not None:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE stage_cache_entries
                    SET status = 'stale', updated_at = ?
                    WHERE status = 'valid' AND generation_hash != ?
                    """,
                    (now, active_gen_hash),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        cache_rows = conn.execute(
            "SELECT stage_name, generation_hash, status FROM stage_cache_entries"
        ).fetchall()
        audit_cnt_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM audit_receipts WHERE view_family = ?",
            (view_family,),
        ).fetchone()
        total_events = int(audit_cnt_row["cnt"]) if audit_cnt_row is not None else 0

    stage_names = sorted(set(MONITORED_STAGES) | {str(r["stage_name"]) for r in cache_rows})
    stage_statuses: list[StageCacheAuditStatus] = []
    obsolete_total = 0

    for stage in stage_names:
        matching = [r for r in cache_rows if r["stage_name"] == stage]
        valid_curr = 0
        valid_obs = 0
        stale_cnt = 0
        for row in matching:
            if row["status"] == "valid":
                if active_gen_hash is not None and row["generation_hash"] == active_gen_hash:
                    valid_curr += 1
                else:
                    valid_obs += 1
            else:
                stale_cnt += 1
        obsolete_total += valid_obs
        stage_statuses.append(
            StageCacheAuditStatus(
                stage_name=stage,
                valid_current_count=valid_curr,
                valid_obsolete_count=valid_obs,
                stale_count=stale_cnt,
            )
        )

    is_consistent = obsolete_total == 0
    reason = ReasonCode.GENERATION_RECONCILED if is_consistent else ReasonCode.STALE_CACHE_INVALIDATED
    return GenerationReconciliationReport(
        view_family=view_family,
        active_generation_id=active_gen_id,
        active_generation_hash=active_gen_hash,
        optimistic_ver=optimistic_ver,
        is_consistent=is_consistent,
        obsolete_valid_entries=obsolete_total,
        total_audit_events=total_events,
        stage_statuses=tuple(stage_statuses),
        reason_code=reason,
    )


def export_audit_bundle_atomic(
    db_path: str | Path | None,
    output_path: str | Path,
    view_family: str = "cowork_desk_rank",
) -> Path:
    """Export reconciliation report and audit trail atomically to JSON."""
    reconciliation = reconcile_generation_caches(db_path, view_family=view_family)
    receipts = query_audit_receipts(db_path, view_family=view_family, limit=200)
    bundle = {
        "exported_at": utc_now_iso(),
        "reconciliation": reconciliation.to_dict(),
        "receipts": [r.to_dict() for r in receipts],
    }
    return write_json_atomic(output_path, bundle)
