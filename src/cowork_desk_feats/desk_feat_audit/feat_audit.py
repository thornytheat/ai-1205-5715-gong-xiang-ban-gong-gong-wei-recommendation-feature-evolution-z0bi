"""SQLite WAL audit receipt persistence, generation reconciliation, and atomic export."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from cowork_desk_feats.core.cache_coexistence import CoexistencePolicy, plan_family_coexistence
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


def _parse_ts(ts: Any) -> datetime | None:
    if ts is None:
        return None
    normalized = str(ts).strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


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
    """Verify downstream cache generation hashes against active_view_pointer.

    Reconciliation is family-scoped: caches owned by another view family are excluded, so
    switching ``view_family`` A never reports (or repairs) family B's valid caches. A
    same-family non-active entry that is still ``valid`` is admissible only while it is a
    scoped coexistence member (bounded by the family's coexistence cap and carrying an
    in-flight lease); any other obsolete-yet-valid entry is a defect to reconcile away.
    """
    now = utc_now_iso()
    policy = CoexistencePolicy()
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

        if auto_repair_stale and active_gen_hash is not None and active_gen_id is not None:
            conn.execute("BEGIN IMMEDIATE")
            try:
                plan_family_coexistence(
                    conn,
                    view_family=view_family,
                    active_generation_id=active_gen_id,
                    active_generation_hash=active_gen_hash,
                    now=now,
                    policy=policy,
                    apply=True,
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        cache_rows = conn.execute(
            """
            SELECT e.stage_name, e.cache_key, e.generation_id, e.generation_hash, e.status,
                   c.view_family AS owner_family, c.phase AS phase,
                   c.pinned_until AS pinned_until, c.last_read_at AS last_read_at,
                   g.view_family AS generation_family
            FROM stage_cache_entries e
            LEFT JOIN stage_cache_coexistence c
              ON c.stage_name = e.stage_name AND c.cache_key = e.cache_key
            LEFT JOIN feature_view_generations g
              ON g.generation_id = e.generation_id
            """
        ).fetchall()
        audit_cnt_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM audit_receipts WHERE view_family = ?",
            (view_family,),
        ).fetchone()
        total_events = int(audit_cnt_row["cnt"]) if audit_cnt_row is not None else 0

        stage_names = sorted(set(MONITORED_STAGES) | {str(r["stage_name"]) for r in cache_rows})
        stage_statuses: list[StageCacheAuditStatus] = []
        obsolete_total = 0
        coexistence_total = 0

        for stage in stage_names:
            matching = [r for r in cache_rows if str(r["stage_name"]) == stage]
            valid_curr = 0
            valid_obs = 0
            coexist = 0
            stale_cnt = 0
            for row in matching:
                owner = row["owner_family"] or row["generation_family"]
                if owner is not None and str(owner) != view_family:
                    continue
                if str(row["status"]) != "valid":
                    stale_cnt += 1
                    continue
                if active_gen_hash is not None and str(row["generation_hash"]) == active_gen_hash:
                    valid_curr += 1
                elif _is_admissible_coexistence(row, now, policy):
                    coexist += 1
                else:
                    valid_obs += 1
            obsolete_total += valid_obs
            coexistence_total += coexist
            stage_statuses.append(
                StageCacheAuditStatus(
                    stage_name=stage,
                    valid_current_count=valid_curr,
                    valid_obsolete_count=valid_obs,
                    stale_count=stale_cnt,
                    valid_coexisting_count=coexist,
                )
            )

    is_consistent = obsolete_total == 0
    if is_consistent and coexistence_total > 0:
        reason = ReasonCode.CACHE_COEXISTENCE_RETAINED
    elif is_consistent:
        reason = ReasonCode.GENERATION_RECONCILED
    else:
        reason = ReasonCode.STALE_CACHE_INVALIDATED
    return GenerationReconciliationReport(
        view_family=view_family,
        active_generation_id=active_gen_id,
        active_generation_hash=active_gen_hash,
        optimistic_ver=optimistic_ver,
        is_consistent=is_consistent,
        obsolete_valid_entries=obsolete_total,
        total_audit_events=total_events,
        stage_statuses=tuple(stage_statuses),
        coexisting_valid_entries=coexistence_total,
        reason_code=reason,
    )


def _is_admissible_coexistence(row, now_iso: str, policy: CoexistencePolicy) -> bool:
    """An old same-family valid entry may survive only as an in-flight/draining member."""
    pinned_until = _parse_ts(row["pinned_until"])
    last_read = _parse_ts(row["last_read_at"])
    now_dt = _parse_ts(now_iso)
    if now_dt is None:
        return False
    if pinned_until is not None and pinned_until >= now_dt:
        return True
    if (
        policy.in_flight_grace_seconds > 0
        and last_read is not None
        and (now_dt - last_read).total_seconds() <= policy.in_flight_grace_seconds
    ):
        return True
    phase = row["phase"]
    return phase in ("in_flight", "draining")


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
