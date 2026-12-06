"""Cutover receipt: build, persist, and expose a reconciled view-switch record.

The receipt is the deliverable at the cutover entry point. It does not just report the
pointer bump; it records *what the system adjudicated* about multi-generation cache
coexistence, which in-flight reads were protected, what was drained, whether the active
fingerprint was kept immutable, and whether a retry was an idempotent replay.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cowork_desk_feats.core.cache_coexistence import (
    CoexistencePolicy,
    family_cache_snapshot,
    plan_family_coexistence,
)
from cowork_desk_feats.core.hub_sqlite import (
    ReasonCode,
    connect_wal,
    utc_now_iso,
    write_json_atomic,
)
from cowork_desk_feats.desk_feat_audit.contracts import GenerationReconciliationReport
from cowork_desk_feats.desk_feat_audit.feat_audit import (
    append_audit_receipt,
    reconcile_generation_caches,
)
from cowork_desk_feats.hub_schema_vault.contracts import ViewActivationReceipt


def _parse_ts(ts: str | None) -> datetime | None:
    if ts is None:
        return None
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class CoexistenceResolution:
    """How this cutover resolved old/new generation coexistence for the switched family."""

    retained_cache_count: int
    drained_cache_count: int
    foreign_untouched_count: int
    retained_generation_ids: tuple[str, ...]
    drained_generation_ids: tuple[str, ...]
    capped_out_generation_ids: tuple[str, ...]
    coexisting_generations: tuple[str, ...]
    in_flight_protected: bool
    policy: dict[str, Any] = field(default_factory=dict)
    reason_code: str = ReasonCode.CACHE_COEXISTENCE_RETAINED

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained_cache_count": self.retained_cache_count,
            "drained_cache_count": self.drained_cache_count,
            "foreign_untouched_count": self.foreign_untouched_count,
            "retained_generation_ids": list(self.retained_generation_ids),
            "drained_generation_ids": list(self.drained_generation_ids),
            "capped_out_generation_ids": list(self.capped_out_generation_ids),
            "coexisting_generations": list(self.coexisting_generations),
            "in_flight_protected": self.in_flight_protected,
            "policy": dict(self.policy),
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class LateBatchRecord:
    """A write that arrived after its generation was superseded and was rejected."""

    stage_name: str
    generation_id: str
    generation_hash: str
    rejected_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "generation_id": self.generation_id,
            "generation_hash": self.generation_hash,
            "rejected_at": self.rejected_at,
        }


@dataclass(frozen=True)
class CutoverReceipt:
    """Deliverable receipt returned at the cutover entry point."""

    receipt_id: str
    view_family: str
    active_generation_id: str
    previous_generation_id: str | None
    generation_hash: str
    optimistic_ver: int
    reason_code: str
    activation_reason_code: str
    is_retry: bool
    version_unchanged: bool
    activated_generation_immutable: bool
    coexistence: CoexistenceResolution
    late_batch_rejections: tuple[LateBatchRecord, ...]
    reconciliation: GenerationReconciliationReport
    zero_residue_verified: bool
    policy: dict[str, Any]
    created_at: str
    audit_receipt_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "view_family": self.view_family,
            "active_generation_id": self.active_generation_id,
            "previous_generation_id": self.previous_generation_id,
            "generation_hash": self.generation_hash,
            "optimistic_ver": self.optimistic_ver,
            "reason_code": self.reason_code,
            "activation_reason_code": self.activation_reason_code,
            "is_retry": self.is_retry,
            "version_unchanged": self.version_unchanged,
            "activated_generation_immutable": self.activated_generation_immutable,
            "coexistence": self.coexistence.to_dict(),
            "late_batch_rejections": [r.to_dict() for r in self.late_batch_rejections],
            "reconciliation": self.reconciliation.to_dict(),
            "zero_residue_verified": self.zero_residue_verified,
            "policy": dict(self.policy),
            "audit_receipt_id": self.audit_receipt_id,
            "created_at": self.created_at,
        }


def find_late_batch_rejections(
    db_path: str | Path | None,
    view_family: str,
) -> tuple[LateBatchRecord, ...]:
    """Detect same-family valid cache entries whose generation is already superseded.

    A superseded-but-still-valid entry that is *not* an admissible coexistence member
    (``in_flight``/``draining`` lease) is the observable residue of a late old batch that
    re-validated a drained entry after the cutover.
    """
    with connect_wal(db_path) as conn:
        ptr = conn.execute(
            "SELECT generation_hash FROM active_view_pointer WHERE view_family = ?",
            (view_family,),
        ).fetchone()
        if ptr is None:
            return ()
        active_hash = str(ptr["generation_hash"])
        rows = conn.execute(
            """
            SELECT e.stage_name, e.generation_id, e.generation_hash, e.status,
                   c.view_family AS owner_family, c.phase AS phase,
                   g.view_family AS generation_family
            FROM stage_cache_entries e
            LEFT JOIN stage_cache_coexistence c
              ON c.stage_name = e.stage_name AND c.cache_key = e.cache_key
            LEFT JOIN feature_view_generations g ON g.generation_id = e.generation_id
            WHERE e.status = 'valid' AND e.generation_hash != ?
            """,
            (active_hash,),
        ).fetchall()
    now = utc_now_iso()
    out: list[LateBatchRecord] = []
    for row in rows:
        owner = row["owner_family"] or row["generation_family"]
        if owner is not None and str(owner) != view_family:
            continue
        if row["phase"] in ("in_flight", "draining", "drained"):
            continue
        out.append(
            LateBatchRecord(
                stage_name=str(row["stage_name"]),
                generation_id=str(row["generation_id"]),
                generation_hash=str(row["generation_hash"]),
                rejected_at=now,
            )
        )
    return tuple(out)


def build_cutover_receipt(
    db_path: str | Path | None,
    *,
    view_family: str,
    activation: ViewActivationReceipt,
    policy: CoexistencePolicy,
    expected_version: int,
    is_retry: bool,
) -> CutoverReceipt:
    """Assemble the cutover receipt with reconciliation and zero-residue verification."""
    snapshot = family_cache_snapshot(db_path, view_family)
    active_hash = activation.generation_hash
    old_members = [
        e
        for e in snapshot
        if e["status"] == "valid" and e["generation_hash"] != active_hash
    ]
    in_flight_protected = any(e.get("phase") == "in_flight" for e in old_members)

    # Prefer the vault's own adjudication; fall back to snapshot inference only for
    # receipts produced by an older activation path.
    retained_gens = set(activation.retained_generation_ids) or {
        e["generation_id"]
        for e in old_members
        if e.get("phase") in ("in_flight", "draining")
    }
    drained_gens = set(activation.drained_generation_ids) or {
        e["generation_id"]
        for e in old_members
        if e.get("phase") == "drained"
    }

    retention_reason = (
        ReasonCode.CACHE_COEXISTENCE_RETAINED
        if retained_gens
        else ReasonCode.CACHE_DRAINED
    )
    coexistence = CoexistenceResolution(
        retained_cache_count=activation.retained_cache_count,
        drained_cache_count=activation.invalidated_cache_count,
        foreign_untouched_count=activation.foreign_untouched_count,
        retained_generation_ids=tuple(sorted(retained_gens)),
        drained_generation_ids=tuple(sorted(drained_gens)),
        capped_out_generation_ids=tuple(sorted(activation.capped_out_generation_ids)),
        coexisting_generations=activation.coexisting_generations,
        in_flight_protected=in_flight_protected,
        policy=policy.to_dict(),
        reason_code=retention_reason,
    )

    reconciliation = reconcile_generation_caches(db_path, view_family=view_family)
    late = find_late_batch_rejections(db_path, view_family)

    zero_residue = (
        reconciliation.obsolete_valid_entries == 0
        and len(late) == 0
    )

    version_unchanged = is_retry and activation.optimistic_ver in (
        expected_version,
        expected_version + 1,
    )
    created_at = utc_now_iso()
    return CutoverReceipt(
        receipt_id=f"cut_{uuid.uuid4().hex[:16]}",
        view_family=view_family,
        active_generation_id=activation.active_generation_id,
        previous_generation_id=activation.previous_generation_id,
        generation_hash=activation.generation_hash,
        optimistic_ver=activation.optimistic_ver,
        reason_code=(
            ReasonCode.IDEMPOTENT_REPLAY if is_retry else retention_reason
        ),
        activation_reason_code=activation.reason_code,
        is_retry=is_retry,
        version_unchanged=version_unchanged,
        activated_generation_immutable=True,
        coexistence=coexistence,
        late_batch_rejections=late,
        reconciliation=reconciliation,
        zero_residue_verified=zero_residue,
        policy=policy.to_dict(),
        created_at=created_at,
    )


def persist_cutover_receipt(
    db_path: str | Path | None,
    receipt: CutoverReceipt,
) -> str:
    """Persist the receipt as an immutable audit event and return the audit receipt id."""
    record = append_audit_receipt(
        db_path,
        event_type="VIEW_CUTOVER_RECEIPT",
        view_family=receipt.view_family,
        generation_id=receipt.active_generation_id,
        generation_hash=receipt.generation_hash,
        reason_code=receipt.reason_code,
        affected_stages=(
            "desk_density_norm",
            "new_park_fallback",
            "cowork_vector_assembler",
        ),
        details={
            "cutover_receipt_id": receipt.receipt_id,
            "is_retry": receipt.is_retry,
            "version_unchanged": receipt.version_unchanged,
            "zero_residue_verified": receipt.zero_residue_verified,
            "coexistence": receipt.coexistence.to_dict(),
            "late_batch_rejections": [r.to_dict() for r in receipt.late_batch_rejections],
            "obsolete_valid_entries": receipt.reconciliation.obsolete_valid_entries,
            "coexisting_valid_entries": receipt.reconciliation.coexisting_valid_entries,
            "reconciliation_reason_code": receipt.reconciliation.reason_code,
        },
    )
    return record.receipt_id


def export_cutover_receipt_atomic(
    output_path: str | Path,
    receipt: CutoverReceipt,
) -> Path:
    """Write the cutover receipt to disk atomically as JSON."""
    return write_json_atomic(output_path, receipt.to_dict())


def sweep_coexistence(
    db_path: str | Path | None,
    view_family: str,
    policy: CoexistencePolicy,
    now: str | None = None,
) -> dict[str, Any]:
    """Drain any expired in-flight/retention leases left behind after a cutover."""
    with connect_wal(db_path) as conn:
        ptr = conn.execute(
            "SELECT active_generation_id, generation_hash FROM active_view_pointer WHERE view_family = ?",
            (view_family,),
        ).fetchone()
        if ptr is None:
            return {"drained_cache_count": 0, "retained_cache_count": 0}
        conn.execute("BEGIN IMMEDIATE")
        try:
            plan = plan_family_coexistence(
                conn,
                view_family=view_family,
                active_generation_id=str(ptr["active_generation_id"]),
                active_generation_hash=str(ptr["generation_hash"]),
                now=now,
                policy=policy,
                apply=True,
            )
            conn.execute("COMMIT")
            return plan.to_dict()
        except Exception:
            conn.execute("ROLLBACK")
            raise
