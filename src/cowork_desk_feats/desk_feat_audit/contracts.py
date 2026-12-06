"""Contracts for cross-module feature generation audit ledger and reconciliation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AuditReceiptRecord:
    """Persisted audit event capturing generation switches, invalidations, or fallback verdicts."""

    receipt_id: str
    event_type: str
    view_family: str
    generation_id: str
    generation_hash: str
    reason_code: str
    affected_stages: tuple[str, ...]
    details: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "event_type": self.event_type,
            "view_family": self.view_family,
            "generation_id": self.generation_id,
            "generation_hash": self.generation_hash,
            "reason_code": self.reason_code,
            "affected_stages": list(self.affected_stages),
            "details": dict(self.details),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class StageCacheAuditStatus:
    """Cache consistency breakdown for a single downstream stage."""

    stage_name: str
    valid_current_count: int
    valid_obsolete_count: int
    stale_count: int
    valid_coexisting_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationReconciliationReport:
    """Cross-module reconciliation verifying all active caches match the active generation."""

    view_family: str
    active_generation_id: str | None
    active_generation_hash: str | None
    optimistic_ver: int
    is_consistent: bool
    obsolete_valid_entries: int
    total_audit_events: int
    stage_statuses: tuple[StageCacheAuditStatus, ...] = field(default_factory=tuple)
    coexisting_valid_entries: int = 0
    reason_code: str = "GENERATION_RECONCILED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_family": self.view_family,
            "active_generation_id": self.active_generation_id,
            "active_generation_hash": self.active_generation_hash,
            "optimistic_ver": self.optimistic_ver,
            "is_consistent": self.is_consistent,
            "obsolete_valid_entries": self.obsolete_valid_entries,
            "total_audit_events": self.total_audit_events,
            "stage_statuses": [s.to_dict() for s in self.stage_statuses],
            "coexisting_valid_entries": self.coexisting_valid_entries,
            "reason_code": self.reason_code,
        }
