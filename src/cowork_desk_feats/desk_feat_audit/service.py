"""Service facade for cross-module feature evolution audit and reconciliation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from cowork_desk_feats.desk_feat_audit.contracts import (
    AuditReceiptRecord,
    GenerationReconciliationReport,
)
from cowork_desk_feats.desk_feat_audit.feat_audit import (
    append_audit_receipt,
    export_audit_bundle_atomic,
    query_audit_receipts,
    reconcile_generation_caches,
)
from cowork_desk_feats.hub_schema_vault.contracts import GenerationSummary


class DeskFeatAuditService:
    """Maintains audit receipts and verifies cross-module cache generation alignment."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = db_path

    def record_event(
        self,
        event_type: str,
        view_family: str,
        generation_id: str,
        generation_hash: str,
        reason_code: str,
        affected_stages: Sequence[str],
        details: dict[str, Any] | None = None,
    ) -> AuditReceiptRecord:
        return append_audit_receipt(
            self.db_path,
            event_type=event_type,
            view_family=view_family,
            generation_id=generation_id,
            generation_hash=generation_hash,
            reason_code=reason_code,
            affected_stages=affected_stages,
            details=details,
        )

    def record_for_generation(
        self,
        event_type: str,
        generation: GenerationSummary,
        reason_code: str,
        affected_stages: Sequence[str],
        details: dict[str, Any] | None = None,
    ) -> AuditReceiptRecord:
        return self.record_event(
            event_type=event_type,
            view_family=generation.view_family,
            generation_id=generation.generation_id,
            generation_hash=generation.generation_hash,
            reason_code=reason_code,
            affected_stages=affected_stages,
            details=details,
        )

    def reconcile_generation(
        self,
        view_family: str = "cowork_desk_rank",
        auto_repair_stale: bool = False,
    ) -> GenerationReconciliationReport:
        return reconcile_generation_caches(
            self.db_path,
            view_family=view_family,
            auto_repair_stale=auto_repair_stale,
        )

    def list_receipts(
        self,
        view_family: str | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[AuditReceiptRecord]:
        return query_audit_receipts(
            self.db_path,
            view_family=view_family,
            event_type=event_type,
            limit=limit,
        )

    def export_snapshot(
        self,
        output_path: str | Path,
        view_family: str = "cowork_desk_rank",
    ) -> Path:
        return export_audit_bundle_atomic(self.db_path, output_path=output_path, view_family=view_family)
