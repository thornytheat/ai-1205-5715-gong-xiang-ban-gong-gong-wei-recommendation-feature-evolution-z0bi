"""Service facade for hub_schema_vault feature-view lifecycle and cross-gen bridging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cowork_desk_feats.core.cache_coexistence import CoexistencePolicy
from cowork_desk_feats.core.hub_sqlite import connect_wal
from cowork_desk_feats.hub_schema_vault.contracts import (
    BridgedFeatureFrame,
    FeatureViewGeneration,
    GenerationSummary,
    ViewActivationReceipt,
    WindowConflictReport,
)
from cowork_desk_feats.hub_schema_vault.vault_wal import (
    bridge_feature_payload,
    compute_generation_hash,
    fetch_active_summary,
    register_generation_wal,
    resolve_generation_at_timestamp,
    switch_generation_wal,
)


class HubSchemaVaultService:
    """Manages coworking feature-view generations, WAL optimistic switches, and slot bridging."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = db_path

    def register_generation(
        self,
        generation: FeatureViewGeneration | dict[str, Any],
        strict_window: bool = True,
        allow_activated_rewrite: bool = False,
    ) -> dict[str, Any]:
        spec = (
            generation
            if isinstance(generation, FeatureViewGeneration)
            else FeatureViewGeneration.from_dict(generation)
        )
        gen_hash, conflict = register_generation_wal(
            self.db_path,
            spec,
            strict_window=strict_window,
            allow_activated_rewrite=allow_activated_rewrite,
        )
        return {
            "generation_id": spec.generation_id,
            "view_family": spec.view_family,
            "generation_hash": gen_hash,
            "window_conflict": conflict.to_dict(),
        }

    def switch_generation(
        self,
        view_family: str,
        target_generation_id: str,
        expected_version: int,
        coexistence_policy: CoexistencePolicy | None = None,
    ) -> ViewActivationReceipt:
        return switch_generation_wal(
            self.db_path,
            view_family=view_family,
            target_generation_id=target_generation_id,
            expected_version=expected_version,
            coexistence_policy=coexistence_policy,
        )

    def rollback_generation(
        self,
        view_family: str,
        rollback_generation_id: str,
        expected_version: int,
        coexistence_policy: CoexistencePolicy | None = None,
    ) -> ViewActivationReceipt:
        return switch_generation_wal(
            self.db_path,
            view_family=view_family,
            target_generation_id=rollback_generation_id,
            expected_version=expected_version,
            coexistence_policy=coexistence_policy,
        )

    def get_active_generation(self, view_family: str = "cowork_desk_rank") -> GenerationSummary | None:
        return fetch_active_summary(self.db_path, view_family)

    def get_generation_spec(self, view_family: str, generation_id: str) -> FeatureViewGeneration | None:
        with connect_wal(self.db_path) as conn:
            row = conn.execute(
                "SELECT spec_json FROM feature_view_generations WHERE view_family = ? AND generation_id = ?",
                (view_family, generation_id),
            ).fetchone()
        if row is None:
            return None
        return FeatureViewGeneration.from_dict(json.loads(row["spec_json"]))

    def resolve_at(self, view_family: str, timestamp: str) -> FeatureViewGeneration | None:
        return resolve_generation_at_timestamp(self.db_path, view_family, timestamp)

    def list_generations(self, view_family: str = "cowork_desk_rank") -> list[dict[str, Any]]:
        with connect_wal(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT generation_id, schema_version, effective_from, effective_until,
                       parent_generation_id, generation_hash, status
                FROM feature_view_generations
                WHERE view_family = ?
                ORDER BY schema_version ASC, effective_from ASC
                """,
                (view_family,),
            ).fetchall()
        return [dict(row) for row in rows]

    def bridge_record(
        self,
        source_gen: FeatureViewGeneration,
        target_gen: FeatureViewGeneration,
        raw_features: dict[str, Any],
    ) -> BridgedFeatureFrame:
        return bridge_feature_payload(source_gen, target_gen, raw_features)

    @staticmethod
    def generation_fingerprint(generation: FeatureViewGeneration) -> str:
        return compute_generation_hash(generation)
