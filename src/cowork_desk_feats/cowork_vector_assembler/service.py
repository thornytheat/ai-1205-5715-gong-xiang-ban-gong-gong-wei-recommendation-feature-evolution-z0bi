"""Service facade for batch-invariant coworking vector assembly."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from cowork_desk_feats.core.hub_sqlite import connect_wal, utc_now_iso
from cowork_desk_feats.cowork_vector_assembler.contracts import (
    AssembledBatchPacket,
    BatchInvarianceCheckResult,
    DeskFeatureInputRow,
)
from cowork_desk_feats.cowork_vector_assembler.vector_packer import (
    assemble_batch_vectors,
    verify_batch_vs_singleton_invariance,
)
from cowork_desk_feats.hub_schema_vault.contracts import GenerationSummary


class CoworkVectorAssemblerService:
    """Packs variable-length coworking features into batch-invariant dense ranking vectors."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        max_amenity_seq_len: int = 8,
        embedding_dim: int = 6,
        seed: int = 5715,
        batch_parity_tol: float = 1e-6,
    ) -> None:
        self.db_path = db_path
        self.max_amenity_seq_len = int(max_amenity_seq_len)
        self.embedding_dim = int(embedding_dim)
        self.seed = int(seed)
        self.batch_parity_tol = float(batch_parity_tol)

    def assemble_batch(
        self,
        rows: Sequence[DeskFeatureInputRow | dict[str, Any]],
        generation: GenerationSummary | None = None,
        generation_id: str = "gen_v2_unified_desk",
        generation_hash: str = "default_hash",
        use_cache: bool = True,
    ) -> AssembledBatchPacket:
        gen_id = generation.generation_id if generation is not None else generation_id
        gen_hash = generation.generation_hash if generation is not None else generation_hash
        parsed = [
            r if isinstance(r, DeskFeatureInputRow) else DeskFeatureInputRow.from_dict(r)
            for r in rows
        ]
        return assemble_batch_vectors(
            self.db_path,
            rows=parsed,
            generation_id=gen_id,
            generation_hash=gen_hash,
            max_amenity_seq_len=self.max_amenity_seq_len,
            embedding_dim=self.embedding_dim,
            seed=self.seed,
            use_cache=use_cache,
        )

    def check_batch_invariance(
        self,
        rows: Sequence[DeskFeatureInputRow | dict[str, Any]],
        generation: GenerationSummary | None = None,
        generation_id: str = "gen_v2_unified_desk",
        generation_hash: str = "default_hash",
    ) -> BatchInvarianceCheckResult:
        gen_id = generation.generation_id if generation is not None else generation_id
        gen_hash = generation.generation_hash if generation is not None else generation_hash
        parsed = [
            r if isinstance(r, DeskFeatureInputRow) else DeskFeatureInputRow.from_dict(r)
            for r in rows
        ]
        return verify_batch_vs_singleton_invariance(
            self.db_path,
            rows=parsed,
            generation_id=gen_id,
            generation_hash=gen_hash,
            max_amenity_seq_len=self.max_amenity_seq_len,
            embedding_dim=self.embedding_dim,
            seed=self.seed,
            tolerance=self.batch_parity_tol,
        )

    def invalidate_cache(
        self,
        active_generation_hash: str | None = None,
        view_family: str | None = None,
    ) -> int:
        now = utc_now_iso()
        with connect_wal(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                family = view_family
                if family is None and active_generation_hash is not None:
                    row = conn.execute(
                        "SELECT view_family FROM feature_view_generations "
                        "WHERE generation_hash = ? LIMIT 1",
                        (active_generation_hash,),
                    ).fetchone()
                    family = str(row["view_family"]) if row is not None else None
                owner_clause = ""
                owner_params: tuple[Any, ...] = ()
                if family is not None:
                    owner_clause = (
                        " AND (c.view_family = ? OR (c.view_family IS NULL AND g.view_family = ?))"
                        " AND COALESCE(c.phase, 'active') NOT IN ('in_flight', 'draining')"
                    )
                    owner_params = (family, family)
                hash_clause = " AND generation_hash != ?" if active_generation_hash is not None else ""
                if family is not None:
                    cur = conn.execute(
                        f"""
                        UPDATE stage_cache_entries AS e
                        SET status = 'stale', updated_at = ?
                        WHERE e.stage_name = 'cowork_vector_assembler'
                          AND e.status = 'valid'
                          {hash_clause}
                          AND EXISTS (
                              SELECT 1 FROM stage_cache_coexistence c
                              LEFT JOIN feature_view_generations g ON g.generation_id = e.generation_id
                              WHERE c.stage_name = e.stage_name AND c.cache_key = e.cache_key
                              {owner_clause}
                          )
                        """,
                        ((now,) + ((active_generation_hash,) if active_generation_hash is not None else ()))
                        + owner_params,
                    )
                else:
                    cur = conn.execute(
                        f"""
                        UPDATE stage_cache_entries
                        SET status = 'stale', updated_at = ?
                        WHERE stage_name = 'cowork_vector_assembler'
                          AND status = 'valid'
                          {hash_clause}
                        """,
                        (now,) + ((active_generation_hash,) if active_generation_hash is not None else ()),
                    )
                conn.execute("COMMIT")
                return int(cur.rowcount or 0)
            except Exception:
                conn.execute("ROLLBACK")
                raise
