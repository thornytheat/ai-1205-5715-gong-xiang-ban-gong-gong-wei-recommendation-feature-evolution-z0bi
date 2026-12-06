"""Batch-invariant padded sequence pooling and generation-keyed feature packing."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

from cowork_desk_feats.core.cache_coexistence import (
    cache_write_allowed,
    mark_cache_read,
    record_cache_owner,
)
from cowork_desk_feats.core.hub_sqlite import (
    CODE_VERSION,
    ReasonCode,
    canonical_hash,
    connect_wal,
    utc_now_iso,
)
from cowork_desk_feats.cowork_vector_assembler.contracts import (
    AssembledBatchPacket,
    AssembledVectorRow,
    BatchInvarianceCheckResult,
    DeskFeatureInputRow,
)


def deterministic_amenity_embedding(tag: str, embedding_dim: int = 6, seed: int = 5715) -> list[float]:
    """Map an amenity tag deterministically onto a unit-scaled vector without global RNG state."""
    vec: list[float] = []
    for d in range(embedding_dim):
        digest = hashlib.sha256(f"{seed}:{tag}:{d}".encode("utf-8")).digest()
        raw_int = int.from_bytes(digest[:8], "big")
        val = ((raw_int / float(1 << 64)) * 2.0) - 1.0
        vec.append(val)
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-12:
        vec = [v / norm for v in vec]
    return vec


def _pack_single_row_invariant(
    row: DeskFeatureInputRow,
    padded_seq_len: int,
    max_amenity_seq_len: int,
    embedding_dim: int,
    seed: int,
) -> AssembledVectorRow:
    """Encode a single row using strictly per-sample masked statistics (batch-invariant)."""
    # 1. Numeric slots masked strictly by per-row slot_mask
    masked_nums: list[float] = []
    valid_num_count = 0
    masked_num_sum = 0.0
    for idx, val in enumerate(row.numeric_features):
        m = row.slot_mask[idx] if idx < len(row.slot_mask) else 1
        if m > 0 and math.isfinite(val):
            masked_nums.append(float(val))
            masked_num_sum += float(val)
            valid_num_count += 1
        else:
            masked_nums.append(0.0)

    masked_num_mean = (masked_num_sum / valid_num_count) if valid_num_count > 0 else 0.0

    # 2. Variable-length amenity tags truncated to max_amenity_seq_len and padded to padded_seq_len
    clipped_tags = row.amenity_tags[:max_amenity_seq_len]
    valid_len = len(clipped_tags)
    seq_mask = tuple(1 if i < valid_len else 0 for i in range(padded_seq_len))

    pooled_embed = [0.0] * embedding_dim
    for i in range(padded_seq_len):
        if seq_mask[i] == 0:
            continue
        emb = deterministic_amenity_embedding(clipped_tags[i], embedding_dim=embedding_dim, seed=seed)
        for d in range(embedding_dim):
            pooled_embed[d] += emb[d]

    if valid_len > 0:
        pooled_embed = [x / valid_len for x in pooled_embed]

    # 3. Combine masked numeric slots + summary + OOF prior + cold-park CTR + pooled amenity vector
    dense = (
        masked_nums
        + [masked_num_mean, float(row.oof_conv_prior), float(row.cold_park_ctr)]
        + pooled_embed
    )
    rounded_dense = tuple(round(x, 12) for x in dense)
    vec_norm = math.sqrt(sum(x * x for x in rounded_dense))

    return AssembledVectorRow(
        row_id=row.row_id,
        park_id=row.park_id,
        dense_vector=rounded_dense,
        valid_seq_len=valid_len,
        padded_seq_len=padded_seq_len,
        seq_mask=seq_mask,
        vector_norm=round(vec_norm, 10),
    )


def build_assembler_cache_key(
    generation_id: str,
    generation_hash: str,
    config_hash: str,
    upstream_digest: str,
) -> str:
    return canonical_hash(
        {
            "stage": "cowork_vector_assembler",
            "code_version": CODE_VERSION,
            "generation_id": generation_id,
            "generation_hash": generation_hash,
            "config_hash": config_hash,
            "upstream_digest": upstream_digest,
        }
    )


def assemble_batch_vectors(
    db_path: str | Path | None,
    rows: Sequence[DeskFeatureInputRow],
    generation_id: str,
    generation_hash: str,
    max_amenity_seq_len: int = 8,
    embedding_dim: int = 6,
    seed: int = 5715,
    use_cache: bool = True,
) -> AssembledBatchPacket:
    """Assemble a batch of ranking rows into padded dense vectors with generation cache guard."""
    config_hash = canonical_hash(
        {
            "max_amenity_seq_len": max_amenity_seq_len,
            "embedding_dim": embedding_dim,
            "seed": seed,
        }
    )
    upstream_digest = canonical_hash([r.to_dict() for r in rows])
    cache_key = build_assembler_cache_key(
        generation_id=generation_id,
        generation_hash=generation_hash,
        config_hash=config_hash,
        upstream_digest=upstream_digest,
    )

    if use_cache:
        with connect_wal(db_path) as conn:
            cached = conn.execute(
                """
                SELECT payload_json, generation_hash, status
                FROM stage_cache_entries
                WHERE stage_name = 'cowork_vector_assembler' AND cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if (
            cached is not None
            and cached["status"] == "valid"
            and cached["generation_hash"] == generation_hash
        ):
            mark_cache_read(db_path, stage_name="cowork_vector_assembler", cache_key=cache_key)
            return AssembledBatchPacket.from_dict(json.loads(cached["payload_json"]), cache_hit=True)

    # Dynamic padded sequence length across batch (at least 1, capped at max_amenity_seq_len)
    if rows:
        longest_in_batch = max(min(len(r.amenity_tags), max_amenity_seq_len) for r in rows)
        padded_seq_len = max(1, longest_in_batch)
    else:
        padded_seq_len = 1

    packed_rows = tuple(
        _pack_single_row_invariant(
            row=row,
            padded_seq_len=padded_seq_len,
            max_amenity_seq_len=max_amenity_seq_len,
            embedding_dim=embedding_dim,
            seed=seed,
        )
        for row in rows
    )
    out_dim = len(packed_rows[0].dense_vector) if packed_rows else (3 + embedding_dim)

    packet = AssembledBatchPacket(
        generation_id=generation_id,
        generation_hash=generation_hash,
        cache_key=cache_key,
        cache_hit=False,
        batch_size=len(packed_rows),
        padded_seq_len=padded_seq_len,
        output_dim=out_dim,
        rows=packed_rows,
    )

    if use_cache:
        now = utc_now_iso()
        payload = json.dumps(packet.to_dict(), sort_keys=True, ensure_ascii=False)
        with connect_wal(db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                allowed, family = cache_write_allowed(
                    conn, generation_id=generation_id, generation_hash=generation_hash
                )
                if not allowed:
                    conn.execute("COMMIT")
                    return packet
                conn.execute(
                    """
                    INSERT INTO stage_cache_entries (
                        stage_name, cache_key, generation_id, generation_hash,
                        config_hash, payload_json, status, updated_at
                    ) VALUES ('cowork_vector_assembler', ?, ?, ?, ?, ?, 'valid', ?)
                    ON CONFLICT(stage_name, cache_key) DO UPDATE SET
                        generation_id = excluded.generation_id,
                        generation_hash = excluded.generation_hash,
                        config_hash = excluded.config_hash,
                        payload_json = excluded.payload_json,
                        status = 'valid',
                        updated_at = excluded.updated_at
                    """,
                    (cache_key, generation_id, generation_hash, config_hash, payload, now),
                )
                record_cache_owner(
                    conn,
                    stage_name="cowork_vector_assembler",
                    cache_key=cache_key,
                    generation_id=generation_id,
                    generation_hash=generation_hash,
                    view_family=family,
                    now=now,
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    return packet


def verify_batch_vs_singleton_invariance(
    db_path: str | Path | None,
    rows: Sequence[DeskFeatureInputRow],
    generation_id: str,
    generation_hash: str,
    max_amenity_seq_len: int = 8,
    embedding_dim: int = 6,
    seed: int = 5715,
    tolerance: float = 1e-6,
    observed_seq_len: int | None = None,
) -> BatchInvarianceCheckResult:
    """Compare batch=1 inference vectors against mixed-length batched vectors.

    When ``observed_seq_len`` is supplied the batched pass is pinned to that padded length
    (production already knows the live serving sequence width), so a late batch cannot
    alter the observed dense shape. Otherwise the natural batch longest-tag width is used.
    """
    batched = assemble_batch_vectors(
        db_path=db_path,
        rows=rows,
        generation_id=generation_id,
        generation_hash=generation_hash,
        max_amenity_seq_len=max_amenity_seq_len,
        embedding_dim=embedding_dim,
        seed=seed,
        use_cache=False,
    )

    max_diff = 0.0
    for idx, row in enumerate(rows):
        singleton = assemble_batch_vectors(
            db_path=db_path,
            rows=[row],
            generation_id=generation_id,
            generation_hash=generation_hash,
            max_amenity_seq_len=(
                observed_seq_len
                if observed_seq_len is not None
                else max_amenity_seq_len
            ),
            embedding_dim=embedding_dim,
            seed=seed,
            use_cache=False,
        )
        vec_single = singleton.rows[0].dense_vector
        vec_batch = batched.rows[idx].dense_vector
        if len(vec_single) != len(vec_batch):
            return BatchInvarianceCheckResult(
                passed=False,
                max_abs_diff=float("inf"),
                tolerance=tolerance,
                checked_rows=len(rows),
                batch_size=len(rows),
                reason_code="BATCH_DIM_MISMATCH",
            )
        for a, b in zip(vec_single, vec_batch):
            max_diff = max(max_diff, abs(a - b))

    passed = max_diff < tolerance
    return BatchInvarianceCheckResult(
        passed=passed,
        max_abs_diff=round(max_diff, 14),
        tolerance=tolerance,
        checked_rows=len(rows),
        batch_size=len(rows),
        reason_code=ReasonCode.BATCH_INVARIANCE_VERIFIED if passed else "BATCH_PARITY_DRIFT",
    )
