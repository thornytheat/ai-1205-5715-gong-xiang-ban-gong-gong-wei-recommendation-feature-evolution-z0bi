"""SQLite WAL generation store, half-open effective window checks, and cross-gen bridging."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cowork_desk_feats.core.cache_coexistence import (
    CoexistencePolicy,
    plan_family_coexistence,
)
from cowork_desk_feats.core.hub_sqlite import (
    ActivatedGenerationImmutableError,
    CODE_VERSION,
    CycleDependencyError,
    ReasonCode,
    SchemaBridgeError,
    StaleGenerationError,
    WindowOverlapError,
    canonical_hash,
    connect_wal,
    utc_now_iso,
)
from cowork_desk_feats.hub_schema_vault.contracts import (
    BridgedFeatureFrame,
    BridgeTransformRule,
    FeatureViewGeneration,
    GenerationSummary,
    ViewActivationReceipt,
    WindowConflictReport,
)


def parse_iso_utc(ts: str) -> datetime:
    """Parse ISO-8601 timestamp normalizing Z and explicit offsets to UTC."""
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def windows_overlap_half_open(
    start_a: str,
    end_a: str | None,
    start_b: str,
    end_b: str | None,
) -> tuple[bool, tuple[str, str | None] | None]:
    """Check whether half-open intervals [start_a, end_a) and [start_b, end_b) intersect."""
    sa = parse_iso_utc(start_a)
    sb = parse_iso_utc(start_b)
    ea = parse_iso_utc(end_a) if end_a is not None else None
    eb = parse_iso_utc(end_b) if end_b is not None else None

    if ea is not None and ea <= sa:
        raise WindowOverlapError(f"Invalid inverted half-open window [{start_a}, {end_a})")
    if eb is not None and eb <= sb:
        raise WindowOverlapError(f"Invalid inverted half-open window [{start_b}, {end_b})")

    # [sa, ea) and [sb, eb) intersect iff sa < eb (or eb is None) and sb < ea (or ea is None)
    a_before_b_end = True if eb is None else sa < eb
    b_before_a_end = True if ea is None else sb < ea
    if a_before_b_end and b_before_a_end:
        overlap_start = start_a if sa >= sb else start_b
        if ea is None:
            overlap_end = end_b
        elif eb is None:
            overlap_end = end_a
        else:
            overlap_end = end_a if ea <= eb else end_b
        return True, (overlap_start, overlap_end)
    return False, None


def compute_generation_hash(generation: FeatureViewGeneration) -> str:
    return canonical_hash({"code_version": CODE_VERSION, "generation": generation.to_dict()})


def detect_lineage_cycle(
    conn: sqlite3.Connection,
    candidate: FeatureViewGeneration,
) -> list[str] | None:
    """Detect cycle in parent_generation_id lineage chain before persisting generation."""
    rows = conn.execute(
        "SELECT generation_id, parent_generation_id FROM feature_view_generations WHERE view_family = ?",
        (candidate.view_family,),
    ).fetchall()
    parent_map: dict[str, str | None] = {
        row["generation_id"]: row["parent_generation_id"] for row in rows
    }
    parent_map[candidate.generation_id] = candidate.parent_generation_id

    visited: set[str] = set()
    chain: list[str] = []
    cursor: str | None = candidate.generation_id
    while cursor is not None:
        if cursor in visited:
            idx = chain.index(cursor)
            return chain[idx:] + [cursor]
        visited.add(cursor)
        chain.append(cursor)
        cursor = parent_map.get(cursor)
    return None


def validate_window_conflicts(
    conn: sqlite3.Connection,
    candidate: FeatureViewGeneration,
) -> WindowConflictReport:
    """Check candidate [effective_from, effective_until) against existing family generations."""
    rows = conn.execute(
        """
        SELECT generation_id, effective_from, effective_until
        FROM feature_view_generations
        WHERE view_family = ? AND generation_id != ?
        ORDER BY effective_from ASC
        """,
        (candidate.view_family, candidate.generation_id),
    ).fetchall()

    for row in rows:
        overlaps, span = windows_overlap_half_open(
            row["effective_from"],
            row["effective_until"],
            candidate.effective_from,
            candidate.effective_until,
        )
        if overlaps:
            return WindowConflictReport(
                has_conflict=True,
                reason_code=ReasonCode.EFFECTIVE_WINDOW_OVERLAP,
                existing_generation_id=row["generation_id"],
                candidate_generation_id=candidate.generation_id,
                overlap_interval=span,
            )

    return WindowConflictReport(
        has_conflict=False,
        reason_code=ReasonCode.OK,
        candidate_generation_id=candidate.generation_id,
    )


def register_generation_wal(
    db_path: str | Path | None,
    generation: FeatureViewGeneration,
    strict_window: bool = True,
    allow_activated_rewrite: bool = False,
) -> tuple[str, WindowConflictReport]:
    """Register or update a feature-view generation with cycle and half-open window guards.

    An already-activated generation is immutable: re-registering it with a different
    spec would change ``generation_hash`` in place and split the old/new fingerprints,
    so the write is rejected unless an explicit migration path opts in.
    """
    gen_hash = compute_generation_hash(generation)
    with connect_wal(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            cycle = detect_lineage_cycle(conn, generation)
            if cycle is not None:
                raise CycleDependencyError(f"Lineage cycle detected: {' -> '.join(cycle)}")

            conflict = validate_window_conflicts(conn, generation)
            if conflict.has_conflict and strict_window:
                raise WindowOverlapError(
                    f"Generation {generation.generation_id} overlaps with {conflict.existing_generation_id}"
                )

            existing = conn.execute(
                """
                SELECT generation_hash, status
                FROM feature_view_generations
                WHERE view_family = ? AND generation_id = ?
                """,
                (generation.view_family, generation.generation_id),
            ).fetchone()
            activated = conn.execute(
                """
                SELECT 1 FROM view_switch_history
                WHERE view_family = ? AND to_generation_id = ?
                UNION ALL
                SELECT 1 FROM active_view_pointer
                WHERE view_family = ? AND active_generation_id = ?
                LIMIT 1
                """,
                (
                    generation.view_family,
                    generation.generation_id,
                    generation.view_family,
                    generation.generation_id,
                ),
            ).fetchone()
            if (
                not allow_activated_rewrite
                and existing is not None
                and (existing["status"] == "active" or activated is not None)
                and str(existing["generation_hash"]) != gen_hash
            ):
                raise ActivatedGenerationImmutableError(
                    f"Generation {generation.generation_id} is already activated; "
                    "register a fresh generation id instead of rewriting its fingerprint"
                )

            conn.execute(
                """
                INSERT INTO feature_view_generations (
                    view_family, generation_id, schema_version, effective_from,
                    effective_until, parent_generation_id, generation_hash, spec_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'registered', ?)
                ON CONFLICT(view_family, generation_id) DO UPDATE SET
                    schema_version = excluded.schema_version,
                    effective_from = excluded.effective_from,
                    effective_until = excluded.effective_until,
                    parent_generation_id = excluded.parent_generation_id,
                    generation_hash = excluded.generation_hash,
                    spec_json = excluded.spec_json
                """,
                (
                    generation.view_family,
                    generation.generation_id,
                    generation.schema_version,
                    generation.effective_from,
                    generation.effective_until,
                    generation.parent_generation_id,
                    gen_hash,
                    json.dumps(generation.to_dict(), sort_keys=True, ensure_ascii=False),
                    utc_now_iso(),
                ),
            )
            conn.execute("COMMIT")
            return gen_hash, conflict
        except Exception:
            conn.execute("ROLLBACK")
            raise


def switch_generation_wal(
    db_path: str | Path | None,
    view_family: str,
    target_generation_id: str,
    expected_version: int,
    coexistence_policy: CoexistencePolicy | None = None,
) -> ViewActivationReceipt:
    """Switch active generation using SQLite WAL optimistic locking and adjudicate cache coexistence.

    Family-scoped failure isolation: only stage caches owned by ``view_family`` are ever
    relabelled or drained here. The system decides, per cutover, which same-family old
    generations may stay valid (bounded by the coexistence cap plus in-flight leases) and
    drains the rest. Retrying the same switch is idempotent and never bumps the version.
    """
    from cowork_desk_feats.core.hub_sqlite import ReasonCode as _ReasonCode

    now = utc_now_iso()
    policy = coexistence_policy or CoexistencePolicy()
    with connect_wal(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            gen_row = conn.execute(
                """
                SELECT generation_id, generation_hash
                FROM feature_view_generations
                WHERE view_family = ? AND generation_id = ?
                """,
                (view_family, target_generation_id),
            ).fetchone()
            if gen_row is None:
                raise SchemaBridgeError(f"Unknown generation {target_generation_id} for {view_family}")
            target_hash = str(gen_row["generation_hash"])

            ptr_row = conn.execute(
                """
                SELECT active_generation_id, generation_hash, optimistic_ver
                FROM active_view_pointer
                WHERE view_family = ?
                """,
                (view_family,),
            ).fetchone()

            previous_gen: str | None = None
            if ptr_row is None:
                if expected_version != 0:
                    raise StaleGenerationError(
                        f"Expected initial version 0 for {view_family}, got {expected_version}"
                    )
                new_ver = 1
                conn.execute(
                    """
                    INSERT INTO active_view_pointer (
                        view_family, active_generation_id, generation_hash, optimistic_ver, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (view_family, target_generation_id, target_hash, new_ver, now),
                )
                reason = ReasonCode.OK
            else:
                previous_gen = str(ptr_row["active_generation_id"])
                current_ver = int(ptr_row["optimistic_ver"])
                current_hash = str(ptr_row["generation_hash"])
                is_same_target = previous_gen == target_generation_id and current_hash == target_hash
                if current_ver != expected_version:
                    # Idempotent replay: retrying a switch whose write already landed with
                    # exactly this version and target must not bump the version again.
                    if (
                        current_ver == expected_version + 1
                        and is_same_target
                    ):
                        plan = plan_family_coexistence(
                            conn,
                            view_family=view_family,
                            active_generation_id=target_generation_id,
                            active_generation_hash=target_hash,
                            now=now,
                            policy=policy,
                            apply=True,
                        )
                        conn.execute("COMMIT")
                        return ViewActivationReceipt(
                            view_family=view_family,
                            active_generation_id=target_generation_id,
                            previous_generation_id=previous_gen,
                            generation_hash=target_hash,
                            optimistic_ver=current_ver,
                            invalidated_cache_count=plan.drained_cache_count,
                            reason_code=_ReasonCode.IDEMPOTENT_REPLAY,
                            updated_at=now,
                            retained_cache_count=plan.retained_cache_count,
                            foreign_untouched_count=plan.foreign_untouched_count,
                            coexisting_generations=plan.coexisting_generations,
                            retained_generation_ids=plan.retained_generation_ids,
                            drained_generation_ids=plan.drained_generation_ids,
                            capped_out_generation_ids=plan.capped_out_generation_ids,
                        )
                    raise StaleGenerationError(
                        f"Stale optimistic_ver={expected_version}; current is {current_ver}"
                    )
                if is_same_target:
                    # Re-issuing a switch to the already-active generation is a no-op replay:
                    # it must not consume a new version number.
                    plan = plan_family_coexistence(
                        conn,
                        view_family=view_family,
                        active_generation_id=target_generation_id,
                        active_generation_hash=target_hash,
                        now=now,
                        policy=policy,
                        apply=True,
                    )
                    conn.execute("COMMIT")
                    return ViewActivationReceipt(
                        view_family=view_family,
                        active_generation_id=target_generation_id,
                        previous_generation_id=previous_gen,
                        generation_hash=target_hash,
                        optimistic_ver=current_ver,
                        invalidated_cache_count=plan.drained_cache_count,
                        reason_code=_ReasonCode.IDEMPOTENT_REPLAY,
                        updated_at=now,
                        retained_cache_count=plan.retained_cache_count,
                        foreign_untouched_count=plan.foreign_untouched_count,
                        coexisting_generations=plan.coexisting_generations,
                        retained_generation_ids=plan.retained_generation_ids,
                        drained_generation_ids=plan.drained_generation_ids,
                        capped_out_generation_ids=plan.capped_out_generation_ids,
                    )
                new_ver = current_ver + 1
                cur = conn.execute(
                    """
                    UPDATE active_view_pointer
                    SET active_generation_id = ?, generation_hash = ?, optimistic_ver = ?, updated_at = ?
                    WHERE view_family = ? AND optimistic_ver = ?
                    """,
                    (
                        target_generation_id,
                        target_hash,
                        new_ver,
                        now,
                        view_family,
                        expected_version,
                    ),
                )
                if cur.rowcount == 0:
                    raise StaleGenerationError("Concurrent modification conflicted during WAL commit")
                reason = ReasonCode.OK

            # Coexistence scope is adjudicated only across this family's own caches.
            plan = plan_family_coexistence(
                conn,
                view_family=view_family,
                active_generation_id=target_generation_id,
                active_generation_hash=target_hash,
                now=now,
                policy=policy,
                apply=True,
            )
            # Cache entries without any resolvable owner (legacy rows) are treated as
            # in-scope only when their generation belongs to this family; unknown rows are
            # left alone by plan_family_coexistence, so nothing foreign is touched here.

            conn.execute(
                "UPDATE feature_view_generations SET status = 'inactive' WHERE view_family = ? AND generation_id != ?",
                (view_family, target_generation_id),
            )
            conn.execute(
                "UPDATE feature_view_generations SET status = 'active' WHERE view_family = ? AND generation_id = ?",
                (view_family, target_generation_id),
            )
            conn.execute(
                """
                INSERT INTO view_switch_history (
                    view_family, to_version, from_generation_id, to_generation_id,
                    to_generation_hash, reason_code, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(view_family, to_version) DO NOTHING
                """,
                (
                    view_family,
                    new_ver,
                    previous_gen,
                    target_generation_id,
                    target_hash,
                    reason,
                    now,
                ),
            )
            conn.execute("COMMIT")

            reason_code = ReasonCode.OK
            if plan.retained_cache_count > 0:
                reason_code = _ReasonCode.CACHE_COEXISTENCE_RETAINED
            return ViewActivationReceipt(
                view_family=view_family,
                active_generation_id=target_generation_id,
                previous_generation_id=previous_gen,
                generation_hash=target_hash,
                optimistic_ver=new_ver,
                invalidated_cache_count=plan.drained_cache_count,
                reason_code=reason_code,
                updated_at=now,
                retained_cache_count=plan.retained_cache_count,
                foreign_untouched_count=plan.foreign_untouched_count,
                coexisting_generations=plan.coexisting_generations,
                retained_generation_ids=plan.retained_generation_ids,
                drained_generation_ids=plan.drained_generation_ids,
                capped_out_generation_ids=plan.capped_out_generation_ids,
            )
        except Exception:
            conn.execute("ROLLBACK")
            raise


def resolve_generation_at_timestamp(
    db_path: str | Path | None,
    view_family: str,
    timestamp: str,
) -> FeatureViewGeneration | None:
    """Resolve the generation active at exact timestamp under half-open [from, until) semantics."""
    target_dt = parse_iso_utc(timestamp)
    with connect_wal(db_path) as conn:
        rows = conn.execute(
            """
            SELECT spec_json, effective_from, effective_until
            FROM feature_view_generations
            WHERE view_family = ?
            ORDER BY effective_from ASC
            """,
            (view_family,),
        ).fetchall()
    for row in rows:
        start_dt = parse_iso_utc(row["effective_from"])
        end_dt = parse_iso_utc(row["effective_until"]) if row["effective_until"] is not None else None
        if target_dt >= start_dt and (end_dt is None or target_dt < end_dt):
            return FeatureViewGeneration.from_dict(json.loads(row["spec_json"]))
    return None


def apply_bridge_transform(rule: BridgeTransformRule, raw_value: float) -> float:
    """Apply deterministic cross-generation slot transformation."""
    if rule.transform == "affine":
        return float(raw_value) * rule.scale + rule.offset
    if rule.transform == "log1p_scale":
        clamped = max(0.0, float(raw_value))
        return math.log1p(clamped) * rule.scale + rule.offset
    if rule.transform == "clip_ratio":
        val = float(raw_value) * rule.scale + rule.offset
        return max(0.0, min(1.0, val))
    if rule.transform == "identity":
        return float(raw_value)
    raise SchemaBridgeError(f"Unsupported bridge transform: {rule.transform}")


def bridge_feature_payload(
    source_gen: FeatureViewGeneration,
    target_gen: FeatureViewGeneration,
    raw_features: dict[str, Any],
) -> BridgedFeatureFrame:
    """Bridge a raw v1/legacy record into target generation slots with default fallback."""
    bridged: dict[str, float] = {}
    applied: list[str] = []
    missing: list[str] = []

    rules_by_target = {rule.target_slot: rule for rule in source_gen.bridge_rules}
    for slot in target_gen.slots:
        if slot.name in raw_features and raw_features[slot.name] is not None:
            val = float(raw_features[slot.name])
            applied.append(f"{slot.name}:direct")
        elif slot.name in rules_by_target:
            rule = rules_by_target[slot.name]
            if rule.source_slot in raw_features and raw_features[rule.source_slot] is not None:
                val = apply_bridge_transform(rule, float(raw_features[rule.source_slot]))
                applied.append(f"{rule.source_slot}->{slot.name}:{rule.transform}")
            else:
                val = slot.default_value
                missing.append(slot.name)
        else:
            val = slot.default_value
            missing.append(slot.name)

        if slot.min_value is not None:
            val = max(slot.min_value, val)
        if slot.max_value is not None:
            val = min(slot.max_value, val)
        bridged[slot.name] = round(val, 10)

    reason = ReasonCode.OK if not missing else ReasonCode.BRIDGE_SLOT_MISSING
    return BridgedFeatureFrame(
        target_generation_id=target_gen.generation_id,
        source_generation_id=source_gen.generation_id,
        values=bridged,
        applied_rules=tuple(applied),
        missing_slots=tuple(missing),
        reason_code=reason,
    )


def fetch_active_summary(db_path: str | Path | None, view_family: str) -> GenerationSummary | None:
    """Read current active generation summary and optimistic version from SQLite WAL."""
    with connect_wal(db_path) as conn:
        row = conn.execute(
            """
            SELECT p.view_family, p.active_generation_id, p.generation_hash, p.optimistic_ver,
                   g.schema_version, g.effective_from, g.effective_until, g.spec_json
            FROM active_view_pointer p
            JOIN feature_view_generations g
              ON p.view_family = g.view_family AND p.active_generation_id = g.generation_id
            WHERE p.view_family = ?
            """,
            (view_family,),
        ).fetchone()
    if row is None:
        return None
    spec = json.loads(row["spec_json"])
    slot_names = tuple(slot["name"] for slot in spec.get("slots", []))
    return GenerationSummary(
        view_family=str(row["view_family"]),
        generation_id=str(row["active_generation_id"]),
        schema_version=int(row["schema_version"]),
        effective_from=str(row["effective_from"]),
        effective_until=row["effective_until"],
        generation_hash=str(row["generation_hash"]),
        optimistic_ver=int(row["optimistic_ver"]),
        slot_names=slot_names,
    )
