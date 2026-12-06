"""Family-scoped multi-generation cache coexistence, in-flight retention, and drain policy.

The cutover entry decides the coexistence scope instead of blanket-keeping or blanket-invalidating:

* caches owned by another view family are never relabelled or invalidated;
* the active generation is always ``active``/``valid``;
* a non-active generation may keep ``valid`` entries only when it is inside the
  family's coexistence cap *and* either explicitly pinned by an in-flight reader,
  recently read within the in-flight grace window, or written within the short
  retention window (``draining``);
* every other same-family old entry is drained immediately to ``stale`` so no
  old-generation residue remains after a cutover;
* cache writes for an already-superseded generation are rejected so late-arriving
  old batches cannot resurrect a drained cache.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from cowork_desk_feats.core.hub_sqlite import ReasonCode, connect_wal, utc_now_iso

PHASE_ACTIVE = "active"
PHASE_IN_FLIGHT = "in_flight"
PHASE_DRAINING = "draining"
PHASE_DRAINED = "drained"

CACHE_STATUS_VALID = "valid"
CACHE_STATUS_STALE = "stale"


def _parse_iso(ts: str | None) -> datetime | None:
    if ts is None:
        return None
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class CoexistencePolicy:
    """System-adjudicated scope of multi-generation cache coexistence."""

    retention_seconds: float = 0.0
    in_flight_grace_seconds: float = 0.0
    pin_ttl_seconds: float = 30.0
    max_coexisting_generations: int = 2

    @classmethod
    def from_policy(cls, policy: dict[str, Any] | None) -> CoexistencePolicy:
        raw = (policy or {}).get("cache_coexistence", {}) if isinstance(policy, dict) else {}
        return cls(
            retention_seconds=float(raw.get("retention_seconds", 0.0)),
            in_flight_grace_seconds=float(raw.get("in_flight_grace_seconds", 0.0)),
            pin_ttl_seconds=float(raw.get("default_pin_ttl_seconds", 30.0)),
            max_coexisting_generations=max(1, int(raw.get("max_coexisting_generations", 2))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "retention_seconds": self.retention_seconds,
            "in_flight_grace_seconds": self.in_flight_grace_seconds,
            "pin_ttl_seconds": self.pin_ttl_seconds,
            "max_coexisting_generations": self.max_coexisting_generations,
        }


@dataclass(frozen=True)
class CoexistencePlan:
    """Outcome of adjudicating family-scoped cache coexistence at a cutover point."""

    retained_cache_count: int = 0
    drained_cache_count: int = 0
    foreign_untouched_count: int = 0
    coexisting_generations: tuple[str, ...] = ()
    retained_generation_ids: tuple[str, ...] = ()
    drained_generation_ids: tuple[str, ...] = ()
    capped_out_generation_ids: tuple[str, ...] = ()
    policy: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained_cache_count": self.retained_cache_count,
            "drained_cache_count": self.drained_cache_count,
            "foreign_untouched_count": self.foreign_untouched_count,
            "coexisting_generations": list(self.coexisting_generations),
            "retained_generation_ids": list(self.retained_generation_ids),
            "drained_generation_ids": list(self.drained_generation_ids),
            "capped_out_generation_ids": list(self.capped_out_generation_ids),
            "policy": dict(self.policy),
        }


def resolve_generation_family(conn: sqlite3.Connection, generation_id: str) -> str | None:
    """Resolve the owning view family of a generation id, if it is registered."""
    row = conn.execute(
        "SELECT view_family FROM feature_view_generations WHERE generation_id = ? LIMIT 1",
        (generation_id,),
    ).fetchone()
    return str(row["view_family"]) if row is not None else None


def record_cache_owner(
    conn: sqlite3.Connection,
    *,
    stage_name: str,
    cache_key: str,
    generation_id: str,
    generation_hash: str,
    view_family: str | None = None,
    now: str | None = None,
) -> str | None:
    """Record/refresh coexistence ownership for an actively written cache entry."""
    family = view_family or resolve_generation_family(conn, generation_id)
    ts = now or utc_now_iso()
    conn.execute(
        """
        INSERT INTO stage_cache_coexistence (
            stage_name, cache_key, view_family, generation_id, generation_hash,
            phase, last_read_at, pinned_until, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?)
        ON CONFLICT(stage_name, cache_key) DO UPDATE SET
            view_family = excluded.view_family,
            generation_id = excluded.generation_id,
            generation_hash = excluded.generation_hash,
            phase = excluded.phase,
            pinned_until = NULL,
            updated_at = excluded.updated_at
        """,
        (stage_name, cache_key, family, generation_id, generation_hash, PHASE_ACTIVE, ts),
    )
    return family


def _entry_family(
    coexistence_family: str | None,
    conn: sqlite3.Connection,
    generation_id: str,
) -> str | None:
    if coexistence_family is not None:
        return coexistence_family
    return resolve_generation_family(conn, generation_id)


def _allowed_old_generations(
    conn: sqlite3.Connection,
    view_family: str,
    active_generation_id: str,
    max_coexisting_generations: int,
) -> set[str]:
    """Cap the coexistence scope to the newest N-1 non-active generations of the family."""
    rows = conn.execute(
        """
        SELECT generation_id, schema_version, created_at
        FROM feature_view_generations
        WHERE view_family = ? AND generation_id != ?
        ORDER BY schema_version DESC, created_at DESC
        """,
        (view_family, active_generation_id),
    ).fetchall()
    budget = max(0, max_coexisting_generations - 1)
    return {str(row["generation_id"]) for row in rows[:budget]}


def plan_family_coexistence(
    conn: sqlite3.Connection,
    *,
    view_family: str,
    active_generation_id: str,
    active_generation_hash: str,
    now: str | None = None,
    policy: CoexistencePolicy | None = None,
    explicit_pins: Iterable[tuple[str, str]] = (),
    apply: bool = True,
) -> CoexistencePlan:
    """Adjudicate same-family cache coexistence while leaving foreign families untouched."""
    ts = now or utc_now_iso()
    policy = policy or CoexistencePolicy()
    now_dt = _parse_iso(ts) or datetime.now(timezone.utc)
    pins = {(str(stage), str(key)) for stage, key in explicit_pins}
    allowed_old = _allowed_old_generations(
        conn, view_family, active_generation_id, policy.max_coexisting_generations
    )

    rows = conn.execute(
        """
        SELECT e.stage_name, e.cache_key, e.generation_id, e.generation_hash, e.status,
               e.updated_at, c.view_family AS owner_family,
               c.phase AS phase, c.last_read_at AS last_read_at, c.pinned_until AS pinned_until
        FROM stage_cache_entries e
        LEFT JOIN stage_cache_coexistence c
          ON c.stage_name = e.stage_name AND c.cache_key = e.cache_key
        """
    ).fetchall()

    retained = 0
    drained = 0
    foreign = 0
    retained_gens: set[str] = set()
    drained_gens: set[str] = set()
    capped_gens: set[str] = set()

    for row in rows:
        family = _entry_family(row["owner_family"], conn, str(row["generation_id"]))
        if family is not None and family != view_family:
            foreign += 1
            continue

        stage = str(row["stage_name"])
        key = str(row["cache_key"])
        gen_id = str(row["generation_id"])
        gen_hash = str(row["generation_hash"])

        if gen_hash == active_generation_hash:
            if apply:
                conn.execute(
                    """
                    INSERT INTO stage_cache_coexistence (
                        stage_name, cache_key, view_family, generation_id, generation_hash,
                        phase, last_read_at, pinned_until, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?)
                    ON CONFLICT(stage_name, cache_key) DO UPDATE SET
                        view_family = excluded.view_family,
                        generation_id = excluded.generation_id,
                        generation_hash = excluded.generation_hash,
                        phase = excluded.phase,
                        pinned_until = NULL,
                        updated_at = excluded.updated_at
                    """,
                    (stage, key, view_family, gen_id, gen_hash, PHASE_ACTIVE, ts),
                )
                conn.execute(
                    "UPDATE stage_cache_entries SET status = ?, updated_at = ? "
                    "WHERE stage_name = ? AND cache_key = ? AND status != ?",
                    (CACHE_STATUS_VALID, ts, stage, key, CACHE_STATUS_VALID),
                )
            continue

        if row["status"] != CACHE_STATUS_VALID:
            if apply:
                conn.execute(
                    "DELETE FROM stage_cache_coexistence WHERE stage_name = ? AND cache_key = ?",
                    (stage, key),
                )
            continue

        pinned_until = _parse_iso(row["pinned_until"])
        last_read = _parse_iso(row["last_read_at"])
        written = _parse_iso(row["updated_at"]) or now_dt

        is_pinned = (
            (stage, key) in pins
            or (pinned_until is not None and pinned_until >= now_dt)
            or (
                policy.in_flight_grace_seconds > 0
                and last_read is not None
                and (now_dt - last_read).total_seconds() <= policy.in_flight_grace_seconds
            )
        )
        in_retention = (
            policy.retention_seconds > 0
            and (now_dt - written).total_seconds() <= policy.retention_seconds
        )
        within_cap = gen_id in allowed_old
        explicitly_pinned = (stage, key) in pins

        # Explicit in-flight pins are leased and therefore bounded in time: they are the
        # one path allowed to exceed the passive coexistence cap so a live request is never
        # cut over. Everything else must fit inside the system-adjudicated cap.
        lease_pinned = pinned_until is not None and pinned_until >= now_dt
        if not within_cap and not lease_pinned and (is_pinned or in_retention):
            capped_gens.add(gen_id)

        keep = (within_cap and (is_pinned or in_retention)) or explicitly_pinned or lease_pinned
        if keep:
            retained += 1
            retained_gens.add(gen_id)
            if apply:
                pin_until = None
                if explicitly_pinned:
                    pin_until = _iso(now_dt + timedelta(seconds=policy.pin_ttl_seconds))
                elif pinned_until is not None and pinned_until >= now_dt:
                    pin_until = _iso(pinned_until)
                phase = PHASE_IN_FLIGHT if is_pinned else PHASE_DRAINING
                conn.execute(
                    """
                    INSERT INTO stage_cache_coexistence (
                        stage_name, cache_key, view_family, generation_id, generation_hash,
                        phase, last_read_at, pinned_until, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(stage_name, cache_key) DO UPDATE SET
                        view_family = excluded.view_family,
                        generation_id = excluded.generation_id,
                        generation_hash = excluded.generation_hash,
                        phase = excluded.phase,
                        last_read_at = COALESCE(stage_cache_coexistence.last_read_at, excluded.last_read_at),
                        pinned_until = excluded.pinned_until,
                        updated_at = excluded.updated_at
                    """,
                    (stage, key, view_family, gen_id, gen_hash, phase, row["last_read_at"], pin_until, ts),
                )
        else:
            drained += 1
            drained_gens.add(gen_id)
            if apply:
                conn.execute(
                    "UPDATE stage_cache_entries SET status = ?, updated_at = ? "
                    "WHERE stage_name = ? AND cache_key = ?",
                    (CACHE_STATUS_STALE, ts, stage, key),
                )
                # Delete ownership rows for drained entries: their absence records
                # "drained", and a later late write must re-register fresh rather than
                # inherit a stale lease.
                conn.execute(
                    "DELETE FROM stage_cache_coexistence WHERE stage_name = ? AND cache_key = ?",
                    (stage, key),
                )

    return CoexistencePlan(
        retained_cache_count=retained,
        drained_cache_count=drained,
        foreign_untouched_count=foreign,
        coexisting_generations=tuple(sorted(retained_gens | {active_generation_id})),
        retained_generation_ids=tuple(sorted(retained_gens)),
        drained_generation_ids=tuple(sorted(drained_gens)),
        capped_out_generation_ids=tuple(sorted(capped_gens - retained_gens)),
        policy=policy.to_dict(),
    )


def mark_cache_read(
    db_path: str | Path | None,
    *,
    stage_name: str,
    cache_key: str,
) -> None:
    """Best-effort read timestamp so in-flight old-generation reads can be retained."""
    now = utc_now_iso()
    with connect_wal(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                UPDATE stage_cache_coexistence
                SET last_read_at = ?, updated_at = ?
                WHERE stage_name = ? AND cache_key = ?
                """,
                (now, now, stage_name, cache_key),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise


def pin_cache_entry(
    db_path: str | Path | None,
    *,
    stage_name: str,
    cache_key: str,
    ttl_seconds: float = 30.0,
) -> bool:
    """Pin a same-family entry so a cutover keeps it valid for in-flight readers."""
    now_dt = datetime.now(timezone.utc)
    now = _iso(now_dt)
    pinned_until = _iso(now_dt + timedelta(seconds=float(ttl_seconds)))
    with connect_wal(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            cur = conn.execute(
                """
                UPDATE stage_cache_coexistence
                SET pinned_until = ?, updated_at = ?
                WHERE stage_name = ? AND cache_key = ?
                """,
                (pinned_until, now, stage_name, cache_key),
            )
            conn.execute("COMMIT")
            return int(cur.rowcount or 0) > 0
        except Exception:
            conn.execute("ROLLBACK")
            raise


def cache_write_allowed(
    conn: sqlite3.Connection,
    *,
    generation_id: str,
    generation_hash: str,
) -> tuple[bool, str | None]:
    """Reject late writes to an already-superseded generation (returns family, reason)."""
    family = resolve_generation_family(conn, generation_id)
    if family is None:
        return True, None
    ptr = conn.execute(
        "SELECT generation_hash FROM active_view_pointer WHERE view_family = ?",
        (family,),
    ).fetchone()
    if ptr is None:
        return True, family
    if str(ptr["generation_hash"]) == generation_hash:
        return True, family
    # Late old-generation batch: never resurrect a drained cache entry.
    return False, ReasonCode.LATE_BATCH_REJECTED


def sweep_expired_coexistence(
    db_path: str | Path | None,
    *,
    view_family: str,
    policy: CoexistencePolicy | None = None,
    now: str | None = None,
) -> CoexistencePlan:
    """Drain pinned/retained old-generation entries whose lease has expired."""
    policy = policy or CoexistencePolicy()
    with connect_wal(db_path) as conn:
        ptr = conn.execute(
            "SELECT active_generation_id, generation_hash FROM active_view_pointer WHERE view_family = ?",
            (view_family,),
        ).fetchone()
        if ptr is None:
            return CoexistencePlan(policy=policy.to_dict())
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
            return plan
        except Exception:
            conn.execute("ROLLBACK")
            raise


def family_cache_snapshot(
    db_path: str | Path | None,
    view_family: str,
) -> list[dict[str, Any]]:
    """Snapshot same-family stage cache rows for cutover receipt evidence."""
    with connect_wal(db_path) as conn:
        rows = conn.execute(
            """
            SELECT e.stage_name, e.cache_key, e.generation_id, e.generation_hash, e.status,
                   c.view_family AS owner_family, c.phase AS phase,
                   c.last_read_at AS last_read_at, c.pinned_until AS pinned_until,
                   g.view_family AS generation_family
            FROM stage_cache_entries e
            LEFT JOIN stage_cache_coexistence c
              ON c.stage_name = e.stage_name AND c.cache_key = e.cache_key
            LEFT JOIN feature_view_generations g
              ON g.generation_id = e.generation_id
            ORDER BY e.stage_name, e.cache_key
            """
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        owner = row["owner_family"] or row["generation_family"]
        if owner is not None and owner != view_family:
            continue
        out.append(
            {
                "stage_name": str(row["stage_name"]),
                "cache_key": str(row["cache_key"]),
                "generation_id": str(row["generation_id"]),
                "generation_hash": str(row["generation_hash"]),
                "status": str(row["status"]),
                "owner_family": owner,
                "phase": row["phase"],
                "last_read_at": row["last_read_at"],
                "pinned_until": row["pinned_until"],
            }
        )
    return out
