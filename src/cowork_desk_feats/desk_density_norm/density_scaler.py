"""Welford online variance accumulator and generation-aware scaler cache."""

from __future__ import annotations

import json
import math
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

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
from cowork_desk_feats.desk_density_norm.contracts import (
    MetricWelfordStats,
    NormalizedDensityRow,
    OccupancyObservation,
)


class WelfordAccumulator:
    """Single-pass Welford online mean/M2 accumulator immune to catastrophic cancellation."""

    def __init__(self, metric_name: str) -> None:
        self.metric_name = metric_name
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite occupancy value for {self.metric_name}: {value}")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    def merge(self, other: WelfordAccumulator) -> WelfordAccumulator:
        """Merge two Welford accumulators using Chan's parallel formula."""
        if other.count == 0:
            return self
        if self.count == 0:
            merged = WelfordAccumulator(self.metric_name)
            merged.count = other.count
            merged.mean = other.mean
            merged.m2 = other.m2
            return merged
        total = self.count + other.count
        delta = other.mean - self.mean
        merged = WelfordAccumulator(self.metric_name)
        merged.count = total
        merged.mean = self.mean + delta * (other.count / total)
        merged.m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        return merged

    def finalize(self, eps: float = 1e-8, zero_var_threshold: float = 1e-12) -> MetricWelfordStats:
        """Compute non-negative population variance and safe sqrt(var + eps)."""
        if self.count == 0:
            return MetricWelfordStats(
                metric_name=self.metric_name,
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                std_safe=math.sqrt(eps),
                is_zero_variance=True,
                reason_code=ReasonCode.EMPTY_SLICE,
            )

        variance = max(0.0, self.m2 / self.count)
        is_zero_var = variance <= zero_var_threshold or self.count < 2
        std_safe = math.sqrt(variance + eps)
        reason = ReasonCode.ZERO_VARIANCE_COLLAPSED if is_zero_var else ReasonCode.OK
        return MetricWelfordStats(
            metric_name=self.metric_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=variance,
            std_safe=std_safe,
            is_zero_variance=is_zero_var,
            reason_code=reason,
        )


def naive_one_pass_variance(values: list[float]) -> float:
    """Deliberately naive E[x^2] - E[x]^2 moment variance for counter-example verification."""
    if not values:
        return 0.0
    n = len(values)
    mean_x = sum(values) / n
    mean_sq = sum(x * x for x in values) / n
    return mean_sq - (mean_x * mean_x)


def decimal_reference_stats(values: list[float], eps: float = 1e-8) -> tuple[float, float, float]:
    """High-precision Decimal reference baseline for mean, population variance, and safe std."""
    if not values:
        return 0.0, 0.0, math.sqrt(eps)
    dec_vals = [Decimal.from_float(float(v)) for v in values]
    n = Decimal(len(dec_vals))
    mean_d = sum(dec_vals) / n
    var_d = sum((x - mean_d) * (x - mean_d) for x in dec_vals) / n
    var_f = max(0.0, float(var_d))
    return float(mean_d), var_f, math.sqrt(var_f + eps)


def fit_welford_by_metric(
    observations: Iterable[OccupancyObservation],
    eps: float = 1e-8,
    zero_var_threshold: float = 1e-12,
) -> dict[str, MetricWelfordStats]:
    """Group observations by metric_name and fit Welford statistics."""
    acc_map: dict[str, WelfordAccumulator] = {}
    for obs in observations:
        acc = acc_map.get(obs.metric_name)
        if acc is None:
            acc = WelfordAccumulator(obs.metric_name)
            acc_map[obs.metric_name] = acc
        acc.update(obs.value)
    return {
        name: acc.finalize(eps=eps, zero_var_threshold=zero_var_threshold)
        for name, acc in sorted(acc_map.items())
    }


def normalize_with_stats(
    observations: Iterable[OccupancyObservation],
    stats_by_metric: dict[str, MetricWelfordStats],
    generation_id: str,
) -> list[NormalizedDensityRow]:
    """Normalize observations using pre-fitted Welford stats with zero-variance guard."""
    rows: list[NormalizedDensityRow] = []
    for obs in observations:
        stat = stats_by_metric.get(obs.metric_name)
        if stat is None:
            rows.append(
                NormalizedDensityRow(
                    park_id=obs.park_id,
                    metric_name=obs.metric_name,
                    raw_value=obs.value,
                    z_score=0.0,
                    generation_id=generation_id,
                    reason_code=ReasonCode.EMPTY_SLICE,
                )
            )
            continue

        if stat.is_zero_variance:
            rows.append(
                NormalizedDensityRow(
                    park_id=obs.park_id,
                    metric_name=obs.metric_name,
                    raw_value=obs.value,
                    z_score=0.0,
                    generation_id=generation_id,
                    reason_code=ReasonCode.ZERO_VARIANCE_COLLAPSED,
                )
            )
            continue

        z_val = (obs.value - stat.mean) / stat.std_safe
        rows.append(
            NormalizedDensityRow(
                park_id=obs.park_id,
                metric_name=obs.metric_name,
                raw_value=obs.value,
                z_score=round(z_val, 10),
                generation_id=generation_id,
                reason_code=ReasonCode.OK,
            )
        )
    return rows


def build_density_cache_key(
    generation_id: str,
    generation_hash: str,
    eps: float,
    zero_var_threshold: float,
    metric_scope: str = "all",
) -> str:
    return canonical_hash(
        {
            "stage": "desk_density_norm",
            "code_version": CODE_VERSION,
            "generation_id": generation_id,
            "generation_hash": generation_hash,
            "eps": eps,
            "zero_var_threshold": zero_var_threshold,
            "metric_scope": metric_scope,
        }
    )


def load_cached_scaler_stats(
    db_path: str | Path | None,
    cache_key: str,
    generation_hash: str,
) -> dict[str, MetricWelfordStats] | None:
    """Load cached Welford stats only if status is valid and generation_hash matches."""
    with connect_wal(db_path) as conn:
        row = conn.execute(
            """
            SELECT payload_json, generation_hash, status
            FROM stage_cache_entries
            WHERE stage_name = 'desk_density_norm' AND cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
    if row is None:
        return None
    if row["status"] != "valid" or row["generation_hash"] != generation_hash:
        return None
    mark_cache_read(db_path, stage_name="desk_density_norm", cache_key=cache_key)
    raw_stats = json.loads(row["payload_json"])
    return {k: MetricWelfordStats.from_dict(v) for k, v in raw_stats.items()}


def save_cached_scaler_stats(
    db_path: str | Path | None,
    cache_key: str,
    generation_id: str,
    generation_hash: str,
    config_hash: str,
    stats_by_metric: dict[str, MetricWelfordStats],
) -> bool:
    """Persist valid scaler stats; reject late writes for a superseded generation."""
    payload = json.dumps(
        {k: v.to_dict() for k, v in stats_by_metric.items()},
        sort_keys=True,
        ensure_ascii=False,
    )
    now = utc_now_iso()
    with connect_wal(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            allowed, family = cache_write_allowed(
                conn, generation_id=generation_id, generation_hash=generation_hash
            )
            if not allowed:
                conn.execute("COMMIT")
                return False
            conn.execute(
                """
                INSERT INTO stage_cache_entries (
                    stage_name, cache_key, generation_id, generation_hash,
                    config_hash, payload_json, status, updated_at
                ) VALUES ('desk_density_norm', ?, ?, ?, ?, ?, 'valid', ?)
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
                stage_name="desk_density_norm",
                cache_key=cache_key,
                generation_id=generation_id,
                generation_hash=generation_hash,
                view_family=family,
                now=now,
            )
            conn.execute("COMMIT")
            return True
        except Exception:
            conn.execute("ROLLBACK")
            raise


def invalidate_density_caches(
    db_path: str | Path | None,
    active_generation_hash: str | None = None,
    view_family: str | None = None,
) -> int:
    """Invalidate stale desk_density_norm cache entries, isolated to one view family.

    When ``view_family`` is given (or an active family is resolvable), only entries owned
    by that family are touched, so switching one family never mislabels another family's
    valid caches. Without a family, the legacy hash-scoped sweep is preserved.
    """
    now = utc_now_iso()
    with connect_wal(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            family = view_family
            if family is None and active_generation_hash is not None:
                family = _resolve_hash_family(conn, active_generation_hash)
            owner_clause = ""
            owner_params: tuple[Any, ...] = ()
            if family is not None:
                owner_clause = (
                    " AND (c.view_family = ? OR (c.view_family IS NULL AND g.view_family = ?))"
                    " AND COALESCE(c.phase, 'active') NOT IN ('in_flight', 'draining')"
                )
                owner_params = (family, family)
            cur = conn.execute(
                f"""
                UPDATE stage_cache_entries AS e
                SET status = 'stale', updated_at = ?
                WHERE e.stage_name = 'desk_density_norm'
                  AND e.status = 'valid'
                  {"AND e.generation_hash != ?" if active_generation_hash is not None else ""}
                  AND EXISTS (
                      SELECT 1 FROM stage_cache_coexistence c
                      LEFT JOIN feature_view_generations g ON g.generation_id = e.generation_id
                      WHERE c.stage_name = e.stage_name AND c.cache_key = e.cache_key
                      {owner_clause}
                  )
                """
                if family is not None
                else f"""
                UPDATE stage_cache_entries
                SET status = 'stale', updated_at = ?
                WHERE stage_name = 'desk_density_norm'
                  AND status = 'valid'
                  {"AND generation_hash != ?" if active_generation_hash is not None else ""}
                """,
                ((now, active_generation_hash) if active_generation_hash is not None else (now,))
                + (owner_params if family is not None else ()),
            )
            conn.execute("COMMIT")
            return int(cur.rowcount or 0)
        except Exception:
            conn.execute("ROLLBACK")
            raise


def _resolve_hash_family(conn: sqlite3.Connection, generation_hash: str) -> str | None:
    row = conn.execute(
        "SELECT view_family FROM feature_view_generations WHERE generation_hash = ? LIMIT 1",
        (generation_hash,),
    ).fetchone()
    return str(row["view_family"]) if row is not None else None
