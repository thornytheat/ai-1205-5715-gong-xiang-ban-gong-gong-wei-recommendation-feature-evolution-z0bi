"""Public service facade for Welford coworking desk-density normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from cowork_desk_feats.core.cache_coexistence import mark_cache_read
from cowork_desk_feats.core.hub_sqlite import canonical_hash, connect_wal
from cowork_desk_feats.desk_density_norm.contracts import (
    DensityNormReport,
    MetricWelfordStats,
    OccupancyObservation,
)
from cowork_desk_feats.desk_density_norm.density_scaler import (
    build_density_cache_key,
    fit_welford_by_metric,
    invalidate_density_caches,
    load_cached_scaler_stats,
    normalize_with_stats,
    save_cached_scaler_stats,
)
from cowork_desk_feats.hub_schema_vault.contracts import GenerationSummary


class DeskDensityNormService:
    """Fits, caches, and applies numerically stable desk-density scalers per view generation."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        eps: float = 1e-8,
        zero_var_threshold: float = 1e-12,
    ) -> None:
        self.db_path = db_path
        self.eps = float(eps)
        self.zero_var_threshold = float(zero_var_threshold)
        self._memory_cache: dict[str, tuple[str, dict[str, MetricWelfordStats]]] = {}

    def fit_and_normalize(
        self,
        observations: Iterable[OccupancyObservation | dict[str, Any]],
        generation: GenerationSummary | None = None,
        generation_id: str = "gen_v2_unified_desk",
        generation_hash: str = "default_hash",
        metric_scope: str = "all",
        use_cache: bool = True,
    ) -> DensityNormReport:
        gen_id = generation.generation_id if generation is not None else generation_id
        gen_hash = generation.generation_hash if generation is not None else generation_hash

        parsed = [
            obs if isinstance(obs, OccupancyObservation) else OccupancyObservation.from_dict(obs)
            for obs in observations
        ]
        config_hash = canonical_hash(
            {"eps": self.eps, "zero_var_threshold": self.zero_var_threshold}
        )
        cache_key = build_density_cache_key(
            generation_id=gen_id,
            generation_hash=gen_hash,
            eps=self.eps,
            zero_var_threshold=self.zero_var_threshold,
            metric_scope=metric_scope,
        )

        stats: dict[str, MetricWelfordStats] | None = None
        cache_hit = False
        if use_cache:
            mem_entry = self._memory_cache.get(cache_key)
            if mem_entry is not None and mem_entry[0] == gen_hash:
                stats = mem_entry[1]
                cache_hit = True
                mark_cache_read(self.db_path, stage_name="desk_density_norm", cache_key=cache_key)
            else:
                stats = load_cached_scaler_stats(self.db_path, cache_key, gen_hash)
                if stats is not None:
                    self._memory_cache[cache_key] = (gen_hash, stats)
                    cache_hit = True

        write_rejected = False
        if stats is None:
            stats = fit_welford_by_metric(
                parsed,
                eps=self.eps,
                zero_var_threshold=self.zero_var_threshold,
            )
            if use_cache:
                stored = save_cached_scaler_stats(
                    self.db_path,
                    cache_key=cache_key,
                    generation_id=gen_id,
                    generation_hash=gen_hash,
                    config_hash=config_hash,
                    stats_by_metric=stats,
                )
                if stored:
                    self._memory_cache[cache_key] = (gen_hash, stats)
                else:
                    write_rejected = True

        normalized = normalize_with_stats(parsed, stats, generation_id=gen_id)
        collapsed = tuple(name for name, st in stats.items() if st.is_zero_variance)
        return DensityNormReport(
            generation_id=gen_id,
            generation_hash=gen_hash,
            cache_key=cache_key,
            cache_hit=cache_hit,
            stats_by_metric=stats,
            normalized_rows=tuple(normalized),
            collapsed_metrics=collapsed,
            cache_write_rejected=write_rejected,
        )

    def invalidate_cache(
        self,
        active_generation_hash: str | None = None,
        view_family: str | None = None,
    ) -> int:
        if active_generation_hash is None:
            self._memory_cache.clear()
        else:
            stale_keys = [
                k for k, (gh, _) in self._memory_cache.items() if gh != active_generation_hash
            ]
            for k in stale_keys:
                del self._memory_cache[k]
        return invalidate_density_caches(
            self.db_path,
            active_generation_hash=active_generation_hash,
            view_family=view_family,
        )

    def get_cache_entries(self) -> list[dict[str, Any]]:
        with connect_wal(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT cache_key, generation_id, generation_hash, status, updated_at
                FROM stage_cache_entries
                WHERE stage_name = 'desk_density_norm'
                ORDER BY updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]
