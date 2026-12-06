"""Service facade for new coworking park cold-start similarity bridge and OOD guard."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
from cowork_desk_feats.core.hub_sqlite import connect_wal, utc_now_iso
from cowork_desk_feats.hub_schema_vault.contracts import GenerationSummary
from cowork_desk_feats.new_park_fallback.cold_park_bridge import (
    build_mature_anchor_index,
    fit_temperature_scaler,
    resolve_cold_campus_fallback,
)
from cowork_desk_feats.new_park_fallback.contracts import (
    CampusAmenityProfile,
    ColdParkFallbackDecision,
    MatureAnchorIndex,
)


class NewParkFallbackService:
    """Bridges newly opened coworking campuses to mature anchors with OOD rejection."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        min_warm_bookings: int = 12,
        temperature: float = 1.65,
        ood_z_threshold: float = 4.25,
        min_calibrated_confidence: float = 0.35,
        top_k_anchors: int = 3,
    ) -> None:
        self.db_path = db_path
        self.min_warm_bookings = int(min_warm_bookings)
        self.temperature = float(temperature)
        self.ood_z_threshold = float(ood_z_threshold)
        self.min_calibrated_confidence = float(min_calibrated_confidence)
        self.top_k_anchors = int(top_k_anchors)

    def build_index(
        self,
        mature_campuses: Sequence[CampusAmenityProfile | dict[str, Any]],
        generation: GenerationSummary | None = None,
        generation_id: str = "gen_v2_unified_desk",
        generation_hash: str = "default_hash",
        use_cache: bool = True,
    ) -> MatureAnchorIndex:
        gen_id = generation.generation_id if generation is not None else generation_id
        gen_hash = generation.generation_hash if generation is not None else generation_hash
        parsed = [
            c if isinstance(c, CampusAmenityProfile) else CampusAmenityProfile.from_dict(c)
            for c in mature_campuses
        ]
        return build_mature_anchor_index(
            self.db_path,
            campuses=parsed,
            generation_id=gen_id,
            generation_hash=gen_hash,
            min_warm_bookings=self.min_warm_bookings,
            ood_z_threshold=self.ood_z_threshold,
            use_cache=use_cache,
        )

    def resolve_cold_park(
        self,
        campus: CampusAmenityProfile | dict[str, Any],
        index: MatureAnchorIndex,
    ) -> ColdParkFallbackDecision:
        profile = campus if isinstance(campus, CampusAmenityProfile) else CampusAmenityProfile.from_dict(campus)
        return resolve_cold_campus_fallback(
            campus=profile,
            index=index,
            min_warm_bookings=self.min_warm_bookings,
            temperature=self.temperature,
            ood_z_threshold=self.ood_z_threshold,
            min_calibrated_confidence=self.min_calibrated_confidence,
            top_k=self.top_k_anchors,
        )

    def calibrate_temperature(
        self,
        logit_samples: Sequence[float],
        labels: Sequence[int],
    ) -> dict[str, float]:
        best_t, ece_before, ece_after = fit_temperature_scaler(logit_samples, labels)
        return {
            "best_temperature": best_t,
            "ece_before": ece_before,
            "ece_after": ece_after,
        }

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
                        WHERE e.stage_name = 'new_park_fallback'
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
                        WHERE stage_name = 'new_park_fallback'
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
