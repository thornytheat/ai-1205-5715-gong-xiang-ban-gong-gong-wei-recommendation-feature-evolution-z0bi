"""Top-level orchestration pipeline linking all seven coworking feature subpackages."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from cowork_desk_feats.amenity_psi_detector import AmenityPSIDetectorService
from cowork_desk_feats.booking_oof_shield import BookingEventRecord, BookingOOFShieldService
from cowork_desk_feats.core.cache_coexistence import CoexistencePolicy
from cowork_desk_feats.core.hub_sqlite import (
    CoworkFeatureError,
    ReasonCode,
    load_policy,
    resolve_writable_db_path,
)
from cowork_desk_feats.cowork_vector_assembler import (
    CoworkVectorAssemblerService,
    DeskFeatureInputRow,
)
from cowork_desk_feats.desk_density_norm import DeskDensityNormService, OccupancyObservation
from cowork_desk_feats.desk_feat_audit import DeskFeatAuditService
from cowork_desk_feats.desk_feat_audit.cutover_receipt import (
    build_cutover_receipt,
    export_cutover_receipt_atomic,
    persist_cutover_receipt,
)
from cowork_desk_feats.hub_schema_vault import FeatureViewGeneration, HubSchemaVaultService
from cowork_desk_feats.new_park_fallback import CampusAmenityProfile, NewParkFallbackService


class CoworkFeaturePipeline:
    """Coordinates view-generation evolution, leakage shielding, and cold-park fallback."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
    ) -> None:
        self.db_path = resolve_writable_db_path(db_path)
        self.policy = load_policy(policy_path)
        cold_cfg = self.policy.get("cold_start", {})
        vec_cfg = self.policy.get("vector_assembler", {})
        seed = int(self.policy.get("seed", 5715))
        self.coexistence_policy = CoexistencePolicy.from_policy(self.policy)

        self.schema_vault = HubSchemaVaultService(self.db_path)
        self.density_norm = DeskDensityNormService(
            self.db_path,
            eps=float(self.policy.get("welford_eps", 1e-8)),
            zero_var_threshold=float(self.policy.get("zero_variance_threshold", 1e-12)),
        )
        self.oof_shield = BookingOOFShieldService(
            num_folds=int(self.policy.get("oof_num_folds", 5)),
            smoothing_weight=float(self.policy.get("oof_smoothing_weight", 8.0)),
            seed=seed,
        )
        self.psi_detector = AmenityPSIDetectorService(
            eps_floor=float(self.policy.get("psi_eps_floor", 1e-6)),
            warn_threshold=float(self.policy.get("psi_warn_threshold", 0.15)),
            alert_threshold=float(self.policy.get("psi_alert_threshold", 0.25)),
        )
        self.park_fallback = NewParkFallbackService(
            self.db_path,
            min_warm_bookings=int(cold_cfg.get("min_warm_bookings", 12)),
            temperature=float(cold_cfg.get("temperature", 1.65)),
            ood_z_threshold=float(cold_cfg.get("ood_z_threshold", 4.25)),
            min_calibrated_confidence=float(cold_cfg.get("min_calibrated_confidence", 0.35)),
            top_k_anchors=int(cold_cfg.get("top_k_anchors", 3)),
        )
        self.vector_assembler = CoworkVectorAssemblerService(
            self.db_path,
            max_amenity_seq_len=int(vec_cfg.get("max_amenity_seq_len", 8)),
            embedding_dim=int(vec_cfg.get("embedding_dim", 6)),
            seed=seed,
            batch_parity_tol=float(vec_cfg.get("batch_parity_tol", 1e-6)),
        )
        self.audit = DeskFeatAuditService(self.db_path)

    def switch_view_and_propagate(
        self,
        view_family: str,
        target_generation_id: str,
        expected_version: int,
        expected_active_generation_id: str | None = None,
        receipt_path: str | Path | None = None,
        coexist_retention_seconds: float | None = None,
        coexist_in_flight_grace_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Switch active view generation, adjudicate coexistence, and emit a cutover receipt.

        The schema-vault switch already adjudicates same-family coexistence, so the fan-out
        here is family-scoped: it drains stale same-family entries but never relabels the
        valid caches of another view family.
        """
        policy = self.coexistence_policy
        if coexist_retention_seconds is not None or coexist_in_flight_grace_seconds is not None:
            policy = replace(
                policy,
                retention_seconds=(
                    policy.retention_seconds
                    if coexist_retention_seconds is None
                    else coexist_retention_seconds
                ),
                in_flight_grace_seconds=(
                    policy.in_flight_grace_seconds
                    if coexist_in_flight_grace_seconds is None
                    else coexist_in_flight_grace_seconds
                ),
            )
        receipt = self.schema_vault.switch_generation(
            view_family=view_family,
            target_generation_id=target_generation_id,
            expected_version=expected_version,
            coexistence_policy=policy,
        )
        inv_density = self.density_norm.invalidate_cache(
            receipt.generation_hash, view_family=view_family
        )
        inv_fallback = self.park_fallback.invalidate_cache(
            receipt.generation_hash, view_family=view_family
        )
        inv_assembler = self.vector_assembler.invalidate_cache(
            receipt.generation_hash, view_family=view_family
        )

        is_retry = receipt.reason_code == ReasonCode.IDEMPOTENT_REPLAY
        if expected_active_generation_id is not None:
            is_retry = is_retry and receipt.previous_generation_id == expected_active_generation_id
        cutover = build_cutover_receipt(
            self.db_path,
            view_family=view_family,
            activation=receipt,
            policy=policy,
            expected_version=expected_version,
            is_retry=is_retry,
        )
        audit_receipt_id = persist_cutover_receipt(self.db_path, cutover)
        cutover = replace(cutover, audit_receipt_id=audit_receipt_id)
        if receipt_path is not None:
            export_cutover_receipt_atomic(receipt_path, cutover)

        affected = ("desk_density_norm", "new_park_fallback", "cowork_vector_assembler")
        audit_entry = self.audit.record_event(
            event_type="VIEW_GENERATION_SWITCH",
            view_family=view_family,
            generation_id=receipt.active_generation_id,
            generation_hash=receipt.generation_hash,
            reason_code=ReasonCode.STALE_CACHE_INVALIDATED,
            affected_stages=affected,
            details={
                "previous_generation_id": receipt.previous_generation_id,
                "optimistic_ver": receipt.optimistic_ver,
                "activation_reason_code": receipt.reason_code,
                "invalidated_in_tx": receipt.invalidated_cache_count,
                "retained_in_tx": receipt.retained_cache_count,
                "foreign_untouched_count": receipt.foreign_untouched_count,
                "invalidated_followups": {
                    "desk_density_norm": inv_density,
                    "new_park_fallback": inv_fallback,
                    "cowork_vector_assembler": inv_assembler,
                },
                "cutover_receipt_id": cutover.receipt_id,
            },
        )
        reconciliation = self.audit.reconcile_generation(view_family=view_family)
        return {
            "activation_receipt": receipt.to_dict(),
            "cutover_receipt": cutover.to_dict(),
            "audit_receipt": audit_entry.to_dict(),
            "reconciliation": reconciliation.to_dict(),
        }

    def run_standard_pipeline(
        self,
        bookings_payload: dict[str, Any],
        catalog_payload: dict[str, Any],
        switch_to_v2: bool = True,
        receipt_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute full coworking cross-gen bridge, OOF shield, PSI, cold-park, and vector pack."""
        gen_v1 = FeatureViewGeneration.from_dict(bookings_payload["view_generation_v1"])
        gen_v2 = FeatureViewGeneration.from_dict(bookings_payload["view_generation_v2"])
        view_family = gen_v1.view_family

        self.schema_vault.register_generation(gen_v1, strict_window=True)
        self.schema_vault.register_generation(gen_v2, strict_window=True)

        active = self.schema_vault.get_active_generation(view_family)
        if active is None:
            self.switch_view_and_propagate(view_family, gen_v1.generation_id, expected_version=0)
            active = self.schema_vault.get_active_generation(view_family)

        assert active is not None
        # Warm caches under v1 before evolving to v2 so propagation is exercised end-to-end
        v1_obs = [
            OccupancyObservation(
                park_id=str(b["park_id"]),
                metric_name="hot_desk_occupancy_ratio",
                value=float(
                    (b.get("raw_v1_features") or {}).get("open_desk_ratio_pct", 50.0) * 0.01
                    if "raw_v1_features" in b
                    else (b.get("raw_v2_features") or {}).get("hot_desk_occupancy_ratio", 0.5)
                ),
                desk_type=str(b.get("desk_type", "hot_desk")),
                observed_ts=str(b["event_ts"]),
            )
            for b in bookings_payload.get("bookings", [])
        ]
        self.density_norm.fit_and_normalize(v1_obs, generation=active, use_cache=True)
        mature_profiles = [
            CampusAmenityProfile.from_dict(c) for c in catalog_payload.get("mature_campuses", [])
        ]
        self.park_fallback.build_index(mature_profiles, generation=active, use_cache=True)

        switch_result: dict[str, Any] | None = None
        if switch_to_v2 and active.generation_id != gen_v2.generation_id:
            switch_result = self.switch_view_and_propagate(
                view_family=view_family,
                target_generation_id=gen_v2.generation_id,
                expected_version=active.optimistic_ver,
                expected_active_generation_id=active.generation_id,
                receipt_path=receipt_path,
            )
            active = self.schema_vault.get_active_generation(view_family)
            assert active is not None

        # Cross-generation bridging onto v2 unified slots
        bridged_records: list[dict[str, Any]] = []
        density_observations: list[OccupancyObservation] = []
        booking_events: list[BookingEventRecord] = []

        for row in bookings_payload.get("bookings", []):
            booking_events.append(BookingEventRecord.from_dict(row))
            if "raw_v2_features" in row:
                raw_feats = row["raw_v2_features"]
                src_gen = gen_v2
            else:
                raw_feats = row.get("raw_v1_features", {})
                src_gen = gen_v1
            bridged = self.schema_vault.bridge_record(src_gen, gen_v2, raw_feats)
            bridged_records.append(
                {
                    "booking_id": row["booking_id"],
                    "park_id": row["park_id"],
                    "bridged": bridged.to_dict(),
                }
            )
            for slot_name, slot_val in bridged.values.items():
                density_observations.append(
                    OccupancyObservation(
                        park_id=str(row["park_id"]),
                        metric_name=slot_name,
                        value=float(slot_val),
                        desk_type=str(row.get("desk_type", "hot_desk")),
                        observed_ts=str(row["event_ts"]),
                    )
                )

        density_report = self.density_norm.fit_and_normalize(
            density_observations,
            generation=active,
            use_cache=True,
        )
        oof_report = self.oof_shield.encode_bookings(
            booking_events,
            cutoff_ts=str(bookings_payload["cutoff_ts"]),
        )
        psi_summary = self.psi_detector.evaluate_drift_and_slices(
            baseline_buckets=catalog_payload.get("amenity_baseline_buckets", {}),
            current_buckets=catalog_payload.get("amenity_current_buckets", {}),
        )
        cold_index = self.park_fallback.build_index(mature_profiles, generation=active, use_cache=True)
        cold_decisions = {
            c["park_id"]: self.park_fallback.resolve_cold_park(c, cold_index)
            for c in catalog_payload.get("cold_campuses", [])
        }

        oof_by_booking = {s.booking_id: s for s in oof_report.encoded_samples}
        vector_inputs: list[DeskFeatureInputRow] = []
        for idx, row in enumerate(bookings_payload.get("bookings", [])):
            bridged_vals = bridged_records[idx]["bridged"]["values"]
            numeric_tuple = tuple(float(bridged_vals[s.name]) for s in gen_v2.slots)
            oof_sample = oof_by_booking[row["booking_id"]]
            park_id = str(row["park_id"])
            cold_dec = cold_decisions.get(park_id)
            cold_ctr = cold_dec.estimated_ctr if cold_dec is not None else cold_index.global_prior_ctr
            vector_inputs.append(
                DeskFeatureInputRow(
                    row_id=str(row["booking_id"]),
                    park_id=park_id,
                    numeric_features=numeric_tuple,
                    amenity_tags=tuple(row.get("amenity_tags", ())),
                    slot_mask=tuple(1 for _ in numeric_tuple),
                    oof_conv_prior=oof_sample.team_oof_conv_rate,
                    cold_park_ctr=cold_ctr,
                )
            )

        vector_packet = self.vector_assembler.assemble_batch(
            vector_inputs,
            generation=active,
            use_cache=True,
        )
        parity_check = self.vector_assembler.check_batch_invariance(
            vector_inputs[:8],
            generation=active,
        )

        self.audit.record_for_generation(
            event_type="PIPELINE_RUN_COMPLETE",
            generation=active,
            reason_code=ReasonCode.OK,
            affected_stages=("desk_density_norm", "new_park_fallback", "cowork_vector_assembler"),
            details={
                "booking_count": len(booking_events),
                "oof_blocked": oof_report.blocked_count,
                "cold_parks_evaluated": list(cold_decisions.keys()),
                "batch_invariance_max_diff": parity_check.max_abs_diff,
            },
        )
        reconciliation = self.audit.reconcile_generation(view_family=view_family)

        return {
            "active_generation": active.to_dict(),
            "view_switch": switch_result,
            "cutover_receipt": (switch_result or {}).get("cutover_receipt"),
            "bridged_count": len(bridged_records),
            "density_norm": {
                "cache_hit": density_report.cache_hit,
                "collapsed_metrics": list(density_report.collapsed_metrics),
                "stats_by_metric": {k: v.to_dict() for k, v in density_report.stats_by_metric.items()},
            },
            "oof_shield": {
                "fit_sample_count": oof_report.fit_sample_count,
                "blocked_count": oof_report.blocked_count,
                "global_train_prior": oof_report.global_train_prior,
                "violations": [v.to_dict() for v in oof_report.violations],
            },
            "amenity_psi": psi_summary.to_dict(),
            "cold_park_fallbacks": {k: v.to_dict() for k, v in cold_decisions.items()},
            "vector_assembler": {
                "batch_size": vector_packet.batch_size,
                "padded_seq_len": vector_packet.padded_seq_len,
                "output_dim": vector_packet.output_dim,
                "batch_invariance": parity_check.to_dict(),
            },
            "reconciliation": reconciliation.to_dict(),
        }

    def run_degraded_scenarios(
        self,
        bookings_payload: dict[str, Any],
        catalog_payload: dict[str, Any],
        degraded_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Exercise all eight numerical, leakage, schema, OOD, and cache TRAP protections."""
        gen_v1 = FeatureViewGeneration.from_dict(bookings_payload["view_generation_v1"])
        gen_v2 = FeatureViewGeneration.from_dict(bookings_payload["view_generation_v2"])
        view_family = gen_v1.view_family
        self.schema_vault.register_generation(gen_v1, strict_window=True)
        self.schema_vault.register_generation(gen_v2, strict_window=True)

        active = self.schema_vault.get_active_generation(view_family)
        if active is None:
            self.switch_view_and_propagate(view_family, gen_v1.generation_id, expected_version=0)
            active = self.schema_vault.get_active_generation(view_family)
        assert active is not None

        # Overlapping half-open generation window rejected
        overlap_status = "UNEXPECTED_PASS"
        try:
            self.schema_vault.register_generation(
                degraded_payload["overlapping_generation"],
                strict_window=True,
            )
        except CoworkFeatureError as exc:
            overlap_status = exc.reason_code

        # Stale WAL optimistic version rejected
        stale_wal_status = "UNEXPECTED_PASS"
        try:
            self.schema_vault.switch_generation(
                view_family=view_family,
                target_generation_id=gen_v2.generation_id,
                expected_version=active.optimistic_ver + 99,
            )
        except CoworkFeatureError as exc:
            stale_wal_status = exc.reason_code

        # Large offset series & zero-variance constant series
        offset_obs = [
            OccupancyObservation.from_dict(item)
            for item in degraded_payload["large_offset_density_series"]
        ]
        const_obs = [
            OccupancyObservation.from_dict(item)
            for item in degraded_payload["constant_zero_variance_series"]
        ]
        density_degraded = self.density_norm.fit_and_normalize(
            offset_obs + const_obs,
            generation=active,
            use_cache=False,
        )

        # OOF future/test leakage blocked
        oof_report = self.oof_shield.encode_bookings(
            bookings_payload["bookings"],
            cutoff_ts=str(bookings_payload["cutoff_ts"]),
        )

        # Empty & all-negative degenerate slices
        deg_slices = degraded_payload["degenerate_amenity_slices"]
        psi_empty = self.psi_detector.check_feature_psi(
            "empty_psi_distribution",
            deg_slices["empty_psi_distribution"]["baseline"],
            deg_slices["empty_psi_distribution"]["current"],
        )
        slice_empty = self.psi_detector.evaluate_slice(
            "empty_slice",
            deg_slices["empty_slice"]["y_true"],
            deg_slices["empty_slice"]["y_score"],
        )
        slice_all_neg = self.psi_detector.evaluate_slice(
            "all_negative_slice",
            deg_slices["all_negative_slice"]["y_true"],
            deg_slices["all_negative_slice"]["y_score"],
        )

        # Synthetic OOD campus rejected
        mature_profiles = [
            CampusAmenityProfile.from_dict(c) for c in catalog_payload["mature_campuses"]
        ]
        cold_index = self.park_fallback.build_index(mature_profiles, generation=active, use_cache=True)
        ood_decision = self.park_fallback.resolve_cold_park(
            degraded_payload["ood_synthetic_campus"],
            cold_index,
        )

        # Batch=1 vs padded mixed-length batch invariance
        batch_rows = [
            DeskFeatureInputRow.from_dict(r) for r in degraded_payload["mixed_length_batch_rows"]
        ]
        parity = self.vector_assembler.check_batch_invariance(batch_rows, generation=active)

        # View switch invalidates downstream caches and reconciles
        self.density_norm.fit_and_normalize(offset_obs, generation=active, use_cache=True)
        self.vector_assembler.assemble_batch(batch_rows, generation=active, use_cache=True)
        target_next = (
            gen_v2.generation_id
            if active.generation_id != gen_v2.generation_id
            else gen_v1.generation_id
        )
        switch_report = self.switch_view_and_propagate(
            view_family=view_family,
            target_generation_id=target_next,
            expected_version=active.optimistic_ver,
        )

        return {
            "guard_25_window_overlap": overlap_status,
            "guard_26_stale_wal_commit": stale_wal_status,
            "guard_32_welford_density": {
                "collapsed_metrics": list(density_degraded.collapsed_metrics),
                "stats": {k: v.to_dict() for k, v in density_degraded.stats_by_metric.items()},
            },
            "guard_42_oof_blocked": {
                "blocked_count": oof_report.blocked_count,
                "reason_codes": [v.reason_code for v in oof_report.violations],
            },
            "guard_43_degenerate_metrics": {
                "empty_psi": psi_empty.to_dict(),
                "empty_slice": slice_empty.to_dict(),
                "all_negative_slice": slice_all_neg.to_dict(),
            },
            "guard_44_ood_guard": ood_decision.to_dict(),
            "guard_53_batch_invariance": parity.to_dict(),
            "guard_54_cache_propagation": switch_report["reconciliation"],
            "guard_55_cutover_receipt": switch_report["cutover_receipt"],
        }


def load_json_dataset(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
