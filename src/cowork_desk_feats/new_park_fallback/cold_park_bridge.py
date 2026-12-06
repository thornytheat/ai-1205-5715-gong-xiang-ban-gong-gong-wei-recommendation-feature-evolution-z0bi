"""Cold-park similarity bridging, temperature-scaled calibration, ECE, and OOD guard."""

from __future__ import annotations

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
from cowork_desk_feats.new_park_fallback.contracts import (
    AnchorMatch,
    CampusAmenityProfile,
    ColdParkFallbackDecision,
    MatureAnchorIndex,
)


def _standardize(vec: Sequence[float], mean: Sequence[float], std: Sequence[float]) -> list[float]:
    return [(v - m) / s for v, m, s in zip(vec, mean, std)]


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def stabilized_temperature_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute numerically stable softmax(logits / temperature)."""
    if not logits:
        return []
    temp = max(1e-4, float(temperature))
    scaled = [float(x) / temp for x in logits]
    max_val = max(scaled)
    exps = [math.exp(x - max_val) for x in scaled]
    denom = sum(exps)
    if denom <= 0.0:
        return [1.0 / len(logits)] * len(logits)
    return [e / denom for e in exps]


def compute_expected_calibration_error(
    confidences: Sequence[float],
    accuracies: Sequence[int],
    num_bins: int = 5,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform [0, 1] confidence bins."""
    n = len(confidences)
    if n == 0 or n != len(accuracies):
        return 0.0
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        indices = [
            i
            for i, c in enumerate(confidences)
            if (low <= c < high) or (b == num_bins - 1 and c == 1.0)
        ]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(1.0 if int(accuracies[i]) > 0 else 0.0 for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_conf - avg_acc)
    return round(ece, 8)


def fit_temperature_scaler(
    logit_samples: Sequence[float],
    labels: Sequence[int],
    candidates: Sequence[float] = (0.75, 1.0, 1.25, 1.5, 1.8, 2.2, 2.8, 3.5),
) -> tuple[float, float, float]:
    """Select temperature minimizing NLL/ECE on validation logits; returns (best_T, ece_before, ece_after)."""
    if not logit_samples or len(logit_samples) != len(labels):
        return 1.0, 0.0, 0.0

    def _sigmoid(x: float) -> float:
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    raw_probs = [_sigmoid(float(z)) for z in logit_samples]
    ece_before = compute_expected_calibration_error(raw_probs, labels)

    best_temp = 1.0
    best_nll = float("inf")
    best_ece = ece_before
    for temp in candidates:
        probs = [_sigmoid(float(z) / temp) for z in logit_samples]
        nll = 0.0
        for p, y in zip(probs, labels):
            p_clip = max(1e-9, min(1.0 - 1e-9, p))
            nll -= math.log(p_clip) if int(y) > 0 else math.log(1.0 - p_clip)
        if nll < best_nll:
            best_nll = nll
            best_temp = temp
            best_ece = compute_expected_calibration_error(probs, labels)
    return best_temp, ece_before, best_ece


def build_cold_park_cache_key(
    generation_id: str,
    generation_hash: str,
    min_warm_bookings: int,
    ood_z_threshold: float,
) -> str:
    return canonical_hash(
        {
            "stage": "new_park_fallback",
            "code_version": CODE_VERSION,
            "generation_id": generation_id,
            "generation_hash": generation_hash,
            "min_warm_bookings": min_warm_bookings,
            "ood_z_threshold": ood_z_threshold,
        }
    )


def build_mature_anchor_index(
    db_path: str | Path | None,
    campuses: Sequence[CampusAmenityProfile],
    generation_id: str,
    generation_hash: str,
    min_warm_bookings: int = 12,
    ood_z_threshold: float = 4.25,
    use_cache: bool = True,
) -> MatureAnchorIndex:
    """Build or load cached mature campus centroid index keyed by view generation."""
    cache_key = build_cold_park_cache_key(
        generation_id=generation_id,
        generation_hash=generation_hash,
        min_warm_bookings=min_warm_bookings,
        ood_z_threshold=ood_z_threshold,
    )
    if use_cache:
        with connect_wal(db_path) as conn:
            row = conn.execute(
                """
                SELECT payload_json, generation_hash, status
                FROM stage_cache_entries
                WHERE stage_name = 'new_park_fallback' AND cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is not None and row["status"] == "valid" and row["generation_hash"] == generation_hash:
            mark_cache_read(db_path, stage_name="new_park_fallback", cache_key=cache_key)
            return MatureAnchorIndex.from_dict(json.loads(row["payload_json"]), cache_hit=True)

    warm = [c for c in campuses if c.warm_bookings >= min_warm_bookings]
    if not warm:
        warm = list(campuses)

    vecs = [c.feature_vector() for c in warm]
    dim = len(vecs[0]) if vecs else 7
    means: list[float] = []
    stds: list[float] = []
    for d in range(dim):
        col = [v[d] for v in vecs]
        n = len(col)
        m = sum(col) / n if n > 0 else 0.0
        var = sum((x - m) * (x - m) for x in col) / n if n > 0 else 1.0
        means.append(m)
        stds.append(math.sqrt(max(0.0, var) + 1e-6))

    prior_ctr = sum(c.historical_ctr for c in warm) / len(warm) if warm else 0.18
    index = MatureAnchorIndex(
        generation_id=generation_id,
        generation_hash=generation_hash,
        cache_key=cache_key,
        cache_hit=False,
        centroid_mean=tuple(means),
        centroid_std=tuple(stds),
        global_prior_ctr=round(prior_ctr, 8),
        anchors=tuple(warm),
    )

    if use_cache:
        now = utc_now_iso()
        config_hash = canonical_hash({"min_warm_bookings": min_warm_bookings, "ood_z_threshold": ood_z_threshold})
        payload = json.dumps(index.to_dict(), sort_keys=True, ensure_ascii=False)
        with connect_wal(db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                allowed, family = cache_write_allowed(
                    conn, generation_id=generation_id, generation_hash=generation_hash
                )
                if not allowed:
                    conn.execute("COMMIT")
                    return index
                conn.execute(
                    """
                    INSERT INTO stage_cache_entries (
                        stage_name, cache_key, generation_id, generation_hash,
                        config_hash, payload_json, status, updated_at
                    ) VALUES ('new_park_fallback', ?, ?, ?, ?, ?, 'valid', ?)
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
                    stage_name="new_park_fallback",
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

    return index


def resolve_cold_campus_fallback(
    campus: CampusAmenityProfile,
    index: MatureAnchorIndex,
    min_warm_bookings: int = 12,
    temperature: float = 1.65,
    ood_z_threshold: float = 4.25,
    min_calibrated_confidence: float = 0.35,
    top_k: int = 3,
) -> ColdParkFallbackDecision:
    """Resolve cold campus fallback CTR with calibrated confidence and OOD rejection."""
    z_target = _standardize(campus.feature_vector(), index.centroid_mean, index.centroid_std)
    ood_dist = math.sqrt(sum(z * z for z in z_target) / max(1, len(z_target)))

    if campus.warm_bookings >= min_warm_bookings and ood_dist <= ood_z_threshold:
        return ColdParkFallbackDecision(
            park_id=campus.park_id,
            generation_id=index.generation_id,
            fallback_tier="WARM_PARK_DIRECT",
            estimated_ctr=round(campus.historical_ctr, 8),
            raw_confidence=0.95,
            calibrated_confidence=0.92,
            ood_distance=round(ood_dist, 6),
            is_ood=False,
            reason_code=ReasonCode.WARM_PARK_DIRECT,
        )

    scored: list[tuple[float, CampusAmenityProfile]] = []
    for anchor in index.anchors:
        z_anchor = _standardize(anchor.feature_vector(), index.centroid_mean, index.centroid_std)
        cos_sim = _cosine_similarity(z_target, z_anchor)
        scored.append((cos_sim, anchor))
    scored.sort(key=lambda pair: (-pair[0], pair[1].park_id))
    top_matches = scored[: max(1, top_k)]

    logits = [sim * 4.0 for sim, _ in top_matches]
    raw_weights = stabilized_temperature_softmax(logits, temperature=1.0)
    cal_weights = stabilized_temperature_softmax(logits, temperature=temperature)

    max_sim = max((sim for sim, _ in top_matches), default=0.0)
    raw_conf = max(0.0, min(0.999, max(raw_weights) * max(0.0, (max_sim + 1.0) * 0.5)))

    # Temperature-scaled and OOD-energy-damped confidence calibration
    distance_penalty = math.exp(-0.35 * max(0.0, ood_dist - 1.5))
    cal_conf = max(0.0, min(0.999, max(cal_weights) * max(0.0, (max_sim + 1.0) * 0.5) * distance_penalty))

    anchor_items = tuple(
        AnchorMatch(
            anchor_park_id=anchor.park_id,
            raw_cosine_similarity=round(sim, 6),
            calibrated_weight=round(w, 6),
            anchor_ctr=anchor.historical_ctr,
        )
        for (sim, anchor), w in zip(top_matches, cal_weights)
    )

    if ood_dist > ood_z_threshold or cal_conf < min_calibrated_confidence:
        return ColdParkFallbackDecision(
            park_id=campus.park_id,
            generation_id=index.generation_id,
            fallback_tier="GLOBAL_PRIOR_FALLBACK",
            estimated_ctr=round(index.global_prior_ctr, 8),
            raw_confidence=round(raw_conf, 6),
            calibrated_confidence=round(cal_conf, 6),
            ood_distance=round(ood_dist, 6),
            is_ood=True,
            reason_code=ReasonCode.OOD_CAMPUS_REJECTED,
            anchors=anchor_items,
        )

    blended_ctr = sum(w * anchor.historical_ctr for (_, anchor), w in zip(top_matches, cal_weights))
    return ColdParkFallbackDecision(
        park_id=campus.park_id,
        generation_id=index.generation_id,
        fallback_tier="ANCHOR_PARK_BRIDGED",
        estimated_ctr=round(blended_ctr, 8),
        raw_confidence=round(raw_conf, 6),
        calibrated_confidence=round(cal_conf, 6),
        ood_distance=round(ood_dist, 6),
        is_ood=False,
        reason_code=ReasonCode.COLD_PARK_BRIDGED,
        anchors=anchor_items,
    )
