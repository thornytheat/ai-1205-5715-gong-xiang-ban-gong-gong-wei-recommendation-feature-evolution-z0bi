"""Out-Of-Fold team booking target encoding and strict temporal cutoff enforcement."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Iterable

from cowork_desk_feats.booking_oof_shield.contracts import (
    BookingEncodedSample,
    BookingEventRecord,
    LeakageViolation,
    OOFShieldReport,
)
from cowork_desk_feats.core.hub_sqlite import LeakageGuardError, ReasonCode


def _parse_utc(ts: str) -> datetime:
    text = ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def deterministic_group_fold(group_key: str, num_folds: int, seed: int) -> int:
    """Assign a deterministic fold index grouped by team_id to prevent same-team bleed."""
    if num_folds < 2:
        raise ValueError(f"num_folds must be >= 2 for OOF encoding, got {num_folds}")
    digest = hashlib.sha256(f"{seed}:{group_key}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % num_folds


def _smoothed_rate(pos: int, cnt: int, global_prior: float, smoothing: float) -> float:
    denom = cnt + smoothing
    if denom <= 0.0:
        return global_prior
    return (pos + smoothing * global_prior) / denom


def compute_oof_and_temporal_shield(
    records: Iterable[BookingEventRecord],
    cutoff_ts: str,
    num_folds: int = 5,
    smoothing_weight: float = 8.0,
    seed: int = 5715,
    strict_reject_contaminated_fit: bool = False,
) -> OOFShieldReport:
    """Fit target statistics strictly on historical train rows and encode out-of-fold."""
    cutoff_dt = _parse_utc(cutoff_ts)
    all_records = list(records)

    eligible_train: list[tuple[BookingEventRecord, int]] = []
    violations: list[LeakageViolation] = []

    for rec in all_records:
        rec_dt = _parse_utc(rec.event_ts)
        is_future = rec_dt >= cutoff_dt
        is_non_train = rec.split != "train"

        if is_future:
            violation = LeakageViolation(
                booking_id=rec.booking_id,
                split=rec.split,
                event_ts=rec.event_ts,
                cutoff_ts=cutoff_ts,
                reason_code=ReasonCode.FUTURE_BOOKING_LEAKAGE,
                detail=f"Event timestamp {rec.event_ts} >= cutoff {cutoff_ts}; excluded from fit",
            )
            violations.append(violation)
            if strict_reject_contaminated_fit and rec.split == "train":
                raise LeakageGuardError(violation.detail, ReasonCode.FUTURE_BOOKING_LEAKAGE)
            continue

        if is_non_train:
            violations.append(
                LeakageViolation(
                    booking_id=rec.booking_id,
                    split=rec.split,
                    event_ts=rec.event_ts,
                    cutoff_ts=cutoff_ts,
                    reason_code=ReasonCode.TEST_SPLIT_CONTAMINATION,
                    detail=f"Split '{rec.split}' excluded from training fit statistics",
                )
            )
            continue

        fold = deterministic_group_fold(rec.team_id, num_folds=num_folds, seed=seed)
        eligible_train.append((rec, fold))

    # Global prior computed strictly from eligible historical train rows
    total_train_cnt = len(eligible_train)
    total_train_pos = sum(1 for rec, _ in eligible_train if rec.converted > 0)
    global_prior = (total_train_pos / total_train_cnt) if total_train_cnt > 0 else 0.5

    # Per-fold global, team, and park accumulators
    fold_tot_cnt: dict[int, int] = {}
    fold_tot_pos: dict[int, int] = {}
    fold_tot_seats: dict[int, int] = {}

    team_tot: dict[str, tuple[int, int, int]] = {}
    team_by_fold: dict[tuple[str, int], tuple[int, int, int]] = {}
    park_tot: dict[str, tuple[int, int]] = {}
    park_by_fold: dict[tuple[str, int], tuple[int, int]] = {}

    for rec, fold in eligible_train:
        pos = 1 if rec.converted > 0 else 0
        seats = max(0, int(rec.seat_count))

        fold_tot_cnt[fold] = fold_tot_cnt.get(fold, 0) + 1
        fold_tot_pos[fold] = fold_tot_pos.get(fold, 0) + pos
        fold_tot_seats[fold] = fold_tot_seats.get(fold, 0) + seats

        tc, tp, ts = team_tot.get(rec.team_id, (0, 0, 0))
        team_tot[rec.team_id] = (tc + 1, tp + pos, ts + seats)

        fc, fp, fs = team_by_fold.get((rec.team_id, fold), (0, 0, 0))
        team_by_fold[(rec.team_id, fold)] = (fc + 1, fp + pos, fs + seats)

        pc, pp = park_tot.get(rec.park_id, (0, 0))
        park_tot[rec.park_id] = (pc + 1, pp + pos)

        pfc, pfp = park_by_fold.get((rec.park_id, fold), (0, 0))
        park_by_fold[(rec.park_id, fold)] = (pfc + 1, pfp + pos)

    encoded: list[BookingEncodedSample] = []
    for rec in all_records:
        rec_dt = _parse_utc(rec.event_ts)
        is_future = rec_dt >= cutoff_dt
        if rec.split == "train" and not is_future:
            fold = deterministic_group_fold(rec.team_id, num_folds=num_folds, seed=seed)
            oof_global_cnt = total_train_cnt - fold_tot_cnt.get(fold, 0)
            oof_global_pos = total_train_pos - fold_tot_pos.get(fold, 0)
            oof_prior = (oof_global_pos / oof_global_cnt) if oof_global_cnt > 0 else global_prior

            tc, tp, ts = team_tot.get(rec.team_id, (0, 0, 0))
            fc, fp, fs = team_by_fold.get((rec.team_id, fold), (0, 0, 0))
            other_tc, other_tp, other_ts = tc - fc, tp - fp, ts - fs

            pc, pp = park_tot.get(rec.park_id, (0, 0))
            pfc, pfp = park_by_fold.get((rec.park_id, fold), (0, 0))
            other_pc, other_pp = pc - pfc, pp - pfp

            team_rate = _smoothed_rate(other_tp, other_tc, oof_prior, smoothing_weight)
            park_rate = _smoothed_rate(other_pp, other_pc, oof_prior, smoothing_weight)
            avg_seats = (other_ts / other_tc) if other_tc > 0 else float(rec.seat_count)
            encoded.append(
                BookingEncodedSample(
                    booking_id=rec.booking_id,
                    team_id=rec.team_id,
                    park_id=rec.park_id,
                    split=rec.split,
                    fold_id=fold,
                    team_oof_conv_rate=round(team_rate, 10),
                    park_oof_conv_rate=round(park_rate, 10),
                    historical_avg_seats=round(avg_seats, 6),
                    leakage_blocked=False,
                    reason_code=ReasonCode.OK,
                )
            )
        else:
            # Valid/test or post-cutoff inference uses strictly pre-cutoff train priors only
            tc, tp, ts = team_tot.get(rec.team_id, (0, 0, 0))
            pc, pp = park_tot.get(rec.park_id, (0, 0))
            team_rate = _smoothed_rate(tp, tc, global_prior, smoothing_weight)
            park_rate = _smoothed_rate(pp, pc, global_prior, smoothing_weight)
            avg_seats = (ts / tc) if tc > 0 else float(rec.seat_count)
            reason = (
                ReasonCode.FUTURE_BOOKING_LEAKAGE
                if is_future
                else ReasonCode.TEST_SPLIT_CONTAMINATION
            )
            encoded.append(
                BookingEncodedSample(
                    booking_id=rec.booking_id,
                    team_id=rec.team_id,
                    park_id=rec.park_id,
                    split=rec.split,
                    fold_id=-1,
                    team_oof_conv_rate=round(team_rate, 10),
                    park_oof_conv_rate=round(park_rate, 10),
                    historical_avg_seats=round(avg_seats, 6),
                    leakage_blocked=True,
                    reason_code=reason,
                )
            )

    return OOFShieldReport(
        cutoff_ts=cutoff_ts,
        num_folds=num_folds,
        global_train_prior=round(global_prior, 10),
        fit_sample_count=total_train_cnt,
        blocked_count=len(violations),
        encoded_samples=tuple(encoded),
        violations=tuple(violations),
    )
