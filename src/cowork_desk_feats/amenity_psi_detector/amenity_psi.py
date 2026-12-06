"""Safe PSI drift calculation and zero-sample / all-negative bucket ranking metrics."""

from __future__ import annotations

import math
from typing import Sequence

from cowork_desk_feats.amenity_psi_detector.contracts import (
    AmenityPSIBucketDetail,
    AmenityPSIResult,
    SliceMetricReport,
)
from cowork_desk_feats.core.hub_sqlite import ReasonCode


def _normalize_distribution(weights: Sequence[float], eps_floor: float) -> list[float] | None:
    if not weights:
        return None
    total = sum(max(0.0, float(w)) for w in weights)
    if total <= 0.0:
        return None
    probs = [max(max(0.0, float(w)) / total, eps_floor) for w in weights]
    renorm = sum(probs)
    return [p / renorm for p in probs]


def compute_safe_psi(
    feature_name: str,
    baseline_weights: Sequence[float],
    current_weights: Sequence[float],
    eps_floor: float = 1e-6,
    warn_threshold: float = 0.15,
    alert_threshold: float = 0.25,
) -> AmenityPSIResult:
    """Compute PSI and Jensen-Shannon divergence with zero-sum / empty bucket safety."""
    if not baseline_weights or not current_weights or len(baseline_weights) != len(current_weights):
        return AmenityPSIResult(
            feature_name=feature_name,
            psi_score=0.0,
            js_divergence=0.0,
            alert_level="degenerate",
            is_degenerate=True,
            reason_code=ReasonCode.EMPTY_SLICE,
        )

    p_dist = _normalize_distribution(baseline_weights, eps_floor)
    q_dist = _normalize_distribution(current_weights, eps_floor)
    if p_dist is None or q_dist is None:
        return AmenityPSIResult(
            feature_name=feature_name,
            psi_score=0.0,
            js_divergence=0.0,
            alert_level="degenerate",
            is_degenerate=True,
            reason_code=ReasonCode.EMPTY_SLICE,
        )

    psi_total = 0.0
    js_total = 0.0
    details: list[AmenityPSIBucketDetail] = []
    for idx, (p_i, q_i) in enumerate(zip(p_dist, q_dist)):
        contrib = (q_i - p_i) * math.log(q_i / p_i)
        psi_total += contrib
        m_i = 0.5 * (p_i + q_i)
        js_total += 0.5 * (p_i * math.log(p_i / m_i) + q_i * math.log(q_i / m_i))
        details.append(
            AmenityPSIBucketDetail(
                bucket_index=idx,
                baseline_prob=round(p_i, 8),
                current_prob=round(q_i, 8),
                psi_contribution=round(contrib, 8),
            )
        )

    if psi_total >= alert_threshold:
        level = "alert"
    elif psi_total >= warn_threshold:
        level = "warn"
    else:
        level = "ok"

    return AmenityPSIResult(
        feature_name=feature_name,
        psi_score=round(psi_total, 8),
        js_divergence=round(js_total, 8),
        alert_level=level,
        is_degenerate=False,
        reason_code=ReasonCode.OK,
        bucket_details=tuple(details),
    )


def compute_safe_pr_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute step-wise Precision-Recall AUC safely; returns 0.0 when pos_count == 0."""
    n = len(y_true)
    if n == 0 or n != len(y_score):
        return 0.0
    total_pos = sum(1 for y in y_true if int(y) > 0)
    if total_pos == 0:
        return 0.0

    paired = sorted(
        zip(y_score, y_true),
        key=lambda item: (-float(item[0]), -int(item[1])),
    )
    tp = 0
    fp = 0
    prev_recall = 0.0
    pr_auc = 0.0
    for _, label in paired:
        if int(label) > 0:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / total_pos
        pr_auc += (recall - prev_recall) * precision
        prev_recall = recall
    return round(pr_auc, 10)


def evaluate_slice_safe(
    slice_name: str,
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
) -> SliceMetricReport:
    """Evaluate precision, recall, F1, and PR-AUC safely on empty or all-negative slices."""
    if len(y_true) != len(y_score):
        raise ValueError(f"Mismatched slice lengths for {slice_name}: {len(y_true)} vs {len(y_score)}")

    total = len(y_true)
    if total == 0:
        return SliceMetricReport(
            slice_name=slice_name,
            total_samples=0,
            positive_count=0,
            negative_count=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            pr_auc=0.0,
            raw_accuracy=0.0,
            is_degenerate=True,
            reason_code=ReasonCode.EMPTY_SLICE,
        )

    pos_cnt = sum(1 for y in y_true if int(y) > 0)
    neg_cnt = total - pos_cnt

    tp = fp = tn = fn = 0
    for y, s in zip(y_true, y_score):
        pred = 1 if float(s) >= threshold else 0
        actual = 1 if int(y) > 0 else 0
        if pred == 1 and actual == 1:
            tp += 1
        elif pred == 1 and actual == 0:
            fp += 1
        elif pred == 0 and actual == 0:
            tn += 1
        else:
            fn += 1

    raw_acc = (tp + tn) / total
    if pos_cnt == 0:
        # All-negative slice: precision/recall/F1/PR-AUC cannot be meaningfully elevated
        return SliceMetricReport(
            slice_name=slice_name,
            total_samples=total,
            positive_count=0,
            negative_count=neg_cnt,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            pr_auc=0.0,
            raw_accuracy=round(raw_acc, 8),
            is_degenerate=True,
            reason_code=ReasonCode.ALL_NEGATIVE_BUCKET,
        )

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    pr_auc = compute_safe_pr_auc(y_true, y_score)
    is_single_class = neg_cnt == 0
    reason = ReasonCode.SINGLE_CLASS_DEGENERATE if is_single_class else ReasonCode.OK

    return SliceMetricReport(
        slice_name=slice_name,
        total_samples=total,
        positive_count=pos_cnt,
        negative_count=neg_cnt,
        precision=round(precision, 8),
        recall=round(recall, 8),
        f1=round(f1, 8),
        pr_auc=round(pr_auc, 8),
        raw_accuracy=round(raw_acc, 8),
        is_degenerate=is_single_class,
        reason_code=reason,
    )
