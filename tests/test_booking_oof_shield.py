"""Independent unit tests for booking_oof_shield."""

from __future__ import annotations

import unittest

from cowork_desk_feats.booking_oof_shield import BookingEventRecord, BookingOOFShieldService
from cowork_desk_feats.core.hub_sqlite import LeakageGuardError, ReasonCode


def _make_records() -> list[BookingEventRecord]:
    return [
        BookingEventRecord("b1", "team_a", "park_1", "hot_desk", 10, "2026-11-01T09:00:00Z", "train", 1),
        BookingEventRecord("b2", "team_b", "park_1", "hot_desk", 12, "2026-11-02T09:00:00Z", "train", 0),
        BookingEventRecord("b3", "team_c", "park_2", "private_suite", 20, "2026-11-03T09:00:00Z", "train", 1),
        BookingEventRecord("b4", "team_d", "park_2", "hot_desk", 6, "2026-11-04T09:00:00Z", "train", 0),
        BookingEventRecord("b5", "team_e", "park_1", "hot_desk", 14, "2026-11-05T09:00:00Z", "train", 1),
        BookingEventRecord("b6", "team_f", "park_3", "private_suite", 30, "2026-11-06T09:00:00Z", "train", 1),
        BookingEventRecord("b_val", "team_a", "park_1", "hot_desk", 16, "2026-11-18T10:00:00Z", "valid", 1),
        BookingEventRecord("b_fut", "team_b", "park_1", "hot_desk", 8, "2026-11-25T10:00:00Z", "test", 1),
    ]


class TestBookingOOFShield(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BookingOOFShieldService(num_folds=3, smoothing_weight=4.0, seed=5715)

    def test_test_and_future_label_mutation_invariance(self) -> None:
        """Changing test/future booking labels or timestamps never alters train features."""
        base_records = _make_records()
        r_base = self.svc.encode_bookings(base_records, cutoff_ts="2026-11-20T00:00:00Z")

        mutated = _make_records()
        mutated[-2] = BookingEventRecord("b_val", "team_a", "park_1", "hot_desk", 99, "2026-11-18T10:00:00Z", "valid", 0)
        mutated[-1] = BookingEventRecord("b_fut", "team_b", "park_1", "hot_desk", 99, "2026-11-29T10:00:00Z", "test", 0)
        mutated.append(BookingEventRecord("b_extra_fut", "team_a", "park_1", "hot_desk", 50, "2026-12-01T00:00:00Z", "train", 0))
        r_mut = self.svc.encode_bookings(mutated, cutoff_ts="2026-11-20T00:00:00Z")

        train_base = [s for s in r_base.encoded_samples if s.split == "train"]
        train_mut = [s for s in r_mut.encoded_samples if s.split == "train" and s.booking_id != "b_extra_fut"]
        self.assertEqual(train_base, train_mut)

    def test_out_of_fold_excludes_self_label(self) -> None:
        """Flipping a team's own training label does not change its own OOF feature."""
        recs1 = _make_records()[:6]
        recs2 = _make_records()[:6]
        # Flip b1's label from 1 to 0; because b1 is team_a's sole row in its fold, b1's OOF feature stays identical
        recs2[0] = BookingEventRecord("b1", "team_a", "park_1", "hot_desk", 10, "2026-11-01T09:00:00Z", "train", 0)

        out1 = self.svc.encode_bookings(recs1, cutoff_ts="2026-11-20T00:00:00Z")
        out2 = self.svc.encode_bookings(recs2, cutoff_ts="2026-11-20T00:00:00Z")
        b1_feat_1 = out1.encoded_samples[0]
        b1_feat_2 = out2.encoded_samples[0]
        self.assertEqual(b1_feat_1.team_oof_conv_rate, b1_feat_2.team_oof_conv_rate)
        self.assertEqual(b1_feat_1.park_oof_conv_rate, b1_feat_2.park_oof_conv_rate)

    def test_future_train_row_quarantined_or_rejected(self) -> None:
        """Future train timestamp >= cutoff_ts is flagged and rejected in strict mode."""
        recs = _make_records() + [
            BookingEventRecord("b_leak", "team_a", "park_1", "hot_desk", 15, "2026-11-20T00:00:00Z", "train", 1)
        ]
        res = self.svc.encode_bookings(recs, cutoff_ts="2026-11-20T00:00:00Z", strict_reject_contaminated_fit=False)
        leak_sample = [s for s in res.encoded_samples if s.booking_id == "b_leak"][0]
        self.assertTrue(leak_sample.leakage_blocked)
        self.assertEqual(leak_sample.reason_code, ReasonCode.FUTURE_BOOKING_LEAKAGE)

        with self.assertRaises(LeakageGuardError) as ctx:
            self.svc.encode_bookings(recs, cutoff_ts="2026-11-20T00:00:00Z", strict_reject_contaminated_fit=True)
        self.assertEqual(ctx.exception.reason_code, ReasonCode.FUTURE_BOOKING_LEAKAGE)

    def test_timezone_offset_normalized_against_utc_cutoff(self) -> None:
        """UTC+08:00 timestamp representing a post-cutoff instant is blocked accurately."""
        # 2026-11-20T02:00:00+08:00 == 2026-11-19T18:00:00Z (pre-cutoff)
        # 2026-11-20T09:00:00+08:00 == 2026-11-20T01:00:00Z (post-cutoff)
        recs = [
            BookingEventRecord("b_ok", "team_x", "park_1", "hot_desk", 5, "2026-11-20T02:00:00+08:00", "train", 1),
            BookingEventRecord("b_late", "team_y", "park_1", "hot_desk", 5, "2026-11-20T09:00:00+08:00", "train", 1),
        ]
        res = self.svc.encode_bookings(recs, cutoff_ts="2026-11-20T00:00:00Z")
        by_id = {s.booking_id: s for s in res.encoded_samples}
        self.assertFalse(by_id["b_ok"].leakage_blocked)
        self.assertTrue(by_id["b_late"].leakage_blocked)

    def test_same_team_grouped_into_identical_fold(self) -> None:
        """Multiple bookings by the same team stay in the exact same deterministic fold."""
        recs = [
            BookingEventRecord("b1", "team_alpha", "park_1", "hot_desk", 8, "2026-11-01T00:00:00Z", "train", 1),
            BookingEventRecord("b2", "team_alpha", "park_2", "hot_desk", 10, "2026-11-02T00:00:00Z", "train", 0),
            BookingEventRecord("b3", "team_beta", "park_1", "hot_desk", 6, "2026-11-03T00:00:00Z", "train", 1),
        ]
        res = self.svc.encode_bookings(recs, cutoff_ts="2026-11-20T00:00:00Z")
        self.assertEqual(res.encoded_samples[0].fold_id, res.encoded_samples[1].fold_id)

    def test_audit_leakage_summary_counts(self) -> None:
        """Leakage audit helper reports exact fit_sample_count and blocked_count."""
        audit = self.svc.audit_leakage(_make_records(), cutoff_ts="2026-11-20T00:00:00Z")
        self.assertEqual(audit["fit_sample_count"], 6)
        self.assertEqual(audit["blocked_count"], 2)
