"""Independent unit tests for cowork_vector_assembler."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cowork_desk_feats.core.hub_sqlite import ReasonCode
from cowork_desk_feats.cowork_vector_assembler import (
    CoworkVectorAssemblerService,
    DeskFeatureInputRow,
)
from cowork_desk_feats.cowork_vector_assembler.vector_packer import deterministic_amenity_embedding


def _mixed_eight_rows() -> list[DeskFeatureInputRow]:
    return [
        DeskFeatureInputRow("r1", "p1", (0.77, 0.066, 1.06, 0.62), ("phone_booth",), (1, 1, 1, 1), 0.45, 0.24),
        DeskFeatureInputRow(
            "r2",
            "p2",
            (0.83, 0.078, 1.09, 0.74),
            ("dual_4k_monitor", "phone_booth", "dual_isp_fiber", "private_meeting_pod", "standing_desk", "av_conferencing", "ergonomic_chair"),
            (1, 1, 1, 1),
            0.61,
            0.28,
        ),
        DeskFeatureInputRow("r3", "p3", (0.51, 0.033, 0.91, 0.20), ("wifi_6e", "coffee_bar"), (1, 1, 0, 1), 0.22, 0.16),
        DeskFeatureInputRow("r4", "p4", (0.65, 0.044, 0.97, 0.35), (), (1, 1, 1, 1), 0.33, 0.21),
        DeskFeatureInputRow("r5", "p5", (0.71, 0.054, 1.02, 0.50), ("phone_booth", "whiteboard_wall", "locker_bank"), (1, 0, 1, 1), 0.48, 0.19),
        DeskFeatureInputRow("r6", "p6", (0.90, 0.081, 1.11, 0.80), ("dual_isp_fiber", "private_meeting_pod", "dual_4k_monitor", "coffee_bar"), (1, 1, 1, 1), 0.72, 0.29),
        DeskFeatureInputRow("r7", "p7", (0.40, 0.025, 0.88, 0.15), ("wifi_6e",), (0, 1, 1, 1), 0.18, 0.15),
        DeskFeatureInputRow("r8", "p8", (0.60, 0.050, 1.00, 0.42), ("standing_desk", "ergonomic_chair", "phone_booth", "dual_4k_monitor", "av_conferencing"), (1, 1, 1, 0), 0.39, 0.22),
    ]


class TestCoworkVectorAssembler(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "vectors.sqlite"
        self.svc = CoworkVectorAssemblerService(
            self.db_path,
            max_amenity_seq_len=8,
            embedding_dim=6,
            seed=5715,
            batch_parity_tol=1e-6,
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_batch_1_vs_padded_batch_8_identical_within_tolerance(self) -> None:
        """Singleton batch=1 and mixed-length padded batch=8 match within < 1e-6."""
        rows = _mixed_eight_rows()
        parity = self.svc.check_batch_invariance(rows, generation_id="gen_v2", generation_hash="h_v2")
        self.assertTrue(parity.passed)
        self.assertEqual(parity.batch_size, 8)
        self.assertLess(parity.max_abs_diff, 1e-6)
        self.assertEqual(parity.reason_code, ReasonCode.BATCH_INVARIANCE_VERIFIED)

    def test_padding_mask_zeros_out_padded_slots(self) -> None:
        """Padded amenity positions carry seq_mask=0 and do not alter pooled embeddings."""
        rows = _mixed_eight_rows()
        packet = self.svc.assemble_batch(rows[:2], generation_id="gen_v2", generation_hash="h_v2", use_cache=False)
        self.assertEqual(packet.padded_seq_len, 7)
        short_row = packet.rows[0]
        self.assertEqual(short_row.valid_seq_len, 1)
        self.assertEqual(short_row.seq_mask, (1, 0, 0, 0, 0, 0, 0))
        expected_emb = deterministic_amenity_embedding("phone_booth", embedding_dim=6, seed=5715)
        actual_emb = short_row.dense_vector[-6:]
        for a, b in zip(actual_emb, expected_emb):
            self.assertAlmostEqual(a, b, places=10)

    def test_slot_mask_zero_prevents_masked_numeric_leak(self) -> None:
        """Masked numeric slot (slot_mask=0) is zeroed and excluded from row numeric mean."""
        row = DeskFeatureInputRow(
            "r_mask",
            "p_mask",
            (0.8, 999.0, 0.4),
            ("phone_booth",),
            slot_mask=(1, 0, 1),
            oof_conv_prior=0.5,
            cold_park_ctr=0.2,
        )
        packet = self.svc.assemble_batch([row], generation_id="gen_v2", generation_hash="h_v2", use_cache=False)
        vec = packet.rows[0].dense_vector
        self.assertEqual(vec[1], 0.0)
        # masked_num_mean of (0.8, 0.4) == 0.6
        self.assertAlmostEqual(vec[3], 0.6, places=10)

    def test_empty_amenity_tags_produces_zero_pooled_embedding(self) -> None:
        """Row with zero amenity tags receives zero pooled embedding without division by zero."""
        row = DeskFeatureInputRow("r_empty", "p_empty", (0.5, 0.05), (), (1, 1), 0.3, 0.2)
        packet = self.svc.assemble_batch([row], generation_id="gen_v2", generation_hash="h_v2", use_cache=False)
        self.assertEqual(packet.rows[0].valid_seq_len, 0)
        self.assertEqual(packet.rows[0].dense_vector[-6:], (0.0,) * 6)

    def test_cache_invalidation_on_generation_switch(self) -> None:
        """Cached assembled packet hits on same generation and invalidates on switch."""
        rows = _mixed_eight_rows()[:3]
        p1 = self.svc.assemble_batch(rows, generation_id="gen_v1", generation_hash="h_v1", use_cache=True)
        self.assertFalse(p1.cache_hit)
        p2 = self.svc.assemble_batch(rows, generation_id="gen_v1", generation_hash="h_v1", use_cache=True)
        self.assertTrue(p2.cache_hit)

        inv = self.svc.invalidate_cache(active_generation_hash="h_v2")
        self.assertEqual(inv, 1)
        p3 = self.svc.assemble_batch(rows, generation_id="gen_v2", generation_hash="h_v2", use_cache=True)
        self.assertFalse(p3.cache_hit)

    def test_empty_batch_returns_zero_rows_packet(self) -> None:
        """Empty batch returns batch_size=0 without crashing."""
        packet = self.svc.assemble_batch([], generation_id="gen_v2", generation_hash="h_v2", use_cache=False)
        self.assertEqual(packet.batch_size, 0)
        self.assertEqual(packet.rows, ())
