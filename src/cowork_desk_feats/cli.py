"""Command-line interface for cowork_desk_feats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from cowork_desk_feats.core.hub_sqlite import CoworkFeatureError
from cowork_desk_feats.pipeline import CoworkFeaturePipeline, load_json_dataset


def _default_sample_path(filename: str) -> Path:
    candidates = [
        Path("sample_data") / filename,
        Path(__file__).resolve().parents[2] / "sample_data" / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cowork-desk-feats",
        description="Coworking desk feature evolution, OOF leakage shield, and cold-park fallback CLI",
    )
    parser.add_argument("--db-path", default=None, help="Path to SQLite WAL database")
    parser.add_argument("--policy-path", default=None, help="Path to policy JSON config")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run standard cross-generation coworking feature pipeline")
    p_demo.add_argument("--bookings", default=str(_default_sample_path("cowork_bookings_stream.json")))
    p_demo.add_argument("--catalog", default=str(_default_sample_path("campus_amenities_catalog.json")))

    p_deg = sub.add_parser("degraded", help="Run degraded edge-case TRAP verification scenarios")
    p_deg.add_argument("--bookings", default=str(_default_sample_path("cowork_bookings_stream.json")))
    p_deg.add_argument("--catalog", default=str(_default_sample_path("campus_amenities_catalog.json")))
    p_deg.add_argument("--degraded", default=str(_default_sample_path("degraded_cowork_edge_cases.json")))

    p_switch = sub.add_parser(
        "switch-view",
        help="Switch active view generation and emit a reconciled cutover receipt",
    )
    p_switch.add_argument("--family", default="cowork_desk_rank")
    p_switch.add_argument("--target", required=True)
    p_switch.add_argument("--expected-version", type=int, required=True)
    p_switch.add_argument(
        "--receipt",
        default=None,
        help="Optional path to atomically export the cutover receipt JSON",
    )

    p_reconcile = sub.add_parser("audit-reconcile", help="Reconcile downstream caches against active view")
    p_reconcile.add_argument("--family", default="cowork_desk_rank")
    p_reconcile.add_argument("--auto-repair", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = CoworkFeaturePipeline(db_path=args.db_path, policy_path=args.policy_path)

    try:
        if args.command == "demo":
            result = pipeline.run_standard_pipeline(
                bookings_payload=load_json_dataset(args.bookings),
                catalog_payload=load_json_dataset(args.catalog),
                switch_to_v2=True,
            )
        elif args.command == "degraded":
            result = pipeline.run_degraded_scenarios(
                bookings_payload=load_json_dataset(args.bookings),
                catalog_payload=load_json_dataset(args.catalog),
                degraded_payload=load_json_dataset(args.degraded),
            )
        elif args.command == "switch-view":
            result = pipeline.switch_view_and_propagate(
                view_family=args.family,
                target_generation_id=args.target,
                expected_version=args.expected_version,
                receipt_path=args.receipt,
            )
        elif args.command == "audit-reconcile":
            report = pipeline.audit.reconcile_generation(
                view_family=args.family,
                auto_repair_stale=args.auto_repair,
            )
            result = report.to_dict()
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except CoworkFeatureError as exc:
        print(json.dumps({"error": str(exc), "reason_code": exc.reason_code}, ensure_ascii=False, indent=2))
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
