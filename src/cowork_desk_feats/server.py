"""Standard-library ThreadingHTTPServer JSON API for cowork_desk_feats."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from cowork_desk_feats.core.cache_coexistence import CoexistencePolicy, pin_cache_entry
from cowork_desk_feats.core.hub_sqlite import (
    CODE_VERSION,
    CoworkFeatureError,
    StaleGenerationError,
    WindowOverlapError,
)
from cowork_desk_feats.desk_feat_audit.cutover_receipt import sweep_coexistence
from cowork_desk_feats.pipeline import CoworkFeaturePipeline

ROUTE_INDEX = [
    {"method": "GET", "path": "/healthz", "module": "core"},
    {"method": "GET", "path": "/routes", "module": "core"},
    {"method": "POST", "path": "/api/v1/cowork/views/register", "module": "hub_schema_vault"},
    {"method": "POST", "path": "/api/v1/cowork/views/switch", "module": "hub_schema_vault"},
    {"method": "GET", "path": "/api/v1/cowork/views/active", "module": "hub_schema_vault"},
    {"method": "POST", "path": "/api/v1/cowork/cache/coexistence/pin", "module": "desk_feat_audit"},
    {"method": "POST", "path": "/api/v1/cowork/cache/coexistence/sweep", "module": "desk_feat_audit"},
    {"method": "POST", "path": "/api/v1/cowork/density/normalize", "module": "desk_density_norm"},
    {"method": "POST", "path": "/api/v1/cowork/bookings/oof-encode", "module": "booking_oof_shield"},
    {"method": "POST", "path": "/api/v1/cowork/amenities/psi-check", "module": "amenity_psi_detector"},
    {"method": "POST", "path": "/api/v1/cowork/parks/cold-fallback", "module": "new_park_fallback"},
    {"method": "POST", "path": "/api/v1/cowork/vectors/assemble", "module": "cowork_vector_assembler"},
    {"method": "POST", "path": "/api/v1/cowork/pipeline/run", "module": "pipeline"},
    {"method": "GET", "path": "/api/v1/cowork/audit/reconcile", "module": "desk_feat_audit"},
]


def dispatch(
    method: str,
    raw_path: str,
    payload: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure HTTP router usable directly in tests without binding a TCP socket."""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)
    body = payload or {}
    verb = method.upper()

    if verb == "GET" and path == "/healthz":
        return 200, {"status": "ok", "service": "cowork_desk_feats", "version": CODE_VERSION}

    if verb == "GET" and path == "/routes":
        return 200, {"routes": ROUTE_INDEX}

    pipeline = CoworkFeaturePipeline(db_path=db_path, policy_path=policy_path)

    try:
        if verb == "POST" and path == "/api/v1/cowork/views/register":
            res = pipeline.schema_vault.register_generation(
                body["generation"],
                strict_window=bool(body.get("strict_window", True)),
            )
            return 200, res

        if verb == "POST" and path == "/api/v1/cowork/views/switch":
            res = pipeline.switch_view_and_propagate(
                view_family=str(body.get("view_family", "cowork_desk_rank")),
                target_generation_id=str(body["target_generation_id"]),
                expected_version=int(body["expected_version"]),
                expected_active_generation_id=body.get("expected_active_generation_id"),
                receipt_path=body.get("receipt_path"),
                coexist_retention_seconds=body.get("coexist_retention_seconds"),
                coexist_in_flight_grace_seconds=body.get("coexist_in_flight_grace_seconds"),
            )
            return 200, res

        if verb == "POST" and path == "/api/v1/cowork/cache/coexistence/pin":
            pinned = pin_cache_entry(
                db_path,
                stage_name=str(body["stage_name"]),
                cache_key=str(body["cache_key"]),
                ttl_seconds=float(body.get("ttl_seconds", 30.0)),
            )
            return 200, {"pinned": pinned}

        if verb == "POST" and path == "/api/v1/cowork/cache/coexistence/sweep":
            family = str(body.get("view_family", "cowork_desk_rank"))
            policy = CoexistencePolicy.from_policy(pipeline.policy)
            plan = sweep_coexistence(db_path, family, policy, now=body.get("now"))
            return 200, {"view_family": family, "coexistence": plan}

        if verb == "GET" and path == "/api/v1/cowork/views/active":
            family = (query.get("view_family") or ["cowork_desk_rank"])[0]
            active = pipeline.schema_vault.get_active_generation(family)
            return 200, {"active_generation": active.to_dict() if active else None}

        if verb == "POST" and path == "/api/v1/cowork/density/normalize":
            family = str(body.get("view_family", "cowork_desk_rank"))
            active = pipeline.schema_vault.get_active_generation(family)
            res = pipeline.density_norm.fit_and_normalize(
                observations=body.get("observations", []),
                generation=active,
                use_cache=bool(body.get("use_cache", True)),
            )
            return 200, res.to_dict()

        if verb == "POST" and path == "/api/v1/cowork/bookings/oof-encode":
            res = pipeline.oof_shield.encode_bookings(
                records=body.get("bookings", []),
                cutoff_ts=str(body["cutoff_ts"]),
                strict_reject_contaminated_fit=bool(body.get("strict", False)),
            )
            return 200, res.to_dict()

        if verb == "POST" and path == "/api/v1/cowork/amenities/psi-check":
            res = pipeline.psi_detector.evaluate_drift_and_slices(
                baseline_buckets=body.get("baseline_buckets", {}),
                current_buckets=body.get("current_buckets", {}),
                slices=body.get("slices"),
                threshold=float(body.get("threshold", 0.5)),
            )
            return 200, res.to_dict()

        if verb == "POST" and path == "/api/v1/cowork/parks/cold-fallback":
            family = str(body.get("view_family", "cowork_desk_rank"))
            active = pipeline.schema_vault.get_active_generation(family)
            index = pipeline.park_fallback.build_index(
                body.get("mature_campuses", []),
                generation=active,
                use_cache=bool(body.get("use_cache", True)),
            )
            decisions = [
                pipeline.park_fallback.resolve_cold_park(c, index).to_dict()
                for c in body.get("cold_campuses", [])
            ]
            return 200, {"index_cache_hit": index.cache_hit, "decisions": decisions}

        if verb == "POST" and path == "/api/v1/cowork/vectors/assemble":
            family = str(body.get("view_family", "cowork_desk_rank"))
            active = pipeline.schema_vault.get_active_generation(family)
            packet = pipeline.vector_assembler.assemble_batch(
                body.get("rows", []),
                generation=active,
                use_cache=bool(body.get("use_cache", True)),
            )
            return 200, packet.to_dict()

        if verb == "POST" and path == "/api/v1/cowork/pipeline/run":
            res = pipeline.run_standard_pipeline(
                bookings_payload=body["bookings_payload"],
                catalog_payload=body["catalog_payload"],
                switch_to_v2=bool(body.get("switch_to_v2", True)),
            )
            return 200, res

        if verb == "GET" and path == "/api/v1/cowork/audit/reconcile":
            family = (query.get("view_family") or ["cowork_desk_rank"])[0]
            auto_repair = ((query.get("auto_repair") or ["false"])[0]).lower() == "true"
            report = pipeline.audit.reconcile_generation(
                view_family=family,
                auto_repair_stale=auto_repair,
            )
            return 200, report.to_dict()

        return 404, {"error": f"Route not found: {verb} {path}", "reason_code": "ROUTE_NOT_FOUND"}
    except (StaleGenerationError, WindowOverlapError) as exc:
        return 409, {"error": str(exc), "reason_code": exc.reason_code}
    except CoworkFeatureError as exc:
        return 422, {"error": str(exc), "reason_code": exc.reason_code}
    except (KeyError, ValueError, TypeError) as exc:
        return 400, {"error": str(exc), "reason_code": "INVALID_REQUEST"}


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for cowork_desk_feats."""

    class CoworkRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            status, body = dispatch("GET", self.path, None, db_path=db_path, policy_path=policy_path)
            self._send_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}", "reason_code": "INVALID_JSON"})
                return
            status, body = dispatch("POST", self.path, payload, db_path=db_path, policy_path=policy_path)
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), CoworkRequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cowork Desk Feats HTTP Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--policy-path", default=None)
    args = parser.parse_args()
    server = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db_path,
        policy_path=args.policy_path,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
