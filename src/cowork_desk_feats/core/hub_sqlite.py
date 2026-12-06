"""SQLite WAL persistence, writable temp-dir fallback, atomic JSON, and canonical hashing."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

CODE_VERSION = "0.1.0"


class ReasonCode:
    OK = "OK"
    EFFECTIVE_WINDOW_OVERLAP = "EFFECTIVE_WINDOW_OVERLAP"
    STALE_VERSION_CONFLICT = "STALE_VERSION_CONFLICT"
    SCHEMA_CYCLE_DETECTED = "SCHEMA_CYCLE_DETECTED"
    BRIDGE_SLOT_MISSING = "BRIDGE_SLOT_MISSING"
    ZERO_VARIANCE_COLLAPSED = "ZERO_VARIANCE_COLLAPSED"
    FUTURE_BOOKING_LEAKAGE = "FUTURE_BOOKING_LEAKAGE"
    TEST_SPLIT_CONTAMINATION = "TEST_SPLIT_CONTAMINATION"
    EMPTY_SLICE = "EMPTY_SLICE"
    ALL_NEGATIVE_BUCKET = "ALL_NEGATIVE_BUCKET"
    SINGLE_CLASS_DEGENERATE = "SINGLE_CLASS_DEGENERATE"
    OOD_CAMPUS_REJECTED = "OOD_CAMPUS_REJECTED"
    COLD_PARK_BRIDGED = "COLD_PARK_BRIDGED"
    WARM_PARK_DIRECT = "WARM_PARK_DIRECT"
    STALE_CACHE_INVALIDATED = "STALE_CACHE_INVALIDATED"
    BATCH_INVARIANCE_VERIFIED = "BATCH_INVARIANCE_VERIFIED"
    GENERATION_RECONCILED = "GENERATION_RECONCILED"
    # Multi-family coexistence lifecycle verdicts
    GENERATION_COEXISTING = "GENERATION_COEXISTING"
    CACHE_COEXISTENCE_RETAINED = "CACHE_COEXISTENCE_RETAINED"
    CACHE_DRAINED = "CACHE_DRAINED"
    ACTIVATED_GENERATION_IMMUTABLE = "ACTIVATED_GENERATION_IMMUTABLE"
    LATE_BATCH_REJECTED = "LATE_BATCH_REJECTED"
    IDEMPOTENT_REPLAY = "IDEMPOTENT_REPLAY"


class CoworkFeatureError(RuntimeError):
    """Base structured exception carrying an explicit diagnostic reason code."""

    def __init__(self, message: str, reason_code: str = "INTERNAL_ERROR") -> None:
        super().__init__(message)
        self.reason_code = reason_code


class StaleGenerationError(CoworkFeatureError):
    """Raised when an optimistic version check fails during SQLite WAL commit."""

    def __init__(self, message: str) -> None:
        super().__init__(message, ReasonCode.STALE_VERSION_CONFLICT)


class WindowOverlapError(CoworkFeatureError):
    """Raised when feature-view half-open effective windows overlap."""

    def __init__(self, message: str) -> None:
        super().__init__(message, ReasonCode.EFFECTIVE_WINDOW_OVERLAP)


class SchemaBridgeError(CoworkFeatureError):
    """Raised when cross-generation slot bridging fails contract validation."""

    def __init__(self, message: str) -> None:
        super().__init__(message, ReasonCode.BRIDGE_SLOT_MISSING)


class CycleDependencyError(CoworkFeatureError):
    """Raised when feature-view parent lineage or cache dependency forms a cycle."""

    def __init__(self, message: str) -> None:
        super().__init__(message, ReasonCode.SCHEMA_CYCLE_DETECTED)


class LeakageGuardError(CoworkFeatureError):
    """Raised when strict OOF / temporal leakage checks reject contaminated inputs."""

    def __init__(self, message: str, reason_code: str = ReasonCode.FUTURE_BOOKING_LEAKAGE) -> None:
        super().__init__(message, reason_code)


class ActivatedGenerationImmutableError(CoworkFeatureError):
    """Raised when attempting to rewrite a generation that has already been activated."""

    def __init__(self, message: str) -> None:
        super().__init__(message, ReasonCode.ACTIVATED_GENERATION_IMMUTABLE)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _is_dir_writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix=".cowork_probe_", dir=str(directory))
        os.close(fd)
        os.unlink(probe)
        return True
    except OSError as exc:
        if exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM):
            return False
        return False


def resolve_writable_db_path(requested_path: str | Path | None = None) -> Path:
    """Resolve a writable SQLite path, falling back to temp dir if target is read-only."""
    if requested_path is None:
        env_path = os.environ.get("COWORK_DB_PATH")
        candidate = Path(env_path) if env_path else Path("cowork_feats.sqlite")
    else:
        candidate = Path(requested_path)

    if _is_dir_writable(candidate.parent):
        return candidate

    fallback_dir = Path(tempfile.gettempdir()) / "cowork_desk_feats"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    return fallback_dir / candidate.name


def write_json_atomic(target_path: str | Path, payload: Any) -> Path:
    """Write JSON atomically via temp file + os.replace with read-only fallback."""
    dest = Path(target_path)
    if not _is_dir_writable(dest.parent):
        fallback_dir = Path(tempfile.gettempdir()) / "cowork_desk_feats"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        dest = fallback_dir / dest.name

    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dest


def load_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load policy configuration JSON with safe defaults."""
    defaults: dict[str, Any] = {
        "policy_version": "2026.12.1",
        "code_version": CODE_VERSION,
        "seed": 5715,
        "view_family": "cowork_desk_rank",
        "welford_eps": 1e-8,
        "zero_variance_threshold": 1e-12,
        "oof_num_folds": 5,
        "oof_smoothing_weight": 8.0,
        "psi_eps_floor": 1e-6,
        "psi_warn_threshold": 0.15,
        "psi_alert_threshold": 0.25,
        "cold_start": {
            "min_warm_bookings": 12,
            "temperature": 1.65,
            "ood_z_threshold": 4.25,
            "min_calibrated_confidence": 0.35,
            "top_k_anchors": 3,
        },
        "vector_assembler": {
            "max_amenity_seq_len": 8,
            "batch_parity_tol": 1e-6,
            "embedding_dim": 6,
        },
        "cache_coexistence": {
            "retention_seconds": 0,
            "in_flight_grace_seconds": 0,
            "default_pin_ttl_seconds": 30,
            "max_coexisting_generations": 2,
        },
    }
    candidate = Path(policy_path) if policy_path else Path(
        os.environ.get("COWORK_POLICY_PATH", "configs/cowork_feature_policy.json")
    )
    if candidate.is_file():
        loaded = json.loads(candidate.read_text(encoding="utf-8"))
        for key, val in loaded.items():
            if isinstance(val, dict) and isinstance(defaults.get(key), dict):
                merged = dict(defaults[key])
                merged.update(val)
                defaults[key] = merged
            else:
                defaults[key] = val
    return defaults


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create WAL-mode SQLite schema tables idempotently."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS feature_view_generations (
            view_family TEXT NOT NULL,
            generation_id TEXT NOT NULL,
            schema_version INTEGER NOT NULL,
            effective_from TEXT NOT NULL,
            effective_until TEXT,
            parent_generation_id TEXT,
            generation_hash TEXT NOT NULL,
            spec_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'registered',
            created_at TEXT NOT NULL,
            PRIMARY KEY (view_family, generation_id)
        );

        CREATE TABLE IF NOT EXISTS active_view_pointer (
            view_family TEXT PRIMARY KEY,
            active_generation_id TEXT NOT NULL,
            generation_hash TEXT NOT NULL,
            optimistic_ver INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS stage_cache_entries (
            stage_name TEXT NOT NULL,
            cache_key TEXT NOT NULL,
            generation_id TEXT NOT NULL,
            generation_hash TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'valid',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (stage_name, cache_key)
        );

        CREATE TABLE IF NOT EXISTS stage_cache_coexistence (
            stage_name TEXT NOT NULL,
            cache_key TEXT NOT NULL,
            view_family TEXT,
            generation_id TEXT NOT NULL,
            generation_hash TEXT NOT NULL,
            phase TEXT NOT NULL,
            last_read_at TEXT,
            pinned_until TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (stage_name, cache_key)
        );

        CREATE TABLE IF NOT EXISTS audit_receipts (
            receipt_id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            view_family TEXT NOT NULL,
            generation_id TEXT NOT NULL,
            generation_hash TEXT NOT NULL,
            reason_code TEXT NOT NULL,
            affected_stages_json TEXT NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS view_switch_history (
            view_family TEXT NOT NULL,
            to_version INTEGER NOT NULL,
            from_generation_id TEXT,
            to_generation_id TEXT NOT NULL,
            to_generation_hash TEXT NOT NULL,
            reason_code TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (view_family, to_version)
        );
        """
    )


@contextmanager
def connect_wal(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection configured with WAL journaling and ensured schema."""
    resolved = resolve_writable_db_path(db_path)
    conn = sqlite3.connect(str(resolved), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        ensure_schema(conn)
        yield conn
    finally:
        conn.close()
