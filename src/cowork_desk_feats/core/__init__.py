"""Infrastructure primitives for SQLite WAL persistence, atomic JSON, and error codes."""

from cowork_desk_feats.core.hub_sqlite import (
    CODE_VERSION,
    CoworkFeatureError,
    CycleDependencyError,
    LeakageGuardError,
    ReasonCode,
    SchemaBridgeError,
    StaleGenerationError,
    WindowOverlapError,
    canonical_hash,
    connect_wal,
    ensure_schema,
    load_policy,
    resolve_writable_db_path,
    utc_now_iso,
    write_json_atomic,
)

__all__ = [
    "CODE_VERSION",
    "CoworkFeatureError",
    "CycleDependencyError",
    "LeakageGuardError",
    "ReasonCode",
    "SchemaBridgeError",
    "StaleGenerationError",
    "WindowOverlapError",
    "canonical_hash",
    "connect_wal",
    "ensure_schema",
    "load_policy",
    "resolve_writable_db_path",
    "utc_now_iso",
    "write_json_atomic",
]
