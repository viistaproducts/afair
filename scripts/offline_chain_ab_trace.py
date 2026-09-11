#!/usr/bin/env python3
"""Offline A/B trace for the frozen v1 multi-hop benchmark.

The tool never calls MCP and never opens the production vault writable. It
first takes SQLite backup snapshots from read-only source connections, then
runs the bound working-tree chain arm and one hash-allowlisted, image-extracted
baseline through the same current recall pipeline. Output is limited to opaque
IDs, ranks, booleans, enums, and hashes; payloads and query text are never
serialized.

This file is Python-3.9 syntax compatible. Execution still requires afair's
supported Python >=3.12 runtime and is intended for the pinned container.
"""

# ruff: noqa: UP017 -- datetime.UTC does not exist in the required Python 3.9 runtime.

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import sqlite3
import stat
import sys
import tempfile
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from types import ModuleType

EXPECTED_QUESTIONS = 20
TRACE_SCHEMA = "afair.offline-chain-ab.v1"
RETRIEVAL_MODE = "fts_only_offline"
BASELINE_PATH = "afair/mcp/assoc_expand.py"
OPAQUE_ID_RE = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_BASELINES = {
    "f67c23b85f7a96f8dfec727ceff009cad72749538224e3d8bc6267c45af8bdd4": ("rollback-image-74e83")
}
REASON_CODES = {
    "edge_missing",
    "edge_invalidated",
    "edge_world_invalid",
    "tier1_pre_pair_cap",
    "bridge_missing",
    "raw_chain_missing",
    "event_invalidated",
    "temporal_superseded",
    "commitment_fulfilled",
    "clock_expired",
    "final_ranking",
    "retained",
}
_SIDE_EFFECT_BLOCK_DEPTH = 0
BLOCKED_AUDIT_EVENTS = {
    "socket.__new__",
    "socket.connect",
    "socket.getaddrinfo",
    "socket.sendmsg",
    "socket.sendto",
    "subprocess.Popen",
    "os.system",
    "os.posix_spawn",
    "os.posix_spawnp",
    "os.spawn",
    "os.fork",
    "os.forkpty",
}


def _offline_audit_hook(event: str, _args: tuple[Any, ...]) -> None:
    blocked = event in BLOCKED_AUDIT_EVENTS or event.startswith("os.exec")
    if _SIDE_EFFECT_BLOCK_DEPTH > 0 and blocked:
        raise TraceError("network and process side effects are forbidden during offline trace")


sys.addaudithook(_offline_audit_hook)


class TraceError(RuntimeError):
    """Fail-closed diagnostic error with a secret-free message."""


@dataclass(frozen=True)
class RuntimeModules:
    """afair modules loaded only after the offline guard is active."""

    candidate_assoc: Any
    handlers: Any
    context: Any
    settings: Any
    substrate: Any
    encryption: Any
    temporal: Any
    original_promotable_chain_hits: Callable[..., Any]


_RUNTIME: RuntimeModules | None = None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_within(path: Path, directory: Path) -> bool:
    resolved_path = path.resolve(strict=False)
    resolved_directory = directory.resolve(strict=True)
    return resolved_path == resolved_directory or resolved_directory in resolved_path.parents


def _validate_output_path(output: Path | None, source_vault: Path) -> None:
    if output is not None and _is_within(output, source_vault):
        raise TraceError("output path must resolve outside the source vault")


@dataclass(frozen=True)
class OutputTarget:
    """Pinned output directory and a single relative leaf name."""

    path: Path
    parent_path: Path
    name: str
    parent_fd: int
    parent_dev: int
    parent_ino: int


def _verify_output_parent(target: OutputTarget) -> None:
    try:
        descriptor_stat = os.fstat(target.parent_fd)
        path_stat = os.stat(target.parent_path, follow_symlinks=True)
    except OSError as exc:
        raise TraceError("output parent identity changed") from exc
    expected = (target.parent_dev, target.parent_ino)
    if (
        not stat.S_ISDIR(descriptor_stat.st_mode)
        or (descriptor_stat.st_dev, descriptor_stat.st_ino) != expected
        or (path_stat.st_dev, path_stat.st_ino) != expected
    ):
        raise TraceError("output parent identity changed")


@contextmanager
def _open_output_target(output: Path | None, source_vault: Path) -> Iterator[OutputTarget | None]:
    """Validate and pin the output parent so path swaps cannot redirect writes."""
    if output is None:
        yield None
        return
    _validate_output_path(output, source_vault)
    if output.name in {"", ".", ".."} or Path(output.name).name != output.name:
        raise TraceError("output must name one regular file")
    try:
        parent_path = output.parent.resolve(strict=True)
    except OSError as exc:
        raise TraceError("output parent is unavailable") from exc
    if _is_within(parent_path, source_vault):
        raise TraceError("output path must resolve outside the source vault")
    directory_flag = getattr(os, "O_DIRECTORY", 0)
    if not directory_flag:
        raise TraceError("secure output directory handles are unavailable")
    try:
        parent_fd = os.open(parent_path, os.O_RDONLY | directory_flag)
    except OSError as exc:
        raise TraceError("output parent could not be pinned") from exc
    try:
        descriptor_stat = os.fstat(parent_fd)
        target = OutputTarget(
            path=output,
            parent_path=parent_path,
            name=output.name,
            parent_fd=parent_fd,
            parent_dev=descriptor_stat.st_dev,
            parent_ino=descriptor_stat.st_ino,
        )
        _verify_output_parent(target)
        if _is_within(target.parent_path, source_vault):
            raise TraceError("output path must resolve outside the source vault")
        yield target
    finally:
        os.close(parent_fd)


def _verify_candidate_source(repo: Path, expected_sha256: str) -> None:
    actual = _sha256((repo / BASELINE_PATH).resolve(strict=True).read_bytes())
    if actual != expected_sha256:
        raise TraceError("candidate source changed during the trace")


@contextmanager
def _blocked_side_effects() -> Iterator[None]:
    global _SIDE_EFFECT_BLOCK_DEPTH
    _SIDE_EFFECT_BLOCK_DEPTH += 1
    try:
        yield
    finally:
        _SIDE_EFFECT_BLOCK_DEPTH -= 1


def _load_runtime() -> RuntimeModules:
    """Load every afair runtime dependency under the active offline guard."""
    global _RUNTIME
    if _SIDE_EFFECT_BLOCK_DEPTH <= 0:
        raise TraceError("afair runtime may only load inside the offline guard")
    if _RUNTIME is not None:
        return _RUNTIME
    candidate = importlib.import_module("afair.mcp.assoc_expand")
    handler_module = importlib.import_module("afair.mcp.handlers")
    _RUNTIME = RuntimeModules(
        candidate_assoc=candidate,
        handlers=handler_module,
        context=importlib.import_module("afair.mcp.context"),
        settings=importlib.import_module("afair.settings"),
        substrate=importlib.import_module("afair.substrate"),
        encryption=importlib.import_module("afair.substrate.encryption"),
        temporal=importlib.import_module("afair.substrate.temporal"),
        original_promotable_chain_hits=handler_module._promotable_chain_hits,
    )
    return _RUNTIME


def _runtime() -> RuntimeModules:
    if _RUNTIME is None:
        raise TraceError("afair runtime was not loaded by the offline entrypoint")
    return _RUNTIME


def _bind_candidate_source(repo: Path) -> str:
    """Load and reload the exact candidate while the offline guard is active."""
    candidate = _load_runtime().candidate_assoc
    expected_path = (repo / BASELINE_PATH).resolve(strict=True)
    loaded_path_raw = inspect.getsourcefile(candidate)
    if loaded_path_raw is None or Path(loaded_path_raw).resolve(strict=True) != expected_path:
        raise TraceError("candidate module is not loaded from the requested repository")
    before = _sha256(expected_path.read_bytes())
    importlib.reload(candidate)
    loaded_after = inspect.getsourcefile(candidate)
    if loaded_after is None or Path(loaded_after).resolve(strict=True) != expected_path:
        raise TraceError("candidate module reload escaped the requested repository")
    if _sha256(expected_path.read_bytes()) != before:
        raise TraceError("candidate source changed while it was being bound")
    return before


def _connect_database(path: Path, vault_key: bytes | None, readonly: bool) -> Any:
    """Open SQLite/SQLCipher without schema initialization or write pragmas."""
    if vault_key is not None:
        try:
            import sqlcipher3  # type: ignore
        except ImportError as exc:
            raise TraceError("SQLCipher runtime is required for the encrypted snapshot") from exc
        target = f"file:{path}?mode=ro" if readonly else str(path)
        conn = sqlcipher3.connect(target, uri=readonly, check_same_thread=False)
        conn.row_factory = sqlcipher3.Row
        hex_key = _load_runtime().encryption.derive_sqlcipher_key(vault_key)
        conn.execute(f"PRAGMA key = \"x'{hex_key}'\"")
    else:
        target = f"file:{path}?mode=ro" if readonly else str(path)
        conn = sqlite3.connect(target, uri=readonly, check_same_thread=False)
        conn.row_factory = sqlite3.Row
    try:
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
        if readonly:
            conn.execute("PRAGMA query_only = ON")
    except Exception as exc:
        conn.close()
        raise TraceError("database could not be opened read-only") from exc
    return conn


def _backup_connection(source: Any, destination: Any) -> None:
    try:
        source.backup(destination)
        destination.commit()
    except Exception as exc:
        raise TraceError("consistent SQLite backup failed") from exc


def _source_marker(connection: Any) -> tuple[int, int, int]:
    return (
        int(connection.execute("PRAGMA data_version").fetchone()[0]),
        int(connection.execute("PRAGMA page_count").fetchone()[0]),
        int(connection.execute("PRAGMA schema_version").fetchone()[0]),
    )


def _markers_stable(
    before: tuple[tuple[int, int, int], tuple[int, int, int]],
    after: tuple[tuple[int, int, int], tuple[int, int, int]],
) -> bool:
    return before == after


def create_readonly_snapshot(
    source_vault: Path,
    destination_vault: Path,
    vault_key: bytes | None,
    *,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Create a stable pair of DB copies, retrying concurrent source changes."""
    source_vault = source_vault.resolve()
    destination_vault = destination_vault.resolve()
    if source_vault == destination_vault or source_vault in destination_vault.parents:
        raise TraceError("snapshot destination must not be inside the source vault")
    if destination_vault.exists() and any(destination_vault.iterdir()):
        raise TraceError("snapshot destination must be empty")
    destination_vault.mkdir(parents=True, exist_ok=True)

    substrate_source = source_vault / "substrate.db"
    assoc_source = source_vault / "associations.db"
    if not substrate_source.is_file() or not assoc_source.is_file():
        raise TraceError("source vault must contain substrate.db and associations.db")
    if max_attempts < 1 or max_attempts > 5:
        raise TraceError("snapshot retry count is outside the safe bound")

    stable_before: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
    successful_attempt = 0
    for attempt in range(1, max_attempts + 1):
        attempt_dir = destination_vault / f".attempt-{attempt}"
        attempt_dir.mkdir(mode=0o700)
        substrate_in = _connect_database(substrate_source, vault_key, readonly=True)
        assoc_in = _connect_database(assoc_source, None, readonly=True)
        substrate_out = _connect_database(attempt_dir / "substrate.db", vault_key, readonly=False)
        assoc_out = _connect_database(attempt_dir / "associations.db", None, readonly=False)
        before: tuple[tuple[int, int, int], tuple[int, int, int]]
        after: tuple[tuple[int, int, int], tuple[int, int, int]]
        try:
            before = (_source_marker(substrate_in), _source_marker(assoc_in))
            substrate_in.execute("BEGIN")
            assoc_in.execute("BEGIN")
            substrate_in.execute("SELECT count(*) FROM events").fetchone()
            assoc_in.execute("SELECT count(*) FROM sqlite_master").fetchone()
            _backup_connection(substrate_in, substrate_out)
            _backup_connection(assoc_in, assoc_out)
            substrate_in.execute("ROLLBACK")
            assoc_in.execute("ROLLBACK")
            after = (_source_marker(substrate_in), _source_marker(assoc_in))
        finally:
            for conn in (substrate_in, assoc_in, substrate_out, assoc_out):
                with suppress(Exception):
                    conn.close()
        if _markers_stable(before, after):
            os.replace(attempt_dir / "substrate.db", destination_vault / "substrate.db")
            os.replace(attempt_dir / "associations.db", destination_vault / "associations.db")
            attempt_dir.rmdir()
            stable_before = before
            successful_attempt = attempt
            break
        shutil.rmtree(attempt_dir)
    if stable_before is None:
        raise TraceError("source databases changed during every snapshot attempt")

    snapshot_db = destination_vault / "substrate.db"
    snapshot_assoc = destination_vault / "associations.db"
    if not snapshot_db.is_file() or not snapshot_assoc.is_file():
        raise TraceError("snapshot verification failed")
    return {
        "page_count": stable_before[0][1],
        "snapshot_attempts": successful_attempt,
        "source_data_versions": {
            "substrate": stable_before[0][0],
            "associations": stable_before[1][0],
        },
        "substrate_sha256": _sha256(snapshot_db.read_bytes()),
        "associations_sha256": _sha256(snapshot_assoc.read_bytes()),
    }


def load_baseline_module(
    repo: Path,
    source_path: Path,
    expected_sha256: str,
    scratch: Path,
) -> tuple[ModuleType, str, str]:
    """Load only the exact allowlisted rollback-image source."""
    if not SHA256_RE.fullmatch(expected_sha256) or expected_sha256 not in ALLOWED_BASELINES:
        raise TraceError("baseline hash is not allowlisted")
    try:
        source = source_path.resolve(strict=True).read_bytes()
    except OSError as exc:
        raise TraceError("baseline source file is unavailable") from exc
    if not source:
        raise TraceError("baseline source file is empty")
    actual_sha256 = _sha256(source)
    if actual_sha256 != expected_sha256:
        raise TraceError("baseline source does not match its allowlisted hash")
    current = (repo / BASELINE_PATH).read_bytes()
    if source == current:
        raise TraceError("baseline and candidate chain sources are identical")
    baseline_file = scratch / "baseline_assoc_expand.py"
    baseline_file.write_bytes(source)
    module_name = "afair.mcp._offline_baseline_assoc_expand"
    spec = importlib.util.spec_from_file_location(module_name, baseline_file)
    if spec is None or spec.loader is None:
        raise TraceError("baseline module could not be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise TraceError("baseline module import failed") from exc
    return module, actual_sha256, ALLOWED_BASELINES[expected_sha256]


def _file_sha256(path: Path) -> str:
    try:
        return _sha256(path.resolve(strict=True).read_bytes())
    except OSError as exc:
        raise TraceError("frozen benchmark file is unavailable") from exc


def _verify_file_hash(path: Path, expected_sha256: str) -> None:
    if not SHA256_RE.fullmatch(expected_sha256) or _file_sha256(path) != expected_sha256:
        raise TraceError("frozen benchmark changed during the trace")


def load_questions(path: Path, *, expected_sha256: str | None = None) -> list[dict[str, str]]:
    try:
        encoded = path.resolve(strict=True).read_bytes()
        if expected_sha256 is not None and _sha256(encoded) != expected_sha256:
            raise TraceError("frozen benchmark changed before parsing")
        raw = json.loads(encoded.decode("utf-8"))
    except TraceError:
        raise
    except Exception as exc:
        raise TraceError("frozen benchmark JSON is unreadable") from exc
    questions = raw.get("multihop") if isinstance(raw, dict) else None
    if not isinstance(questions, list) or len(questions) != EXPECTED_QUESTIONS:
        raise TraceError("frozen benchmark must contain exactly 20 multihop questions")
    required = ("s", "m", "o", "gold1", "gold2")
    out: list[dict[str, str]] = []
    for item in questions:
        if not isinstance(item, dict) or any(not isinstance(item.get(k), str) for k in required):
            raise TraceError("frozen benchmark question has an invalid contract")
        if not OPAQUE_ID_RE.fullmatch(item["gold1"]) or not OPAQUE_ID_RE.fullmatch(item["gold2"]):
            raise TraceError("frozen benchmark contains a non-opaque gold event ID")
        out.append({key: item[key] for key in required})
    return out


def _rank(ids: Sequence[str], wanted: str) -> int | None:
    try:
        return list(ids).index(wanted) + 1
    except ValueError:
        return None


def _gold_edges(db: Any, q: dict[str, str], leg: int) -> list[Any]:
    left, right, gold = (q["s"], q["m"], q["gold1"]) if leg == 1 else (q["m"], q["o"], q["gold2"])
    return list(
        db.execute(
            """
            SELECT e.id eid, e.source_event_id sid, e.valid_from, e.valid_to,
                   e.discovered_at, e.confidence,
                   CASE WHEN i.edge_id IS NULL THEN NULL ELSE i.invalidated_at END invalidated_at
            FROM entity_edges e
            JOIN entities es ON es.id = e.subject_id
            JOIN entities eo ON eo.id = e.object_id
            LEFT JOIN edge_invalidations i ON i.edge_id = e.id
            WHERE es.canonical_name = ? AND eo.canonical_name = ?
              AND e.source_event_id = ?
            ORDER BY e.id
            """,
            (left, right, gold),
        ).fetchall()
    )


def _bridge_trace(db: Any, vault: Path, q: dict[str, str], module: ModuleType) -> dict[str, Any]:
    endpoints = (q["s"], q["o"])
    hard_sets = [module._hard_neighbors(db, [name], 25) for name in endpoints]
    soft_sets = [module._soft_neighbors(vault, [name], 25) for name in endpoints]
    all_sets = [hard_sets[index] | soft_sets[index] for index in range(2)]
    return {
        "endpoint_1": {"hard": q["m"] in hard_sets[0], "soft": q["m"] in soft_sets[0]},
        "endpoint_2": {"hard": q["m"] in hard_sets[1], "soft": q["m"] in soft_sets[1]},
        "intersection": q["m"] in (all_sets[0] & all_sets[1]),
    }


def _candidate_edge_trace(db: Any, q: dict[str, str], names: list[str], leg: int) -> dict[str, Any]:
    candidate = _runtime().candidate_assoc
    rows = _gold_edges(db, q, leg)
    edge_ids = [row["eid"] for row in rows]
    capped_ids = {row["eid"] for row in candidate._tier1_edge_rows(db, names)}
    visible_ids = (
        candidate._visible_edge_ids(db, rows, datetime.now(timezone.utc)) if rows else set()
    )
    return {
        "edge_ids": edge_ids,
        "before_cap": bool(rows),
        "after_cap": any(edge_id in capped_ids for edge_id in edge_ids),
        "invalidated": any(row["invalidated_at"] is not None for row in rows),
        "world_valid": any(edge_id in visible_ids for edge_id in edge_ids),
    }


def _promotion_reason(db: Any, event_id: str, raw_ids: Sequence[str]) -> str:
    runtime = _runtime()
    if event_id not in raw_ids:
        return "raw_chain_missing"
    event = runtime.substrate.read_event_by_id(db, event_id)
    if event is None:
        return "raw_chain_missing"
    if runtime.handlers._attach_invalidations([event], db):
        return "event_invalidated"
    temporal = runtime.temporal.read_event_temporal_batch(db, [event.content_hash]).get(
        event.content_hash
    )
    if temporal is None:
        return "retained"
    if temporal.temporal_class == "superseded" or temporal.closure_state == "superseded":
        return "temporal_superseded"
    if temporal.temporal_class == "commitment" and temporal.closure_state == "fulfilled":
        return "commitment_fulfilled"
    clock_decays = temporal.temporal_class == "one_off" or (
        temporal.temporal_class == "periodic"
        and runtime.temporal.next_occurrence(temporal, datetime.now(timezone.utc)) is None
    )
    if (
        clock_decays
        and runtime.temporal.temporal_relevance(temporal, datetime.now(timezone.utc)) < 1.0
    ):
        return "clock_expired"
    return "retained"


def _drop_reason(
    edge: dict[str, Any],
    bridge: dict[str, Any],
    raw_rank: int | None,
    promotion: str,
    final_rank: int | None,
) -> str:
    # Final retrieval is authoritative: direct FTS/vector/entity arms may
    # legitimately rescue a gold event even when its chain edge is retired.
    if final_rank is not None:
        return "retained"
    # Once the raw chain contained the event, the only pre-ranking removal
    # stages are event invalidation and temporal promotion eligibility.
    if raw_rank is not None:
        return promotion if promotion != "retained" else "final_ranking"
    # The event never entered the raw arm; classify the earliest observable
    # discovery/filter boundary rather than blaming a later ranking stage.
    if not edge["before_cap"]:
        return "edge_missing"
    if edge["invalidated"]:
        return "edge_invalidated"
    if not edge["world_valid"]:
        return "edge_world_invalid"
    if not edge["after_cap"]:
        return "tier1_pre_pair_cap"
    if not bridge["intersection"]:
        return "bridge_missing"
    return "raw_chain_missing"


@contextmanager
def _recall_context(db: Any, vault: Path) -> Iterator[None]:
    with _blocked_side_effects():
        runtime = _load_runtime()
        settings = runtime.settings.load_settings()
        context = runtime.context.ServerContext(
            db=db,
            vault_dir=vault,
            inline_text_max_bytes=settings.inline_text_max_bytes,
            anthropic_api_key=None,
            openai_api_key=None,
            gemini_api_key=None,
            voyage_api_key=None,
            embedding_model="offline-disabled",
            embedding_dim=settings.embedding_dim,
            semantic_recall_enabled=False,
            cold_path_enabled=False,
        )
        handler_runtime = runtime.handlers
        original_record = handler_runtime.record_edge_serves
        handler_runtime.record_edge_serves = lambda _db, _ids: 0
        runtime.context.set_context(context)
        try:
            yield
        finally:
            handler_runtime.record_edge_serves = original_record
            runtime.context.clear_context()


def _keep_fulfilled_chain_hits(
    chain_hits: list[Any], db: Any, *, now: datetime | None = None
) -> list[Any]:
    """Counterfactual: keep fulfilled commitments only for chain evidence."""
    runtime = _runtime()
    retained = runtime.original_promotable_chain_hits(chain_hits, db, now=now)
    retained_ids = {event.id for event in retained}
    temporal = runtime.temporal.read_event_temporal_batch(
        db, [event.content_hash for event in chain_hits]
    )
    for event in chain_hits:
        record = temporal.get(event.content_hash)
        if (
            event.id not in retained_ids
            and record is not None
            and record.temporal_class == "commitment"
            and record.closure_state == "fulfilled"
        ):
            retained_ids.add(event.id)
    # Preserve the chain arm's original evidence rank. Appending the recovered
    # event would put it behind the four-slot reservation/hoist budget and make
    # the counterfactual silently ineffective.
    return [event for event in chain_hits if event.id in retained_ids]


def _final_ids(
    query: str,
    arm: Callable[..., Any],
    promotion: Callable[..., Any] | None = None,
) -> list[str]:
    handler_runtime = _runtime().handlers
    original_arm = handler_runtime.events_via_chain
    original_promotion = handler_runtime._promotable_chain_hits
    handler_runtime.events_via_chain = arm
    if promotion is not None:
        handler_runtime._promotable_chain_hits = promotion
    try:
        result = handler_runtime.recall(query=query, limit=8)
        return [hit.event_id for hit in result.hits]
    finally:
        handler_runtime.events_via_chain = original_arm
        handler_runtime._promotable_chain_hits = original_promotion


def build_trace(
    db: Any,
    vault: Path,
    questions: Sequence[dict[str, str]],
    baseline: ModuleType,
) -> list[dict[str, Any]]:
    candidate = _runtime().candidate_assoc
    results: list[dict[str, Any]] = []
    with _recall_context(db, vault):
        for index, q in enumerate(questions, 1):
            query = f"{q['s']} {q['o']}"
            names = candidate._query_entity_names(db, query)
            candidate_bridge = _bridge_trace(db, vault, q, candidate)
            baseline_bridge = _bridge_trace(db, vault, q, baseline)
            candidate_raw = candidate.events_via_chain(db, vault, query)
            baseline_raw = baseline.events_via_chain(db, vault, query)
            candidate_raw_ids = [event.id for event in candidate_raw]
            baseline_raw_ids = [event.id for event in baseline_raw]
            candidate_final = _final_ids(query, candidate.events_via_chain)
            baseline_final = _final_ids(query, baseline.events_via_chain)
            counterfactual_final = _final_ids(
                query,
                candidate.events_via_chain,
                promotion=_keep_fulfilled_chain_hits,
            )
            legs: list[dict[str, Any]] = []
            for leg, gold in ((1, q["gold1"]), (2, q["gold2"])):
                edge = _candidate_edge_trace(db, q, names, leg)
                promotion = _promotion_reason(db, gold, candidate_raw_ids)
                raw_rank = _rank(candidate_raw_ids, gold)
                final_rank = _rank(candidate_final, gold)
                reason = _drop_reason(edge, candidate_bridge, raw_rank, promotion, final_rank)
                if reason not in REASON_CODES:
                    raise TraceError("internal trace reason is not allowlisted")
                legs.append(
                    {
                        "leg": leg,
                        "gold_event_id": gold,
                        "candidate": {
                            "edge": edge,
                            "raw_rank": raw_rank,
                            "promotion": promotion,
                            "final_rank": final_rank,
                            "drop_reason": reason,
                        },
                        "baseline": {
                            "raw_rank": _rank(baseline_raw_ids, gold),
                            "final_rank": _rank(baseline_final, gold),
                        },
                        "counterfactual": {
                            "final_rank": _rank(counterfactual_final, gold),
                        },
                    }
                )
            results.append(
                {
                    "question": index,
                    "candidate": {
                        "bridge": candidate_bridge,
                        "raw_ids": candidate_raw_ids,
                        "final_top8_ids": candidate_final,
                    },
                    "baseline": {
                        "bridge": baseline_bridge,
                        "raw_ids": baseline_raw_ids,
                        "final_top8_ids": baseline_final,
                    },
                    "counterfactual": {"final_top8_ids": counterfactual_final},
                    "legs": legs,
                }
            )
    return results


def _metric(rows: Sequence[dict[str, Any]], arm: str) -> dict[str, int]:
    both = 0
    any_hit = 0
    for row in rows:
        ranks = [leg[arm]["final_rank"] for leg in row["legs"]]
        both += all(rank is not None for rank in ranks)
        any_hit += any(rank is not None for rank in ranks)
    return {"both": both, "any": any_hit, "questions": len(rows)}


def _assert_redacted(value: Any, field: str | None = None) -> None:
    """Allow only opaque IDs, hashes, and fixed enums as report strings."""
    forbidden = {"payload", "text", "query", "s", "m", "o", "content"}
    if isinstance(value, dict):
        if forbidden.intersection(value):
            raise TraceError("report contains a forbidden content field")
        for key, child in value.items():
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key):
                raise TraceError("report contains an invalid field name")
            _assert_redacted(child, key)
    elif isinstance(value, list):
        for child in value:
            _assert_redacted(child, field)
    elif isinstance(value, str):
        if field == "schema" and value == TRACE_SCHEMA:
            return
        if field == "retrieval_mode" and value == RETRIEVAL_MODE:
            return
        if field == "baseline_origin" and value in ALLOWED_BASELINES.values():
            return
        if field in {"promotion", "drop_reason"} and value in REASON_CODES:
            return
        if field is not None and field.endswith("sha256") and SHA256_RE.fullmatch(value):
            return
        if (
            field is not None
            and (field.endswith("_id") or field.endswith("_ids"))
            and OPAQUE_ID_RE.fullmatch(value)
        ):
            return
        raise TraceError("report contains a non-opaque string value")


def _assert_report_contract(report: dict[str, Any]) -> None:
    if report.get("schema") != TRACE_SCHEMA:
        raise TraceError("report schema is invalid")
    if report.get("retrieval_mode") != RETRIEVAL_MODE:
        raise TraceError("report retrieval mode is invalid")
    if report.get("comparable_to_v4_normal") is not False:
        raise TraceError("offline report must not claim normal-v4 comparability")
    gold_sha256 = report.get("gold_sha256")
    if not isinstance(gold_sha256, str) or not SHA256_RE.fullmatch(gold_sha256):
        raise TraceError("report benchmark hash is invalid")


def _write_report(target: OutputTarget | None, report: dict[str, Any]) -> None:
    _assert_report_contract(report)
    _assert_redacted(report)
    encoded = (json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    if target is None:
        sys.stdout.buffer.write(encoded)
        return
    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow_flag:
        raise TraceError("secure no-follow output creation is unavailable")
    _verify_output_parent(target)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow_flag
    descriptor: int | None = None
    created = False
    try:
        descriptor = os.open(target.name, flags, 0o600, dir_fd=target.parent_fd)
        created = True
        output_stat = os.fstat(descriptor)
        if not stat.S_ISREG(output_stat.st_mode) or output_stat.st_nlink != 1:
            raise TraceError("output is not a private regular file")
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            descriptor = None
            handle.write(encoded)
            handle.flush()
        _verify_output_parent(target)
    except FileExistsError as exc:
        raise TraceError("output path already exists") from exc
    except OSError as exc:
        raise TraceError("output could not be created safely") from exc
    except Exception:
        if created:
            with suppress(OSError):
                os.unlink(target.name, dir_fd=target.parent_fd)
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline frozen-v1 chain A/B trace")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--vault", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--baseline-sha256", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        with (
            _open_output_target(args.output, args.vault) as output_target,
            _blocked_side_effects(),
        ):
            settings = _load_runtime().settings.load_settings()
            key = (
                settings.vault_key.get_secret_value().encode("utf-8")
                if settings.vault_key
                else None
            )
            candidate_sha = _bind_candidate_source(args.repo)
            gold_sha = _file_sha256(args.gold)
            questions = load_questions(args.gold, expected_sha256=gold_sha)
            with tempfile.TemporaryDirectory(prefix="afair-chain-trace-") as temp_raw:
                temp = Path(temp_raw)
                snapshot_dir = temp / "vault"
                snapshot = create_readonly_snapshot(args.vault, snapshot_dir, key)
                baseline, baseline_sha, baseline_origin = load_baseline_module(
                    args.repo,
                    args.baseline_source,
                    args.baseline_sha256,
                    temp,
                )
                db = _connect_database(snapshot_dir / "substrate.db", key, readonly=True)
                try:
                    rows = build_trace(db, snapshot_dir, questions, baseline)
                finally:
                    db.close()
                _verify_candidate_source(args.repo, candidate_sha)
                _verify_file_hash(args.gold, gold_sha)
                report = {
                    "schema": TRACE_SCHEMA,
                    "retrieval_mode": RETRIEVAL_MODE,
                    "comparable_to_v4_normal": False,
                    "gold_sha256": gold_sha,
                    "snapshot": snapshot,
                    "candidate_source_sha256": candidate_sha,
                    "baseline_source_sha256": baseline_sha,
                    "baseline_origin": baseline_origin,
                    "metrics": {
                        "candidate": _metric(rows, "candidate"),
                        "baseline": _metric(rows, "baseline"),
                        "counterfactual": _metric(rows, "counterfactual"),
                    },
                    "questions": rows,
                }
                _write_report(output_target, report)
        return 0
    except TraceError as exc:
        print(f"offline trace refused: {exc}", file=sys.stderr)
        return 2
    except Exception:
        print("offline trace refused: unexpected diagnostic failure", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
