"""Extraction-retry — cold-path worker that re-runs transient extraction failures.

The warm-path Extractor records failures as ``status: failed``
interpretation rows (option (b) — see extractor.py). Before this worker
existed, nothing ever re-attempted them automatically: an
``llm_timeout`` on a large document left the event permanently without
entities/relations/summary and invisible to entity-scoped recall, unless
the operator happened to run ``python -m afair.admin reprocess`` by hand.

This worker closes that silent gap for TRANSIENT failures only:

  - **Transient** (retried): ``llm_timeout``, ``llm_rate_limit`` — the
    provider was slow or throttling; the same call can succeed later.
  - **Deterministic** (never retried): ``pdf_extraction_error``,
    ``image_payload_error``, ``text_large_read_error``,
    ``llm_response_error`` / validation errors, ``llm_auth_error`` —
    re-running the identical input would just fail again (auth errors
    need an operator fix, not a retry loop).

Invariant fit:

  - **I2 append-only.** A retry never mutates the failed row. It re-runs
    the normal extraction path, which appends a NEW interpretation row;
    ``write_interpretation`` disambiguates via the ``#retryN`` producer
    suffix and ``read_latest_interpretation`` (ordered ``produced_at
    DESC``) automatically prefers the newest success. The failure stays
    as audit trail, exactly as I3 intends.
  - **Bounded.** The attempt count is derived honestly from the number
    of failed extractor rows for the event (no mutable counter). Once
    ``MAX_EXTRACTION_RETRIES`` failed attempts exist, the event is never
    selected again. Each cycle retries at most ``MAX_RETRIES_PER_RUN``
    events, so a provider outage can't pin the scheduler or blow the
    LLM budget.

Never-attempted events are intentionally NOT this worker's job: only
``remember``/``observe`` handler writes schedule extraction, and many
agent-written events (consolidations, invalidations, mode switches)
correctly have no extractor interpretation at all. Selecting on "latest
extractor interpretation is a transient failure" scopes the worker to
exactly the events the warm path already chose to extract.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

from ..substrate import watermarks
from .cold_path import ColdPathWorker
from .interpretation import PROVIDER_DEFERRED_ERROR_TYPE, read_latest_interpretation

if TYPE_CHECKING:
    import sqlite3
    from datetime import datetime, tzinfo

    from ..settings import Settings

log = structlog.get_logger(__name__)


TRANSIENT_ERROR_TYPES: frozenset[str] = frozenset(
    {"llm_timeout", "llm_rate_limit", PROVIDER_DEFERRED_ERROR_TYPE}
)
"""Failed-extraction ``error_type`` values worth retrying automatically.

Deliberately conservative: only errors where the input is fine and the
provider hiccupped. ``provider_deferred`` is a non-budget operational marker:
the warm path preflighted a closed provider/resource gate and made no LLM call.
The generic ``llm_error`` bucket is excluded because it mixes transient 5xx
with deterministic request errors (e.g. context length) — those go through
``admin reprocess`` after a fix instead.
"""

MAX_EXTRACTION_RETRIES = 3
"""Maximum total failed extraction attempts per event (initial + retries).

Once an event has this many ``status: failed`` extractor rows, the
worker stops selecting it — the failure is then treated as persistent
and left for the manual ``admin reprocess`` path.
"""

MAX_RETRIES_PER_RUN = 5
"""Per-cycle cap on retried events. Keeps a single run bounded in both
wall time (the extraction LLM call is synchronous here) and LLM spend;
any backlog beyond the cap is picked up on subsequent cycles."""

PROVIDER_HEALTH_ENV = "AFAIR_PROVIDER_HEALTH_URL"
"""Optional health endpoint of the LLM provider/bridge (e.g. the local
abo-bridge). When set and the response carries a non-null ``cooldown_bis``
in the future, the retry cycle SKIPS instead of burning attempts.

Incident 2026-08-10: the bridge hit its daily/usage limit and entered a
45-minute cooldown; this worker kept retrying INTO the cooldown, burned
all MAX_EXTRACTION_RETRIES attempts per event within the outage window,
and 17 events ended up permanently ``retry_exhausted`` even though the
provider recovered an hour later. A retry attempt only counts as evidence
against the EVENT when the provider was actually willing to serve it.

Fail-open by design: endpoint unset, unreachable, or malformed → behave
exactly as before this guard existed."""

PROVIDER_LOCAL_TZ_ENV = "AFAIR_PROVIDER_LOCAL_TZ"
"""IANA zone of the host that WRITES ``cooldown_bis`` (e.g. ``Europe/Vienna``).

Only consulted for the legacy wire format. Until 2026-09 the abo bridge
stored a bare local wall clock (``2026-09-09T05:30:10.952366``). afair runs
containerised with no ``TZ``, i.e. in UTC, and compared that string against
its own wall clock — so a 45-minute pause read as 165 minutes and all seven
``provider_in_cooldown`` call sites stayed parked long after the provider had
recovered (measured 2026-09-09 06:36 CEST: bridge deadline 05:30 local =
03:30 UTC, container clock 04:36 UTC → still "in cooldown").

The bridge now emits an explicit UTC offset, which makes this variable
unnecessary. It stays as the fallback knob for a bare value written by an
older bridge: set it and such values are read in the WRITER's zone. Left
unset, a bare value is read in the READER's own local zone — exactly the
pre-2026-09 behaviour, and correct whenever writer and reader share a host.
An unknown zone name is ignored rather than silently treated as UTC."""

REAPER_GRACE_SECONDS = 3600
"""An extraction with no terminal pipeline stage after this long is
considered orphaned (its extractor thread died mid-flight) and gets
re-enqueued. Well above any legitimate single-extraction duration
(warm-path p99 is seconds-to-minutes), so live work is never stolen."""

MAX_REAPS_PER_RUN = 3
"""Per-cycle cap on reaped (re-driven) orphaned extractions. Orphans are
rare — the cap only guards against a pathological flood re-running the
LLM budget dry."""

_REAPER_LOOKBACK_DAYS = 7
"""Same scan horizon the expectation_checker uses; anything older is
pre-observability history and stays untouched."""


def provider_in_cooldown() -> bool:
    """True iff the configured provider endpoint is temporarily unavailable.

    Subscription cooldowns and a fail-closed host resource gate are equivalent
    from the retry worker's point of view: neither says anything about the
    event, so neither may consume the event's finite retry budget.  The local
    abo bridge reports the latter as ``resource_admission.allowed=false``.
    Fail-open remains deliberate for an unset, unreachable, or malformed
    endpoint so this optional observability hook cannot park the worker.

    Read via a plain 2s urllib call, not the LLM client stack — this must
    never block or throw into the worker loop.
    """
    import json as _json
    import os
    import urllib.request

    url = os.environ.get(PROVIDER_HEALTH_ENV, "").strip()
    if not url:
        return False
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            data = _json.loads(r.read().decode("utf-8", errors="replace"))
        admission = data.get("resource_admission")
        if isinstance(admission, dict) and admission.get("allowed") is False:
            return True
        return _cooldown_active(data.get("cooldown_bis"))
    except Exception:
        return False


def _writer_timezone() -> tzinfo | None:
    """Zone of the host that wrote a legacy bare ``cooldown_bis``, if known."""
    import os

    name = os.environ.get(PROVIDER_LOCAL_TZ_ENV, "").strip()
    if not name:
        return None
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:
        # A typo must not silently become UTC — that is the very bug Z1 fixes.
        log.warning("provider_cooldown.unknown_writer_timezone", name=name)
        return None


def _parse_cooldown_deadline(raw: object) -> datetime | None:
    """Turn a bridge ``cooldown_bis`` value into an aware deadline, or None.

    Accepts both wire formats: an explicit offset (``…+02:00`` / ``…Z``) is
    absolute and read as-is; a bare wall clock is attached to the writer's
    zone (``PROVIDER_LOCAL_TZ_ENV``) or, absent that, to the reader's own
    local zone. Anything unparseable yields None so the caller can fail open.
    """
    from datetime import datetime

    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text[-1] in ("Z", "z"):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is not None:
        return moment
    zone = _writer_timezone()
    # ``replace`` keeps the wall clock and binds it to the writer's rules
    # (DST included); ``astimezone`` on a naive value binds it to the
    # reader's. Both resolve an ambiguous autumn hour via fold=0, i.e. the
    # earlier offset — a pause then ends too early at worst, never too late.
    return moment.replace(tzinfo=zone) if zone is not None else moment.astimezone()


def _cooldown_active(raw: object, *, now: datetime | None = None) -> bool:
    """True iff ``raw`` names a deadline that has not passed yet.

    Clock is injectable so this stays testable without touching the process
    timezone. Fail-open on anything unreadable: this hook is optional
    observability and must never park a worker (a bare string compare used to
    park it on ANY non-numeric junk, since ``"2026…" < "morgen frueh"``).
    """
    from datetime import UTC, datetime

    deadline = _parse_cooldown_deadline(raw)
    if deadline is None:
        return False
    return (now or datetime.now(UTC)) < deadline


_ORPHAN_SQL = """
WITH written AS (
    SELECT event_id, MIN(recorded_at) AS written_at
    FROM pipeline_events
    WHERE stage = :stage_written AND recorded_at >= :lookback_cutoff
    GROUP BY event_id
)
SELECT w.event_id
FROM written w
WHERE NOT EXISTS (
    SELECT 1 FROM pipeline_events t
    WHERE t.event_id = w.event_id
      AND t.stage IN (:stage_completed, :stage_failed)
)
  AND w.written_at <= :grace_cutoff
ORDER BY w.written_at ASC
LIMIT :limit
"""


def select_orphaned_extractions(
    conn: sqlite3.Connection, *, limit: int = MAX_REAPS_PER_RUN
) -> list[str]:
    """Events whose extraction STARTED (or was written) but never reached a
    terminal stage within the grace window — the extractor thread died
    mid-flight, so no ``failed`` interpretation row exists and the normal
    retry selection (which keys on failed rows) can never see them.

    Before this reaper, such events sat in ``stuck_extractions`` forever;
    the expectation_checker COUNTED them (detection-only by design) but
    nothing ever re-drove them — two events from 2026-08-10 hung ~33h until
    an operator reprocessed them by hand. Same open-events CTE as the
    checker, so the two agree on what "stuck" means.
    """
    from datetime import UTC, datetime, timedelta

    from ..substrate import pipeline_events as pe

    now = datetime.now(UTC)
    rows = conn.execute(
        _ORPHAN_SQL,
        {
            "stage_written": pe.STAGE_EVENT_WRITTEN,
            "stage_completed": pe.STAGE_EXTRACTION_COMPLETED,
            "stage_failed": pe.STAGE_EXTRACTION_FAILED,
            "lookback_cutoff": (now - timedelta(days=_REAPER_LOOKBACK_DAYS)).isoformat(),
            "grace_cutoff": (now - timedelta(seconds=REAPER_GRACE_SECONDS)).isoformat(),
            "limit": limit,
        },
    ).fetchall()
    return [row["event_id"] for row in rows]


def select_retry_candidates(
    conn: sqlite3.Connection, *, limit: int = MAX_RETRIES_PER_RUN, wm_id: str | None = None
) -> list[tuple[str, str]]:
    """Events whose LATEST extractor interpretation is a transient failure.

    Returns ``(event_id, event_hash)`` pairs, oldest interpretation first,
    capped at ``limit``. An event is a candidate iff:

      1. its most recent ``extractor:%`` interpretation (same
         ``produced_at DESC, version DESC`` order recall uses) has
         ``status: failed`` with an ``error_type`` in
         :data:`TRANSIENT_ERROR_TYPES`, and
      2. fewer than :data:`MAX_EXTRACTION_RETRIES` failed extractor rows
         exist for it in total (the honest attempt count — each failed
         retry appends another row, so the count can only grow toward
         the cap, never loop).

    Events with no extractor interpretation at all are never selected
    (see module docstring), and a success as the latest row ends the
    retry stream naturally.

    ``wm_id`` (P2a): when set, the ``latest`` window only scans extractor
    interpretations above the worker's watermark id. This is skip-safe: a
    retry ALWAYS appends a new interpretation (a larger id), so a hash still
    failing after a drained cycle re-enters via that new row; a hash whose
    latest interpretation is at/below the cursor was already terminal.
    """
    transient = sorted(TRANSIENT_ERROR_TYPES)
    transient_named = ",".join(f":t{i}" for i in range(len(transient)))
    params: dict[str, Any] = {f"t{i}": v for i, v in enumerate(transient)}
    params["max_retries"] = MAX_EXTRACTION_RETRIES
    params["limit"] = limit
    params["wm_id"] = wm_id
    params["provider_deferred"] = PROVIDER_DEFERRED_ERROR_TYPE
    rows = conn.execute(
        f"""
        WITH latest AS (
            SELECT id, event_id, event_hash, extraction,
                   ROW_NUMBER() OVER (
                       PARTITION BY event_hash
                       ORDER BY produced_at DESC, version DESC, id DESC
                   ) AS rn
            FROM interpretations
            WHERE produced_by LIKE 'extractor:%'
              AND (:wm_id IS NULL OR id > :wm_id)
        )
        SELECT l.event_id, l.event_hash
        FROM latest l
        WHERE l.rn = 1
          AND json_extract(l.extraction, '$.status') = 'failed'
          AND json_extract(l.extraction, '$.error_type') IN ({transient_named})
          AND (
              SELECT COUNT(*) FROM interpretations f
              WHERE f.event_hash = l.event_hash
                AND f.produced_by LIKE 'extractor:%'
                AND json_extract(f.extraction, '$.status') = 'failed'
                AND COALESCE(json_extract(f.extraction, '$.error_type'), '')
                    != :provider_deferred
          ) < :max_retries
        ORDER BY l.id ASC
        LIMIT :limit
        """,
        params,
    ).fetchall()
    return [(row["event_id"], row["event_hash"]) for row in rows]


class ExtractionRetryWorker(ColdPathWorker):
    """Bounded re-extraction of transiently-failed events. Cold path only."""

    name = "extraction_retry"
    interval_seconds = 3600  # hourly; steady-state candidate count is ~0

    def run(self, conn: sqlite3.Connection, settings: Settings) -> dict[str, Any]:
        # Lazy import — extractor pulls in the mcp.context module chain;
        # keeping it out of module import time matches extractor.py's own
        # circular-import discipline.
        from .extractor import extract_sync

        _ = settings  # extraction config comes from the live ServerContext

        # Watermark (P2a): frontier captured BEFORE selection AND before
        # extract_sync appends any new interpretation. Cursor keys on the
        # interpretation id.
        frontier = watermarks.frontier_interpretations(conn)
        wm_id = watermarks.read_watermark_id(conn, watermarks.WORKER_EXTRACTION_RETRY)

        # Cooldown guard: when the provider/bridge itself reports it is
        # limit-throttled, retrying now would only burn the per-event attempt
        # budget against a guaranteed failure (incident 2026-08-10: 17 events
        # retry_exhausted inside one 45-min cooldown). Skip the whole cycle —
        # the watermark stays put, candidates stay candidates.
        if provider_in_cooldown():
            log.info("extraction_retry.provider_cooldown_skip")
            return {
                "candidates": 0,
                "succeeded": 0,
                "still_failing": 0,
                "reaped": 0,
                "skipped_provider_cooldown": True,
            }

        candidates = select_retry_candidates(conn, wm_id=wm_id)
        stats: dict[str, Any] = {
            "candidates": len(candidates),
            "succeeded": 0,
            "still_failing": 0,
            "reaped": 0,
        }
        # Count only the except-path failures separately: those append NO new
        # interpretation row, so the candidate's latest interp stays at/below
        # the frontier and would be SKIPPED if we advanced past it. A normal
        # "still failing" retry appended a fresh (larger-id) failed row and is
        # safely re-selected next cycle, so it does NOT block the advance.
        unwritten_failures = 0
        for event_id, event_hash in candidates:
            log.info("extraction_retry.retrying", event_id=event_id)
            try:
                extract_sync(event_id)
            except Exception as e:
                # extract_sync records LLM failures itself as failed rows;
                # anything reaching here is unexpected (e.g. missing
                # context) and appended NO row. Count it and keep going —
                # the cap still bounds future selection because no row means
                # no growth either.
                log.warning("extraction_retry.error", event_id=event_id, error=str(e))
                stats["still_failing"] += 1
                unwritten_failures += 1
                continue
            # Corner: a re-extraction whose result deduplicates to an existing
            # SUCCESS (write_interpretation is an idempotent no-op on a success)
            # appends no row — but this worker only selects events whose LATEST
            # interp is a FAILURE, so that success would already be the latest
            # (id above the lagged frontier) and the hash would not be a
            # candidate here at all. Effectively unreachable; noted for the
            # frontier-advance reasoning above.
            latest = read_latest_interpretation(conn, event_hash)
            if latest is not None and latest.extraction.get("status") != "failed":
                stats["succeeded"] += 1
                log.info("extraction_retry.recovered", event_id=event_id)
            else:
                stats["still_failing"] += 1

        # Drain-advance (P2a): only when fewer than the cap were selected (no
        # backlog) AND every candidate got a new interpretation row (no
        # except-path leaving one at/below the frontier). Then every extractor
        # interpretation with id <= frontier is terminal → skip-safe.
        if (
            frontier is not None
            and len(candidates) < MAX_RETRIES_PER_RUN
            and unwritten_failures == 0
        ):
            watermarks.write_watermark(
                conn,
                watermarks.WORKER_EXTRACTION_RETRY,
                through_created_at=frontier[0],
                through_id=frontier[1],
            )

        # Reaper: re-drive extractions whose thread died mid-flight (started/
        # written but never terminal). extract_sync is append-only and records
        # its own pipeline stages, so a reap is exactly a fresh extraction run;
        # the watermark logic above is unaffected (orphans have no extractor
        # interpretation row at all, so they were never retry candidates).
        for event_id in select_orphaned_extractions(conn):
            log.warning("extraction_retry.reaping_orphan", event_id=event_id)
            try:
                extract_sync(event_id)
                stats["reaped"] += 1
            except Exception as e:
                log.warning("extraction_retry.reap_failed", event_id=event_id, error=str(e))

        return stats
