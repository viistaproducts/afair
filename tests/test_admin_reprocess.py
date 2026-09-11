"""Bounded, provider-aware admin recovery tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from afair import admin
from afair.agents.interpretation import (
    write_failed_interpretation,
    write_interpretation,
)
from afair.agents.prompts import EXTRACTOR_SCHEMA_VERSION
from afair.settings import Settings
from afair.substrate import open_db, write_event

if TYPE_CHECKING:
    from pathlib import Path


def _seed_failed_event(db: object, text: str):
    event = write_event(
        db,  # type: ignore[arg-type]
        origin="user",
        kind="remember",
        payload={"content_type": "text", "text": text},
    )
    write_failed_interpretation(
        db,  # type: ignore[arg-type]
        event=event,
        version=EXTRACTOR_SCHEMA_VERSION,
        produced_by="extractor:test",
        error_type="llm_rate_limit",
        error_message="seeded provider failure",
    )
    return event


def _patch_admin_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    db = open_db(tmp_path)
    settings = Settings(_env_file=None, environment="local", vault_dir=tmp_path)
    monkeypatch.setattr(admin, "load_settings", lambda: settings)
    monkeypatch.setattr(admin, "open_db", lambda *_args, **_kwargs: db)
    return db


def test_reprocess_stops_before_attempt_when_provider_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db = _patch_admin_db(monkeypatch, tmp_path)
    _seed_failed_event(db, "provider-denied")
    calls: list[str] = []
    monkeypatch.setattr(admin, "provider_in_cooldown", lambda: True)
    monkeypatch.setattr(admin, "extract_sync", lambda event_id: calls.append(event_id))

    stats = admin.reprocess_failed_extractions(max_events=5)

    assert stats["events_attempted"] == 0
    assert stats["stopped_provider_unavailable"] == 1
    assert stats["events_reprocessed"] == 0
    assert calls == []


def test_reprocess_dry_run_honors_batch_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db = _patch_admin_db(monkeypatch, tmp_path)
    for index in range(3):
        _seed_failed_event(db, f"failed-{index}")

    stats = admin.reprocess_failed_extractions(dry_run=True, max_events=2)

    assert stats["events_attempted"] == 2
    assert stats["events_reprocessed"] == 2
    assert stats["stopped_limit"] == 1
    assert stats["stopped_provider_unavailable"] == 0


def test_failed_only_skips_events_without_prior_interpretation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db = _patch_admin_db(monkeypatch, tmp_path)
    _seed_failed_event(db, "failed")
    write_event(
        db,
        origin="user",
        kind="remember",
        payload={"content_type": "text", "text": "never interpreted"},
    )

    stats = admin.reprocess_failed_extractions(
        dry_run=True, max_events=10, include_missing=False
    )

    assert stats["events_with_no_prior_interp"] == 1
    assert stats["events_attempted"] == 1
    assert stats["events_reprocessed"] == 1


def test_reprocess_verifies_success_written_by_separate_wal_connection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db = _patch_admin_db(monkeypatch, tmp_path)
    failed_event = _seed_failed_event(db, "recover-through-wal-writer")
    # Keep iter_events' SELECT cursor live after the failed event is yielded.
    # Before the regression fix, that cursor pinned the admin connection to a
    # pre-reprocess WAL snapshot while extract_sync committed on another
    # connection, so the receipt falsely reported the successful event as
    # still failing.
    write_event(
        db,
        origin="user",
        kind="remember",
        payload={"content_type": "text", "text": "later cursor row"},
        created_at="2099-01-01T00:00:00+00:00",
    )
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"

    def write_success_from_extractor_connection(event_id: str) -> None:
        assert event_id == failed_event.id
        writer = open_db(tmp_path)
        try:
            assert writer is not db
            assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            write_interpretation(
                writer,
                event=failed_event,
                version=EXTRACTOR_SCHEMA_VERSION,
                produced_by="extractor:test",
                extraction={
                    "best_guess_kind": "fact",
                    "summary": "recovered on separate connection",
                },
            )
        finally:
            writer.close()

    monkeypatch.setattr(admin, "provider_in_cooldown", lambda: False)
    monkeypatch.setattr(admin, "extract_sync", write_success_from_extractor_connection)

    stats = admin.reprocess_failed_extractions(max_events=1, include_missing=False)

    assert stats["events_attempted"] == 1
    assert stats["events_reprocessed"] == 1
    assert stats["events_still_failing"] == 0


def test_reprocess_rejects_non_positive_batch_limit() -> None:
    with pytest.raises(ValueError, match="max_events must be positive"):
        admin.reprocess_failed_extractions(dry_run=True, max_events=0)


def test_reprocess_cli_wires_bounded_failed_only_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    received: dict[str, object] = {}

    def fake_reprocess(**kwargs: object) -> dict[str, int]:
        received.update(kwargs)
        return {"events_attempted": 0}

    monkeypatch.setattr(admin, "reprocess_failed_extractions", fake_reprocess)

    assert admin.main(["reprocess-dry", "--max-events", "5", "--failed-only"]) == 0
    assert received == {"dry_run": True, "max_events": 5, "include_missing": False}
    assert '"events_attempted": 0' in capsys.readouterr().out
