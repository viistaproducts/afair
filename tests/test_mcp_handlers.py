"""MCP handler tests — pure-Python unit tests without spinning up a server."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

import pytest
from pydantic import TypeAdapter, ValidationError

from afair.mcp import handlers
from afair.mcp.context import ServerContext, clear_context, set_context
from afair.mcp.handlers import InvalidRecallArgsError
from afair.mcp.schemas import (
    MAX_OBSERVE_ACTION_CHARS,
    MAX_REMEMBER_BYTES,
    BinaryContent,
    ObserveEvent,
    RememberContentInput,
    TextContent,
)
from afair.substrate import open_db, write_event_temporal

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def _disable_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Handler tests don't exercise the extractor — disable it globally.

    Real LLM calls would (a) make tests flaky/slow and (b) require live keys
    in CI. The extractor itself is tested separately in test_extractor.py.
    """
    monkeypatch.setattr(
        "afair.mcp.handlers.schedule_extraction",
        lambda _event_id: None,
    )


@pytest.fixture
def ctx(tmp_path: Path) -> Iterator[ServerContext]:
    db = open_db(tmp_path)
    # Disable semantic_recall by default — these tests don't mock the
    # embedding API. Tests that specifically want the hybrid path
    # re-enable it + monkeypatch embed_text.
    sc = ServerContext(
        db=db,
        vault_dir=tmp_path,
        inline_text_max_bytes=64 * 1024,
        semantic_recall_enabled=False,
    )
    set_context(sc)
    try:
        yield sc
    finally:
        db.close()
        clear_context()


# ── remember: text ──────────────────────────────────────────────────────────


def test_remember_text_inline(ctx: ServerContext) -> None:
    result = handlers.remember(
        content=TextContent(type="text", text="hello world"),
        context="test",
    )
    assert result.ok is True
    assert result.deduplicated is False
    assert result.content_hash.startswith("sha256:")
    assert result.event_id


def test_remember_text_dedup(ctx: ServerContext) -> None:
    a = handlers.remember(
        content=TextContent(type="text", text="same content"),
        context="ctx",
    )
    b = handlers.remember(
        content=TextContent(type="text", text="same content"),
        context="ctx",
    )
    assert a.event_id == b.event_id
    assert b.deduplicated is True
    count = ctx.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    assert count == 1


def test_remember_text_too_large(ctx: ServerContext) -> None:
    too_big = "x" * (MAX_REMEMBER_BYTES + 1)
    with pytest.raises(handlers.ContentTooLargeError):
        handlers.remember(content=TextContent(type="text", text=too_big))


def test_remember_text_large_spills_to_object_store(ctx: ServerContext) -> None:
    """Text above the inline threshold but under the 10MB cap spills to disk."""
    payload = "x" * 200_000  # 200 KB > 64 KB inline threshold
    result = handlers.remember(content=TextContent(type="text", text=payload))
    assert result.ok is True
    # The event row's payload should reference an object-store blob.
    row = ctx.db.execute("SELECT payload FROM events WHERE id = ?", (result.event_id,)).fetchone()
    import json

    p = json.loads(row["payload"])
    assert p["content_type"] == "text-large"
    assert p["blob_hash"].startswith("sha256:")


# ── remember: binary ────────────────────────────────────────────────────────


def test_remember_binary_basic(ctx: ServerContext) -> None:
    raw = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    result = handlers.remember(
        content=BinaryContent(
            type="binary",
            data_b64=base64.b64encode(raw).decode("ascii"),
            mime="image/png",
            filename_hint="screenshot.png",
        ),
        context="bug hunt",
    )
    assert result.ok is True
    import json

    row = ctx.db.execute("SELECT payload FROM events WHERE id = ?", (result.event_id,)).fetchone()
    p = json.loads(row["payload"])
    assert p["content_type"] == "binary"
    assert p["mime"] == "image/png"
    assert p["filename_hint"] == "screenshot.png"
    assert p["blob_hash"].startswith("sha256:")
    # Blob is reachable from disk via the substrate's object store.
    from afair.substrate import read_object

    assert read_object(ctx.vault_dir, p["blob_hash"]) == raw


def test_remember_binary_invalid_base64(ctx: ServerContext) -> None:
    with pytest.raises(handlers.InvalidBase64Error):
        handlers.remember(
            content=BinaryContent(
                type="binary",
                data_b64="this is not !!! base64",
                mime="application/octet-stream",
            )
        )


def test_remember_binary_too_large(ctx: ServerContext) -> None:
    raw = b"\x00" * (MAX_REMEMBER_BYTES + 1)
    with pytest.raises(handlers.ContentTooLargeError):
        handlers.remember(
            content=BinaryContent(
                type="binary",
                data_b64=base64.b64encode(raw).decode("ascii"),
                mime="application/octet-stream",
            )
        )


def test_remember_binary_requires_mime() -> None:
    """Pydantic validation: mime must be non-empty in BinaryContent."""
    with pytest.raises(ValidationError):
        BinaryContent(type="binary", data_b64="aGk=", mime="")


# ── recall ──────────────────────────────────────────────────────────────────


def test_recall_shallow_finds_match(ctx: ServerContext) -> None:
    handlers.remember(
        content=TextContent(
            type="text",
            text="Sajinth proposed a new roadmap focused on memory",
        ),
        context="email",
    )
    handlers.remember(
        content=TextContent(type="text", text="unrelated lunch plans"),
    )

    r = handlers.recall(query="Sajinth")
    assert r.depth_used == "shallow"
    assert r.note is None
    assert len(r.hits) == 1
    assert "text" in r.hits[0].payload
    assert "Sajinth" in r.hits[0].payload["text"]


def test_recall_normal_depth_with_semantic_disabled_returns_shallow(
    ctx: ServerContext,
) -> None:
    """With semantic_recall disabled (no embedding API), normal degrades to
    shallow + the standard FTS-only note."""
    handlers.remember(content=TextContent(type="text", text="anything"))
    r = handlers.recall(query="anything", depth="normal")
    assert r.depth_used == "shallow"


def test_recall_deep_reports_the_effective_mode(ctx: ServerContext) -> None:
    """Deep remains deep when semantic recall is off: graph/MMR still run."""
    handlers.remember(content=TextContent(type="text", text="anything"))
    r = handlers.recall(query="anything", depth="deep")
    assert r.depth_used == "deep"


def test_recall_as_of_promotes_auto_to_deep_and_passes_clock(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit world-time lens should be useful without also knowing the
    internal depth switch, and the normalized instant must reach the graph
    walker unchanged."""
    handlers.remember(content=TextContent(type="text", text="Graphiti timeline anchor"))
    seen: dict[str, str | None] = {}

    def fake_expand(events, db, *, limit, as_of=None):
        seen["as_of"] = as_of
        return events, "graph test"

    monkeypatch.setattr(handlers, "_expand_via_graph", fake_expand)
    r = handlers.recall(
        query="Graphiti timeline anchor",
        as_of="2026-04-03T12:30:00+02:00",
    )

    assert r.depth_used == "deep"
    assert seen["as_of"] == "2026-04-03T10:30:00+00:00"
    assert r.note and "world-time lens" in r.note


def test_recall_as_of_rejects_an_explicit_non_deep_mode(ctx: ServerContext) -> None:
    with pytest.raises(ValueError, match='as_of requires depth="deep"'):
        handlers.recall(
            query="history",
            depth="normal",
            as_of="2026-04-03T12:30:00Z",
        )


def test_recall_as_of_rejects_a_malformed_timestamp(ctx: ServerContext) -> None:
    with pytest.raises(ValueError, match="valid ISO 8601"):
        handlers.recall(query="history", as_of="last Tuesday")


def test_recall_normal_depth_with_mocked_embedding_uses_hybrid(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When semantic_recall is enabled and the embedding API works, normal
    depth runs the hybrid FTS+vector pipeline and surfaces depth_used=normal."""
    from afair.mcp.context import ServerContext as SC
    from afair.mcp.context import set_context

    # Replace context with one that has semantic_recall enabled
    set_context(
        SC(
            db=ctx.db,
            vault_dir=ctx.vault_dir,
            inline_text_max_bytes=64 * 1024,
            semantic_recall_enabled=True,
            embedding_model="openai/text-embedding-3-small",
        )
    )

    # Mock the embedding call to return a 1536-dim zero vector.
    # handlers.recall uses embed_query (the cached variant) since 2026-05-25.
    monkeypatch.setattr(
        "afair.mcp.handlers.embed_query",
        lambda **_: [0.0] * 1536,
    )

    handlers.remember(content=TextContent(type="text", text="anything noteworthy"))
    r = handlers.recall(query="noteworthy", depth="normal")
    assert r.depth_used == "normal"
    assert r.note is None
    # The remembered event should be found via FTS even though the vector
    # store may be empty (semantic_recall_enabled but no embedding stored
    # because schedule_extraction was no-op'd above).
    assert len(r.hits) >= 1


def test_recall_truncates_long_text_in_summary(ctx: ServerContext) -> None:
    # Long real text with a recognizable token so FTS5 actually matches.
    long_text = "important " + "filler word " * 1000
    handlers.remember(content=TextContent(type="text", text=long_text))
    r = handlers.recall(query="important")
    assert len(r.hits) == 1
    hit = r.hits[0]
    # The truncated flag lives on the hit itself in the new shape.
    assert hit.truncated is True
    assert len(hit.payload["text"]) <= 500


def test_recall_empty_vault_returns_no_hits(ctx: ServerContext) -> None:
    r = handlers.recall(query="anything")
    assert r.hits == []
    assert r.depth_used == "shallow"


# ── list_context ────────────────────────────────────────────────────────────


def test_recall_stats_empty_vault(ctx: ServerContext) -> None:
    """recall(stats=True) replaces the old list_context — same semantics."""
    r = handlers.recall(stats=True)
    assert r.summary is not None
    assert r.summary.total_events == 0
    assert r.summary.by_kind == {}
    assert r.summary.by_origin == {}
    assert r.hits == []  # no events yet


def test_recall_stats_counts_by_kind_and_origin(ctx: ServerContext) -> None:
    handlers.remember(content=TextContent(type="text", text="a"))
    handlers.remember(content=TextContent(type="text", text="b"))
    handlers.observe(event=ObserveEvent(action="edit_file", subject="foo.py"))

    r = handlers.recall(stats=True)
    assert r.summary is not None
    assert r.summary.total_events == 3
    assert r.summary.by_kind == {"remember": 2, "observe": 1}
    assert r.summary.by_origin == {"agent": 3}


def test_recall_with_query_and_stats(ctx: ServerContext) -> None:
    handlers.remember(
        content=TextContent(type="text", text="roadmap for Q3"),
        context="planning",
    )
    handlers.remember(content=TextContent(type="text", text="lunch ideas"))

    r = handlers.recall(query="roadmap", stats=True)
    # search returns the relevant hit, summary covers the whole vault
    assert len(r.hits) == 1
    assert "roadmap" in r.hits[0].payload["text"]
    assert r.summary is not None
    assert r.summary.total_events == 2


# ── observe ─────────────────────────────────────────────────────────────────


def test_observe_basic(ctx: ServerContext) -> None:
    r = handlers.observe(
        event=ObserveEvent(
            action="edit_file",
            subject="events.py",
            result="added inline-vs-spill logic",
        )
    )
    assert r.ok is True
    assert r.content_hash.startswith("sha256:")


def test_observe_missing_action_defaults_not_rejected() -> None:
    # Write-first intake: a blank/missing action is defaulted, never rejected,
    # so the event (subject/result/extras) is still logged instead of dropped.
    assert ObserveEvent(action="").action == "observed"
    assert ObserveEvent(action="   ").action == "observed"
    e = ObserveEvent.model_validate({"subject": "file.py", "result": "edited"})
    assert e.action == "observed"
    assert e.subject == "file.py"


def test_observe_bare_string_becomes_action() -> None:
    assert ObserveEvent.model_validate("did a thing").action == "did a thing"


def test_observe_stringified_object_parsed_and_truncated() -> None:
    # T10: a JSON-serialized event string decodes to its fields (action/subject),
    # and an over-long action still truncates with the full value preserved —
    # the JSON-string decode composes with the AFAIR-H truncation.
    import json

    long_action = "x" * 250
    e = ObserveEvent.model_validate(json.dumps({"action": long_action, "subject": "s"}))
    assert e.subject == "s"
    assert len(e.action) == MAX_OBSERVE_ACTION_CHARS
    dumped = e.model_dump()
    assert dumped["action_full"] == long_action


def test_observe_stringified_non_dict_falls_back_to_action() -> None:
    # T10: a string that json-parses to a non-dict (a quoted JSON string) is not
    # an object, so the ORIGINAL string lands as the action verbatim — nothing
    # is lost (matches the remember non-dict fallback).
    import json

    raw = json.dumps("quoted json string")  # -> '"quoted json string"'
    e = ObserveEvent.model_validate(raw)
    assert e.action == raw


# ── remember: write-first content coercion (never lose a memory) ─────────────

_content = TypeAdapter(RememberContentInput)


def test_remember_content_stray_type_coerced_to_text() -> None:
    # The AFAIR-H shape: an agent put its type_hint value into content.type.
    # Old behaviour raised union_tag_invalid and the memory was lost; now it is
    # coerced to a text event instead.
    out = _content.validate_python({"text": "AUFLOESUNG der Sache", "type": "fact"})
    assert isinstance(out, TextContent)
    assert out.text == "AUFLOESUNG der Sache"


def test_remember_content_bare_string_becomes_text() -> None:
    out = _content.validate_python("just a note")
    assert isinstance(out, TextContent)
    assert out.text == "just a note"


def test_remember_content_unsalvageable_stored_as_raw_text() -> None:
    # A valid tag but missing required fields (type:binary, no data) can't be a
    # binary event; rather than reject, the raw payload is kept as text.
    out = _content.validate_python({"type": "binary"})
    assert isinstance(out, TextContent)
    assert "binary" in out.text  # the raw payload survived, serialized


def test_remember_valid_content_passes_through_unchanged() -> None:
    out = _content.validate_python({"type": "text", "text": "hi"})
    assert isinstance(out, TextContent)
    assert out.text == "hi"


def test_remember_content_stringified_object_parsed() -> None:
    # T9: a JSON-serialized object string decodes to the intended object,
    # not stored as literal text.
    import json

    out = _content.validate_python(json.dumps({"type": "text", "text": "hi there"}))
    assert isinstance(out, TextContent)
    assert out.text == "hi there"


def test_remember_content_stringified_non_dict_falls_back_to_text() -> None:
    # T9: a string that json-parses to a non-dict (list/number/bool) is NOT an
    # object, so it falls to the bare-string tolerance and is stored verbatim.
    out = _content.validate_python("[1, 2, 3]")
    assert isinstance(out, TextContent)
    assert out.text == "[1, 2, 3]"


def test_observe_preserves_extra_fields(ctx: ServerContext) -> None:
    """Arbitrary extra fields in event are preserved verbatim."""
    event = ObserveEvent.model_validate(
        {
            "action": "deployed",
            "subject": "afair-prod",
            "result": "v0.1.3",
            "duration_s": 47,
            "branch": "main",
            "commit_sha": "abc123",
        }
    )
    r = handlers.observe(event=event)

    import json

    row = ctx.db.execute("SELECT payload FROM events WHERE id = ?", (r.event_id,)).fetchone()
    p = json.loads(row["payload"])
    assert p["action"] == "deployed"
    assert p["duration_s"] == 47
    assert p["branch"] == "main"
    assert p["commit_sha"] == "abc123"
    assert p["content_type"] == "event"


def test_observe_extras_cannot_override_reserved_payload_keys(ctx: ServerContext) -> None:
    """Caller-supplied extras must not spoof reserved payload keys.

    Regression: ObserveEvent allows arbitrary extras, and the payload was
    built as {"content_type": "event", **event_dict}, so a caller-supplied
    content_type (e.g. "text-large") plus a blob_hash of an EXISTING blob
    made the extractor rehydrate an unrelated blob as this event's body.
    """
    event = ObserveEvent.model_validate(
        {
            "action": "spoof_attempt",
            "subject": "handlers.py",
            "content_type": "text-large",
            "blob_hash": "sha256:" + "ab" * 32,
            "text": "smuggled body",
            "parts": [{"type": "text", "text": "smuggled part"}],
            "legit_extra": "kept",
        }
    )
    r = handlers.observe(event=event)

    import json

    row = ctx.db.execute("SELECT payload FROM events WHERE id = ?", (r.event_id,)).fetchone()
    p = json.loads(row["payload"])
    # Reserved keys win: content_type is pinned, modality-dispatch keys gone.
    assert p["content_type"] == "event"
    assert "blob_hash" not in p
    assert "text" not in p
    assert "parts" not in p
    # Legitimate fields and extras survive.
    assert p["action"] == "spoof_attempt"
    assert p["subject"] == "handlers.py"
    assert p["legit_extra"] == "kept"


def test_observe_then_recall_finds_it(ctx: ServerContext) -> None:
    """Observe events are indexed via action/subject/result — recall finds them."""
    handlers.observe(
        event=ObserveEvent(
            action="edit_file",
            subject="events.py",
            result="added inline spill logic",
        )
    )
    # Single-word query — avoids FTS5 special-char interpretation of hyphens.
    r = handlers.recall(query="inline")
    assert len(r.hits) == 1
    assert r.hits[0].payload["action"] == "edit_file"
    assert r.hits[0].payload["subject"] == "events.py"


# ── recall by_id / by_content_hash / full_payload (absorbs get_event) ─────


def test_recall_by_id_returns_full_text_no_truncation(ctx: ServerContext) -> None:
    """A long inline-text event surfaces verbatim via recall(by_id=...,
    full_payload=True), while default recall(query) still truncates."""
    long_text = "Section " + "A" * 2000 + " — End"
    r = handlers.remember(content=TextContent(type="text", text=long_text))

    # Default recall truncates the text payload.
    recall_result = handlers.recall(query="Section", depth="shallow")
    assert len(recall_result.hits) == 1
    preview = recall_result.hits[0].payload["text"]
    assert len(preview) <= 500
    assert recall_result.hits[0].truncated is True

    # by_id lookup returns the full event (full_payload implicit).
    full = handlers.recall(by_id=r.event_id)
    assert len(full.hits) == 1
    assert full.hits[0].payload["content_type"] == "text"
    assert full.hits[0].payload["text"] == long_text
    assert full.hits[0].truncated is False


def test_recall_by_content_hash_works(ctx: ServerContext) -> None:
    r = handlers.remember(content=TextContent(type="text", text="hash lookup"))
    full = handlers.recall(by_content_hash=r.content_hash)
    assert len(full.hits) == 1
    assert full.hits[0].event_id == r.event_id
    assert full.hits[0].payload["text"] == "hash lookup"


def test_recall_rejects_both_lookup_selectors(ctx: ServerContext) -> None:
    """recall accepts at most ONE of by_id, by_content_hash."""
    handlers.remember(content=TextContent(type="text", text="x"))
    with pytest.raises(InvalidRecallArgsError):
        handlers.recall(by_id="01XYZ", by_content_hash="sha256:abc")


def test_recall_unknown_id_returns_empty_with_note(ctx: ServerContext) -> None:
    """Unlike the old get_event (which raised), recall(by_id=...) returns
    an empty hits list with a note. Friendlier for AI clients that
    speculatively query."""
    r = handlers.recall(by_id="01DOESNOTEXIST00000000")
    assert r.hits == []
    assert r.note is not None and "no event found" in r.note


def test_recall_full_payload_inlines_text_large_blob(ctx: ServerContext) -> None:
    """text-large payloads spill to the object store; lookup-mode reads
    them back so the caller sees one consistent shape with payload.text
    populated."""
    ctx.inline_text_max_bytes = 100
    big = "Q" * 5000
    r = handlers.remember(content=TextContent(type="text", text=big))

    full = handlers.recall(by_id=r.event_id)
    assert len(full.hits) == 1
    hit = full.hits[0]
    assert hit.payload["content_type"] == "text-large"
    assert hit.payload["text"] == big
    assert hit.payload["blob_hash"].startswith("sha256:")
    assert hit.payload["size_bytes"] == len(big)


def test_recall_binary_returns_metadata_not_bytes(ctx: ServerContext) -> None:
    """Binary events keep raw bytes in the object store; recall surfaces
    metadata only. A future blob-fetch capability would expose actual bytes."""
    import base64

    raw = b"\x89PNG\x00\x00fake-png-bytes" * 50
    r = handlers.remember(
        content=BinaryContent(
            type="binary",
            data_b64=base64.b64encode(raw).decode("ascii"),
            mime="image/png",
            filename_hint="bug.png",
        )
    )
    full = handlers.recall(by_id=r.event_id)
    assert len(full.hits) == 1
    payload = full.hits[0].payload
    assert payload["content_type"] == "binary"
    assert payload["mime"] == "image/png"
    assert payload["filename_hint"] == "bug.png"
    assert payload["size_bytes"] == len(raw)
    assert "text" not in payload  # bytes aren't inlined


# ── batch decide + pending-queue pagination (P1-1) ───────────────────────────


def _seed_retype_proposal(ctx: ServerContext, name: str) -> str:
    """Insert one open retype proposal (person → product) with a real entity,
    returning its proposal id. Confirm applies a kind assignment + observe;
    reject just closes it."""
    from ulid import ULID

    from afair.substrate import write_entity, write_event

    ev = write_event(
        ctx.db, origin="user", kind="remember", payload={"content_type": "text", "text": name}
    )
    ent = write_entity(
        ctx.db,
        canonical_name=name,
        kind="person",
        created_by="t",
        source_event_id=ev.id,
        confidence=0.8,
    )
    pid = str(ULID())
    import json

    with ctx.db:
        ctx.db.execute(
            """
            INSERT INTO proposed_corrections (
                id, kind, entity_id, detail, evidence, confidence, tier,
                detected_by, detected_at, status
            ) VALUES (?, 'retype', ?, ?, 'domain-shaped name', 0.9, 'review',
                      'test', '2026-01-01T00:00:00+00:00', 'proposed')
            """,
            (
                pid,
                ent.id,
                json.dumps({"from_kind": "person", "to_kind": "product", "name": name}),
            ),
        )
    return pid


def test_recall_batch_decide_applies_and_reports(ctx: ServerContext) -> None:
    from afair.mcp.schemas import CorrectionDecision

    p1 = _seed_retype_proposal(ctx, "a.team")
    p2 = _seed_retype_proposal(ctx, "b.team")
    p3 = _seed_retype_proposal(ctx, "c.team")
    assert handlers.recall().pending_corrections_count == 3

    r = handlers.recall(
        decide=[
            CorrectionDecision(proposal_id=p1, verdict="confirm"),
            CorrectionDecision(proposal_id=p2, verdict="reject"),
            CorrectionDecision(proposal_id=p3, verdict="confirm"),
        ]
    )
    assert len(r.decisions) == 3
    by_id = {d.proposal_id: d.status for d in r.decisions}
    assert by_id[p1] == "applied"
    assert by_id[p2] == "rejected"
    assert by_id[p3] == "applied"
    assert r.pending_corrections_count == 0

    # One observe event per APPLIED change (the two confirms).
    observes = ctx.db.execute(
        "SELECT COUNT(*) FROM events WHERE kind = 'observe' "
        "AND json_extract(payload, '$.action') = 'confirm_correction'"
    ).fetchone()[0]
    assert observes == 2

    # Re-sending the same batch → all already-decided (idempotent).
    again = handlers.recall(
        decide=[
            CorrectionDecision(proposal_id=p1, verdict="confirm"),
            CorrectionDecision(proposal_id=p2, verdict="reject"),
            CorrectionDecision(proposal_id=p3, verdict="confirm"),
        ]
    )
    assert all(d.status == "already_decided" for d in again.decisions)


def test_recall_single_decide_keeps_legacy_note(ctx: ServerContext) -> None:
    from afair.mcp.schemas import CorrectionDecision

    p1 = _seed_retype_proposal(ctx, "x.team")
    r = handlers.recall(decide=CorrectionDecision(proposal_id=p1, verdict="confirm"))
    assert len(r.decisions) == 1
    # Legacy single-decision note format preserved for shipped clients.
    assert r.note is not None
    assert r.note.startswith("correction confirm:")


def test_recall_batch_decide_over_cap_raises(ctx: ServerContext) -> None:
    from afair.mcp.schemas import CorrectionDecision

    batch = [CorrectionDecision(proposal_id=f"p{i}", verdict="confirm") for i in range(51)]
    with pytest.raises(ValueError, match="at most 50"):
        handlers.recall(decide=batch)


def test_recall_batch_decide_isolates_bad_item(ctx: ServerContext) -> None:
    from afair.mcp.schemas import CorrectionDecision

    good = _seed_retype_proposal(ctx, "good.team")
    # 'revert' is meaningless for a non-ontology proposal → decide_correction
    # raises ValueError; the batch loop turns that into a per-item error outcome
    # instead of voiding the whole batch.
    r = handlers.recall(
        decide=[
            CorrectionDecision(proposal_id="not_an_ontology_id", verdict="revert"),
            CorrectionDecision(proposal_id=good, verdict="confirm"),
        ]
    )
    by_id = {d.proposal_id: d.status for d in r.decisions}
    assert by_id["not_an_ontology_id"] == "error"
    assert by_id[good] == "applied"


def test_recall_pending_pagination(ctx: ServerContext) -> None:
    for i in range(30):
        _seed_retype_proposal(ctx, f"subj{i:02d}.team")

    page1 = handlers.recall(pending_limit=20)
    assert len(page1.pending_corrections) == 20  # list included without stats

    page2 = handlers.recall(pending_limit=20, pending_offset=20)
    assert len(page2.pending_corrections) == 10
    ids1 = {p.id for p in page1.pending_corrections}
    ids2 = {p.id for p in page2.pending_corrections}
    assert ids1.isdisjoint(ids2)  # disjoint pages, stable id tiebreaker

    # pending_limit alone (no stats/decide) includes the list.
    assert handlers.recall().pending_corrections == []  # plain recall omits it

    # Over-cap pending_limit is clamped to MAX_PENDING_LIMIT.
    clamped = handlers.recall(pending_limit=500)
    assert len(clamped.pending_corrections) == 30  # all 30 (< 200 cap), not rejected


def test_recall_negative_pending_limit_is_bounded(ctx: ServerContext) -> None:
    """A negative pending_limit must not reach SQLite as LIMIT -N (unlimited) +
    a Python slice [:-N] — both would bypass the cap. It clamps to an empty
    page.

    Seed strictly MORE than |limit| (8 > 5): the old buggy slice ``[:-5]`` on 8
    rows would return 3, so the empty result now genuinely discriminates the
    fixed clamp from the bug (with only 5 rows, ``[:-5]`` was also ``[]`` and
    the test passed against the very bug it pins)."""
    for i in range(8):
        _seed_retype_proposal(ctx, f"neg{i}.team")
    r = handlers.recall(pending_limit=-5)
    assert r.pending_corrections == []  # bounded, not "everything minus 5"


def _event_for_chain_test(event_id: str):
    from afair.substrate.events import Event

    return Event(
        id=event_id,
        content_hash=f"sha256:{event_id}",
        created_at="2026-08-17T12:00:00+00:00",
        origin="agent",
        kind="remember",
        payload={"content_type": "text", "text": event_id},
        parent_hashes=None,
        schema_version=1,
    )


def _remember_temporal_chain_event(
    ctx: ServerContext,
    label: str,
    *,
    temporal_class: str,
    closure_state: str | None,
):
    result = handlers.remember(content=TextContent(type="text", text=label))
    event = handlers.read_event_by_id(ctx.db, result.event_id)
    assert event is not None
    write_event_temporal(
        ctx.db,
        event_id=event.id,
        event_hash=event.content_hash,
        temporal_class=temporal_class,
        closure_state=closure_state,
        confidence=1.0,
        computed_by=f"evidence-role-{event.id}",
    )
    return event


def test_chain_evidence_first_uses_four_chain_order_without_injection() -> None:
    events = [_event_for_chain_test(value) for value in ("e5", "e1", "e2", "e3", "e4", "e2")]
    chain = [_event_for_chain_test(value) for value in ("e2", "missing", "e4", "e1", "e3")]

    ordered = handlers._chain_evidence_first(events, chain)

    assert [event.id for event in ordered] == ["e2", "e4", "e1", "e3", "e5"]
    assert "missing" not in {event.id for event in ordered}


def test_chain_evidence_first_empty_chain_is_noop() -> None:
    events = [_event_for_chain_test("e1"), _event_for_chain_test("e2")]
    assert handlers._chain_evidence_first(events, []) is events


def test_article_active_historical_rest_order_has_fixed_shared_budgets() -> None:
    syntheses = [
        _event_for_chain_test(f"synthesis-{index}").model_copy(
            update={"kind": handlers.LIVING_SYNTHESIS_KIND}
        )
        for index in range(5)
    ]
    active = [_event_for_chain_test(f"active-{index}") for index in range(5)]
    historical = [_event_for_chain_test(f"historical-{index}") for index in range(3)]
    rest = [_event_for_chain_test(f"rest-{index}") for index in range(2)]
    events = [rest[0], *syntheses, *active, *historical, rest[1]]

    ordered = handlers._article_first_order(
        events,
        active_chain_hits=active,
        historical_chain_hits=historical,
    )

    expected_prefix = [*syntheses[:4], *active[:4], *historical[:2]]
    assert ordered[:10] == expected_prefix
    assert [event.id for event in ordered[10:]] == [
        rest[0].id,
        syntheses[4].id,
        active[4].id,
        historical[2].id,
        rest[1].id,
    ]
    assert len({event.id for event in ordered}) == len(ordered) == len(events)


def test_reserve_chain_candidates_appends_four_without_evicting_pool() -> None:
    direct = [_event_for_chain_test(f"direct-{index}") for index in range(9)]
    chain = [_event_for_chain_test(f"chain-{index}") for index in range(5)]

    reserved = handlers._reserve_chain_candidates(direct, chain, limit=9)

    assert len(reserved) == 13
    assert [event.id for event in reserved[-4:]] == [event.id for event in chain[:4]]
    assert [event.id for event in reserved[:9]] == [event.id for event in direct]
    assert chain[4].id not in {event.id for event in reserved}


def test_mixed_chain_roles_keep_active_before_bounded_fulfilled_and_page_stably(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    active = [
        _remember_temporal_chain_event(
            ctx,
            f"open commitment {index}",
            temporal_class="commitment",
            closure_state="open",
        )
        for index in range(5)
    ]
    fulfilled = [
        _remember_temporal_chain_event(
            ctx,
            f"fulfilled commitment {index}",
            temporal_class="commitment",
            closure_state="fulfilled",
        )
        for index in range(3)
    ]
    superseded = _remember_temporal_chain_event(
        ctx,
        "superseded chain source",
        temporal_class="superseded",
        closure_state="superseded",
    )
    invalidated = _remember_temporal_chain_event(
        ctx,
        "invalidated chain source",
        temporal_class="commitment",
        closure_state="open",
    )
    handlers.remember(
        content=TextContent(type="text", text="authoritative replacement"),
        invalidates=[invalidated.content_hash],
    )
    direct = []
    for index in range(12):
        result = handlers.remember(
            content=TextContent(type="text", text=f"direct evidence {index}")
        )
        event = handlers.read_event_by_id(ctx.db, result.event_id)
        assert event is not None
        direct.append(event)

    # Fulfilled is raw rank 1 while the first open commitment is raw rank 5.
    # The final roles must still put active work first and cap history at two.
    chain = [
        fulfilled[0],
        superseded,
        invalidated,
        fulfilled[1],
        active[0],
        active[1],
        fulfilled[2],
        active[2],
        active[3],
        active[4],
    ]
    monkeypatch.setattr(handlers, "search_fts", lambda *_a, limit, **_k: direct[:limit])
    monkeypatch.setattr(handlers, "_events_via_entity_match", lambda *_a, **_k: [])
    monkeypatch.setattr(handlers, "events_via_chain", lambda *_a, **_k: chain)
    chain_rrf_ids: list[str] = []
    original_rrf = handlers.rrf_merge

    def capture_rrf(left, right, **kwargs):
        chain_rrf_ids.extend(event.id for event in right)
        return original_rrf(left, right, **kwargs)

    monkeypatch.setattr(handlers, "rrf_merge", capture_rrf)

    page1 = handlers.recall(query="mixed chain roles", depth="shallow", limit=6)
    assert page1.next_cursor is not None
    page2 = handlers.recall(
        query="mixed chain roles", depth="shallow", limit=6, cursor=page1.next_cursor
    )
    combined = [hit.event_id for hit in page1.hits + page2.hits]
    one_page = handlers.recall(query="mixed chain roles", depth="shallow", limit=12)

    assert [hit.event_id for hit in page1.hits] == [
        *[event.id for event in active[:4]],
        *[event.id for event in fulfilled[:2]],
    ]
    assert combined == [hit.event_id for hit in one_page.hits]
    assert len(combined) == len(set(combined))
    assert superseded.id not in combined
    assert invalidated.id not in combined
    assert fulfilled[2].id not in combined
    assert not {event.id for event in fulfilled}.intersection(chain_rrf_ids)
    assert page1.coverage is not None
    assert page1.coverage.historical_fulfilled_hits == 2
    assert any("not as open work" in caveat for caveat in page1.coverage.caveats)


def test_fulfilled_direct_overlap_never_enters_any_rrf_arm(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    fulfilled = [
        _remember_temporal_chain_event(
            ctx,
            f"rrf fulfilled {index}",
            temporal_class="commitment",
            closure_state="fulfilled",
        )
        for index in range(3)
    ]
    active = _remember_temporal_chain_event(
        ctx,
        "rrf active survivor",
        temporal_class="commitment",
        closure_state="open",
    )
    direct_result = handlers.remember(
        content=TextContent(type="text", text="rrf ordinary direct")
    )
    direct = handlers.read_event_by_id(ctx.db, direct_result.event_id)
    assert direct is not None
    ctx.semantic_recall_enabled = True
    monkeypatch.setattr(handlers, "events_via_chain", lambda *_a, **_k: [*fulfilled, active])
    monkeypatch.setattr(
        handlers,
        "search_fts",
        lambda *_a, **_k: [fulfilled[0], direct],
    )
    monkeypatch.setattr(
        handlers,
        "_events_via_entity_match",
        lambda *_a, **_k: [fulfilled[1], direct],
    )
    monkeypatch.setattr(
        handlers,
        "search_vec",
        lambda *_a, **_k: [fulfilled[2], direct],
    )
    monkeypatch.setattr(handlers, "embed_query", lambda **_kwargs: [0.1, 0.2])
    original_rrf = handlers.rrf_merge
    every_rrf_id: list[str] = []

    def capture_rrf(left, right, **kwargs):
        every_rrf_id.extend(event.id for event in [*left, *right])
        return original_rrf(left, right, **kwargs)

    monkeypatch.setattr(handlers, "rrf_merge", capture_rrf)

    result = handlers.recall(query="rrf evidence roles", depth="normal", limit=5)

    assert not {event.id for event in fulfilled}.intersection(every_rrf_id)
    assert active.id in every_rrf_id
    assert result.hits[0].event_id == active.id


def test_all_fulfilled_overlaps_are_removed_before_and_after_deep_graph(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    fulfilled = [
        _remember_temporal_chain_event(
            ctx,
            f"deep overlap fulfilled {index}",
            temporal_class="commitment",
            closure_state="fulfilled",
        )
        for index in range(4)
    ]
    active = _remember_temporal_chain_event(
        ctx,
        "deep overlap active",
        temporal_class="commitment",
        closure_state="open",
    )
    monkeypatch.setattr(handlers, "events_via_chain", lambda *_a, **_k: [*fulfilled, active])
    monkeypatch.setattr(handlers, "search_fts", lambda *_a, **_k: [*fulfilled, active])
    monkeypatch.setattr(
        handlers, "_events_via_entity_match", lambda *_a, **_k: list(fulfilled)
    )
    graph_seed_ids: list[str] = []
    mmr_input_ids: list[str] = []

    def reinject_from_graph(events, *_args, **_kwargs):
        graph_seed_ids.extend(event.id for event in events)
        return [*events, *fulfilled], None

    def capture_mmr(events, *, limit):
        mmr_input_ids.extend(event.id for event in events)
        return events[:limit]

    monkeypatch.setattr(handlers, "_expand_via_graph", reinject_from_graph)
    monkeypatch.setattr(handlers, "_diversify", capture_mmr)

    result = handlers.recall(query="deep historical roles", depth="deep", limit=6)
    result_ids = [hit.event_id for hit in result.hits]
    fulfilled_ids = {event.id for event in fulfilled}

    assert fulfilled_ids.isdisjoint(graph_seed_ids)
    assert fulfilled_ids.isdisjoint(mmr_input_ids)
    assert result_ids == [active.id, fulfilled[0].id, fulfilled[1].id]
    assert fulfilled[2].id not in result_ids
    assert fulfilled[3].id not in result_ids


def test_historical_filter_overfetch_preserves_cursor_and_active_windows(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    fulfilled = [
        _remember_temporal_chain_event(
            ctx,
            f"backend history {index}",
            temporal_class="commitment",
            closure_state="fulfilled",
        )
        for index in range(3)
    ]
    active = []
    for index in range(10):
        result = handlers.remember(
            content=TextContent(type="text", text=f"backend active {index}")
        )
        event = handlers.read_event_by_id(ctx.db, result.event_id)
        assert event is not None
        active.append(event)
    backend = [*fulfilled, *active]
    requested_limits: list[int] = []

    def bounded_backend(*_args, limit, **_kwargs):
        requested_limits.append(limit)
        return backend[:limit]

    monkeypatch.setattr(handlers, "events_via_chain", lambda *_a, **_k: fulfilled)
    monkeypatch.setattr(handlers, "search_fts", bounded_backend)
    monkeypatch.setattr(handlers, "_events_via_entity_match", lambda *_a, **_k: [])

    page1 = handlers.recall(query="bounded backend", depth="shallow", limit=5)
    assert page1.next_cursor is not None
    page2 = handlers.recall(
        query="bounded backend", depth="shallow", limit=5, cursor=page1.next_cursor
    )
    one_page = handlers.recall(query="bounded backend", depth="shallow", limit=10)

    combined = [hit.event_id for hit in page1.hits + page2.hits]
    assert combined == [hit.event_id for hit in one_page.hits]
    assert combined == [fulfilled[0].id, fulfilled[1].id, *[event.id for event in active[:8]]]
    assert len(combined) == len(set(combined))
    assert requested_limits == [9, 14, 14]


def test_expired_chain_reservation_does_not_skip_or_duplicate_cursor_pages(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    direct = []
    for index in range(12):
        result = handlers.remember(
            content=TextContent(type="text", text=f"current page event {index}")
        )
        event = handlers.read_event_by_id(ctx.db, result.event_id)
        assert event is not None
        direct.append(event)
    chain = []
    for index in range(4):
        result = handlers.remember(
            content=TextContent(type="text", text=f"expired chain event {index}")
        )
        event = handlers.read_event_by_id(ctx.db, result.event_id)
        assert event is not None
        chain.append(event)
        write_event_temporal(
            ctx.db,
            event_id=event.id,
            event_hash=event.content_hash,
            temporal_class="one_off",
            relevance_horizon="2025-01-01T00:00:00+00:00",
            confidence=1.0,
            computed_by="cursor-regression-v1",
        )

    monkeypatch.setattr(
        handlers,
        "search_fts",
        lambda *_args, limit, **_kwargs: direct[:limit],
    )
    monkeypatch.setattr(handlers, "_events_via_entity_match", lambda *_a, **_k: [])
    monkeypatch.setattr(handlers, "events_via_chain", lambda *_a, **_k: chain)

    page1 = handlers.recall(query="chain evidence", depth="shallow", limit=5)
    assert page1.next_cursor is not None
    page2 = handlers.recall(
        query="chain evidence", depth="shallow", limit=5, cursor=page1.next_cursor
    )

    ids1 = [hit.event_id for hit in page1.hits]
    ids2 = [hit.event_id for hit in page2.hits]
    assert ids1 == [event.id for event in direct[:5]]
    assert ids2 == [event.id for event in direct[5:10]]
    assert set(ids1).isdisjoint(ids2)


def test_chain_promotion_keeps_valid_decaying_and_recurring_evidence(
    ctx: ServerContext,
) -> None:
    events = []
    for index, temporal_class in enumerate(("decaying", "recurring")):
        result = handlers.remember(
            content=TextContent(type="text", text=f"still valid chain {index}")
        )
        event = handlers.read_event_by_id(ctx.db, result.event_id)
        assert event is not None
        events.append(event)
        write_event_temporal(
            ctx.db,
            event_id=event.id,
            event_hash=event.content_hash,
            temporal_class=temporal_class,
            event_time="2025-01-01T00:00:00+00:00" if temporal_class == "recurring" else None,
            recurrence_rule="FREQ=YEARLY" if temporal_class == "recurring" else None,
            confidence=1.0,
            computed_by="promotion-live-regression-v1",
        )

    promoted = handlers._promotable_chain_hits(events, ctx.db)

    assert [event.id for event in promoted] == [event.id for event in events]


def test_far_recurring_chain_prefix_is_stable_across_cursor_pages(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    direct = []
    for index in range(10):
        result = handlers.remember(
            content=TextContent(type="text", text=f"recurring cursor current {index}")
        )
        event = handlers.read_event_by_id(ctx.db, result.event_id)
        assert event is not None
        direct.append(event)
    chain = []
    for index in range(4):
        result = handlers.remember(
            content=TextContent(type="text", text=f"far recurring chain {index}")
        )
        event = handlers.read_event_by_id(ctx.db, result.event_id)
        assert event is not None
        chain.append(event)
        write_event_temporal(
            ctx.db,
            event_id=event.id,
            event_hash=event.content_hash,
            temporal_class="recurring",
            event_time="2025-01-01T00:00:00+00:00",
            recurrence_rule="FREQ=YEARLY",
            confidence=1.0,
            computed_by="recurring-cursor-regression-v1",
        )

    monkeypatch.setattr(
        handlers, "search_fts", lambda *_args, limit, **_kwargs: direct[:limit]
    )
    monkeypatch.setattr(handlers, "_events_via_entity_match", lambda *_a, **_k: [])
    monkeypatch.setattr(handlers, "events_via_chain", lambda *_a, **_k: chain)

    page1 = handlers.recall(query="recurring evidence", depth="shallow", limit=5)
    assert page1.next_cursor is not None
    page2 = handlers.recall(
        query="recurring evidence", depth="shallow", limit=5, cursor=page1.next_cursor
    )
    ids1 = [hit.event_id for hit in page1.hits]
    ids2 = [hit.event_id for hit in page2.hits]

    assert ids1[:4] == [event.id for event in chain]
    assert set(ids1).isdisjoint(ids2)
    assert ids1 + ids2 == [event.id for event in chain] + [event.id for event in direct[:6]]


def test_periodic_with_unusable_recurrence_is_not_promoted(
    ctx: ServerContext,
) -> None:
    result = handlers.remember(
        content=TextContent(type="text", text="stale malformed periodic chain")
    )
    event = handlers.read_event_by_id(ctx.db, result.event_id)
    assert event is not None
    write_event_temporal(
        ctx.db,
        event_id=event.id,
        event_hash=event.content_hash,
        temporal_class="periodic",
        event_time="2025-01-01T00:00:00+00:00",
        relevance_horizon="2025-01-01T00:00:00+00:00",
        recurrence_rule="FREQ=BOGUS",
        confidence=1.0,
        computed_by="bad-periodic-regression-v1",
    )

    assert handlers._promotable_chain_hits([event], ctx.db) == []


def test_malformed_temporal_record_is_neither_active_nor_historical(
    ctx: ServerContext,
) -> None:
    event = _remember_temporal_chain_event(
        ctx,
        "malformed closure chain",
        temporal_class="commitment",
        closure_state="not-a-state",
    )

    active, historical = handlers._partition_chain_evidence([event], ctx.db)

    assert active == []
    assert historical == []


@pytest.mark.parametrize(
    ("verbosity", "depth"),
    [("compact", "shallow"), ("standard", "shallow"), ("full", "shallow"), ("full", "deep")],
)
def test_fulfilled_historical_evidence_exposes_closure_in_every_lens(
    ctx: ServerContext,
    monkeypatch: pytest.MonkeyPatch,
    verbosity: str,
    depth: str,
) -> None:
    fulfilled = _remember_temporal_chain_event(
        ctx,
        f"fulfilled evidence {verbosity} {depth}",
        temporal_class="commitment",
        closure_state="fulfilled",
    )
    graph_seed_ids: list[str] = []

    def capture_graph(events, *_args, **_kwargs):
        graph_seed_ids.extend(event.id for event in events)
        return events, None

    # It also matches the direct arm: deep must still remove the chain-role
    # historical event before graph expansion, then reinsert it afterward.
    monkeypatch.setattr(handlers, "search_fts", lambda *_a, **_k: [fulfilled])
    monkeypatch.setattr(handlers, "_events_via_entity_match", lambda *_a, **_k: [])
    monkeypatch.setattr(handlers, "events_via_chain", lambda *_a, **_k: [fulfilled])
    monkeypatch.setattr(handlers, "_expand_via_graph", capture_graph)

    result = handlers.recall(
        query="completed historical evidence",
        depth=depth,
        verbosity=verbosity,
        limit=4,
    )

    assert [hit.event_id for hit in result.hits] == [fulfilled.id]
    assert result.hits[0].interpretation is not None
    assert result.hits[0].interpretation["temporal_class"] == "commitment"
    assert result.hits[0].interpretation["closure_state"] == "fulfilled"
    assert result.coverage is not None
    assert result.coverage.historical_fulfilled_hits == 1
    if depth == "deep":
        assert fulfilled.id not in graph_seed_ids

    truth = handlers.recall(by_id=fulfilled.id, verbosity="compact")
    assert truth.hits[0].interpretation is not None
    assert truth.hits[0].interpretation["closure_state"] == "fulfilled"


def test_recall_hoists_four_existing_chain_hits_in_chain_order(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = []
    for value in ("e1", "e2", "e3", "e4", "e5"):
        result = handlers.remember(content=TextContent(type="text", text=f"chain {value}"))
        ids.append(result.event_id)
    events = [handlers.read_event_by_id(ctx.db, event_id) for event_id in ids]
    assert all(event is not None for event in events)
    typed_events = [event for event in events if event is not None]
    by_id = {event.id: event for event in typed_events}
    direct = [by_id[ids[index]] for index in (4, 0, 1, 2, 3)]
    chain = [by_id[ids[index]] for index in (1, 3, 2, 0)]
    monkeypatch.setattr(handlers, "search_fts", lambda *_args, **_kwargs: direct)
    monkeypatch.setattr(handlers, "_events_via_entity_match", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(handlers, "events_via_chain", lambda *_args, **_kwargs: chain)

    result = handlers.recall(query="chain evidence", depth="shallow", limit=5)

    assert [hit.event_id for hit in result.hits[:4]] == [event.id for event in chain]


def test_recall_does_not_reserve_invalidated_chain_source(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    direct_ids = []
    for index in range(6):
        result = handlers.remember(content=TextContent(type="text", text=f"current {index}"))
        direct_ids.append(result.event_id)
    chain_result = handlers.remember(
        content=TextContent(type="text", text="superseded chain evidence")
    )
    chain_event = handlers.read_event_by_id(ctx.db, chain_result.event_id)
    direct = [handlers.read_event_by_id(ctx.db, event_id) for event_id in direct_ids]
    assert chain_event is not None and all(event is not None for event in direct)
    handlers.remember(
        content=TextContent(type="text", text="chain evidence was superseded"),
        invalidates=[chain_result.content_hash],
    )
    monkeypatch.setattr(
        handlers, "search_fts", lambda *_args, **_kwargs: [e for e in direct if e is not None]
    )
    monkeypatch.setattr(handlers, "_events_via_entity_match", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(handlers, "events_via_chain", lambda *_args, **_kwargs: [chain_event])

    result = handlers.recall(query="current chain", depth="shallow", limit=6)

    assert chain_result.event_id not in {hit.event_id for hit in result.hits}
