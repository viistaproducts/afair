"""Safety and contract tests for the offline frozen-v1 chain trace."""

from __future__ import annotations

import json
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.offline_chain_ab_trace as trace_module
from afair.substrate import open_db, write_event
from scripts.offline_chain_ab_trace import (
    ALLOWED_BASELINES,
    RETRIEVAL_MODE,
    TRACE_SCHEMA,
    TraceError,
    _assert_redacted,
    _bind_candidate_source,
    _blocked_side_effects,
    _drop_reason,
    _file_sha256,
    _load_runtime,
    _metric,
    _open_output_target,
    _recall_context,
    _sha256,
    _validate_output_path,
    _verify_candidate_source,
    _verify_file_hash,
    _write_report,
    create_readonly_snapshot,
    load_baseline_module,
    load_questions,
    parse_args,
)

GOLD_1 = "01KXH30SGZ8WBD2SZ103FH0001"
GOLD_2 = "01KXH30SGZ8WD9RWHK16NC0002"


def _minimal_report() -> dict:
    return {
        "schema": TRACE_SCHEMA,
        "retrieval_mode": RETRIEVAL_MODE,
        "comparable_to_v4_normal": False,
        "gold_sha256": "a" * 64,
        "questions": [],
        "metrics": {},
    }


def _make_vault(path: Path) -> None:
    db = open_db(path)
    write_event(
        db,
        origin="user",
        kind="remember",
        payload={"content_type": "text", "text": "secret payload must not escape"},
    )
    db.commit()
    db.close()
    assoc = sqlite3.connect(path / "associations.db")
    assoc.execute("CREATE TABLE assoc_weights(name TEXT, other TEXT, weight REAL)")
    assoc.execute("INSERT INTO assoc_weights VALUES ('Alpha', 'Beta', 1.0)")
    assoc.commit()
    assoc.close()


def test_runtime_modules_load_only_inside_active_offline_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert trace_module._RUNTIME is None
    with pytest.raises(TraceError, match="only load inside"):
        _load_runtime()

    imported_under_guard = []
    original_import = trace_module.importlib.import_module

    def checked_import(name: str):
        if name == "afair.mcp.assoc_expand":
            imported_under_guard.append(trace_module._SIDE_EFFECT_BLOCK_DEPTH > 0)
        return original_import(name)

    monkeypatch.setattr(trace_module.importlib, "import_module", checked_import)
    with _blocked_side_effects():
        runtime = _load_runtime()

    assert runtime.candidate_assoc.__name__ == "afair.mcp.assoc_expand"
    assert imported_under_guard == [True]


def test_plain_diagnostic_import_does_not_load_candidate_runtime() -> None:
    repo = Path(__file__).resolve().parents[1]
    script = (
        "import sys\n"
        "import scripts.offline_chain_ab_trace as trace\n"
        "assert trace._RUNTIME is None\n"
        "assert 'afair.mcp.assoc_expand' not in sys.modules\n"
        "assert 'afair.mcp.handlers' not in sys.modules\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_snapshot_reads_wal_state_without_mutating_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "snapshot"
    _make_vault(source)
    before = (source / "substrate.db").stat()

    manifest = create_readonly_snapshot(source, destination, None)

    assert manifest["page_count"] > 0
    assert len(manifest["substrate_sha256"]) == 64
    copied = sqlite3.connect("file:%s?mode=ro" % (destination / "substrate.db"), uri=True)
    assert copied.execute("SELECT count(*) FROM events").fetchone()[0] == 1
    copied.close()
    after = (source / "substrate.db").stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )


def test_snapshot_refuses_source_child_and_nonempty_destination(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_vault(source)
    with pytest.raises(TraceError, match="must not be inside"):
        create_readonly_snapshot(source, source / "child", None)
    destination = tmp_path / "occupied"
    destination.mkdir()
    (destination / "keep").write_text("x")
    with pytest.raises(TraceError, match="must be empty"):
        create_readonly_snapshot(source, destination, None)


def test_snapshot_retries_when_pair_marker_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    _make_vault(source)
    outcomes = iter((False, True))
    monkeypatch.setattr(trace_module, "_markers_stable", lambda *_a: next(outcomes))

    manifest = create_readonly_snapshot(source, tmp_path / "snapshot", None)

    assert manifest["snapshot_attempts"] == 2


def test_snapshot_aborts_when_pair_never_stabilizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "snapshot"
    _make_vault(source)
    monkeypatch.setattr(trace_module, "_markers_stable", lambda *_a: False)

    with pytest.raises(TraceError, match="changed during every"):
        create_readonly_snapshot(source, destination, None, max_attempts=2)

    assert list(destination.iterdir()) == []


def test_frozen_contract_requires_exactly_twenty_questions(tmp_path: Path) -> None:
    gold = tmp_path / "gold.json"
    question = {"s": "S", "m": "M", "o": "O", "gold1": GOLD_1, "gold2": GOLD_2}
    gold.write_text(json.dumps({"multihop": [question] * 20}))
    assert len(load_questions(gold)) == 20
    gold.write_text(json.dumps({"multihop": [question] * 19}))
    with pytest.raises(TraceError, match="exactly 20"):
        load_questions(gold)


def test_frozen_contract_rejects_nonopaque_ids(tmp_path: Path) -> None:
    gold = tmp_path / "gold.json"
    question = {"s": "S", "m": "M", "o": "O", "gold1": "Michael", "gold2": GOLD_2}
    gold.write_text(json.dumps({"multihop": [question] * 20}))
    with pytest.raises(TraceError, match="non-opaque"):
        load_questions(gold)


def test_frozen_benchmark_hash_is_checked_before_parse_and_after_run(tmp_path: Path) -> None:
    gold = tmp_path / "gold.json"
    question = {"s": "S", "m": "M", "o": "O", "gold1": GOLD_1, "gold2": GOLD_2}
    gold.write_text(json.dumps({"multihop": [question] * 20}))
    expected = _file_sha256(gold)
    assert len(load_questions(gold, expected_sha256=expected)) == 20

    gold.write_text(json.dumps({"multihop": [question] * 19}))
    with pytest.raises(TraceError, match="before parsing"):
        load_questions(gold, expected_sha256=expected)
    with pytest.raises(TraceError, match="changed during"):
        _verify_file_hash(gold, expected)


def test_report_rejects_content_fields_and_never_overwrites(tmp_path: Path) -> None:
    with pytest.raises(TraceError, match="forbidden"):
        _assert_redacted({"questions": [{"payload": {"text": "secret"}}]})
    output = tmp_path / "trace.json"
    source = tmp_path / "vault"
    source.mkdir()
    report = _minimal_report()
    with _open_output_target(output, source) as target:
        _write_report(target, report)
    assert json.loads(output.read_text()) == report
    assert output.stat().st_mode & 0o777 == 0o600
    with (
        _open_output_target(output, source) as target,
        pytest.raises(TraceError, match="already exists"),
    ):
        _write_report(target, report)


def test_report_rejects_arbitrary_strings_and_nonopaque_ids() -> None:
    with pytest.raises(TraceError, match="non-opaque string"):
        _assert_redacted({"schema": TRACE_SCHEMA, "note": "Michael"})
    with pytest.raises(TraceError, match="non-opaque string"):
        _assert_redacted({"gold_event_id": "human-readable"})
    _assert_redacted({"retrieval_mode": RETRIEVAL_MODE})
    with pytest.raises(TraceError, match="non-opaque string"):
        _assert_redacted({"retrieval_mode": "semantic"})


def test_report_requires_offline_mode_hash_and_noncomparability() -> None:
    report = _minimal_report()
    trace_module._assert_report_contract(report)
    for key, value in (
        ("retrieval_mode", "semantic"),
        ("gold_sha256", "bad"),
        ("comparable_to_v4_normal", True),
    ):
        invalid = {**report, key: value}
        with pytest.raises(TraceError):
            trace_module._assert_report_contract(invalid)


def test_output_must_resolve_outside_source_vault(tmp_path: Path) -> None:
    source = tmp_path / "vault"
    source.mkdir()
    with pytest.raises(TraceError, match="outside"):
        _validate_output_path(source / "trace.json", source)
    redirect = tmp_path / "redirect"
    redirect.symlink_to(source, target_is_directory=True)
    with pytest.raises(TraceError, match="outside"):
        _validate_output_path(redirect / "trace.json", source)
    _validate_output_path(tmp_path / "safe" / "trace.json", source)


def test_output_parent_symlink_swap_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "vault"
    source.mkdir()
    parent = tmp_path / "safe"
    parent.mkdir()
    moved = tmp_path / "safe-moved"
    output = parent / "trace.json"

    with _open_output_target(output, source) as target:
        parent.rename(moved)
        parent.symlink_to(source, target_is_directory=True)
        with pytest.raises(TraceError, match="parent identity changed"):
            _write_report(target, _minimal_report())

    assert not (source / "trace.json").exists()
    assert not (moved / "trace.json").exists()


@pytest.mark.parametrize(
    ("edge", "bridge", "raw_rank", "promotion", "rank", "expected"),
    [
        ({"before_cap": False}, True, None, "retained", None, "edge_missing"),
        (
            {"before_cap": True, "invalidated": True},
            True,
            None,
            "retained",
            None,
            "edge_invalidated",
        ),
        (
            {"before_cap": True, "invalidated": False, "world_valid": True, "after_cap": False},
            True,
            None,
            "retained",
            None,
            "tier1_pre_pair_cap",
        ),
        (
            {"before_cap": True, "invalidated": False, "world_valid": True, "after_cap": True},
            False,
            None,
            "retained",
            None,
            "bridge_missing",
        ),
        (
            {"before_cap": True, "invalidated": False, "world_valid": True, "after_cap": True},
            True,
            2,
            "clock_expired",
            None,
            "clock_expired",
        ),
        (
            {"before_cap": True, "invalidated": False, "world_valid": True, "after_cap": True},
            True,
            2,
            "retained",
            None,
            "final_ranking",
        ),
        (
            {"before_cap": True, "invalidated": True},
            False,
            None,
            "raw_chain_missing",
            7,
            "retained",
        ),
    ],
)
def test_drop_reason_is_deterministic(
    edge: dict,
    bridge: bool,
    raw_rank: int | None,
    promotion: str,
    rank: int | None,
    expected: str,
) -> None:
    assert _drop_reason(edge, {"intersection": bridge}, raw_rank, promotion, rank) == expected


def test_metric_counts_both_and_any() -> None:
    rows = [
        {"legs": [{"candidate": {"final_rank": 1}}, {"candidate": {"final_rank": 2}}]},
        {"legs": [{"candidate": {"final_rank": 4}}, {"candidate": {"final_rank": None}}]},
        {"legs": [{"candidate": {"final_rank": None}}, {"candidate": {"final_rank": None}}]},
    ]
    assert _metric(rows, "candidate") == {"both": 1, "any": 2, "questions": 3}


def test_counterfactual_metric_uses_only_final_ranks() -> None:
    rows = [
        {
            "legs": [
                {"counterfactual": {"final_rank": 1}},
                {"counterfactual": {"final_rank": 8}},
            ]
        }
    ]
    assert _metric(rows, "counterfactual") == {"both": 1, "any": 1, "questions": 1}


def test_fulfilled_counterfactual_preserves_raw_chain_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = SimpleNamespace(id="first", content_hash="h1")
    fulfilled = SimpleNamespace(id="fulfilled", content_hash="h2")
    last = SimpleNamespace(id="last", content_hash="h3")
    monkeypatch.setattr(
        trace_module,
        "_RUNTIME",
        SimpleNamespace(
            original_promotable_chain_hits=lambda *_a, **_k: [first, last],
            temporal=SimpleNamespace(
                read_event_temporal_batch=lambda *_a, **_k: {
                    "h2": SimpleNamespace(temporal_class="commitment", closure_state="fulfilled")
                }
            ),
        ),
    )

    result = trace_module._keep_fulfilled_chain_hits([first, fulfilled, last], object())

    assert [event.id for event in result] == ["first", "fulfilled", "last"]


def test_candidate_module_is_bound_to_repo_source(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    expected = _sha256((repo / "afair/mcp/assoc_expand.py").read_bytes())
    with _blocked_side_effects():
        assert _bind_candidate_source(repo) == expected
    _verify_candidate_source(repo, expected)

    fake_repo = tmp_path / "repo"
    fake_file = fake_repo / "afair/mcp/assoc_expand.py"
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text("# unrelated candidate\n")
    with _blocked_side_effects(), pytest.raises(TraceError, match="not loaded"):
        _bind_candidate_source(fake_repo)


def test_baseline_requires_allowlisted_exact_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = Path(__file__).resolve().parents[1]
    source = tmp_path / "baseline.py"
    source.write_text(
        "def events_via_chain(*args, **kwargs): return []\n"
        "def _hard_neighbors(*args, **kwargs): return set()\n"
        "def _soft_neighbors(*args, **kwargs): return set()\n"
    )
    source_sha = _sha256(source.read_bytes())
    monkeypatch.setattr(trace_module, "ALLOWED_BASELINES", {source_sha: "rollback-image-74e83"})

    module, actual, origin = load_baseline_module(repo, source, source_sha, tmp_path)

    assert module.events_via_chain() == []
    assert actual == source_sha
    assert origin == "rollback-image-74e83"


def test_unallowlisted_baseline_is_never_executed(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    marker = tmp_path / "executed"
    source = tmp_path / "malicious.py"
    source.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('bad')\n")
    source_sha = _sha256(source.read_bytes())

    with pytest.raises(TraceError, match="not allowlisted"):
        load_baseline_module(repo, source, source_sha, tmp_path)

    assert not marker.exists()


@pytest.mark.parametrize(
    "process_start",
    [
        "import os\nos.system('touch {marker}')\n",
        (
            "import subprocess\n"
            "subprocess.Popen(['/usr/bin/touch', {marker!r}]).wait()\n"
        ),
        (
            "import os\n"
            "os.posix_spawn('/usr/bin/touch', ['touch', {marker!r}], os.environ)\n"
        ),
    ],
)
def test_allowlisted_baseline_process_side_effect_is_blocked_before_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, process_start: str
) -> None:
    repo = Path(__file__).resolve().parents[1]
    marker = tmp_path / "executed"
    source = tmp_path / "baseline.py"
    source.write_text(process_start.format(marker=str(marker)))
    source_sha = _sha256(source.read_bytes())
    monkeypatch.setattr(trace_module, "ALLOWED_BASELINES", {source_sha: "rollback-image-74e83"})

    with (
        _blocked_side_effects(),
        pytest.raises(TraceError, match="baseline module import failed"),
    ):
        load_baseline_module(repo, source, source_sha, tmp_path)

    assert not marker.exists()


def test_recall_context_disables_semantic_keys_and_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = []
    runtime = trace_module._runtime()
    monkeypatch.setattr(runtime.context, "set_context", captured.append)
    monkeypatch.setattr(runtime.context, "clear_context", lambda: None)

    sock = socket.socket()
    try:
        with _recall_context(object(), tmp_path):
            context = captured[0]
            assert context.semantic_recall_enabled is False
            assert context.embedding_model == "offline-disabled"
            assert context.anthropic_api_key is None
            assert context.openai_api_key is None
            assert context.gemini_api_key is None
            assert context.voyage_api_key is None
            with pytest.raises(TraceError, match="side effects"):
                sock.connect(("127.0.0.1", 9))
    finally:
        sock.close()


def test_offline_guard_blocks_udp_socket_creation_and_sendto() -> None:
    existing_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with _blocked_side_effects():
            with pytest.raises(TraceError, match="side effects"):
                socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            with pytest.raises(TraceError, match="side effects"):
                existing_socket.sendto(b"blocked", ("127.0.0.1", 9))
            with pytest.raises(TraceError, match="side effects"):
                existing_socket.sendmsg([b"blocked"], [], 0, ("127.0.0.1", 9))
    finally:
        existing_socket.close()


def test_offline_guard_blocks_exec_without_replacing_process(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    marker = tmp_path / "exec-effect"
    script = (
        "import os\n"
        "import scripts.offline_chain_ab_trace as trace\n"
        "with trace._blocked_side_effects():\n"
        f"    os.execv('/usr/bin/touch', ['touch', {str(marker)!r}])\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "network and process side effects are forbidden" in result.stderr
    assert not marker.exists()


def test_cli_requires_pinned_baseline_source_and_hash() -> None:
    base = ["--repo", "/repo", "--vault", "/vault", "--gold", "/gold"]
    known_sha = next(iter(ALLOWED_BASELINES))
    args = parse_args([*base, "--baseline-source", "/baseline.py", "--baseline-sha256", known_sha])
    assert args.baseline_source == Path("/baseline.py")
    assert args.baseline_sha256 == known_sha
    with pytest.raises(SystemExit):
        parse_args([*base, "--baseline-source", "/baseline.py"])
    with pytest.raises(SystemExit):
        parse_args(
            [
                *base,
                "--baseline-source",
                "/baseline.py",
                "--baseline-sha256",
                known_sha,
                "--baseline-ref",
                "HEAD",
            ]
        )
