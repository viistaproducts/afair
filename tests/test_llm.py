"""LLM wrapper tests — call_tool (tool-use forcing). No live API calls.

call_json is exercised transitively by test_extractor.py; this file
focuses on the new call_tool path that the Extractor switched to on
2026-05-25 after Haiku's free-form JSON broke on the 56KB VISION.md.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from afair.agents import llm

# A simple schema reused across tests.
SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "value": {"type": "number"},
    },
    "required": ["name", "value"],
}

TEMPORAL_SCHEMA = {
    "type": "object",
    "properties": {
        "temporal_class": {"type": "string"},
        "confidence": {"type": "number"},
        "event_time": {"type": "string"},
        "relevance_horizon": {"type": "string"},
        "recurrence_rule": {"type": "string"},
        "closure_state": {"type": "string"},
    },
    "required": ["temporal_class", "confidence"],
}
"""Shape the temporal worker really sends. Needed because ``call_tool`` now
restricts markup re-homing to the schema's own properties: a generic schema
would (correctly) refuse to invent ``relevance_horizon``."""


def _make_response(tool_args: str | dict[str, Any], tool_name: str = "do_thing") -> object:
    """Build a litellm-shaped response object with a single tool_call.

    Uses simple dict-shaped objects so we exercise the dict-fallback branch
    in _extract_tool_arguments. The object-attribute branch is covered by
    real litellm responses in integration.
    """
    if isinstance(tool_args, dict):
        tool_args = json.dumps(tool_args)

    class _Func:
        def __init__(self) -> None:
            self.name = tool_name
            self.arguments = tool_args

    class _Call:
        def __init__(self) -> None:
            self.function = _Func()

    class _Msg:
        def __init__(self) -> None:
            self.tool_calls = [_Call()]
            self.content = None

    class _Choice:
        def __init__(self) -> None:
            self.message = _Msg()

    class _Resp:
        def __init__(self) -> None:
            self.choices = [_Choice()]

    return _Resp()


def test_call_tool_returns_parsed_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_kwargs: dict[str, Any] = {}

    def fake_completion(**kwargs: Any) -> object:
        captured_kwargs.update(kwargs)
        return _make_response({"name": "x", "value": 42})

    import litellm

    monkeypatch.setattr(litellm, "completion", fake_completion)

    result = llm.call_tool(
        model="anthropic/claude-haiku-4-5",
        system="sys",
        user="usr",
        tool_name="do_thing",
        tool_description="desc",
        tool_schema=SCHEMA,
    )
    assert result.data == {"name": "x", "value": 42}
    assert result.model == "anthropic/claude-haiku-4-5"

    # Verify we actually sent the tool-use shape to litellm.
    assert "tools" in captured_kwargs
    tools = captured_kwargs["tools"]
    assert tools[0]["function"]["name"] == "do_thing"
    assert tools[0]["function"]["parameters"] == SCHEMA
    assert captured_kwargs["tool_choice"]["function"]["name"] == "do_thing"


def test_call_tool_passes_api_key_when_provided(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_key: list[str | None] = []

    def fake_completion(**kwargs: Any) -> object:
        seen_key.append(kwargs.get("api_key"))
        return _make_response({"name": "x", "value": 1}, tool_name="t")

    import litellm

    monkeypatch.setattr(litellm, "completion", fake_completion)

    llm.call_tool(
        model="m",
        system="s",
        user="u",
        tool_name="t",
        tool_description="d",
        tool_schema=SCHEMA,
        api_key="secret",
    )
    assert seen_key == ["secret"]


def test_call_tool_raises_response_error_when_no_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the model emits text instead of a tool call, we surface the failure."""

    class _Msg:
        def __init__(self) -> None:
            self.tool_calls = None
            self.content = "I refuse to use the tool."

    class _Choice:
        def __init__(self) -> None:
            self.message = _Msg()

    class _Resp:
        def __init__(self) -> None:
            self.choices = [_Choice()]

    import litellm

    monkeypatch.setattr(litellm, "completion", lambda **_: _Resp())

    with pytest.raises(llm.LLMResponseError, match="no tool_calls"):
        llm.call_tool(
            model="m",
            system="s",
            user="u",
            tool_name="t",
            tool_description="d",
            tool_schema=SCHEMA,
        )


def test_call_tool_raises_response_error_on_wrong_tool_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm

    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **_: _make_response({"name": "x", "value": 1}, tool_name="other_tool"),
    )

    with pytest.raises(llm.LLMResponseError, match="expected"):
        llm.call_tool(
            model="m",
            system="s",
            user="u",
            tool_name="do_thing",
            tool_description="d",
            tool_schema=SCHEMA,
        )


def test_call_tool_raises_response_error_on_invalid_json_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defense-in-depth: if a provider somehow returns malformed args."""
    import litellm

    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **_: _make_response("not valid json {"),
    )

    with pytest.raises(llm.LLMResponseError, match="not valid JSON"):
        llm.call_tool(
            model="m",
            system="s",
            user="u",
            tool_name="do_thing",
            tool_description="d",
            tool_schema=SCHEMA,
        )


def test_call_tool_accepts_dict_args_serializes_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """Some litellm adapter versions give us dict args; we serialize+reparse."""
    import litellm

    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **_: _make_response({"name": "x", "value": 9}),
    )

    result = llm.call_tool(
        model="m",
        system="s",
        user="u",
        tool_name="do_thing",
        tool_description="d",
        tool_schema=SCHEMA,
    )
    assert result.data == {"name": "x", "value": 9}


def test_call_tool_maps_timeout_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    class TimeoutError_(Exception):
        pass

    def boom(**_: Any) -> object:
        raise TimeoutError_("upstream timed out")

    import litellm

    monkeypatch.setattr(litellm, "completion", boom)

    with pytest.raises(llm.LLMTimeout):
        llm.call_tool(
            model="m",
            system="s",
            user="u",
            tool_name="t",
            tool_description="d",
            tool_schema=SCHEMA,
        )


def test_call_tool_maps_auth_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    class AuthError(Exception):
        pass

    import litellm

    monkeypatch.setattr(
        litellm, "completion", lambda **_: (_ for _ in ()).throw(AuthError("bad key"))
    )

    with pytest.raises(llm.LLMAuthError):
        llm.call_tool(
            model="m",
            system="s",
            user="u",
            tool_name="t",
            tool_description="d",
            tool_schema=SCHEMA,
        )


def test_call_tool_maps_rate_limit_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    class RateLimitError(Exception):
        pass

    import litellm

    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **_: (_ for _ in ()).throw(RateLimitError("slow down")),
    )

    with pytest.raises(llm.LLMRateLimit):
        llm.call_tool(
            model="m",
            system="s",
            user="u",
            tool_name="t",
            tool_description="d",
            tool_schema=SCHEMA,
        )


def test_classify_keyerror_is_not_auth_error() -> None:
    """§3g: a plain KeyError ('keyerror') must NOT map to LLMAuthError via a bare
    'key' substring — that marked a real programming bug non-retryable. It falls
    through to the generic (retryable) LLMError."""
    result = llm._classify(KeyError("some_dict_key"))
    assert not isinstance(result, llm.LLMAuthError)
    assert type(result) is llm.LLMError


def test_classify_real_litellm_auth_error_is_auth() -> None:
    """A genuine provider auth error still maps to LLMAuthError (isinstance on
    litellm's typed hierarchy — provider-neutral)."""
    import litellm

    exc = litellm.AuthenticationError(
        message="bad key", llm_provider="anthropic", model="claude-haiku-4-5"
    )
    assert isinstance(llm._classify(exc), llm.LLMAuthError)


def test_classify_name_marker_auth_still_works() -> None:
    """A non-litellm exception whose class name signals auth still maps to
    LLMAuthError via the name-marker fallback ('auth' marker)."""

    class AuthError(Exception):
        pass

    assert isinstance(llm._classify(AuthError("nope")), llm.LLMAuthError)


# ── tool-markup leak repair (production bug: bridge leaked tool markup) ─────


def test_call_tool_repairs_markup_leaked_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end through call_tool: an argument value that swallowed its own
    closing tag plus the following <parameter> fragment (the exact production
    shape from event_temporal.closure_state) is cut clean, and the swallowed
    sibling field is re-homed."""
    contaminated = {
        "temporal_class": "commitment",
        "confidence": 0.8,
        "closure_state": (
            'open</closure_state>\n<parameter name="relevance_horizon">2026-07-27T08:36:25Z'
        ),
    }
    import litellm

    monkeypatch.setattr(litellm, "completion", lambda **_: _make_response(contaminated))

    result = llm.call_tool(
        model="anthropic/claude-haiku-4-5",
        system="sys",
        user="usr",
        tool_name="do_thing",
        tool_description="desc",
        tool_schema=TEMPORAL_SCHEMA,
    )
    assert result.data["closure_state"] == "open"
    assert result.data["relevance_horizon"] == "2026-07-27T08:36:25Z"
    assert result.data["temporal_class"] == "commitment"


def test_repair_recovers_multiple_swallowed_parameters() -> None:
    data = {
        "event_time": (
            "2026-07-27</event_time>\n"
            '<parameter name="relevance_horizon">2026-07-28</parameter>\n'
            '<parameter name="closure_state">open'
        ),
    }
    repaired = llm._repair_tool_markup_leak(data)
    assert repaired["event_time"] == "2026-07-27"
    assert repaired["relevance_horizon"] == "2026-07-28"
    assert repaired["closure_state"] == "open"


def test_repair_never_overwrites_a_well_formed_sibling() -> None:
    data = {
        "closure_state": 'open</closure_state>\n<parameter name="relevance_horizon">2099-01-01',
        "relevance_horizon": "2026-07-27T08:36:25Z",
    }
    repaired = llm._repair_tool_markup_leak(data)
    assert repaired["closure_state"] == "open"
    # The already-present value wins over the recovered fragment.
    assert repaired["relevance_horizon"] == "2026-07-27T08:36:25Z"


def test_repair_yields_none_when_nothing_precedes_the_markup() -> None:
    data = {"closure_state": '</closure_state>\n<parameter name="event_time">2026-07-27'}
    repaired = llm._repair_tool_markup_leak(data)
    assert repaired["closure_state"] is None
    assert repaired["event_time"] == "2026-07-27"


def test_repair_ignores_legitimate_markup_in_values() -> None:
    """A value quoting user HTML/XML is NOT contamination: only the field's own
    closing tag or tool-call frame tags trigger the repair."""
    data = {
        "summary": "the doc says <b>bold</b> and closes with </html>",
        "reason": "user wrote <note>see attachment</note>",
    }
    repaired = llm._repair_tool_markup_leak(dict(data))
    assert repaired == data


def test_repair_handles_namespaced_parameter_tags() -> None:
    data = {
        "closure_state": (
            'open</ns:closure_state>\n<ns:parameter name="relevance_horizon">2026-07-27'
        ),
    }
    repaired = llm._repair_tool_markup_leak(data)
    assert repaired["closure_state"] == "open"
    assert repaired["relevance_horizon"] == "2026-07-27"


# ── Abnahmebefunde P1/P2 vom 11.09.2026 (Claude Fable 5.1) ──────────────────


def test_repair_keeps_free_text_that_quotes_its_own_tag_name() -> None:
    """P1: ein Freitextfeld, das ein Dokument mit gleichnamigem Element zitiert,
    darf NICHT abgeschnitten werden.

    Vorher galt ``</{key}>`` allein als Verschmutzung. Ein ``summary``, das
    einen Atom-Feed zitiert, verlor damit alles ab ``</summary>`` — stiller
    Datenverlust in genau den Feldern, die per Entwurf Freitext sind.
    """
    data = {
        "summary": "Der Feed sagt <summary>Hallo Welt</summary> und endet hier.",
        "title": "Seite <title>Startseite</title> geprueft",
        "description": "RSS: <description>Angebot</description> uebernommen",
        "label": "Feld <label>Name</label> umbenannt",
    }
    assert llm._repair_tool_markup_leak(dict(data)) == data


def test_repair_still_catches_the_measured_production_shapes() -> None:
    """Gegenprobe zu P1: die Verengung darf die echten Faelle nicht verlieren.

    Gemessen am 11.09.2026 ueber alle 82 verschmutzten
    ``event_temporal.closure_state``-Zeilen eines echten Betreiber-Vaults: auf
    das eigene Closing-Tag folgt in 22 Faellen ``<parameter``, in 60 ein
    Rahmen-Tag, in 0 das Stringende. Beide Formen muessen repariert werden.
    """
    mit_parameter = {
        "closure_state": 'open</closure_state>\n<parameter name="relevance_horizon">2026-07-27'
    }
    geheilt = llm._repair_tool_markup_leak(mit_parameter)
    assert geheilt["closure_state"] == "open"
    assert geheilt["relevance_horizon"] == "2026-07-27"

    mit_rahmen = {"closure_state": "fulfilled</closure_state>\n</parameter>"}
    assert llm._repair_tool_markup_leak(mit_rahmen)["closure_state"] == "fulfilled"

    nur_rahmen = {"reason": "weil</invoke>"}
    assert llm._repair_tool_markup_leak(nur_rahmen)["reason"] == "weil"


def test_repair_cuts_at_the_leak_not_at_the_first_inner_tag() -> None:
    """P2: Erkennung und Schnitt muessen dieselbe Marke benutzen.

    Vorher wurde nach erkannter Verschmutzung am ersten BELIEBIGEN Closing-Tag
    geschnitten, also mitten im legitimen Zitat.
    """
    data = {
        "summary": (
            'user wrote <b>bold</b> notes here</summary>\n<parameter name="reason">weil</parameter>'
        ),
        "reason": None,
    }
    geheilt = llm._repair_tool_markup_leak(data)
    assert geheilt["summary"] == "user wrote <b>bold</b> notes here"
    assert geheilt["reason"] == "weil"


def test_repair_rehomes_only_into_declared_schema_keys() -> None:
    """P2: ein zitiertes ``<parameter>``-Fragment darf keinen Schluessel
    erfinden, den das Werkzeug nie deklariert hat."""
    nutzlast = {
        "summary": 'x</summary>\n<parameter name="erfunden">boese</parameter>',
    }
    eng = llm._repair_tool_markup_leak(
        dict(nutzlast), allowed_keys=frozenset({"summary", "reason"})
    )
    assert eng["summary"] == "x"
    assert "erfunden" not in eng

    # Ohne Angabe bleibt das alte, unbeschraenkte Verhalten.
    offen = llm._repair_tool_markup_leak(dict(nutzlast))
    assert offen["erfunden"] == "boese"
