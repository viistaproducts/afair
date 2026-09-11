"""Z1 — Zeitzonen-Korrektheit des Cold-Path-Cooldown-Tors.

Live-Befund 2026-09-09 06:36 CEST: die Abo-Bruecke laeuft auf dem HOST
(Europe/Vienna) und schreibt ``cooldown_bis`` als NACKTE lokale Wanduhrzeit.
afair laeuft im Container ohne ``TZ``, also in UTC, und vergleicht diesen
Wert naiv gegen die eigene Wanduhr. Der Container liegt damit dauerhaft
zwei Stunden (Winter: eine) hinter dem Schreiber — aus 45 Minuten Pause
werden 165, und alle sieben ``provider_in_cooldown``-Aufrufer parken mit.

Uhr-Injektion — bewusste Wahl:
  * Der ROTE Reproduktionstest MUSS durch ``provider_in_cooldown()``
    laufen, denn genau diese Funktion ist im Bestand falsch, und sie hat
    keine Naht: sie liest die Uhr ueber ``datetime.now()``. Die einzige
    Moeglichkeit, die Container-Sicht von aussen herzustellen, ist die
    Prozess-Zeitzone (``TZ`` + ``time.tzset()``). Das ist globaler Zustand,
    deshalb strikt in einem Kontextmanager mit Wiederherstellung.
  * Alle uebrigen Faelle fahren gegen den reinen Helfer
    ``_cooldown_active(raw, now=...)`` mit INJIZIERTER Uhr — kein globaler
    Zustand, kein tzset, deterministisch.

Die Testwerte sind relativ zum echten Jetzt gebildet, nicht fest verdrahtet.
Sie bleiben damit auch nach dem Sommerzeitwechsel gueltig: Europe/Vienna hat
ganzjaehrig einen positiven UTC-Offset (+01:00 / +02:00), der Fehler ist also
ganzjaehrig derselbe.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pytest

BRUECKE_TZ = ZoneInfo("Europe/Vienna")
"""Zeitzone des Hosts, auf dem die Abo-Bruecke laeuft (jarvis-mini)."""


# ── Testdoppel fuer den /health-Abruf ────────────────────────────────────


class _HealthResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def __enter__(self) -> "_HealthResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


def _patch_health(monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]) -> None:
    from afair.agents.extraction_retry import PROVIDER_HEALTH_ENV

    monkeypatch.setenv(PROVIDER_HEALTH_ENV, "http://provider.test/health")
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_args, **_kwargs: _HealthResponse(payload),
    )


@contextlib.contextmanager
def _reader_timezone(name: str):
    """Prozess-Zeitzone des LESERS setzen (simuliert den afair-Container)."""
    vorher = os.environ.get("TZ")
    os.environ["TZ"] = name
    time.tzset()
    try:
        yield
    finally:
        if vorher is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = vorher
        time.tzset()


def _bruecke_wanduhr(delta: timedelta) -> str:
    """Wert im ALTEN Format: nackte Wanduhrzeit des Bruecken-Hosts."""
    moment = datetime.now(tz=BRUECKE_TZ) + delta
    return moment.replace(tzinfo=None).isoformat()


def _bruecke_mit_offset(delta: timedelta) -> str:
    """Wert im NEUEN Format: dieselbe Wanduhrzeit mit ausdruecklichem Offset."""
    return (datetime.now(tz=BRUECKE_TZ) + delta).isoformat()


# ── 1. Der Fehler, aus Container-Sicht ───────────────────────────────────


def _schreiber_zone_bekannt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Einsatzbedingung fuer das ALTE Format: afair kennt die Schreiber-Zone.

    Ein nackter Zeitstempel traegt seine Zone nicht mit sich. Wer ihn richtig
    lesen will, muss sie von aussen wissen. Im Livebetrieb faellt das weg,
    sobald die gepatchte Bruecke am /health-Endpunkt offsetbehaftet ausgibt;
    fuer eine UNGEPATCHTE Bruecke ist ``AFAIR_PROVIDER_LOCAL_TZ=Europe/Vienna``
    im Container die Bedingung. Siehe BUILD_REPORT, Abschnitt Einsatz.
    """
    from afair.agents.extraction_retry import PROVIDER_LOCAL_TZ_ENV

    monkeypatch.setenv(PROVIDER_LOCAL_TZ_ENV, "Europe/Vienna")


def test_abgelaufener_alter_cooldown_gilt_im_container_faelschlich_als_aktiv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ROT im Bestand: Pause seit 10 Minuten vorbei, Container parkt weiter.

    Die Bruecke hat den Wert vor 10 Minuten als Wiener Wanduhrzeit abgelegt.
    Der Container steht in UTC, also 1-2 Stunden 'frueher' auf derselben
    nackten Skala — der naive Stringvergleich sagt 'noch in Pause'.
    """
    from afair.agents.extraction_retry import provider_in_cooldown

    _schreiber_zone_bekannt(monkeypatch)
    _patch_health(monkeypatch, {"cooldown_bis": _bruecke_wanduhr(timedelta(minutes=-10))})
    with _reader_timezone("UTC"):
        assert provider_in_cooldown() is False


def test_laufender_alter_cooldown_bleibt_im_container_aktiv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gegenprobe: eine echt laufende Pause darf nicht wegfallen."""
    from afair.agents.extraction_retry import provider_in_cooldown

    _schreiber_zone_bekannt(monkeypatch)
    _patch_health(monkeypatch, {"cooldown_bis": _bruecke_wanduhr(timedelta(minutes=+10))})
    with _reader_timezone("UTC"):
        assert provider_in_cooldown() is True


def test_alter_wert_bleibt_fuer_leser_in_derselben_zone_richtig(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-seitige Leser (Bruecke selbst, coldpath_regler) duerfen nicht kippen."""
    from afair.agents.extraction_retry import provider_in_cooldown

    _patch_health(monkeypatch, {"cooldown_bis": _bruecke_wanduhr(timedelta(minutes=-10))})
    with _reader_timezone("Europe/Vienna"):
        assert provider_in_cooldown() is False

    _patch_health(monkeypatch, {"cooldown_bis": _bruecke_wanduhr(timedelta(minutes=+10))})
    with _reader_timezone("Europe/Vienna"):
        assert provider_in_cooldown() is True


# ── 2. Neues Format mit ausdruecklichem Offset ───────────────────────────


@pytest.mark.parametrize("leser_zone", ["UTC", "Europe/Vienna", "Pacific/Kiritimati", "Pacific/Midway"])
def test_offsetbehafteter_cooldown_wird_aus_jeder_zone_gleich_gelesen(
    monkeypatch: pytest.MonkeyPatch, leser_zone: str
) -> None:
    """Ein Wert mit Offset ist absolut — jeder Leser muss dasselbe sehen."""
    from afair.agents.extraction_retry import provider_in_cooldown

    _patch_health(monkeypatch, {"cooldown_bis": _bruecke_mit_offset(timedelta(minutes=+10))})
    with _reader_timezone(leser_zone):
        assert provider_in_cooldown() is True

    _patch_health(monkeypatch, {"cooldown_bis": _bruecke_mit_offset(timedelta(minutes=-10))})
    with _reader_timezone(leser_zone):
        assert provider_in_cooldown() is False


# ── 3. Reiner Helfer, Uhr injiziert (kein globaler Zustand) ──────────────


def _jetzt(text: str) -> datetime:
    return datetime.fromisoformat(text)


def test_helfer_vergleicht_offsetwerte_absolut() -> None:
    from afair.agents.extraction_retry import _cooldown_active

    now = _jetzt("2026-09-09T04:38:45+00:00")
    assert _cooldown_active("2026-09-09T05:30:10.952366+02:00", now=now) is False
    assert _cooldown_active("2026-09-09T07:30:10.952366+02:00", now=now) is True


def test_helfer_akzeptiert_z_suffix() -> None:
    from afair.agents.extraction_retry import _cooldown_active

    now = _jetzt("2026-09-09T04:38:45+00:00")
    assert _cooldown_active("2026-09-09T05:30:10Z", now=now) is True
    assert _cooldown_active("2026-09-09T03:30:10Z", now=now) is False


def test_helfer_akzeptiert_werte_ohne_mikrosekunden() -> None:
    from afair.agents.extraction_retry import _cooldown_active

    now = _jetzt("2026-09-09T04:38:45+00:00")
    assert _cooldown_active("2026-09-09T05:30:10+00:00", now=now) is True


def test_helfer_deutet_nackte_werte_in_der_bruecken_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rueckfall: nackter Wert + konfigurierte Schreiber-Zone = korrekt.

    05:30:10 Wiener Wanduhr == 03:30:10 UTC. Der Leser steht auf 04:38 UTC,
    die Pause ist also seit 68 Minuten vorbei — genau der Livefall.
    """
    from afair.agents.extraction_retry import PROVIDER_LOCAL_TZ_ENV, _cooldown_active

    monkeypatch.setenv(PROVIDER_LOCAL_TZ_ENV, "Europe/Vienna")
    now = _jetzt("2026-09-09T04:38:45+00:00")
    assert _cooldown_active("2026-09-09T05:30:10.952366", now=now) is False
    assert _cooldown_active("2026-09-09T07:30:10.952366", now=now) is True


def test_helfer_faellt_ohne_konfiguration_auf_leser_ortszeit_zurueck() -> None:
    """Ohne gesetzte Schreiber-Zone bleibt das Verhalten wie bisher.

    Das ist bewusst kein UTC-Kurzschluss: nackte Werte werden als
    ORTSZEIT gedeutet. Fuer einen Leser in derselben Zone wie der
    Schreiber ist das exakt richtig, und genau so war es vor Z1.
    """
    from afair.agents.extraction_retry import PROVIDER_LOCAL_TZ_ENV, _cooldown_active

    assert os.environ.get(PROVIDER_LOCAL_TZ_ENV) is None
    with _reader_timezone("Europe/Vienna"):
        now = datetime.now(tz=BRUECKE_TZ)
        spaeter = (now + timedelta(minutes=10)).replace(tzinfo=None).isoformat()
        frueher = (now - timedelta(minutes=10)).replace(tzinfo=None).isoformat()
        assert _cooldown_active(spaeter, now=now) is True
        assert _cooldown_active(frueher, now=now) is False


def test_helfer_deutet_unbekannte_zone_nicht_als_utc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Muell in der Zonen-Variable darf nicht still zu UTC werden.

    Die ABGELAUFENE Richtung ist die einzige, die hier etwas belegt.
    Wuerde die unbekannte Zone still zu UTC, laege eine als Ortszeit
    gemeinte Frist zwei Stunden spaeter und damit erst recht in der
    Zukunft -- der Wert ``spaeter`` bliebe also auch dann True und
    faengt die Regression nicht. Nur ``frueher`` unterscheidet:
    korrekt gedeutet ist die Pause vorbei (False), still zu UTC
    gedeutet waere sie noch aktiv (True), und das ist exakt der
    Z1-Fehler. Befund P1 der unabhaengigen Abnahme, Runde 1.
    """
    from afair.agents.extraction_retry import PROVIDER_LOCAL_TZ_ENV, _cooldown_active

    monkeypatch.setenv(PROVIDER_LOCAL_TZ_ENV, "Mittelerde/Auenland")
    with _reader_timezone("Europe/Vienna"):
        now = datetime.now(tz=BRUECKE_TZ)
        spaeter = (now + timedelta(minutes=10)).replace(tzinfo=None).isoformat()
        frueher = (now - timedelta(minutes=10)).replace(tzinfo=None).isoformat()
        assert _cooldown_active(spaeter, now=now) is True
        assert _cooldown_active(frueher, now=now) is False


def test_helfer_loest_sommerzeitende_deterministisch_auf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-10-25 02:30 gibt es in Wien zweimal. fold=0 = die erste (CEST).

    Damit ist die Pause im schlimmsten Fall eine Stunde zu KURZ, nie zu lang;
    zu lang war genau der Livefehler.
    """
    from afair.agents.extraction_retry import (
        PROVIDER_LOCAL_TZ_ENV,
        _parse_cooldown_deadline,
    )

    monkeypatch.setenv(PROVIDER_LOCAL_TZ_ENV, "Europe/Vienna")
    frist = _parse_cooldown_deadline("2026-10-25T02:30:00")
    assert frist is not None
    assert frist.utcoffset() == timedelta(hours=2)
    assert frist.astimezone(timezone.utc).hour == 0


# ── 4. Fail-open: der Haken darf den Worker nie parken ───────────────────


@pytest.mark.parametrize(
    "wert",
    [None, "", "   ", "morgen frueh", 12345, [], {}, "2026-13-45T99:99:99", "T+02:00"],
)
def test_unlesbarer_wert_bleibt_fail_open(wert: object) -> None:
    from afair.agents.extraction_retry import _cooldown_active

    assert _cooldown_active(wert, now=_jetzt("2026-09-09T04:38:45+00:00")) is False


@pytest.mark.parametrize("wert", [None, "", "morgen frueh", 12345])
def test_unlesbarer_wert_parkt_den_worker_nicht(
    monkeypatch: pytest.MonkeyPatch, wert: object
) -> None:
    from afair.agents.extraction_retry import provider_in_cooldown

    _patch_health(monkeypatch, {"cooldown_bis": wert})
    with _reader_timezone("UTC"):
        assert provider_in_cooldown() is False


def test_ressourcen_gate_bleibt_vorrangig(monkeypatch: pytest.MonkeyPatch) -> None:
    """Z1 darf die 2026-08 Ressourcen-Admission nicht verdraengen."""
    from afair.agents.extraction_retry import provider_in_cooldown

    _patch_health(
        monkeypatch,
        {
            "cooldown_bis": _bruecke_mit_offset(timedelta(minutes=-10)),
            "resource_admission": {"allowed": False},
        },
    )
    with _reader_timezone("UTC"):
        assert provider_in_cooldown() is True
