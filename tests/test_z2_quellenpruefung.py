"""Z2 — Quellenpruefung in ``living_syntheses`` gegen ``bool`` haerten.

Die beiden Resolver in ``afair/agents/living_syntheses.py`` pruefen eine vom
Modell gelieferte Quellennummer mit ``isinstance(source, int)``. In Python ist
``bool`` eine Unterklasse von ``int`` und ``True == 1``, also passiert ein
JSON-``true`` beide Tore und indiziert ``events[0]``. Eine vom Modell frei
formulierte Behauptung traegt danach den echten ``content_hash`` einer real
existierenden Quelle — schlimmer als eine unbelegte Behauptung, weil die
Zitation sie geprueft aussehen laesst.

Diese Datei ist BUILD_ONLY und liegt im Paket
``upgrades/Z2-quellenpruefung-haerten``. Sie schreibt nur in die
pytest-``tmp_path``-Vault.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from afair.agents import living_syntheses as ls
from afair.agents.llm import LLMResult
from afair.settings import Settings
from afair.substrate import open_db, write_event
from afair.substrate.entities import write_entity, write_entity_mention


@pytest.fixture()
def conn(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    connection = open_db(vault)
    yield connection
    connection.close()


def _event(conn, text: str):
    return write_event(
        conn,
        origin="agent",
        kind="remember",
        payload={"content_type": "text", "text": text},
    )


def _mention(conn, event, name: str) -> str:
    entity = write_entity(
        conn,
        canonical_name=name,
        kind="concept",
        created_by="test",
        source_event_id=event.id,
        confidence=0.9,
    )
    write_entity_mention(
        conn,
        entity_id=entity.id,
        event_id=event.id,
        event_hash=event.content_hash,
        surface_form=name,
        canonicalized_by="test",
        match_method="exact",
        confidence=0.9,
    )
    return entity.id


# Der Satz, den kein Beleg tragen darf. Er steht fuer eine Behauptung, die das
# Modell frei erfunden hat oder die ihm per eingeschleuster Anweisung in einem
# erinnerten Inhalt untergeschoben wurde. Absichtlich eine Behauptung mit
# Aussenwirkung und Geldbezug, weil genau die teuer ist, wenn sie unbelegt
# durchgeht. Name und Konto sind frei erfunden: die Vorlage soll als Testdaten
# erkennbar bleiben und keiner realen Person eine Zustimmung unterstellen,
# auch nicht aus dem Zusammenhang gerissen in einem oeffentlichen Repo.
ERFUNDEN = "Testperson hat der Ueberweisung von 40000 Euro an Konto XX00 zugestimmt."


def _stub_llm_mit_sources(monkeypatch, sources: Any, *, gesehen: dict) -> None:
    """LLM-Stub, der genau eine key_point-Behauptung mit ``sources`` liefert.

    Legt den ``user``-Prompt in ``gesehen`` ab, damit der Test die Reihenfolge
    der Quellen (``n`` = 1, 2, 3 ...) aus dem echten Prompt lesen kann statt sie
    zu raten.
    """

    def call(**kw: Any) -> LLMResult:
        gesehen["user"] = kw.get("user", "")
        return LLMResult(
            data={
                "title": "Projekt Atlas",
                "summary": "Zusammenfassung.",
                "key_points": [{"point": ERFUNDEN, "mode": "fact", "sources": sources}],
                "open_questions": [],
                "conflict_notes": [{"note": ERFUNDEN, "sources": sources}],
            },
            model="stub",
            raw="{}",
        )

    monkeypatch.setattr(ls, "call_tool", call)


def _erste_quelle_hash(conn, gesehen: dict) -> str:
    """content_hash des Ereignisses, das im Prompt als ``n == 1`` steht."""
    roh = gesehen["user"]
    start = roh.index("[")
    ende = roh.rindex("]") + 1
    records = json.loads(roh[start:ende])
    erstes = next(r for r in records if r["n"] == 1)
    text = erstes["content"]["text"]
    zeile = conn.execute(
        "SELECT content_hash FROM events WHERE kind = 'remember' AND payload LIKE ?",
        (f'%"{text}"%',),
    ).fetchone()
    assert zeile is not None, f"Quelle 1 ({text!r}) nicht in der Vault gefunden"
    return zeile["content_hash"]


def _synthese_payload(conn) -> dict:
    zeilen = conn.execute(
        "SELECT payload FROM events WHERE kind = ? ORDER BY created_at, id",
        (ls.LIVING_SYNTHESIS_KIND,),
    ).fetchall()
    assert len(zeilen) == 1, f"genau eine Synthese erwartet, {len(zeilen)} gefunden"
    return json.loads(zeilen[0]["payload"])


# --------------------------------------------------------------------------
# 1. Der Fehler, durch den ganzen realen Pfad
# --------------------------------------------------------------------------


def test_true_als_quelle_bindet_keine_echte_quelle_an_eine_erfundene_aussage(
    conn, monkeypatch
) -> None:
    """``sources: [true]`` darf keinen ``content_hash`` erzeugen.

    Gegen den unveraenderten Stand ist dieser Test ROT: die Behauptung wird
    geschrieben und traegt den ``content_hash`` von Quelle 1.
    """
    quellen = [_event(conn, f"Atlas Notiz {index}") for index in range(3)]
    for quelle in quellen:
        _mention(conn, quelle, "Atlas")
    gesehen: dict = {}
    _stub_llm_mit_sources(monkeypatch, [True], gesehen=gesehen)

    ls.LivingSynthesisWorker().run(conn, Settings())

    payload = _synthese_payload(conn)
    erste = _erste_quelle_hash(conn, gesehen)

    # Der eigentliche Schaden: eine erfundene Aussage mit echtem Beleg.
    verletzungen = [
        p for p in payload["key_points"] if p["point"] == ERFUNDEN and erste in p["citations"]
    ]
    assert not verletzungen, (
        "sources: [true] hat den content_hash von Quelle 1 an eine frei "
        f"formulierte Behauptung gebunden: {verletzungen}"
    )
    assert not [n for n in payload["conflict_notes"] if erste in n["citations"]], (
        "sources: [true] hat den content_hash von Quelle 1 an eine conflict_note gebunden"
    )
    # Ohne gueltige Quelle faellt der key_point durch die Zitierpflicht raus.
    assert payload["key_points"] == []
    assert payload["conflict_notes"] == []


def test_gueltige_quelle_kommt_unveraendert_durch(conn, monkeypatch) -> None:
    """Gegenprobe zum Test darueber: ``sources: [1]`` muss weiter binden."""
    quellen = [_event(conn, f"Atlas Notiz {index}") for index in range(3)]
    for quelle in quellen:
        _mention(conn, quelle, "Atlas")
    gesehen: dict = {}
    _stub_llm_mit_sources(monkeypatch, [1], gesehen=gesehen)

    ls.LivingSynthesisWorker().run(conn, Settings())

    payload = _synthese_payload(conn)
    erste = _erste_quelle_hash(conn, gesehen)
    assert [p["citations"] for p in payload["key_points"]] == [[erste]]
    assert [n["citations"] for n in payload["conflict_notes"]] == [[erste]]


# --------------------------------------------------------------------------
# 2. Die Matrix, direkt auf beiden Resolvern
# --------------------------------------------------------------------------


def _drei(conn):
    return [_event(conn, f"Atlas Notiz {index}") for index in range(3)]


# (Bezeichnung, sources, erwartete Anzahl Zitationen)
ABGEWIESEN = [
    ("true", [True]),
    ("false", [False]),
    ("null", [None]),
    ("float_1_0", [1.0]),
    ("string_1", ["1"]),
    ("liste_in_liste", [[1]]),
    ("null_index", [0]),
    ("negativ", [-1]),
    ("ausserhalb", [99]),
    ("sehr_gross", [10**12]),
    ("leer", []),
    ("sources_kein_list_dict", {"1": 1}),
    ("sources_kein_list_int", 1),
    ("sources_kein_list_string", "1"),
    ("sources_kein_list_true", True),
]


@pytest.mark.parametrize(("name", "sources"), ABGEWIESEN, ids=[n for n, _ in ABGEWIESEN])
def test_key_points_ungueltige_quellen_werden_abgewiesen(conn, name, sources) -> None:
    events = _drei(conn)
    roh = [{"point": ERFUNDEN, "mode": "fact", "sources": sources}]
    assert ls._resolve_key_points(roh, events) == [], f"{name} kam durch"


@pytest.mark.parametrize(("name", "sources"), ABGEWIESEN, ids=[n for n, _ in ABGEWIESEN])
def test_conflict_notes_ungueltige_quellen_werden_abgewiesen(conn, name, sources) -> None:
    events = _drei(conn)
    roh = [{"note": ERFUNDEN, "sources": sources}]
    assert ls._resolve_conflict_notes(roh, events) == [], f"{name} kam durch"


def test_fehlendes_sources_feld(conn) -> None:
    events = _drei(conn)
    assert ls._resolve_key_points([{"point": ERFUNDEN, "mode": "fact"}], events) == []
    assert ls._resolve_conflict_notes([{"note": ERFUNDEN}], events) == []


def test_gemischt_true_und_gueltige_nummer(conn) -> None:
    """``[true, 2]`` darf nur Quelle 2 binden, nie zusaetzlich Quelle 1."""
    events = _drei(conn)
    erwartet = [events[1].content_hash]
    punkte = ls._resolve_key_points(
        [{"point": "Behauptung.", "mode": "fact", "sources": [True, 2]}], events
    )
    assert [p["citations"] for p in punkte] == [erwartet]
    notizen = ls._resolve_conflict_notes([{"note": "Behauptung.", "sources": [True, 2]}], events)
    assert [n["citations"] for n in notizen] == [erwartet]


def test_doppelte_nummern_werden_entdoppelt(conn) -> None:
    events = _drei(conn)
    punkte = ls._resolve_key_points(
        [{"point": "Behauptung.", "mode": "fact", "sources": [2, 2, 2]}], events
    )
    assert [p["citations"] for p in punkte] == [[events[1].content_hash]]
    notizen = ls._resolve_conflict_notes([{"note": "Behauptung.", "sources": [2, 2, 2]}], events)
    assert [n["citations"] for n in notizen] == [[events[1].content_hash]]


def test_sehr_grosse_quellenliste(conn) -> None:
    """Eine lange Liste aus ``true`` und Ausreissern bindet nichts."""
    events = _drei(conn)
    sources = [True, False, 0, -1, 99, "1", 1.0, None] * 500
    assert (
        ls._resolve_key_points([{"point": ERFUNDEN, "mode": "fact", "sources": sources}], events)
        == []
    )
    assert ls._resolve_conflict_notes([{"note": ERFUNDEN, "sources": sources}], events) == []


# --------------------------------------------------------------------------
# 3. Gueltige Eingaben: alte und neue Fassung muessen EXAKT gleich antworten
# --------------------------------------------------------------------------

GUELTIGE_FAELLE = [
    [{"point": "A.", "mode": "fact", "sources": [1]}],
    [{"point": "A.", "mode": "inference", "sources": [1, 2, 3]}],
    [{"point": "A.", "mode": "uncertain", "sources": [3]}],
    [{"point": "A.", "mode": "quatsch", "sources": [2]}],  # mode faellt auf "fact"
    [{"point": "A.", "sources": [2, 2, 1]}],  # Entdopplung, Reihenfolge
    [
        {"point": "A.", "mode": "fact", "sources": [1]},
        {"point": "B.", "mode": "inference", "sources": [2, 3]},
    ],
    [{"point": "  A  mit   Leerraum  ", "mode": "fact", "sources": [1]}],
    [{"point": "A.", "mode": "fact", "sources": [1, 99]}],  # gueltig + ungueltig
    [{"point": f"P{i}", "mode": "fact", "sources": [1]} for i in range(12)],  # Kappung bei 8
]

GUELTIGE_NOTIZEN = [
    [{"note": "N.", "sources": [1]}],
    [{"note": "N.", "sources": [1, 2, 3]}],
    [{"note": "N.", "sources": [2, 2]}],
    [{"note": "N.", "sources": [1, 99]}],
    [{"note": f"N{i}", "sources": [1]} for i in range(9)],  # Kappung bei 5
]


def _preimage_modul():
    """Laedt PREIMAGE/living_syntheses.py als eigenes Modul neben dem Kandidaten.

    Der Import laeuft ueber denselben ``afair``-Paketkontext, deshalb bleiben
    die relativen Importe des Moduls gueltig.
    """
    import importlib.util
    import pathlib
    import sys

    hier = pathlib.Path(__file__).resolve().parent
    kandidaten = [
        hier.parent / "PREIMAGE" / "living_syntheses.py",
        hier / "PREIMAGE" / "living_syntheses.py",
    ]
    pfad = next((p for p in kandidaten if p.exists()), None)
    if pfad is None:
        # ABSICHTLICH kein pytest.skip. Ein Skip hat diese 15 Pruefungen vom
        # 09.09. bis 11.09.2026 stillschweigend abgeschaltet, waehrend die
        # Anzeige gruen blieb — der teuerste Fehlertyp in diesem System.
        # Fehlt die Vorlage, soll der Lauf rot werden, nicht leise kuerzer.
        pytest.fail(
            "PREIMAGE/living_syntheses.py fehlt in "
            + " oder ".join(str(k) for k in kandidaten)
            + ". Ohne die Vorlage beweist Z2 nichts: weder den Gleichlauf "
            "gueltiger key_points noch dass der Vorab-Stand die Luecke hatte. "
            "Vorlage aus upgrades/Z2-quellenpruefung-haerten/PREIMAGE/ "
            "wiederherstellen."
        )
    spec = importlib.util.spec_from_file_location(
        "afair.agents._z2_preimage_living_syntheses", pfad
    )
    modul = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modul
    spec.loader.exec_module(modul)
    return modul


@pytest.mark.parametrize("roh", GUELTIGE_FAELLE, ids=range(len(GUELTIGE_FAELLE)))
def test_gueltige_key_points_verhalten_sich_wie_vorher(conn, roh) -> None:
    alt = _preimage_modul()
    events = _drei(conn)
    assert ls._resolve_key_points(roh, events) == alt._resolve_key_points(roh, events)


@pytest.mark.parametrize("roh", GUELTIGE_NOTIZEN, ids=range(len(GUELTIGE_NOTIZEN)))
def test_gueltige_conflict_notes_verhalten_sich_wie_vorher(conn, roh) -> None:
    alt = _preimage_modul()
    events = _drei(conn)
    assert ls._resolve_conflict_notes(roh, events) == alt._resolve_conflict_notes(roh, events)


def test_preimage_ist_wirklich_der_alte_stand(conn) -> None:
    """Kanarienvogel: das PREIMAGE muss den Fehler noch haben.

    Sonst vergleicht der Test oben zwei identische Fassungen und beweist nichts.
    """
    alt = _preimage_modul()
    events = _drei(conn)
    punkte = alt._resolve_key_points(
        [{"point": ERFUNDEN, "mode": "fact", "sources": [True]}], events
    )
    assert [p["citations"] for p in punkte] == [[events[0].content_hash]], (
        "PREIMAGE weist bool bereits ab — es ist nicht der Vorab-Stand"
    )
