# Regressionsvorlage für Z2 (Quellenprüfung gehärtet)

`living_syntheses.py` hier ist der **eingefrorene Stand VOR** dem Z2-Paket vom
09.09.2026. Er hat die Lücke absichtlich noch: die Quellenprüfung akzeptierte
`True`, `'1'`, `1.0` und `' 2 '` als Quellennummer, weil `isinstance(True, int)`
wahr ist.

`tests/test_z2_quellenpruefung.py` lädt diese Datei als eigenes Modul und nutzt
sie für zwei Zwecke:

1. **Gleichlauf:** gültige `key_points` müssen sich im gehärteten Stand genau so
   verhalten wie vorher (15 parametrisierte Fälle).
2. **Kanarienvogel:** die Vorlage *muss* den Fehler noch haben. Wäre sie
   gepatcht, würde der Test nicht mehr beweisen, dass Z2 etwas repariert.

**Nicht bearbeiten.** Diese Datei wird nie importiert oder ausgeführt, außer
durch den Test unter dem privaten Modulnamen
`afair.agents._z2_preimage_living_syntheses`.

Warum sie hier fehlte: beim Einspielen von Z2 am 09.09. wurden die Tests nach
`tests/` kopiert, das PREIMAGE aber nicht. Die 15 Tests übersprangen sich
deshalb stillschweigend — sichtbar erst im Gesamtlauf am 11.09.2026.
