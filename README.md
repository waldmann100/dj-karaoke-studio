<img src="symbol.png" width="120" alt="">

# DJ Karaoke Studio

**Deutsch** | [English](README.en.md)

Karaoke für DJs: DJ Karaoke Studio erkennt den Text deiner Songs mit einer Zeit für jedes Wort und zeigt ihn auf dem Beamer an, passend zu dem Track, der gerade auf dem Pioneer-Player läuft. Pitch, Pause und Sprünge macht der Text mit.

- Trennt Gesang und Musik und legt eine Instrumentalspur an
- Erkennt den Text oder passt einen vorhandenen Text an den Gesang an
- Editor für Wörter und Zeiten mit Zeitleiste und „Einklopfen“
- Vergleich mit dem Originaltext, auch bei Remixen
- Beamer-Anzeige mit Wort-für-Wort-Einfärbung und eigenem Hintergrundbild
- Läuft komplett auf deinem Mac, nach der Einrichtung auch offline

## Voraussetzungen

- Mac mit Apple-Chip (M1 oder neuer)
- Etwa 10 GB freier Speicher
- Für die Live-Anzeige: ein Player mit Pro DJ Link (entwickelt für den Pioneer XDJ-1000MK2), ein LAN-Kabel und **[Beat Link Trigger](https://github.com/Deep-Symmetry/beat-link-trigger)**

Beat Link Trigger ist ein eigenständiges, kostenloses Programm von Deep Symmetry. Es liest Titel und Position vom Player. DJ Karaoke Studio enthält es nicht, du lädst es dort herunter: [Downloads](https://github.com/Deep-Symmetry/beat-link-trigger/releases) · [Handbuch (englisch)](https://blt-guide.deepsymmetry.org/)

## Installieren

Öffne das Terminal und gib nacheinander ein:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```
~/.local/bin/uv run https://raw.githubusercontent.com/waldmann100/dj-karaoke-studio/main/karaoke_studio.py --installieren
```

Alles landet im Ordner `DJ Karaoke Studio` in deinem Benutzerordner:

| Ordner | Inhalt |
|---|---|
| DJ Karaoke Studio (App) | zum Starten per Doppelklick |
| Songs | Texte, Zeiten, Gesang und Instrumental |
| Modelle | KI-Modelle, werden beim ersten Song geladen |
| Programm | Programm, Python, Bibliotheken, Protokoll |

Verschieb oder benenne den Ordner nicht um. Zum Entfernen löschst du ihn, sichere vorher `Songs`.

## Songs vorbereiten

1. Zieh Audiodateien in das Feld links oben. Nimm genau die Datei, die auch auf dem USB-Stick ist.
2. Hast du den Text schon, füg ihn gleich mit ein.
3. Klick den fertigen Song an und verbessere Wörter und Zeiten. Alles wird automatisch gespeichert.

| Aktion | So geht es |
|---|---|
| Wort ändern | in die Zeile klicken und tippen |
| Zeile teilen | Enter |
| Zeilen verbinden | Rücktaste am Zeilenanfang |
| Zeit ändern | Wort in der Zeitleiste ziehen, am Rand ziehen ändert die Länge |
| Zeiten einklopfen | bei jedem Wort die Leertaste drücken, Esc beendet |
| Tonspur umschalten | **Original**, **Gesang** oder **Instrumental** anklicken, oder Taste O, G, I |
| Tonspuren im Finder zeigen | **Ordner öffnen** |
| Gestrichelte Zeile | Gesang ohne Text: **Einfügen** legt dort eine Zeile an |
| Durchgestrichene Zeile | steht im Text, wird aber nicht gesungen, erscheint nicht auf dem Beamer |
| Zeit prüfen | Zeile war nicht sicher zu finden: anhören, bei Bedarf einklopfen |
| Mit Original vergleichen | Originaltext einfügen und Abweichungen einzeln übernehmen |

Der Titel in DJ Karaoke Studio muss dem Titel in rekordbox entsprechen. Eine Tempozahl am Anfang („120 …“) stört nicht.

## Live mit dem Player

1. Analysiere die Tracks in rekordbox und exportiere sie auf den USB-Stick.
2. Verbinde Player und Mac per LAN-Kabel, bei mehreren Playern über einen Switch.
3. **Beende rekordbox**, sonst stören sich die Programme.
4. Starte Beat Link Trigger und wähle **Network → OBS Overlay Web Server**. Lass den Port auf 17081 und setz das Häkchen bei **Run**.
5. Klick in DJ Karaoke Studio auf **Anzeige für Beamer öffnen**, zieh das Fenster auf den Beamer und drück **F**.

| Taste | Funktion |
|---|---|
| F / Esc | Vollbild an / aus |
| → / ← | Text früher / später (0,05 s) |
| 1–4 | festen Player anzeigen |
| A | Player automatisch wählen |
| I | Statusfeld ein/aus |

## Aktualisieren

Klick unten links auf den Statuspunkt und dann auf **Nach Updates suchen**. Songs und Texte bleiben erhalten. Oder führ den Installationsbefehl noch einmal aus.

## Wenn etwas nicht klappt

- **Der erste Song dauert lange:** Die KI-Modelle werden geladen.
- **Statuspunkt gelb:** Ein Song hängt vermutlich. Abbrechen und neu versuchen.
- **XDJ nicht verbunden:** Ist das Häkchen bei „Run“ gesetzt? Nach jedem Neustart von Beat Link Trigger musst du es neu setzen.
- **Kein Text zum Track:** Titel vergleichen. Die Länge darf höchstens 3 Sekunden abweichen.
- **Fehler melden:** Statuspunkt → **Bericht kopieren**.

## Rechte an Songs und Texten

Dieses Projekt enthält keine Songs und keine Songtexte. Für öffentliche Aufführungen und das Einblenden von Texten können Genehmigungen nötig sein, zum Beispiel von der GEMA oder den Musikverlagen.

## Verwendete Projekte

[Beat Link Trigger](https://github.com/Deep-Symmetry/beat-link-trigger) (separat zu installieren) · [Whisper](https://github.com/openai/whisper) · [stable-ts](https://github.com/jianfch/stable-ts) · [Demucs](https://github.com/facebookresearch/demucs) · [pywebview](https://github.com/r0x0r/pywebview) · [uv](https://github.com/astral-sh/uv)

DJ Karaoke Studio ist ein unabhängiges Projekt und steht in keiner Verbindung zu Pioneer DJ / AlphaTheta oder Deep Symmetry.

## Lizenz

[MIT](LICENSE)
