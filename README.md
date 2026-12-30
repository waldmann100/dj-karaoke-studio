<img src="symbol.png" width="120" alt="">

# DJ Karaoke Studio

**Deutsch** | [English](README.en.md)

Karaoke für DJs: DJ Karaoke Studio erkennt den Text deiner Songs mit einer Zeit für jedes Wort und zeigt ihn auf dem Beamer an, passend zu dem Track, der gerade auf dem Pioneer-Player läuft. Pitch, Pause und Sprünge macht der Text mit.

<a href="https://github.com/waldmann100/dj-karaoke-studio/releases/latest/download/DJ-Karaoke-Studio-Mac.pkg"><img src="bilder/mac-de.svg" height="64" alt="Download für Mac"></a> <a href="https://github.com/waldmann100/dj-karaoke-studio/releases/latest/download/DJ-Karaoke-Studio-Windows.exe"><img src="bilder/windows-de.svg" height="64" alt="Download für Windows"></a>

[Installationshinweise](#installieren) · [Alle Versionen](https://github.com/waldmann100/dj-karaoke-studio/releases)

![Beamer-Anzeige: das gesungene Wort wird eingefärbt](bilder/anzeige.png)

![Editor mit Zeitleiste, Tonspuren und Hinweisen auf fehlenden Text](bilder/editor.png)

![Beamer-Steuerung im Hauptfenster](bilder/beamer.png)

- Trennt Gesang und Musik, auf Wunsch auch Hauptstimme und Chor, und legt alle Tonspuren als Dateien ab
- Erkennt den Text oder passt einen vorhandenen Text an den Gesang an
- Editor für Wörter und Zeiten mit Zeitleiste und „Einklopfen“
- Vergleich mit dem Originaltext, auch bei Remixen: zeigt fehlende und nicht gesungene Zeilen
- Modi „Schnell“ und „Genau“, letzterer mit lautgenauen Wortanfängen
- Beamer-Anzeige mit Wort-für-Wort-Einfärbung, eigenen Farben und Hintergrundbild
- Karaoke auch ohne DJ-Player: Der Computer spielt das Instrumental ab
- Für Mac und Windows, läuft komplett auf deinem Rechner, nach der Einrichtung auch offline

## Neu in Version 3.1

- Eigener Bereich **Beamer** im Hauptfenster: Vorschau, Quelle, Tonspur, Farben, Hintergrund. Das Beamer-Fenster zeigt nur noch Text und Bild
- Karaoke direkt vom Computer mit dem Instrumental, auch ohne XDJ
- Gehaltene Töne bleiben so lange eingefärbt, wie sie gesungen werden
- Findet mehr Stellen ohne Text und Zeilen, die nur der Chor singt
- Das exportierte Instrumental wird am XDJ dem richtigen Text zugeordnet

**Version 3.0:** Installationsprogramme für Mac und Windows, Modus „Genau“, Hauptstimme und Chor als eigene Tonspuren.

## Voraussetzungen

- Mac mit Apple-Chip (M1 oder neuer) oder PC mit Windows 10/11 (64 Bit)
- Etwa 6 GB freier Speicher, mit „Genau“ und Chor-Trennung etwa 15 GB
- Für die Live-Anzeige: ein Player mit Pro DJ Link (entwickelt für den Pioneer XDJ-1000MK2), ein LAN-Kabel und **[Beat Link Trigger](https://github.com/Deep-Symmetry/beat-link-trigger)**

Beat Link Trigger ist ein eigenständiges, kostenloses Programm von Deep Symmetry. Es liest Titel und Position vom Player. DJ Karaoke Studio enthält es nicht, du lädst es dort herunter: [Downloads](https://github.com/Deep-Symmetry/beat-link-trigger/releases) · [Handbuch (englisch)](https://blt-guide.deepsymmetry.org/)

## Installieren

Lade die Datei für **[Mac](https://github.com/waldmann100/dj-karaoke-studio/releases/latest/download/DJ-Karaoke-Studio-Mac.pkg)** oder **[Windows](https://github.com/waldmann100/dj-karaoke-studio/releases/latest/download/DJ-Karaoke-Studio-Windows.exe)** herunter und öffne sie.

Die Programme sind nicht kostenpflichtig signiert, deshalb erscheint beim ersten Öffnen eine Warnung:

- **Mac:** Datei doppelklicken und die Meldung schließen. Dann **Systemeinstellungen → Datenschutz & Sicherheit** öffnen, ganz unten auf **Dennoch öffnen** klicken.
- **Windows:** Auf **Weitere Informationen** und dann auf **Trotzdem ausführen** klicken.

Alles landet im Ordner `DJ Karaoke Studio` in deinem Benutzerordner. Ältere Versionen werden übernommen, Songs und Modelle bleiben erhalten.

| Ordner | Inhalt |
|---|---|
| Songs | Texte, Zeiten und Tonspuren |
| Modelle | KI-Modelle, werden beim ersten Song geladen |
| Programm | Programm, Python, Bibliotheken, Protokoll |

Auf dem Mac startest du die App in diesem Ordner, unter Windows über das Startmenü oder das Desktop-Symbol.

<details><summary>Mac: Installation über das Terminal</summary>

```
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv run https://raw.githubusercontent.com/waldmann100/dj-karaoke-studio/main/karaoke_studio.py --installieren
```
</details>

## Deinstallieren

- **Mac:** im Ordner `DJ Karaoke Studio` die App **DJ Karaoke Studio deinstallieren** öffnen.
- **Windows:** Einstellungen → Apps → DJ Karaoke Studio → Deinstallieren.

Du wirst gefragt, ob deine Songs erhalten bleiben sollen.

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
| Lange Töne anpassen | verlängert Wörter, deren Ton gehalten wird |
| Zeiten einklopfen | bei jedem Wort die Leertaste drücken, Esc beendet |
| Tonspur umschalten | **Original**, **Gesang** oder **Instrumental** anklicken, oder Taste O, G, I (H und C für Hauptstimme und Chor) |
| Tonspuren im Finder oder Explorer zeigen | **Ordner öffnen** |
| Gestrichelte Zeile | Gesang ohne Text: **Einfügen** legt dort eine Zeile an |
| Durchgestrichene Zeile | steht im Text, wird aber nicht gesungen, erscheint nicht auf dem Beamer |
| Zeit prüfen | Zeile war nicht sicher zu finden: anhören, bei Bedarf einklopfen |
| Mit Original vergleichen | Originaltext einfügen und Abweichungen einzeln übernehmen |

Der Titel in DJ Karaoke Studio muss dem Titel in rekordbox entsprechen. Eine Tempozahl am Anfang („120 …“) stört nicht.

### Schnell oder Genau?

**Genau** nutzt ein größeres Sprachmodell, trennt Gesang und Musik sauberer und setzt Wortanfänge nach den gesungenen Lauten (Deutsch, Englisch, Französisch, Spanisch, Italienisch). Das dauert mehrfach so lange und lädt einmalig etwa 5 GB. Mit **Hauptstimme vom Chor trennen** bekommst du zusätzlich zwei eigene Tonspuren. Ohne schnelle Grafikkarte dauert das sehr lange. Vorhandene Songs rechnest du über **Zeiten neu berechnen** um.

## Live mit dem Player

1. Analysiere die Tracks in rekordbox und exportiere sie auf den USB-Stick.
2. Verbinde Player und Rechner per LAN-Kabel, bei mehreren Playern über einen Switch.
3. **Beende rekordbox**, sonst stören sich die Programme.
4. Starte Beat Link Trigger und wähle **Network → OBS Overlay Web Server**. Lass den Port auf 17081 und setz das Häkchen bei **Run**.
5. Klick in DJ Karaoke Studio auf **Beamer** und dann auf **Beamer-Fenster öffnen**. Zieh das Fenster auf den Beamer und klick auf **Vollbild an/aus**.

Für Karaoke lädst du am Player das Instrumental: **Ordner öffnen** zeigt die Datei `… (Instrumental).wav`, die du in rekordbox importierst. Ohne Player wählst du unter **Beamer** die Quelle **Dieser Computer**.

Im Beamer-Fenster selbst gehen auch diese Tasten:

| Taste | Funktion |
|---|---|
| F / Esc | Vollbild an / aus |
| → / ← | Text früher / später (0,05 s) |
| 1–4 | festen Player anzeigen |
| A | Player automatisch wählen |

## Aktualisieren

Gibt es eine neue Version, erscheint unten links ein gelber Knopf **Version … installieren**. Sonst steht dort **Nach Updates suchen**. Songs und Texte bleiben erhalten. Oder installiere die neue Version einfach darüber.

## Wenn etwas nicht klappt

- **Der erste Song dauert lange:** Die KI-Modelle werden geladen.
- **Statuspunkt gelb:** Ein Song hängt vermutlich. Abbrechen und neu versuchen.
- **XDJ nicht verbunden:** Ist das Häkchen bei „Run“ gesetzt? Nach jedem Neustart von Beat Link Trigger musst du es neu setzen.
- **Kein Text zum Track:** Titel vergleichen. Die Länge darf höchstens 3 Sekunden abweichen.
- **Fehler melden:** Statuspunkt → **Bericht kopieren**.

## Rechte an Songs und Texten

Dieses Projekt enthält keine Songs und keine Songtexte. Für öffentliche Aufführungen und das Einblenden von Texten können Genehmigungen nötig sein, zum Beispiel von der GEMA oder den Musikverlagen.

## Verwendete Projekte

[Beat Link Trigger](https://github.com/Deep-Symmetry/beat-link-trigger) (separat zu installieren) · [Whisper](https://github.com/openai/whisper) · [stable-ts](https://github.com/jianfch/stable-ts) · [Demucs](https://github.com/facebookresearch/demucs) · [Wav2Vec2-Modelle](https://huggingface.co/jonatasgrosman) · [melband-roformer-infer](https://pypi.org/project/melband-roformer-infer/) · [pywebview](https://github.com/r0x0r/pywebview) · [uv](https://github.com/astral-sh/uv)

DJ Karaoke Studio ist ein unabhängiges Projekt und steht in keiner Verbindung zu Pioneer DJ / AlphaTheta oder Deep Symmetry.

## Lizenz

[MIT](LICENSE)
