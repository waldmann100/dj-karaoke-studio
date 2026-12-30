<img src="symbol.png" width="120" alt="">

# DJ Karaoke Studio

[Deutsch](README.md) | **English**

Karaoke for DJs: DJ Karaoke Studio transcribes your songs with a timestamp for every word and shows the lyrics on a projector, in sync with the track playing on your Pioneer player. The lyrics follow pitch changes, pauses and jumps.

<a href="https://github.com/waldmann100/dj-karaoke-studio/releases/latest/download/DJ-Karaoke-Studio-Mac.pkg"><img src="bilder/mac-en.svg" height="64" alt="Download for Mac"></a> <a href="https://github.com/waldmann100/dj-karaoke-studio/releases/latest/download/DJ-Karaoke-Studio-Windows.exe"><img src="bilder/windows-en.svg" height="64" alt="Download for Windows"></a>

[Installation notes](#install) · [All versions](https://github.com/waldmann100/dj-karaoke-studio/releases)

![Projector display: the word being sung is highlighted](bilder/anzeige.png)

![Editor with timeline, audio tracks and hints for missing lyrics](bilder/editor.png)

![Projector controls in the main window](bilder/beamer.png)

- Separates vocals from music, optionally also lead voice from choir, and saves every track as a file
- Transcribes the lyrics, or aligns lyrics you already have to the vocals
- Editor for words and timing, with a timeline and tap-to-time
- Comparison with the original lyrics, including for remixes: shows missing lines and lines that are not sung
- Two modes, "Schnell" (fast) and "Genau" (accurate), the latter with sound-level word starts
- Projector display with word-by-word highlighting, your own colors and background image
- Karaoke without a DJ player too: the computer plays the instrumental
- For Mac and Windows, runs entirely on your computer, and offline once set up

The app's interface is in German. This guide gives the German labels with their meaning.

## New in version 3.1

- New **Beamer** (projector) area in the main window: preview, source, audio track, colors, background. The projector window now shows only lyrics and picture
- Karaoke straight from the computer with the instrumental, even without an XDJ
- Held notes stay highlighted for as long as they are sung
- Finds more passages without lyrics and lines sung only by the choir
- The exported instrumental is matched to the right lyrics on the XDJ

**Version 3.0:** installers for Mac and Windows, accurate mode "Genau", lead voice and choir as separate tracks.

## Requirements

- Mac with Apple silicon (M1 or later) or PC with Windows 10/11 (64-bit)
- About 6 GB of free disk space, or about 15 GB with "Genau" and choir separation
- For the live display: a player with Pro DJ Link (developed for the Pioneer XDJ-1000MK2), a network cable and **[Beat Link Trigger](https://github.com/Deep-Symmetry/beat-link-trigger)**

Beat Link Trigger is a separate, free program by Deep Symmetry. It reads the title and position from the player. It is not included in DJ Karaoke Studio, so download it there: [Downloads](https://github.com/Deep-Symmetry/beat-link-trigger/releases) · [User guide](https://blt-guide.deepsymmetry.org/)

## Install

Download the file for **[Mac](https://github.com/waldmann100/dj-karaoke-studio/releases/latest/download/DJ-Karaoke-Studio-Mac.pkg)** or **[Windows](https://github.com/waldmann100/dj-karaoke-studio/releases/latest/download/DJ-Karaoke-Studio-Windows.exe)** and open it.

The installers are not signed with a paid certificate, so you will see a warning the first time:

- **Mac:** double-click the file and close the message. Then open **System Settings → Privacy & Security** and click **Open Anyway** at the bottom.
- **Windows:** click **More info**, then **Run anyway**.

Everything goes into the `DJ Karaoke Studio` folder in your home folder. Older versions are taken over, and your songs and models are kept.

| Folder | Contents |
|---|---|
| Songs | lyrics, timing and audio tracks |
| Modelle | AI models, downloaded with the first song |
| Programm | program, Python, libraries, log |

On a Mac, start the app in this folder. On Windows, use the Start menu or the desktop icon.

<details><summary>Mac: install from Terminal</summary>

```
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv run https://raw.githubusercontent.com/waldmann100/dj-karaoke-studio/main/karaoke_studio.py --installieren
```
</details>

## Uninstall

- **Mac:** open the app **DJ Karaoke Studio deinstallieren** in the `DJ Karaoke Studio` folder.
- **Windows:** Settings → Apps → DJ Karaoke Studio → Uninstall.

You will be asked whether to keep your songs.

## Prepare songs

1. Drag audio files onto the box at the top left. Use exactly the same file that is on your USB stick.
2. If you already have the lyrics, paste them in the same dialog.
3. Click the finished song and correct words and timing. Changes are saved automatically.

| Action | How |
|---|---|
| Change a word | click the line and type |
| Split a line | Enter |
| Join lines | Backspace at the start of a line |
| Change timing | drag a word on the timeline, or drag its edge to change its length |
| Extend held notes (**Lange Töne anpassen**) | lengthens words whose note is held |
| Tap the timing (**Zeiten einklopfen**) | press Space on every word, Esc to finish |
| Recalculate timing (**Zeiten neu berechnen**) | realigns all words to your corrected text |
| Switch the audio track | click **Original**, **Gesang** (vocals) or **Instrumental**, or press O, G, I (H and C for lead voice and choir) |
| Show the audio files in Finder or Explorer (**Ordner öffnen**) | opens the song's folder |
| Dashed row | singing without lyrics: **Einfügen** (insert) adds a line there |
| Line struck through | in the lyrics but not sung, so not shown on the projector |
| **Zeit prüfen** (check timing) | the line could not be located reliably: listen, and tap the timing if needed |
| Compare with the original (**Mit Original vergleichen**) | paste the original lyrics and accept differences one by one with **Übernehmen** |

The title in DJ Karaoke Studio must match the title in rekordbox. A tempo number at the start ("120 …") is ignored.

### Fast or accurate?

**Genau** (accurate) uses a larger speech model, separates vocals and music more cleanly, and places word starts by the sounds actually sung (German, English, French, Spanish, Italian). It takes several times as long and downloads about 5 GB once. **Hauptstimme vom Chor trennen** (separate lead voice from choir) adds two more audio tracks. Without a fast graphics card this takes very long. Convert existing songs with **Zeiten neu berechnen**.

## Live with the player

1. Analyze your tracks in rekordbox and export them to the USB stick.
2. Connect the player and the computer with a network cable, or through a switch if you use several players.
3. **Quit rekordbox**, because the two programs interfere with each other.
4. Start Beat Link Trigger and choose **Network → OBS Overlay Web Server**. Leave the port at 17081 and tick **Run**.
5. In DJ Karaoke Studio, click **Beamer** (projector) and then **Beamer-Fenster öffnen** (open projector window). Drag the window to the projector and click **Vollbild an/aus** (full screen on/off).

For karaoke, load the instrumental on the player: **Ordner öffnen** shows the file `… (Instrumental).wav`, which you import into rekordbox. Without a player, choose the source **Dieser Computer** (this computer) under **Beamer**.

These keys also work in the projector window:

| Key | Function |
|---|---|
| F / Esc | full screen on / off |
| → / ← | lyrics earlier / later (0.05 s) |
| 1–4 | follow a fixed player |
| A | choose the player automatically |

## Update

If there is a new version, a yellow button **Version … installieren** (install) appears at the bottom left. Otherwise it says **Nach Updates suchen** (check for updates). Your songs and lyrics are kept. You can also install the new version over the old one.

## Troubleshooting

- **The first song takes a long time:** the AI models are being downloaded.
- **Yellow status dot:** a song is probably stuck. Click **Abbrechen** (cancel) and try again.
- **XDJ nicht verbunden (not connected):** is **Run** ticked? You need to tick it again each time you restart Beat Link Trigger.
- **No lyrics for a track:** compare the titles. The length may differ by at most 3 seconds.
- **Reporting an error:** status dot → **Bericht kopieren** (copy report).

## Rights to songs and lyrics

This project contains no songs and no lyrics. Public performances and displaying lyrics may require permission, for example from a collecting society or the music publishers.

## Projects used

[Beat Link Trigger](https://github.com/Deep-Symmetry/beat-link-trigger) (installed separately) · [Whisper](https://github.com/openai/whisper) · [stable-ts](https://github.com/jianfch/stable-ts) · [Demucs](https://github.com/facebookresearch/demucs) · [Wav2Vec2 models](https://huggingface.co/jonatasgrosman) · [melband-roformer-infer](https://pypi.org/project/melband-roformer-infer/) · [pywebview](https://github.com/r0x0r/pywebview) · [uv](https://github.com/astral-sh/uv)

DJ Karaoke Studio is an independent project and is not affiliated with Pioneer DJ / AlphaTheta or Deep Symmetry.

## License

[MIT](LICENSE)
