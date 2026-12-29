<img src="symbol.png" width="120" alt="">

# DJ Karaoke Studio

[Deutsch](README.md) | **English**

Karaoke for DJs: DJ Karaoke Studio transcribes your songs with a timestamp for every word and shows the lyrics on a projector, in sync with the track playing on your Pioneer player. The lyrics follow pitch changes, pauses and jumps.

- Separates vocals from music and saves an instrumental track
- Transcribes the lyrics, or aligns lyrics you already have to the vocals
- Editor for words and timing, with a timeline and tap-to-time
- Comparison with the original lyrics, including for remixes
- Projector display with word-by-word highlighting and your own background image
- Runs entirely on your Mac, and offline once set up

The app's interface is in German. This guide gives the German labels with their meaning.

## Requirements

- Mac with Apple silicon (M1 or later)
- About 10 GB of free disk space
- For the live display: a player with Pro DJ Link (developed for the Pioneer XDJ-1000MK2), a network cable and **[Beat Link Trigger](https://github.com/Deep-Symmetry/beat-link-trigger)**

Beat Link Trigger is a separate, free program by Deep Symmetry. It reads the title and position from the player. It is not included in DJ Karaoke Studio, so download it there: [Downloads](https://github.com/Deep-Symmetry/beat-link-trigger/releases) · [User guide](https://blt-guide.deepsymmetry.org/)

## Install

Open Terminal and run these commands one after the other:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```
~/.local/bin/uv run https://raw.githubusercontent.com/waldmann100/dj-karaoke-studio/main/karaoke_studio.py --installieren
```

Everything goes into the `DJ Karaoke Studio` folder in your home folder:

| Folder | Contents |
|---|---|
| DJ Karaoke Studio (app) | double-click to start |
| Songs | lyrics, timing, vocals and instrumentals |
| Modelle | AI models, downloaded with the first song |
| Programm | program, Python, libraries, log |

Do not move or rename the folder. To uninstall, delete it, but back up `Songs` first.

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
| Tap the timing (**Zeiten einklopfen**) | press Space on every word, Esc to finish |
| Recalculate timing (**Zeiten neu berechnen**) | realigns all words to your corrected text |
| Switch the audio track | click **Original**, **Gesang** (vocals) or **Instrumental**, or press O, G, I |
| Show the audio files in Finder (**Ordner öffnen**) | opens the song's folder |
| Dashed row | singing without lyrics: **Einfügen** (insert) adds a line there |
| Line struck through | in the lyrics but not sung, so not shown on the projector |
| **Zeit prüfen** (check timing) | the line could not be located reliably: listen, and tap the timing if needed |
| Compare with the original (**Mit Original vergleichen**) | paste the original lyrics and accept differences one by one with **Übernehmen** |

The title in DJ Karaoke Studio must match the title in rekordbox. A tempo number at the start ("120 …") is ignored.

## Live with the player

1. Analyze your tracks in rekordbox and export them to the USB stick.
2. Connect the player and the Mac with a network cable, or through a switch if you use several players.
3. **Quit rekordbox**, because the two programs interfere with each other.
4. Start Beat Link Trigger and choose **Network → OBS Overlay Web Server**. Leave the port at 17081 and tick **Run**.
5. In DJ Karaoke Studio, click **Anzeige für Beamer öffnen** (open projector display), drag the window to the projector and press **F**.

| Key | Function |
|---|---|
| F / Esc | full screen on / off |
| → / ← | lyrics earlier / later (0.05 s) |
| 1–4 | follow a fixed player |
| A | choose the player automatically |
| I | show or hide the status panel |

## Update

Click the status dot at the bottom left, then **Nach Updates suchen** (check for updates). Your songs and lyrics are kept. You can also run the install command again.

## Troubleshooting

- **The first song takes a long time:** the AI models are being downloaded.
- **Yellow status dot:** a song is probably stuck. Click **Abbrechen** (cancel) and try again.
- **XDJ nicht verbunden (not connected):** is **Run** ticked? You need to tick it again each time you restart Beat Link Trigger.
- **No lyrics for a track:** compare the titles. The length may differ by at most 3 seconds.
- **Reporting an error:** status dot → **Bericht kopieren** (copy report).

## Rights to songs and lyrics

This project contains no songs and no lyrics. Public performances and displaying lyrics may require permission, for example from a collecting society or the music publishers.

## Projects used

[Beat Link Trigger](https://github.com/Deep-Symmetry/beat-link-trigger) (installed separately) · [Whisper](https://github.com/openai/whisper) · [stable-ts](https://github.com/jianfch/stable-ts) · [Demucs](https://github.com/facebookresearch/demucs) · [pywebview](https://github.com/r0x0r/pywebview) · [uv](https://github.com/astral-sh/uv)

DJ Karaoke Studio is an independent project and is not affiliated with Pioneer DJ / AlphaTheta or Deep Symmetry.

## License

[MIT](LICENSE)
