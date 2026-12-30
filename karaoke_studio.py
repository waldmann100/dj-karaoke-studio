# /// script
# requires-python = "==3.11.*"
# dependencies = [
#   "torch>=2.4,<2.9",
#   "torchaudio>=2.4,<2.9",
#   "numpy<2.3",
#   "demucs==4.0.1",
#   "stable-ts==2.19.1",
#   "soundfile",
#   "imageio-ffmpeg",
#   "mutagen",
#   "pywebview>=6.2,<7",
#   "transformers>=4.50,<5",
#   "melband-roformer-infer==0.1.5",
# ]
# ///
"""DJ Karaoke Studio: Songs einlesen, Texte und Zeiten bearbeiten, Beamer-Anzeige.

  uv run karaoke_studio.py --installieren    als App auf dem Mac einrichten
  uv run karaoke_studio.py                   direkt starten
"""
import argparse
import base64
import collections
import csv
import json
import mimetypes
import os
import plistlib
import re
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

RATE = 44100
# Windows: keine schwarzen Konsolenfenster für Hilfsprogramme
QUIET = {"creationflags": 0x08000000} if os.name == "nt" else {}


def ffmpeg_setup(tmp):
    """Stellt das mitgelieferte ffmpeg unter dem Namen 'ffmpeg' bereit."""
    import imageio_ffmpeg
    if os.name == "nt":
        shutil.copyfile(imageio_ffmpeg.get_ffmpeg_exe(), Path(tmp) / "ffmpeg.exe")
    else:
        (Path(tmp) / "ffmpeg").symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ["PATH"] = f"{tmp}{os.pathsep}{os.environ['PATH']}"


def decode(src, dst, rate, channels):
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:a:0",
         "-ac", str(channels), "-ar", str(rate), str(dst)],
        capture_output=True, text=True, errors="replace", **QUIET)
    if r.returncode:
        sys.exit(f"Die Audiodatei lässt sich nicht lesen:\n{r.stderr.strip()}")


def read_tags(path):
    """Titel und Interpret; ohne Titel zählt wie in rekordbox der Dateiname."""
    from mutagen import File
    title = artist = ""
    try:
        tags = File(path).tags or {}
        def first(*keys):
            for k in keys:
                if k in tags:
                    v = tags[k]
                    v = getattr(v, "text", v)
                    return str(v[0] if isinstance(v, (list, tuple)) else v).strip()
            return ""
        title = first("TIT2", "title", "\xa9nam")
        artist = first("TPE1", "artist", "\xa9ART")
    except Exception:
        pass
    return title or Path(path).stem, artist


def devices():
    import torch
    return (["cuda"] if torch.cuda.is_available() else []) + (
        ["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]


def lead_voice(vocals):
    """Trennt den Gesang in (Hauptstimme, Chor)."""
    import torch
    import yaml
    from mel_band_roformer.download import ensure_model_assets
    from mel_band_roformer.inference import SafeLoaderWithTuple
    from mel_band_roformer.utils import demix_track, get_model_from_config
    from ml_collections import ConfigDict

    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "roformer"
    weights, conf = ensure_model_assets("roformer-model-mel-roformer-karaoke-aufr33-viperx"
                                        if os.environ.get("KARAOKE_CHOR") == "aufr33"
                                        else "roformer-model-melband-roformer-karaoke-by-becruily", folder)
    with open(conf, encoding="utf-8") as f:
        config = ConfigDict(yaml.load(f, Loader=SafeLoaderWithTuple))
    # weniger Überlappung: viermal so schnell, für die Texterkennung ohne hörbaren Nachteil
    config.inference.num_overlap = min(2, config.inference.num_overlap)
    model = get_model_from_config("mel_band_roformer", config)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    for dev in devices():
        try:
            out, _ = demix_track(config, model.to(dev), vocals, torch.device(dev))
            break
        except Exception as e:
            if dev == "cpu":
                raise
            print(f"  {dev} nicht nutzbar ({type(e).__name__}), nehme die CPU ...")
    name = next((k for k in out if k.lower() in ("vocals", "karaoke", "lead")), next(iter(out)))
    lead = torch.from_numpy(out[name])[:, :vocals.shape[1]]
    return lead, vocals - lead


def separate(wav_path, name="htdemucs"):
    """Trennt Gesang und Musik. Liefert (gesang, musik) als [kanal, sample]."""
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    data, _ = sf.read(wav_path, dtype="float32", always_2d=True)
    mix = torch.from_numpy(data.T.copy())
    model = get_model(name)
    model.eval()
    mean, std = mix.mean(), mix.std() + 1e-8
    x = ((mix - mean) / std)[None]

    for dev in devices():
        try:
            with torch.no_grad():
                out = apply_model(model, x, device=dev, progress=True)[0]
            break
        except Exception as e:
            if dev == "cpu":
                raise
            print(f"  Grafikchip nicht nutzbar ({type(e).__name__}), nehme die CPU ...")
    vocals = out[model.sources.index("vocals")].cpu() * std + mean
    return vocals, mix - vocals


def words_of(seg):
    """Wörter eines Abschnitts mit Zeiten."""
    words = []
    for w in seg.words:
        word = w.word.strip()
        if not word:
            continue
        # Bruchstücke ohne Leerzeichen davor gehören zum vorigen Wort
        # (außer in Schriften ohne Wortabstände wie Japanisch oder Thai)
        if words and not w.word[0].isspace() and ord(word[0]) < 0x0E00 and ord(words[-1]["w"][-1]) < 0x0E00:
            words[-1]["w"] += word
            words[-1]["e"] = round(float(w.end), 2)
        else:
            words.append({"w": word, "s": round(float(w.start), 2), "e": round(float(w.end), 2)})
    return words


def match_words(text, heard):
    """Ordnet Textwörter den gehörten Wörtern zu, in gleicher Reihenfolge: [index oder None]."""
    from difflib import SequenceMatcher
    from functools import lru_cache

    def plain(w):
        return "".join(c for c in w.lower() if c.isalnum())

    @lru_cache(None)
    def score(a, b):
        if not a or not b:
            return -1.0
        r = 1.0 if a == b else SequenceMatcher(None, a, b, autojunk=False).ratio()
        return r - 0.3 if r >= 0.65 else -1.0

    A, B = [plain(w) for w in text], [plain(w) for w in heard]
    n, m = len(A), len(B)
    # best: bestes Ergebnis; run: bestes Ergebnis, das hier mit einem Treffer endet.
    # Treffer direkt hintereinander zählen mehr, damit Allerweltswörter nicht irgendwo einrasten.
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    run = [[-1.0] * (m + 1) for _ in range(n + 1)]
    joined = [[False] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sc = score(A[i - 1], B[j - 1])
            if sc > 0:
                x, y = best[i - 1][j - 1] + sc, run[i - 1][j - 1] + sc + 0.5
                joined[i][j] = run[i - 1][j - 1] >= 0 and y >= x
                run[i][j] = y if joined[i][j] else x
            best[i][j] = max(best[i - 1][j], best[i][j - 1], run[i][j])
    out, i, j, follow = [None] * n, n, m, False
    while i and j:
        if follow or (run[i][j] >= 0 and best[i][j] == run[i][j]):
            out[i - 1] = j - 1
            follow = joined[i][j]
            i, j = i - 1, j - 1
        elif best[i][j] == best[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return out


def anchor_lines(rows, heard):
    """Zeiten für jede Textzeile aus dem frei Gehörten, None für Zeilen ohne sicheren Treffer."""
    match = match_words([w for r in rows for w in r], [h["w"] for h in heard])
    out, pos = [], 0
    for row in rows:
        hits = [(k, heard[match[pos + k]]) for k in range(len(row)) if match[pos + k] is not None]
        pos += len(row)
        # Treffer, die zeitlich weit auseinander liegen, gehören nicht zur selben Zeile
        groups = []
        for h in hits:
            last = groups[-1][-1] if groups else None
            if last and h[1]["s"] - last[1]["e"] <= 1.5 + 0.8 * (h[0] - last[0] - 1):
                groups[-1].append(h)
            else:
                groups.append([h])
        hits = max(groups, key=len, default=[])
        if len(hits) < max(1, 0.4 * len(row)):
            out.append(None)
            continue
        words = [None] * len(row)
        for k, h in hits:
            words[k] = {"w": row[k], "s": h["s"], "e": h["e"]}
        out.append(words)
    # nicht gehörte Wörter einer sicheren Zeile zwischen ihre Nachbarn setzen
    for n, words in enumerate(out):
        if not words:
            continue
        before = next((x[-1]["e"] for x in reversed(out[:n]) if x and x[-1]), 0.0)
        after = next((next(w for w in x if w)["s"] for x in out[n + 1:] if x), 1e9)
        k = 0
        while k < len(words):
            if words[k]:
                k += 1
                continue
            z = k
            while z < len(words) and not words[z]:
                z += 1
            count = z - k
            lo = words[k - 1]["e"] if k else max(before, words[z]["s"] - 0.3 * count)
            hi = words[z]["s"] if z < len(words) else min(after, lo + 0.3 * count)
            if hi - lo < 0.12 * count and k:              # Platz vom Wort davor nehmen
                p = words[k - 1]
                lo = max(p["s"] + 0.05, p["s"] + (p["e"] - p["s"]) / (count + 1))
                p["e"] = round(lo, 2)
                hi = max(hi, lo)
            elif hi - lo < 0.12 * count:                  # oder vom Wort danach
                q = words[z]
                hi = q["s"] + (q["e"] - q["s"]) * count / (count + 1)
                q["s"] = round(hi, 2)
            step = (hi - lo) / count
            for c in range(count):
                words[k + c] = {"w": rows[n][k + c], "s": round(lo + step * c, 2), "e": round(lo + step * (c + 1), 2)}
            k = z
    return out


def judge(words, heard):
    """Prüft eine Zeile ohne sicheren Treffer: "" passt, "u" unsicher, "x" nicht im Song."""
    from difflib import SequenceMatcher
    spans = [w["e"] - w["s"] for w in words]
    gaps = [b["s"] - a["e"] for a, b in zip(words, words[1:])]
    if sum(d < 0.03 for d in spans) > len(words) / 4 or max(spans) > 3 or max(gaps, default=0) > 2.5:
        return "x"
    start, end = words[0]["s"], words[-1]["e"]
    there = [h["w"] for h in heard if start - 0.1 <= (h["s"] + h["e"]) / 2 <= end + 0.1]
    if not there:
        return "u"
    a, b = ("".join(c for c in " ".join(x).lower() if c.isalnum()) for x in (there, [w["w"] for w in words]))
    r = SequenceMatcher(None, a, b, autojunk=False).ratio()
    return "" if r >= 0.65 else "u" if r >= 0.4 else "x"


def levels(audio, rate=16000):
    """Lautstärke des Gesangs, 100 Werte pro Sekunde zwischen 0 und 1."""
    import numpy as np
    step = rate // 100
    x = np.abs(audio[:len(audio) // step * step]).reshape(-1, step).max(1)
    return x / max(1e-6, float(x.max(initial=0)))


def voiced(level, lo, hi, least=0.4):
    """Abschnitte mit hörbarem Gesang zwischen lo und hi: [(anfang, ende)]."""
    out = []
    for t in range(max(0, int(lo * 100)), min(len(level), int(hi * 100))):
        if level[t] > 0.18:
            if out and t - out[-1][1] <= 25:
                out[-1][1] = t + 1
            else:
                out.append([t, t + 1])
    return [(a / 100, b / 100) for a, b in out if b - a >= least * 100]


def rescue(lines, heard, level):
    """Setzt einzelne nicht gefundene Zeilen auf Gesang, zu dem noch kein Text da ist."""
    from difflib import SequenceMatcher
    n = 0
    while n < len(lines):
        z = n
        while z < len(lines) and lines[z][0].get("m") == "x":
            z += 1
        if not 0 < z - n <= 2:                          # lange Folgen sind eher wirklich nicht gesungen
            n = max(z, n + 1)
            continue
        lo = lines[n - 1][-1]["e"] + 0.15 if n else 0.0
        hi = lines[z][0]["s"] - 0.05 if z < len(lines) else len(level) / 100
        spans = voiced(level, lo, hi)
        for line in lines[n:z]:
            size = sum(len(w["w"]) + 1 for w in line)
            for k, (a, b) in enumerate(spans):
                there = "".join(c for h in heard if a - 0.1 <= (h["s"] + h["e"]) / 2 <= b + 0.1
                                for c in h["w"].lower() if c.isalnum())
                want = "".join(c for w in line for c in w["w"].lower() if c.isalnum())
                if not 0.1 <= (b - a) / len(line) <= 1.2 or (
                        there and SequenceMatcher(None, there, want, autojunk=False).ratio() < 0.35):
                    continue
                t = a
                for w in line:
                    d = (b - a) * (len(w["w"]) + 1) / size
                    w["s"], w["e"] = round(t, 2), round(t + d, 2)
                    t += d
                line[0]["m"] = "u"
                spans = spans[k + 1:]
                break
        n = z


def hold(lines, level, heard=()):
    """Verlängert Wörter vor einer Pause, solange der Ton gehalten wird. Kürzt nie."""
    import numpy as np
    smooth = np.convolve(level, np.ones(12) / 12, "same") if len(level) > 12 else level
    words = [w for l in lines if l[0].get("m") != "x" for w in l]
    changed = 0
    for n, w in enumerate(words):
        after = words[n + 1]["s"] if n + 1 < len(words) else len(level) / 100
        # fremder Gesang dazwischen gehört nicht mehr zu diesem Wort
        after = min([after, *(h["s"] for h in heard if w["e"] + 0.1 < h["s"] < after - 0.1)])
        if after - w["e"] < 0.06:
            continue
        a, b = int(w["s"] * 100), int(w["e"] * 100)
        top = float(smooth[a:b + 10].max(initial=0))
        if top < 0.08:
            continue
        low, where, end = top, b, b
        for t in range(b, min(len(smooth), int(after * 100), b + 1000)):
            v = float(smooth[t])
            if v < 0.25 * top:
                break
            if v < low:
                low, where = v, t
            if low < 0.6 * top and v > 1.7 * low:       # neuer Einsatz: vorher aufhören
                end = where
                break
            end = t + 1
        new = round(min(after, end / 100), 2)
        if new > w["e"] + 0.05:
            w["e"] = new
            changed += 1
    return changed


def fit_text(model, audio, text, heard, language):
    """Setzt den vorgegebenen Text auf die Stellen, an denen er wirklich zu hören ist."""
    rows = [l.split() for l in text.splitlines() if l.split()]
    out = anchor_lines(rows, heard)
    sure = sum(len(r) for r, x in zip(rows, out) if x)
    if sure < 0.25 * sum(map(len, rows)):
        return None
    n, total = 0, len(audio) / 16000
    while n < len(rows):
        if out[n]:
            n += 1
            continue
        z = n
        while z < len(rows) and not out[z]:
            z += 1
        lo = out[n - 1][-1]["e"] if n else 0.0
        hi = out[z][0]["s"] if z < len(rows) else total
        group, count = rows[n:z], sum(map(len, rows[n:z]))
        flat = None
        if hi - lo >= 0.2 * count:
            # diese Zeilen nur in der Lücke zwischen den sicheren Nachbarn suchen
            part = audio[int(lo * 16000):int(hi * 16000)]
            try:
                r = model.align(part, "\n".join(map(" ".join, group)), language=language, original_split=True)
                flat = [w for seg in r.segments for w in words_of(seg)] if r else None
            except Exception as e:
                print(f"Lücke bei {lo:.0f} s nicht anpassbar: {type(e).__name__}")
            if flat and len(flat) == count:
                flat = [{**w, "s": round(min(hi, w["s"] + lo), 2), "e": round(min(hi, w["e"] + lo), 2)} for w in flat]
            else:
                flat = None
        for k, row in enumerate(group):
            part = flat[:len(row)] if flat else None
            flat = flat[len(row):] if flat else None
            words = [{"w": w, "s": x["s"], "e": x["e"]} for w, x in zip(row, part)] if part else None
            mark = judge(words, heard) if words else "x"
            if mark == "x":
                # wird in dieser Fassung offenbar nicht gesungen: behalten, aber nicht anzeigen
                words = [{"w": w, "s": round(lo, 2), "e": round(lo, 2)} for w in row]
            if mark:
                words[0]["m"] = mark
            out[n + k] = words
        n = z
    rescue(out, heard, levels(audio))
    last = 0.0
    for w in (w for l in out if l[0].get("m") != "x" for w in l):
        w["s"] = max(w["s"], last)
        w["e"] = last = max(w["e"], w["s"])
    return out


# Modelle, die Laute erkennen: daraus kommen die genauen Wortanfänge (alle Apache 2.0)
SOUND_MODELS = {
    "en": "facebook/wav2vec2-large-960h-lv60-self",
    "de": "jonatasgrosman/wav2vec2-large-xlsr-53-german",
    "fr": "jonatasgrosman/wav2vec2-large-xlsr-53-french",
    "es": "jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
    "it": "jonatasgrosman/wav2vec2-large-xlsr-53-italian",
}
FRAMES = 50      # Lautwerte pro Sekunde


def sound_matrix(audio, language):
    """Wahrscheinlichkeit jedes Buchstabens alle 20 ms: (matrix, alphabet, leerzeichen-nr)."""
    import json as js
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2ForCTC

    name = SOUND_MODELS[language]
    with open(hf_hub_download(name, "vocab.json"), encoding="utf-8") as f:
        alphabet = js.load(f)
    model = Wav2Vec2ForCTC.from_pretrained(name).eval()
    blank = model.config.pad_token_id
    return sound_frames(model, torch.from_numpy(audio)), alphabet, blank


def sound_frames(model, audio, core=20, edge=2):
    import torch
    hop, total = 16000 // FRAMES, len(audio)
    out = None
    dev = devices()[0]
    if dev == "mps":
        dev = "cpu"                                     # auf der CPU zuverlässiger und schnell genug
    model = model.to(dev)
    for begin in range(0, total, core * 16000):
        a, b = max(0, begin - edge * 16000), min(total, begin + (core + edge) * 16000)
        part = audio[a:b]
        if len(part) < 1600:
            break
        part = (part - part.mean()) / (part.std() + 1e-5)
        with torch.no_grad():
            logp = model(part[None].to(dev)).logits[0].log_softmax(-1).cpu()
        if out is None:
            out = torch.full((total // hop + 1, logp.shape[1]), -20.0)
            out[:, model.config.pad_token_id] = 0.0
        skip = (begin - a) // hop
        keep = min(len(logp) - skip, core * FRAMES, len(out) - begin // hop)
        if keep > 0:
            out[begin // hop:begin // hop + keep] = logp[skip:skip + keep]
    return out


def spell(word, alphabet):
    """Buchstaben-Nummern eines Wortes in der Schreibweise des Modells."""
    import unicodedata
    word = word.replace("’", "'")
    word = word.upper() if "A" in alphabet else word.lower()
    out = []
    for c in word:
        if c in alphabet:
            out.append(alphabet[c])
        else:
            out += [alphabet[x] for x in unicodedata.normalize("NFD", c) if x in alphabet and x.isalpha()]
    return out


def place(scores, tokens, blank):
    """Beste Verteilung der Buchstaben auf die Zeit: [(erstes Bild, letztes Bild + 1, Güte)]."""
    import numpy as np
    # Zustände: Pause, Buchstabe 1, Pause, Buchstabe 2, ..., Pause
    states = np.full(2 * len(tokens) + 1, blank)
    states[1::2] = tokens
    cost = scores[:, states]
    frames, count = cost.shape
    jump = np.zeros(count, bool)                       # Pause zwischen zwei Buchstaben überspringen
    jump[3::2] = states[3::2] != states[1:-2:2]
    best = np.full(count, -np.inf)
    best[:2] = cost[0, :2]
    back = np.zeros((frames, count), np.int8)
    for t in range(1, frames):
        one = np.concatenate(([-np.inf], best[:-1]))
        two = np.where(jump, np.concatenate(([-np.inf] * 2, best[:-2])), -np.inf)
        options = np.stack((best, one, two))
        back[t] = options.argmax(0)
        best = options.max(0) + cost[t]
    state = count - 1 if best[-1] >= best[-2] else count - 2
    if not np.isfinite(best[state]):
        return None
    out = [None] * len(tokens)
    for t in range(frames - 1, -1, -1):
        if state % 2:
            k, p = state // 2, float(np.exp(cost[t, state]))
            out[k] = (t, out[k][1] if out[k] else t + 1, max(p, out[k][2] if out[k] else 0))
        state -= back[t, state]
    return out


def refine(lines, matrix, alphabet, blank):
    """Schiebt die Wörter jeder Zeile auf die Stelle, an der ihre Laute zu hören sind."""
    matrix = matrix.numpy()
    gap = alphabet.get("|")
    shown = [l for l in lines if l[0].get("m") != "x"]
    moved = 0
    for n, line in enumerate(shown):
        tokens, owner = [], []
        for k, w in enumerate(line):
            t = spell(w["w"], alphabet)
            if t and tokens and gap is not None:
                tokens.append(gap)
                owner.append(-1)
            tokens += t
            owner += [k] * len(t)
        if not tokens:
            continue
        before = shown[n - 1][-1]["e"] if n else 0.0
        after = shown[n + 1][0]["s"] if n + 1 < len(shown) else len(matrix) / FRAMES
        lo = max(line[0]["s"] - 0.8, before - 0.1, 0.0)
        hi = max(min(line[-1]["e"] + 0.8, after + 0.1), lo)
        a, b = int(lo * FRAMES), min(len(matrix), int(hi * FRAMES) + 1)
        if b - a < len(tokens) + sum(x == y for x, y in zip(tokens, tokens[1:])) + 2:
            continue
        spans = place(matrix[a:b], tokens, blank)
        if not spans:
            continue
        found = {}
        for span, k in zip(spans, owner):
            if k >= 0:
                x = found.setdefault(k, [span[0], span[1], []])
                x[1] = span[1]
                x[2].append(span[2])
        sure = sum(sum(x[2]) / len(x[2]) for x in found.values()) / len(found)
        if sure < 0.2 or any(abs((a + x[0]) / FRAMES - line[k]["s"]) > 1.5 for k, x in found.items()):
            continue
        for k, x in found.items():
            line[k]["s"] = round((a + x[0]) / FRAMES, 2)
        for k, w in enumerate(line):
            nxt = line[k + 1]["s"] if k + 1 < len(line) else max(after, w["s"] + 0.1)
            end = (a + found[k][1]) / FRAMES + 0.06 if k in found else w["e"]
            # gehaltene Töne reichen weiter als der letzte erkannte Laut
            end = max(end, w["e"] if w["e"] - end < 3 else end)
            if nxt - end < 0.3:
                end = nxt if k + 1 < len(line) else min(end, nxt)
            w["e"] = round(max(w["s"] + 0.04, min(end, nxt)), 2)
        if sure > 0.5 and line[0].get("m") == "u":
            del line[0]["m"]
        moved += 1
    last = 0.0
    for w in (w for l in shown for w in l):
        w["s"] = round(max(w["s"], last), 2)
        w["e"] = last = round(max(w["e"], w["s"]), 2)
    return moved


def sharpen(lines, audio, language):
    """Lautgenaue Zeiten. Klappt es nicht, bleiben die bisherigen."""
    if language not in SOUND_MODELS:
        print(f"  Für „{language}“ gibt es kein Lautmodell, die Zeiten bleiben wortgenau.")
        return
    try:
        moved = refine(lines, *sound_matrix(audio, language))
        print(f"  Lautgenaue Zeiten für {moved} von {len(lines)} Zeilen")
    except Exception as e:
        print(f"  Lautgenaue Zeiten nicht möglich ({type(e).__name__}: {e})")


def recognise(vocal_wav, text, language, model_name, fine=False, full_wav=None):
    """Text und Zeiten. full_wav: ganzer Gesang, wenn vocal_wav nur die Hauptstimme ist."""
    import stable_whisper
    import soundfile as sf
    import whisper

    audio, _ = sf.read(vocal_wav, dtype="float32")
    model = stable_whisper.load_model(model_name, device="cpu")
    if not language:
        # Sprache an der lautesten 30-Sekunden-Stelle bestimmen, nicht am Intro
        size = 30 * 16000
        starts = range(0, max(1, len(audio) - size + 1), size // 2)
        best = max(starts, key=lambda s: float((audio[s:s + size] ** 2).sum()))
        mel = whisper.log_mel_spectrogram(
            whisper.pad_or_trim(audio[best:best + size]), model.dims.n_mels)
        _, probs = whisper.detect_language(model, mel)
        language = max(probs, key=probs.get)
        print(f"  Erkannte Sprache: {language}")

    # Erst frei zuhören: so landen „ma ma ma“ und andere Einwürfe, die nicht
    # im Text stehen, nicht fälschlich auf der nächsten Textzeile.
    def listen(x):
        result = model.transcribe(x, language=language, fp16=False, condition_on_previous_text=False)
        return result, [w for seg in (result.segments if result is not None else []) for w in words_of(seg)]

    result, heard = listen(audio)
    whole = audio
    if full_wav:
        # Zeilen, die nur der Chor singt, fehlen in der Hauptstimme: dort im ganzen Gesang nachhören
        whole, _ = sf.read(full_wav, dtype="float32")
        busy = [(h["s"] - 0.15, h["e"] + 0.15) for h in heard]
        more = [w for w in listen(whole)[1] if not any(a < (w["s"] + w["e"]) / 2 < b for a, b in busy)]
        heard = sorted(heard + more, key=lambda w: w["s"])
    lines = None
    if text:
        lines = fit_text(model, whole, text, heard, language)
        if not lines:
            # kaum etwas wiedererkannt: ganzen Text auf den ganzen Song legen
            result = model.align(audio, text, language=language, original_split=True)
    elif result is not None and result.segments:
        result.split_by_length(max_chars=38)
    if not lines:
        lines = [w for w in map(words_of, result.segments if result is not None else []) if w]
        if not lines:
            sys.exit("Es wurde kein Gesang erkannt.")
        if text:
            for l in lines:
                l[0]["m"] = "u"
    if fine:
        sharpen(lines, whole, language)
    hold(lines, levels(audio), heard)
    return lines, language, heard


def stamp(t):
    cs = round(t * 100)
    return f"{cs // 6000:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def write_outputs(base, title, artist, language, duration, lines, **extra):
    def path(ext):
        return base.with_name(base.name + ext)

    # erst fertig schreiben, dann austauschen: die Anzeige liest nie halbe Dateien
    part = path(".json.neu")
    part.write_text(json.dumps(
        {"title": title, "artist": artist, "language": language,
         "duration": round(duration, 2), "lines": lines,
         **extra},
        ensure_ascii=False, indent=1), encoding="utf-8")
    swap(part, path(".json"))

    every = lines
    lines = [l for l in lines if l[0].get("m") != "x"]      # nicht gesungene Zeilen weglassen
    lrc = [f"[ti:{title}]", f"[ar:{artist}]"]
    for ws in lines:
        lrc.append(f"[{stamp(ws[0]['s'])}]" +
                   " ".join(f"<{stamp(w['s'])}>{w['w']}" for w in ws) +
                   f" <{stamp(ws[-1]['e'])}>")
    path(".lrc").write_text("\n".join(lrc) + "\n", encoding="utf-8")

    with path(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f, delimiter=";")
        out.writerow(["Start", "Ende", "Wort", "Zeile"])
        for n, ws in enumerate(lines, 1):
            for w in ws:
                out.writerow([f"{w['s']:.2f}", f"{w['e']:.2f}", w["w"], n])

    path(".txt").write_text(
        "\n".join(" ".join(w["w"] for w in ws) for ws in every) + "\n", encoding="utf-8")


# ---------- Verarbeitung (läuft als eigener Prozess) ----------
def work(a):
    """Einen Song einlesen oder (mit --neu) nur die Zeiten neu berechnen."""
    import soundfile as sf
    text = a.text.read_text(encoding="utf-8") if a.text else None
    if text:
        text = "\n".join(l.strip() for l in text.splitlines() if l.strip())
    stem = "htdemucs_ft" if a.genau else "htdemucs"

    def step(name):
        print("STUFE " + name, flush=True)

    def save(path, d):
        tmp = path.with_name(path.name + ".neu")
        sf.write(tmp, d.clamp(-1, 1).numpy().T, RATE, subtype="PCM_16", format="WAV")
        swap(tmp, path)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        ffmpeg_setup(tmp)
        mix = Path(tmp) / "mix.wav"
        old = {}
        if a.neu:
            base = a.ordner / a.neu
            old = json.loads(base.with_name(base.name + ".json").read_text(encoding="utf-8"))
            title, artist, duration = old["title"], old.get("artist", ""), old["duration"]
            text = "\n".join(" ".join(w["w"] for w in l) for l in old["lines"] if l)
            language = old.get("language")
        else:
            title, artist = read_tags(a.song)
            language = a.sprache
            name = re.sub(r'[/\\:*?"<>|\x00-\x1f]', "_", f"{artist} - {title}" if artist else title)
            name = name.strip(". ")[:120].strip(". ") or "Song"
            base = a.ordner / name
            if base.with_name(name + ".json").exists():
                sys.exit("Dieser Song ist schon in der Liste. Lösche ihn dort, um ihn neu zu verarbeiten.")

        def part(kind):
            return base.with_name(f"{base.name} ({kind}).wav")

        fresh = not a.neu or (a.genau and old.get("stem") != "htdemucs_ft" and part("Instrumental").is_file())
        if fresh:
            step("Trenne Gesang und Musik")
            if a.neu:
                # das Original aus den beiden Spuren zurückgewinnen
                x, _ = sf.read(part("Gesang"), dtype="float32", always_2d=True)
                y, _ = sf.read(part("Instrumental"), dtype="float32", always_2d=True)
                sf.write(mix, (x + y).clip(-1, 1), RATE, subtype="FLOAT")
            else:
                decode(a.song, mix, RATE, 2)
                duration = sf.info(mix).duration
            vocals, inst = separate(mix, stem)
            save(part("Gesang"), vocals)
            save(part("Instrumental"), inst)
        else:
            stem = old.get("stem", "htdemucs")
        source = part("Gesang")
        if a.chor and (fresh or not part("Hauptstimme").is_file()):
            step("Trenne Hauptstimme und Chor")
            import torch
            x, _ = sf.read(part("Gesang"), dtype="float32", always_2d=True)
            lead, choir = lead_voice(torch.from_numpy(x.T.copy()))
            save(part("Hauptstimme"), lead)
            save(part("Chor"), choir)
        if a.chor:
            source = part("Hauptstimme")
        step("Passe Zeiten an" if text else "Erkenne Text")
        mono = Path(tmp) / "vocals16k.wav"
        decode(source, mono, 16000, 1)
        full = None
        if a.chor:
            full = Path(tmp) / "ganz16k.wav"
            decode(part("Gesang"), full, 16000, 1)
        lines, language, heard = recognise(mono, text, language, a.modell or ("large-v3" if a.genau else "turbo"),
                                           a.genau, full)
    write_outputs(base, title, artist, language, duration, lines, heard=heard, skip=[], stem=stem,
                  mode={"genau": a.genau, "chor": a.chor})
    print("SONG " + base.name, flush=True)


VERSION = "3.1"
REPO = "waldmann100/dj-karaoke-studio"      # GitHub-Ablage für Updates
LOG = collections.deque(maxlen=200)


def log(msg):
    for line in str(msg).rstrip().splitlines():
        LOG.append(f"{time.strftime('%H:%M:%S')}  {line}")
    print(msg, flush=True)


def cpu_load(pid):
    """Prozessorlast in Prozent, None wenn nicht messbar."""
    if os.name == "nt":
        return windows_load(pid)
    try:
        r = subprocess.run(["ps", "-o", "%cpu=", "-p", str(pid)], capture_output=True, text=True, timeout=3)
        return float(r.stdout.strip().replace(",", "."))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def windows_load(pid, seen={}):
    """Wie cpu_load: verbrauchte Rechenzeit seit der letzten Messung."""
    import ctypes
    from ctypes import wintypes
    k = ctypes.windll.kernel32
    k.OpenProcess.restype = wintypes.HANDLE
    handle = k.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    t = [wintypes.FILETIME() for _ in range(4)]
    ok = k.GetProcessTimes(wintypes.HANDLE(handle), *map(ctypes.byref, t))
    k.CloseHandle(wintypes.HANDLE(handle))
    if not ok:
        return None
    used, now = sum((x.dwHighDateTime << 32) + x.dwLowDateTime for x in t[2:]) / 1e7, time.monotonic()
    before = seen.get(pid)
    seen.clear()
    seen[pid] = (used, now)
    return 100 * (used - before[0]) / max(0.1, now - before[1]) if before else None


class Jobs:
    def __init__(self, folder):
        self.folder, self.items, self.lock = folder, [], threading.Condition()
        self.next_id, self.proc = 1, None
        threading.Thread(target=self.run, daemon=True).start()

    def add(self, name, args, song=None, cleanup=None):
        with self.lock:
            if song and self.busy(song):
                raise ValueError("Dieser Song wird gerade schon verarbeitet.")
            self.items.append({"id": self.next_id, "name": name, "state": "wartet", "message": "Wartet",
                               "percent": None, "song": song, "_args": args, "_cleanup": cleanup})
            self.next_id += 1
            self.lock.notify_all()

    def busy(self, song):
        return any(j["song"] == song and j["state"] in ("wartet", "läuft") for j in self.items)

    def public(self):
        with self.lock:
            out = []
            for j in self.items:
                d = {k: v for k, v in j.items() if k[0] != "_"}
                if j["state"] == "läuft" and self.proc:
                    now = time.monotonic()
                    d["seconds"] = int(now - j["_start"])
                    quiet = now - j["_seen"]
                    if quiet > 45:
                        # lange keine Meldung: rechnet der Prozess noch?
                        if now - j["_checked"] > 5:
                            j["_checked"] = now
                            load = cpu_load(self.proc.pid)
                            if load is None or load > 3:
                                j["_busy"] = now
                        if now - max(j["_busy"], j["_seen"]) > 90:
                            d["stuck"] = True
                            d["message"] = "Hängt vermutlich. Abbrechen und neu versuchen"
                        else:
                            d["message"] += ", rechnet noch"
                out.append(d)
            return out

    def remove(self, jid):
        with self.lock:
            for j in list(self.items):
                if j["id"] == jid:
                    if j["state"] == "läuft":
                        j["state"] = "abbruch"
                        if self.proc:
                            self.proc.terminate()
                    elif j["_cleanup"]:
                        shutil.rmtree(j["_cleanup"], ignore_errors=True)
                    self.items.remove(j)

    def stop(self):
        with self.lock:
            for j in list(self.items):
                if j["state"] == "wartet":
                    self.items.remove(j)
            if self.proc:
                self.proc.terminate()

    def run(self):
        while True:
            try:
                self.step()
            except Exception:
                # ein kaputter Auftrag darf die Warteschlange nicht anhalten
                log(traceback.format_exc())
                with self.lock:
                    self.proc = None
                    for j in self.items:
                        if j["state"] == "läuft":
                            j.update(state="fehler", message="Unerwarteter Fehler, siehe Status")

    def step(self):
        while True:
            with self.lock:
                job = next((j for j in self.items if j["state"] == "wartet"), None)
                if not job:
                    self.lock.wait()
                    continue
                now = time.monotonic()
                job.update(state="läuft", message="Startet", _start=now, _seen=now, _checked=0, _busy=now)
                log(f"Verarbeite: {job['name']}")
                self.proc = subprocess.Popen(
                    # unter Windows ohne Konsolenfenster
                    [sys.executable, os.path.abspath(__file__), "--ordner", str(self.folder), *job["_args"]],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "COLUMNS": "80"},
                    **QUIET)
            stage, tail, buf = "Startet", [], b""
            while True:
                chunk = self.proc.stdout.read1(4096)
                if not chunk:
                    break
                job["_seen"] = time.monotonic()
                *parts, buf = re.split(rb"[\r\n]", buf + chunk)
                for raw in parts:
                    s = raw.decode("utf-8", "replace").strip()
                    if s.startswith("STUFE "):
                        stage = s[6:]
                        job.update(message=stage, percent=None)
                    elif s.startswith("SONG "):
                        job["song"] = s[5:]
                    elif m := re.search(r"(?:time remaining|for this track): (\d+)", s):
                        left = int(m[1])
                        job.update(message=f"{stage}, noch etwa {left // 60 + 1} min" if left > 90 else stage, percent=None)
                    elif m := re.search(r"(\d+)%\|", s):
                        load = "B/s" in s
                        job.update(message="Lade Modell (nur beim ersten Mal)" if load else stage,
                                   percent=int(m[1]))
                    elif s:
                        tail = (tail + [s])[-25:]
            if buf.strip():
                tail.append(buf.decode("utf-8", "replace").strip())
            code = self.proc.wait()
            with self.lock:
                self.proc = None
                if code == 0:
                    job.update(state="fertig", message="Fertig", percent=100)
                    log(f"Fertig: {job['name']}")
                elif job["state"] != "abbruch":
                    log("\n".join(tail))
                    job.update(state="fehler", message=(tail or ["Unbekannter Fehler"])[-1][:300])
            if job["_cleanup"]:
                shutil.rmtree(job["_cleanup"], ignore_errors=True)


# ---------- Songs ----------
TRACKS = {"original": "Original", "gesang": "Gesang", "musik": "Instrumental", "haupt": "Hauptstimme", "chor": "Chor"}
SUFFIXES = (".json", ".lrc", ".csv", ".txt", " (Original).txt", *(f" ({t}).wav" for t in TRACKS.values()))


class Library:
    def __init__(self, folder):
        self.folder, self.cache, self.lock = folder, {}, threading.RLock()
        self.mixing = threading.Lock()
        self.settings = folder / "anzeige-einstellungen.cfg"

    def path(self, sid, suffix):
        return self.folder / f"{sid}{suffix}"

    def songs(self):
        with self.lock:
            out = []
            for p in self.folder.glob("*.json"):
                try:
                    stamp = p.stat().st_mtime_ns
                    if self.cache.get(p, (None,))[0] != stamp:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        self.cache[p] = (stamp, {
                            "id": p.stem, "title": d["title"], "artist": d.get("artist") or "",
                            "duration": d["duration"], "language": d.get("language") or "",
                            "mode": d.get("mode") or {}, "stem": d.get("stem") or "htdemucs",
                            "heard": d.get("heard") or [], "skip": d.get("skip") or [],
                            "lines": sorted((l for l in d["lines"] if l), key=lambda l: l[0]["s"])})
                    out.append(self.cache[p][1])
                except (OSError, ValueError, KeyError, TypeError) as e:
                    if f"Übersprungen: {p.name}" not in "\n".join(LOG):
                        log(f"Übersprungen: {p.name} ({e})")
            return sorted(out, key=lambda s: s["title"].lower())

    def get(self, sid):
        return next((s for s in self.songs() if s["id"] == sid), None)

    def save(self, d):
        with self.lock:
            old = self.get(d["id"])
            if not old:
                raise ValueError("Diesen Song gibt es nicht mehr.")
            lines = []
            for line in d["lines"]:
                words = [{"w": " ".join(str(w["w"]).split()), "s": round(float(w["s"]), 2),
                          "e": round(float(w["e"]), 2), **({"m": w["m"]} if w.get("m") in ("u", "k", "x") else {})}
                         for w in line]
                words = [w for w in words if w["w"]]
                if any(not 0 <= w["s"] <= w["e"] < 1e5 for w in words):
                    raise ValueError("Ungültige Zeitangabe.")
                if words:
                    lines.append(words)
            write_outputs(self.path(d["id"], ""), str(d["title"]).strip() or old["title"],
                          str(d["artist"]).strip(), old["language"], old["duration"], lines, heard=old["heard"],
                          skip=[round(float(x), 2) for x in d.get("skip", old["skip"])],
                          stem=old["stem"], mode=old["mode"])

    def delete(self, sid):
        with self.lock:
            if not self.get(sid):
                raise ValueError("Diesen Song gibt es nicht mehr.")
            trash = self.folder / "_Papierkorb" / time.strftime("%Y-%m-%d %H-%M-%S")
            trash.mkdir(parents=True, exist_ok=True)
            for s in SUFFIXES:
                if self.path(sid, s).exists():
                    patient(shutil.move, self.path(sid, s), trash / f"{sid}{s}")

    def original(self, sid):
        """Original als WAV, beim ersten Mal aus Gesang und Instrumental zusammengesetzt."""
        import numpy as np
        out = self.path(sid, " (Original).wav")
        parts = [self.path(sid, " (Gesang).wav"), self.path(sid, " (Instrumental).wav")]
        with self.mixing:
            if out.is_file() or not all(p.is_file() for p in parts):
                return out
            tmp = self.path(sid, " (Original).neu")
            with wave.open(str(parts[0])) as a, wave.open(str(parts[1])) as b, wave.open(str(tmp), "wb") as w:
                if a.getparams()[:4] != b.getparams()[:4] or a.getsampwidth() != 2:
                    raise ValueError("Gesang und Instrumental passen nicht zusammen.")
                w.setparams(a.getparams())
                while x := a.readframes(1 << 18):
                    mix = np.frombuffer(x, np.int16).astype(np.int32) + np.frombuffer(b.readframes(1 << 18), np.int16)
                    w.writeframes(mix.clip(-32768, 32767).astype(np.int16).tobytes())
            swap(tmp, out)
            return out

    def peaks(self, sid, kind="Gesang"):
        """100 Pegelwerte pro Sekunde (0-255) aus der Gesangsspur."""
        import numpy as np
        with wave.open(str(self.path(sid, f" ({kind}).wav"))) as w:
            rate, ch = w.getframerate(), w.getnchannels()
            x = np.abs(np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.int32))
        step = rate // 100 * ch
        x = x[:len(x) // step * step].reshape(-1, step).max(1)
        return (x * 255 // max(1, int(x.max(initial=1)))).tolist()

    def background(self):
        for ext in ("jpg", "jpeg", "png"):
            p = self.folder / f"hintergrund.{ext}"
            if p.is_file():
                return p
        return None

    def hold(self, sid, lines):
        """Verlängert gehaltene Töne in den übergebenen Zeilen."""
        import numpy as np
        kind = "Hauptstimme" if self.path(sid, " (Hauptstimme).wav").is_file() else "Gesang"
        return hold(lines, np.array(self.peaks(sid, kind)) / 255)

    def look(self):
        """Aussehen der Beamer-Anzeige."""
        look = {"offset": 0.0, "sung": "#ffc93c", "text": "#ffffff"}
        try:
            old = json.loads(self.settings.read_text())
            look.update(old if isinstance(old, dict) else {"offset": float(old)})
        except (OSError, ValueError, TypeError):
            pass
        return look

    def set_look(self, new):
        with self.lock:
            look = self.look()
            if "offset" in new:
                look["offset"] = round(max(-5.0, min(5.0, float(new["offset"]))), 2)
            for k in ("sung", "text"):
                if k in new:
                    if not re.fullmatch(r"#[0-9a-fA-F]{6}", new[k]):
                        raise ValueError("Ungültige Farbe.")
                    look[k] = new[k].lower()
            tmp = self.settings.with_suffix(".neu")
            tmp.write_text(json.dumps(look))
            swap(tmp, self.settings)

    def clear_background(self):
        while old := self.background():
            patient(old.unlink)


class Stage:
    """Was der Beamer zeigen soll: den Track vom XDJ oder einen Song aus dem Programm."""

    def __init__(self):
        self.source, self.deck, self.app, self.at = "xdj", 0, None, 0.0

    def update(self, d):
        if d.get("source") in ("xdj", "app"):
            self.source = d["source"]
        if "deck" in d:
            self.deck = max(0, min(4, int(d["deck"])))
        if "app" in d:
            x = d["app"]
            self.app = x and {"song": str(x["song"]), "pos": float(x["pos"]), "rate": float(x["rate"])}
            self.at = time.monotonic()

    def playing(self):
        if not self.app:
            return None
        age = time.monotonic() - self.at
        if age > 10:      # Hauptfenster meldet sich nicht mehr
            return {**self.app, "rate": 0.0}
        return {**self.app, "pos": self.app["pos"] + age * self.app["rate"]}


def quality(d):
    return [f"--{k}" for k in ("genau", "chor") if d.get(k)]


# ---------- Webserver ----------
def make_handler(lib, jobs, uploads, blt_url, port, ui):
    started = time.monotonic()
    stage = Stage()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, body, ctype="application/json", code=200, extra=()):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def fail(self, msg, code=400):
            self.close_connection = True
            self.reply(msg.encode(), "text/plain; charset=utf-8", code, [("Connection", "close")])

        def send_file(self, path):
            size = path.stat().st_size
            start, end, code = 0, size - 1, 200
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes=") and "," not in rng:
                a, _, b = rng[6:].partition("-")
                try:
                    if a:
                        start, end = int(a), min(int(b), size - 1) if b else size - 1
                    else:
                        start = max(0, size - int(b))
                    code = 206
                except ValueError:
                    pass
            if start > end:
                return self.reply(b"", code=416, extra=[("Content-Range", f"bytes */{size}")])
            self.send_response(code)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 16, left))
                    if not chunk:
                        self.close_connection = True
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def guarded(self, fn):
            try:
                # andere Webseiten dürfen diesen lokalen Server nicht benutzen
                origin = self.headers.get("Origin")
                if self.headers.get("Host") not in hosts or (
                        origin and urlparse(origin).netloc not in hosts):
                    return self.fail("Nicht erlaubt.", 403)
                fn(urlparse(self.path))
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as e:
                log(f"{self.command} {self.path.split('?')[0]}: {type(e).__name__}: {e}")
                self.fail(str(e) or "Das hat nicht geklappt.")

        def do_GET(self):
            self.guarded(self.get)

        def do_POST(self):
            self.guarded(self.post)

        def do_PUT(self):
            self.guarded(self.put)

        def get(self, url):
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            html = "text/html; charset=utf-8"
            if url.path == "/":
                return self.reply(for_system(STUDIO).encode(), html)
            if url.path == "/anzeige":
                return self.reply(DISPLAY.encode(), html)
            if url.path == "/shared.js":
                return self.reply(SHARED.replace("NATIVE = false", f"NATIVE = {str(ui.active).lower()}", 1).encode(), "text/javascript; charset=utf-8")
            if url.path == "/ping":
                return self.reply({"app": "karaoke-studio"})
            if url.path == "/status":
                return self.reply({"version": VERSION, "window": ui.loaded, "uptime": int(time.monotonic() - started),
                                   "songs": len(lib.songs()), "folder": str(lib.folder),
                                   "free": round(shutil.disk_usage(lib.folder).free / 1e9),
                                   "updates": bool(REPO) and installed_app() is not None,
                                   "log": "\n".join(LOG)})
            if url.path == "/stage":
                xdj = None
                if stage.source == "xdj" or q.get("alles"):
                    try:
                        with urllib.request.urlopen(blt_url, timeout=2) as r:
                            xdj = json.load(r)
                    except (OSError, ValueError):
                        pass
                bg = lib.background()
                return self.reply({"source": stage.source, "deck": stage.deck, "app": stage.playing(), "xdj": xdj,
                                   "look": lib.look(), "open": ui.display is not None,
                                   "background": bg.stat().st_mtime_ns // 1000000 if bg else 0})
            if url.path == "/songs":
                return self.reply({"songs": [{**s, "tracks": [k for k, t in TRACKS.items()
                                                              if k == "original" or lib.path(s["id"], f" ({t}).wav").is_file()]}
                                             for s in lib.songs()]})
            if url.path == "/jobs":
                return self.reply(jobs.public())
            if url.path == "/reference" and lib.get(q.get("id")):
                p = lib.path(q["id"], " (Original).txt")
                return self.reply({"text": p.read_text(encoding="utf-8") if p.is_file() else ""})
            if url.path == "/background" and lib.background():
                return self.send_file(lib.background())
            if url.path in ("/audio", "/peaks") and lib.get(q.get("id")):
                if url.path == "/peaks":
                    return self.reply(lib.peaks(q["id"]))
                if q.get("spur") == "original":
                    p = lib.original(q["id"])
                else:
                    p = lib.path(q["id"], f" ({TRACKS.get(q.get('spur'), 'Gesang')}).wav")
                if p.is_file():
                    return self.send_file(p)
            self.reply(b"", code=404)

        def receive(self, dest, limit):
            left = int(self.headers.get("Content-Length", 0))
            if not 0 < left <= limit:
                raise ValueError("Die Datei ist leer oder zu groß.")
            with dest.open("wb") as f:
                while left:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        raise ValueError("Die Übertragung wurde unterbrochen.")
                    f.write(chunk)
                    left -= len(chunk)

        def set_background(self, tmp, ext):
            lib.clear_background()
            tmp.replace(lib.folder / f"hintergrund{ext}")

        def put(self, url):
            name = re.sub(r"[/\\:\x00]", "_", parse_qs(url.query)["name"][0]).lstrip(".")[-200:] or "song"
            if url.path == "/upload":
                token = secrets.token_hex(8)
                (uploads / token).mkdir()
                try:
                    self.receive(uploads / token / name, 1 << 30)
                except Exception:
                    shutil.rmtree(uploads / token, ignore_errors=True)
                    raise
                return self.reply({"token": token})
            if url.path == "/background":
                ext = Path(name).suffix.lower()
                if ext not in (".jpg", ".jpeg", ".png"):
                    return self.fail("Bitte ein JPG- oder PNG-Bild wählen.")
                tmp = lib.folder / ".hintergrund-neu"
                self.receive(tmp, 50 << 20)
                self.set_background(tmp, ext)
                return self.reply({})
            self.fail("Unbekannt.", 404)

        def post(self, url):
            size = int(self.headers.get("Content-Length", 0))
            if size > 20 << 20:
                return self.fail("Zu groß.")
            d = json.loads(self.rfile.read(size) or b"null")
            if url.path == "/stage":
                stage.update(d)
                if "look" in d:
                    lib.set_look(d["look"])
            elif url.path == "/background-clear":
                lib.clear_background()
            elif url.path == "/hold":
                if not lib.get(d["id"]):
                    return self.fail("Diesen Song gibt es nicht mehr.")
                return self.reply({"changed": lib.hold(d["id"], d["lines"]), "lines": d["lines"]})
            elif url.path == "/save":
                if jobs.busy(d["id"]):
                    return self.fail("Der Song wird gerade neu berechnet.", 409)
                lib.save(d)
            elif url.path == "/reference":
                if not lib.get(d["id"]):
                    return self.fail("Diesen Song gibt es nicht mehr.")
                lib.path(d["id"], " (Original).txt").write_text(str(d["text"]), encoding="utf-8")
            elif url.path == "/delete":
                if jobs.busy(d["id"]):
                    return self.fail("Der Song wird gerade neu berechnet.", 409)
                lib.delete(d["id"])
            elif url.path == "/realign":
                s = lib.get(d["id"])
                if not s or not s["lines"]:
                    return self.fail("Dieser Song hat noch keinen Text.")
                jobs.add(s["title"], [f"--neu={s['id']}", *quality(d)], song=s["id"])
            elif url.path == "/import":
                if not re.fullmatch(r"[0-9a-f]{16}", d["token"]):
                    return self.fail("Unbekannte Datei.")
                box = uploads / d["token"]
                song = next(p for p in box.iterdir())
                args = [f"--song={song}", *quality(d)]
                if d.get("text", "").strip():
                    # der Text liegt außerhalb des Song-Ordners, damit iterdir eindeutig bleibt
                    t = uploads / f"{d['token']}.txt"
                    t.write_text(d["text"], encoding="utf-8")
                    args.append(f"--text={t}")
                if re.fullmatch(r"[a-z]{2}", d.get("language") or ""):
                    args.append(f"--sprache={d['language']}")
                jobs.add(song.name, args, cleanup=box)
            elif url.path == "/job-remove":
                jobs.remove(d["id"])
            elif url.path == "/quit":
                self.close_connection = True
                self.reply({})
                threading.Thread(target=ui.quit).start()
                return
            elif url.path == "/update-check":
                latest = Update().version
                return self.reply({"current": VERSION, "latest": latest, "newer": newer(latest)})
            elif url.path == "/update":
                if any(j["state"] in ("wartet", "läuft") for j in jobs.public()):
                    return self.fail("Es wird noch ein Song verarbeitet.")
                Update().apply()
                self.close_connection = True
                self.reply({})
                threading.Thread(target=ui.quit).start()
                return
            elif url.path == "/focus":
                ui.focus()
            elif url.path == "/display":
                ui.open_display()
            elif url.path == "/fullscreen":
                ui.fullscreen()
            elif url.path == "/folder":
                if not lib.get(d["id"]):
                    return self.fail("Diesen Song gibt es nicht mehr.")
                show_file(lib.path(d["id"], " (Gesang).wav"), lib.folder)
            elif url.path == "/web":
                webbrowser.open("https://www.google.com/search?" + urlencode({"q": str(d["q"])[:300]}))
            elif url.path == "/clipboard":
                if "text" in d:
                    clipboard(str(d["text"]))
                else:
                    return self.reply({"text": clipboard()})
            elif url.path == "/pick":
                paths = [Path(p) for p in ui.pick(d["kind"])]
                if d["kind"] == "bild":
                    for p in paths:
                        tmp = lib.folder / ".hintergrund-neu"
                        shutil.copyfile(p, tmp)
                        self.set_background(tmp, p.suffix.lower())
                    return self.reply([p.name for p in paths])
                out = []
                for p in paths:
                    token = secrets.token_hex(8)
                    (uploads / token).mkdir()
                    shutil.copyfile(p, uploads / token / p.name)
                    out.append({"name": p.name, "token": token})
                return self.reply(out)
            else:
                return self.fail("Unbekannt.", 404)
            self.reply({})
    return Handler


def show_file(path, folder):
    """Zeigt eine Datei im Finder oder Explorer."""
    if sys.platform == "darwin":
        subprocess.run(["open", "-R", str(path)] if path.exists() else ["open", str(folder)], timeout=10)
    elif os.name == "nt":
        if path.exists():
            subprocess.Popen(f'explorer /select,"{path}"')
        else:
            os.startfile(folder)
    else:
        raise ValueError(f"Die Tonspuren liegen hier: {folder}")


def for_system(page):
    if os.name == "nt":
        page = page.replace("Cmd + Shift + Z", "Strg + Umschalt + Z").replace("Cmd", "Strg").replace("im Finder", "im Explorer")
    return page


# ---------- Mac-App ----------
def stop_running(port):
    """Beendet eine laufende ältere Fassung, damit nach dem Update die neue startet."""
    url = f"http://127.0.0.1:{port}/"
    try:
        with urllib.request.urlopen(url + "ping", timeout=2) as r:
            if json.load(r).get("app") != "karaoke-studio":
                return
        with urllib.request.urlopen(url + "jobs", timeout=2) as r:
            if any(j["state"] in ("wartet", "läuft") for j in json.load(r)):
                sys.exit("DJ Karaoke Studio verarbeitet gerade noch einen Song. Bitte danach noch einmal versuchen.")
        urllib.request.urlopen(url + "quit", data=b"{}", timeout=2).close()
        for _ in range(30):
            time.sleep(0.2)
            urllib.request.urlopen(url + "ping", timeout=2).close()
    except (OSError, ValueError, AttributeError):
        pass


def patient(action, *args):
    """Windows sperrt Dateien, die gerade gelesen werden: kurz warten und noch einmal versuchen."""
    for n in range(40):
        try:
            return action(*args)
        except PermissionError:
            if os.name != "nt" or n == 39:
                raise
            time.sleep(0.1)


def swap(new, old):
    patient(os.replace, new, old)


HOME = Path.home() / "DJ Karaoke Studio"      # alles an einem Ort
OLD_SONGS = Path.home() / "Karaoke"


def install(port):
    if sys.platform != "darwin":
        sys.exit("Dieser Weg geht nur auf dem Mac. Für Windows gibt es ein Installationsprogramm auf GitHub.")
    stop_running(port)
    uv = os.environ.get("UV") or shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    setup(uv, HOME, Path.home())
    print(f"\nFertig. Alles liegt in: {HOME}")
    subprocess.run(["open", "-R", str(HOME / "DJ Karaoke Studio.app")])
    subprocess.run(["open", str(HOME / "DJ Karaoke Studio.app")])


def requirements(source=None):
    head = (source or Path(__file__).read_text(encoding="utf-8")).split("# ///")[1]
    return re.findall(r'^#\s+"(.+)",$', head, re.M)


def setup(uv, home, user):
    prog, songs, models = home / "Programm", home / "Songs", home / "Modelle"
    for d in (prog, songs, models):
        d.mkdir(parents=True, exist_ok=True)
    env = {k: x for k, x in os.environ.items()
           if k not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "XDG_CACHE_HOME")}
    env.update(UV_PYTHON_INSTALL_DIR=str(prog / "python"), UV_PYTHON_PREFERENCE="only-managed")

    def run(*cmd):
        if subprocess.run([str(c) for c in cmd], env=env).returncode:
            sys.exit("\nDas Einrichten hat nicht geklappt. Deine Songs sind unverändert. "
                     "Kopier bitte die Meldung darüber.")

    print("1/4 Richte Python und die Bibliotheken ein ...", flush=True)
    venv = prog / "umgebung"
    shutil.rmtree(venv, ignore_errors=True)
    run(uv, "venv", "--python", "3.11", venv)
    python = venv / "bin/python"
    run(uv, "pip", "install", "--python", python, *requirements())
    print("2/4 Prüfe die Installation ...", flush=True)
    run(python, "-c", "import torch, demucs.pretrained, stable_whisper, webview, soundfile, imageio_ffmpeg")

    print("3/4 Lege die App an ...", flush=True)
    script = prog / "karaoke_studio.py"
    if script.resolve() != Path(__file__).resolve():
        shutil.copyfile(__file__, script)
    write_app(home / "DJ Karaoke Studio.app", prog / "symbol.png")
    print("4/4 Übernehme Songs und Modelle, räume alte Versionen auf ...", flush=True)
    adopt(home, user)


def adopt(home, user):
    """Holt Songs und Modelle aus früheren Versionen in den gemeinsamen Ordner."""
    songs, models = home / "Songs", home / "Modelle"
    songs.mkdir(parents=True, exist_ok=True)
    models.mkdir(exist_ok=True)
    earlier = [user / "CDJ Karaoke Studio", user / "Karaoke Studio"]      # frühere Namen
    left = 0
    for before in earlier:
        move_into(before / "Modelle", models)
        left += move_into(before / "Songs", songs)
    left += move_into(user / "Karaoke", songs)
    cache = user / ".cache"
    for old, new in ((cache / "whisper/large-v3-turbo.pt", models / "whisper/large-v3-turbo.pt"),
                     (cache / "torch/hub/checkpoints/955717e8-8726e21a.th",
                      models / "torch/hub/checkpoints/955717e8-8726e21a.th")):
        if old.is_file() and not new.exists():
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(old, new)

    shutil.rmtree(user / "Applications/Karaoke Studio.app", ignore_errors=True)
    shutil.rmtree(user / "Library/Application Support/Karaoke Studio", ignore_errors=True)
    for before in filter(Path.is_dir, earlier):
        shutil.rmtree(before / "Programm", ignore_errors=True)
        shutil.rmtree(before / f"{before.name}.app", ignore_errors=True)
        (before / ".DS_Store").unlink(missing_ok=True)
        if not any(before.iterdir()):
            before.rmdir()
    if left:
        print(f"Hinweis: {left} Datei(en) gab es im neuen Ordner schon. Sie liegen noch im bisherigen Ordner.")

def installed_app():
    """Pfad der eingerichteten App, None beim direkten Start aus einer Datei."""
    here = Path(__file__).resolve().parent
    if os.name == "nt":
        return here if here.name == "Programm" and (here / "python/pythonw.exe").is_file() else None
    app = here.parent / "DJ Karaoke Studio.app"
    return app if here.name == "Programm" and app.is_dir() else None


def newer(version):
    def numbers(x):
        return [int(n) for n in x.split(".")]
    return numbers(version) > numbers(VERSION)


class Update:
    """Lädt die Fassung aus der GitHub-Ablage und tauscht das Programm aus."""

    def __init__(self):
        if not REPO or not installed_app():
            raise ValueError("Updates gehen nur in der eingerichteten App.")
        url = f"https://raw.githubusercontent.com/{REPO}/main/karaoke_studio.py"
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                self.source = r.read(20 << 20).decode("utf-8")
        except OSError as e:
            raise ValueError(f"GitHub ist nicht erreichbar ({e}). Hast du Internet?") from e
        m = re.search(r'^VERSION = "(\d+(?:\.\d+)*)"$', self.source, re.M)
        if not m:
            raise ValueError("Auf GitHub liegt keine gültige Fassung.")
        self.version = m[1]

    def apply(self):
        if not newer(self.version):
            raise ValueError("Du hast schon die neueste Version.")
        try:
            compile(self.source, "karaoke_studio.py", "exec")
        except SyntaxError as e:
            raise ValueError("Die Fassung auf GitHub ist beschädigt, es wurde nichts geändert.") from e
        script = Path(__file__).resolve()
        need = requirements(self.source)
        if need != requirements():
            log("Aktualisiere Bibliotheken ...")
            own = Path(__file__).with_name("uv.exe" if os.name == "nt" else "uv")
            uv = str(own) if own.is_file() else shutil.which("uv") or str(Path.home() / ".local/bin/uv")
            r = subprocess.run([uv, "pip", "install", "--break-system-packages", "--python", sys.executable, *need],
                               capture_output=True, text=True, errors="replace", **QUIET)
            if r.returncode:
                log(r.stderr)
                raise ValueError("Die Bibliotheken ließen sich nicht aktualisieren. Details stehen im Status.")
        new = script.with_name("karaoke_studio.neu")
        new.write_text(self.source, encoding="utf-8")
        shutil.copyfile(script, script.with_name("karaoke_studio_vorher.py"))
        new.replace(script)
        log(f"Version {self.version} installiert, starte neu.")
        if os.name == "nt":
            subprocess.Popen([sys.executable, str(script), "--neustart"], close_fds=True, cwd=str(script.parent),
                             creationflags=0x00000008 | 0x00000200, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        subprocess.Popen(["/bin/sh", "-c", 'while kill -0 "$1" 2>/dev/null; do sleep 0.3; done; sleep 1; open "$2"',
                          "sh", str(os.getpid()), str(installed_app())], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def move_into(src, dst):
    """Verschiebt den Inhalt, überschreibt nichts. Liefert die Zahl der übrigen Dateien."""
    if not src.is_dir():
        return 0
    for p in list(src.iterdir()):
        if p.name == ".DS_Store":
            p.unlink()
        elif not (dst / p.name).exists():
            shutil.move(p, dst / p.name)
        elif p.is_dir():
            move_into(p, dst / p.name)
    left = sum(p.is_file() for p in src.rglob("*"))
    if not left:
        shutil.rmtree(src)
    return left


LAUNCHER = """#!/bin/bash
cd "$(dirname "$0")/../../../Programm" 2>/dev/null
for PY in "$PWD/umgebung/bin/python" "$PWD/python/bin/python3"; do
  if [ -x "$PY" ] && [ -f karaoke_studio.py ]; then
    exec "$PY" -u "$PWD/karaoke_studio.py" >> "$PWD/protokoll.txt" 2>&1
  fi
done
osascript -e 'display alert "DJ Karaoke Studio ist nicht vollständig" message "Die App muss im Ordner DJ Karaoke Studio liegen bleiben. Bitte installiere sie neu."'
exit 1
"""


def write_app(app, picture):
    icon = base64.b64decode(ICON)
    picture.write_bytes(icon)
    (app / "Contents/MacOS").mkdir(parents=True, exist_ok=True)
    (app / "Contents/Resources").mkdir(exist_ok=True)
    chunk = b"ic09" + struct.pack(">I", len(icon) + 8) + icon      # 512 x 512 Pixel
    (app / "Contents/Resources/symbol.icns").write_bytes(b"icns" + struct.pack(">I", len(chunk) + 8) + chunk)
    (app / "Contents/Info.plist").write_bytes(plistlib.dumps({
        "CFBundleName": "DJ Karaoke Studio", "CFBundleDisplayName": "DJ Karaoke Studio",
        "CFBundleIdentifier": "local.dj-karaoke.studio", "CFBundleExecutable": "start",
        "CFBundleIconFile": "symbol", "CFBundlePackageType": "APPL", "CFBundleVersion": VERSION,
        "CFBundleShortVersionString": VERSION, "NSHighResolutionCapable": True,
        "NSAppTransportSecurity": {"NSAllowsArbitraryLoads": True},
        # das Dock-Symbol meldet das Programmfenster selbst an, sonst gäbe es zwei
        "LSUIElement": True}))
    start = app / "Contents/MacOS/start"
    start.write_text(LAUNCHER)
    start.chmod(0o755)
    os.utime(app)


# ---------- Fenster ----------
def clipboard(text=None):
    if os.name == "nt":
        shell = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
        utf8 = "[Console]::InputEncoding=[Console]::OutputEncoding=New-Object Text.UTF8Encoding $false;"
        if text is None:
            r = subprocess.run([*shell, utf8 + "[Console]::Write((Get-Clipboard -Raw))"],
                               capture_output=True, timeout=15, **QUIET)
            return r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
        subprocess.run([*shell, utf8 + "Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
                       input=text.encode(), timeout=15, **QUIET)
        return None
    if sys.platform != "darwin":
        raise RuntimeError("Die Zwischenablage geht hier nur mit der Tastatur.")
    env = {**os.environ, "LC_CTYPE": "UTF-8", "LC_ALL": "en_US.UTF-8"}
    if text is None:
        return subprocess.run(["pbpaste"], capture_output=True, env=env, timeout=5).stdout.decode("utf-8", "replace")
    subprocess.run(["pbcopy"], input=text.encode(), env=env, timeout=5)


class Ui:
    """Eigenes Programmfenster. Ohne Fenster (active = False) läuft alles im Browser."""
    active = False
    window = display = awake = None
    loaded = False      # Seite wird im eigenen Fenster wirklich angezeigt
    closing_since = 0.0

    def __init__(self):
        self.done = threading.Event()

    def run(self, url):
        import webview
        if sys.platform == "darwin":
            from Foundation import NSBundle
            NSBundle.mainBundle().infoDictionary()["CFBundleName"] = "DJ Karaoke Studio"
        elif os.name == "nt":
            import ctypes
            # eigenes Symbol in der Taskleiste statt dem von Python
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("local.dj-karaoke.studio")
        icon = Path(__file__).with_name("symbol.ico" if os.name == "nt" else "symbol.png")
        if not icon.is_file() and os.name != "nt":
            icon = Path(tempfile.gettempdir()) / "karaoke-studio-symbol.png"
            icon.write_bytes(base64.b64decode(ICON))
        self.webview, self.url, self.active = webview, url, True
        self.window = webview.create_window("DJ Karaoke Studio", url, width=1360, height=860, min_size=(900, 600),
                                            background_color="#0f1216", text_select=True)
        self.window.events.closing += self.on_closing
        self.window.events.loaded += self.on_loaded
        self.window.events.closed += self.quit
        webview.start(icon=str(icon) if icon.is_file() else None)
        self.done.set()

    def on_loaded(self):
        self.loaded = True

    def on_closing(self):
        # Erst die Seite speichern und nachfragen lassen. Ein zweiter Klick schließt sofort.
        now = time.monotonic()
        if self.done.is_set() or 1 < now - self.closing_since < 30:
            return True
        self.closing_since = now
        threading.Thread(target=self.ask_page, daemon=True).start()
        return False

    def ask_page(self):
        try:
            self.window.evaluate_js("closeApp(); 0")
        except Exception as e:
            log(f"Fenster antwortet nicht: {e}")
            self.quit()

    def quit(self):
        if self.done.is_set():
            return
        self.done.set()
        self.stay_awake(False)
        if self.active:
            for w in list(self.webview.windows):
                try:
                    w.destroy()
                except Exception as e:
                    log(f"Fenster schließen: {e}")

    def focus(self):
        if self.window:
            self.window.restore()
            self.window.show()

    def pick(self, kind):
        types = ("Bilder (*.jpg;*.jpeg;*.png)" if kind == "bild"
                 else "Audiodateien (*.mp3;*.wav;*.aif;*.aiff;*.flac;*.m4a;*.aac;*.ogg)",)
        mode = getattr(self.webview, "FileDialog", None)
        mode = mode.OPEN if mode else self.webview.OPEN_DIALOG
        return self.window.create_file_dialog(mode, allow_multiple=kind != "bild", file_types=types) or []

    def open_display(self):
        if self.display:
            self.display.restore()
            self.display.show()
            return
        screens = self.webview.screens
        self.display = self.webview.create_window(
            "Karaoke-Anzeige", self.url + "anzeige", width=1100, height=640, background_color="#000000",
            screen=screens[1] if len(screens) > 1 else None)
        self.display.events.closed += self.display_closed
        self.stay_awake(True)

    def display_closed(self):
        self.display = None
        self.stay_awake(False)

    def fullscreen(self):
        if self.display:
            self.display.toggle_fullscreen()

    def stay_awake(self, on):
        # verhindert, dass der Bildschirm während der Anzeige dunkel wird
        if self.awake:
            self.awake.terminate() if hasattr(self.awake, "terminate") else self.awake.set()
            self.awake = None
        if on and sys.platform == "darwin":
            self.awake = subprocess.Popen(["caffeinate", "-di", "-w", str(os.getpid())])
        elif on and os.name == "nt":
            self.awake = threading.Event()
            threading.Thread(target=self.awake_windows, args=(self.awake,), daemon=True).start()

    @staticmethod
    def awake_windows(stop):
        import ctypes
        while not stop.wait(30):
            ctypes.windll.kernel32.SetThreadExecutionState(0x1 | 0x2)      # System und Bildschirm wach halten


def default_folder():
    here = Path(__file__).resolve().parent
    if here.name == "Programm" and (here.parent / "Songs").is_dir():
        return here.parent / "Songs"
    return HOME / "Songs" if (HOME / "Songs").is_dir() else OLD_SONGS


def main():
    if sys.stdout is None or sys.stderr is None:
        # pythonw unter Windows hat keine Ausgabe: alles ins Protokoll
        sys.stdout = sys.stderr = open(Path(__file__).with_name("protokoll.txt"), "a", encoding="utf-8",
                                       errors="replace", buffering=1)
    for t, e in (("audio/wav", ".wav"), ("text/javascript", ".js"), ("image/png", ".png"), ("image/jpeg", ".jpg")):
        mimetypes.add_type(t, e)
    p = argparse.ArgumentParser(description="DJ Karaoke Studio: Songs einlesen, Texte bearbeiten, Anzeige")
    p.add_argument("--installieren", action="store_true", help="als Mac-App einrichten")
    p.add_argument("--ordner", type=Path, default=default_folder())
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--blt", default="http://127.0.0.1:17081/params.json", help="Adresse von Beat Link Trigger")
    p.add_argument("--browser", action="store_true", help="im Browser statt im eigenen Fenster")
    p.add_argument("--kein-browser", action="store_true", help="nur den Server starten")
    for name in ("--song", "--text"):
        p.add_argument(name, type=Path, help=argparse.SUPPRESS)
    p.add_argument("--neu", help=argparse.SUPPRESS)
    p.add_argument("--sprache", help=argparse.SUPPRESS)
    p.add_argument("--modell", help=argparse.SUPPRESS)
    for name in ("--genau", "--chor", "--neustart", "--beenden", "--nach-installation"):
        p.add_argument(name, action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.installieren:
        return install(a.port)
    if a.beenden:
        return stop_running(a.port)
    if a.nach_installation:
        return adopt(Path(__file__).resolve().parent.parent, Path.home())
    a.ordner = a.ordner.resolve()
    models = Path(__file__).resolve().parent.parent / "Modelle"
    if models.is_dir():
        os.environ.update(XDG_CACHE_HOME=str(models), TORCH_HOME=str(models / "torch"),
                          HF_HOME=str(models / "huggingface"), HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    a.ordner.mkdir(parents=True, exist_ok=True)
    if a.song or a.neu:
        return work(a)

    url = f"http://127.0.0.1:{a.port}/"
    if a.neustart:
        # nach einem Update warten, bis die alte Fassung beendet ist
        for _ in range(100):
            try:
                urllib.request.urlopen(url + "ping", timeout=1).close()
            except OSError:
                break
            time.sleep(0.3)
    try:
        with urllib.request.urlopen(url + "ping", timeout=2) as r:
            if json.load(r).get("app") == "karaoke-studio":
                print("DJ Karaoke Studio läuft schon.")
                if a.browser:
                    webbrowser.open(url)
                elif not a.kein_browser:
                    urllib.request.urlopen(url + "focus", data=b"{}", timeout=5).close()
                return
    except (OSError, ValueError, AttributeError):
        pass
    lib, jobs, ui = Library(a.ordner), Jobs(a.ordner), Ui()
    with tempfile.TemporaryDirectory(prefix="karaoke-", ignore_cleanup_errors=True) as tmp:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", a.port),
                                         make_handler(lib, jobs, Path(tmp), a.blt, a.port, ui))
        except OSError:
            sys.exit(f"Port {a.port} ist von einem anderen Programm belegt.")
        server.daemon_threads = True
        log(f"DJ Karaoke Studio {VERSION}: {url}")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            if not a.browser and not a.kein_browser:
                try:
                    ui.run(url)
                except Exception:
                    log(traceback.format_exc())
                    log("Das eigene Fenster geht nicht, öffne stattdessen den Browser.")
                    ui.active = False
            if not ui.active:
                if not a.kein_browser:
                    webbrowser.open(url)
                ui.done.wait()
        except KeyboardInterrupt:
            pass
        ui.stay_awake(False)
        jobs.stop()
        time.sleep(0.3)      # letzte Antwort noch ausliefern
        server.shutdown()


# Programmsymbol (PNG)
ICON = (
    "iVBORw0KGgoAAAANSUhEUgAAAgAAAAIACAYAAAD0eNT6AAAABmJLR0QA/wD/AP+gvaeTAAAgAElEQVR4nOzdd5xkVZk38N+5t27l"
    "2Ll7ZnryAEMQYWAiMKwEhyyKYQEJAgaUYEDXgK6rILqua9hddXfdNa2vuqLgrriIojKEGQFFkjBMDt0zHaurK1fd8/5RMwg4lbpv"
    "3VS/7+fjx31979x6uvvWPc899znPAYiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiI"
    "iIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiI"
    "iIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiOjwhNUB"
    "kPXklg0+jKfmQ+oLAGUBgHlQ0AMdXRDoBNAFyBAgYgf/iRdAyOKwiejP0gAKB//vyYP/7zFIjEHBKHQcgCJ2Qdd3AOoOdIZ2iaX3"
    "5C2OmSzGBKCNSAkFj61eBl05DhKvAsSxgDwWEPN5LRC1FQnInRDKHyHlkwCegCL/iBUPPi8EpNXBkTl403cx+eiJQejBkyDlOkCs"
    "AeQaAHGr4yIi25oA8BAgHoLAgyiVNos1D2etDopagwmAy8jfrVuEMs6AwBkANgAIWx0TETlWDhIbIXAfJO4TqzY+ZnVAZBwmAC4g"
    "N61dAaG8CVK+HsBCq+MhItfaCuBH0MX3xeoHHrc6GJodJgAOJR8+9SgI/a0QeCOARVbHQ0TtRrwA6D+Aqn9brHj4T1ZHQ81jAuAg"
    "8v71fgRL50PiOgi8hn8/IrKJxyDxdQSC3xWvujdtdTDUGA4gDiAfXr8AavlGSHkli/iIyMYmAPmfKMkvirUP7bQ6GKqNCYCNyYdP"
    "OQGKvAnAWwB4rI6HiKhBOoCfQcpPi1UPPmJ1MHR4TABsSG5aewqE+CQk1lsdCxHRLP0SQrlVnPzbh6wOhF6OCYCNyIfXrYSCjwI4"
    "z+pYiIgMJXEfVPERcdIDm60OhSqYANiAfOTUpRDlzwHiQqtjISJqIQmJH0PFB8RJG7dZHUy7YwJgIXn/+jCCpfcD+BAAn9XxEBGZ"
    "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"
    "ml0YfzPENuL5mzD9b5jWNWnXoUVERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERE"
    "RERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERE"
    "RERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERETC6f8AVTdZ"
    "G7b7KYUAAAAASUVORK5CYII=")

# ---------- Seiten ----------
SHARED = r"""const NATIVE = false;
const key = s => (s || "").normalize("NFKC").toLowerCase()
  .replace(/\.(mp3|wav|aiff?|flac|m4a)$/, "").replace(/^\s*\d{2,3}[\s._-]+/, "")
  // das exportierte Instrumental gehört zum selben Text
  .replace(/\s*\(?\s*instrumental\s*\)?\s*$/, "")
  .replace(/[^\p{L}\p{N}]/gu, "");
function findSong(songs, track) {
  const t = key(track.title), at = key((track.artist || "") + " " + track.title);
  if (!t) return {};
  const hits = songs.filter(s => {
    const st = key(s.title), sat = key((s.artist || "") + " " + s.title);
    if (st === t) return !s.artist || !track.artist || key(s.artist) === key(track.artist);
    return sat === t || sat === at || st === at;
  });
  const ok = hits.filter(s => !track.duration || Math.abs(s.duration - track.duration) <= 3);
  return {song: ok[0], wrongLength: hits.length > 0 && !ok.length};
}
function view(lines, t) {
  // letzte Zeile, die schon begonnen hat
  let i = -1;
  while (i + 1 < lines.length && lines[i + 1][0].s <= t) i++;
  const end = i >= 0 ? lines[i][lines[i].length - 1].e : 0;
  const nxt = lines[i + 1];
  const pause = nxt ? nxt[0].s - end : Infinity;
  if (i >= 0 && (t < end + 0.25 || (pause > 4 && t < end + 1.2))) return {now: i, next: pause <= 4 ? i + 1 : -1};
  if (!nxt) return {now: -1, next: -1};
  const wait = nxt[0].s - t;
  if (pause <= 4 || wait <= 4) {
    const after = lines[i + 2], e = nxt[nxt.length - 1].e;
    return {now: i + 1, next: after && after[0].s - e <= 4 ? i + 2 : -1,
            dots: pause > 4 && wait <= 3 ? Math.ceil(wait) : 0};
  }
  return {now: -1, next: -1};
}
function buildLine(el, line, fill) {
  el.textContent = "";
  const out = [];
  (line || []).forEach((w, n) => {
    if (n) el.append(" ");
    const s = document.createElement("span");
    s.className = "w"; s.textContent = w.w;
    if (fill) { const b = document.createElement("b"); b.textContent = w.w; b.setAttribute("aria-hidden", "true"); s.append(b); out.push(b); }
    el.append(s);
  });
  return out;
}
function fillLine(els, line, t) {
  line.forEach((w, n) => {
    const f = Math.min(1, Math.max(0, (t - w.s) / Math.max(0.08, w.e - w.s)));
    const c = f >= 1 ? "inset(-20% -10% -20% 0)" : `inset(-20% ${(100 - f * 100).toFixed(1)}% -20% 0)`;
    if (els[n].style.clipPath !== c) els[n].style.clipPath = c;
  });
}
function pickPlayer(state, deck) {
  const all = Object.values(state.players || {});
  if (deck) return all.find(p => p.number === deck);
  const loaded = all.filter(p => p.track);
  return loaded.find(p => p["is-playing"] && p["is-tempo-master"]) ||
         loaded.find(p => p["is-playing"]) ||
         loaded.find(p => p["is-tempo-master"]) || loaded[0];
}
const playerRate = p => p["is-playing"] ? (p["pitch-multiplier"] || 1) * (p["is-playing-backwards"] ? -1 : 1) : 0;
"""

STUDIO = r"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8"><title>DJ Karaoke Studio</title>
<style>
*{box-sizing:border-box;margin:0}
html{color-scheme:dark}
:root{--bg:#0f1216;--side:#161a20;--box:#1e242c;--line:#343d48;--text:#f2f4f7;--soft:#aab3bf;--hot:#ffc93c;--bad:#ff8d7a;--ok:#7ddc9a}
html,body{height:100%}
body{background:var(--bg);color:var(--text);font:15px/1.45 "Avenir Next","Segoe UI","Helvetica Neue",Arial,sans-serif;display:grid;grid-template-columns:290px minmax(0,1fr);overflow:hidden}
button,input,select,textarea{font:inherit;color:inherit}
button,select{background:var(--box);border:1px solid var(--line);border-radius:6px;padding:6px 12px;cursor:pointer;white-space:nowrap}
button:hover{border-color:#66727f}
button:disabled{opacity:.45;cursor:default}
button.main{background:var(--hot);color:#1d1600;border-color:var(--hot);font-weight:600}
:focus-visible{outline:2px solid var(--hot);outline-offset:1px}
input,textarea{background:#0b0e12;border:1px solid var(--line);border-radius:6px;padding:6px 10px;min-width:0}
[hidden]{display:none!important}
aside{background:var(--side);border-right:1px solid var(--line);display:flex;flex-direction:column;gap:12px;padding:16px;min-height:0}
#drop{border:1.5px dashed #56616e;border-radius:8px;padding:16px;text-align:center;width:100%;white-space:normal;background:none}
#drop.over{border-color:var(--hot);background:#2a2617}
#drop small{color:var(--soft);display:block}
#jobs{display:grid;gap:8px;max-height:35vh;overflow:auto}
.job{background:var(--box);border-radius:6px;padding:8px 10px;font-size:13px}
.job b{display:block;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.job .row{display:flex;justify-content:space-between;gap:8px;align-items:center;color:var(--soft)}
.job .row span{overflow-wrap:anywhere}
.job.fehler .row span{color:var(--bad)}
.job button{padding:1px 8px;font-size:12px}
.job progress{width:100%;height:6px;accent-color:var(--hot);margin-top:4px}
#songs{flex:1;overflow:auto;list-style:none;padding:2px;margin:0 -2px}
#songs button{width:100%;text-align:left;background:none;border-color:transparent;white-space:normal;padding:8px 10px}
#songs button:hover{background:var(--box)}
#songs button[aria-current=true]{background:var(--box);border-color:var(--hot)}
#songs small{display:block;color:var(--soft)}
#foot{display:grid;gap:8px;border-top:1px solid var(--line);padding-top:12px}
#xdj{font-size:13px;color:var(--soft)}
#stagev{overflow:auto;padding:20px;display:grid;grid-template-columns:minmax(320px,1.15fr) minmax(300px,1fr);gap:24px;align-content:start}
@media (max-width:1080px){#stagev{grid-template-columns:minmax(0,1fr)}}
#stagev h1{font-size:22px;grid-column:1/-1}
#stagev h2{font-size:15px;margin-bottom:8px}
#stagev section+section{margin-top:22px}
#stagev p{color:var(--soft)}
#screen{position:relative;aspect-ratio:16/9;background:#000;border:1px solid var(--line);border-radius:8px;overflow:hidden}
#screen iframe{position:absolute;inset:0;width:100%;height:100%;border:0;pointer-events:none}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:10px}
.seg{display:flex}.seg button{border-radius:0;margin-left:-1px}.seg button:first-child{border-radius:6px 0 0 6px;margin-left:0}.seg button.last{border-radius:0 6px 6px 0}
.seg button[aria-pressed=true]{background:#5a4a16;border-color:var(--hot);position:relative}
#pos{width:100%;margin-top:10px;accent-color:var(--hot);padding:0}
#ptime,#offset{font-variant-numeric:tabular-nums}
.color{display:grid;grid-template-columns:120px 1fr;gap:8px 12px;align-items:center;margin-top:10px}
.sw{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.sw button{width:30px;height:30px;padding:0;border-radius:50%;border:2px solid var(--line)}
.sw button[aria-pressed=true]{border-color:var(--text);box-shadow:0 0 0 2px var(--bg),0 0 0 4px var(--text)}
.sw input{width:44px;height:30px;padding:2px}
#foot .two{display:grid;grid-template-columns:1fr 1fr;gap:8px}
main{display:flex;flex-direction:column;min-height:0;min-width:0}
#empty{margin:auto;max-width:440px;text-align:center;color:var(--soft)}
#empty h1{color:var(--text);font-size:24px;margin-bottom:8px}
#editor{display:flex;flex-direction:column;min-height:0;flex:1}
#head{display:flex;gap:10px;align-items:end;padding:14px 20px;flex-wrap:wrap}
#head label{display:grid;font-size:13px;color:var(--soft);flex:1 1 160px}
#head label input{color:var(--text);font-size:15px}
#saved{font-size:13px;color:var(--soft);min-width:84px;padding-bottom:8px}
#previewbox{height:92px;display:flex;align-items:center;justify-content:center;text-align:center;font-size:30px;font-weight:700;line-height:1.25;padding:0 20px;background:#090b0e;overflow:hidden}
.w{position:relative;display:inline-block;white-space:pre}
.w b{font-weight:inherit;position:absolute;left:0;top:0;color:var(--hot);white-space:pre;clip-path:inset(-20% 100% -20% 0)}
#wave{display:block;width:100%;height:150px;background:#0b0e12;touch-action:none;border-block:1px solid var(--line)}
#bar{display:flex;gap:8px;align-items:center;padding:10px 20px;flex-wrap:wrap}
#track{display:flex}#track button{border-radius:0;margin-left:-1px}
#track button:first-child{border-radius:6px 0 0 6px;margin-left:0}#track button.last{border-radius:0 6px 6px 0}
#track button[aria-pressed=true]{background:#5a4a16;border-color:var(--hot);position:relative}
#time{font-variant-numeric:tabular-nums;min-width:112px}
#bar .gap{flex-basis:100%;height:0}
#tapinfo{background:#2a2617;border-block:1px solid #6b5a1e;padding:8px 20px}
#lines{flex:1;overflow:auto;padding:4px 20px 20px;list-style:none;border-top:1px solid var(--line)}
#lines li{display:grid;grid-template-columns:36px 62px minmax(0,1fr) auto;gap:8px;align-items:center;padding:3px 6px;border-radius:6px}
#lines li.sel{background:var(--box)}
#lines li.play time{color:var(--hot)}
#lines time{font-variant-numeric:tabular-nums;color:var(--soft);font-size:13px}
#lines input{width:100%;background:transparent;border-color:transparent;font-size:16px}
#lines li:hover input,#lines input:focus{border-color:var(--line);background:#0b0e12}
#lines li button{padding:3px 8px;background:none;border-color:transparent;color:var(--soft)}
#lines li button:hover{border-color:var(--line);color:var(--text)}
#lines li.off input{color:var(--soft);text-decoration:line-through}
#lines li.extra{border:1px dashed #56616e;margin:3px 0}#lines li.extra p{padding:4px 10px;color:var(--soft)}#lines li.extra b{color:var(--text);font-weight:600}
#lines li.extra button.add{color:var(--ok)}
#todo{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:8px 20px;border-top:1px solid var(--line)}#todo p{margin-right:auto;color:var(--soft)}
#lines .check{color:var(--hot);border-color:#6b5a1e;font-size:13px}
#lines .acts{visibility:hidden}
#lines li:hover .acts,#lines li.sel .acts,#lines li:focus-within .acts{visibility:visible}
dialog{margin:auto;background:var(--side);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:22px;width:min(560px,92vw)}
dialog::backdrop{background:rgba(0,0,0,.65)}
dialog h2{font-size:19px;margin-bottom:10px}
dialog p,dialog li{color:var(--soft)}
dialog ul{padding-left:18px;margin:8px 0;max-height:22vh;overflow:auto}
dialog label{display:grid;gap:4px;margin-top:12px}
dialog .tick{display:flex;gap:8px;align-items:center}dialog .hint{font-size:13px;margin-top:8px}
dialog textarea{min-height:150px;resize:vertical}
dialog .end{display:flex;justify-content:end;gap:8px;margin-top:18px}
dialog dl{display:grid;grid-template-columns:auto 1fr;gap:6px 16px}
dialog dt{font-weight:600}dialog dd{margin:0;color:var(--soft)}
#dcmp{width:min(1080px,94vw);height:min(760px,90vh)}
#dcmp[open]{display:grid;grid-template-rows:auto minmax(0,1fr) auto;gap:12px}
#dcmp h2{margin:0}
#cgrid{display:grid;grid-template-columns:minmax(220px,1fr) minmax(0,1.7fr);gap:18px;min-height:0}
#cleft{display:flex;flex-direction:column;gap:8px;min-height:0}
#cleft textarea{flex:1;min-height:80px;resize:none}
#cright{overflow:auto;min-height:0}
#cright h3{font-size:15px;margin:14px 0 6px}#cright h3:first-child{margin-top:0}
.diff{display:grid;grid-template-columns:36px minmax(0,1fr) auto;gap:8px;align-items:center;padding:8px;background:var(--box);border-radius:6px;margin-bottom:6px}
.diff p{color:var(--soft);overflow-wrap:anywhere}.diff p+p{color:var(--text)}
.diff del{color:var(--bad)}.diff ins{color:var(--ok);text-decoration:none;font-weight:600}
.diff .do{display:flex;gap:6px}.diff button{padding:3px 9px}
#dcmp .end{margin:0;flex-wrap:wrap}#cinfo{margin-right:auto;align-self:center}
#alive{display:flex;align-items:center;gap:8px;text-align:left;font-size:13px}
#alive::before{content:"";width:10px;height:10px;border-radius:50%;background:var(--ok);flex:none}
#alive.warn::before{background:var(--hot)}#alive.dead::before{background:var(--bad)}
#dead{position:fixed;top:0;left:0;right:0;z-index:5;background:#7a2416;color:#fff;padding:10px 20px;text-align:center}
#log{background:#0b0e12;border:1px solid var(--line);border-radius:6px;padding:10px;max-height:30vh;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 Menlo,monospace;margin-top:14px}
#dstat{width:min(680px,92vw)}
</style></head><body>
<div id="dead" role="alert" hidden>DJ Karaoke Studio antwortet nicht mehr. Starte die App neu. Ein Browserfenster verbindet sich danach von selbst wieder.</div>
<aside>
  <button id="drop">Songs hierher ziehen<small>oder klicken zum Auswählen</small></button>
  <input type="file" id="file" multiple accept="audio/*,.mp3,.wav,.aif,.aiff,.flac,.m4a" hidden>
  <div id="jobs" aria-live="polite"></div>
  <input id="search" type="search" placeholder="Song suchen" aria-label="Song suchen">
  <ul id="songs"></ul>
  <div id="foot">
    <button id="update" hidden>Nach Updates suchen</button>
    <button id="alive" title="Status und Protokoll">Programm läuft</button>
    <p id="xdj">XDJ: suche Verbindung ...</p>
    <div class="two"><button id="tostage" class="main">Beamer</button><button id="quit">Beenden</button></div>
    <input type="file" id="bgfile" accept="image/jpeg,image/png" hidden>
  </div>
</aside>
<main>
  <div id="empty"><h1>DJ Karaoke Studio</h1><p>Wähle links einen Song aus oder zieh eine Audiodatei hinein.</p></div>
  <div id="stagev" hidden>
    <h1>Beamer</h1>
    <div>
      <div id="screen"></div>
      <div class="flow"><button id="show" class="main">Beamer-Fenster öffnen</button><button id="full">Vollbild an/aus</button><button id="back">Zurück zum Editor</button></div>
      <p id="sstatus" style="margin-top:12px" role="status"></p>
    </div>
    <div>
      <section><h2>Was läuft?</h2>
        <span class="seg" id="source" role="group" aria-label="Quelle"><button data-v="xdj">XDJ</button><button data-v="app" class="last">Dieser Computer</button></span>
        <div id="pxdj"><div class="flow"><span>Player</span><span class="seg" id="deck" role="group" aria-label="Player"><button data-v="0">Automatisch</button><button data-v="1">1</button><button data-v="2">2</button><button data-v="3">3</button><button data-v="4" class="last">4</button></span></div>
          <p style="margin-top:10px">Der Ton kommt vom XDJ. Für Karaoke lädst du dort das Instrumental, der Text wird trotzdem gefunden.</p></div>
        <div id="papp"><p id="ptitle" style="margin-top:10px"></p>
          <div class="flow"><button id="pplay" class="main">Abspielen</button><button id="pstop">Stopp</button><span id="ptime"></span></div>
          <input type="range" id="pos" min="0" max="1" step="0.1" value="0" aria-label="Position">
          <div class="flow"><span>Ton</span><span class="seg" id="ptrack" role="group" aria-label="Tonspur"><button data-v="musik">Instrumental</button><button data-v="original">Original</button><button data-v="gesang">Gesang</button><button data-v="chor">Chor</button></span></div></div>
      </section>
      <section><h2>Text-Zeitpunkt</h2><div class="flow"><button id="oback">Später</button><span id="offset"></span><button id="ofwd">Früher</button><button id="ozero">Zurücksetzen</button></div></section>
      <section><h2>Farben</h2><div class="color"><span>Gesungen</span><div class="sw" id="csung"></div><span>Noch nicht gesungen</span><div class="sw" id="ctext"></div></div>
        <div class="flow"><button id="creset">Standardfarben</button></div></section>
      <section><h2>Hintergrund</h2><div class="flow"><button id="bgbtn">Bild wählen</button><button id="bgclear">Schwarz</button></div></section>
    </div>
  </div>
  <section id="editor" hidden>
    <div id="head">
      <label>Titel (wie in rekordbox)<input id="title"></label>
      <label>Interpret<input id="artist"></label>
      <span id="saved" role="status"></span>
      <button id="undo" title="Cmd + Z">Rückgängig</button><button id="redo" title="Cmd + Shift + Z">Wiederholen</button>
      <button id="del">Song löschen</button>
    </div>
    <div id="previewbox"><div id="preview"></div></div>
    <canvas id="wave" aria-label="Zeitleiste mit Wörtern"></canvas>
    <div id="bar">
      <button id="play" class="main">Abspielen</button><span id="time"></span>
      <span id="track" role="group" aria-label="Tonspur"><button data-t="original" aria-pressed="false">Original</button><button data-t="gesang" aria-pressed="true">Gesang</button><button data-t="musik" aria-pressed="false">Instrumental</button><button data-t="haupt" aria-pressed="false" hidden>Hauptstimme</button><button data-t="chor" aria-pressed="false" hidden>Chor</button></span>
      <button id="folder" title="Zeigt die Tonspuren dieses Songs im Finder">Ordner öffnen</button>
      <select id="speed" aria-label="Tempo"><option value="1">100 %</option><option value=".75">75 %</option><option value=".5">50 %</option></select>
      <select id="zoom" aria-label="Zoom"><option value="4">4 Sekunden</option><option value="8" selected>8 Sekunden</option><option value="16">16 Sekunden</option><option value="40">40 Sekunden</option></select>
      <span class="gap"></span>
      <button id="earlier" title="Markierte Zeile 0,05 s früher">Zeile früher</button><button id="later" title="Markierte Zeile 0,05 s später">Zeile später</button>
      <button id="tap">Zeiten einklopfen</button><button id="holdbtn" title="Verlängert Wörter, deren Ton gehalten wird">Lange Töne anpassen</button><button id="realign">Zeiten neu berechnen</button><button id="compare">Mit Original vergleichen</button><button id="help">Hilfe</button>
    </div>
    <div id="tapinfo" hidden>Drück die <b>Leertaste</b> genau dann, wenn das markierte Wort beginnt. <b>Esc</b> beendet und übernimmt die Zeiten.</div>
    <div id="todo" hidden><p id="todotext"></p><button id="nextcheck">Nächste prüfen</button><button id="addheard">Alle gehörten Stellen einfügen</button><button id="deloff">Nicht gesungene Zeilen löschen</button></div>
    <ol id="lines"></ol>
  </section>
</main>
<audio id="audio" preload="auto"></audio>
<dialog id="dimport"><form method="dialog"><h2>Songs verarbeiten</h2><ul id="ifiles"></ul>
  <label>Sprache<select id="ilang"><option value="">automatisch erkennen</option><option value="de">Deutsch</option><option value="en">Englisch</option><option value="es">Spanisch</option><option value="fr">Französisch</option><option value="it">Italienisch</option><option value="tr">Türkisch</option></select></label>
  <label>Genauigkeit<select id="iqual"><option value="">Schnell</option><option value="genau">Genau (dauert mehrfach so lange)</option></select></label>
  <label class="tick"><input type="checkbox" id="ichor"> Hauptstimme vom Chor trennen</label>
  <p class="hint">Beim ersten Mal lädt „Genau“ etwa 5 GB Modelle, die Chor-Trennung etwa 2 GB.</p>
  <label id="itextl">Text einfügen (optional, macht das Ergebnis genauer)<textarea id="itext" placeholder="Eine Zeile pro Karaoke-Zeile"></textarea></label>
  <div class="end"><button value="no">Abbrechen</button><button value="yes" class="main">Verarbeiten</button></div></form></dialog>
<dialog id="dcmp"><h2>Mit Originaltext vergleichen</h2>
  <div id="cgrid"><div id="cleft"><label for="cref" style="margin:0">Originaltext hier einfügen</label>
    <textarea id="cref" placeholder="Eine Zeile pro Karaoke-Zeile. Angaben wie [Refrain] werden ignoriert."></textarea>
    <button id="cweb">1. Text im Web suchen und dort kopieren</button><button id="cpaste">2. Kopierten Text einfügen</button></div>
    <div id="cright" aria-live="polite"></div></div>
  <div class="end"><p id="cinfo"></p><button id="creplace">Ganzen Text ersetzen</button><button id="call">Alle Vorschläge übernehmen</button><button id="cclose" class="main">Schließen</button></div></dialog>
<dialog id="dstat"><h2>Status</h2><dl id="slist"></dl><pre id="log" tabindex="0" aria-label="Protokoll"></pre>
  <div class="end"><button id="scopy">Bericht kopieren</button><button id="sclose" class="main">Schließen</button></div></dialog>
<dialog id="dask"><form method="dialog"><h2 id="askh"></h2><p id="askp"></p><div class="end"><button value="no">Abbrechen</button><button value="yes" class="main" id="asky"></button></div></form></dialog>
<dialog id="dre"><form method="dialog"><h2>Zeiten neu berechnen</h2>
  <p>Alle Zeiten werden automatisch an deinen Text angepasst. Von Hand gesetzte Zeiten werden ersetzt, „Rückgängig“ holt sie zurück.</p>
  <label>Genauigkeit<select id="rqual"><option value="">Schnell</option><option value="genau">Genau (dauert mehrfach so lange)</option></select></label>
  <label class="tick"><input type="checkbox" id="rchor"> Hauptstimme vom Chor trennen</label>
  <p class="hint">„Genau“ trennt auch Gesang und Musik noch einmal besser, falls das noch nicht geschehen ist.</p>
  <div class="end"><button value="no">Abbrechen</button><button value="yes" class="main">Neu berechnen</button></div></form></dialog>
<dialog id="dhelp"><form method="dialog"><h2>So bearbeitest du</h2><dl>
  <dt>Wort ändern</dt><dd>In die Zeile klicken und tippen. Die Zeiten der übrigen Wörter bleiben.</dd>
  <dt>Enter</dt><dd>Teilt die Zeile an der Schreibmarke. Am Zeilenende entsteht eine neue Zeile.</dd>
  <dt>Rücktaste</dt><dd>Am Zeilenanfang: verbindet mit der Zeile davor.</dd>
  <dt>Zeitleiste</dt><dd>Wort ziehen verschiebt es, am Rand ziehen ändert Anfang oder Ende. Klick in die Wellenform springt dorthin, Scrollen blättert.</dd>
  <dt>Leertaste</dt><dd>Abspielen und Pause (wenn kein Textfeld aktiv ist).</dd>
  <dt>O, G, I, H, C</dt><dd>Schaltet auch während der Wiedergabe um: Original, Gesang, Instrumental, Hauptstimme, Chor.</dd>
  <dt>Genau</dt><dd>Größeres Sprachmodell, sauberere Trennung und lautgenaue Wortanfänge (Deutsch, Englisch, Französisch, Spanisch, Italienisch).</dd>
  <dt>Einklopfen</dt><dd>Startet 2 Sekunden vor der markierten Zeile. Tempo 75 % macht es leichter.</dd>
  <dt>Vergleichen</dt><dd>Originaltext einfügen: Du siehst Zeile für Zeile, was abweicht, und übernimmst nur, was stimmt.</dd>
  <dt>Zeit prüfen</dt><dd>Steht an Zeilen, die im Gesang nicht sicher wiedergefunden wurden. Kurz anhören und bei Bedarf einklopfen.</dd>
  <dt>Ohne Text</dt><dd>Gestrichelte Zeilen zeigen Gesang, zu dem kein Text da ist. „Einfügen“ legt dort eine Zeile an, die du ändern kannst.</dd>
  <dt>Durchgestrichen</dt><dd>Steht im Text, wird im Song aber nicht gesungen. Erscheint nicht auf dem Beamer.</dd>
  <dt>Lange Töne</dt><dd>„Lange Töne anpassen“ verlängert Wörter bis zu der Stelle, an der der Ton wirklich endet.</dd>
  <dt>Beamer</dt><dd>Song, Tonspur, Farben und Hintergrund stellst du unter „Beamer“ ein. Das Beamer-Fenster zeigt nur Text und Bild.</dd>
  <dt>Neu berechnen</dt><dd>Passt alle Zeiten automatisch an deinen korrigierten Text an. Zeiten von Hand gehen dabei verloren, „Rückgängig“ holt sie zurück.</dd>
</dl><div class="end"><button class="main">Schließen</button></div></form></dialog>
<script src="/shared.js"></script>
<script>
const $ = id => document.getElementById(id), audio = $("audio"), cv = $("wave"), cx = cv.getContext("2d");
let songs = [], cur = null, undo = [], redo = [], sel = 0, peaks = [], start = 0, tap = null, drag = null;
let saveTimer = null, saving = null, jobs = [], known = new Set(), firstPoll = true, files = [], shown = null, els = [], prevTime = "";
const api = async (url, opt) => {
  const r = await fetch(url, {cache: "no-store", ...opt});
  if (!r.ok) throw new Error((await r.text()) || "Das hat nicht geklappt.");
  return r.json();
};
const post = (url, data) => api(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});
const fmt = t => `${Math.floor(t / 60)}:${(Math.floor(t * 10) / 10 % 60).toFixed(1).padStart(4, "0")}`;
const r2 = x => Math.round(x * 100) / 100;
function ask(h, p, yes, no = true) {
  $("askh").textContent = h; $("askp").textContent = p; $("asky").textContent = yes;
  $("dask").querySelector("[value=no]").hidden = !no;
  const d = $("dask"); d.returnValue = "no"; d.showModal();
  return new Promise(res => d.addEventListener("close", () => res(d.returnValue === "yes"), {once: true}));
}
const oops = e => ask("Das hat nicht geklappt", e.message === "Failed to fetch" || e.message === "Load failed" ? "DJ Karaoke Studio läuft nicht mehr. Starte es neu." : e.message, "OK", false);

// ---------- Songliste ----------
async function loadSongs() {
  songs = (await api("/songs")).songs; listSongs();
}
function listSongs() {
  const q = $("search").value.toLowerCase(), ul = $("songs"); ul.textContent = "";
  for (const s of songs) {
    if (q && !(s.title + " " + s.artist).toLowerCase().includes(q)) continue;
    const li = document.createElement("li"), b = document.createElement("button"), sm = document.createElement("small");
    b.textContent = s.title; sm.textContent = [s.artist, fmt(s.duration).split(".")[0]].filter(Boolean).join(" · ");
    b.append(sm); b.setAttribute("aria-current", !!cur && cur.id === s.id);
    b.onclick = () => openSong(s.id).catch(oops); li.append(b); ul.append(li);
  }
}
$("search").oninput = listSongs;
async function openSong(id, keepUndo) {
  if (tap) endTap();
  await flush();
  const s = (await api("/songs")).songs.find(x => x.id === id);
  if (!s) return;
  const same = cur && cur.id === id;
  if (!same || !keepUndo) { undo = []; redo = []; }
  cur = structuredClone(s); sel = 0;
  showView(); $("saved").textContent = "";
  if (!same) {
    audio.pause(); start = 0; peaks = []; if (!cur.tracks.includes(track)) track = "gesang";
    $("track").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.t === track)); setTrack(0);
    api("/peaks?id=" + encodeURIComponent(id)).then(p => { if (cur && cur.id === id) { peaks = p; if (document.activeElement?.closest("#lines") == null && !tap && !drag) render(); } }).catch(() => {});
  }
  showTracks(); render(); listSongs(); lockUI();
}
let track = "gesang", pending = null;
function setTrack(t, play = false) {
  // pending merkt sich Stelle und Wiedergabe, auch wenn schnell hintereinander umgeschaltet wird
  const p = pending = {t, play};
  audio.src = `/audio?id=${encodeURIComponent(cur.id)}&spur=${track}`;
  audio.onloadedmetadata = () => {
    if (pending !== p) return;
    pending = null; audio.currentTime = p.t; audio.playbackRate = +$("speed").value; if (p.play) audio.play();
  };
  audio.onerror = () => {
    if (pending !== p) return;
    pending = null; oops(new Error("Diese Tonspur fehlt im Ordner des Songs."));
  };
}
function showTracks() {
  const all = [...$("track").children]; all.forEach(b => { b.hidden = !cur.tracks.includes(b.dataset.t); b.classList.remove("last"); });
  all.filter(b => !b.hidden).at(-1)?.classList.add("last");
  if (!cur.tracks.includes(track)) chooseTrack("gesang");
}
function chooseTrack(t) {
  if (t === track || (cur && !cur.tracks.includes(t))) return;
  track = t; $("track").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.t === t));
  if (cur) setTrack(pending ? pending.t : audio.currentTime, pending ? pending.play : !audio.paused);
}

// ---------- Ändern und Speichern ----------
const snap = () => JSON.stringify({title: cur.title, artist: cur.artist, lines: cur.lines, skip: cur.skip});
function change(fn) {
  const before = snap(); fn(); commit(before);
}
function commit(before) {
  cur.lines = cur.lines.filter(l => l.length);
  cur.lines.sort((a, b) => a[0].s - b[0].s);
  if (snap() === before) return render();
  undo.push(before); if (undo.length > 200) undo.shift(); redo = [];
  render(); later();
}
function step(from, to) {
  if (!from.length || tap) return;
  to.push(snap()); Object.assign(cur, JSON.parse(from.pop())); render(); later();
}
function later() { $("saved").textContent = "Speichert ..."; clearTimeout(saveTimer); saveTimer = setTimeout(() => flush().catch(() => {}), 600); }
async function flush() {
  if (saving) await saving.catch(() => {});
  if (!saveTimer || !cur) return;
  clearTimeout(saveTimer); saveTimer = null;
  const c = cur;
  saving = post("/save", {id: c.id, title: c.title, artist: c.artist, lines: c.lines, skip: c.skip});
  try { await saving; if (!saveTimer) $("saved").textContent = "Gespeichert"; loadSongs().catch(() => {}); }
  catch (e) { $("saved").textContent = "Nicht gespeichert"; saveTimer = saveTimer || setTimeout(() => flush().catch(() => {}), 4000); throw e; }
  finally { saving = null; }
}
addEventListener("beforeunload", e => { if (saveTimer || saving) { flush().catch(() => {}); e.preventDefault(); } });
for (const f of ["title", "artist"]) $(f).onchange = () => {
  const v = $(f).value.trim();
  if (f === "title" && !v) return render();
  change(() => { cur[f] = v; });
};
$("undo").onclick = () => step(undo, redo);
$("redo").onclick = () => step(redo, undo);

// ---------- Zeilen ----------
const rowOf = i => $("lines").querySelector(`[data-i="${i}"]`);
let active = [];
// m: "u" = Zeit unsicher, "k" = von Hand bestätigt
const off = l => l[0].m === "x";      // "x" = kommt im Song nicht vor, wird nicht angezeigt
const unsure = l => l[0].m !== "k" && !off(l) && (l[0].m === "u" || l.some((w, i) => w.e - w.s < 0.03 || (i && w.s - l[i - 1].e > 4)));
const text = l => l.map(w => w.w).join(" ");
const flat = () => cur.lines.filter(l => !off(l)).flat();
function retime(old, words, lo, hi) {
  // unveränderte Wörter behalten ihre Zeit, neue verteilen sich auf die Lücke
  const n = old.length, m = words.length, same = (i, j) => old[i].w.toLowerCase() === words[j].toLowerCase();
  const L = Array.from({length: n + 1}, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = same(i, j) ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const pairs = []; let i = 0, j = 0;
  while (i < n && j < m) same(i, j) ? pairs.push([i++, j++]) : L[i + 1][j] >= L[i][j + 1] ? i++ : j++;
  pairs.push([n, m]);
  const out = []; let pi = 0, pj = 0;
  for (const [a, b] of pairs) {
    const O = old.slice(pi, a), N = words.slice(pj, b);
    if (N.length === O.length) N.forEach((w, k) => out.push({...O[k], w}));
    else if (N.length) {
      let s, e; const need = 0.12 * N.length, prev = out[out.length - 1], next = old[a];
      if (O.length) { s = O[0].s; e = O[O.length - 1].e; }
      else {
        s = prev ? prev.e : Math.max(lo, next ? next.s - 0.3 * N.length : lo);
        e = next ? next.s : Math.min(hi, s + 0.3 * N.length);
        if (e - s < need && prev) { s = prev.s + (prev.e - prev.s) / 2; prev.e = r2(s); }
        if (e - s < need && next) { e = next.s + (next.e - next.s) / 2; next.s = r2(e); }
      }
      const sum = N.reduce((x, w) => x + w.length + 1, 0); let t = s;
      N.forEach(w => { const d = (e - s) * (w.length + 1) / sum; out.push({w, s: r2(t), e: r2(t + d)}); t += d; });
    }
    if (a < n) out.push({...old[a], w: words[b]});
    pi = a + 1; pj = b + 1;
  }
  return out;
}
const bounds = i => {
  const a = cur.lines.slice(0, i).findLast(l => !off(l)), b = cur.lines.slice(i + 1).find(l => !off(l));
  return [a ? a.at(-1).e : 0, b ? b[0].s : cur.duration];
};
// Stellen, an denen gesungen wird, aber keine Zeile steht
function extras() {
  if (!peaks.length) return [];
  const B = 20, n = Math.ceil(cur.duration * B), loud = new Uint8Array(n), step = 100 / B, words = active.flat();
  for (let i = 0; i < n; i++) { let m = 0; for (let k = i * step; k < (i + 1) * step; k++) m = Math.max(m, peaks[k] || 0); loud[i] = m; }
  words.forEach((w, k) => {
    // kurze Lücken zwischen zwei Wörtern und das Ausklingen zählen zum Wort
    const next = words[k + 1], to = next && next.s - w.e < 0.45 ? next.s : w.e + 0.2;
    for (let i = Math.max(0, Math.floor((w.s - 0.1) * B)); i < Math.min(n, Math.ceil(to * B)); i++) loud[i] = 0;
  });
  const lonely = cur.heard.filter(w => !words.some(x => x.s - 0.1 < (w.s + w.e) / 2 && (w.s + w.e) / 2 < x.e + 0.1));
  const spans = []; let from = -1, last = -1, top = 0;
  for (let i = 0; i <= n; i++) {
    if (i < n && loud[i] > 45) { if (from < 0) { from = i; top = 0; } last = i; top = Math.max(top, loud[i]); }
    else if (from >= 0 && (i === n || i - last > 0.5 * B)) {
      const s = from / B, e = (last + 1) / B, said = lonely.some(w => (w.s + w.e) / 2 > s - 0.2 && (w.s + w.e) / 2 < e + 0.2);
      if (e - s >= (said ? 0.25 : 0.5) && (said || top > 75)) spans.push([s, e]);
      from = -1;
    }
  }
  const out = [];
  for (const [s, e] of spans) {
    const words = lonely.filter(w => (w.s + w.e) / 2 > s - 0.2 && (w.s + w.e) / 2 < e + 0.2);
    let part = [];
    const push = () => { if (part.length) out.push({s: part[0].s, e: part.at(-1).e, words: part}); part = []; };
    for (const w of words) {
      if (part.length && (w.s - part.at(-1).e > 0.7 || text(part).length + w.w.length > 37)) push();
      part.push(w);
    }
    push();
    if (!words.length) out.push({s, e, words: null});
  }
  return out.filter(x => !cur.skip.some(t => Math.abs(t - x.s) < 0.15));
}
function insertExtra(x) {
  const [lo, hi] = [flat().filter(w => w.s < x.s).at(-1)?.e ?? 0, flat().find(w => w.s >= x.s)?.s ?? cur.duration];
  const fit = t => r2(Math.max(lo, Math.min(hi, t)));
  const l = x.words ? x.words.map(w => ({w: w.w, s: fit(w.s), e: fit(w.e)})) : [{w: "Text", s: fit(x.s), e: fit(x.e)}];
  l[0].m = "k"; cur.lines.push(l); return l;
}
function setText(i, v) {
  const words = v.trim().split(/\s+/).filter(Boolean);
  if (text(cur.lines[i]) !== words.join(" ")) cur.lines[i] = retime(structuredClone(cur.lines[i]), words, ...bounds(i));
}
function addAfter(i) {
  const lo = i >= 0 ? cur.lines[i].at(-1).e : 0, hi = cur.lines[i + 1] ? cur.lines[i + 1][0].s : cur.duration;
  let s = lo, e = Math.min(hi, lo + 1.5);
  if (e - s < 0.3 && i >= 0) { const w = cur.lines[i].at(-1); s = r2(w.s + (w.e - w.s) / 2); w.e = s; e = Math.max(e, s + 0.05); }
  cur.lines.splice(i + 1, 0, [{w: "Neu", s: r2(s), e: r2(e)}]);
}
function focusLine(i, pos) {
  const el = rowOf(i)?.querySelector("input");
  if (el) { el.focus(); pos === "all" ? el.select() : el.setSelectionRange(pos, pos); }
}
function render() {
  if (!cur) return;
  sel = Math.max(0, Math.min(sel, cur.lines.length - 1));
  $("title").value = cur.title; $("artist").value = cur.artist;
  $("undo").disabled = !undo.length; $("redo").disabled = !redo.length;
  const ol = $("lines"), top = ol.scrollTop; shown = null;
  active = cur.lines.filter(l => !off(l));
  const more = extras(), rows = cur.lines.map((l, i) => {
    const li = document.createElement("li"), p = document.createElement("button"), t = document.createElement("time"),
      inp = document.createElement("input"), acts = document.createElement("span"), add = document.createElement("button"), rm = document.createElement("button");
    p.textContent = "▶"; p.setAttribute("aria-label", "Zeile abspielen"); t.textContent = fmt(l[0].s);
    inp.value = text(l); inp.setAttribute("aria-label", "Zeile " + (i + 1));
    add.textContent = "+"; add.title = "Neue Zeile danach"; add.setAttribute("aria-label", add.title);
    rm.textContent = "Löschen"; acts.className = "acts"; acts.append(add, rm);
    const side = document.createElement("span"); side.append(acts);
    if (unsure(l)) {
      const c = document.createElement("button"); c.className = "check"; c.textContent = "Zeit prüfen";
      c.title = "Die Zeiten dieser Zeile sind unsicher. Anhören, bei Bedarf einklopfen. Ein Klick blendet den Hinweis aus.";
      c.onclick = () => change(() => { l[0].m = "k"; }); side.prepend(c);
    }
    p.onclick = () => { select(i); audio.currentTime = Math.max(0, l[0].s - 0.3); audio.play(); };
    inp.onfocus = () => { select(i); if (audio.paused) { audio.currentTime = l[0].s; reveal(l[0].s); } };
    inp.onchange = () => { if (inp.isConnected) { const v = inp.value; change(() => setText(i, v)); } };
    inp.onkeydown = e => {
      const at = inp.selectionStart;
      if (e.key === "Enter") {
        e.preventDefault(); const v = inp.value, a = v.slice(0, at).trim(), b = v.slice(at).trim();
        inp.onchange = null;
        if (a && b) {
          change(() => {
            const k = a.split(/\s+/).length; setText(i, a + " " + b);
            const all = cur.lines[i]; cur.lines.splice(i, 1, all.slice(0, k), all.slice(k));
          }); focusLine(i + 1, 0);
        } else if (a) { change(() => { setText(i, v); addAfter(i); }); focusLine(i + 1, "all"); }
        else render();
      } else if (e.key === "Backspace" && at === 0 && inp.selectionEnd === 0 && i > 0) {
        e.preventDefault(); const v = inp.value, n = text(cur.lines[i - 1]).length + 1; inp.onchange = null;
        change(() => { setText(i, v); cur.lines.splice(i - 1, 2, [...cur.lines[i - 1], ...cur.lines[i]]); }); focusLine(i - 1, n);
      } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
        const n = i + (e.key === "ArrowUp" ? -1 : 1);
        if (cur.lines[n]) { e.preventDefault(); inp.blur(); focusLine(n, 0); }
      } else if (e.key === "Escape") { inp.value = text(cur.lines[i]); inp.blur(); }
    };
    add.onclick = () => { change(() => addAfter(i)); focusLine(i + 1, "all"); };
    rm.onclick = () => change(() => cur.lines.splice(i, 1));
    li.append(p, t, inp, side); li.dataset.i = i; li.classList.toggle("sel", i === sel);
    if (off(l)) { li.classList.add("off"); t.textContent = "–"; p.disabled = true; inp.title = "Diese Zeile kommt im Song offenbar nicht vor und wird auf dem Beamer nicht angezeigt. Wird sie doch gesungen: Zeile anklicken und einklopfen."; }
    return li;
  });
  const extraRow = x => {
    const li = document.createElement("li"), p = document.createElement("button"), t = document.createElement("time"), d = document.createElement("p"), o = document.createElement("span"), a = document.createElement("button"), n = document.createElement("button");
    li.className = "extra"; p.textContent = "▶"; p.setAttribute("aria-label", "Stelle abspielen"); t.textContent = fmt(x.s);
    p.onclick = () => { audio.currentTime = Math.max(0, x.s - 0.3); audio.play(); };
    if (x.words) { const b = document.createElement("b"); b.textContent = text(x.words); d.append("Gehört, aber ohne Zeile: ", b); } else d.textContent = `Gesang ohne Text (${(x.e - x.s).toFixed(1).replace(".", ",")} s)`;
    a.className = "add"; a.textContent = "Einfügen"; n.textContent = "Ignorieren";
    a.onclick = () => { let l; change(() => { l = insertExtra(x); }); focusLine(cur.lines.indexOf(l), "all"); };
    n.onclick = () => change(() => { cur.skip = [...cur.skip, r2(x.s)]; });
    o.append(a, n); li.append(p, t, d, o); return li;
  };
  // Lücken zeitlich zwischen die Zeilen einsortieren
  const all = []; let q = 0;
  cur.lines.forEach((l, i) => { if (!off(l)) while (q < more.length && more[q].s < l[0].s) all.push(extraRow(more[q++])); all.push(rows[i]); });
  while (q < more.length) all.push(extraRow(more[q++]));
  ol.replaceChildren(...all);
  const nu = cur.lines.filter(unsure).length, no = cur.lines.filter(off).length, nh = more.filter(x => x.words).length;
  $("todo").hidden = !(nu + no + more.length);
  $("todotext").textContent = [nu && `${nu} ${nu === 1 ? "Zeile" : "Zeilen"} zu prüfen`, more.length && `${more.length} ${more.length === 1 ? "Stelle" : "Stellen"} ohne Text`, no && `${no} ${no === 1 ? "Zeile" : "Zeilen"} nicht im Song`].filter(Boolean).join(" · ");
  $("nextcheck").hidden = !nu; $("addheard").hidden = !nh; $("deloff").hidden = !no;
  $("addheard").onclick = () => change(() => more.filter(x => x.words).forEach(insertExtra));
  if (!cur.lines.length) {
    const li = document.createElement("li"), b = document.createElement("button");
    li.style.display = "block"; b.textContent = "Erste Zeile anlegen"; b.onclick = () => { change(() => addAfter(-1)); focusLine(0, "all"); };
    li.append(b); ol.append(li);
  }
  ol.scrollTop = top; lockUI();
}
function select(i) {
  sel = i; [...$("lines").children].forEach(li => li.classList.toggle("sel", li.dataset.i === String(i)));
}
function nudge(d) {
  if (!cur.lines[sel]) return;
  const line = cur.lines[sel], [lo, hi] = bounds(sel);
  d = d < 0 ? Math.max(d, Math.min(0, lo - line[0].s)) : Math.min(d, Math.max(0, hi - line.at(-1).e));
  change(() => { line.forEach(w => { w.s = r2(w.s + d); w.e = r2(w.e + d); }); if (line[0].m) line[0].m = "k"; });
}
$("deloff").onclick = () => change(() => { cur.lines = cur.lines.filter(l => !off(l)); });
$("nextcheck").onclick = () => {
  const order = [...cur.lines.keys()].filter(i => unsure(cur.lines[i])), i = order.find(i => i > sel) ?? order[0];
  select(i); rowOf(i).scrollIntoView({block: "center"}); audio.currentTime = Math.max(0, cur.lines[i][0].s - 0.5); audio.play();
};
$("holdbtn").onclick = async () => {
  $("holdbtn").blur();
  try {
    const before = snap(), id = cur.id, d = await post("/hold", {id, lines: active});
    if (!cur || cur.id !== id || snap() !== before) return;
    if (!d.changed) return void await ask("Lange Töne anpassen", "Alle gehaltenen Töne passen schon.", "OK", false);
    change(() => active.forEach((l, i) => l.forEach((w, k) => { w.e = d.lines[i][k].e; })));
    await ask("Lange Töne anpassen", `${d.changed} ${d.changed === 1 ? "Wort wurde" : "Wörter wurden"} verlängert. „Rückgängig“ nimmt es zurück.`, "OK", false);
  } catch (e) { oops(e); }
};
$("earlier").onclick = () => nudge(-0.05); $("later").onclick = () => nudge(0.05);

// ---------- Zeitleiste ----------
const span = () => +$("zoom").value, X = t => (t - start) / span() * cv.clientWidth, T = x => start + x / cv.clientWidth * span();
const clampStart = s => Math.max(0, Math.min(s, Math.max(0, cur.duration - span())));
function reveal(t) { if (t < start || t > start + span() * 0.8) start = clampStart(t - span() * 0.2); }
const BOX = 98, BOXH = 40;
function draw() {
  const r = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== Math.round(W * r)) cv.width = Math.round(W * r);
  if (cv.height !== Math.round(H * r)) cv.height = Math.round(H * r);
  cx.setTransform(r, 0, 0, r, 0, 0); cx.clearRect(0, 0, W, H);
  cx.fillStyle = "#4d6f8f";
  for (let x = 0; x < W; x++) {
    const a = Math.floor(T(x) * 100), b = Math.max(a + 1, Math.floor(T(x + 1) * 100)); let m = 0;
    for (let k = a; k < b; k++) m = Math.max(m, peaks[k] || 0);
    const h = m / 255 * 62; if (h) cx.fillRect(x, 46 - h / 2, 1, h);
  }
  cx.font = "11px Helvetica Neue,Arial"; cx.textBaseline = "top";
  const st = [0.5, 1, 2, 5].find(s => s / span() * W > 60) || 10;
  cx.fillStyle = "#aab3bf";
  for (let t = Math.ceil(start / st) * st; t < start + span(); t += st) { cx.fillRect(X(t), 84, 1, 6); cx.fillText(fmt(t), X(t) + 4, 82); }
  cx.font = "14px Avenir Next,Helvetica Neue,Arial"; cx.textBaseline = "middle";
  const now = pending ? pending.t : audio.currentTime;
  cur.lines.forEach((l, li) => (off(l) && !(tap && tap.l === li)) || l.forEach((w, wi) => {
    const a = X(w.s), b = X(w.e); if (b < 0 || a > W) return;
    const nextTap = tap && tap.l === li && tap.w === wi, on = now >= w.s && now < w.e;
    cx.fillStyle = nextTap || (on && !tap) ? "#ffc93c" : li === sel ? "#44546a" : "#29313b";
    cx.beginPath(); cx.roundRect(a + .5, BOX, Math.max(3, b - a - 1), BOXH, 4); cx.fill();
    if (b - a > 14) {
      cx.save(); cx.beginPath(); cx.rect(a + 2, BOX, b - a - 4, BOXH); cx.clip();
      cx.fillStyle = nextTap || (on && !tap) ? "#1d1600" : "#f2f4f7"; cx.fillText(w.w, a + 6, BOX + BOXH / 2); cx.restore();
    }
  }));
  cx.fillStyle = "#ff6b57"; cx.fillRect(X(now) - 1, 0, 2, H);
}
function hit(x, y) {
  if (y < BOX - 4) return null;
  let best = null;
  cur.lines.forEach((l, li) => off(l) || l.forEach((w, wi) => {
    const a = X(w.s), b = X(w.e), edge = Math.min(7, (b - a) / 3);
    if (x < a - 3 || x > b + 3) return;
    const c = {li, wi, w, mode: x < a + edge ? "s" : x > b - edge ? "e" : "move"};
    if (!best || (x >= a && x <= b)) best = c;
  }));
  return best;
}
cv.onpointerdown = e => {
  if (!cur || tap || busy()) return;
  document.activeElement?.blur?.();
  const h = hit(e.offsetX, e.offsetY); cv.setPointerCapture(e.pointerId);
  if (!h) { drag = {seek: true}; audio.currentTime = Math.max(0, Math.min(cur.duration, T(e.offsetX))); return; }
  select(h.li); rowOf(h.li)?.scrollIntoView({block: "nearest"});
  const all = flat(), k = all.indexOf(h.w);
  drag = {...h, before: snap(), x: e.offsetX, s: h.w.s, e: h.w.e, prev: all[k - 1], next: all[k + 1], pe: all[k - 1]?.e, ns: all[k + 1]?.s};
};
cv.onpointermove = e => {
  if (!cur) return;
  if (!drag) { const h = hit(e.offsetX, e.offsetY); cv.style.cursor = !h ? "pointer" : h.mode === "move" ? "grab" : "ew-resize"; return; }
  if (drag.seek) { audio.currentTime = Math.max(0, Math.min(cur.duration, T(e.offsetX))); return; }
  const d = (e.offsetX - drag.x) / cv.clientWidth * span(), w = drag.w, {prev, next, pe, ns} = drag;
  if (drag.mode === "move") {
    const m = Math.max((prev ? pe : 0) - drag.s, Math.min(d, (next ? ns : cur.duration) - drag.e));
    if ((prev ? pe : 0) - drag.s <= (next ? ns : cur.duration) - drag.e) { w.s = r2(drag.s + m); w.e = r2(drag.e + m); }
  } else if (drag.mode === "s") {
    w.s = r2(Math.max(prev ? prev.s + 0.04 : 0, Math.min(drag.s + d, drag.e - 0.04))); if (prev) prev.e = Math.min(pe, w.s);
  } else {
    w.e = r2(Math.min(next ? next.e - 0.04 : cur.duration, Math.max(drag.e + d, drag.s + 0.04))); if (next) next.s = Math.max(ns, w.e);
  }
};
cv.onpointerup = cv.onpointercancel = () => { const d = drag; drag = null; if (d && !d.seek) { const f = cur.lines[d.li][0]; if (f.m && snap() !== d.before) f.m = "k"; commit(d.before); } };
cv.addEventListener("wheel", e => { if (!cur) return; e.preventDefault(); start = clampStart(start + (Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY) / cv.clientWidth * span()); }, {passive: false});

// ---------- Abspielen, Einklopfen ----------
const toggle = () => audio.paused ? audio.play() : audio.pause();
$("play").onclick = () => { toggle(); $("play").blur(); };
$("track").querySelectorAll("button").forEach(b => { b.onclick = () => { b.blur(); chooseTrack(b.dataset.t); }; });
$("folder").onclick = () => { $("folder").blur(); post("/folder", {id: cur.id}).catch(oops); };
$("speed").onchange = () => { audio.playbackRate = +$("speed").value; $("speed").blur(); };
$("zoom").onchange = () => { start = clampStart(audio.currentTime - span() * 0.3); $("zoom").blur(); };
audio.onplay = audio.onpause = () => { $("play").textContent = audio.paused ? "Abspielen" : "Pause"; };
audio.onended = () => { if (tap) endTap(); };
$("tap").onclick = () => {
  $("tap").blur(); if (tap) return endTap(); if (!cur.lines[sel]) return;
  tap = {l: sel, w: 0, before: snap(), n: 0}; $("tapinfo").hidden = false; $("tap").textContent = "Fertig";
  audio.currentTime = Math.max(0, cur.lines[sel][0].s - 2); audio.play(); lockUI();
};
function doTap() {
  const l = cur.lines[tap.l], w = l[tap.w], t = r2(audio.currentTime), prev = l[tap.w - 1] || (tap.n ? tap.last : null);
  if (prev && t <= prev.s) return;
  const d = t - w.s;
  l.slice(tap.w).forEach(x => { x.s = r2(x.s + d); x.e = r2(x.e + d); });
  if (prev) prev.e = l[tap.w - 1] ? t : Math.min(prev.e, t);
  tap.n++; tap.last = w; select(tap.l); rowOf(tap.l)?.scrollIntoView({block: "nearest"});
  if (tap.w === l.length - 1 && w.e - w.s < 0.1) w.e = r2(w.s + 0.3);
  if (++tap.w >= l.length) { l[0].m = "k"; do tap.l++; while (cur.lines[tap.l] && off(cur.lines[tap.l])); tap.w = 0; if (!cur.lines[tap.l]) endTap(); }
}
function endTap() {
  const b = tap.before, n = tap.n; tap = null; audio.pause(); $("tapinfo").hidden = true; $("tap").textContent = "Zeiten einklopfen";
  if (n) { let p = 0; flat().forEach(w => { w.s = r2(Math.max(w.s, p)); w.e = r2(Math.max(w.e, w.s + 0.04)); p = w.e; }); }
  commit(b);
}
addEventListener("keydown", e => {
  if (document.querySelector("dialog[open]")) return;
  const field = ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName);
  if (mode === "stage") {
    if (e.code === "Space" && !field && e.target.tagName !== "BUTTON" && stage.source === "app") { e.preventDefault(); $("pplay").click(); }
    return;
  }
  if (!cur) return;
  if (tap) { if (e.key === "Escape") { e.preventDefault(); endTap(); } else if (e.code === "Space") { e.preventDefault(); if (!e.repeat) doTap(); } return; }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
    if (field && e.target.closest("#lines") && e.target.value !== text(cur.lines[sel] || [])) return;
    if (busy()) return;
    e.preventDefault(); e.shiftKey ? step(redo, undo) : step(undo, redo);
  } else if (/^[ogihc]$/i.test(e.key) && !field && !e.metaKey && !e.ctrlKey && !e.altKey) {
    e.preventDefault(); chooseTrack({o: "original", g: "gesang", i: "musik", h: "haupt", c: "chor"}[e.key.toLowerCase()]);
  } else if (e.code === "Space" && !field && e.target.tagName !== "BUTTON") { e.preventDefault(); toggle(); }
});
function frame() {
  requestAnimationFrame(frame);
  if (mode === "stage") return stageFrame();
  if (!cur) return;
  const t = pending ? pending.t : audio.currentTime;
  if (!audio.paused && !drag) { if (t < start || t > start + span() * 0.75) start = clampStart(t - span() * 0.25); }
  draw();
  const s = `${fmt(t)} / ${fmt(cur.duration)}`; if (s !== prevTime) $("time").textContent = prevTime = s;
  const v = view(active, t), a = v.now >= 0 ? active[v.now] : null;
  if (a !== shown) {
    els = buildLine($("preview"), a, true); shown = a;
    const at = cur.lines.indexOf(a); [...$("lines").children].forEach(li => li.classList.toggle("play", li.dataset.i === String(at)));
    if (a && !audio.paused && !tap && document.activeElement?.tagName !== "INPUT") rowOf(cur.lines.indexOf(a))?.scrollIntoView({block: "nearest"});
  }
  if (a) fillLine(els, a, t);
}

// ---------- Vergleich mit dem Originaltext ----------
let ignored = new Set(), refTimer = null, cmpDirty = false;
const norm = w => w.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
const refLines = () => $("cref").value.split("\n").map(l => l.trim()).filter(l => l && !/^\[.*\]$/.test(l))
  .map(l => l.split(/\s+/)).filter(l => l.some(norm));
function wordCost(a, b) {
  if (a === b) return 0;
  if (!a || !b) return 0.95;
  let p = Array.from({length: b.length + 1}, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const q = [i];
    for (let j = 1; j <= b.length; j++) q[j] = Math.min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (a[i - 1] !== b[j - 1]));
    p = q;
  }
  return 0.3 + 0.65 * p[b.length] / Math.max(a.length, b.length);
}
function compareTexts(lines, ref) {
  // jede erkannte Zeile sucht ihre ähnlichste Stelle im Original, egal wie oft oder in welcher Reihenfolge
  const R = [], ends = new Set(), begins = new Set();
  ref.forEach((l, i) => { begins.add(R.length); l.forEach(w => R.push({w, k: norm(w), l: i})); ends.add(R.length); });
  const cache = new Map(), cost = (a, b) => {
    const k = a + "\0" + b; let c = cache.get(k); if (c === undefined) cache.set(k, c = wordCost(a, b)); return c;
  };
  const used = new Array(R.length).fill(-1), items = []; let last = 0;
  lines.forEach((line, li) => {
    const A = line.map(w => norm(w.w)), n = A.length, m = R.length;
    const D = [new Float64Array(m + 1)], B = [new Uint8Array(m + 1)];
    for (let i = 1; i <= n; i++) {
      const d = new Float64Array(m + 1), b = new Uint8Array(m + 1), p = D[i - 1]; d[0] = i; b[0] = 2;
      for (let j = 1; j <= m; j++) {
        const x = p[j - 1] + cost(A[i - 1], R[j - 1].k), y = p[j] + 1, z = d[j - 1] + 0.8;
        if (x <= y && x <= z) { d[j] = x; b[j] = 1; } else if (y <= z) { d[j] = y; b[j] = 2; } else { d[j] = z; b[j] = 3; }
      }
      D.push(d); B.push(b);
    }
    const trace = j => { let i = n; while (i > 0) { const b = B[i][j]; if (b === 1) { i--; j--; } else if (b === 2) i--; else j--; } return j; };
    let best = null;
    for (let j = 1; j <= m; j++) {
      const base = D[n][j]; if (best && base - 0.35 > best.score) continue;
      const a = trace(j); if (a === j) continue;
      // Vorliebe: direkt hinter der letzten Stelle, an Zeilengrenzen
      const score = base - (a === last ? 0.2 : 0) - (begins.has(a) ? 0.06 : 0) - (ends.has(j) ? 0.06 : 0);
      if (!best || score < best.score) best = {score, base, a, j};
    }
    const like = best ? 1 - best.base / n : 0;
    if (!best || like < 0.5) return items.push({li, none: true});
    last = best.j; for (let k = best.a; k < best.j; k++) if (used[k] < 0) used[k] = li;
    items.push({li, words: R.slice(best.a, best.j).map(r => r.w), like});
  });
  // Originalzeilen, die nirgends vorkommen
  const missing = []; let pos = 0, prev = -1;
  ref.forEach((l, i) => {
    const u = used.slice(pos, pos + l.length), hit = u.filter(x => x >= 0);
    if (hit.length < l.length / 2) missing.push({i, words: l, after: prev});
    if (hit.length) prev = Math.max(...hit);
    pos += l.length;
  });
  return {items, missing};
}
function marked(p, words, other, tag) {
  // Wörter hervorheben, die in der anderen Fassung fehlen
  const n = words.length, m = other.length, L = Array.from({length: n + 1}, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = words[i] === other[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  let i = 0, j = 0;
  while (i < n) {
    const same = j < m && words[i] === other[j];
    if (!same && j < m && L[i][j + 1] > L[i + 1][j]) { j++; continue; }
    if (i) p.append(" ");
    if (same) { p.append(words[i]); j++; } else { const e = document.createElement(tag); e.textContent = words[i]; p.append(e); }
    i++;
  }
}
let proposals = [];
function renderCompare() {
  const box = $("cright"), top = box.scrollTop, ref = refLines(); box.textContent = ""; proposals = [];
  const head = t => { const h = document.createElement("h3"); h.textContent = t; box.append(h); };
  const note = t => { const p = document.createElement("p"); p.textContent = t; box.append(p); };
  const row = (li, ps, acts) => {
    const d = document.createElement("div"), b = document.createElement("button"), mid = document.createElement("div"), o = document.createElement("div");
    d.className = "diff"; b.textContent = "▶"; b.setAttribute("aria-label", "Stelle anhören"); b.disabled = li < 0;
    b.onclick = () => playPart(li); mid.append(...ps); o.className = "do";
    acts.forEach(([t, f]) => { const x = document.createElement("button"); x.textContent = t; x.onclick = f; o.append(x); });
    d.append(b, mid, o); box.append(d);
  };
  $("creplace").disabled = !ref.length;
  if (!ref.length) { $("call").disabled = true; $("cinfo").textContent = ""; note("Füg links den Originaltext ein. Hier erscheinen dann die Unterschiede."); return; }
  const {items, missing} = compareTexts(cur.lines, ref);
  proposals = items.filter(x => x.words && x.words.join(" ") !== text(cur.lines[x.li]) && !ignored.has(text(cur.lines[x.li]) + "\0" + x.words.join(" ")));
  const none = items.filter(x => x.none && !ignored.has(text(cur.lines[x.li])));
  if (proposals.length) head("Abweichungen"); else head("Alle zugeordneten Zeilen stimmen überein.");
  proposals.forEach(x => {
    const a = document.createElement("p"), b = document.createElement("p"), old = cur.lines[x.li].map(w => w.w);
    marked(a, old, x.words, "del"); marked(b, x.words, old, "ins");
    row(x.li, [a, b], [["Übernehmen", () => { cmpDirty = true; change(() => setText(x.li, x.words.join(" "))); renderCompare(); }],
      ["Ignorieren", () => { ignored.add(old.join(" ") + "\0" + x.words.join(" ")); renderCompare(); }]]);
  });
  if (none.length) {
    head("Erkannt, aber nicht im Original gefunden");
    none.forEach(x => { const p = document.createElement("p"); p.textContent = text(cur.lines[x.li]);
      row(x.li, [p], [["Löschen", () => { cmpDirty = true; change(() => cur.lines.splice(x.li, 1)); renderCompare(); }], ["Behalten", () => { ignored.add(p.textContent); renderCompare(); }]]); });
  }
  const miss = missing.filter(x => !ignored.has("+" + x.words.join(" ")));
  if (miss.length) {
    head("Im Original, aber nicht im Song erkannt"); note("In einem Remix fehlen oft Strophen. Füg nur ein, was wirklich gesungen wird.");
    miss.forEach(x => { const p = document.createElement("p"); p.textContent = x.words.join(" ");
      row(x.after, [p], [["Einfügen", () => { cmpDirty = true; change(() => insertWords(x.after, x.words)); renderCompare(); }], ["Ignorieren", () => { ignored.add("+" + p.textContent); renderCompare(); }]]); });
  }
  $("call").disabled = !proposals.length;
  $("cinfo").textContent = `${proposals.length} ${proposals.length === 1 ? "Abweichung" : "Abweichungen"}`;
  box.scrollTop = top;
}
let partEnd = null;
function playPart(li) {
  const l = cur.lines[li]; if (!l) return;
  audio.currentTime = Math.max(0, l[0].s - 0.3); partEnd = l.at(-1).e + 0.4; audio.play();
}
audio.ontimeupdate = () => { if (partEnd !== null && audio.currentTime >= partEnd) { partEnd = null; if ($("dcmp").open) audio.pause(); } };
function insertWords(i, words) {
  addAfter(i);
  const l = cur.lines[i + 1], s = l[0].s, hi = cur.lines[i + 2] ? cur.lines[i + 2][0].s : cur.duration;
  const e = Math.max(l[0].e, Math.min(hi, s + 0.35 * words.length)), d = (e - s) / words.length;
  cur.lines[i + 1] = words.map((w, k) => ({w, s: r2(s + d * k), e: r2(s + d * (k + 1))}));
}
const saveRef = async () => { clearTimeout(refTimer); refTimer = null; if (cur) await post("/reference", {id: cur.id, text: $("cref").value}); };
$("compare").onclick = async () => {
  try {
    const id = cur.id, d = await api("/reference?id=" + encodeURIComponent(id)); if (!cur || cur.id !== id) return;
    audio.pause(); ignored = new Set(); cmpDirty = false; $("cref").value = d.text; renderCompare(); $("dcmp").showModal(); if (!d.text) $("cref").focus();
  } catch (e) { oops(e); }
};
$("cref").oninput = () => { clearTimeout(refTimer); refTimer = setTimeout(() => { renderCompare(); saveRef().catch(oops); }, 400); };
$("cweb").onclick = () => {
  const q = [cur.artist, cur.title.replace(/^\s*\d{2,3}\s+/, "").replace(/\([^)]*\)?/g, "")].join(" ").trim();
  if (NATIVE) post("/web", {q: q + " lyrics"}).catch(oops);
  else window.open("https://www.google.com/search?q=" + encodeURIComponent(q + " lyrics"), "_blank", "noopener");
};
$("cpaste").onclick = async () => {
  let t = "";
  try { t = NATIVE ? (await post("/clipboard", {})).text : await navigator.clipboard.readText(); } catch (e) { return ask("Zwischenablage nicht lesbar", "Der Browser hat den Zugriff nicht erlaubt. Klick in das Textfeld und drück Cmd + V.", "OK", false); }
  if (!t.trim()) return ask("Nichts kopiert", "Markiere den Songtext auf der Website, drück Cmd + C und klick dann noch einmal hier.", "OK", false);
  if ($("cref").value.trim() && $("cref").value !== t && !await ask("Originaltext ersetzen?", "Der bisher eingefügte Text wird durch den kopierten ersetzt.", "Ersetzen")) return;
  $("cref").value = t; $("cref").dispatchEvent(new Event("input"));
};
$("call").onclick = () => { cmpDirty = true; const p = proposals; change(() => p.forEach(x => setText(x.li, x.words.join(" ")))); renderCompare(); };
$("creplace").onclick = async () => {
  if (!await ask("Ganzen Text ersetzen?", "Dein Text wird komplett durch das Original ersetzt, danach werden die Zeiten neu berechnet. Das passt nur, wenn im Song genau dieser Text gesungen wird, also eher nicht bei Remixen.", "Ersetzen")) return;
  try {
    const ref = refLines(), d = cur.duration / ref.length;
    change(() => { cur.lines = ref.map((l, i) => l.map((w, k) => ({w, s: r2(d * (i + k / l.length)), e: r2(d * (i + (k + 1) / l.length))}))); });
    cmpDirty = false; $("dcmp").close(); await flush(); await post("/realign", {id: cur.id, ...cur.mode}); await pollJobs(true);
  } catch (e) { oops(e); }
};
$("cclose").onclick = () => $("dcmp").close();
$("dcmp").onclose = async () => {
  partEnd = null; audio.pause(); if (refTimer) saveRef().catch(oops);
  if (cmpDirty) { cmpDirty = false; askRealign(); }
};

// ---------- Import und Aufträge ----------
const busy = () => !!cur && jobs.some(j => j.song === cur.id && ["wartet", "läuft"].includes(j.state));
function lockUI() {
  const b = busy();
  for (const id of ["realign", "compare", "holdbtn", "del", "title", "artist", "earlier", "later"]) $(id).disabled = b || !!tap;
  $("tap").disabled = b; $("undo").disabled = b || !!tap || !undo.length; $("redo").disabled = b || !!tap || !redo.length;
  $("lines").inert = b || !!tap;
}
function pick(list) {
  files = [...list].filter(f => /\.(mp3|wav|aiff?|flac|m4a|aac|ogg)$/i.test(f.name));
  if (!files.length) return list.length && oops(new Error("Das ist keine Audiodatei. Möglich sind MP3, WAV, AIFF, FLAC und M4A."));
  $("ifiles").replaceChildren(...files.map(f => { const li = document.createElement("li"); li.textContent = f.name; return li; }));
  $("itextl").hidden = files.length > 1; $("itext").value = ""; $("dimport").returnValue = "no"; $("dimport").showModal();
}
$("drop").onclick = async () => {
  if (!NATIVE) return $("file").click();
  try { const l = await post("/pick", {kind: "audio"}); if (l.length) pick(l); } catch (e) { oops(e); }
};
$("file").onchange = () => { pick($("file").files); $("file").value = ""; };
let depth = 0;
addEventListener("dragenter", () => { depth++; $("drop").classList.add("over"); });
addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; $("drop").classList.remove("over"); } });
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); depth = 0; $("drop").classList.remove("over"); if (!document.querySelector("dialog[open]")) pick(e.dataTransfer.files); });
$("dimport").onclose = async () => {
  if ($("dimport").returnValue !== "yes") return;
  const text = files.length === 1 ? $("itext").value : "", language = $("ilang").value, mode = {genau: !!$("iqual").value, chor: $("ichor").checked};
  try {
    for (const f of files) {
      const {token} = f.token ? f : await api("/upload?name=" + encodeURIComponent(f.name), {method: "PUT", body: f});
      await post("/import", {token, text, language, ...mode}); await pollJobs(true);
    }
  } catch (e) { oops(e); }
};
$("realign").onclick = () => { if (cur.lines.length) askRealign(); };
function askRealign() {
  $("rqual").value = cur.mode.genau ? "genau" : ""; $("rchor").checked = !!cur.mode.chor;
  $("dre").returnValue = "no"; $("dre").showModal();
}
$("dre").onclose = () => { if ($("dre").returnValue === "yes") startRealign({genau: !!$("rqual").value, chor: $("rchor").checked}); };
async function startRealign(mode) {
  try { await flush(); undo.push(snap()); await post("/realign", {id: cur.id, ...mode}); await pollJobs(true); } catch (e) { oops(e); }
}
$("del").onclick = async () => {
  if (!await ask("Song löschen?", `„${cur.title}“ wird in den Ordner „_Papierkorb“ in deinem Karaoke-Ordner verschoben.`, "Löschen")) return;
  try {
    await flush(); audio.pause(); pending = null; audio.onerror = null; audio.removeAttribute("src"); audio.load(); await post("/delete", {id: cur.id}); cur = null;
    showView(); await loadSongs();
  } catch (e) { oops(e); }
};
let misses = 0, gone = false;
function alive(ok) {
  if (gone) return;
  misses = ok ? 0 : misses + 1;
  const dead = misses >= 3, stuck = jobs.some(j => j.stuck), work = jobs.some(j => j.state === "läuft");
  $("dead").hidden = !dead;
  $("alive").className = dead ? "dead" : stuck ? "warn" : "";
  const t = dead ? "Programm antwortet nicht" : stuck ? "Verarbeitung hängt" : work ? "Programm läuft, verarbeitet Song" : "Programm läuft";
  if ($("alive").textContent !== t) $("alive").textContent = t;
}
let report = "";
$("alive").onclick = async () => {
  const rows = [];
  try {
    const d = await api("/status", {signal: AbortSignal.timeout(5000)});
    rows.push(["Programm", `läuft seit ${Math.floor(d.uptime / 3600)} Std. ${Math.floor(d.uptime / 60) % 60} Min.`], ["Version", d.version], ["Songs", `${d.songs} in ${d.folder}`], ["Freier Speicher", `${d.free} GB`]);
    $("log").textContent = d.log || "Keine Fehler oder Meldungen.";
  } catch (e) { rows.push(["Programm", "antwortet nicht. Bitte neu starten."]); $("log").textContent = "Protokoll: DJ Karaoke Studio/Programm/protokoll.txt"; }
  rows.push(["Verarbeitung", jobs.filter(j => ["wartet", "läuft"].includes(j.state)).map(j => `${j.name}: ${j.message}`).join("; ") || "nichts zu tun"], ["XDJ", $("xdj").textContent]);
  $("slist").replaceChildren(...rows.flatMap(([a, b]) => { const x = document.createElement("dt"), y = document.createElement("dd"); x.textContent = a; y.textContent = b; return [x, y]; }));
  report = rows.map(r => r.join(": ")).join("\n") + "\n\n" + $("log").textContent;
  if (!$("dstat").open) $("dstat").showModal();
};
$("scopy").onclick = async () => { try { NATIVE ? await post("/clipboard", {text: report}) : await navigator.clipboard.writeText(report); $("scopy").textContent = "Kopiert"; } catch (e) { $("scopy").textContent = "Kopieren nicht möglich"; } setTimeout(() => { $("scopy").textContent = "Bericht kopieren"; }, 1500); };
let latest = null;
function showUpdate() {
  $("update").textContent = latest ? `Version ${latest} installieren` : "Nach Updates suchen"; $("update").classList.toggle("main", !!latest);
}
$("update").onclick = async () => {
  const b = $("update"); b.disabled = true; b.textContent = "Suche ...";
  try {
    const u = await post("/update-check", {}); latest = u.newer ? u.latest : null;
    if (!u.newer) return void await ask("Alles aktuell", `Du hast Version ${u.current}, das ist die neueste.`, "OK", false);
    if (jobs.some(j => ["wartet", "läuft"].includes(j.state))) return void await ask(`Version ${u.latest} ist da`, "Es wird noch ein Song verarbeitet. Bitte aktualisiere danach.", "OK", false);
    if (!await ask(`Version ${u.latest} installieren?`, `Du hast Version ${u.current}. DJ Karaoke Studio startet danach neu. Songs und Texte bleiben erhalten.`, "Installieren")) return;
    b.textContent = "Installiere ..."; await flush(); await post("/update", {}); gone = true;
  } catch (e) { await oops(e); } finally { b.disabled = false; showUpdate(); }
};
// beim Start leise nachsehen; ohne Internet bleibt es beim Knopf
api("/status").then(async d => {
  $("update").hidden = !d.updates; if (!d.updates) return;
  const u = await post("/update-check", {}); if (u.newer) { latest = u.latest; showUpdate(); }
}).catch(() => {});
$("sclose").onclick = () => $("dstat").close();
async function pollJobs(once) {
  try {
    jobs = await api("/jobs", {signal: AbortSignal.timeout(5000)}); alive(true);
    if (firstPoll) { firstPoll = false; jobs.forEach(j => j.state === "fertig" && known.add(j.id)); }
    $("jobs").replaceChildren(...jobs.filter(j => j.state !== "fertig").map(j => {
      const d = document.createElement("div"), b = document.createElement("b"), r = document.createElement("div"), s = document.createElement("span"), x = document.createElement("button");
      d.className = "job " + (j.stuck ? "fehler" : j.state); b.textContent = b.title = j.name; r.className = "row"; s.textContent = j.message + (j.seconds != null ? ` · ${Math.floor(j.seconds / 60)}:${String(j.seconds % 60).padStart(2, "0")} min` : "");
      const active = ["wartet", "läuft"].includes(j.state); x.textContent = active ? "Abbrechen" : "Ausblenden";
      x.onclick = () => post("/job-remove", {id: j.id}).then(() => pollJobs(true)).catch(oops);
      r.append(s, x); d.append(b, r);
      if (j.state === "läuft") { const p = document.createElement("progress"); p.max = 100; if (j.percent != null) p.value = j.percent; d.append(p); }
      return d;
    }));
    for (const j of jobs) if (j.state === "fertig" && !known.has(j.id)) {
      known.add(j.id); await loadSongs();
      if (cur && cur.id === j.song) await openSong(j.song, true); else if (!cur) await openSong(j.song);
    }
    // Fertige verschwinden aus der Liste, sobald der Song links erschienen ist. Fehler bleiben stehen.
    for (const j of jobs) if (j.state === "fertig" && known.has(j.id)) await post("/job-remove", {id: j.id});
    if (cur) lockUI();
  } catch (e) { if (["TypeError", "TimeoutError", "AbortError"].includes(e.name)) alive(false); }
  if (!once && $("jobs")) setTimeout(pollJobs, 700);
}
// ---------- XDJ, Anzeige, Beenden ----------
let mode = "edit", stage = {source: "xdj", deck: 0, look: {offset: 0, sung: "#ffc93c", text: "#ffffff"}};
function showView() {
  const s = mode === "stage";
  $("stagev").hidden = !s; $("editor").hidden = s || !cur; $("empty").hidden = s || !!cur;
  $("tostage").textContent = s ? "Editor" : "Beamer";
  // Vorschau nur laden, solange sie zu sehen ist
  if (s && !$("screen").firstChild) { const f = document.createElement("iframe"); f.src = "/anzeige?vorschau"; f.title = "Vorschau"; f.tabIndex = -1; $("screen").append(f); }
  else if (!s) $("screen").replaceChildren();
  if (s) { audio.pause(); drawStage(); }
}
const setMode = m => { if (tap) endTap(); mode = m; showView(); };
$("tostage").onclick = () => { $("tostage").blur(); setMode(mode === "stage" ? "edit" : "stage"); };
$("back").onclick = () => setMode("edit");
$("show").onclick = () => NATIVE ? post("/display", {}).then(pollOnce).catch(oops) : window.open("/anzeige", "karaoke-anzeige", "width=1280,height=720");
$("full").onclick = () => stage.open ? post("/fullscreen", {}).catch(oops) : ask("Vollbild", NATIVE ? "Öffne zuerst das Beamer-Fenster." : "Klick in das Beamer-Fenster und drück F.", "OK", false);

// Song vom Computer abspielen: hier läuft der Ton, der Beamer bekommt nur die Position
const out = new Audio(); let live = null, ptrack = "musik", ppending = null;
const livePos = () => ppending ? ppending.t : out.currentTime;
const tell = () => live && post("/stage", {source: "app", app: {song: live.id, pos: livePos(), rate: out.paused || ppending ? 0 : out.playbackRate}}).catch(() => {});
function loadLive(t, play) {
  const p = ppending = {t, play};
  out.src = `/audio?id=${encodeURIComponent(live.id)}&spur=${ptrack}`;
  out.onloadedmetadata = () => { if (ppending !== p) return; ppending = null; out.currentTime = p.t; p.play ? out.play().catch(oops) : tell(); };
  out.onerror = () => { if (ppending !== p) return; ppending = null; oops(new Error("Diese Tonspur fehlt im Ordner des Songs.")); };
}
out.onplay = out.onpause = out.onseeked = () => { tell(); drawStage(); };
setInterval(() => { if (live && !out.paused) tell(); }, 500);
$("pplay").onclick = () => {
  $("pplay").blur(); audio.pause();
  if (live && (!cur || live.id === cur.id)) return out.paused ? out.play().catch(oops) : out.pause();
  if (!cur) return ask("Kein Song gewählt", "Klick links auf den Song, der auf dem Beamer laufen soll.", "OK", false);
  live = cur; if (!live.tracks.includes(ptrack)) ptrack = "original";
  loadLive(0, true); drawStage();
};
$("pstop").onclick = () => { $("pstop").blur(); stopLive(); post("/stage", {app: null}).catch(oops); };
function stopLive() { ppending = null; out.pause(); out.onerror = null; out.removeAttribute("src"); out.load(); live = null; drawStage(); }
$("pos").oninput = () => { if (live) { out.currentTime = +$("pos").value; tell(); } };
$("ptrack").onclick = e => {
  const v = e.target.dataset?.v; if (!v || v === ptrack) return;
  ptrack = v; if (live) loadLive(livePos(), ppending ? ppending.play : !out.paused); drawStage();
};
$("source").onclick = e => {
  const v = e.target.dataset?.v; if (!v) return;
  if (v === "xdj" && live) stopLive();
  stage.source = v; post("/stage", {source: v, app: null}).catch(oops); drawStage();
};
$("deck").onclick = e => { const v = e.target.dataset?.v; if (v) { stage.deck = +v; post("/stage", {deck: +v}).catch(oops); drawStage(); } };
function setLook(d) { Object.assign(stage.look, d); post("/stage", {look: d}).catch(oops); drawStage(); }
const shift = d => setLook({offset: r2(Math.max(-5, Math.min(5, stage.look.offset + d)))});
$("oback").onclick = () => shift(-0.05); $("ofwd").onclick = () => shift(0.05); $("ozero").onclick = () => setLook({offset: 0});
$("creset").onclick = () => setLook({sung: "#ffc93c", text: "#ffffff"});
const COLORS = [["#ffc93c", "Gelb"], ["#ffffff", "Weiß"], ["#ff5a4f", "Rot"], ["#ff8a2b", "Orange"], ["#5fd97a", "Grün"], ["#4fc3ff", "Hellblau"], ["#ff7ac8", "Rosa"], ["#b69bff", "Violett"]];
for (const [id, k, label] of [["csung", "sung", "Gesungen"], ["ctext", "text", "Noch nicht gesungen"]]) {
  COLORS.forEach(([c, n]) => { const b = document.createElement("button"); b.style.background = c; b.dataset.c = c; b.title = n; b.setAttribute("aria-label", `${label}: ${n}`); b.onclick = () => setLook({[k]: c}); $(id).append(b); });
  const i = document.createElement("input"); i.type = "color"; i.title = "Eigene Farbe"; i.setAttribute("aria-label", label + ": eigene Farbe"); i.oninput = () => setLook({[k]: i.value}); $(id).append(i);
}
const press = (id, v) => $(id).querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === String(v)));
function drawStage() {
  press("source", stage.source); press("deck", stage.deck); press("ptrack", ptrack);
  $("pxdj").hidden = stage.source !== "xdj"; $("papp").hidden = stage.source !== "app"; $("full").hidden = !NATIVE;
  $("show").textContent = stage.open ? "Beamer-Fenster zeigen" : "Beamer-Fenster öffnen";
  const o = stage.look.offset; $("offset").textContent = o ? `${Math.abs(o).toFixed(2).replace(".", ",")} s ${o > 0 ? "früher" : "später"}` : "kein Versatz";
  for (const [id, k] of [["csung", "sung"], ["ctext", "text"]]) {
    $(id).querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.c === stage.look[k]));
    const i = $(id).querySelector("input"); if (document.activeElement !== i) i.value = stage.look[k];
  }
  $("bgclear").disabled = !stage.background;
  const s = live || cur, other = live && cur && live.id !== cur.id;
  $("ptitle").textContent = (live ? "Läuft: " + live.title : cur ? "Ausgewählt: " + cur.title : "Wähle links einen Song aus.") + (other ? ` · als Nächstes: ${cur.title}` : "");
  $("pplay").textContent = other ? "Nächsten abspielen" : live && !out.paused ? "Pause" : "Abspielen";
  $("pstop").disabled = $("pos").disabled = !live; $("pos").max = s ? s.duration : 1;
  const bs = [...$("ptrack").children]; bs.forEach(b => { b.hidden = !!s && !s.tracks.includes(b.dataset.v); b.classList.remove("last"); }); bs.filter(b => !b.hidden).at(-1).classList.add("last");
}
function stageFrame() {
  const t = live ? livePos() : 0, d = live || cur;
  const s = d ? `${fmt(t)} / ${fmt(d.duration)}` : ""; if ($("ptime").textContent !== s) $("ptime").textContent = s;
  if (document.activeElement !== $("pos") || !$("pos").matches(":active")) $("pos").value = t;
}
function xdjStatus() {
  if (!stage.xdj) return ["XDJ nicht verbunden", "XDJ nicht verbunden. Starte Beat Link Trigger und setz unter Network → OBS Overlay Web Server das Häkchen bei Run."];
  const all = Object.values(stage.xdj.players || {}), p = pickPlayer(stage.xdj, stage.deck);
  if (!all.length) return ["Beat Link Trigger läuft, kein XDJ gefunden"];
  if (!p || !p.track) return [stage.deck ? `XDJ: Player ${stage.deck} ohne Track` : "XDJ verbunden, kein Track geladen"];
  const m = findSong(songs, p.track), tp = p["time-played"];
  const txt = !tp ? "keine Zeitangabe vom Player" : m.song ? "Text gefunden" : m.wrongLength ? "Text nur für eine Fassung mit anderer Länge" : "kein Text vorhanden";
  return [`XDJ: Player ${p.number} ${p["is-playing"] ? "spielt" : "gestoppt"}, ${m.song && tp ? "Text da" : "kein Text"}`, `Player ${p.number}: ${p.track.title}${tp ? " · " + fmt(tp["raw-milliseconds"] / 1000).split(".")[0] : ""} · ${txt}`];
}
async function pollOnce() {
  let a, b;
  try {
    const n = await api("/stage?alles=1"); if (!$("xdj")) return;
    if (document.activeElement?.type === "color") n.look = stage.look;
    stage = n; [a, b] = xdjStatus();
  } catch (e) { a = "XDJ: unbekannt"; }
  if (!$("xdj")) return;
  if ($("xdj").textContent !== a) $("xdj").textContent = a;
  if (mode === "stage") {
    const s = (stage.source === "xdj" ? b || a : live ? "" : "Wähle links einen Song und klick auf „Abspielen“.") + (stage.open || !NATIVE ? "" : " Das Beamer-Fenster ist geschlossen.");
    if ($("sstatus").textContent !== s) $("sstatus").textContent = s;
    drawStage();
  }
}
async function pollXdj() { await pollOnce(); if ($("xdj")) setTimeout(pollXdj, 1000); }
$("bgclear").onclick = () => post("/background-clear", {}).then(pollOnce).catch(oops);
$("bgbtn").onclick = async () => {
  if (!NATIVE) return $("bgfile").click();
  try { await post("/pick", {kind: "bild"}); await pollOnce(); } catch (e) { oops(e); }
};
$("bgfile").onchange = async () => {
  const f = $("bgfile").files[0]; $("bgfile").value = ""; if (!f) return;
  try { await api("/background?name=" + encodeURIComponent(f.name), {method: "PUT", body: f}); await pollOnce(); } catch (e) { oops(e); }
};
$("help").onclick = () => $("dhelp").showModal();
async function closeApp() {
  // wird auch vom roten Schließen-Knopf des Fensters aufgerufen
  if (tap) endTap();
  document.activeElement?.blur?.();
  flush().catch(() => {});
  const run = jobs.some(j => ["wartet", "läuft"].includes(j.state));
  if (run || !NATIVE) {
    document.querySelectorAll("dialog[open]").forEach(d => d.close("no"));
    if (!await ask("DJ Karaoke Studio beenden?", run ? "Es wird noch ein Song verarbeitet, das wird abgebrochen. Auch die Beamer-Anzeige stoppt." : "Auch die Beamer-Anzeige stoppt.", "Beenden")) return;
  }
  try { await flush(); await post("/quit", {}); gone = true; } catch (e) { return oops(e); }
  if (NATIVE) return;
  document.body.textContent = "DJ Karaoke Studio ist beendet. Du kannst dieses Fenster schließen."; document.body.style.cssText = "display:grid;place-items:center";
  cur = null;
}
$("quit").onclick = closeApp;
loadSongs().catch(oops); pollJobs(); pollXdj(); frame();
</script></body></html>"""

DISPLAY = r"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8"><title>Karaoke</title>
<style>
*{box-sizing:border-box;margin:0}
:root{--sung:#ffc93c;--text:#ffffff}
html,body{height:100%;overflow:hidden;background:#000;color:var(--text);
  font-family:"Avenir Next","Segoe UI","Helvetica Neue",Arial,sans-serif}
#bg{position:fixed;inset:0;background:center/cover no-repeat}
#bg.on::after{content:"";position:absolute;inset:0;background:#000;opacity:0;transition:opacity .5s}
#bg.dim::after{opacity:.6}
#stage{position:fixed;inset:0;display:flex;flex-direction:column;justify-content:center;
  align-items:center;text-align:center;gap:5vh;padding:4vh 5vw}
#dots{height:3vh;display:flex;gap:1.6vw}
#dots i{width:3vh;height:3vh;border-radius:50%;background:var(--sung)}
.line{font-weight:700;line-height:1.25;text-shadow:0 .03em .15em rgba(0,0,0,.8)}
#now{font-size:min(7.2vw,13vh);min-height:1.25em}
#next{font-size:min(4.2vw,7.5vh);min-height:1.25em;opacity:.7}
.w{position:relative;display:inline-block;white-space:pre}
.w b{position:absolute;left:0;top:0;color:var(--sung);font-weight:inherit;white-space:pre;
  clip-path:inset(-20% 100% -20% 0)}
body.full{cursor:none}
</style></head><body>
<div id="bg"></div>
<div id="stage"><div id="dots"></div><div id="now" class="line"></div><div id="next" class="line"></div></div>
<script src="/shared.js"></script>
<script>
// Zeigt nur Text und Hintergrund. Gesteuert wird alles im Hauptfenster.
const $ = id => document.getElementById(id), PREVIEW = location.search === "?vorschau";
let songs = [], look = {offset: 0}, cur = null, clock = {pos: 0, at: 0, rate: 0};
let shownNow = null, shownNext = null, wordEls = [];

const position = () => clock.pos + (performance.now() - clock.at) / 1000 * clock.rate;
function sync(pos, rate, at) {
  const now = performance.now();
  const measured = pos + (now - at) / 1000 * rate;
  const err = measured - position();
  // kleine Abweichungen sanft ausgleichen, Sprünge sofort übernehmen
  const p = (rate === 0 || clock.rate === 0 || Math.abs(err) > 0.25) ? measured : position() + err * 0.2;
  clock = {pos: p, at: now, rate};
}
const freeze = () => { clock = {pos: position(), at: performance.now(), rate: 0}; };
async function poll() {
  try {
    const t0 = performance.now();
    const r = await fetch("/stage", {cache: "no-store"});
    if (!r.ok) throw 0;
    const s = await r.json(), at = (t0 + performance.now()) / 2;
    look = s.look;
    document.documentElement.style.setProperty("--sung", look.sung);
    document.documentElement.style.setProperty("--text", look.text);
    const url = s.background ? `url("/background?v=${s.background}")` : "";
    if ($("bg").dataset.v !== url) { $("bg").style.backgroundImage = url; $("bg").dataset.v = url; $("bg").classList.toggle("on", !!url); }
    if (s.source === "app") {
      cur = s.app && songs.find(x => x.id === s.app.song) || null;
      if (s.app) sync(s.app.pos, s.app.rate, at);
    } else if (s.xdj) {
      const p = pickPlayer(s.xdj, s.deck), tp = p && p["time-played"];
      cur = p && p.track && tp && findSong(songs, p.track).song || null;
      if (tp) sync(tp["raw-milliseconds"] / 1000, playerRate(p), at);
    } else freeze();
  } catch (e) { freeze(); }
  setTimeout(poll, 100);
}
function frame() {
  const lines = cur ? cur.lines : [];
  const t = position() + look.offset;
  const v = lines.length ? view(lines, t) : {now: -1, next: -1};
  const a = v.now >= 0 ? lines[v.now] : null, b = v.next >= 0 ? lines[v.next] : null;
  if (a !== shownNow) { wordEls = buildLine($("now"), a, true); shownNow = a; }
  if (b !== shownNext) { buildLine($("next"), b, false); shownNext = b; }
  if (a) fillLine(wordEls, a, t);
  const d = v.dots || 0;
  while ($("dots").children.length < d) $("dots").append(document.createElement("i"));
  while ($("dots").children.length > d) $("dots").lastChild.remove();
  $("bg").classList.toggle("dim", !!a);
  requestAnimationFrame(frame);
}
const send = d => fetch("/stage", {method: "POST", body: JSON.stringify(d)}).catch(() => {});
if (!PREVIEW) addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (/^[fa1-4]$|^arrow/.test(k)) e.preventDefault();
  if (NATIVE && (k === "f" || (k === "escape" && document.body.classList.contains("full")))) { e.preventDefault(); fetch("/fullscreen", {method: "POST", body: "{}"}); }
  else if (k === "f") document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  else if (k === "arrowright" || k === "arrowleft") { look.offset = Math.round((look.offset + (k === "arrowright" ? 0.05 : -0.05)) * 100) / 100; send({look: {offset: look.offset}}); }
  else if (k === "a") send({deck: 0});
  else if (/^[1-4]$/.test(k)) send({deck: +k});
});
let lock;
if (NATIVE && !PREVIEW) {
  // auch der grüne Knopf des Fensters schaltet auf Vollbild
  const check = () => document.body.classList.toggle("full", innerHeight >= screen.height - 40 && innerWidth >= screen.width - 2);
  addEventListener("resize", check); setInterval(check, 1000);
}
document.addEventListener("fullscreenchange", async () => {
  const on = !!document.fullscreenElement;
  document.body.classList.toggle("full", on);
  try { if (on) lock = await navigator.wakeLock.request("screen"); else if (lock) await lock.release(); } catch (e) {}
});
async function loadSongs() {
  try {
    const d = await (await fetch("/songs", {cache: "no-store"})).json(), seen = JSON.stringify(d.songs);
    if (seen !== loadSongs.seen) { loadSongs.seen = seen; songs = d.songs.map(s => ({...s, lines: s.lines.filter(l => l[0].m !== "x")})); }
  } catch (e) {}
}
loadSongs().then(() => { poll(); frame(); });
setInterval(loadSongs, 2000);
</script></body></html>"""


if __name__ == "__main__":
    main()
