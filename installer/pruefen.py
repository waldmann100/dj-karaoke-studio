"""Prüft ein installiertes DJ Karaoke Studio mit einem gesprochenen Testsong.

Aufruf mit dem Python der Installation: pruefen.py <Ordner "DJ Karaoke Studio"> <Ergebnisordner>
"""
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import imageio_ffmpeg

HOME, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8766"
# Zeile, Beginn in Sekunden. Die erste und fünfte stehen nicht im Text, die letzte Textzeile wird nicht gesungen.
SAID = [("La la la la la la", 3), ("The quick brown fox jumps over the lazy dog", 8),
        ("My little boat is sailing home tonight", 14), ("We are dancing in the summer rain", 20),
        ("La la la la la la", 26), ("The morning light is shining on the sea", 32)]
TEXT = [SAID[1][0], SAID[2][0], SAID[3][0], SAID[5][0], "Nobody ever sings this very last sentence here"]


def call(path, data=None, method=None):
    body = data if isinstance(data, bytes) else None if data is None else json.dumps(data).encode()
    with urllib.request.urlopen(urllib.request.Request(URL + path, body, method=method), timeout=60) as r:
        return json.load(r)


def speak(text, file):
    if sys.platform == "darwin":
        subprocess.run(["say", "-v", "Samantha", "-o", str(file.with_suffix(".aiff")), text], check=True)
        src = file.with_suffix(".aiff")
    else:
        src = file
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Add-Type -A System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                        f"$s.SetOutputToWaveFile('{src}'); $s.Speak('{text}'); $s.Dispose()"], check=True)
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(src), "-ac", "1", "-ar", "44100",
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    loud = np.flatnonzero(np.abs(x) > 0.02)
    return x[loud[0]:loud[-1]]


def make_song(path):
    t = np.arange(44100 * 40) / 44100
    beat = 0.10 * np.sin(2 * np.pi * 110 * t) * (np.sin(2 * np.pi * 2 * t) > 0) + 0.05 * np.sin(2 * np.pi * 55 * t)
    x, starts = beat.copy(), []
    for n, (line, at) in enumerate(SAID):
        v = speak(line, OUT / f"stimme{n}.wav")
        i = int(at * 44100)
        x[i:i + len(v)] += 0.7 * v / np.abs(v).max()
    sf.write(path, np.stack([x, x], 1) * 0.8, 44100)


def main():
    for _ in range(120):
        try:
            assert call("/ping")["app"] == "karaoke-studio"
            break
        except OSError:
            time.sleep(1)
    else:
        sys.exit("Programm antwortet nicht")
    for _ in range(60):
        native = call("/status")["window"]
        if native:
            break
        time.sleep(1)
    print("Eigenes Fenster zeigt die Seite:", native)
    failed = [] if native else ["kein eigenes Fenster"]
    if not native:
        print(call("/status")["log"])
    for name, mode in (("Schnell", {}), ("Genau", {"genau": True, "chor": True})):
        song = OUT / f"Testsong {name}.wav"
        make_song(song)
        begin = time.time()
        token = call("/upload?name=" + urllib.parse.quote(song.name), song.read_bytes(), "PUT")["token"]
        call("/import", {"token": token, "text": "\n".join(TEXT), "language": "en", **mode})
        before, last, job = {s["id"] for s in call("/songs")["songs"]}, "", {}
        while True:
            jobs = call("/jobs")
            fresh = [s for s in call("/songs")["songs"] if s["id"] not in before]
            job = jobs[-1] if jobs else job
            if job.get("message") != last:
                last = job.get("message")
                print(f"  {time.time() - begin:5.0f} s  {last}", flush=True)
            if job.get("state") == "fehler":
                break
            # die Programmseite nimmt fertige Songs selbst aus der Liste
            if fresh and (not jobs or job["state"] == "fertig"):
                break
            time.sleep(1)
        if job.get("state") == "fehler":
            print(call("/status")["log"])
            failed.append(f"{name}: {job['message']}")
            continue
        got = fresh[0]
        print(name, "Spuren:", got["tracks"])
        for want, line in zip([a for _, a in (SAID[1], SAID[2], SAID[3], SAID[5])] + [None], got["lines"]):
            mark, off = line[0].get("m"), line[0]["s"] - (want or 0)
            ok = mark == "x" if want is None else mark != "x" and abs(off) < (0.25 if mode else 0.8)
            print(f"  {'ok    ' if ok else 'FALSCH'} soll {want} ist {line[0]['s']:.2f}-{line[-1]['e']:.2f} {mark or ''} "
                  + " ".join(f"{w['w']}@{w['s']}" for w in line))
            if not ok:
                failed.append(f"{name}: Zeile {line[0]['w']}")
        # alle Spuren abrufbar?
        for t in got["tracks"]:
            q = urllib.parse.urlencode({"id": got["id"], "spur": t})
            with urllib.request.urlopen(f"{URL}/audio?{q}") as r:
                assert r.read(4) == b"RIFF", t
    log = call("/status")["log"]
    call("/quit", {})
    print("Protokoll:\n" + log)
    if failed:
        sys.exit("FEHLER: " + "; ".join(failed))
    print("ALLES IN ORDNUNG")


main()
