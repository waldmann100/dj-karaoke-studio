#!/bin/bash
# Baut das Mac-Installationsprogramm: installer/mac/bauen.sh <Zielordner>
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="$1"; ROOT="$(mktemp -d)"; H="$ROOT/DJ Karaoke Studio"; P="$H/Programm"
VERSION=$(sed -n 's/^VERSION = "\(.*\)"$/\1/p' karaoke_studio.py)
mkdir -p "$P" "$OUT"
uv python install 3.11 --install-dir "$ROOT/py"
mv "$ROOT"/py/cpython-3.11.*-macos-* "$P/python"; rm -rf "$ROOT/py"
uv pip install --python "$P/python/bin/python3" --break-system-packages --link-mode copy -r karaoke_studio.py
cp karaoke_studio.py "$P/"; cp "$(command -v uv)" "$P/uv"
"$P/python/bin/python3" - "$H" <<'PY'
import sys; from pathlib import Path
home = Path(sys.argv[1]); sys.path.insert(0, str(home / "Programm"))
import karaoke_studio as k
k.write_app(home / "DJ Karaoke Studio.app", home / "Programm/symbol.png")
PY
osacompile -o "$H/DJ Karaoke Studio deinstallieren.app" installer/mac/deinstallieren.applescript
rm -rf "$P/__pycache__"
chmod +x installer/mac/skripte/*
pkgbuild --analyze --root "$ROOT" "$OUT/teile.plist"
# Apps genau dort lassen, wo sie hingehören, auch wenn anderswo eine ältere liegt
for i in 0 1 2 3; do /usr/libexec/PlistBuddy -c "Set :$i:BundleIsRelocatable false" "$OUT/teile.plist" 2>/dev/null || true; done
pkgbuild --root "$ROOT" --component-plist "$OUT/teile.plist" --scripts installer/mac/skripte \
  --identifier local.dj-karaoke.studio --version "$VERSION" --install-location / "$OUT/programm.pkg"
sed "s/@VERSION@/$VERSION/g" installer/mac/ablauf.xml > "$OUT/ablauf.xml"
productbuild --distribution "$OUT/ablauf.xml" --resources installer/mac/texte --package-path "$OUT" \
  "$OUT/DJ-Karaoke-Studio-$VERSION-Mac.pkg"
rm -rf "$OUT/programm.pkg" "$OUT/ablauf.xml" "$OUT/teile.plist" "$ROOT"
