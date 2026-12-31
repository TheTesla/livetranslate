#!/usr/bin/env bash
# AppImage bauen:  packaging/appimage/build.sh [ZIELORDNER]     (Standard: dist/)
# Braucht: curl, gcc, cmake, libasound2-dev. Alles Heruntergeladene ist auf eine Prüfsumme festgelegt.
# Für ältere Systeme auf einem alten Linux bauen: Die glibc des Baurechners ist die Mindestversion (CI: Ubuntu 22.04).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../.." && pwd)
out=${1:-$repo/dist}; mkdir -p "$out"; out=$(cd "$out" && pwd)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
cache=${LIVETRANSLATE_BUILD_CACHE:-$work}; mkdir -p "$cache"

fetch() {   # URL PRÜFSUMME DATEI
    [ -f "$cache/$3" ] || curl -fsSL --retry 3 -o "$cache/$3" "$1"
    echo "$2  $cache/$3" | sha256sum -c --quiet
}
fetch https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz \
    482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad python.tar.gz
fetch https://github.com/PortAudio/portaudio/archive/refs/tags/v19.7.0.tar.gz \
    5af29ba58bbdbb7bbcefaaecc77ec8fc413f0db6f4c4e286c40c3e1b83174fa0 portaudio.tar.gz
fetch https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage \
    ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0 appimagetool
fetch https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64 \
    2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d runtime

app=$work/AppDir; mkdir -p "$app/usr/lib" "$app/usr/share/licenses"
tar -xzf "$cache/python.tar.gz" -C "$app/usr"
python=$app/usr/python/bin/python3

echo "== PortAudio (nur ALSA, dahinter liegt PipeWire oder PulseAudio)"
tar -xzf "$cache/portaudio.tar.gz" -C "$work"
cmake -S "$work"/portaudio-* -B "$work/pa" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DPA_USE_JACK=OFF -DPA_USE_OSS=OFF -DPA_BUILD_STATIC=OFF > "$work/pa.log" 2>&1 || { cat "$work/pa.log"; exit 1; }
cmake --build "$work/pa" -j2 >> "$work/pa.log" 2>&1 || { cat "$work/pa.log"; exit 1; }
cp -L "$work/pa/libportaudio.so" "$app/usr/lib/libportaudio.so.2"
cp "$work"/portaudio-*/LICENSE.txt "$app/usr/share/licenses/portaudio.txt"

echo "== LiveTranslate"
mkdir "$work/src"       # pip baut im Quellordner; dort sollen keine Reste liegen bleiben oder mitkommen
(cd "$repo" && git ls-files -z -- livetranslate pyproject.toml README.md LICENSE THIRD_PARTY.md | xargs -0 cp --parents -t "$work/src")
"$python" -m pip install -q --no-warn-script-location --disable-pip-version-check -c "$repo/packaging/constraints.txt" \
    "$work/src[translate,speech,web,audience]"
version=$("$python" -I -c "import livetranslate; print(livetranslate.__version__)")
cp "$repo/LICENSE" "$repo/THIRD_PARTY.md" "$app/usr/share/licenses/"
find "$app/usr/python" \( -name __pycache__ -o -name tests -path '*site-packages/numpy*' \) -type d -prune -exec rm -rf {} +
rm -rf "$app/usr/python/lib/python3.12/"{test,idlelib,ensurepip,tkinter} "$app"/usr/python/lib/{tcl*,tk*,itcl*,thread*,libtcl*,libtk*}
"$python" -I -m compileall -q "$app/usr/python/lib/python3.12" > /dev/null || true

cp "$here/AppRun" "$app/"; chmod +x "$app/AppRun"
cp "$here/livetranslate.desktop" "$app/"
cp "$repo/livetranslate/web/static/icon.svg" "$app/livetranslate.svg"
ln -s livetranslate.svg "$app/.DirIcon"

echo "== AppImage"
cp "$cache/appimagetool" "$work/tool"; chmod +x "$work/tool"
file=LiveTranslate-$version-x86_64.AppImage
ARCH=x86_64 "$work/tool" --appimage-extract-and-run --no-appstream --runtime-file "$cache/runtime" "$app" "$out/$file" \
    > "$work/tool.log" 2>&1 || { cat "$work/tool.log"; exit 1; }
(cd "$out" && sha256sum "$file" > "$file.sha256")
ls -lh "$out/$file"
