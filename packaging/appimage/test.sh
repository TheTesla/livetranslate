#!/usr/bin/env bash
# Fertiges AppImage prüfen:  packaging/appimage/test.sh DATEI     (ohne Modelle, ohne Tonkarte)
set -euo pipefail
file=$(readlink -f "$1"); work=$(mktemp -d); pid=
trap '[ -z "$pid" ] || kill "$pid" 2>/dev/null || true; rm -rf "$work"' EXIT
cd "$work"
export LIVETRANSLATE_CONFIG=$work/config LIVETRANSLATE_MODELS=$work/models APPIMAGE_EXTRACT_AND_RUN=1
"$file" --version | grep -E '^livetranslate [0-9]'
"$file" devices > /dev/null                                 # lädt PortAudio, auch ohne Geräte
"$file" web --port 0 --no-browser --audience --audience-port 18799 --songs > log 2>&1 & pid=$!
for _ in $(seq 60); do grep -q Bedienseite log && break; kill -0 "$pid" || { cat log; exit 1; }; sleep 0.5; done
url=$(sed -n 's/^Bedienseite: \([^ ]*\).*/\1/p' log)
curl -fsS "${url}api/state" | grep -q '"state":"stopped"'
curl -fsS "$url" | grep -q LiveTranslate
curl -fsS "${url}plugins/songs/api/state" | grep -q '"songs"'
curl -fsS http://127.0.0.1:18799/text | grep -q '"lines"'
curl -fsS -X POST -H "Origin: ${url%/}" "${url}api/quit" > /dev/null
for _ in $(seq 40); do kill -0 "$pid" 2>/dev/null || { pid=; break; }; sleep 0.5; done
[ -z "$pid" ] || { echo "Programm endet nicht"; cat log; exit 1; }
echo "AppImage in Ordnung"
