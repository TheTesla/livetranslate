#!/usr/bin/env bash
# Startet die Demo mit den CUDA-12-Bibliotheken im venv (CTranslate2 braucht
# cu12; das installierte Torch-Wheel bringt cu13 mit — daher der Pfad).
set -e
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH=".venv/lib/python3.12/site-packages/nvidia/cublas/lib:.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
exec .venv/bin/python demos/01_stt_console.py "$@"
