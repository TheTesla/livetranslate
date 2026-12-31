"""Lädt die CUDA-12-Bibliotheken aus dem venv, BEVOR ctranslate2 importiert wird.

CTranslate2 öffnet libcublas.so.12 per dlopen; das Torch-Wheel bringt nur CUDA 13.
"""
import ctypes
import glob
import sys
from pathlib import Path


def preload() -> None:
    for base in map(Path, sys.path):
        for lib in ("cublas", "cudnn"):
            for so in sorted(glob.glob(str(base / "nvidia" / lib / "lib" / "lib*.so*"))):
                try:
                    ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
