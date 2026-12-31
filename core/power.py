"""Quanto do processador o Rygen usa. Vale para ele e para todos os programas que ele abre."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "desempenho.txt"
FAST, LIGHT = "Rápido", "Leve (deixa metade do PC livre)"
LOGICAL = os.cpu_count() or 4
CORES = max(LOGICAL // 2, 1) if LOGICAL > 4 else LOGICAL        # núcleos de verdade (aproximado)


def mode() -> str:
    try:
        return LIGHT if FILE.read_text(encoding="utf-8").strip() == "leve" else FAST
    except OSError:
        return FAST


def set_mode(m: str) -> None:
    FILE.write_text("leve" if m == LIGHT else "rapido", encoding="utf-8")
    apply()


def cores() -> int:
    return max(CORES // 2, 1) if mode() == LIGHT else CORES


def threads() -> int:
    """Para um trabalho só: passar de 8 quase não acelera e só esquenta."""
    return max(min(cores(), 8), 1)


def workers(most: int = 6) -> int:
    """Quantos quadros tratar ao mesmo tempo."""
    return max(min(cores() - 1, most), 1)


def apply() -> None:
    """Prioridade abaixo do normal: o que você abrir passa na frente. No modo leve, usa só metade dos núcleos.
    Os programas abertos pelo Rygen (ffmpeg, IA, timbre) herdam as duas coisas."""
    if sys.platform != "win32":
        return
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        me = ctypes.c_void_p(k.GetCurrentProcess())
        k.SetPriorityClass(me, 0x4000)
        if LOGICAL <= 64:
            n = max(LOGICAL // 2, 1) if mode() == LIGHT else LOGICAL
            k.SetProcessAffinityMask(me, ctypes.c_size_t((1 << n) - 1))
    except OSError as err:
        print("Prioridade não aplicada:", err, flush=True)
