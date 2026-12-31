"""Pastas sem acento. Importe antes de tudo: várias bibliotecas não abrem arquivos em pastas como C:\\Users\\zedão."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def _plain_base() -> Path | None:
    """Uma pasta sem acento em que dá para gravar."""
    env = os.environ
    for base in (env.get("PUBLIC"), env.get("ProgramData"), env.get("SystemDrive", "C:") + "\\"):
        if not base or not base.isascii():
            continue
        folder = Path(base) / "Rygen"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / f"teste_{os.getpid()}.txt"
            probe.write_text("ok")
            probe.unlink()
            return folder
        except OSError:
            continue
    return None


def _link(target: Path, link: Path) -> bool:
    """Atalho de pasta do Windows (junction): não copia nada e não precisa de administrador."""
    import _winapi
    target.mkdir(parents=True, exist_ok=True)
    if link.exists():
        try:
            if os.path.samefile(link, target):
                return True
        except OSError:
            pass
        return False
    if os.path.lexists(link):        # atalho de um usuário que não existe mais
        os.rmdir(link)
    _winapi.CreateJunction(str(target), str(link))
    return link.exists()


def setup() -> None:
    if sys.platform != "win32":
        return
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    if str(home).isascii() and tempfile.gettempdir().isascii():
        return
    base = _plain_base()
    if not base:
        print("Aviso: não achei uma pasta sem acento para os modelos.", flush=True)
        return
    if not str(home).isascii():
        new = base / ("modelos_" + format(sum(ord(c) * (i + 1) for i, c in enumerate(str(home))) % 100000, "05d"))
        try:
            ok = _link(home, new)
        except OSError as err:
            print("Atalho dos modelos:", err, flush=True)
            ok = False
        if not ok:                   # sem atalho, baixa de novo aqui
            new = base / "modelos"
            new.mkdir(exist_ok=True)
        os.environ["HF_HOME"] = str(new)
        print(f"Seu usuário tem acento no nome. Modelos lidos por: {new}", flush=True)
    if not tempfile.gettempdir().isascii():
        tmp = base / "temp"
        tmp.mkdir(exist_ok=True)
        os.environ["TEMP"] = os.environ["TMP"] = str(tmp)
        tempfile.tempdir = None


setup()
