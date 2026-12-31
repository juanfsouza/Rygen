"""Busca vídeos prontos e gratuitos no Pixabay para cobrir trechos do anúncio."""
from __future__ import annotations

import re
import time
from pathlib import Path

import requests

KEY = Path.home() / ".rygen_pixabay"      # fora da pasta do Rygen, para nunca subir no GitHub
URL = "https://pixabay.com/api/videos/"
UA = {"User-Agent": "Mozilla/5.0 (Rygen)"}
_CACHE: dict = {}      # o Pixabay pede para guardar as buscas por 24 horas


class StockError(RuntimeError):
    pass


def key() -> str:
    try:
        return KEY.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def connect(k: str) -> None:
    k = (k or "").strip()
    m = re.search(r"\d{5,}-[0-9a-f]{20,}", k)      # aceita também a linha inteira copiada da página
    k = m[0] if m else k
    if not k:
        raise StockError("Cole a chave do Pixabay.")
    _ask("water", k)
    KEY.write_text(k, encoding="utf-8")


def _ask(query: str, k: str, lang: str = "en") -> list[dict]:
    old = _CACHE.get((lang, query))
    if old and time.time() - old[0] < 86400:
        return old[1]
    try:
        r = requests.get(URL, params={"key": k, "q": query[:100], "lang": lang, "video_type": "film", "safesearch": "true", "per_page": 50}, headers=UA, timeout=30)
    except requests.RequestException:
        raise StockError("Não consegui falar com o Pixabay. Confira a internet.") from None    # sem mostrar o endereço, que leva a chave
    if r.status_code == 429:
        raise StockError("O limite de buscas do Pixabay acabou por agora. Espere um minuto e tente de novo.")
    if r.status_code in (400, 401, 403) and "key" in r.text.lower():
        raise StockError("O Pixabay não aceitou a chave. Confira se copiou inteira.")
    if not r.ok:
        raise StockError(f"O Pixabay respondeu com erro {r.status_code}.")
    _CACHE[lang, query] = (time.time(), r.json().get("hits", []))
    return _CACHE[lang, query][1]


def search(query: str, ratio: float, lang: str = "en") -> list[dict]:
    """Busca com todas as palavras e, se vier pouco, com menos. Vídeos no formato do anúncio vêm primeiro."""
    k = key()
    if not k:
        raise StockError("Conecte a chave grátis do Pixabay antes de buscar.")
    words, out = query.split(), {}
    for n in range(len(words), 0, -1):
        for v in _ask(" ".join(words[:n]), k, lang):
            out.setdefault(v["id"], v)
        if len(out) >= 6:
            break
    shape = lambda v: (lambda f: (f["width"] < f["height"]) == (ratio < 1))(_file(v, 0) or {"width": 1, "height": 1})
    return sorted((v for v in out.values() if _file(v, 0)), key=lambda v: not shape(v))


def pick(videos: list[dict], seconds: float, used: set) -> dict | None:
    """O 1º que ainda não foi usado, de preferência com duração suficiente."""
    free = [v for v in videos if v["id"] not in used]
    return next((v for v in free if v.get("duration", 0) >= seconds), free[0] if free else None)


def _file(v: dict, need: int) -> dict | None:
    """A menor versão com altura suficiente; sem nenhuma, a maior."""
    fs = sorted((f for f in v.get("videos", {}).values() if f.get("url") and f.get("width") and f.get("height")), key=lambda f: f["height"])
    return next((f for f in fs if f["height"] >= need), fs[-1] if fs else None)


def download(v: dict, need: int, out: Path) -> Path:
    tmp = out.with_suffix(".baixando")
    try:
        with requests.get(_file(v, need)["url"], headers=UA, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for part in r.iter_content(1 << 20):
                    f.write(part)
    except requests.RequestException as err:
        raise StockError("O download da cena falhou. Tente de novo.") from err
    tmp.replace(out)
    return out
