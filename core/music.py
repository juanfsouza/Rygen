"""Música de fundo: as que vêm com o Rygen, as da pessoa e a busca de músicas livres (CC0), sem chave."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests

from . import media

ROOT = Path(__file__).resolve().parent.parent
FOLDER, MINE = ROOT / "musicas", ROOT / "musicas" / "minhas"
API = "https://api.openverse.org/v1/audio/"
UA = {"User-Agent": "Rygen/1.0"}
NAMES = {"calma_1": "Calma 1 · harpa leve", "calma_2": "Calma 2 · etérea", "calma_3": "Calma 3 · relaxante",
         "emocional_1": "Emocional 1 · piano", "emocional_2": "Emocional 2 · piano nostálgico", "emocional_3": "Emocional 3 · cinematográfica",
         "alegre_1": "Alegre 1 · leve", "alegre_2": "Alegre 2 · animada", "inspiradora": "Inspiradora",
         "moderna_1": "Moderna 1 · suave", "moderna_2": "Moderna 2 · com batida", "suspense": "Suspense"}
MOODS = {"Alegre": "upbeat", "Romântica / emocional": "romantic", "Cinematográfica": "scoring", "Épica": "epic", "Eletrônica": "electronic",
         "Suspense / terror": "horror", "Engraçada": "comedy", "Do mundo": "world", "Variadas": "misc"}     # pastas do acervo FreePD (tudo CC0)
FREEPD = "https://archive.org/{}/freepd"
_found: dict = {}


class MusicError(RuntimeError):
    pass


def tracks() -> list[tuple[str, str]]:
    """(nome, caminho relativo) das músicas guardadas."""
    ours = [(n, f"{k}.mp3") for k, n in NAMES.items() if (FOLDER / f"{k}.mp3").exists()]
    mine = [(f"⭐ {f.stem}", f"minhas/{f.name}") for f in sorted(MINE.glob("*")) if f.suffix.lower() in (".mp3", ".wav", ".m4a", ".ogg", ".flac")]
    return ours + mine


def path(name: str | None) -> Path | None:
    f = FOLDER / name if name and any(name == v for _, v in tracks()) else None
    return f if f and f.exists() else None


def _safe(name: str) -> str:
    t = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^\w -]+", " ", t).strip()[:50] or "musica"


def keep(src: str | Path, name: str = "") -> str:
    """Guarda uma música na lista da pessoa, sempre em mp3."""
    MINE.mkdir(parents=True, exist_ok=True)
    base = _safe(name or Path(src).stem)
    out, n = MINE / f"{base}.mp3", 2
    while out.exists():
        out, n = MINE / f"{base} {n}.mp3", n + 1
    try:
        media.run(["-i", str(src), "-vn", "-map_metadata", "-1", "-t", "900", "-ar", "44100", "-b:a", "160k", str(out)])
    except RuntimeError as err:
        out.unlink(missing_ok=True)
        raise MusicError("Não consegui ler esse áudio. Tente em mp3 ou wav.") from err
    return f"minhas/{out.name}"


def _freepd() -> list[dict]:
    """A lista do FreePD, guardada no Internet Archive: uma consulta só enquanto o Rygen estiver aberto."""
    if "freepd" not in _found:
        try:
            r = requests.get(FREEPD.format("metadata"), headers=UA, timeout=40)
            r.raise_for_status()
            files = r.json().get("files", [])
        except (requests.RequestException, ValueError) as err:
            raise MusicError("Não consegui buscar. Confira a internet.") from err
        out = []
        for f in files:
            folder, _, name = f.get("name", "").rpartition("/")
            try:
                secs = round(float(f.get("length", 0)))
            except ValueError:
                continue
            if folder in MOODS.values() and name.endswith(".mp3") and 40 <= secs <= 600:
                out.append({"title": name[:-4][:60], "url": FREEPD.format("download") + "/" + quote(f["name"]), "secs": secs, "folder": folder})
        _found["freepd"] = out
    return _found["freepd"]


def search(query: str) -> list[dict]:
    q = (query or "").strip()
    if not q:
        raise MusicError("Escolha ou escreva um tipo de música.")
    if q in MOODS:
        return [t for t in _freepd() if t["folder"] == MOODS[q]]
    if q.lower() in _found:
        return _found[q.lower()]
    try:
        near = [t for t in _freepd() if q.lower() in t["title"].lower()]
    except MusicError:
        near = []
    try:
        r = requests.get(API, params={"q": q[:100], "license": "cc0,pdm", "length": "medium", "page_size": 20}, headers=UA, timeout=30)
    except requests.RequestException as err:
        raise MusicError("Não consegui buscar. Confira a internet.") from err
    if not r.ok and not near:
        raise MusicError("A busca por palavra é grátis, mas só aceita umas 10 por dia, e as de hoje acabaram. Use os tipos da lista, que não têm limite."
                         if r.status_code == 429 else f"A busca respondeu com erro {r.status_code}. Tente de novo mais tarde.")
    # confere a licença de novo aqui: só entra o que é livre para uso comercial e sem crédito obrigatório
    got = near + [{"title": (v.get("title") or "sem nome")[:60], "url": v["url"], "secs": round((v.get("duration") or 0) / 1000)}
                  for v in (r.json().get("results", []) if r.ok else []) if v.get("license") in ("cc0", "pdm") and str(v.get("url", "")).startswith("https://")]
    if r.ok:
        _found[q.lower()] = got
    return got


def download(item: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{_safe(item['title'])}{Path(item['url'].split('?')[0]).suffix.lower()[:5] or '.mp3'}"
    try:
        with requests.get(item["url"], headers=UA, stream=True, timeout=60) as r:
            r.raise_for_status()
            size = 0
            with open(out, "wb") as f:
                for part in r.iter_content(1 << 18):
                    size += len(part)
                    if size > 120e6:
                        raise MusicError("Essa música é grande demais.")
                    f.write(part)
    except requests.RequestException as err:
        raise MusicError("O download da música falhou. Tente outra.") from err
    return out


# ---------------------------------------------------------------- mistura

def _gated(x: np.ndarray, sr: int) -> float:
    """Volume médio só de onde há som."""
    m, n = x.mean(axis=1), max(int(sr * 0.05), 1)
    r = np.sqrt(np.mean(m[: len(m) // n * n].reshape(-1, n) ** 2, axis=1) + 1e-12)
    r = r[r > max(r.max() * 0.05, 1e-4)] if len(r) else r
    return float(np.sqrt(np.mean(r ** 2))) if len(r) else 0.0


def _duck(voice: np.ndarray, sr: int, depth_db: float) -> np.ndarray:
    """Ganho que abaixa a música enquanto alguém fala e devolve aos poucos na pausa."""
    n = int(sr * 0.05)
    m = voice.mean(axis=1)
    m = np.pad(m, (0, -len(m) % n)).reshape(-1, n)
    on = np.sqrt(np.mean(m ** 2, axis=1)) > 0.01
    g, out = 0.0, np.zeros(len(on))
    for i, talk in enumerate(on):
        g += ((1.0 if talk or on[i:i + 4].any() else 0.0) - g) * (0.35 if talk else 0.06)
        out[i] = g
    curve = np.interp(np.arange(len(voice)), np.arange(len(out)) * n + n / 2, out)
    return (10 ** (-depth_db * curve / 20)).astype(np.float32)[:, None]


def stretch(back: Path, seconds: float, tmp: Path, sr: int) -> np.ndarray:
    """Som de fundo do vídeo na duração nova, sem mudar o tom: acompanha as cenas em vez de cortar em cada frase."""
    x, _ = media.read_audio(back)
    rate = len(x) / sr / max(seconds, 0.1)
    if abs(rate - 1) > 0.003:
        media.run(["-i", str(back), "-af", f"atempo={min(max(rate, 0.5), 2):.6f}", "-ar", str(sr), "-c:a", "pcm_s16le", str(tmp)])
        x, _ = media.read_audio(tmp)
    n = round(seconds * sr)
    return np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]


def bed(track: Path, seconds: float, sr: int, channels: int, tmp: Path) -> np.ndarray:
    """A música na duração do vídeo: repete com emenda suave se for curta, com entrada e saída gradual."""
    media.to_wav(track, tmp, sr=sr, channels=channels)
    x, _ = media.read_audio(tmp)
    x = x / max(_gated(x, sr), 1e-5)
    n, fade = round(seconds * sr), min(int(2 * sr), len(x) // 4)
    out, at = np.zeros((n, channels), np.float32), 0
    while at < n:
        y = x.copy()
        up = np.sqrt(np.linspace(0, 1, fade, dtype=np.float32))[:, None]
        if at:
            y[:fade] *= up
        y[-fade:] *= up[::-1]
        m = min(len(y), n - at)
        out[at:at + m] += y[:m]
        at += len(y) - fade
    a, b = min(int(0.4 * sr), n), min(int(1.8 * sr), n)
    out[:a] *= np.linspace(0, 1, a, dtype=np.float32)[:, None]
    out[n - b:] *= np.linspace(1, 0, b, dtype=np.float32)[:, None]
    return out


def mix(voice: np.ndarray, sr: int, back: np.ndarray | None = None, music: np.ndarray | None = None, volume: float = 30) -> np.ndarray:
    """Voz + fundo do vídeo + música. `volume` (0 a 100): 100 deixa a música tão alta quanto a voz nas pausas."""
    fit = lambda x: np.pad(x, ((0, max(0, len(voice) - len(x))), (0, 0)))[:len(voice)]      # do tamanho exato da voz
    out = voice.copy()
    if back is not None:
        out += fit(back)
    if music is not None:
        level = _gated(voice, sr) or 0.1
        gain = 10 ** ((volume - 100) * 0.22 / 20) if volume > 0 else 0       # 30% = 15 dB abaixo da voz, e mais 5 enquanto alguém fala
        out += fit(music) * level * gain * _duck(voice, sr, 5)
    top = float(np.abs(out).max())
    return out / top * 0.97 if top > 0.97 else out
