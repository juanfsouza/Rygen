"""Descobre quem fala cada palavra, comparando as vozes. Roda neste PC (modelo CAM++ do 3D-Speaker, licença Apache 2.0)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import media
from .separate import get_model, session
from .transcribe import Word

SR = 16000
VOICE = ("reconhece_voz.onnx", "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
         "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", 29_596_979)
SAME = 0.36            # semelhança média a partir da qual dois grupos são a mesma pessoa
MOST, SMALL = 4, 1.5


def _mel(n=80, nfft=512, lo=20.0, hi=8000.0):
    f = lambda h: 1127 * np.log(1 + h / 700)
    b, m = np.linspace(f(lo), f(hi), n + 2), f(np.arange(nfft // 2) * SR / nfft)
    up, down = (m - b[:-2, None]) / (b[1:-1] - b[:-2])[:, None], (b[2:, None] - m) / (b[2:] - b[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down)).T


_MEL, _WIN = _mel(), np.hanning(400) ** 0.85


def _fbank(x: np.ndarray) -> np.ndarray:
    n = 1 + (len(x) - 400) // 160
    fr = x[np.arange(400) + 160 * np.arange(n)[:, None]].astype(np.float64) * 32768
    fr -= fr.mean(1, keepdims=True)
    fr = np.concatenate([fr[:, :1] * 0.03, fr[:, 1:] - 0.97 * fr[:, :-1]], 1) * _WIN
    y = np.log(np.maximum(np.abs(np.fft.rfft(fr, 512))[:, :256] ** 2 @ _MEL, 1.19e-7))
    return (y - y.mean(0)).astype(np.float32)


def _embed(ses, x: np.ndarray) -> np.ndarray:
    if len(x) < SR // 2:
        x = np.pad(x, (0, SR // 2 - len(x)))
    v = ses.run(None, {"x": _fbank(x)[None]})[0][0]
    return v / (np.linalg.norm(v) + 1e-9)


def _units(words: list[Word], goal: float = 2.6) -> list[tuple[int, int]]:
    """Pedaços curtos de fala, cortados onde é mais provável trocar de pessoa: pausa e pontuação."""
    out, a = [], 0
    while a < len(words):
        best, b = None, a + 1
        while b <= len(words):
            if b == len(words):
                if best is None or words[-1].end - words[a].start <= goal:
                    best = (0, b)
                break
            dur, gap = words[b - 1].end - words[a].start, words[b].start - words[b - 1].end
            end = words[b - 1].text[-1:]
            score = min(gap, 0.6) * 2 + (0.8 if end in ".!?…。！？" else 0.3 if end in ",;:" else 0) + min(dur, goal) / goal
            if dur >= 0.9 and (best is None or score > best[0]):
                best = (score, b)
            if gap > 0.6 or (dur >= goal and best):
                best = (0, b) if gap > 0.6 and (best is None or score >= best[0]) else best
                break
            b += 1
        out.append((a, best[1] if best else b))
        a = out[-1][1]
    return out


def _cluster(E: np.ndarray, secs: np.ndarray, want: int | None) -> np.ndarray:
    """Junta os pedaços parecidos (média entre grupos) até sobrar uma voz por grupo."""
    S, groups = E @ E.T, [[i] for i in range(len(E))]
    link = lambda a, b: float(np.average(S[np.ix_(a, b)], weights=np.outer(secs[a], secs[b])))
    while len(groups) > 1:
        s, i, j = max((link(a, groups[j]), i, j) for i, a in enumerate(groups) for j in range(i + 1, len(groups)))
        if len(groups) <= want if want else s < SAME:
            break
        groups[i] += groups.pop(j)
    # grupinho de menos de 1,5 s é ruído, risada ou palavra solta: vai para a voz mais parecida
    while len(groups) > 1:
        k = min(range(len(groups)), key=lambda g: secs[groups[g]].sum())
        if secs[groups[k]].sum() >= SMALL and len(groups) <= MOST:
            break
        g = groups.pop(k)
        groups[max(range(len(groups)), key=lambda n: link(g, groups[n]))] += g
    lab = np.zeros(len(E), int)
    for n, g in enumerate(groups):
        lab[g] = n
    return lab


def _snap(words: list[Word], lab: list[int]) -> list[int]:
    """Se a troca caiu a uma ou duas palavras do fim da frase, encosta nele."""
    def cut(i):                               # quanto parece um começo de frase na palavra i
        a, b = words[i - 1], words[i]
        return ((2 if a.text[-1:] in ".!?…。！？" else 0.4 if a.text[-1:] in ",;:" else 0) + min(b.start - a.end, 0.6) * 2
                + (0.5 if b.text[:1].isupper() and b.text not in ("I", "I'm", "I've", "I'll", "I'd") else 0))
    lab = list(lab)
    for i in [i for i in range(1, len(lab)) if lab[i] != lab[i - 1]]:
        near = [j for j in range(max(i - 2, 1), min(i + 3, len(lab))) if len(set(lab[min(i, j):max(i, j)])) <= 1]
        best = max(near, key=lambda j: cut(j) - 0.15 * abs(i - j))
        for k in range(min(i, best), max(i, best)):
            lab[k] = lab[i] if best < i else lab[i - 1]
    return lab


def find(words: list[Word], voice_wav: Path, tmp: Path, want: int | None = None, progress=None) -> list[int]:
    """Número da pessoa (1, 2…) de cada palavra; 1 é quem fala mais. `want`: quantas pessoas há, se já se sabe."""
    if want == 1 or not words:
        return [1] * len(words)
    model = get_model(*VOICE, progress, "Baixando o reconhecedor de vozes")
    if progress:
        progress(0.3, desc="Vendo quantas pessoas falam…")
    media.to_wav(voice_wav, tmp, sr=SR, channels=1)
    x, ses = media.read_audio(tmp)[0][:, 0], session(model)

    def cut(a, b):                            # sempre meio segundo ou mais, mesmo numa palavra sem duração no fim do vídeo
        mid, half = (a + b) / 2, max((b - a) / 2, 0.25)
        i = int(min(max(mid - half, 0), max(len(x) / SR - 0.5, 0)) * SR)
        return x[i:max(int((mid + half) * SR), i + SR // 2)]

    units = _units(words)
    E = np.array([_embed(ses, cut(words[a].start, words[b - 1].end)) for a, b in units])
    secs = np.array([max(words[b - 1].end - words[a].start, 0.1) for a, b in units])
    lab = _cluster(E, secs, want)
    n = lab.max() + 1
    if n > 1:
        C = np.array([np.average(E[lab == k], axis=0, weights=secs[lab == k]) for k in range(n)])
        C /= np.linalg.norm(C, axis=1, keepdims=True)
        # segunda passada, palavra a palavra: 1,6 s em volta de cada uma, trocando de pessoa só quando compensa
        P = np.array([_embed(ses, cut((w.start + w.end) / 2 - 0.8, (w.start + w.end) / 2 + 0.8)) for w in words]) @ C.T
        P += 0.35 * np.array([np.eye(n)[lab[next(u for u, (a, b) in enumerate(units) if a <= i < b)]] for i in range(len(words))])
        cost, back = P[0].copy(), []
        for i in range(1, len(words)):
            gap, end = words[i].start - words[i - 1].end, words[i - 1].text[-1:]
            pay = 1.6 - min(gap, 0.5) * 1.6 - (0.7 if end in ".!?…。！？" else 0.25 if end in ",;:" else 0)
            stay = cost[:, None] - pay * (1 - np.eye(n))
            back.append(stay.argmax(0))
            cost = stay.max(0) + P[i]
        path = [int(cost.argmax())]
        for b in reversed(back):
            path.append(int(b[path[-1]]))
        lab_w = _snap(words, path[::-1])
    else:
        lab_w = [0] * len(words)
    said = {k: sum(w.end - w.start for w, l in zip(words, lab_w) if l == k) for k in set(lab_w)}
    order = {k: i for i, k in enumerate(sorted(said, key=said.get, reverse=True), 1)}
    return [order[k] for k in lab_w]


def drop_ghosts(words: list[Word], voice_wav: Path) -> list[Word]:
    """Tira as palavras que a transcrição inventou onde só há música: ali não existe voz."""
    x, sr = media.read_audio(voice_wav)
    x = x.mean(axis=1)
    runs = [[0]]                              # olha a fala entre duas pausas inteira: uma palavra baixa no meio dela é normal
    for i in range(1, len(words)):
        if words[i].start - words[i - 1].end > 0.4:
            runs.append([])
        runs[-1].append(i)
    level = lambda r: float(np.sqrt(np.mean(x[int(words[r[0]].start * sr):int(words[r[-1]].end * sr) + 1] ** 2) + 1e-12))
    normal = np.median([v for r in runs for v in [level(r)] * len(r)])
    out = []
    for r in runs:
        db = 20 * np.log10(level(r) / normal)
        if db > -26 and (db > -14 or np.mean([words[i].prob for i in r]) > 0.4):
            out += [words[i] for i in r]
    return out
