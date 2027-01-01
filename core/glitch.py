"""Filtros de falha: cores separadas, linhas rasgadas, listras de TV e chiado, só no trecho e na área escolhidos."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import captions, media, swap

# split: distância entre as cores · tear: linhas que tremem · block: faixas que pulam · wave: onda · lines: listras de TV
# noise: chiado · dark: escurece · pulse: vem em pancadas · gray: tira a cor · rate: mudanças por segundo
KINDS = {
    "Falha de TV (como no exemplo)": dict(split=12, tear=15, block=30, wave=0, lines=0.3, noise=9, dark=0.14, pulse=0, gray=0.12, rate=12),
    "Falha rápida (pancadas)": dict(split=20, tear=8, block=80, wave=0, lines=0.12, noise=12, dark=0.05, pulse=1, gray=0, rate=15),
    "Fita VHS antiga": dict(split=7, tear=2.5, block=10, wave=5, lines=0.22, noise=26, dark=0.12, pulse=0, gray=0.35, rate=10),
    "Cores separadas (limpo)": dict(split=14, tear=0, block=0, wave=0, lines=0, noise=0, dark=0, pulse=0, gray=0, rate=8),
    "Distorção em onda": dict(split=6, tear=0, block=0, wave=22, lines=0.08, noise=6, dark=0, pulse=0, gray=0, rate=12),
    "Estática (sinal fraco)": dict(split=6, tear=5, block=40, wave=0, lines=0.3, noise=85, dark=0.2, pulse=0, gray=0.8, rate=20),
}
AREAS = {"Tela inteira": (0, 0, 1, 1), "Metade de cima": (0, 0, 1, 0.5), "Metade de baixo": (0, 0.5, 1, 1), "Só o meio": (0, 0.25, 1, 0.75),
         "Lado esquerdo": (0, 0, 0.5, 1), "Lado direito": (0.5, 0, 1, 1)}


class GlitchError(RuntimeError):
    pass


def effect(fr: np.ndarray, t: float, kind: str, force: float = 1.0) -> np.ndarray:
    """Aplica o filtro num quadro. O mesmo instante sempre dá a mesma falha, então a prévia é igual ao vídeo."""
    import cv2
    k = KINDS[kind]
    h, w = fr.shape[:2]
    size, tick = max(h, w) / 960, int(t * k["rate"])      # as medidas acima são para 960 pontos
    rng = np.random.default_rng(tick * 7919 + 11)
    f = force
    if k["pulse"]:                       # quase limpo, com pancadas fortes
        f *= 1.0 if rng.random() < 0.45 else 0.12
    row, thin = np.arange(h, dtype=np.float32), max(round(3 * size), 1)

    # quanto cada linha anda para o lado
    move = np.zeros(h, np.float32)
    if k["tear"]:
        r = rng.standard_normal(h // thin + 1) * (rng.random(h // thin + 1) < 0.55)
        level = np.interp(row, np.linspace(0, h, 9), rng.uniform(0.25, 1.4, 9))      # umas partes tremem mais que outras
        move += np.repeat(r, thin)[:h] * k["tear"] * 0.6 * level
    if k["block"]:
        for _ in range(rng.integers(2, 6)):
            a = int(rng.integers(0, h))
            move[a : a + int(h * rng.uniform(0.006, 0.05))] += rng.uniform(-1, 1) * k["block"]
    if k["wave"]:
        move += k["wave"] * (0.7 * np.sin(row / h * 14 + t * 5) + 0.3 * np.sin(row / h * 47 - t * 9))
    move *= f * size

    gap = k["split"] * f * size * rng.uniform(0.7, 1.25)
    wild = np.repeat(rng.standard_normal(h // thin + 1), thin)[:h] * gap * 0.35 if k["tear"] else 0
    x, y = np.arange(w, dtype=np.float32)[None], np.repeat(row[:, None], w, 1)
    out = np.empty_like(fr)
    for c, side in ((0, -1), (1, 0), (2, 1)):              # azul para um lado, vermelho para o outro
        out[..., c] = cv2.remap(fr[..., c], x + (move + side * (gap + wild))[:, None].astype(np.float32), y, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
    img = out.astype(np.float32)
    if k["gray"]:
        # só apaga a cor de verdade; as bordas coloridas da falha continuam
        base = fr.astype(np.float32)
        g = min(k["gray"] * f, 1)
        img -= g * (base - base.mean(axis=2, keepdims=True))
    if k["noise"]:
        gh, gw = max(round(h / (1.4 * size)), 1), max(round(w / (1.4 * size)), 1)
        grain = rng.standard_normal((gh, gw)).astype(np.float32)
        img += cv2.resize(grain, (w, h), interpolation=cv2.INTER_NEAREST)[..., None] * k["noise"] * f
    if k["lines"]:
        step = max(round(4 * size), 2)
        img *= np.where((np.arange(h) + tick) % step < step / 2, 1.0, 1 - k["lines"] * min(f, 1.5))[:, None, None].astype(np.float32)
    img *= 1 - min(k["dark"] * f, 0.7)
    return np.clip(img, 0, 255).astype(np.uint8)


_boxes: dict[str, tuple[float, np.ndarray]] = {}


def _box(p: dict, t: float) -> np.ndarray | None:
    """Rosto da pessoa neste instante: x, y, largura e altura, de 0 a 1."""
    if p["boxes"] not in _boxes:
        with np.load(p["boxes"]) as z:
            _boxes[p["boxes"]] = (float(z["fps"]), z["box"])
    fps, box = _boxes[p["boxes"]]
    b = box[min(max(int(round(t * fps)), 0), len(box) - 1)]
    return None if np.isnan(b[0]) else b


def apply(fr: np.ndarray, t: float, parts: list[dict]) -> np.ndarray:
    """parts: {t0, t1, kind, force, area (x0, y0, x1, y1 de 0 a 1)}. Com `boxes`, segue o rosto de uma pessoa e o esconde."""
    out = None
    h, w = fr.shape[:2]
    for p in parts:
        if not p["t0"] <= t < p["t1"]:
            continue
        out = fr.copy() if out is None else out
        area = p["area"]
        if p.get("boxes"):
            b = _box(p, t)
            if b is None:                # não deu para seguir o rosto aqui: esconde a cena inteira
                import cv2
                tiny = cv2.resize(out, (9, max(round(9 * h / w), 3)), interpolation=cv2.INTER_AREA)
                out[:] = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_CUBIC)
                area = (0, 0, 1, 1)
            else:
                x, y, bw, bh = b * (w, h, w, h)
                swap._blur(out, (x, y, bw, bh))
                if not p.get("whole"):
                    area = tuple(np.clip([b[0] - 0.4 * b[2], b[1] - 0.35 * b[3], b[0] + 1.4 * b[2], b[1] + 1.35 * b[3]], 0, 1))
        x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(area, (w, h, w, h)))
        if x1 - x0 > 8 and y1 - y0 > 8:
            out[y0:y1, x0:x1] = effect(out[y0:y1, x0:x1], t, p["kind"], p["force"])
    return fr if out is None else out


def follow(video: Path, info, photos: list[Path], folder: Path, progress) -> list[tuple[float, float, str]]:
    """Acha a pessoa das fotos: [(começo, fim, arquivo com a posição do rosto)], já juntando cenas vizinhas."""
    refs = swap._refs(*swap._models(), photos)
    try:
        faces = swap.load_faces(folder)          # o mesmo vídeo não é lido duas vezes
    except (OSError, KeyError, ValueError):
        faces = swap.read_faces(video, info, folder, progress)
    sim = (faces["vec"] @ refs.T).max(axis=1) if len(faces["vec"]) else np.zeros(0)
    sure = faces["vec"][sim >= 0.5]      # rostos dela confirmados no próprio vídeo: ajudam a achar de perfil e com outra luz
    more = np.concatenate([refs, sure[:: max(len(sure) // 30, 1)]])
    first = {s["id"] for s in swap.decide(faces, info, folder, refs) if s["found"] and s["score"] >= swap.SURE}
    shots = [s for s in swap.decide(faces, info, folder, more) if s["found"] and (s["id"] in first or s["score"] >= 0.5)]
    if not shots:
        return []
    progress(0.6, desc="Seguindo o rosto da pessoa…")
    boxes = swap._track(video, info, [(s["f0"], s["f1"]) for s in shots], more, progress)
    size = np.array([info.width // 2 * 2, info.height // 2 * 2] * 2, float)
    grid = np.full((int(faces["end"]) + 1, 4), np.nan)
    for n, b in boxes.items():
        if n < len(grid):
            grid[n] = np.asarray(b) / size
    out = folder / f"seguir_{abs(hash(refs.tobytes())) % 10 ** 9}.npz"
    np.savez(out, fps=info.fps, box=grid)
    _boxes.pop(str(out), None)
    runs = []
    for s in shots:
        if runs and s["f0"] - runs[-1][1] <= 1:
            runs[-1][1] = s["f1"]
        else:
            runs.append([s["f0"], s["f1"]])
    half = 0.5 / info.fps
    return [(max(a / info.fps - half, 0), b / info.fps - half, str(out)) for a, b in runs]


def _noise_track(video: Path, parts: list[dict], out: Path) -> Path:
    """O som do vídeo com estalos de estática nos trechos com filtro."""
    from .assemble import save_wav
    media.to_wav(video, out, sr=48000, channels=2)
    x, sr = media.read_audio(out)
    x = x.copy()
    for p in parts:
        a, b = int(p["t0"] * sr), min(int(p["t1"] * sr), len(x))
        n = b - a
        if n < sr // 50:
            continue
        rng = np.random.default_rng(a + 5)
        gate = np.repeat(rng.random(n // (sr // 25) + 1) < 0.4, sr // 25)[:n].astype(np.float32)
        gate = np.convolve(gate, np.ones(96) / 96, mode="same")
        hum = 0.35 * np.sign(np.sin(2 * np.pi * 110 * np.arange(n) / sr))
        x[a:b] += ((rng.standard_normal(n) * 0.5 + hum) * gate * 0.055 * p["force"])[:, None]
    save_wav(out, np.clip(x, -1, 1).astype(np.float32), sr)
    return out


def render(video: Path, info, parts: list[dict], out: Path, noise: bool, work: Path, progress) -> Path:
    w, h = info.width // 2 * 2, info.height // 2 * 2
    noise = noise and info.has_audio
    sound = _noise_track(video, parts, work / "som.wav") if noise else video
    copy = not noise and video.suffix.lower() in (".mp4", ".mov", ".m4v")
    p = subprocess.Popen([media.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{info.fps:.3f}", "-i", "-",
                          "-i", str(sound), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-maxrate", "9M", "-bufsize", "18M", "-pix_fmt", "yuv420p",
                          "-c:a", *(["copy"] if copy else ["aac", "-b:a", "192k"]), "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    total = max(info.duration * info.fps, 1)
    try:
        for n, fr in enumerate(captions._ahead(lambda n, fr: apply(fr, n / info.fps, parts), swap.frames(video, info))):
            p.stdin.write(np.ascontiguousarray(fr).tobytes())
            if n % 25 == 0:
                progress(min(n / total, 0.99), desc=f"Aplicando o filtro… {min(int(100 * n / total), 99)}%")
    except BrokenPipeError:
        pass
    p.stdin.close()
    if p.wait():
        raise GlitchError("O ffmpeg não conseguiu montar o vídeo.")
    return out


def frame_at(video: Path, info, t: float) -> np.ndarray:
    w, h = info.width // 2 * 2, info.height // 2 * 2
    for back in (0.0, 0.3, 1.0):         # no finalzinho a imagem pode acabar antes do som
        r = subprocess.run([media.FFMPEG, "-v", "error", "-ss", f"{max(min(t, info.duration - 0.1) - back, 0):.3f}", "-i", str(video), "-map", "0:v:0",
                            "-vf", f"scale={w}:{h},setsar=1", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
        if len(r.stdout) >= w * h * 3:
            return np.frombuffer(r.stdout[: w * h * 3], np.uint8).reshape(h, w, 3)
    raise GlitchError("Não consegui ler esse momento do vídeo.")


def clip(video: Path, info, parts: list[dict], t0: float, t1: float, out: Path, most: float = 8.0) -> Path:
    """Vídeo curto e leve do trecho, com um respiro antes e depois, para ver a falha entrando e saindo."""
    a = max(t0 - 0.6, 0)
    b = min(min(t1, t0 + most) + 0.6, info.duration)
    k = min(1.0, 640 / max(info.width, info.height))
    w, h, fps = round(info.width * k / 2) * 2, round(info.height * k / 2) * 2, min(info.fps, 30)
    src = subprocess.Popen([media.FFMPEG, "-v", "error", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(video), "-map", "0:v:0", "-vf",
                            f"scale={w}:{h},setsar=1", "-r", f"{fps:.3f}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    dst = subprocess.Popen([media.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
                            "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(video), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset",
                            "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)

    def read():
        while len(x := src.stdout.read(w * h * 3)) == w * h * 3:
            yield np.frombuffer(x, np.uint8).reshape(h, w, 3)

    try:
        for fr in captions._ahead(lambda n, fr: apply(fr, a + n / fps, parts), read()):
            dst.stdin.write(np.ascontiguousarray(fr).tobytes())
    except BrokenPipeError:
        pass
    finally:
        src.stdout.close()
        src.kill()
        src.wait()
    dst.stdin.close()
    if dst.wait() or not out.exists():
        raise GlitchError("Não consegui montar a prévia.")
    return out
