"""Funções de mídia (ffmpeg embutido via imageio-ffmpeg, sem instalar nada no Windows)."""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import imageio_ffmpeg

    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # pragma: no cover
    FFMPEG = "ffmpeg"

SR = 48000  # taxa de amostragem de trabalho


def run(args: list[str]) -> str:
    """Roda o ffmpeg e devolve o stderr; levanta erro legível se falhar."""
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-y", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise RuntimeError(f"ffmpeg falhou:\n{tail}")
    return proc.stderr


@dataclass
class VideoInfo:
    duration: float
    fps: float
    width: int
    height: int
    has_audio: bool


def probe(path: str | Path) -> VideoInfo:
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-i", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    err = proc.stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    duration = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    if not m and ("Video:" in err or "Audio:" in err):       # gravação de tela e webm do navegador vêm sem a duração escrita: mede lendo
        out = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path), "-c", "copy", "-f", "null", "-"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
        for h, mi, sec in re.findall(r"time=(\d+):(\d+):([\d.]+)", out)[-1:]:
            duration = int(h) * 3600 + int(mi) * 60 + float(sec)
    fps = 25.0
    width = height = 0
    vline = next((l for l in err.splitlines() if "Video:" in l), "")
    if vline:
        mf = re.search(r"([\d.]+) fps", vline) or re.search(r"([\d.]+) tbr", vline)
        if mf:
            fps = float(mf[1])
        ms = re.search(r", (\d{2,5})x(\d{2,5})", vline)
        if ms:
            width, height = int(ms[1]), int(ms[2])
    has_audio = any("Audio:" in l for l in err.splitlines())
    return VideoInfo(duration, fps, width, height, has_audio)


def extract_audio(video: str | Path, out_wav: str | Path, sr: int = SR, mono: bool = False) -> Path:
    args = ["-i", str(video), "-vn", "-ar", str(sr)]
    if mono:
        args += ["-ac", "1"]
    args += ["-c:a", "pcm_s16le", str(out_wav)]
    run(args)
    return Path(out_wav)


def to_wav(src: str | Path, out_wav: str | Path, sr: int = SR, channels: int = 1) -> Path:
    run(["-i", str(src), "-vn", "-ar", str(sr), "-ac", str(channels), "-c:a", "pcm_s16le", str(out_wav)])
    return Path(out_wav)


def cut_video(video: str | Path, start: float, end: float, out: str | Path, fps: float | None = None) -> Path:
    """Corte com precisão de quadro (reencoda), sem áudio — é o que vai para o MuseTalk."""
    args = ["-ss", f"{start:.3f}", "-i", str(video), "-t", f"{max(end - start, 0.04):.3f}", "-an"]
    if fps:
        args += ["-r", f"{fps:.3f}"]
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(out)]
    run(args)
    return Path(out)


def cut_audio(wav: str | Path, start: float, end: float, out: str | Path) -> Path:
    data, sr = sf.read(str(wav), always_2d=True)
    a, b = int(start * sr), int(end * sr)
    sf.write(str(out), data[a:b], sr)
    return Path(out)


_audio: dict = {}


def read_audio(path: str | Path, keep: bool = False) -> tuple[np.ndarray, int]:
    """`keep`: guarda na memória o último pedido assim (o áudio do vídeo é usado em todas as frases). Não altere o que voltar."""
    if keep:
        key = (str(path), Path(path).stat().st_mtime_ns)
        if key not in _audio:
            _audio.clear()
            _audio[key] = read_audio(path)
        return _audio[key]
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    return data, sr


def save_wav(path: str | Path, x: np.ndarray, sr: int) -> Path:
    sf.write(str(path), np.clip(x, -1, 1), sr, subtype="PCM_16")
    return Path(path)
