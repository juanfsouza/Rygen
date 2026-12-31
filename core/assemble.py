"""Monta o áudio e o vídeo final com os trechos corrigidos."""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import media

FADE = 0.012  # s, micro-fade nas emendas para não dar estalo


@dataclass
class Piece:
    kind: str          # "orig" | "new"
    t0: float = 0.0    # para "orig": intervalo no vídeo original
    t1: float = 0.0
    edit_id: int = 0   # para "new"
    duration: float = 0.0


# ---------------------------------------------------------------- áudio

def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def speech_rms(x: np.ndarray, sr: int) -> float:
    """RMS só das partes com voz (janelas de 20 ms acima de -45 dBFS)."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    win = max(int(sr * 0.02), 1)
    n = len(mono) // win
    if n == 0:
        return _rms(mono)
    frames = mono[: n * win].reshape(n, win)
    r = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    voiced = r[r > 10 ** (-45 / 20)]
    return float(np.sqrt(np.mean(voiced ** 2))) if len(voiced) else _rms(mono)


def trim_silence(x: np.ndarray, sr: int, thresh_db: float = -42, keep: float = 0.03) -> np.ndarray:
    mono = np.abs(x.mean(axis=1))
    win = max(int(sr * 0.01), 1)
    n = len(mono) // win
    if n == 0:
        return x
    env = mono[: n * win].reshape(n, win).max(axis=1)
    above = np.where(env > 10 ** (thresh_db / 20))[0]
    if len(above) == 0:
        return x
    a = max(above[0] * win - int(keep * sr), 0)
    b = min((above[-1] + 1) * win + int(keep * sr), len(x))
    return x[a:b]


_quiet: dict = {}


def _find_quiet(mono, orig, sr, win, sub):
    """(posição, nível) do trecho mais parado, ou None se o vídeo tem som o tempo todo."""
    voice, best, best_r = speech_rms(orig, sr), None, 1e9
    for i in range(0, len(mono) - win, win // 4):
        parts = [_rms(mono[k : k + sub]) for k in range(i, i + win - sub + 1, sub)]
        r = float(np.mean(parts))
        if min(parts) > 1e-5 and max(parts) < 2.5 * min(parts) and r < best_r:
            best, best_r = i, r
    if best is None or best_r > voice * 10 ** (-32 / 20):
        return None
    return best, best_r


def room_tone(orig: np.ndarray, sr: int, length: int, seconds: float = 0.25) -> np.ndarray:
    """Ruído de sala parecido com o do vídeo, sem repetir nada que dê para reconhecer.

    Só entra se o vídeo tiver um trecho realmente parado. Num vídeo com fala ou música do começo ao fim, o
    "trecho mais quieto" é um pedaço de sílaba, e repeti-lo faz um tique no vídeo inteiro: aí fica sem ruído."""
    none = np.zeros((max(length, 0), orig.shape[1]), dtype=np.float32)
    win, sub = int(sr * seconds), max(int(sr * 0.025), 1)
    mono = orig.mean(axis=1)
    if len(mono) < win * 2 or length <= 0:
        return none
    key = (id(orig), len(orig))
    if _quiet.get("key") != key:
        _quiet.update(key=key, spot=_find_quiet(mono, orig, sr, win, sub), orig=orig)
    if not _quiet["spot"]:
        return none
    best, best_r = _quiet["spot"]
    # mesmo timbre do ruído, com fase sorteada: não vira laço
    chunk = orig[best : best + win] * np.hanning(win)[:, None]
    rng, n = np.random.default_rng(1), length + sr
    f_out, f_in = np.fft.rfftfreq(n, 1 / sr), np.fft.rfftfreq(win, 1 / sr)
    out = np.zeros((length, orig.shape[1]), dtype=np.float32)
    phase = np.exp(2j * np.pi * rng.random(len(f_out)))
    for c in range(orig.shape[1]):
        mag = np.convolve(np.abs(np.fft.rfft(chunk[:, c])), np.ones(5) / 5, mode="same")
        x = np.fft.irfft(np.interp(f_out, f_in, mag) * phase, n)[:length]
        out[:, c] = x * (best_r / max(_rms(x), 1e-9))
    return out


def build_new_segment(
    tts_wav: str | Path,
    orig: np.ndarray,
    sr: int,
    seg_t0: float,
    seg_t1: float,
    lead: float,
    tail: float,
    add_room_tone: bool = True,
    gain_db_extra: float = 0.0,
) -> np.ndarray:
    """Áudio novo do trecho: pausa + fala gerada (volume casado) + pausa, com ruído ambiente."""
    tmp = Path(tts_wav).with_suffix(".rs.wav")
    media.to_wav(tts_wav, tmp, sr=sr, channels=orig.shape[1])
    tts, _ = media.read_audio(tmp)
    tts = trim_silence(tts, sr)
    seg = orig[int(seg_t0 * sr) : int(seg_t1 * sr)]
    target = speech_rms(seg, sr) if len(seg) else 0.1
    gain = target / max(speech_rms(tts, sr), 1e-6) * 10 ** (gain_db_extra / 20)
    tts = tts * gain
    lead_n, tail_n = int(max(lead, 0) * sr), int(max(tail, 0) * sr)
    out = np.concatenate([
        np.zeros((lead_n, orig.shape[1]), np.float32),
        tts.astype(np.float32),
        np.zeros((tail_n, orig.shape[1]), np.float32),
    ])
    if add_room_tone:
        out = out + room_tone(orig, sr, len(out))
    return np.clip(out, -1, 1)


def _fade(x: np.ndarray, sr: int, start: bool, end: bool) -> np.ndarray:
    n = min(int(FADE * sr), len(x) // 2)
    if n <= 0:
        return x
    x = x.copy()
    ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    if start:
        x[:n] *= ramp
    if end:
        x[-n:] *= ramp[::-1]
    return x


def plan_pieces(edits: list[dict], total: float) -> list[Piece]:
    """Linha do tempo: original / trecho novo / original …"""
    pieces: list[Piece] = []
    cur = 0.0
    for e in sorted(edits, key=lambda e: e["t_start"]):
        if e["t_start"] > cur + 1e-3:
            pieces.append(Piece("orig", cur, e["t_start"]))
        if e["mode"] != "cortar":
            pieces.append(Piece("new", edit_id=e["id"], duration=e["new_duration"]))
        cur = e["t_end"]
    if total > cur + 1e-3:
        pieces.append(Piece("orig", cur, total))
    return pieces


def assemble_audio(orig: np.ndarray, sr: int, pieces: list[Piece], new_audio: dict[int, np.ndarray]) -> np.ndarray:
    parts = []
    for k, p in enumerate(pieces):
        x = orig[int(p.t0 * sr) : int(p.t1 * sr)] if p.kind == "orig" else new_audio[p.edit_id]
        parts.append(_fade(x, sr, start=k > 0, end=k < len(pieces) - 1))
    return np.concatenate(parts) if parts else orig


# ---------------------------------------------------------------- vídeo

def retime_segment(video: str | Path, t0: float, t1: float, new_dur: float, fps: float, out: str | Path) -> Path:
    """Corta o trecho original e estica/encolhe para durar exatamente new_dur (movimento de cabeça contínuo)."""
    ratio = new_dur / max(t1 - t0, 1e-3)
    media.run([
        "-ss", f"{t0:.3f}", "-i", str(video), "-t", f"{t1 - t0:.3f}", "-an",
        "-vf", f"setpts={ratio:.6f}*(PTS-STARTPTS),fps={fps:.3f}",
        "-t", f"{new_dur:.3f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-pix_fmt", "yuv420p", str(out),     # passagem: rápido e sem perda visível
    ])
    return Path(out)


def assemble_video(
    video: str | Path,
    info: media.VideoInfo,
    pieces: list[Piece],
    clips: dict[int, Path],
    audio_wav: str | Path,
    out: str | Path,
    crf: int = 18,
) -> Path:
    W, H, F = info.width or 1280, info.height or 720, info.fps or 25
    norm = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={F:.3f},format=yuv420p"
    inputs = ["-i", str(video)]
    clip_idx: dict[int, int] = {}
    for p in pieces:
        if p.kind == "new" and p.edit_id not in clip_idx:
            clip_idx[p.edit_id] = len(clip_idx) + 1
            inputs += ["-i", str(clips[p.edit_id])]
    audio_idx = len(clip_idx) + 1
    inputs += ["-i", str(audio_wav)]

    chains, labels = [], []
    for k, p in enumerate(pieces):
        lab = f"v{k}"
        if p.kind == "orig":
            chains.append(f"[0:v]trim=start={p.t0:.4f}:end={p.t1:.4f},setpts=PTS-STARTPTS,{norm}[{lab}]")
        else:
            i = clip_idx[p.edit_id]
            chains.append(
                f"[{i}:v]setpts=PTS-STARTPTS,{norm},tpad=stop_mode=clone:stop_duration=2,"
                f"trim=duration={p.duration:.4f},setpts=PTS-STARTPTS[{lab}]"
            )
        labels.append(f"[{lab}]")
    chains.append(f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0[vout]")
    script = Path(out).with_suffix(".filter.txt")
    script.write_text(";\n".join(chains), encoding="utf-8")
    media.run([
        *inputs, "-filter_complex_script", str(script),
        "-map", "[vout]", "-map", f"{audio_idx}:a",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out),
    ])
    return Path(out)


def speed_up(wav: str | Path, factor: float) -> None:
    """Acelera a fala sem mudar o tom (no próprio arquivo)."""
    tmp = Path(wav).with_suffix(".tempo.wav")
    media.run(["-i", str(wav), "-af", f"atempo={factor:.4f}", str(tmp)])
    tmp.replace(wav)


def assemble_video_by_parts(video, info, pieces: list[Piece], clips: dict[int, Path], audio_wav, out,
                            workdir: Path, crf: int = 18, progress=None, passing: bool = False) -> Path:
    """Igual ao assemble_video, mas um pedaço por vez: aguenta vídeos longos com centenas de frases."""
    W, H, F = info.width or 1280, info.height or 720, info.fps or 25
    norm = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
            f"fps={F:.3f},format=yuv420p,tpad=stop_mode=clone:stop_duration=2")
    names, clock, done = [], 0.0, 0
    for k, p in enumerate(pieces):
        clock += p.duration if p.kind == "new" else p.t1 - p.t0
        frames = round(clock * F) - done   # conta quadros no total, para o som não descolar da imagem
        if frames <= 0:
            continue
        done += frames
        if progress:
            progress(0.6 + 0.38 * k / len(pieces), desc=f"Montando vídeo… parte {k + 1} de {len(pieces)}")
        src = ["-ss", f"{p.t0:.4f}", "-i", str(video)] if p.kind == "orig" else ["-i", str(clips[p.edit_id])]
        name = f"parte_{k:04d}.mp4"
        media.run([*src, "-an", "-vf", f"setpts=PTS-STARTPTS,{norm}", "-frames:v", str(frames),
                   "-c:v", "libx264", *(["-preset", "ultrafast", "-crf", "8"] if passing else ["-preset", "medium", "-crf", str(crf)]), "-video_track_timescale", "90000",
                   str(workdir / name)])
        names.append(name)
    lst = workdir / "partes.txt"
    lst.write_text("".join(f"file '{n}'\n" for n in names), encoding="utf-8")
    media.run(["-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(audio_wav), "-map", "0:v", "-map", "1:a",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)])
    return Path(out)


# ---------------------------------------------------------------- pacote Colab

def make_colab_package(jobs_dir: Path, jobs: list[dict], fps: float, out_zip: Path) -> Path:
    manifest = {"app": "Rygen", "fps": fps, "jobs": jobs}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for j in jobs:
            z.write(jobs_dir / j["video"], j["video"])
            z.write(jobs_dir / j["audio"], j["audio"])
    return out_zip


def read_colab_results(zip_path: str | Path, dest: Path) -> dict[int, Path]:
    """Lê o zip devolvido pelo Colab: arquivos job_XX_lipsync.mp4."""
    dest.mkdir(parents=True, exist_ok=True)
    clips: dict[int, Path] = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            base = Path(name).name
            if base.startswith("job_") and base.endswith("_lipsync.mp4"):
                jid = int(base.split("_")[1])
                target = dest / base
                target.write_bytes(z.read(name))
                clips[jid] = target
    return clips


def save_wav(path: str | Path, x: np.ndarray, sr: int) -> Path:
    sf.write(str(path), x, sr, subtype="PCM_16")
    return Path(path)
