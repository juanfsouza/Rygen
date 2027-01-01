"""Separa a voz do resto (música, ambiente) com um modelo MDX-Net do UVR (licença MIT, crédito: Ultimate Vocal Remover)."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import requests

from . import media, power

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "modelos"
UVR = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
SEP = ("separa_voz.onnx", UVR + "UVR-MDX-NET-Inst_HQ_3.onnx", 66_759_214)
RATE, N_FFT, HOP, DIM_F, DIM_T = 44100, 6144, 1024, 3072, 256
GAIN = 1.022                      # correção de volume deste modelo


class ModelError(RuntimeError):
    pass


def get_model(name: str, url: str, size: int, progress=None, text: str = "") -> Path:
    """Baixa o modelo uma vez só. Se a internet cair no meio, o arquivo pela metade não é usado."""
    out = MODELS / name
    if out.exists() and out.stat().st_size == size:
        return out
    MODELS.mkdir(exist_ok=True)
    tmp = out.with_suffix(".baixando")
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            done = 0
            with open(tmp, "wb") as f:
                for part in r.iter_content(1 << 20):
                    f.write(part)
                    done += len(part)
                    if progress:
                        progress(0.1, desc=f"{text}… só na 1ª vez, {done / 1e6:.0f} de {size / 1e6:.0f} MB")
    except requests.RequestException as err:
        raise ModelError("não consegui baixar um arquivo da internet") from err
    if tmp.stat().st_size != size:
        raise ModelError("um arquivo veio incompleto da internet")
    tmp.replace(out)
    return out


def session(path: Path):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = power.threads()
    o.log_severity_level = 3
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def _instrumental(x: np.ndarray, ses, progress=None) -> np.ndarray:
    """x: [2, n] em 44,1 kHz. Devolve o som sem a voz."""
    trim, size = N_FFT // 2, HOP * (DIM_T - 1)
    fade = size // 8
    step = size - 2 * trim - fade
    n = x.shape[1]
    pad = np.pad(x, ((0, 0), (trim, size)))
    win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    env = np.zeros(size + N_FFT, np.float32)
    for t in range(DIM_T):
        env[t * HOP:t * HOP + N_FFT] += win ** 2
    out, weight = np.zeros((2, n + size), np.float32), np.zeros(n + size, np.float32)
    ramp = np.ones(size - 2 * trim, np.float32)
    ramp[:fade], ramp[-fade:] = np.linspace(1e-3, 1, fade), np.linspace(1, 1e-3, fade)
    starts = range(0, n, step)
    idx = np.arange(N_FFT)[None] + HOP * np.arange(DIM_T)[:, None]
    for k, a in enumerate(starts):
        c = np.pad(pad[:, a:a + size], ((0, 0), (0, max(0, size - pad[:, a:a + size].shape[1]))))
        c = np.pad(c, ((0, 0), (trim, trim)), mode="reflect")
        s = np.fft.rfft(c[:, idx] * win, axis=2)[:, :, :DIM_F].transpose(0, 2, 1)
        inp = np.stack([s[0].real, s[0].imag, s[1].real, s[1].imag]).astype(np.float32)
        inp[:, :3] = 0
        y = ses.run(None, {"input": inp[None]})[0][0]
        spec = np.zeros((2, DIM_T, N_FFT // 2 + 1), np.complex64)
        spec[:, :, :DIM_F] = np.stack([y[0] + 1j * y[1], y[2] + 1j * y[3]]).transpose(0, 2, 1)
        fr = np.fft.irfft(spec, N_FFT, axis=2).astype(np.float32) * win
        w = np.zeros((2, size + N_FFT), np.float32)
        for t in range(DIM_T):
            w[:, t * HOP:t * HOP + N_FFT] += fr[:, t]
        w = (w / np.maximum(env, 1e-3))[:, trim:trim + size][:, trim:-trim]
        out[:, a:a + w.shape[1]] += w * ramp
        weight[a:a + w.shape[1]] += ramp
        if progress:
            progress((k + 1) / len(starts))
    return (out / np.maximum(weight, 1e-6))[:, :n] * GAIN


_one = threading.Lock()


def split(wav: Path, folder: Path, progress=None) -> tuple[Path, Path]:
    """(voz.flac, fundo.flac) em `folder`, na mesma taxa e duração do original. Fica guardado para o mesmo vídeo."""
    voice, back = folder / "voz.flac", folder / "fundo.flac"
    if voice.exists() and back.exists():
        return voice, back
    with _one:
        if voice.exists() and back.exists():
            return voice, back
        model = get_model(*SEP, progress, "Baixando o separador de voz e música")
        folder.mkdir(parents=True, exist_ok=True)
        orig, sr = media.read_audio(wav)
        tmp = folder / f"_{os.getpid()}.wav"
        media.to_wav(wav, tmp, sr=RATE, channels=2)
        x = media.read_audio(tmp)[0].T
        back44 = _instrumental(x, session(model), progress and (lambda p: progress(p, desc=f"Separando a voz da música… {p:.0%}")))
        media.save_wav(tmp, back44.T, RATE)
        tmp2 = folder / f"_{os.getpid()}b.wav"
        media.to_wav(tmp, tmp2, sr=sr, channels=orig.shape[1])
        b = media.read_audio(tmp2)[0]
        b = np.pad(b, ((0, max(0, len(orig) - len(b))), (0, 0)))[:len(orig)]
        for f, data in ((voice, orig - b), (back, b)):
            media.save_wav(f.with_suffix(".tmp.flac"), data, sr)
            f.with_suffix(".tmp.flac").replace(f)
        for f in (tmp, tmp2):
            f.unlink(missing_ok=True)
    return voice, back
