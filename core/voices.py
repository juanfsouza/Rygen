"""Vozes nativas (Kokoro, dentro do Voicebox) e conversão para o timbre da pessoa (Chatterbox VC, licença MIT)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import media

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv_timbre"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
READY = VENV / "pronto.txt"

# idioma: tipo: {voz: altura média em Hz} — só as melhores vozes do Kokoro em cada idioma
NATIVE = {
    "en": {"f": {"af_heart": 199, "af_aoede": 174, "af_kore": 152}, "m": {"am_michael": 119}},
    "es": {"f": {"ef_dora": 0}, "m": {"em_alex": 0}},
    "pt": {"f": {"pf_dora": 0}, "m": {"pm_alex": 0}},
    "fr": {"f": {"ff_siwis": 0}},
    "it": {"f": {"if_sara": 0}, "m": {"im_nicola": 0}},
    "ja": {"f": {"jf_alpha": 0}, "m": {"jm_kumo": 0}},
    "zh": {"f": {"zf_xiaoxiao": 0}, "m": {"zm_yunxi": 0}},
}


# todas as vozes que dá para escolher, das melhores para as mais simples
CATALOG = {
    "en": {"f": ["af_heart", "af_bella", "af_aoede", "af_kore", "af_sarah", "af_nova", "af_alloy", "af_sky", "af_jessica",
                 "af_river", "af_nicole", "bf_emma", "bf_isabella", "bf_alice", "bf_lily"],
           "m": ["am_michael", "am_fenrir", "am_puck", "am_echo", "am_eric", "am_liam", "am_onyx", "am_adam",
                 "bm_george", "bm_fable", "bm_lewis", "bm_daniel"]},
    "es": {"f": ["ef_dora"], "m": ["em_alex"]},
    "pt": {"f": ["pf_dora"], "m": ["pm_alex"]},
    "fr": {"f": ["ff_siwis"]},
    "it": {"f": ["if_sara"], "m": ["im_nicola"]},
    "ja": {"f": ["jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro"], "m": ["jm_kumo"]},
    "zh": {"f": ["zf_xiaoxiao", "zf_xiaobei", "zf_xiaoni", "zf_xiaoyi"],
           "m": ["zm_yunxi", "zm_yunjian", "zm_yunxia", "zm_yunyang"]},
}
ACCENT = {"a": " (americana)", "b": " (britânica)"}


def voice_name(v: str) -> str:
    note = " · sussurrada" if v == "af_nicole" else ""
    return v[3:].capitalize() + ACCENT.get(v[0], "") + note


def catalog(lang: str | None, kind: str | None) -> list[str]:
    return CATALOG.get(lang or "", {}).get(kind or "", [])


def other_gender(lang: str | None, kind: str | None) -> str | None:
    """Sem voz nativa do tipo pedido (francês masculino), empresta a pronúncia da outra: o timbre troca a voz depois."""
    vs = [] if catalog(lang, kind) else catalog(lang, "f" if kind == "m" else "m")
    return vs[0] if vs else None


def sample(v: str | None) -> str | None:
    f = ROOT / "amostras" / f"{v}.mp3"
    return str(f) if v and f.exists() else None


class TimbreError(RuntimeError):
    pass


def median_pitch(wav: str | Path) -> float:
    """Altura média da voz em Hz (autocorrelação); 0 se não achar voz."""
    x, sr = media.read_audio(wav)
    x = x.mean(axis=1)
    step = max(sr // 16000, 1)
    x, sr = x[::step], sr // step
    n, lo, hi = int(sr * 0.04), int(sr / 350), int(sr / 70)
    loud = float(np.sqrt(np.mean(x ** 2))) * 0.7
    out = []
    for i in range(0, len(x) - n, n):
        f = x[i:i + n] - x[i:i + n].mean()
        if np.sqrt(np.mean(f ** 2)) < loud:
            continue
        ac = np.correlate(f, f, "full")[n - 1:]
        ac = ac / (ac[0] + 1e-9) / (1 - np.arange(n) / n)
        w = ac[lo:hi]
        if w.max() < 0.5:
            continue
        # 1º pico forte: evita confundir com a oitava de baixo
        pk = np.where((w[1:-1] >= w[:-2]) & (w[1:-1] >= w[2:]) & (w[1:-1] > 0.85 * w.max()))[0]
        if len(pk):
            out.append(sr / (lo + 1 + pk[0]))
    return float(np.median(out)) if out else 0.0


def native_voice(lang: str, ref_wav: str | Path, kind: str) -> str | None:
    """Voz nativa do tipo pedido ("f" ou "m") com o tom mais próximo do original; None se não houver."""
    voices = NATIVE.get(lang, {}).get(kind)
    if not voices:
        return None
    f0 = median_pitch(ref_wav) if len(voices) > 1 else 0
    return min(voices, key=lambda v: abs(voices[v] - f0)) if f0 else next(iter(voices))


def _install(progress=None) -> None:
    uv = shutil.which("uv") or shutil.which("uv", path=str(Path.home() / ".local" / "bin"))
    if not uv:
        raise TimbreError("não achei o instalador uv (rode instalar.bat de novo)")
    if progress:
        progress(0.55, desc="Instalando o conversor de timbre… só na 1ª vez, pode levar vários minutos")
    base = [uv, "pip", "install", "--python", str(PY)]
    cmds = [
        [uv, "venv", "--clear", str(VENV), "--python", "3.11"],
        [*base, "torch==2.6.0", "torchaudio==2.6.0", "--index-url", "https://download.pytorch.org/whl/cpu"],
        [*base, "chatterbox-tts==0.1.7", "setuptools<80"],
    ]
    for c in cmds:
        r = subprocess.run(c, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise TimbreError("a instalação falhou: " + " ".join(r.stderr.strip().splitlines()[-2:])[:400])
    READY.write_text("ok", encoding="utf-8")


def apply_timbre(wavs: list[Path], ref_wav: Path, progress=None) -> None:
    """Troca o timbre dos áudios (no próprio arquivo) pelo da referência, mantendo a pronúncia."""
    if not wavs:
        return
    if not (READY.exists() and PY.exists()):
        _install(progress)
    if progress:
        progress(0.4, desc="Carregando o timbre… pode ficar 1 a 3 minutos parado aqui, é normal")
    with tempfile.TemporaryDirectory() as td:
        job, log = Path(td) / "job.json", Path(td) / "log.txt"
        job.write_text(json.dumps({"wavs": [str(w) for w in wavs], "ref": str(ref_wav)}), encoding="utf-8")
        with open(log, "w", encoding="utf-8") as err:
            p = subprocess.Popen([str(PY), str(ROOT / "core" / "timbre_worker.py"), str(job)], stdout=subprocess.PIPE,
                                 stderr=err, text=True, encoding="utf-8", errors="replace",
                                 env={**os.environ, "PYTHONUTF8": "1"})
            for line in p.stdout:
                if progress and line.startswith("FEITO "):
                    k = int(line.split()[1])
                    progress(0.4 + 0.2 * k / len(wavs), desc=f"Aplicando o timbre da pessoa: {k} de {len(wavs)}")
            p.wait()
        missing = [w for w in wavs if not Path(f"{w}.timbre.wav").exists()]
        if p.returncode or missing:
            for w in wavs:
                Path(f"{w}.timbre.wav").unlink(missing_ok=True)
            tail = " ".join(log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-2:])
            raise TimbreError(tail[:400] or "o processo parou (pode ser falta de memória)")
        for w in wavs:
            Path(f"{w}.timbre.wav").replace(w)
