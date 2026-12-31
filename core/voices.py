"""Vozes nativas (Kokoro, dentro do Voicebox) e conversão para o timbre da pessoa (Chatterbox VC, licença MIT)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

from . import media, power

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv_timbre"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
READY = VENV / "pronto.txt"

# idioma: tipo: {voz: altura média em Hz} — só as melhores vozes do Kokoro em cada idioma
NATIVE = {
    "en": {"f": {"af_heart": 199, "af_aoede": 174, "af_kore": 152}, "m": {"am_michael": 119}},
    "es": {"f": {"ef_dora": 0}, "m": {"em_alex": 0}},
    "pt": {"f": {"pf_dora": 0}, "m": {"pm_alex": 0}},
    "fr": {"f": {"ff_siwis": 0}, "m": {"em_alex": 133, "im_nicola": 91}},     # sem homem francês: os dois que soam mais nativos
    "it": {"f": {"if_sara": 0}, "m": {"im_nicola": 0}},
    "ja": {"f": {"jf_alpha": 0}, "m": {"jm_kumo": 0}},
    "zh": {"f": {"zf_xiaoxiao": 0}, "m": {"zm_yunxi": 0}},
}


# todas as vozes que dá para escolher, das melhores para as mais simples
CATALOG = {
    "en": {"f": ["af_heart", "af_bella", "af_aoede", "af_kore", "af_sarah", "af_nova", "af_alloy", "af_sky", "af_jessica",
                 "af_river", "af_nicole", "bf_emma", "bf_isabella", "bf_alice", "bf_lily"],
           "m": ["am_michael", "am_fenrir", "am_puck", "am_echo", "am_eric", "am_liam", "am_onyx", "am_adam",
                 "am_santa", "bm_george", "bm_fable", "bm_lewis", "bm_daniel"]},
    "es": {"f": ["ef_dora"], "m": ["em_alex"]},
    "pt": {"f": ["pf_dora"], "m": ["pm_alex"]},
    "fr": {"f": ["ff_siwis"]},
    "it": {"f": ["if_sara"], "m": ["im_nicola"]},
    "ja": {"f": ["jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro"], "m": ["jm_kumo"]},
    "zh": {"f": ["zf_xiaoxiao", "zf_xiaobei", "zf_xiaoni", "zf_xiaoyi"],
           "m": ["zm_yunxi", "zm_yunjian", "zm_yunxia", "zm_yunyang"]},
}
# Vozes de outros idiomas do Kokoro que passaram no teste de sotaque (detector de idioma e transcrição) e são diferentes entre si.
# A pronúncia vem do idioma escolhido; a voz só empresta o timbre.
EXTRA = {
    "pt": {"f": ["bf_lily", "af_river", "af_sky", "hf_alpha", "if_sara", "af_nova", "af_jessica",
                 "af_alloy", "af_sarah"],
           "m": ["am_eric", "pm_santa", "bm_george", "bm_daniel", "am_liam", "im_nicola", "am_fenrir",
                 "am_michael", "hm_psi", "am_adam", "am_onyx", "hm_omega"]},
    "es": {"f": ["hf_alpha", "hf_beta", "if_sara", "bf_alice", "bf_isabella", "af_sky", "af_jessica",
                 "bf_emma"],
           "m": ["hm_omega", "hm_psi", "bm_daniel", "bm_lewis", "am_fenrir", "am_adam", "am_onyx",
                 "am_echo", "am_michael"]},
    "it": {"f": ["bf_lily", "ef_dora", "bf_alice", "bf_isabella", "hf_beta", "hf_alpha", "bf_emma"],
           "m": ["em_alex", "pm_santa", "bm_george", "am_adam", "bm_lewis", "hm_psi", "hm_omega",
                 "am_michael", "am_onyx", "bm_fable"]},
    "fr": {"f": ["if_sara", "ef_dora", "hf_alpha"],
           "m": ["em_alex", "im_nicola", "pm_santa"]},
}
for _l, _k in EXTRA.items():
    for _g, _v in _k.items():
        CATALOG[_l].setdefault(_g, []).extend(_v)
# altura típica de cada voz, em Hz, só para descrever na lista
HZ = {
    "af_alloy": 145, "af_aoede": 180, "af_bella": 198, "af_heart": 196, "af_jessica": 206, "af_kore": 152, "af_nova": 164,
    "af_river": 177, "af_sarah": 190, "af_sky": 158, "am_adam": 121, "am_echo": 109, "am_eric": 160, "am_fenrir": 140,
    "am_liam": 126, "am_michael": 116, "am_onyx": 88, "am_puck": 111, "bf_alice": 213, "bf_emma": 180, "bf_isabella": 200,
    "bf_lily": 195, "bm_daniel": 125, "bm_fable": 119, "bm_george": 142, "bm_lewis": 99, "ef_dora": 174, "em_alex": 133,
    "em_santa": 139, "ff_siwis": 205, "hf_alpha": 208, "hf_beta": 182, "hm_omega": 131, "hm_psi": 137, "if_sara": 214,
    "im_nicola": 91, "pf_dora": 178, "pm_alex": 136, "pm_santa": 142,
}
NAMES = {"alpha": "Anika", "beta": "Diya", "omega": "Arjun", "psi": "Rohan", "santa": "Noel"}     # nomes mais fáceis
HOME = {"a": "en", "b": "en", "e": "es", "f": "fr", "h": "hi", "i": "it", "j": "ja", "p": "pt", "z": "zh"}
ACCENT = {"a": " (americana)", "b": " (britânica)"}


def voice_name(v: str, lang: str | None = None) -> str:
    """Nome para a lista. Falando outro idioma, a voz não tem o sotaque de origem, então ele não aparece."""
    name = v[3:].capitalize() if v[0] in "jz" else NAMES.get(v[3:], v[3:].capitalize())
    hz = HZ.get(v)
    low, high = (165, 195) if v[1] == "f" else (115, 150)
    tone = "" if not hz else " · grave" if hz < low else " · aguda" if hz > high else " · média"
    accent = ACCENT.get(v[0], "") if lang in (None, HOME[v[0]]) else ""
    return name + accent + tone + (" · sussurrada" if v == "af_nicole" else "")


def catalog(lang: str | None, kind: str | None) -> list[str]:
    return CATALOG.get(lang or "", {}).get(kind or "", [])


def other_gender(lang: str | None, kind: str | None) -> str | None:
    """Sem voz nativa do tipo pedido (francês masculino), empresta a pronúncia da outra: o timbre troca a voz depois."""
    vs = [] if catalog(lang, kind) else catalog(lang, "f" if kind == "m" else "m")
    return vs[0] if vs else None


def sample(v: str | None, lang: str | None = None) -> str | None:
    if not v or v[:1] not in HOME:
        return None
    f = ROOT / "amostras" / (f"{v}.mp3" if lang in (None, HOME[v[0]]) else f"{lang}_{v}.mp3")
    return str(f) if f.exists() else None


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


class _Worker:
    """O conversor de timbre fica aberto por alguns minutos: abrir leva mais tempo que converter uma frase."""
    IDLE = 300

    def __init__(self, progress=None):
        self.log = Path(tempfile.gettempdir()) / "rygen_timbre.log"
        self.err = open(self.log, "w", encoding="utf-8", errors="replace")
        env = {**os.environ, "PYTHONUTF8": "1", "RYGEN_THREADS": str(power.cores())}
        if _gpu_ready(progress):
            env["RYGEN_GPU"] = str(VENV / "timbre_gpu.onnx")
        self.p = subprocess.Popen([str(PY), str(ROOT / "core" / "timbre_worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, text=True, encoding="utf-8", errors="replace", env=env)
        self.mode, self.timer = power.mode(), None
        for line in self.p.stdout:
            if line.startswith("PREPARANDO") and progress:
                progress(0.4, desc="Preparando o timbre para a sua placa de vídeo… só na 1ª vez")
            if line.startswith("ONDE "):
                print("Timbre roda em:", line[5:].strip(), flush=True)
            if line.startswith("PRONTO"):
                return
        self.close()
        raise TimbreError(self.tail())

    def tail(self) -> str:
        t = " ".join(self.log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-2:])
        return t[:400] or "o processo parou (pode ser falta de memória)"

    def alive(self) -> bool:
        return self.p.poll() is None and self.mode == power.mode()

    def run(self, job: Path, count: int, progress) -> None:
        self.p.stdin.write(f"{job}\n")
        self.p.stdin.flush()
        for line in self.p.stdout:
            if line.startswith("FEITO ") and progress:
                k = int(line.split()[1])
                progress(0.4 + 0.2 * k / count, desc=f"Aplicando o timbre da pessoa: {k} de {count}")
            elif line.startswith("FIM"):
                return
            elif line.startswith("ERRO "):
                raise TimbreError(line[5:].strip())
        raise TimbreError(self.tail())

    def close(self) -> None:
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        self.err.close()


_worker: _Worker | None = None
_worker_lock = threading.Lock()


def _gpu_ready(progress=None) -> bool:
    """Instala uma vez só o que leva o timbre para a placa de vídeo (25 MB, só no Windows). Sem isso, segue no processador."""
    ok, tried = VENV / "gpu_ok", VENV / "gpu_nao"
    if sys.platform != "win32" or tried.exists():
        return False
    if ok.exists():
        return True
    uv = shutil.which("uv") or shutil.which("uv", path=str(Path.home() / ".local" / "bin"))
    if not uv:
        return False
    if progress:
        progress(0.4, desc="Preparando a placa de vídeo para o timbre… só na 1ª vez")
    r = subprocess.run([uv, "pip", "install", "--python", str(PY), "onnx", "onnxruntime-directml"], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode:
        print("Placa de vídeo no timbre: não instalou:", r.stderr[-300:], flush=True)
        if "resolution" in r.stderr.lower() or "no solution" in r.stderr.lower():
            tried.write_text("x", encoding="utf-8")
        return False
    ok.write_text("ok", encoding="utf-8")
    return True


def _rest() -> None:
    """Fecha o conversor parado, para devolver a memória."""
    global _worker
    if _worker_lock.acquire(blocking=False):
        try:
            if _worker:
                _worker.close()
            _worker = None
        finally:
            _worker_lock.release()


def apply_timbre(wavs: list[Path], ref_wav: Path, progress=None) -> None:
    """Troca o timbre dos áudios (no próprio arquivo) pelo da referência, mantendo a pronúncia."""
    global _worker
    if not wavs:
        return
    if not (READY.exists() and PY.exists()):
        _install(progress)
    with _worker_lock, tempfile.TemporaryDirectory() as td:
        if _worker and _worker.timer:
            _worker.timer.cancel()
        if _worker and not _worker.alive():
            _worker.close()
            _worker = None
        try:
            if not _worker:
                if progress:
                    progress(0.4, desc="Carregando o timbre… pode ficar 1 a 3 minutos parado aqui, é normal")
                _worker = _Worker(progress)
            job = Path(td) / "job.json"
            job.write_text(json.dumps({"wavs": [str(w) for w in wavs], "ref": str(ref_wav)}), encoding="utf-8")
            _worker.run(job, len(wavs), progress)
            if missing := [w for w in wavs if not Path(f"{w}.timbre.wav").exists()]:
                raise TimbreError(f"faltaram {len(missing)} áudios")
        except (TimbreError, OSError) as err:
            for w in wavs:
                Path(f"{w}.timbre.wav").unlink(missing_ok=True)
            if _worker:
                _worker.close()
                _worker = None
            raise err if isinstance(err, TimbreError) else TimbreError(str(err)) from err
        for w in wavs:
            Path(f"{w}.timbre.wav").replace(w)
        _worker.timer = threading.Timer(_Worker.IDLE, _rest)
        _worker.timer.daemon = True
        _worker.timer.start()
