"""Tradução do vídeo: divide a transcrição em frases e traduz no próprio PC (MADLAD-400, licença Apache 2.0)."""
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .transcribe import Word
from .voicebox import Voicebox, VoiceboxError

# idiomas que o Qwen3-TTS fala
LANGS = {
    "Inglês": "en", "Espanhol": "es", "Português": "pt", "Francês": "fr", "Italiano": "it",
    "Alemão": "de", "Russo": "ru", "Japonês": "ja", "Coreano": "ko", "Chinês": "zh",
}
LANG_NAMES = {v: k for k, v in LANGS.items()}
MODEL_REPO = "santhosh/madlad400-3b-ct2"

_END = re.compile(r"[.!?…。！？][\"'”’)]*$")
_ABBR = re.compile(r"^(dra?|sra?|srta|mrs?|ms|profa?|st|sta|mme|m|vs|etc|n[ºo])\.$", re.I)
_COMMA = re.compile(r"[,;:、，][\"'”’)]*$")


def split_sentences(words: list[Word], max_len: float = 12.0, gap: float = 0.8, who: list[int] | None = None) -> list[tuple[int, int]]:
    """Índices [a, b) de cada frase. Corta na pontuação, em pausas longas e, se a frase for enorme, na vírgula. Troca de pessoa sempre corta."""
    out: list[tuple[int, int]] = []
    a = 0
    for i, w in enumerate(words):
        last = i == len(words) - 1
        pause = 0.0 if last else words[i + 1].start - w.end
        dur = w.end - words[a].start
        if (last or pause >= gap or (who and who[i + 1] != who[i]) or (_END.search(w.text) and not _ABBR.match(w.text) and dur >= 1.0)
                or (dur >= max_len * 0.6 and _COMMA.search(w.text)) or dur >= max_len):
            out.append((a, i + 1))
            a = i + 1
    return out


def _sentences(text: str) -> list[str]:
    out, cur = [], []
    for w in text.split():
        cur.append(w)
        if _END.search(w) and not _ABBR.match(w):
            out.append(" ".join(cur))
            cur = []
    return out + ([" ".join(cur)] if cur else [])


def drop_extra(old: str, new: str) -> str:
    """O tradutor às vezes repete ou inventa frases no fim: mantém no máximo a quantidade do original."""
    n = max(len(_sentences(old)), 1)
    return " ".join(_sentences(new)[:n])


def make_edits(words: list[Word], spans: list[tuple[int, int]], texts: list[str], duration: float) -> list[dict]:
    """Um trecho por frase, no mesmo formato que o resto do app usa."""
    edits = []
    for k, ((a, b), new) in enumerate(zip(spans, texts), 1):
        first, last = words[a].start, words[b - 1].end
        prev_end = words[a - 1].end if a > 0 else 0.0
        nxt = words[b].start if b < len(words) else duration
        t0 = max(0.0, first - min(max(first - prev_end, 0) / 2, 0.15))
        t1 = min(duration, last + min(max(nxt - last, 0) / 2, 0.15))
        if edits:
            t0 = max(t0, edits[-1]["t_end"])
        if t1 - t0 < 0.1 or not new.strip():
            continue
        old = " ".join(w.text for w in words[a:b])
        edits.append({
            "id": len(edits) + 1, "w_start": a, "w_end": b, "t_start": round(t0, 3), "t_end": round(t1, 3),
            "old_text": old, "new_text": new.strip(), "changes": [], "mode": "lipsync",
            "lead": round(max(first - t0, 0.03), 3), "tail": round(max(t1 - last, 0.03), 3),
            "tts": None, "seg": None, "new_duration": None, "seed": None,
        })
    return edits


def translate(texts: list[str], target: str, progress=None) -> list[str]:
    """Traduz num processo separado: quando ele termina, a memória do tradutor (~3 GB) volta inteira para o PC."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as td:
        job, log = Path(td) / "job.json", Path(td) / "log.txt"
        job.write_text(json.dumps({"texts": texts, "target": target}, ensure_ascii=False), encoding="utf-8")
        with open(log, "w", encoding="utf-8") as err:
            proc = subprocess.Popen([sys.executable, "-m", "core.translate", str(job)], cwd=root, env=env,
                                    stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf-8")
            for line in proc.stdout:
                if progress and line.startswith("FRASE "):
                    i = int(line.split()[1])
                    progress(i / max(len(texts), 1), desc=f"Traduzindo frase {i + 1} de {len(texts)}…")
            proc.wait()
        done = json.loads(job.read_text(encoding="utf-8"))
        if proc.returncode != 0 or "result" not in done:
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:])
            raise RuntimeError("A tradução falhou. Confira a internet (na 1ª vez baixa ~3 GB) e a memória livre "
                               f"(precisa de uns 6 GB).\n{tail}")
        return done["result"]


def _translate_here(texts: list[str], target: str, progress=None) -> list[str]:
    import ctranslate2
    import sentencepiece as spm
    from huggingface_hub import snapshot_download

    files = ["config.json", "model.bin", "sentencepiece.model", "shared_vocabulary.json"]
    path = None
    try:
        path = snapshot_download(MODEL_REPO, allow_patterns=files, local_files_only=True)  # já baixado: nem usa internet
    except Exception:
        pass
    if path is None or not all((Path(path) / f).exists() for f in files):
        path = snapshot_download(MODEL_REPO, allow_patterns=files)
    sp = spm.SentencePieceProcessor(model_proto=(Path(path) / "sentencepiece.model").read_bytes())    # pelo nome, falha em pasta com acento
    tr = ctranslate2.Translator(path, device="cpu", compute_type="int8", intra_threads=os.cpu_count() or 4)
    out = []
    try:
        for i, t in enumerate(texts):
            if progress:
                progress(i)
            toks = sp.encode(f"<2{target}> {t}", out_type=str)
            res = tr.translate_batch([toks], beam_size=4, no_repeat_ngram_size=4,
                                     max_decoding_length=max(48, len(toks) * 3))
            out.append(drop_extra(t, sp.decode(res[0].hypotheses[0]).strip()))
    finally:
        del tr           # libera ~3 GB antes de gerar a voz
        gc.collect()
    return out


def review_flags(old: str, new: str, seconds: float) -> str:
    """Avisos de tradução suspeita (não substitui a revisão de uma pessoa)."""
    a, b = old.split(), new.split()
    out = []
    low = [re.sub(r"\W+", "", w.lower()) for w in b]
    tri = [tuple(low[i:i + 3]) for i in range(len(low) - 2)]
    if len(tri) != len(set(tri)):
        out.append("repetiu palavras")
    if len(a) >= 3 and len(b) > 1.4 * len(a):
        out.append("pode ter inventado algo")
    if len(a) >= 5 and len(b) < 0.5 * len(a):
        out.append("pode ter cortado algo")
    n_old, n_new = set(re.findall(r"\d+", old)), set(re.findall(r"\d+", new))
    if n_new and n_new != n_old:   # número por extenso não conta como erro
        out.append("confira os números")
    if seconds > 0 and len(new) / seconds > 24:
        out.append("longa para o tempo")
    return "⚠️ " + ", ".join(out) if out else ""


def ai_prompt(edits: list[dict], source: str, target: str) -> str:
    """Texto pronto para colar numa IA grátis (ChatGPT, Gemini, Claude…)."""
    lines = "\n".join(f"{e['id']}. ({e['t_end'] - e['t_start']:.1f}s) {e['old_text']}" for e in edits)
    return (f"Traduza esta narração de vídeo de {source} para {target}, com o jeito natural de um nativo falar. "
            "O texto foi transcrito por computador: use o contexto para corrigir palavras ouvidas errado. "
            "Não invente nem corte informação. Cada frase precisa caber no tempo entre parênteses. "
            "Escreva números por extenso. Responda só com as frases, numeradas igual, uma por linha, sem o tempo.\n\n" + lines)


def parse_ai(text: str) -> dict[int, str]:
    out = {}
    for line in (text or "").splitlines():
        m = re.match(r"^\W*(\d+)\s*[.):\-–]\**\s*(?:\([\d.,]+\s*s\)\s*)?(.+)$", line.strip())
        if m:
            out[int(m[1])] = m[2].strip().strip("*").strip()
    return out


def _voicebox_exe() -> Path | None:
    roots = [os.environ.get(k) for k in ("ProgramFiles", "LOCALAPPDATA", "ProgramFiles(x86)")]
    cands = [Path(r) / sub / "voicebox.exe" for r in roots if r for sub in ("Voicebox", "Programs/Voicebox")]
    return next((c for c in cands if c.exists()), None)


def temp_has_accent() -> bool:
    """O módulo de pronúncia do Voicebox não lê pastas com acento, como C:\\Users\\zedão."""
    return not (tempfile.gettempdir().isascii() and str(Path.home()).isascii())


def _voicebox_env() -> dict:
    """Se a pasta temporária tiver acento, o Voicebox se descompacta em outra, sem acento."""
    env = dict(os.environ)
    if temp_has_accent():
        for base in (env.get("PUBLIC"), env.get("ProgramData"), env.get("SystemDrive", "C:") + "\\"):
            if not base or not base.isascii():
                continue
            folder = Path(base) / "RygenTemp"
            try:
                folder.mkdir(parents=True, exist_ok=True)
                probe = folder / "teste.txt"
                probe.write_text("ok")
                probe.unlink()
            except OSError:
                continue
            env["TEMP"] = env["TMP"] = str(folder)
            break
    return env


def _start_voicebox(vb: Voicebox, exe: Path, wait: float, progress, text: str) -> Voicebox:
    subprocess.Popen([str(exe)], cwd=str(exe.parent), env=_voicebox_env())
    t0 = time.time()
    while time.time() - t0 < wait:
        if progress:
            progress(0.02, desc=text)
        time.sleep(2)
        try:
            vb.health()
            return vb
        except VoiceboxError:
            pass
    raise VoiceboxError("Abri o Voicebox, mas ele não respondeu. Confira se ele terminou de carregar e tente de novo.")


def ensure_voicebox(url: str, wait: float = 300, progress=None) -> Voicebox:
    """Conecta no Voicebox; se estiver fechado, tenta abrir o app sozinho."""
    vb = Voicebox(url)
    try:
        vb.health()
        return vb
    except VoiceboxError:
        exe = _voicebox_exe()
        if exe is None:
            raise
    return _start_voicebox(vb, exe, wait, progress, "Abrindo o Voicebox…")


def _voicebox_running() -> bool:
    r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq voicebox.exe", "/NH"], capture_output=True, text=True,
                       errors="replace")
    return "voicebox.exe" in r.stdout.lower()


def reopen_voicebox(url: str, progress=None) -> Voicebox:
    """Fecha o Voicebox com calma (sem forçar) e abre de novo usando uma pasta sem acento."""
    exe = _voicebox_exe()
    if os.name != "nt" or exe is None:
        raise VoiceboxError("não achei o Voicebox instalado para reabrir")
    vb = Voicebox(url)
    if progress:
        progress(0.04, desc="Reabrindo o Voicebox para corrigir a pronúncia… pode levar uns minutos")
    subprocess.run(["taskkill", "/IM", "voicebox.exe"], capture_output=True)
    time.sleep(3)
    try:
        vb._req("POST", "/shutdown")   # caso o servidor tenha ficado ligado sem a janela
    except (VoiceboxError, OSError):
        pass
    for _ in range(15):
        try:
            vb.health()
            up = True
        except VoiceboxError:
            up = False
        if not up and not _voicebox_running():
            return _start_voicebox(vb, exe, 300, progress, "Reabrindo o Voicebox para corrigir a pronúncia…")
        time.sleep(2)
    raise VoiceboxError("o Voicebox não fechou sozinho")


if __name__ == "__main__":
    _job = Path(sys.argv[1])
    _d = json.loads(_job.read_text(encoding="utf-8"))
    _d["result"] = _translate_here(_d["texts"], _d["target"], lambda i: print(f"FRASE {i}", flush=True))
    _job.write_text(json.dumps(_d, ensure_ascii=False), encoding="utf-8")
