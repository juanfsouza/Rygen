"""Rygen — traduz vídeos (voz, legendas) e corrige frases ditas errado, com a sua própria voz.

1. Transcreve o vídeo (Whisper, na CPU)
2. Você edita o texto; o app acha os trechos que mudaram
3. Gera a frase nova com a sua voz clonada (Voicebox, local)
4. Lip-sync com MuseTalk no Google Colab (GPU grátis)
5. Monta o vídeo final
"""
from __future__ import annotations

import copy
import functools
import json
import math
import os
import random
import re
import subprocess
import shutil
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path

from core import paths  # noqa: F401  (antes de tudo: resolve pastas com acento)

import gradio as gr
import numpy as np

from core import assemble, captions, glitch, media, music, power, recreate, separate, speakers, stock, styles, swap, ugc
from core.edits import Edit, find_edits, pick_reference
from core.transcribe import Word, detect_language, dicts_to_words, transcribe, unload_models, words_to_dicts
from core.translate import (LANG_NAMES, LANGS, ai_prompt, ensure_voicebox, make_edits, parse_ai, reopen_voicebox,
                            review_flags, split_sentences, temp_has_accent, translate)
from core.reviewer import ReviewerError, translate_and_review
from core.voicebox import DEFAULT_URL, ENGINES, Voicebox, VoiceboxError
from core.voices import CATALOG, HZ, TimbreError, apply_timbre, catalog, median_pitch, native_voice, other_gender, sample, voice_name

APP_DIR = Path(__file__).resolve().parent


class _Tee:
    """Copia tudo da janela preta para rygen.log, para dar para descobrir erros depois."""
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        for f in (self.stream, self.file):
            try:
                f.write(text)
                f.flush()
            except (OSError, ValueError, UnicodeError):
                pass
        return len(text)

    def flush(self):
        pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_log():
    log = APP_DIR / "rygen.log"
    try:
        if log.exists() and log.stat().st_size > 2_000_000:
            log.replace(APP_DIR / "rygen_antigo.log")
        f = open(log, "a", encoding="utf-8", errors="replace")
    except OSError:
        return
    f.write(f"\n===== Rygen aberto em {time.strftime('%d/%m/%Y %H:%M:%S')} =====\n")
    sys.stdout, sys.stderr = _Tee(sys.stdout, f), _Tee(sys.stderr, f)


PROJECTS = APP_DIR / "projetos"
PROJECTS.mkdir(exist_ok=True)
COLAB_NOTEBOOK = APP_DIR / "colab" / "Rygen_MuseTalk.ipynb"

MODES = ["lipsync", "só áudio", "cortar"]
MODE_HELP = (
    "**lipsync** = redesenha a boca (precisa do Colab) · "
    "**só áudio** = troca só a voz, sem mexer na boca (bom quando o rosto não aparece) · "
    "**cortar** = remove o trecho"
)
TABLE_HEADERS = ["#", "início (s)", "fim (s)", "antes", "depois (texto que será falado)", "modo"]


# ------------------------------------------------------------------ projeto

def load(pdir: str) -> dict:
    return json.loads((Path(pdir) / "project.json").read_text(encoding="utf-8"))


def save(pdir: str, proj: dict) -> None:
    (Path(pdir) / "project.json").write_text(json.dumps(proj, ensure_ascii=False, indent=2), encoding="utf-8")


def need(pdir: str | None) -> dict:
    if not pdir or not (Path(pdir) / "project.json").exists():
        raise gr.Error("Primeiro carregue um vídeo e transcreva (aba 1).")
    return load(pdir)


def fmt_t(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:05.2f}"


# ------------------------------------------------------------------ 1. transcrever

_BUSY = threading.Lock()
BUSY_MSG = ("Já tem um vídeo sendo feito. Espere terminar: clicar de novo só deixaria tudo mais lento. "
            "Para deixar outro vídeo esperando a vez, use **📋 Fila** na aba Traduzir vídeo.")


def _echo(progress):
    """Mostra o andamento também na janela preta."""
    last = [None]

    def show(value, desc=None, **kw):
        if desc and desc != last[0]:
            last[0] = desc
            print(time.strftime("%H:%M:%S"), desc, flush=True)
        return progress(value, desc=desc, **kw)
    return show


def one_at_a_time(fn):
    """Impede que dois trabalhos pesados rodem juntos."""
    @functools.wraps(fn)
    def inner(*args, **kw):
        if not _BUSY.acquire(blocking=False):
            raise gr.Error(BUSY_MSG)
        try:
            args = [_echo(a) if isinstance(a, gr.Progress) else a for a in args]
            return fn(*args, **kw)
        finally:
            _BUSY.release()
    return inner


AUTO = "Detectar sozinho"
MAX_SPEEDUP = 1.15  # quanto a fala traduzida pode acelerar para caber no tempo da frase original


def step_transcribe(video_file, whisper_size, video_lang=AUTO, progress=gr.Progress(), avoid=None):
    if not video_file:
        raise gr.Error("Escolha o vídeo.")
    src = Path(video_file if isinstance(video_file, str) else video_file.name)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    pdir = PROJECTS / f"{src.stem[:40]}_{stamp}"
    pdir.mkdir(parents=True)
    video = pdir / f"original{src.suffix.lower()}"
    progress(0.02, desc="Copiando vídeo…")
    shutil.copy2(src, video)
    info = media.probe(video)
    if not info.has_audio:
        raise gr.Error("Esse vídeo não tem áudio.")
    progress(0.05, desc="Extraindo áudio…")
    media.extract_audio(video, pdir / "audio_original.wav")          # estéreo 48 kHz, para a montagem
    media.to_wav(video, pdir / "audio_16k.wav", sr=16000, channels=1)  # para o Whisper
    progress(0.1, desc=f"Carregando Whisper ({whisper_size})… na 1ª vez ele baixa o modelo")
    memo = captions.CACHE / f"{captions.file_key(video)}_fala.json"       # o mesmo vídeo não é ouvido duas vezes
    try:
        known = json.loads(memo.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    lang = LANGS.get(video_lang) or known.get("lang") or detect_language(str(pdir / "audio_16k.wav"), whisper_size)
    if avoid and lang == avoid:
        gr.Warning(f"Esse vídeo já é falado em {LANG_NAMES[lang]}. Vou manter o texto e só refazer a fala com pronúncia nativa. "
                   "Se escolheu o idioma errado, recarregue a página e troque em “Traduzir para”.", duration=30)
    said = f"{whisper_size}-{lang}"
    words = dicts_to_words(known[said]) if said in known else transcribe(str(pdir / "audio_16k.wav"), whisper_size, lang, progress=progress)
    if not words:
        raise gr.Error("Não encontrei fala nesse vídeo.")
    if said not in known:
        memo.parent.mkdir(parents=True, exist_ok=True)
        auto = {} if LANGS.get(video_lang) else {"lang": lang}
        memo.write_text(json.dumps({**known, **auto, said: words_to_dicts(words)}, ensure_ascii=False), encoding="utf-8")
    text = " ".join(w.text for w in words)
    proj = {
        "video": video.name,
        "info": info.__dict__,
        "lang": lang,
        "words": words_to_dicts(words),
        "original_text": text,
        "edits": [],
        "reference": None,
    }
    save(str(pdir), proj)
    msg = (f"✅ Transcrito: {len(words)} palavras · {fmt_t(info.duration)} · "
           f"{info.width}x{info.height} @ {info.fps:g} fps · idioma: {LANG_NAMES.get(lang, lang)}. Agora vá para a aba **2 · Corrigir texto**.")
    return str(pdir), text, text, msg


# ------------------------------------------------------------------ 2. corrigir

def edits_to_rows(edits: list[dict]) -> list[list]:
    return [[e["id"], e["t_start"], e["t_end"], e["old_text"], e["new_text"], e["mode"]] for e in edits]


def step_find_edits(pdir, edited_text, pause):
    proj = need(pdir)
    words = dicts_to_words(proj["words"])
    found = find_edits(words, edited_text, pause=float(pause), duration=proj["info"]["duration"])
    if not found:
        return [], "Nenhuma mudança encontrada — edite o texto acima e clique de novo.", 0, 0, "", None
    edits = []
    for e in found:
        mode = "cortar" if e.is_delete else "lipsync"
        lead = max(words[e.w_start].start - e.t_start, 0.03)
        tail = max(e.t_end - words[e.w_end - 1].end, 0.03)
        edits.append({**e.__dict__, "mode": mode, "lead": round(lead, 3), "tail": round(tail, 3),
                      "tts": None, "seg": None, "new_duration": None, "seed": None})
    ref = pick_reference(words, found)
    proj["edits"] = edits
    proj["edited_text"] = edited_text
    proj["reference"] = {"t0": round(ref[0], 2), "t1": round(ref[1], 2), "text": ref[2]}
    save(pdir, proj)
    ref_wav = _cut_reference(pdir, proj)
    resumo = "\n".join(f"- **#{e['id']}** ({fmt_t(e['t_start'])}): " + " · ".join(e["changes"]) for e in edits)
    return (edits_to_rows(edits), f"Encontrei {len(edits)} trecho(s) para regravar:\n{resumo}",
            proj["reference"]["t0"], proj["reference"]["t1"], proj["reference"]["text"], str(ref_wav))


def _cut_reference(pdir, proj, who: int = 1) -> Path:
    r = _slot(proj, who)["reference"]
    out = Path(pdir) / ("referencia_voz.wav" if who == 1 else f"referencia_voz_{who}.wav")
    stems = _stems_ready(pdir, proj)
    x, sr = media.read_audio(stems[0] if stems else Path(pdir) / "audio_original.wav", keep=True)     # sem a música, a voz fica mais fiel
    gap = np.zeros((int(0.15 * sr), x.shape[1]), np.float32)
    parts = [y for a, b in r.get("parts") or [[r["t0"], r["t1"]]] for y in (x[int(a * sr):int(b * sr)], gap)]
    return assemble.save_wav(out, np.concatenate(parts[:-1]), sr)


def _stem_folder(pdir, proj) -> Path:
    if not proj.get("som"):
        proj["som"] = f"{captions.file_key(Path(pdir) / proj['video'])}_som"
    return captions.CACHE / proj["som"]


def _stems_ready(pdir, proj):
    """(voz, fundo) já separados, ou None."""
    if not _is_dub(proj):
        return None
    d = _stem_folder(pdir, proj)
    return (d / "voz.flac", d / "fundo.flac") if (d / "voz.flac").exists() and (d / "fundo.flac").exists() else None


def _is_dub(proj) -> bool:
    return bool(proj.get("target_lang")) and not proj.get("recreate")


def _slot(proj, who: int) -> dict:
    """Onde fica a voz de cada pessoa do vídeo. A pessoa 1 usa as escolhas principais da tela."""
    return proj if who == 1 else (proj.get("cast") or {}).get(str(who)) or proj


def _view(proj, who: int) -> dict:
    """O projeto visto pela pessoa que fala: mesma coisa, com a voz e a referência dela."""
    s = _slot(proj, who)
    return proj if s is proj else {"native_voice": None, "timbre": False, **{**proj, "voice_ref": None, "profile_id": None, "profile_key": None}, **s, "who": who}


def _who(proj, e) -> int:
    w = e.get("who", 1)
    return w if w == 1 or str(w) in (proj.get("cast") or {}) else 1


def step_update_reference(pdir, t0, t1):
    proj = need(pdir)
    t0, t1 = float(t0), float(t1)
    if t1 - t0 < 3:
        raise gr.Error("Use pelo menos 3 segundos de voz (o ideal é 6 a 15 s).")
    words = dicts_to_words(proj["words"])
    text = " ".join(w.text for w in words if w.start >= t0 - 0.05 and w.end <= t1 + 0.05)
    proj["reference"] = {"t0": t0, "t1": t1, "text": text}
    save(pdir, proj)
    return text, str(_cut_reference(pdir, proj))


def _apply_table(pdir, table) -> dict:
    proj = need(pdir)
    rows = table.values.tolist() if hasattr(table, "values") else (table or [])
    by_id = {e["id"]: e for e in proj["edits"]}
    for r in rows:
        if not r or r[0] in (None, ""):
            continue
        e = by_id.get(int(r[0]))
        if not e:
            continue
        new_text = str(r[4] or "").strip()
        mode = str(r[5] or "lipsync").strip().lower()
        mode = {"so audio": "só áudio", "audio": "só áudio", "lip-sync": "lipsync"}.get(mode, mode)
        if mode not in MODES:
            raise gr.Error(f"Modo inválido no trecho #{e['id']}: use {', '.join(MODES)}.")
        if not new_text and mode != "cortar":
            mode = "cortar"
        if new_text != e["new_text"]:
            e["tts"] = e["seg"] = e["new_duration"] = None
        e["new_text"], e["mode"] = new_text, mode
    save(pdir, proj)
    return proj


# ------------------------------------------------------------------ 3. gerar voz

def _ref_wav(pdir, proj) -> Path:
    """Áudio que serve de modelo de voz: o enviado pela pessoa ou o trecho do próprio vídeo."""
    if proj.get("who", 1) != 1:
        return Path(pdir) / f"referencia_voz_{proj['who']}.wav"
    return Path(pdir) / ("voz_enviada.wav" if proj.get("voice_ref") else "referencia_voz.wav")


def _vb_args(engine_label):
    return ENGINES.get(engine_label, ("qwen", "1.7B"))


def _speak(pdir, proj, e, vb, profile_id, engine_label, seed) -> Path:
    engine, size = _vb_args(engine_label)
    if proj.get("native_voice"):
        engine, size = "kokoro", None
    edir = Path(pdir) / "trechos"
    edir.mkdir(exist_ok=True)
    tts = edir / f"edit_{e['id']:02d}_tts.wav"
    vb.generate(profile_id, e["new_text"], tts, engine=engine, model_size=size, seed=seed,
                language=proj.get("target_lang") or proj.get("lang", "pt"))
    return tts


def _finish_edit(pdir, proj, e, tts, room, seed, gain_db):
    if proj.get("target_lang"):
        _fit_to_slot(tts, e)
    stems = _stems_ready(pdir, proj)            # com a voz separada, o ambiente vem do fundo do vídeo e o volume é medido só na voz
    orig, sr = media.read_audio(stems[0] if stems else Path(pdir) / "audio_original.wav", keep=True)
    seg = assemble.build_new_segment(tts, orig, sr, e["t_start"], e["t_end"], e["lead"], e["tail"],
                                     add_room_tone=room and not stems, gain_db_extra=float(gain_db))
    seg_path = Path(pdir) / "trechos" / f"edit_{e['id']:02d}.wav"
    assemble.save_wav(seg_path, seg, sr)
    e.update(tts=str(tts), seg=str(seg_path), new_duration=round(len(seg) / sr, 3), seed=seed)


def _render_edit(pdir, proj, e, vb, profile_id, engine_label, room, seed, gain_db):
    tts = _speak(pdir, proj, e, vb, profile_id, engine_label, seed)
    if proj.get("timbre"):
        try:
            apply_timbre([tts], _ref_wav(pdir, proj))
        except TimbreError as err:
            raise gr.Error(f"Não consegui aplicar o timbre: {err}")
    _finish_edit(pdir, proj, e, tts, room, seed, gain_db)


def _fit_to_slot(tts, e):
    x, sr = media.read_audio(tts)
    slot = e["t_end"] - e["t_start"] - e["lead"] - e["tail"]
    factor = min(len(assemble.trim_silence(x, sr)) / sr / max(slot, 0.2), MAX_SPEEDUP)
    if factor > 1.02:
        assemble.speed_up(tts, factor)


def _ensure_profile(pdir, proj, vb, engine_label) -> str:
    if proj.get("native_voice"):
        return vb.preset_profile(proj["native_voice"], proj["target_lang"])["id"]
    engine, _ = _vb_args(engine_label)
    ref = proj.get("voice_ref")
    key = f"{ref['sign'] if ref else proj['reference']['t0']}-{'' if ref else proj['reference']['t1']}-{engine}"
    who = proj.get("who", 1)
    name = f"Rygen · {Path(pdir).name}"[:88] + (f" · pessoa {who}" if who != 1 else "")
    if proj.get("profile_key") == key and proj.get("profile_id"):
        found = vb.find_profile(name)       # pode ter sido apagado no Voicebox
        if found and found["id"] == proj["profile_id"]:
            return proj["profile_id"]
    prof = vb.create_profile(name, _ref_wav(pdir, proj), (ref or proj["reference"])["text"], engine=engine,
                             language=ref["lang"] if ref else proj.get("lang", "pt"))
    proj["profile_id"], proj["profile_key"] = prof["id"], key
    if who == 1:                 # nas outras pessoas `proj` é só uma visão: quem chamou guarda
        save(pdir, proj)
    return prof["id"]


def _keep(e) -> None:
    """Marca que a pessoa escolheu este áudio: ele só muda se o texto mudar."""
    e["made"], e["locked"] = {"text": e["new_text"]}, True


def step_check_voicebox(url):
    try:
        h = Voicebox(url).health()
        return f"✅ Voicebox conectado ({h.get('status', 'ok')})."
    except VoiceboxError as e:
        return f"❌ {e}"


def step_generate_all(pdir, table, url, engine_label, room, gain_db, progress=gr.Progress()):
    proj = _apply_table(pdir, table)
    todo = [e for e in proj["edits"] if e["mode"] != "cortar"]
    if not todo:
        return _choices(proj), "Nada para gerar (todos os trechos estão como 'cortar')."
    vb = Voicebox(url)
    try:
        progress(0.02, desc="Criando perfil com a sua voz no Voicebox…")
        pid = _ensure_profile(pdir, proj, vb, engine_label)
        for k, e in enumerate(todo, 1):
            if e.get("seg") and Path(e["seg"]).exists():
                continue
            progress(k / (len(todo) + 1), desc=f"Gerando trecho #{e['id']}: “{e['new_text'][:50]}”")
            _render_edit(pdir, proj, e, vb, pid, engine_label, room, random.randint(0, 2**31 - 1), gain_db)
            save(pdir, proj)
    except VoiceboxError as err:
        raise gr.Error(str(err))
    return _choices(proj), f"✅ {len(todo)} trecho(s) prontos. Ouça cada um abaixo; se algum ficar estranho, clique em **Gerar de novo**."


def _choices(proj):
    opts = [f"#{e['id']} — {e['new_text'][:60]}" for e in proj["edits"] if e["mode"] != "cortar"]
    return gr.update(choices=opts, value=opts[0] if opts else None)


def _edit_from_choice(proj, choice):
    if not choice:
        raise gr.Error("Escolha um trecho.")
    eid = int(choice.split("—")[0].strip().lstrip("#"))
    return next(e for e in proj["edits"] if e["id"] == eid)


def step_preview_edit(pdir, choice):
    if not pdir or not choice:
        return None, None, ""
    proj = load(pdir)
    e = _edit_from_choice(proj, choice)
    before = Path(pdir) / "trechos" / f"edit_{e['id']:02d}_antes.wav"
    before.parent.mkdir(exist_ok=True)
    media.cut_audio(Path(pdir) / "audio_original.wav", e["t_start"], e["t_end"], before)
    info = f"Antes: “{e['old_text']}”  \nDepois: “{e['new_text']}”"
    return str(before), e.get("seg"), info


def step_regen_one(pdir, choice, url, engine_label, room, gain_db):
    proj = need(pdir)
    e = _edit_from_choice(proj, choice)
    vb = Voicebox(url)
    try:
        pid = _ensure_profile(pdir, proj, vb, engine_label)
        _render_edit(pdir, proj, e, vb, pid, engine_label, room, random.randint(0, 2**31 - 1), gain_db)
    except VoiceboxError as err:
        raise gr.Error(str(err))
    _keep(e)
    save(pdir, proj)
    return e["seg"], f"🔁 Trecho #{e['id']} gerado de novo (seed {e['seed']})."


def step_upload_custom(pdir, choice, audio_file, room, gain_db):
    """Permite usar um áudio gravado por você (ou gerado em outro app) no lugar do Voicebox."""
    proj = need(pdir)
    e = _edit_from_choice(proj, choice)
    if not audio_file:
        raise gr.Error("Envie um arquivo de áudio.")
    edir = Path(pdir) / "trechos"
    edir.mkdir(exist_ok=True)
    tts = edir / f"edit_{e['id']:02d}_tts.wav"
    media.to_wav(audio_file, tts, sr=48000, channels=1)
    orig, sr = media.read_audio(Path(pdir) / "audio_original.wav")
    seg = assemble.build_new_segment(tts, orig, sr, e["t_start"], e["t_end"], e["lead"], e["tail"],
                                     add_room_tone=room, gain_db_extra=float(gain_db))
    seg_path = edir / f"edit_{e['id']:02d}.wav"
    assemble.save_wav(seg_path, seg, sr)
    e.update(tts=str(tts), seg=str(seg_path), new_duration=round(len(seg) / sr, 3), seed=None)
    _keep(e)
    save(pdir, proj)
    return str(seg_path), f"✅ Áudio próprio aplicado no trecho #{e['id']}."


# ------------------------------------------------------------------ 4. Colab

def _check_ready(proj):
    missing = [e["id"] for e in proj["edits"] if e["mode"] != "cortar" and not (e.get("seg") and Path(e["seg"]).exists())]
    if missing:
        raise gr.Error(f"Gere a voz dos trechos {missing} primeiro (aba 3).")


def step_make_package(pdir, table, progress=gr.Progress()):
    proj = _apply_table(pdir, table)
    _check_ready(proj)
    lips = [e for e in proj["edits"] if e["mode"] == "lipsync"]
    if not lips:
        return None, "Nenhum trecho está em modo **lipsync** — pode pular direto para a aba 5."
    info = proj["info"]
    jdir = Path(pdir) / "colab_jobs"
    shutil.rmtree(jdir, ignore_errors=True)
    jdir.mkdir()
    jobs = []
    for k, e in enumerate(lips, 1):
        progress(k / (len(lips) + 1), desc=f"Preparando trecho #{e['id']}…")
        vname, aname = f"job_{e['id']:02d}.mp4", f"job_{e['id']:02d}.wav"
        assemble.retime_segment(Path(pdir) / proj["video"], e["t_start"], e["t_end"], e["new_duration"],
                                info["fps"], jdir / vname)
        media.to_wav(e["seg"], jdir / aname, sr=16000, channels=1)
        jobs.append({"id": e["id"], "video": vname, "audio": aname, "duration": e["new_duration"],
                     "text": e["new_text"]})
    out = Path(pdir) / f"pacote_colab_{Path(pdir).name}.zip"
    assemble.make_colab_package(jdir, jobs, info["fps"], out)
    proj["package"] = str(out)
    save(pdir, proj)
    msg = (f"✅ Pacote com {len(jobs)} trecho(s) pronto. Baixe o arquivo acima e siga os passos ao lado. "
           "Quando o Colab devolver o arquivo **resultado_lipsync.zip**, envie ele aqui embaixo.")
    return str(out), msg


def step_load_results(pdir, results_zip):
    proj = need(pdir)
    if not results_zip:
        raise gr.Error("Envie o resultado_lipsync.zip que o Colab gerou.")
    clips = assemble.read_colab_results(results_zip, Path(pdir) / "lipsync")
    lips = [e["id"] for e in proj["edits"] if e["mode"] == "lipsync"]
    got = sorted(set(lips) & set(clips))
    miss = sorted(set(lips) - set(clips))
    proj["clips"] = {str(k): str(v) for k, v in clips.items()}
    save(pdir, proj)
    first = str(clips[got[0]]) if got else None
    msg = f"✅ Recebi lip-sync dos trechos {got}."
    if miss:
        msg += f" ⚠️ Faltam {miss} — esses vão sair em modo 'só áudio' se você montar agora."
    return first, msg


# ------------------------------------------------------------------ 5. montar

def _raw_sign(proj) -> list:
    """Muda quando a voz, os cortes ou a boca mudam: aí o vídeo base precisa ser montado de novo."""
    return [[[e["id"], e["mode"], e.get("seed"), e.get("new_duration"), e["new_text"]] for e in proj["edits"]],
            sorted((proj.get("clips") or {}).items(), key=str) and [list(x) for x in sorted((proj.get("clips") or {}).items())]]


def step_assemble(pdir, table, quick, progress=gr.Progress()):
    proj = _apply_table(pdir, table)
    _check_ready(proj)
    info = media.VideoInfo(**proj["info"])
    video = Path(pdir) / proj["video"]
    clips_saved = {int(k): Path(v) for k, v in (proj.get("clips") or {}).items() if Path(v).exists()}
    tmp = Path(pdir) / "montagem"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()

    orig, sr = media.read_audio(Path(pdir) / "audio_original.wav")
    new_audio, clips, notes = {}, {}, []
    edits = proj["edits"]
    for k, e in enumerate(edits, 1):
        if e["mode"] == "cortar":
            continue
        progress(0.05 + 0.4 * k / len(edits), desc=f"Preparando trecho #{e['id']}…")
        new_audio[e["id"]], _ = media.read_audio(e["seg"])
        if e["mode"] == "lipsync" and e["id"] in clips_saved and not quick:
            clips[e["id"]] = clips_saved[e["id"]]
        else:
            if e["mode"] == "lipsync":
                notes.append(e["id"])
            clips[e["id"]] = assemble.retime_segment(video, e["t_start"], e["t_end"], e["new_duration"],
                                                     info.fps, tmp / f"seg_{e['id']:02d}.mp4")
    pieces = assemble.plan_pieces(edits, info.duration)
    progress(0.5, desc="Montando áudio…")
    stems = _stems_ready(pdir, proj)
    audio = assemble.assemble_audio(np.zeros_like(orig) if stems else orig, sr, pieces, new_audio)     # entre as falas não sobra nada do áudio antigo
    if _is_dub(proj):
        assemble.save_wav(tmp / "so_voz.wav", audio, sr)
        audio = _mix_sound(pdir, proj, audio, sr, tmp)
    wav = assemble.save_wav(tmp / "audio_final.wav", audio, sr)
    progress(0.6, desc="Montando vídeo (pode levar alguns minutos)…")
    suffix = "previa" if quick else "final"
    out = Path(pdir) / f"{Path(pdir).name}_{suffix}.mp4"
    capt = proj.get("captions") if proj.get("target_lang") else None
    raw = tmp / "sem_legenda.mp4" if capt else out
    if proj.get("target_lang"):
        assemble.assemble_video_by_parts(video, info, pieces, clips, wav, raw, tmp, crf=26 if quick else 18, progress=progress, passing=bool(capt))
    else:
        assemble.assemble_video(video, info, pieces, clips, wav, out, crf=26 if quick else 18)
    proj["raw_sign"] = _raw_sign(proj) if capt and not quick else None
    proj["caption_note"] = _add_captions(pdir, proj, pieces, raw, out, tmp, quick, progress) if capt else ""
    save(pdir, proj)
    msg = f"✅ Vídeo {'de prévia' if quick else 'final'} salvo em:\n`{out}`"
    msg += proj["caption_note"]
    if notes and not quick:
        msg += f"\n\n⚠️ Os trechos {notes} estão em modo lipsync mas ainda não têm resultado do Colab, então saíram só com o áudio trocado."
    return str(out), str(out), msg


# ------------------------------------------------------------------ traduzir com 1 clique

V_TIMBRE = "Sotaque nativo + timbre da pessoa (recomendado)"
V_NATIVE = "Sotaque nativo, com outra voz (mais rápido)"
V_CLONE = "Clonar a voz (mais parecida, mas pode ter sotaque)"
CAPS = {"Cobrir as antigas e pôr as novas (recomendado)": "cobrir", "Só pôr as novas": "novas", "Sem legendas": None}
KINDS = {"Feminina": "f", "Masculina": "m"}
K_AUTO = "Descobrir sozinho"
PEOPLE = {"Descobrir sozinho": None, "Só 1": 1, "2 pessoas": 2, "3 pessoas": 3, "4 pessoas": 4}
SOUND_KEEP, SOUND_OFF = "Manter a música e o ambiente do vídeo (sem a voz antiga)", "Tirar tudo: só as vozes novas"
REVIEW_HEADERS = ["#", "quem fala", "original", "tradução (edite aqui)", "quer dizer, em português", "o que mudou / avisos"]


def _change(e) -> str:
    """O que a revisão mudou nesta frase, em português simples."""
    out = []
    if e.get("doubt"):
        out.append(f"⚠️ confira: {e['doubt']}")
    if e.get("why") and e.get("first_text") != e["new_text"]:
        out.append(f"🔁 mudou de “{e['first_text']}” para “{e['new_text']}” ({e['why']})")
    if "first_text" not in e:   # traduzida sem a IA revisora
        flag = review_flags(e["old_text"], e["new_text"], e["t_end"] - e["t_start"])
        if flag:
            out.append(flag)
    return " · ".join(out)


def _review_rows(edits):
    return [[e["id"], e.get("who", 1), e["old_text"], e["new_text"], e.get("meaning", ""), _change(e)] for e in edits]


def _report(edits) -> str:
    """Resumo das mudanças para a mensagem final."""
    changed = [e for e in edits if e.get("why") and e.get("first_text") != e["new_text"]]
    doubt = [e["id"] for e in edits if e.get("doubt")]
    out = ""
    if doubt:
        out += f"\n\n⚠️ **Confira as frases {doubt}**: a IA ainda ficou em dúvida se o sentido é o mesmo."
    if changed:
        out += f"\n\n**A revisão mudou {len(changed)} frase(s):**\n" + "\n".join(
            f"- **#{e['id']}** “{e['first_text']}” → “{e['new_text']}” ({e['why']})" for e in changed)
    return out


def _save_report(pdir, edits) -> None:
    lines = []
    for e in edits:
        lines += [f"#{e['id']}", f"Original:   {e['old_text']}", f"Tradução:   {e['new_text']}"]
        lines += [f"Quer dizer: {e['meaning']}"] if e.get("meaning") else []
        lines += [f"Mudança:    {_change(e)}"] if _change(e) else []
        lines.append("")
    (Path(pdir) / "relatorio_traducao.txt").write_text("\n".join(lines), encoding="utf-8")


def _separate(pdir, proj, progress):
    """Separa a voz do resto do som. Se não der, avisa e segue do jeito antigo."""
    if ready := _stems_ready(pdir, proj):
        return ready
    progress(0.1, desc="Separando a voz da música…")
    try:
        got = separate.split(Path(pdir) / "audio_original.wav", _stem_folder(pdir, proj), progress)
        proj.pop("sound_note", None)
        return got
    except Exception as err:             # sem internet na 1ª vez, sem memória…
        print("Separar a voz falhou:", repr(err), flush=True)
        proj["sound_note"] = (f"Não consegui separar a voz da música ({str(err)[:150]}). Podem sobrar restos do som original entre as falas.")
        return None


def _person(pdir, proj, words, who, k) -> dict:
    """Trecho limpo, tom e tipo de voz da pessoa k."""
    runs = []
    for w, n in zip(words, who):
        if n != k:
            runs.append([])
        elif runs and runs[-1]:
            runs[-1].append(w)
        else:
            runs.append([w])
    runs = sorted((r for r in runs if r), key=lambda r: r[0].start - r[-1].end)      # do trecho mais longo para o mais curto
    t0, t1, text = pick_reference(runs[0], [])
    ref = {"t0": round(t0, 2), "t1": round(t1, 2), "text": text}
    if t1 - t0 < 6 and len(runs) > 1:      # fala pouco de cada vez: junta alguns trechos
        parts, texts = [], []
        for r in runs:
            if sum(b - a for a, b in parts) >= 10:
                break
            parts.append([round(max(r[0].start - 0.03, 0), 2), round(r[-1].end + 0.05, 2)])
            texts.append(" ".join(w.text for w in r))
        ref.update(parts=parts, text=" ".join(texts))
    got = {"reference": ref, "secs": round(sum(w.end - w.start for w, n in zip(words, who) if n == k), 1)}
    slot = proj if k == 1 else proj.setdefault("cast", {}).setdefault(str(k), {})
    slot.update(got)
    hz = median_pitch(_cut_reference(pdir, proj, k))
    slot.update(hz=round(hz), kind="m" if 0 < hz < 160 else "f")
    return slot


@one_at_a_time
def step_translate_text(video_file, target_label, voice_kind, whisper_size, caps=None, people=None, progress=gr.Progress()):
    """1ª parte: transcreve e traduz, para a pessoa revisar antes da voz."""
    if not video_file:
        raise gr.Error("Escolha o vídeo.")
    if target_label not in LANGS:
        raise gr.Error("Escolha o idioma em “Traduzir para”.")
    target = LANGS[target_label]
    pdir, original, _, _ = step_transcribe(video_file, whisper_size, AUTO, progress, avoid=target)
    proj = load(pdir)
    same = proj["lang"] == target
    if proj["lang"] not in LANG_NAMES:
        raise gr.Error(f"O idioma do vídeo ({proj['lang']}) não é suportado.")
    proj["target_lang"] = target
    words, stems = dicts_to_words(proj["words"]), _separate(pdir, proj, progress)
    who = [1] * len(words)
    if stems:
        words = speakers.drop_ghosts(words, stems[0]) or words      # palavras que a transcrição inventa em cima da música
        proj["words"] = words_to_dicts(words)
        proj["original_text"] = original = " ".join(w.text for w in words)
        try:
            who = speakers.find(words, stems[0], Path(pdir) / "voz_16k.wav", PEOPLE.get(people), progress)
        except Exception as err:
            print("Reconhecer as vozes falhou:", repr(err), flush=True)
            proj["sound_note"] = f"Não consegui ver quantas pessoas falam ({str(err)[:150]}), então usei uma voz só."
            who = [1] * len(words)
    for k in sorted(set(who)):
        _person(pdir, proj, words, who, k)
    spans = split_sentences(words, who=who)
    if CAPS.get(caps) == "cobrir":       # lê as legendas antigas por trás, enquanto a IA traduz e a voz é feita
        captions.start_scan(Path(pdir) / proj["video"], media.VideoInfo(**proj["info"]))
    olds = [" ".join(w.text for w in words[a:b]) for a, b in spans]
    proj["edits"] = make_edits(words, spans, olds, proj["info"]["duration"])
    for e in proj["edits"]:
        e["who"] = who[e["w_start"]]
    if not proj["edits"]:
        raise gr.Error("Não encontrei frases para traduzir nesse vídeo.")
    note = ""
    try:
        translate_and_review(proj["edits"], proj["lang"], target, progress,
                             {"f": "woman", "m": "man"}.get(_kind(proj, voice_kind), ""), _cast_text(proj, voice_kind))
    except (ReviewerError, OSError) as err:   # sem a IA revisora, usa o tradutor simples
        note = f"\n\n⚠️ A IA revisora não funcionou ({err}). Usei o tradutor simples, que erra mais: revise com atenção."
        unload_models()
        if not same:
            progress(0.1, desc="Usando o tradutor simples… na 1ª vez ele baixa ~3 GB")
        try:
            texts = [e["old_text"] for e in proj["edits"]] if same else translate([e["old_text"] for e in proj["edits"]], target, progress)
        except RuntimeError as err2:
            raise gr.Error(f"As duas IAs de tradução falharam. IA principal: {err}. Tradutor reserva: {err2}", duration=None)
        for e, t in zip(proj["edits"], texts):
            for k in ("first_text", "why", "doubt", "meaning"):
                e.pop(k, None)
            e["new_text"] = t
    save(pdir, proj)
    _save_report(pdir, proj["edits"])
    rows = _review_rows(proj["edits"])
    if same:
        note = (f"\n\nℹ️ **Esse vídeo já é falado em {target_label}**, então não traduzi: só corrigi o texto. Para tirar o sotaque, "
                "use uma opção de voz com **sotaque nativo**. A opção **Clonar** copia o sotaque.") + note.replace(
                "Usei o tradutor simples, que erra mais: revise com atenção.", "O texto ficou como foi ouvido: revise com atenção.")
    msg = (f"✅ {len(rows)} frase(s) {'corrigidas' if same else 'traduzidas'}" + ("" if note and not same else " e revisadas pela IA") + ". Veja na tabela o que cada uma quer "
           "dizer. Se quiser mudar algo, edite a coluna da tradução. Depois clique em **2) Ouvir os áudios** ou direto em **3) Gerar vídeo**."
           + _people_text(proj) + (f"\n\n⚠️ {proj['sound_note']}" if proj.get("sound_note") else "") + note + _report(proj["edits"]))
    return pdir, original, rows, ai_prompt(proj["edits"], LANG_NAMES[proj["lang"]], target_label), "", msg


def _kind(proj, voice_kind) -> str | None:
    """"f" ou "m" da pessoa 1: o que foi escolhido na tela ou, se for para descobrir, pelo tom da voz."""
    return proj.get("kind") or "f" if voice_kind == K_AUTO else KINDS.get(voice_kind)


def _cast_text(proj, voice_kind) -> str:
    """Conta para a IA quem fala cada frase, para acertar masculino e feminino."""
    if not proj.get("cast"):
        return ""
    out = []
    for k in [1, *map(int, proj["cast"])]:
        sex = {"f": "woman", "m": "man"}[(_kind(proj, voice_kind) if k == 1 else _slot(proj, k)["kind"]) or "f"]
        out.append(f"person {k} ({sex}): lines " + ", ".join(str(e["id"]) for e in proj["edits"] if e["who"] == k))
    return " More than one person speaks. " + "; ".join(out) + ". Use the matching grammatical gender for each speaker."


def _people_text(proj) -> str:
    n = 1 + len(proj.get("cast") or {})
    return f"\n\n👥 **{n} pessoas falam neste vídeo**, e cada uma ganha a sua voz. Confira em **👥 Vozes de cada pessoa**." if n > 1 else ""


def clear_result():
    return None, None, "⏳ Trabalhando… acompanhe a barra. Não clique de novo nem feche a janela preta."


def step_check_choices(video_file, target_label, voice_mode, voice_kind, allowed, url, progress=gr.Progress()):
    """No modo 1 clique, avisa o que falta antes do trabalho demorado."""
    if _BUSY.locked():
        raise gr.Error(BUSY_MSG)
    if not video_file:
        raise gr.Error("Escolha o vídeo.")
    if target_label not in LANGS:
        raise gr.Error("Escolha o idioma em “Traduzir para”.")
    if voice_mode != V_CLONE and voice_kind not in (*KINDS, K_AUTO):
        raise gr.Error("Escolha se a voz é feminina ou masculina.")
    if not allowed:
        raise gr.Error("Marque que a voz e a imagem são suas ou que a pessoa autorizou.")
    try:
        ensure_voicebox(url, progress=progress)
    except VoiceboxError as err:
        raise gr.Error(str(err))


def step_use_ai(pdir, pasted):
    proj = need(pdir)
    got = parse_ai(pasted)
    ids = {e["id"] for e in proj["edits"]}
    if not ids & set(got):
        raise gr.Error("Não reconheci as frases. Cole a resposta com os números na frente (1. 2. 3.…).")
    for e in proj["edits"]:
        if got.get(e["id"]):
            e.update(new_text=got[e["id"]], first_text=got[e["id"]], why="", doubt="", meaning="")
    save(pdir, proj)
    miss = sorted(ids - set(got))
    msg = f"✅ Usei {len(ids & set(got))} frase(s) da IA."
    if miss:
        msg += f" ⚠️ Faltaram {miss}; nelas ficou a tradução anterior."
    return _review_rows(proj["edits"]), msg


AUTO_VOICE = "auto"


def _use_voice_file(pdir, proj, voice_file, progress) -> None:
    """Prepara o áudio enviado como modelo de voz (acha um trecho limpo e o que é falado nele)."""
    if not voice_file:
        proj["voice_ref"] = None
        return
    src = Path(voice_file)
    sign = f"{src.stat().st_size}-{int(media.probe(src).duration * 100)}"
    if (proj.get("voice_ref") or {}).get("sign") == sign and (Path(pdir) / "voz_enviada.wav").exists():
        return
    progress(0.02, desc="Ouvindo o áudio enviado…")
    full, a16 = Path(pdir) / "voz_enviada_inteira.wav", Path(pdir) / "voz_enviada_16k.wav"
    try:
        media.to_wav(src, full, sr=48000, channels=1)
        media.run(["-i", str(src), "-vn", "-t", "120", "-ar", "16000", "-ac", "1", str(a16)])
        lang = detect_language(str(a16), "small")
        words = transcribe(str(a16), "small", lang)
    except RuntimeError as err:
        raise gr.Error("Não consegui ler o áudio enviado. Tente em mp3 ou wav.") from err
    finally:
        unload_models()
    if not words or words[-1].end - words[0].start < 3:
        raise gr.Error("O áudio enviado tem pouca fala. Mande de 6 a 30 segundos de uma pessoa só, sem música.")
    t0, t1, text = pick_reference(words, [])
    media.cut_audio(full, t0, t1, Path(pdir) / "voz_enviada.wav")
    proj["voice_ref"] = {"sign": sign, "text": text, "lang": lang if lang in LANG_NAMES else "en"}


def _take_review(pdir, review, voice_mode, voice_kind, allowed) -> dict:
    """Lê a tabela e confere o que é preciso para gerar a voz."""
    proj = need(pdir)
    if not proj.get("target_lang"):
        raise gr.Error("Primeiro clique em 1) Traduzir texto.")
    if voice_mode != V_CLONE and voice_kind not in (*KINDS, K_AUTO):
        raise gr.Error("Escolha se a voz é feminina ou masculina.")
    if not allowed:
        raise gr.Error("Marque que as vozes e a imagem são suas ou que as pessoas autorizaram.")
    rows = review.values.tolist() if hasattr(review, "values") else (review or [])
    new = {int(r[0]): str(r[3] or "").strip() for r in rows if r and r[0] not in (None, "")}
    for r in rows:                       # a pessoa pode corrigir quem fala direto na tabela
        e = next((e for e in proj["edits"] if r and r[0] not in (None, "") and e["id"] == int(r[0])), None)
        try:
            w = int(float(r[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if e and w != e.get("who", 1):
            if w != 1 and str(w) not in (proj.get("cast") or {}):
                raise gr.Error(f"Na frase {e['id']}, a coluna “quem fala” tem {w}, mas esse vídeo não tem a pessoa {w}. Para separar em mais "
                               "pessoas, escolha a quantidade em “Quantas pessoas falam” e traduza o texto de novo.")
            e["who"] = w
    for e in proj["edits"]:
        mine = new.get(e["id"], e["new_text"])
        if mine != e["new_text"]:   # a pessoa editou: os comentários antigos não valem mais
            e.update(new_text=mine, first_text=mine, why="", doubt="", meaning="")
        e["mode"] = "lipsync" if e["new_text"] else "cortar"
    if all(e["mode"] == "cortar" for e in proj["edits"]):
        raise gr.Error("Todas as frases estão vazias.")
    return proj


def _voice_key(proj, e) -> dict:
    who = _who(proj, e)
    proj = _view(proj, who)
    ref = proj.get("voice_ref")
    uses_ref = proj["timbre"] or not proj["native_voice"]
    return {"text": e["new_text"], "native": proj["native_voice"], "timbre": proj["timbre"],
            "ref": ref["sign"] if ref and uses_ref else None, **({"who": who} if who != 1 else {})}


def _fresh(proj, e) -> bool:
    """O áudio que já existe ainda vale para o texto e a voz atuais?"""
    made = e.get("made")
    if not made or not e.get("seg") or not Path(e["seg"]).exists() or made.get("text") != e["new_text"]:
        return False
    return bool(e.get("locked")) or made == _voice_key(proj, e)


def _add_version(pdir, proj, e, label: str) -> None:
    """Guarda uma cópia do áudio atual, para a pessoa poder voltar a ele."""
    vs = [v for v in e.get("versions", []) if v["text"] == e["new_text"] and Path(v["file"]).exists()]
    n = max([v["n"] for v in e.get("versions", [])], default=0) + 1
    f = Path(pdir) / "trechos" / f"edit_{e['id']:02d}_v{n}.wav"
    shutil.copy2(e["seg"], f)
    e["versions"] = [*vs, {"n": n, "label": f"Versão {n} · {label}", "file": str(f), "text": e["new_text"],
                           "new_duration": e["new_duration"], "seed": e.get("seed"), "made": e.get("made")}]
    e["seg"], e["version"] = str(f), n


def _used_voice(proj) -> str:
    """O nome da voz que entrou de verdade nas frases (pode ser o plano B)."""
    b = [e for e in proj["edits"] if e.get("plan_b") and not e.get("locked")]
    return _voice_label({**proj, "native_voice": None, "timbre": False} if b and not any(
        "clonada" not in v["label"] for e in b for v in e["versions"] if v["n"] == e["version"]) else proj)


def _voice_label(proj) -> str:
    if proj.get("cast") and "who" not in proj:
        return " · ".join(f"pessoa {k}: {_voice_label(_view({**proj, 'who': 1} if k == 1 else proj, k))}" for k in [1, *map(int, proj["cast"])])
    who = "voz enviada" if proj.get("voice_ref") else "voz da pessoa"
    if not proj["native_voice"]:
        return f"{who} clonada"
    return voice_name(proj["native_voice"], proj.get("target_lang")) + (f" + timbre da {who}" if proj["timbre"] else "")


def _speak_edits(pdir, proj, todo, url, engine_label, progress) -> list[str]:
    """Gera a voz das frases pedidas com a voz que está em `proj`. Devolve avisos."""
    notes = []
    if not todo:
        return notes
    wanted = copy.deepcopy(proj)
    try:
        vb = ensure_voicebox(url, progress=progress)
        progress(0.05, desc="Preparando a voz…")

        def speak_all(vb):
            out, pids = [], {}
            for k, e in enumerate(todo, 1):
                who = _who(proj, e)
                v = _view(proj, who)
                if who not in pids:
                    pids[who] = _ensure_profile(pdir, v, vb, engine_label)
                    _slot(proj, who).update({x: v[x] for x in ("profile_id", "profile_key") if v.get(x)})
                pid = pids[who]
                progress(0.05 + 0.35 * k / len(todo), desc=f"Gerando voz: frase {k} de {len(todo)}")
                seed = random.randint(0, 2**31 - 1)
                out.append((e, _speak(pdir, v, e, vb, pid, engine_label, seed), seed))
            return out

        try:
            made = speak_all(vb)
        except VoiceboxError as err:
            if not (any(_view(proj, _who(proj, e))["native_voice"] for e in todo) and "espeak" in str(err).lower()):
                raise
            print("Pronúncia nativa falhou:", err, flush=True)
            made = None
            if temp_has_accent():   # nome de usuário com acento: reabre o Voicebox em outra pasta e tenta de novo
                try:
                    vb = reopen_voicebox(url, progress)
                    made = speak_all(vb)
                except VoiceboxError as err2:
                    print("Reabrir não resolveu:", err2, flush=True)
            if made is None:        # último recurso: entrega com a voz clonada
                for s in (proj, *(proj.get("cast") or {}).values()):
                    s["native_voice"], s["timbre"] = None, False
                notes.append("A pronúncia nativa do Voicebox não funcionou neste PC, então a voz foi clonada e pode ter "
                             "sotaque. Para corrigir, feche o Voicebox por completo, abra só o Rygen e gere de novo: "
                             "ele abre o Voicebox do jeito certo.")
                vb = ensure_voicebox(url, progress=progress)
                made = speak_all(vb)
    except VoiceboxError as err:
        raise gr.Error(str(err))
    try:
        for who in sorted({_who(proj, e) for e in todo}):
            v = _view(proj, who)
            if v["timbre"]:
                apply_timbre([t for e, t, _ in made if _who(proj, e) == who], _ref_wav(pdir, v), progress)
    except TimbreError as err:
            for s in (proj, *(proj.get("cast") or {}).values()):
                s["timbre"] = False
            notes.append(f"Não consegui aplicar o timbre, então ficou a voz nativa pura. Motivo: {err}")
    for e, tts, seed in made:
        _finish_edit(pdir, proj, e, tts, True, seed, 0)
        # anota a voz pedida: se ela falhou e entrou outra no lugar, o "Gerar vídeo" não refaz o que já foi ouvido
        e["made"], e["locked"] = _voice_key(wanted, e), False
        e["plan_b"] = _voice_key(wanted, e) != _voice_key(proj, e)
        _add_version(pdir, proj, e, _voice_label({"who": 1, **_view(proj, _who(proj, e))}))
    return notes


def _cast_voices(proj, target, voice_mode) -> None:
    """Escolhe uma voz diferente para cada uma das outras pessoas do vídeo."""
    used = {proj["native_voice"]}
    for c in (proj.get("cast") or {}).values():
        c["native_voice"], c["timbre"] = None, False
        if voice_mode == V_CLONE:
            continue
        both = [*catalog(target, "f"), *catalog(target, "m")]
        if c.get("pick") in both:
            v, borrowed = c["pick"], False
        else:
            mine = catalog(target, c["kind"])
            free = [v for v in mine if v not in used] or mine
            v = min(free[:6], key=lambda v: abs(HZ.get(v, 170) - (c.get("hz") or 170))) if free else other_gender(target, c["kind"])
            borrowed = not free and v is not None
        c["native_voice"], c["timbre"] = v, v is not None and (voice_mode == V_TIMBRE or borrowed)
        used.add(v)


def _make_audios(pdir, review, voice_mode, voice_kind, voice_pick, voice_file, allowed, url, engine_label,
                 progress, retry=False) -> tuple[dict, list[str]]:
    """Deixa todas as frases com áudio, refazendo só o que mudou. `retry` tenta de novo as que saíram com outra voz."""
    proj = _take_review(pdir, review, voice_mode, voice_kind, allowed)
    _use_voice_file(pdir, proj, None if voice_mode == V_NATIVE else voice_file, progress)
    target, notes = proj["target_lang"], []
    voice = None
    if voice_mode != V_CLONE:
        kind = _kind(proj, voice_kind)
        voice_kind = {v: k for k, v in KINDS.items()}[kind]
        voice = voice_pick if voice_pick in catalog(target, kind) else native_voice(target, _ref_wav(pdir, proj), kind)
        borrowed = other_gender(target, kind) if voice is None else None
        if borrowed:
            voice, voice_mode = borrowed, V_TIMBRE
            notes.append(f"Não há voz nativa {voice_kind.lower()} em {LANG_NAMES[target]}. Usei a pronúncia de outra voz nativa e "
                         "apliquei o timbre da pessoa por cima, para não trazer sotaque.")
        if voice is None:
            notes.append(f"Não há voz nativa {voice_kind.lower()} em {LANG_NAMES[target]}, então a voz foi clonada e pode ter "
                         "sotaque.")
    proj["native_voice"], proj["timbre"] = voice, bool(voice) and voice_mode == V_TIMBRE
    _cast_voices(proj, target, voice_mode)
    plan = {k: v for k, v in _voice_key(proj, {"new_text": ""}).items() if k != "text"}
    if proj.get("cast"):
        plan["cast"] = {k: [c["native_voice"], c["timbre"]] for k, c in proj["cast"].items()}
    if proj.get("voice_plan") not in (None, plan):      # trocou a voz do vídeo: vale para todas, menos as gravações da pessoa
        for e in proj["edits"]:
            if "native" in (e.get("made") or {}):
                e["locked"] = False
        own = [e["id"] for e in proj["edits"] if e.get("locked") and not e.get("keep") and _fresh(proj, e)]
        if own:
            notes.append(f"Mantive a sua gravação nas frases {own}. Para trocar, escolha outra versão em "
                         "**Ouvir e escolher os áudios**.")
    proj["voice_plan"] = plan
    save(pdir, proj)
    todo = [e for e in proj["edits"] if e["mode"] != "cortar" and
            (not _fresh(proj, e) or (retry and e.get("plan_b") and not e.get("locked")))]
    for e in todo:
        (proj.get("clips") or {}).pop(str(e["id"]), None)   # a boca antiga não serve para a fala nova
    try:
        notes += _speak_edits(pdir, proj, todo, url, engine_label, progress)
    finally:
        save(pdir, proj)
    return proj, notes


def _spoken(proj) -> list[dict]:
    return [e for e in proj["edits"] if e["mode"] != "cortar" and e.get("seg") and Path(e["seg"]).exists()]


def _join_audios(pdir, proj) -> str | None:
    """Todas as frases seguidas, com uma pequena pausa, para ouvir de uma vez."""
    import numpy as np
    parts = []
    for e in _spoken(proj):
        x, sr = media.read_audio(e["seg"])
        parts += [x, np.zeros((int(0.35 * sr), x.shape[1]), np.float32)]
    if not parts:
        return None
    f = Path(pdir) / f"ouvir_tudo_{int(time.time())}.wav"      # nome novo: o navegador não toca o antigo guardado
    for old in Path(pdir).glob("ouvir_tudo_*.wav"):
        try:
            old.unlink()
        except OSError:
            pass
    assemble.save_wav(f, np.concatenate(parts), sr)
    return str(f)


def _phrases(proj):
    return [(f"#{e['id']} — {e['new_text'][:70]}", e["id"]) for e in _spoken(proj)]


def _edit_by_id(proj, eid):
    e = next((e for e in proj["edits"] if e["id"] == eid), None)
    if not e:
        raise gr.Error("Primeiro clique em 2) Ouvir os áudios.")
    return e


def _sources(proj):
    """Vozes para fazer outra versão de uma frase."""
    v = proj.get("native_voice")
    if v and proj.get("cast"):
        t = proj["target_lang"]
        return [*[(f"{voice_name(x, t)} · {n}", x) for g, n in (("f", "feminina"), ("m", "masculina")) for x in catalog(t, g)], ("Clonar a voz de quem fala", "clone")]
    kind = "m" if (v or "")[1:2] == "m" else "f"
    who = "voz enviada" if proj.get("voice_ref") else "voz da pessoa"
    return [(voice_name(x, proj["target_lang"]), x) for x in ((catalog(proj["target_lang"], kind) or [v]) if v else [])] + [(f"Clonar a {who}", "clone")]


def show_phrase(pdir, eid):
    """Áudio original, versões e o áudio escolhido de uma frase."""
    if not pdir or not eid:
        return None, gr.update(choices=[], value=None), None, ""
    proj = load(pdir)
    e = _edit_by_id(proj, eid)
    before = Path(pdir) / "trechos" / f"edit_{e['id']:02d}_antes.wav"
    before.parent.mkdir(exist_ok=True)
    media.cut_audio(Path(pdir) / "audio_original.wav", e["t_start"], e["t_end"], before)
    vs = [(v["label"], v["n"]) for v in e.get("versions", []) if v["text"] == e["new_text"] and Path(v["file"]).exists()]
    now = e.get("version") if any(n == e.get("version") for _, n in vs) else None
    mean = f"  \n*{e['meaning']}*" if e.get("meaning") else ""
    return str(before), gr.update(choices=vs, value=now), e.get("seg"), f"**{e['new_text']}**{mean}"


def pick_version(pdir, eid, n):
    """A pessoa escolheu uma versão: ela passa a valer no vídeo."""
    proj = need(pdir)
    e = _edit_by_id(proj, eid)
    v = next((v for v in e.get("versions", []) if v["n"] == n), None)
    if not v:
        return gr.skip()
    if e.get("version") != n:
        e.update(seg=v["file"], version=n, new_duration=v["new_duration"], seed=v["seed"], made=v["made"], locked=True)
        (proj.get("clips") or {}).pop(str(eid), None)
        save(pdir, proj)
    return v["file"]


def next_phrase(pdir, eid, step):
    ids = [i for _, i in _phrases(load(pdir))] if pdir else []
    if not ids:
        return gr.skip()
    return ids[(ids.index(eid) + step) % len(ids)] if eid in ids else ids[0]


@one_at_a_time
def step_make_audios(pdir, review, voice_mode, voice_kind, voice_pick, voice_file, allowed, url, engine_label,
                     progress=gr.Progress()):
    """Só as vozes: a pessoa ouve e escolhe antes de montar o vídeo."""
    proj, notes = _make_audios(pdir, review, voice_mode, voice_kind, voice_pick, voice_file, allowed, url, engine_label, progress,
                               retry=True)
    ph = _phrases(proj)
    msg = (f"🎧 {len(ph)} áudio(s) prontos, com **{_used_voice(proj)}**. Ouça embaixo, em **Ouvir e escolher os áudios**. "
           "Quando gostar, clique em **3) Gerar vídeo**." + "".join(f"\n\n⚠️ {n}" for n in notes))
    src = _sources(proj)
    return (msg, gr.update(open=True), _join_audios(pdir, proj), gr.update(choices=ph, value=ph[0][1] if ph else None),
            gr.update(choices=src, value=src[0][1]), _choices(proj))


@one_at_a_time
def step_new_version(pdir, eid, source, url, engine_label, progress=gr.Progress()):
    """Outra versão de uma frase só, com a voz escolhida."""
    proj = need(pdir)
    e = _edit_by_id(proj, eid)
    slot = _slot(proj, _who(proj, e))
    plan = slot.get("native_voice"), slot.get("timbre", False)
    try:
        if source == "clone":
            slot["native_voice"], slot["timbre"] = None, False
        else:
            slot["native_voice"] = source       # o timbre segue a opção usada no vídeo
        notes = _speak_edits(pdir, proj, [e], url, engine_label, progress)
        e["locked"] = True
        (proj.get("clips") or {}).pop(str(eid), None)
    finally:
        slot["native_voice"], slot["timbre"] = plan
        save(pdir, proj)
    for n in notes:
        gr.Warning(n)
    return (*show_phrase(pdir, eid), _join_audios(pdir, proj))


@one_at_a_time
def step_own_audio(pdir, eid, audio_file, progress=gr.Progress()):
    """Usa uma gravação da pessoa como a fala desta frase."""
    proj = need(pdir)
    e = _edit_by_id(proj, eid)
    if not audio_file:
        raise gr.Error("Envie ou grave o áudio desta frase.")
    tts = Path(pdir) / "trechos" / f"edit_{e['id']:02d}_tts.wav"
    media.to_wav(audio_file, tts, sr=48000, channels=1)
    _finish_edit(pdir, proj, e, tts, True, random.randint(0, 2**31 - 1), 0)
    _keep(e)
    _add_version(pdir, proj, e, "meu áudio")
    (proj.get("clips") or {}).pop(str(eid), None)
    save(pdir, proj)
    return (*show_phrase(pdir, eid), _join_audios(pdir, proj))


def voice_options(target, voice_mode, voice_kind):
    """Lista de vozes para o idioma e o tipo escolhidos."""
    lang, kind = LANGS.get(target), KINDS.get(voice_kind)
    if voice_kind == K_AUTO and lang and voice_mode != V_CLONE:
        return (gr.update(choices=[("Automática (tom mais próximo do original)", AUTO_VOICE)], value=AUTO_VOICE, interactive=False,
                          info="Para escolher uma voz da lista, marque feminina ou masculina"), gr.update(value=None, visible=False))
    if voice_mode == V_CLONE:
        return gr.update(choices=[("A própria voz clonada", AUTO_VOICE)], value=AUTO_VOICE, interactive=False,
                         info="No modo clonar, vale a voz do vídeo ou a do áudio enviado"), gr.update(value=None, visible=False)
    vs = catalog(lang, kind)
    if not lang or not kind:
        info = "Escolha o idioma e se a voz é feminina ou masculina para ver as opções"
    elif other_gender(lang, kind):
        info = f"Não há voz {voice_kind.lower()} nativa em {target}: uso a pronúncia nativa com o timbre da pessoa"
    elif not vs:
        info = f"Não há voz {voice_kind.lower()} nativa em {target}: ela será clonada"
    else:
        info = f"{len(vs)} voz(es) em {target}. Escolha uma para ouvir a amostra"
    return (gr.update(choices=[("Automática (tom mais próximo do original)", AUTO_VOICE), *[(voice_name(v, lang), v) for v in vs]],
                      value=AUTO_VOICE, interactive=True, info=info), gr.update(value=None, visible=False))


def play_sample(v, lang_label):
    lang = LANGS.get(lang_label)
    f = sample(v, lang)
    return gr.update(value=f, visible=bool(f), label=f"Amostra: {voice_name(v, lang)}" if f else "Amostra")


@one_at_a_time
def step_make_video(pdir, review, voice_mode, voice_kind, voice_pick, voice_file, caps, cap_style, allowed, url, engine_label,
                    backing=None, track=None, volume=30, progress=gr.Progress()):
    """Última parte: usa os áudios prontos (gera os que faltam) e monta o vídeo."""
    first = need(pdir)
    _separate(pdir, first, progress)
    first["sound"] = {"keep": backing != SOUND_OFF, "music": track or None, "volume": volume}
    save(pdir, first)
    proj, notes = _make_audios(pdir, review, voice_mode, voice_kind, voice_pick, voice_file, allowed, url, engine_label, progress)
    todo = [e for e in proj["edits"] if e["mode"] != "cortar"]
    proj["captions"], proj["caption_style"] = CAPS[caps], cap_style
    remember_style(caps, cap_style)
    proj["edited_text"] = " ".join(e["new_text"] for e in todo)
    save(pdir, proj)
    table_rows = edits_to_rows(proj["edits"])
    out, _, _ = step_assemble(pdir, table_rows, False, progress)
    msg = f"✅ Pronto: {len(todo)} frase(s) em {LANG_NAMES[proj['target_lang']]}, com {_used_voice(proj)}. Salvo em:\n`{out}`"
    now = load(pdir)
    msg += now.get("caption_note", "") + (f"\n\n⚠️ {now['sound_note']}" if now.get("sound_note") else "")
    msg += "".join(f"\n\n⚠️ {n}" for n in notes)
    _save_report(pdir, proj["edits"])
    msg += _report(proj["edits"])
    msg += ("\n\nPara mudar a fala de uma frase, use **Ouvir e escolher os áudios** ou edite a tabela, e clique em "
            "**3) Gerar vídeo** de novo.")
    r, ph, src = proj["reference"], _phrases(proj), _sources(proj)
    return (out, out, msg, proj["edited_text"], table_rows, r["t0"], r["t1"], r["text"],
            str(Path(pdir) / "referencia_voz.wav"), _choices(proj), _join_audios(pdir, proj),
            gr.update(choices=ph, value=ph[0][1] if ph else None), gr.update(choices=src, value=src[0][1]))


def _add_captions(pdir, proj, pieces, raw, out, tmp, quick, progress) -> str:
    """Põe as legendas novas; se algo falhar, entrega o vídeo sem elas em vez de perder o trabalho."""
    try:
        r = captions.apply(raw, out, proj, pieces, proj["target_lang"], proj["captions"] == "cobrir", tmp,
                           crf=26 if quick else 18, progress=progress)
    except Exception as err:   # leitura de imagem, fonte ou gravação
        print("Legendas falharam:", repr(err), flush=True)
        shutil.copy2(raw, out)
        return f"\n\n⚠️ Não consegui colocar as legendas, então o vídeo saiu sem elas. Motivo: {str(err)[:200]}"
    finally:
        unload_models()
    note = f"\n\n💬 {r['cues']} legendas novas."
    if proj["captions"] == "cobrir":
        note += (f" Apaguei as antigas em {r['covered']:.0f} s do vídeo." if r["covered"] else
                 " Não encontrei legendas antigas na imagem.")
    return note


def _mix_sound(pdir, proj, voice, sr, tmp):
    """Junta as vozes novas com o fundo do vídeo e a música escolhida."""
    st, stems = proj.get("sound") or {}, _stems_ready(pdir, proj)
    secs = len(voice) / sr
    back = music.stretch(stems[1], secs, tmp / "fundo.wav", sr) if stems and st.get("keep", True) else None
    track = music.path(st.get("music"))
    bed = music.bed(track, secs, sr, voice.shape[1], tmp / "musica.wav") if track else None
    return music.mix(voice, sr, back, bed, float(st.get("volume") or 0))


@one_at_a_time
def step_sound_only(pdir, backing, track, volume, progress=gr.Progress()):
    """Troca só o som de fundo do vídeo pronto: não refaz voz, imagem nem legenda."""
    proj = need(pdir)
    out, tmp = Path(pdir) / f"{Path(pdir).name}_final.mp4", Path(pdir) / "montagem"
    if not _is_dub(proj) or not out.exists():
        raise gr.Error("Primeiro gere o vídeo traduzido, ou abra um que já esteja pronto.")
    proj["sound"] = {"keep": backing != SOUND_OFF, "music": track or None, "volume": volume}
    if not (tmp / "so_voz.wav").exists():
        raise gr.Error("Esse vídeo foi feito numa versão antiga do Rygen. Clique em 3) Gerar vídeo uma vez; depois disso dá para trocar só o som.")
    progress(0.3, desc="Misturando o som…")
    voice, sr = media.read_audio(tmp / "so_voz.wav")
    wav = assemble.save_wav(tmp / "audio_final.wav", _mix_sound(pdir, proj, voice, sr, tmp), sr)
    for f in (out, tmp / "sem_legenda.mp4"):
        if f.exists():
            progress(0.7, desc="Colocando o som novo no vídeo…")
            new = f.with_suffix(".som.mp4")
            media.run(["-i", str(f), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                       "-movflags", "+faststart", str(new)])
            new.replace(f)
    save(pdir, proj)
    return str(out), str(out), f"✅ Som trocado, sem refazer o resto. Salvo em:\n`{out}`"


@one_at_a_time
def step_captions_only(pdir, caps, cap_style, progress=gr.Progress()):
    """Refaz só as legendas do vídeo atual, sem gerar a voz de novo."""
    proj = need(pdir)
    if not proj.get("target_lang") or not any(e.get("seg") for e in proj["edits"]):
        raise gr.Error("Primeiro gere o vídeo traduzido, ou abra um que já esteja pronto.")
    proj["captions"], proj["caption_style"] = CAPS[caps], cap_style
    remember_style(caps, cap_style)
    save(pdir, proj)
    raw = Path(pdir) / "montagem" / "sem_legenda.mp4"
    if proj["captions"] and raw.exists() and proj.get("raw_sign") == json.loads(json.dumps(_raw_sign(proj))):
        out = Path(pdir) / f"{Path(pdir).name}_final.mp4"     # caminho rápido: só troca a legenda
        pieces = assemble.plan_pieces(proj["edits"], proj["info"]["duration"])
        proj["caption_note"] = _add_captions(pdir, proj, pieces, raw, out, raw.parent, False, progress)
        save(pdir, proj)
    else:
        out, _, _ = step_assemble(pdir, edits_to_rows(proj["edits"]), False, progress)
    return str(out), str(out), f"✅ Legendas refeitas. Salvo em:\n`{out}`" + load(pdir)["caption_note"]


# ---- pessoas, música e fila

CAST_MAX = 4


def cast_ui(pdir):
    """Mostra uma linha por pessoa que fala: como é a voz original e qual voz nova ela ganha."""
    proj = load(pdir) if pdir and (Path(pdir) / "project.json").exists() else {}
    cast = proj.get("cast") or {}
    out = [gr.update(visible=bool(cast))]
    t = proj.get("target_lang")
    names = [("Automática (parecida com a original e diferente das outras)", AUTO_VOICE),
             *[(f"{voice_name(x, t)} · {n}", x) for g, n in (("f", "feminina"), ("m", "masculina")) for x in catalog(t, g)]]
    for k in range(1, CAST_MAX + 1):
        c = proj if k == 1 else cast.get(str(k))
        on = bool(cast) and c is not None
        f = Path(pdir) / ("referencia_voz.wav" if k == 1 else f"referencia_voz_{k}.wav") if on else None
        lines = [e["id"] for e in proj.get("edits", []) if e.get("who", 1) == k] if on else []
        about = f"Pessoa {k} · voz {'masculina' if on and c.get('kind') == 'm' else 'feminina'} · {len(lines)} frase(s)"
        out += [gr.update(visible=on), gr.update(value=str(f) if f and f.exists() else None, label=about)]
        if k > 1:
            v = (c or {}).get("pick")
            out.append(gr.update(choices=names, value=v if any(v == x for _, x in names) else AUTO_VOICE))
    return out


def cast_pick(pdir, k, v):
    """Voz escolhida para uma das outras pessoas. Vale na próxima vez que gerar os áudios ou o vídeo."""
    proj = need(pdir)
    c = (proj.get("cast") or {}).get(str(k))
    if c is not None:
        c["pick"] = v
        save(pdir, proj)


NO_MUSIC = ("Sem música", "")


def music_list(value=""):
    return gr.update(choices=[NO_MUSIC, *music.tracks()], value=value)


def music_choose(name):
    """Toca a música escolhida e evita duas músicas ao mesmo tempo."""
    f = music.path(name)
    return gr.update(value=str(f) if f else None, visible=bool(f)), SOUND_OFF if f else SOUND_KEEP


def music_upload(file):
    if not file:
        raise gr.Error("Envie a música primeiro.")
    try:
        name = music.keep(file)
    except music.MusicError as err:
        raise gr.Error(str(err))
    return music_list(name), None


def music_search(query):
    try:
        got = music.search(query)
    except music.MusicError as err:
        raise gr.Error(str(err))
    if not got:
        raise gr.Error("Não achei música livre com essas palavras. Tente uma das opções da lista ou escreva em inglês.")
    return got, gr.update(choices=[(f"{g['title']} · {g['secs'] // 60}:{g['secs'] % 60:02d}", i) for i, g in enumerate(got)], value=None), None


def music_hear(found, i):
    if i is None or not found:
        return None
    try:
        return str(music.download(found[i], Path(tempfile.gettempdir()) / "rygen_musicas"))
    except music.MusicError as err:
        raise gr.Error(str(err))


def music_keep(found, i, file):
    if i is None or not found or not file:
        raise gr.Error("Escolha uma música da busca primeiro.")
    try:
        name = music.keep(file, found[i]["title"])
    except music.MusicError as err:
        raise gr.Error(str(err))
    gr.Info("Música guardada na lista e escolhida para o vídeo.")
    return music_list(name)


FILA = PROJECTS / "_fila"
FILA_JSON = FILA / "fila.json"
F_WAIT, F_NOW, F_OK, F_BAD = "⏳ na fila", "▶️ fazendo", "✅ pronto", "❌ deu erro"
FILA_HEAD = ["#", "vídeo", "idioma", "situação"]
_fila_lock = threading.RLock()
_fila: list[dict] | None = None
_fila_thread: threading.Thread | None = None
_fila_pause = False


def _fila_all() -> list[dict]:
    global _fila
    with _fila_lock:
        if _fila is None:
            try:
                _fila = json.loads(FILA_JSON.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                _fila = []
            for i in _fila:            # o Rygen foi fechado no meio: esse vídeo volta para a fila
                if i["state"] == F_NOW:
                    i.update(state=F_WAIT, msg="")
        return _fila


def _fila_save() -> None:
    with _fila_lock:
        FILA.mkdir(parents=True, exist_ok=True)
        tmp = FILA_JSON.with_suffix(".tmp")
        tmp.write_text(json.dumps(_fila, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(FILA_JSON)


def _fila_work() -> None:
    """Faz um vídeo por vez, na ordem. Um que dá erro não para os outros."""
    global _fila_thread
    while True:
        with _fila_lock:
            item = next((i for i in _fila_all() if i["state"] == F_WAIT), None)
            if item is None or _fila_pause:
                _fila_thread = None
                return
        with _BUSY:                   # espera terminar o que estiver sendo feito na tela
            with _fila_lock:
                if item not in _fila_all() or _fila_pause:
                    continue
                item.update(state=F_NOW, msg="começando…")
            o = item["opts"]

            def progress(v=0, desc=None, **kw):
                item["msg"] = desc or item["msg"]
            try:
                print(f"Fila: {item['name']} → {item['lang']}", flush=True)
                show = _echo(progress)
                pdir, _, rows, *_ = step_translate_text.__wrapped__(item["file"], item["lang"], o["kind"], o["whisper"], o["caps"], o["people"], show)
                item["pdir"] = pdir
                got = step_make_video.__wrapped__(pdir, rows, o["voice"], o["kind"], o["pick"], o["vfile"], o["caps"], o["cap_style"], True, o["url"],
                                                  o["engine"], o["backing"], o["track"], o["volume"], show)
                proj, n = load(pdir), 1 + len(load(pdir).get("cast") or {})
                doubt = [e["id"] for e in proj["edits"] if e.get("doubt")]
                item.update(state=F_OK, out=str(got[0]), msg=f"{n} pessoa(s) falando" + (f" · confira as frases {doubt}" if doubt else "")
                            + (f" · ⚠️ {proj['sound_note']}" if proj.get("sound_note") else ""))
                shutil.rmtree(Path(item["file"]).parent, ignore_errors=True)      # o projeto já tem a cópia dele
            except Exception as err:
                print("Fila: deu erro:", repr(err), flush=True)
                item.update(state=F_BAD, msg=str(getattr(err, "message", err))[:300])
            finally:
                unload_models()
            _fila_save()


def _fila_go() -> None:
    global _fila_thread, _fila_pause
    with _fila_lock:
        _fila_pause = False
        if _fila_thread is None and any(i["state"] == F_WAIT for i in _fila_all()):
            _fila_thread = threading.Thread(target=_fila_work, daemon=True)
            _fila_thread.start()


def fila_view(seen=None):
    """A lista na tela; só redesenha quando algo mudou."""
    with _fila_lock:
        items = [dict(i) for i in _fila_all()]
    rows = [[n, i["name"], i["lang"], i["state"] + (f": {i['msg']}" if i["msg"] else "")] for n, i in enumerate(items, 1)]
    if seen is not None and json.dumps(rows) == seen:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    wait = sum(i["state"] in (F_WAIT, F_NOW) for i in items)
    done = sum(i["state"] == F_OK for i in items)
    if not items:
        text = "Fila vazia."
    elif wait and _fila_thread is None:
        text = f"**Fila parada:** faltam {wait} vídeo(s). Clique em **▶️ Continuar a fila**."
    else:
        text = f"**{done} de {len(items)} pronto(s).** " + ("Pode deixar trabalhando: não feche a janela preta." if wait else "Clique numa linha para assistir.")
    return rows, text, gr.update(choices=[(f"{n}. {i['name']} → {i['lang']}", i["id"]) for n, i in enumerate(items, 1) if i["state"] != F_NOW], value=[]), json.dumps(rows)


def fila_add(files, lang, voice, kind, pick, vfile, caps, cap_style, allowed, url, engine_label, whisper, people, backing, track, volume):
    files = [Path(f) for f in files or []]
    if not files:
        raise gr.Error("Escolha os vídeos da fila.")
    if lang not in LANGS:
        raise gr.Error("Escolha o idioma em “Traduzir para”, lá em cima.")
    if voice != V_CLONE and kind not in (*KINDS, K_AUTO):
        raise gr.Error("Escolha o tipo de voz, lá em cima. Com vídeos diferentes, use “Descobrir sozinho”.")
    if not allowed:
        raise gr.Error("Marque que as vozes e a imagem são suas ou que as pessoas autorizaram.")
    opts = {"voice": voice, "kind": kind, "pick": pick, "vfile": None, "caps": caps, "cap_style": cap_style, "url": url, "engine": engine_label,
            "whisper": whisper, "people": people, "backing": backing, "track": track, "volume": volume}
    if vfile and voice != V_NATIVE:
        FILA.mkdir(parents=True, exist_ok=True)
        opts["vfile"] = str(shutil.copy2(vfile, FILA / f"voz_{time.time_ns()}{Path(vfile).suffix}"))
    for f in files:
        key = f"{time.time_ns()}"
        d = FILA / key                      # cópia própria: a fila continua mesmo se a página ou o Rygen fechar
        d.mkdir(parents=True)
        shutil.copy2(f, d / f.name)
        with _fila_lock:
            _fila_all().append({"id": key, "name": f.stem[:50], "file": str(d / f.name), "lang": lang, "state": F_WAIT, "msg": "", "opts": opts})
    _fila_save()
    _fila_go()
    gr.Info(f"{len(files)} vídeo(s) na fila.")
    return None, *fila_view()


def fila_resume():
    _fila_go()
    return fila_view()


def fila_stop():
    global _fila_pause
    _fila_pause = True
    gr.Info("A fila para quando terminar o vídeo atual.")
    return fila_view()


def fila_remove(ids):
    """Tira da lista. Os vídeos prontos continuam no Histórico."""
    with _fila_lock:
        for i in [i for i in _fila_all() if i["id"] in (ids or []) and i["state"] != F_NOW]:
            _fila.remove(i)
            shutil.rmtree(Path(i["file"]).parent, ignore_errors=True)
        _fila_save()
    return fila_view()


def fila_again():
    with _fila_lock:
        for i in _fila_all():
            if i["state"] == F_BAD:
                i.update(state=F_WAIT, msg="")
        _fila_save()
    _fila_go()
    return fila_view()


def fila_pick(evt: gr.SelectData):
    try:
        i = _fila_all()[int(evt.row_value[0]) - 1]
    except (TypeError, ValueError, IndexError):
        return gr.skip(), gr.skip()
    f = i.get("out")
    if not f or not Path(f).exists():
        gr.Info("Esse ainda não está pronto.")
        return gr.skip(), gr.skip()
    return f, f


# ---- estilo das legendas

STYLE_FILE = APP_DIR / "estilo_legenda.json"
SAMPLE = {"Inglês": "This is how your captions will look", "Espanhol": "Así se verán tus nuevas leyendas",
          "Francês": "Voici à quoi ressembleront vos légendes", "Italiano": "Ecco come saranno i tuoi sottotitoli",
          "Alemão": "So werden deine neuen Untertitel aussehen", "Russo": "Так будут выглядеть ваши субтитры",
          "Japonês": "字幕はこのように 表示されます", "Coreano": "자막이 이렇게 표시됩니다", "Chinês": "字幕会像这样 显示出来"}


def remember_style(caps, cap_style) -> None:
    try:
        STYLE_FILE.write_text(json.dumps({"caps": caps, "style": cap_style}, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def last_style() -> tuple[str, dict]:
    try:
        d = json.loads(STYLE_FILE.read_text(encoding="utf-8"))
        if d["caps"] in CAPS and d["style"]["preset"] in styles.PRESETS and d["style"]["font"] in styles.FONT_LABEL:
            return d["caps"], d["style"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return list(CAPS)[0], styles.custom(styles.DEFAULT)


@functools.lru_cache(maxsize=4)
def _sample_frame(path: str, _mtime: float):
    import cv2
    import numpy as np
    info = media.probe(path)
    raw = subprocess.run([media.FFMPEG, "-v", "error", "-ss", f"{info.duration * 0.4:.2f}", "-i", path, "-frames:v", "1",
                          "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True).stdout
    fr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    k = 960 / max(fr.shape[:2])
    return cv2.resize(fr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


def _blank(w: int, h: int):
    """Fundo neutro para quando ainda não há vídeo."""
    import numpy as np
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    k = (y / h * 0.65 + x / w * 0.35)[..., None]
    return (np.array([112, 84, 66], np.float32) * (1 - k) + np.array([52, 40, 38], np.float32) * k).astype(np.uint8)


def style_gallery() -> list:
    out = []
    for name in styles.PRESETS:
        im = captions.preview(_blank(420, 560), "Sua legenda fica assim", {**styles.custom(name), "pos": "middle"})
        out.append((im[70:490, :, ::-1], name))
    return out


def style_controls(st: dict) -> list:
    """Valores dos ajustes na tela para um estilo."""
    find = lambda d, v: next((k for k, x in d.items() if x == v), next(iter(d)))
    return [styles.FONT_LABEL[st["font"]], st["color"], st["active"], round(100 * st["size"]), st["upper"],
            find(styles.WORDS, st["words"]) if st["words"] in styles.WORDS.values() else next(iter(styles.WORDS)),
            find(styles.POSITIONS, st["pos"])]


def make_preview(video_file, target, caps, preset, font, color, active, size, upper, words, pos):
    """Prévia + estilo final (guardado para a geração)."""
    base = styles.PRESETS[preset]
    hexa = lambda c: "#%02X%02X%02X" % styles.rgb(c)
    st = styles.custom(preset, font=styles.FONTS[font], color=hexa(color), active=hexa(active), size=float(size) / 100,
                       upper=bool(upper), words=styles.WORDS[words] or base.words, pos=styles.POSITIONS[pos])
    try:
        p = Path(video_file if isinstance(video_file, str) else video_file.name)
        fr = _sample_frame(str(p), p.stat().st_mtime)
    except Exception:    # sem vídeo ou vídeo que não abriu: usa o fundo neutro
        fr = _blank(540, 960)
    im = captions.preview(fr, SAMPLE.get(target, "É assim que a legenda vai ficar"), st, LANGS.get(target, "pt"),
                          CAPS[caps] == "cobrir")
    return im[..., ::-1], st


def choose_preset(evt: gr.SelectData):
    name = list(styles.PRESETS)[evt.index]
    return [name, f"Estilo escolhido: **{name}**", *style_controls(styles.custom(name))]


# ---- vídeos já feitos

def done_projects() -> list[tuple[str, str]]:
    out = []
    for d in sorted(PROJECTS.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        try:
            p = load(str(d))
        except (OSError, ValueError):
            continue
        if p.get("target_lang") and not p.get("recreate") and any(e.get("seg") and Path(e["seg"]).exists() for e in p.get("edits", [])):
            name = re.sub(r"_\d{8}-\d{6}$", "", d.name)
            when = re.search(r"_(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)", d.name)
            tag = f" · {when[3]}/{when[2]} {when[4]}:{when[5]}" if when else ""
            out.append((f"{name} → {LANG_NAMES.get(p['target_lang'], p['target_lang'])}{tag}", str(d)))
    return out


def open_done(path):
    if not path:
        raise gr.Error("Escolha um vídeo da lista.")
    proj = need(path)
    out = Path(path) / f"{Path(path).name}_final.mp4"
    final = str(out) if out.exists() else None
    r = proj["reference"]
    msg = "✅ Vídeo aberto. Mude o estilo das legendas e clique em **💬 Refazer só as legendas**, ou edite a tradução e gere de novo."
    return (path, final, final, msg, str(Path(path) / proj["video"]), LANG_NAMES.get(proj["target_lang"]), proj["original_text"],
            _review_rows(proj["edits"]), proj.get("edited_text", ""), edits_to_rows(proj["edits"]), r["t0"], r["t1"], r["text"],
            _choices(proj), _join_audios(path, proj), gr.update(choices=_phrases(proj), value=_phrases(proj)[0][1]),
            gr.update(choices=_sources(proj), value=_sources(proj)[0][1]))


def step_quick(pdir, table, progress=gr.Progress()):
    return step_assemble(pdir, table, True, progress)


def step_final(pdir, table, progress=gr.Progress()):
    return step_assemble(pdir, table, False, progress)


# ------------------------------------------------------------------ criar UGC

UGC_LANGS = [n for n, c in LANGS.items() if CATALOG.get(c)]
NO_CAPS = "Sem legendas"


def ugc_voices(lang_label):
    lang = LANGS.get(lang_label)
    c = CATALOG.get(lang, {})
    vs = [(f"{voice_name(v, lang)} · {'feminina' if k == 'f' else 'masculina'}", v) for k in "fm" for v in c.get(k, [])]
    return gr.update(choices=vs, value=vs[0][1] if vs else None), gr.update(value=None, visible=False)


def ugc_account():
    name = ugc.account()
    return (f"✅ Conta do Hugging Face conectada: **{name}**" if name else
            "⚠️ Sem conta conectada. Funciona, mas a cota grátis sem conta é bem menor.")


def ugc_connect(token):
    try:
        name = ugc.connect(token)
    except ugc.UgcError as err:
        raise gr.Error(str(err))
    return "", f"✅ Conta do Hugging Face conectada: **{name}**"


def _ugc_load(d) -> dict:
    return json.loads((Path(d) / "ugc.json").read_text(encoding="utf-8"))


def _ugc_save(d, u) -> None:
    (Path(d) / "ugc.json").write_text(json.dumps(u, ensure_ascii=False, indent=2), encoding="utf-8")


def ugc_projects():
    out = []
    for d in sorted(PROJECTS.glob("ugc_*"), key=lambda d: d.stat().st_mtime, reverse=True):
        try:
            u = _ugc_load(d)
        except (OSError, ValueError):
            continue
        done = "pronto" if (d / f"{d.name}_final.mp4").exists() else "incompleto"
        out.append((f"{u['edits'][0]['new_text'][:45]}… · {d.name[4:]} · {done}", str(d)))
    return out


def ugc_open(d):
    if not d:
        raise gr.Error("Escolha um da lista.")
    u, final = _ugc_load(d), Path(d) / f"{Path(d).name}_final.mp4"
    v = str(final) if final.exists() else None
    photo = u.get("photo")
    return (d, u["text"], u["language"], gr.update(choices=ugc_voices(u["language"])[0]["choices"], value=u["voice"]),
            str(Path(d) / "voz.wav"), photo if photo and Path(photo).exists() else None, v, v,
            "Projeto aberto. Clique em **2) Criar vídeo** para continuar de onde parou.")


def _ugc_speak(d: Path, texts, lang, voice, url, progress) -> list[Path]:
    """Uma gravação por frase, com a voz nativa pronta."""
    def go(vb):
        pid, out = vb.preset_profile(voice, lang)["id"], []
        for k, t in enumerate(texts, 1):
            progress(0.1 + 0.8 * k / len(texts), desc=f"Gerando voz: frase {k} de {len(texts)}")
            out.append(vb.generate(pid, t, d / f"frase_{k:02d}.wav", engine="kokoro", model_size=None, language=lang))
        return out
    try:
        vb = ensure_voicebox(url, progress=progress)
        try:
            return go(vb)
        except VoiceboxError as err:
            if "espeak" not in str(err).lower() or not temp_has_accent():
                raise
            return go(reopen_voicebox(url, progress))
    except VoiceboxError as err:
        raise gr.Error(str(err))


@one_at_a_time
def step_ugc_voice(text, lang_label, voice, own_audio, url, progress=gr.Progress()):
    """1ª parte: cria a fala (ou usa a gravação da pessoa) para ouvir antes de gastar a cota."""
    d = PROJECTS / f"ugc_{time.strftime('%Y%m%d-%H%M%S')}"
    if own_audio:
        d.mkdir(parents=True)
        wav = media.to_wav(own_audio, d / "voz.wav", sr=48000, channels=1)
        a16 = media.to_wav(wav, d / "voz_16k.wav", sr=16000, channels=1)
        progress(0.2, desc="Ouvindo a sua gravação para fazer as legendas…")
        lang = detect_language(str(a16), "small")
        words = transcribe(str(a16), "small", lang, progress=progress)
        unload_models()
        if not words:
            raise gr.Error("Não encontrei fala nesse áudio.")
        dur, edits, clock = media.probe(wav).duration, [], 0.0
        spans = split_sentences(words)
        for k, (a, b) in enumerate(spans, 1):
            first, last = words[a].start, words[b - 1].end
            end = dur if k == len(spans) else (last + words[b].start) / 2
            edits.append({"id": k, "new_text": " ".join(w.text for w in words[a:b]), "lead": max(first - clock, 0),
                          "tail": max(end - last, 0), "dur": end - clock})
            clock = end
        text = " ".join(e["new_text"] for e in edits)
        lang_label = LANG_NAMES.get(lang, lang_label)
    else:
        lang = LANGS.get(lang_label)
        scenes, script = ugc.parse_script(text or "")
        lines = [(t, sc["do"]) for sc in scenes for t in ugc.sentences(sc["say"])]
        texts = [t for t, _ in lines]
        if not texts:
            raise gr.Error("Escreva o que a pessoa vai falar, ou envie um áudio.")
        if voice not in sum(CATALOG.get(lang, {}).values(), []):
            raise gr.Error("Escolha o idioma e a voz.")
        d.mkdir(parents=True)
        wavs = _ugc_speak(d, texts, lang, voice, url, progress)
        spans = ugc.join_voice(wavs, d / "voz.wav")
        edits = [{"id": k, "new_text": t, "lead": 0.03, "tail": max(s["end"] - s["t1"], 0) + 0.03, "dur": s["end"] - s["t0"], "do": do}
                 for k, ((t, do), s) in enumerate(zip(lines, spans), 1)]
    u = {"text": text, "script": not own_audio and script, "language": lang_label, "lang": lang, "voice": voice, "edits": edits}
    ends = [sum(e["dur"] for e in edits[:k]) for k in range(1, len(edits) + 1)]
    u["parts"] = ugc.split_parts(d / "voz.wav", ends)
    u["parts_body"] = ugc.split_parts(d / "voz.wav", ends, ugc.BODY_PART)
    _ugc_save(d, u)
    return str(d), str(d / "voz.wav"), _ugc_cost(u), gr.update(choices=ugc_projects())


def _ugc_cost(u) -> str:
    total = u["parts"][-1][1]
    body, face = ugc.gpu_seconds(u["parts_body"], "body") / 60, ugc.gpu_seconds(u["parts"], "pro") / 60
    msg = f"✅ Voz pronta: **{total:.0f} s**. Ouça e, se gostar, clique em **2) Criar vídeo**.\n\n"
    if u.get("script"):
        msg += "📋 Reconheci um **roteiro**. Só isto é falado; as cenas viram gestos:\n\n" + "\n".join(
            f"- {e['new_text']}" + (f" *({e['do']})*" if e.get("do") else "") for e in u["edits"]) + "\n\n"
    msg += (f"Gasto estimado da cota: uns **{body:.1f} min** com corpo e mãos ou **{face:.1f} min** só com o rosto. "
            "A conta grátis tem 5 min a cada 24 horas.")
    if body > 4:
        msg += ("\n\n⚠️ Com corpo e mãos cabem uns 20 segundos por dia. O Rygen guarda os trechos prontos, e você continua no "
                "dia seguinte.")
    return msg


@one_at_a_time
def step_ugc_video(d, photo, fmt, quality, preset, camera, allowed, progress=gr.Progress()):
    """2ª parte: anima a foto na nuvem, trecho por trecho, e monta o vídeo. Reaproveita o que já ficou pronto."""
    if not d or not (Path(d) / "voz.wav").exists():
        raise gr.Error("Primeiro clique em 1) Ouvir a voz.")
    if not photo:
        raise gr.Error("Escolha a foto da pessoa.")
    if not allowed:
        raise gr.Error("Marque que você pode usar a foto e a voz.")
    d, u = Path(d), _ugc_load(d)
    clips, n = [], 0
    try:
        import cv2
        q, size = ugc.QUALITY[quality], ugc.SIZES[fmt]
        img = ugc.read_photo(photo)
        if q == "body":
            send, base, box, full = ugc.frame_body(img, size)
            if not full:
                gr.Info("A foto não tem o formato do vídeo, então pus um fundo desfocado em volta para não cortar as mãos. "
                        "Para encher a tela, use uma foto no mesmo formato.")
        else:
            base, box = ugc.frame_photo(img, size)
            x, y, side = box
            send = cv2.resize(base[y:y + side, x:x + side], (ugc.SIDE, ugc.SIDE), interpolation=cv2.INTER_AREA)
        keep = d / f"foto{Path(photo).suffix.lower()}"
        if Path(photo).resolve() != keep.resolve():
            shutil.copy(photo, keep)
        u["photo"] = str(keep)
        u.setdefault("parts_body", u["parts"])       # projetos criados antes do modo corpo
        if q == "body":
            progress(0.01, desc="Planejando os gestos…")
            ugc.plan_gestures(u["edits"], lambda v, desc=None: progress(0.02, desc=desc))
        _ugc_save(d, u)
        face = d / ("corpo.png" if q == "body" else "rosto.png")
        face.write_bytes(cv2.imencode(".png", send)[1].tobytes())
        parts = u["parts_body"] if q == "body" else u["parts"]
        n = len(parts)
        for k, (a, b) in enumerate(parts, 1):
            wav = d / f"{q}_{k:02d}.wav"
            secs = math.ceil((b - a) * 2) / 2            # a página de corpo só gera de meio em meio segundo
            pad = ["-af", f"apad=whole_dur={secs + 0.05:.2f}"] if q == "body" else []
            media.run(["-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(d / "voz.wav"), *pad, "-ar", "48000" if pad else "16000",
                       "-ac", "1", str(wav)])
            prompt = ugc.body_prompt(u["edits"], a, b) if q == "body" else ""
            clip = d / f"{q}_{k:02d}_{ugc.sign(face, wav, q, prompt)}.mp4"
            if not clip.exists():
                tmp = clip.with_name("baixando.mp4")
                ugc.animate(face, wav, tmp, q, lambda s, k=k: progress(0.05 + 0.75 * (k - 1) / n, desc=f"Trecho {k} de {n}: {s}…"),
                            prompt, max(secs, 1.0))
                tmp.replace(clip)
            clips.append(clip)
        raw, out = d / "sem_legenda.mp4", d / f"{d.name}_final.mp4"
        tick = lambda v, desc=None: progress(0.8 + 0.1 * v, desc=desc)
        if q == "body":
            ugc.build_body(base, box, clips, parts, d / "voz.wav", raw, tick)
        else:
            ugc.build(base, box, clips, parts, d / "voz.wav", raw, camera, tick)
        if preset == NO_CAPS:
            shutil.copy(raw, out)
        else:
            ugc.add_captions(raw, out, u["edits"], styles.custom(preset), u["lang"], d,
                             lambda v, desc=None: progress(0.9 + 0.1 * v, desc=desc))
            unload_models()
    except ugc.QuotaError as err:
        done = len(clips)
        more = (f" Já fiz {done} de {n} trecho(s) e guardei. Quando a cota voltar, clique em **2) Criar vídeo** de novo: ele "
                "continua de onde parou.")
        tip = "" if ugc.account() else " Conecte sua conta grátis do Hugging Face para ter mais cota."
        raise gr.Error(f"{err}{more}{tip}".replace("**", ""), duration=None)
    except (ugc.UgcError, RuntimeError) as err:
        raise gr.Error(str(err), duration=None)
    return str(out), str(out), f"✅ Pronto. Salvo em:\n`{out}`"


# ------------------------------------------------------------------ recriar anúncio

RC_HEADERS = ["#", "troca", "fala original", "fala nova", "em português", "cena por cima", "por quê"]
RC_KINDS = {"Vídeo curto (gasta mais cota)": "video", "Foto com zoom lento (economiza)": "foto"}
RC_ERR = "Primeiro clique em 1) Achar o que é agressivo."


def _rc_need(pdir) -> dict:
    if not pdir or not (Path(pdir) / "project.json").exists():
        raise gr.Error(RC_ERR)
    proj = load(pdir)
    if not proj.get("phrases"):
        raise gr.Error(RC_ERR)
    return proj


def _rc_rows(proj) -> list[list]:
    def why(p):
        return " · ".join(x for x in (p.get("why"), p.get("doubt"), p.get("proof") and "⚠️ precisa de prova: deixe só se for verdade e você puder mostrar",
                                      p.get("image_bad") and f"🖼️ {p['image_bad']}") if x)
    return [[p["id"], bool(p["change"]), p["old_text"], p["new_text"] if p["change"] else "", p.get("meaning", ""), p.get("scene", ""), why(p)]
            for p in proj["phrases"]]


def _rc_read(pdir, table) -> dict:
    """Passa para o projeto o que a pessoa mudou na tabela."""
    proj = _rc_need(pdir)
    rows = table.values.tolist() if hasattr(table, "values") else (table or [])
    by_id = {p["id"]: p for p in proj["phrases"]}
    for r in rows:
        p = by_id.get(int(r[0])) if r and r[0] not in (None, "") else None
        if not p:
            continue
        change, text, scene = str(r[1]).lower() in ("true", "1", "1.0"), str(r[3] or "").strip(), str(r[5] or "").strip()
        if change and text != p["new_text"]:
            p.update(meaning="", doubt="")
        p.update(change=change, scene=scene, new_text=text if change else p["old_text"])
    save(pdir, proj)
    return proj


@one_at_a_time
def step_rc_analyse(video_file, facts, level, style, whisper_size, progress=gr.Progress()):
    """1ª parte: ouve o anúncio, marca as falas agressivas e sugere versões."""
    pdir, _, _, _ = step_transcribe(video_file, whisper_size, AUTO, progress)
    proj = load(pdir)
    if proj["lang"] not in LANG_NAMES:
        raise gr.Error(f"O idioma do vídeo ({proj['lang']}) não é suportado.")
    words = dicts_to_words(proj["words"])
    spans = split_sentences(words)
    unload_models()
    ph = make_edits(words, spans, [" ".join(w.text for w in words[a:b]) for a, b in spans], proj["info"]["duration"])
    if not ph:
        raise gr.Error("Não encontrei frases nesse vídeo.")
    note = ""
    try:
        recreate.screen_images(Path(pdir) / proj["video"], ph, proj["info"]["duration"], progress)
    except Exception as err:         # sem a visão, a análise das falas continua
        print("Leitura das imagens falhou:", repr(err)[:400], flush=True)
        note = "\n\n⚠️ Não consegui analisar as **imagens** do vídeo. Confira você cada cena."
    try:
        recreate.analyse(ph, proj["lang"], recreate.LEVELS[level], facts or "", progress, style)
    except (ReviewerError, OSError) as err:
        note += (f"\n\n⚠️ A IA não funcionou ({err}). Marquei só o que a lista de palavras pegou. Escreva você as falas novas.")
        for p in ph:
            f = recreate.flags(p["old_text"])
            p.update(risk=bool(f), why=", ".join(f), proof=False, new_text="" if f else p["old_text"], scene="", meaning="", doubt="")
    for p in ph:
        p["change"] = p["risk"]
    ref = pick_reference(words, [])
    proj.update(recreate=True, phrases=ph, facts=facts or "", target_lang=proj["lang"], edits=[], bank={}, scenes={},
                reference={"t0": round(ref[0], 2), "t1": round(ref[1], 2), "text": ref[2]})
    save(pdir, proj)
    _cut_reference(pdir, proj)
    bad, cut, proof = [p for p in ph if p["change"]], [p for p in ph if p["change"] and not p["new_text"]], [p for p in ph if p.get("proof")]
    msg = (f"✅ {len(ph)} falas em {LANG_NAMES[proj['lang']]}: **{len(bad)} agressivas**, com troca sugerida, e {len(ph) - len(bad)} mantidas com a "
           "voz e a imagem originais. Leia a tabela, desmarque ou edite o que quiser.")
    if cut:
        msg += f"\n\n✂️ Sugiro cortar {len(cut)}: não achei versão honesta. Se quiser manter o momento, escreva a sua."
    if proof:
        msg += f"\n\n⚠️ {len(proof)} fala(s) afirmam algo que **precisa de prova** (médico, estudo, origem, como o corpo funciona)."
    if not (facts or "").strip():
        msg += "\n\n💡 Você não escreveu os fatos do produto. Com preço, bônus e garantia reais, as falas novas ficam bem mais fortes."
    img = [p for p in ph if p.get("image_bad") and not (p["change"] and not p["new_text"])]
    if img:
        msg += (f"\n\n🖼️ **{len(img)} fala(s) têm imagem que o YouTube costuma limitar** (veja em “por quê”). Trocar só a fala não resolve: cubra "
                "com uma cena, mesmo onde a fala fica igual.")
    return pdir, _rc_rows(proj), msg + note, _rc_choices(proj), gr.update(choices=rc_projects()), ""


def _rc_choices(proj):
    ch = [(f"#{p['id']} — {(p['new_text'] or p['old_text'])[:70]}", p["id"]) for p in proj["phrases"]]
    first = next((p["id"] for p in proj["phrases"] if p["change"] and p["new_text"]), ch[0][1])
    return gr.update(choices=ch, value=first)


def _rc_scene(proj, p) -> str | None:
    """O arquivo que cobre esta fala: o da pessoa ou o da nuvem, se ainda combina com o texto da cena."""
    s = proj["scenes"].get(str(p["id"]))
    if not s or not Path(s["file"]).exists():
        return None
    return s["file"] if s.get("own") or (p.get("scene") and s.get("scene") == p["scene"]) else None


def step_rc_own_scene(pdir, table, pid, file, remove=False):
    proj = _rc_read(pdir, table)
    if not pid:
        raise gr.Error("Escolha a fala.")
    if remove:
        proj["scenes"].pop(str(pid), None)
        next(p for p in proj["phrases"] if p["id"] == pid)["scene"] = ""
        save(pdir, proj)
        return f"A fala {pid} volta a mostrar a imagem original.", _rc_rows(proj), None
    if not file:
        raise gr.Error("Envie a foto ou o vídeo.")
    src = Path(file)
    keep = Path(pdir) / "cenas" / f"sua_{pid:02d}_{int(time.time())}{src.suffix.lower()}"
    keep.parent.mkdir(exist_ok=True)
    shutil.copy2(src, keep)
    proj["scenes"][str(pid)] = {"file": str(keep), "own": True}
    save(pdir, proj)
    return f"✅ A fala {pid} vai mostrar o seu arquivo.", _rc_rows(proj), None


def _rc_uncovered(proj) -> list[dict]:
    return [p for p in proj["phrases"] if p.get("scene") and not (p["change"] and not p["new_text"]) and not _rc_scene(proj, p)]


def rc_stock_status():
    return "✅ Pixabay conectado." if stock.key() else "⚠️ Falta conectar o Pixabay (grátis, uma vez só)."


def rc_stock_connect(k):
    try:
        stock.connect(k)
    except stock.StockError as err:
        raise gr.Error(str(err))
    return "", rc_stock_status()


def _rc_get_stock(pdir, proj, p, progress, done, total) -> bool:
    info, folder = proj["info"], Path(pdir) / "cenas"
    folder.mkdir(exist_ok=True)
    q = proj["stock_queries"][p["scene"]]
    used = set(proj.setdefault("stock_used", []))
    v = stock.pick(stock.search(q, info["width"] / max(info["height"], 1)), p["t_end"] - p["t_start"], used)
    if not v:
        return False
    progress(0.2 + 0.75 * done / total, desc=f"Baixando a cena {done + 1} de {total}: {q}")
    f = stock.download(v, info["height"], folder / f"pixabay_{v['id']}.mp4")
    proj["stock_used"].append(v["id"])
    proj["scenes"][str(p["id"])] = {"file": str(f), "scene": p["scene"], "credit": v.get("user", ""), "url": v.get("pageURL", "")}
    save(pdir, proj)
    return True


def _rc_queries(pdir, proj, ps, progress) -> None:
    known = proj.setdefault("stock_queries", {})
    new = [p for p in ps if p["scene"] not in known]
    if new:
        got = {}
        try:
            got = recreate.stock_queries(new, progress)
        except Exception as err:
            print("IA das buscas:", repr(err)[:300], flush=True)
        for p in new:
            known[p["scene"]] = got.get(p["id"]) or p["scene"]
        save(pdir, proj)


@one_at_a_time
def step_rc_stock(pdir, table, progress=gr.Progress()):
    """Cobre com vídeos prontos do Pixabay todas as falas que têm cena escrita na tabela."""
    proj = _rc_read(pdir, table)
    todo = _rc_uncovered(proj)
    if not todo:
        raise gr.Error("Não há cena nova para buscar. Escreva na coluna “cena por cima” das falas que quer cobrir.")
    if not stock.key():
        raise gr.Error("Conecte a chave grátis do Pixabay, logo abaixo do botão.")
    _rc_queries(pdir, proj, todo, progress)
    miss = []
    try:
        for k, p in enumerate(todo):
            if not _rc_get_stock(pdir, proj, p, progress, k, len(todo)):
                miss.append(p["id"])
    except stock.StockError as err:
        raise gr.Error(f"{err} As cenas já baixadas ficaram guardadas.")
    msg = f"✅ {len(todo) - len(miss)} cena(s) prontas. Veja embaixo. Se uma não combinar, escolha a fala e clique em **Outra opção**."
    if miss:
        msg += f"\n\n⚠️ Não achei cena para as falas {miss}. Escreva a cena de um jeito mais simples."
    return msg, _rc_gallery(proj)


@one_at_a_time
def step_rc_stock_other(pdir, table, pid, progress=gr.Progress()):
    proj = _rc_read(pdir, table)
    p = next((p for p in proj["phrases"] if p["id"] == pid), None)
    if not p or not p.get("scene"):
        raise gr.Error("Escolha uma fala que tenha texto em “cena por cima”.")
    _rc_queries(pdir, proj, [p], progress)
    try:
        ok = _rc_get_stock(pdir, proj, p, progress, 0, 1)
    except stock.StockError as err:
        raise gr.Error(str(err))
    if not ok:
        raise gr.Error("Acabaram as opções para essa cena. Escreva outra descrição.")
    return f"✅ Troquei a cena da fala {pid}.", _rc_gallery(proj)


@one_at_a_time
def step_rc_scenes(pdir, table, kind, progress=gr.Progress()):
    """Cria na nuvem as cenas escritas na tabela. Guarda cada uma, para continuar depois se a cota acabar."""
    proj = _rc_read(pdir, table)
    kind = RC_KINDS[kind]
    todo = _rc_uncovered(proj)
    if not todo:
        raise gr.Error("Não há cena nova para criar. Escreva na coluna “cena por cima” das falas que quer cobrir.")
    info, folder, done = proj["info"], Path(pdir) / "cenas", 0
    folder.mkdir(exist_ok=True)
    known = proj.setdefault("scene_prompts", {})
    new = [p for p in todo if p["scene"] not in known]
    if new:
        for pid, pr in recreate.scene_prompts(new, progress).items():
            known[next(p["scene"] for p in new if p["id"] == pid)] = list(pr)
        save(pdir, proj)
    try:
        for k, p in enumerate(todo, 1):
            say = lambda s, k=k: progress(0.1 + 0.85 * (k - 1) / len(todo), desc=f"Cena {k} de {len(todo)}: {s}…")
            image, motion = known[p["scene"]]
            key = ugc.sign(image)
            img, vid = folder / f"img_{key}.png", folder / f"vid_{key}.mp4"
            if not img.exists():
                recreate.make_image(image, info["width"], info["height"], img, say)
            if kind == "video" and not vid.exists():
                recreate.animate_image(img, motion, p["t_end"] - p["t_start"], vid, say)
            proj["scenes"][str(p["id"])] = {"file": str(vid if kind == "video" else img), "scene": p["scene"]}
            save(pdir, proj)
            done += 1
    except ugc.QuotaError as err:
        tip = "" if ugc.account() else " Conecte sua conta grátis na aba Criar UGC para ter mais cota."
        raise gr.Error(f"{err} Já fiz {done} de {len(todo)} cena(s) e guardei. Clique de novo quando a cota voltar, ou gere o vídeo agora: "
                       f"as falas sem cena ficam com a imagem original.{tip}", duration=None)
    except (ugc.UgcError, RuntimeError) as err:
        raise gr.Error(str(err), duration=None)
    return f"✅ {done} cena(s) prontas. Veja embaixo e clique em **3) Gerar vídeo**.", _rc_gallery(proj)


def _rc_gallery(proj):
    out = []
    for p in proj["phrases"]:
        f = _rc_scene(proj, p)
        if f:
            out.append((f, f"#{p['id']}"))
    return out


def _rc_edits(pdir, proj, hook: tuple[int, str] | None = None) -> list[dict]:
    """Só as falas que mudam viram trechos; o resto do vídeo fica intacto."""
    out, bank = [], proj["bank"]
    ph = proj["phrases"]
    for k, p in enumerate(ph):
        pid, text, change, scene = p["id"], p["new_text"], p["change"], _rc_scene(proj, p)
        if hook and k == 0:
            pid, text, change = hook[0], hook[1], True
        if not change and not scene:
            continue
        e = bank.setdefault(str(pid), {**{x: p[x] for x in ("w_start", "w_end", "old_text", "lead", "tail")}, "id": pid, "changes": [], "tts": None,
                                       "seg": None, "new_duration": None, "seed": None})
        t0, t1 = p["t_start"], p["t_end"]
        nxt = ph[k + 1] if k + 1 < len(ph) else None
        if nxt and 0 < nxt["t_start"] - t1 < 1 and (change and not text or scene and _rc_scene(proj, nxt)):
            t1 = nxt["t_start"]          # não deixa um pedacinho solto da imagem antiga entre dois trechos
        e.update(t_start=t0, t_end=t1, new_text=text if change else p["old_text"], mode="lipsync" if text or not change else "cortar", scene=scene)
        if not change:                    # troca só a imagem: o som original continua
            seg = Path(pdir) / "trechos" / f"original_{pid:02d}.wav"
            seg.parent.mkdir(exist_ok=True)
            x, sr = media.read_audio(Path(pdir) / "audio_original.wav")
            assemble.save_wav(seg, x[int(t0 * sr):int(t1 * sr)], sr)
            e.update(seg=str(seg), new_duration=round(t1 - t0, 3), locked=True, keep=True, made={"text": e["new_text"]}, seed=0, versions=[])
        elif e.pop("keep", None):
            e.update(seg=None, made=None, locked=False)
        out.append(e)
    return out


def _rc_audios(pdir, table, voice_mode, voice_kind, voice_pick, voice_file, allowed, honest, url, engine_label, progress, hook=None):
    proj = _rc_read(pdir, table)
    if not allowed:
        raise gr.Error("Marque que o vídeo é seu ou que você tem autorização de quem aparece.")
    if not honest:
        raise gr.Error("Marque que o que ficou no anúncio é verdade e pode ser provado.")
    proj["edits"] = _rc_edits(pdir, proj, hook)
    if not proj["edits"]:
        raise gr.Error("Nada para mudar: marque “troca” em alguma fala ou coloque uma cena.")
    save(pdir, proj)
    notes = []
    if any(e["mode"] != "cortar" and not e.get("keep") for e in proj["edits"]):
        rows = [[e["id"], 1, e["old_text"], e["new_text"] if e["mode"] != "cortar" else ""] for e in proj["edits"]]
        proj, notes = _make_audios(pdir, rows, voice_mode, voice_kind, voice_pick, voice_file, allowed, url, engine_label, progress)
    proj["bank"].update({str(e["id"]): e for e in proj["edits"]})
    save(pdir, proj)
    return proj, notes


def _rc_new(proj):
    return [(f"#{e['id']} — {e['new_text'][:70]}", e["id"]) for e in _spoken(proj) if not e.get("keep")]


@one_at_a_time
def step_rc_listen(pdir, table, voice_mode, voice_kind, voice_pick, voice_file, allowed, honest, url, engine_label, progress=gr.Progress()):
    proj, notes = _rc_audios(pdir, table, voice_mode, voice_kind, voice_pick, voice_file, allowed, honest, url, engine_label, progress)
    new = _rc_new(proj)
    if not new:
        raise gr.Error("Nenhuma fala nova para ouvir: as marcadas estão vazias e serão cortadas.")
    msg = f"🎧 {len(new)} fala(s) nova(s) prontas, com **{_used_voice(proj)}**." + "".join(f"\n\n⚠️ {n}" for n in notes)
    return msg, _join_audios(pdir, {"edits": [e for e in proj["edits"] if not e.get("keep")]}), gr.update(choices=new, value=new[0][1])


@one_at_a_time
def step_rc_again(pdir, eid, url, engine_label, progress=gr.Progress()):
    """Outra leitura da mesma fala, com a mesma voz."""
    proj = _rc_need(pdir)
    e = next((e for e in proj["edits"] if e["id"] == eid), None)
    if not e or e.get("keep"):
        raise gr.Error("Primeiro clique em 2) Ouvir as falas novas.")
    _speak_edits(pdir, proj, [e], url, engine_label, progress)
    proj["bank"][str(eid)] = e
    save(pdir, proj)
    return e["seg"]


def _rc_render(pdir, proj, caps, preset, progress) -> Path:
    info, folder = proj["info"], Path(pdir) / "cenas"
    folder.mkdir(exist_ok=True)
    clips = {}
    for e in proj["edits"]:
        if e["mode"] != "cortar" and e.get("scene"):
            progress(0.42, desc=f"Encaixando a cena da fala {e['id']}…")
            clips[str(e["id"])] = str(recreate.fit_clip(Path(e["scene"]), info["width"], info["height"], e["new_duration"], info["fps"],
                                                        folder / f"pronta_{e['id']:03d}.mp4"))
    proj["clips"], proj["captions"], proj["caption_style"] = clips, CAPS[caps], styles.custom(preset)
    save(pdir, proj)
    out, _, _ = step_assemble(pdir, edits_to_rows(proj["edits"]), False, progress)
    return Path(out)


def _rc_warn(proj) -> str:
    keep = [p for p in proj["phrases"] if not p["change"] and (p.get("proof") or p.get("risk"))]
    img = [p for p in proj["phrases"] if p.get("image_bad") and not (p["change"] and not p["new_text"]) and not _rc_scene(proj, p)]
    out = ""
    if img:
        out = "\n\n🖼️ **Imagens que continuam no vídeo e podem limitar no YouTube:**\n" + "\n".join(
            f"- #{p['id']} aos {fmt_t(p['t_start'])}: {p['image_bad']}" for p in img)
    if not keep:
        return out
    return out + ("\n\n⚠️ **Ficaram no vídeo e podem reprovar ou precisam de prova:**\n" + "\n".join(f"- #{p['id']} {p['old_text']}" for p in keep))


@one_at_a_time
def step_rc_video(pdir, table, voice_mode, voice_kind, voice_pick, voice_file, caps, preset, allowed, honest, url, engine_label,
                  progress=gr.Progress()):
    proj, notes = _rc_audios(pdir, table, voice_mode, voice_kind, voice_pick, voice_file, allowed, honest, url, engine_label, progress)
    try:
        out = _rc_render(pdir, proj, caps, preset, progress)
    except ugc.UgcError as err:
        raise gr.Error(str(err))
    ed = proj["edits"]
    cut, new, cover = [sum(1 for e in ed if f(e)) for f in (lambda e: e["mode"] == "cortar", lambda e: e["mode"] != "cortar" and not e.get("keep"),
                                                            lambda e: e["mode"] != "cortar" and e.get("scene"))]
    msg = (f"✅ Pronto: {new} fala(s) trocada(s), {cut} cortada(s) e {cover} com cena nova. O resto do vídeo é o original. Salvo em:\n`{out}`"
           + load(pdir).get("caption_note", ""))
    bare = [e["id"] for e in ed if e["mode"] != "cortar" and not e.get("keep") and not e.get("scene")]
    if bare:
        msg += f"\n\n👄 Nas falas {bare} a pessoa aparece falando e a boca não acompanha o texto novo. Uma cena por cima resolve."
    return str(out), [str(out)], msg + "".join(f"\n\n⚠️ {n}" for n in notes) + _rc_warn(proj)


@one_at_a_time
def step_rc_hooks(pdir, table, facts, level, progress=gr.Progress()):
    proj = _rc_read(pdir, table)
    try:
        hs = recreate.hooks(proj["phrases"], proj["lang"], recreate.LEVELS[level], facts or proj.get("facts", ""), progress)
    except (ReviewerError, OSError) as err:
        raise gr.Error(f"A IA não funcionou: {err}")
    if not hs:
        raise gr.Error("A IA não achou ganchos sem promessa arriscada. Escreva os seus, um por linha.")
    return "\n".join(hs)


@one_at_a_time
def step_rc_versions(pdir, table, hooks, voice_mode, voice_kind, voice_pick, voice_file, caps, preset, allowed, honest, url, engine_label,
                     progress=gr.Progress()):
    """Um vídeo por gancho: muda só a primeira fala."""
    hs = [h.strip() for h in (hooks or "").splitlines() if h.strip()][:5]
    if not hs:
        raise gr.Error("Escreva pelo menos um gancho, um por linha.")
    files, base = [], _rc_need(pdir)
    final = Path(pdir) / f"{Path(pdir).name}_final.mp4"
    saved = [(f, f.with_name("guardado_" + f.name)) for f in (final, final.with_suffix(".srt")) if f.exists()]
    for f, g in saved:                 # a montagem usa o mesmo nome: o vídeo principal fica guardado
        shutil.copy2(f, g)
    for k, h in enumerate(hs, 1):
        tick = lambda v, desc=None, k=k: progress((k - 1 + v) / len(hs), desc=f"Versão {k} de {len(hs)}: {desc or ''}")
        proj, _ = _rc_audios(pdir, table, voice_mode, voice_kind, voice_pick, voice_file, allowed, honest, url, engine_label, tick, hook=(900 + k, h))
        try:
            out = _rc_render(pdir, proj, caps, preset, tick)
        except ugc.UgcError as err:
            raise gr.Error(str(err))
        dest = Path(pdir) / f"{Path(pdir).name}_gancho{k}.mp4"
        shutil.copy2(out, dest)
        files.append(str(dest))
    for f, g in saved:
        g.replace(f)
    if not saved:
        final.unlink(missing_ok=True)
    proj = load(pdir)
    proj["edits"] = [proj["bank"].get(str(e["id"]), e) for e in base["edits"]]
    save(pdir, proj)
    risky = [h for h in hs if recreate.flags(h)]
    msg = f"✅ {len(files)} versão(ões), iguais menos na abertura. Teste uma contra a outra. Salvas em:\n`{pdir}`"
    if risky:
        msg += "\n\n⚠️ Estes ganchos têm cara de promessa arriscada: " + " · ".join(risky)
    return files[0], files, msg + _rc_warn(proj)


def rc_projects():
    out = []
    for d in sorted(PROJECTS.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        try:
            p = load(str(d))
        except (OSError, ValueError):
            continue
        if p.get("recreate"):
            out.append((d.name, str(d)))
    return out


def rc_open(pdir):
    proj = _rc_need(pdir)
    out = Path(pdir) / f"{Path(pdir).name}_final.mp4"
    v = str(out) if out.exists() else None
    return (pdir, _rc_rows(proj), "Projeto aberto. Continue de onde parou.", _rc_choices(proj), proj.get("facts", ""), _rc_gallery(proj), v,
            [v] if v else None)


def rc_voice_options(pdir, voice_mode, voice_kind):
    """Lista as vozes nativas do idioma do anúncio."""
    lang = load(pdir)["lang"] if pdir else None
    vs = [(voice_name(v, lang), v) for v in catalog(lang, KINDS[voice_kind])] if lang and voice_kind in KINDS and voice_mode != V_CLONE else []
    return gr.update(choices=[("Automática (tom mais próximo do original)", AUTO_VOICE), *vs], value=AUTO_VOICE, visible=voice_mode != V_CLONE)


# ------------------------------------------------------------------ trocar pessoa

SW_STOCK, SW_OWN, SW_BLUR = "Cenas prontas do Pixabay (grátis)", "Minhas fotos ou vídeos", "Só desfocar o rosto"
SW_HEADERS = ["#", "troca", "início", "fim", "buscar no Pixabay"]
SW_IDEAS = ["mãos creme", "banheiro manhã", "água torneira", "flores janela", "toalha spa", "chá mesa", "espelho luz", "plantas casa", "velas relaxar"]
SW_BLOCK = 2.6          # s: cenas curtas vizinhas viram uma só, para não piscar


def _sw_need(pdir) -> dict:
    if not pdir or not (Path(pdir) / "project.json").exists() or not load(pdir).get("swap"):
        raise gr.Error("Primeiro clique em 1) Achar as pessoas.")
    return load(pdir)


SW_BOOK = PROJECTS / "_pessoas"          # lista de quem nunca pode aparecer; só neste PC


@one_at_a_time
def step_sw_find(video_file, photos, progress=gr.Progress()):
    """Acha todas as pessoas do vídeo. Já marca quem está na lista ou nas fotos enviadas."""
    if not video_file:
        raise gr.Error("Envie o vídeo.")
    src = Path(video_file)
    pdir = PROJECTS / f"pessoa_{re.sub(r'[^A-Za-z0-9_-]+', '_', src.stem)[:40]}_{time.strftime('%Y%m%d-%H%M%S')}"
    (pdir / "cenas").mkdir(parents=True)
    video = pdir / f"original{src.suffix.lower()}"
    shutil.copy2(src, video)
    refs = [str(shutil.copy2(p, pdir / f"foto_{k}{Path(p).suffix.lower()}")) for k, p in enumerate([p for p in photos or [] if p], 1)]
    info = media.probe(video)
    try:
        book = swap.known(SW_BOOK)
        if refs:
            book.append({"name": "sua foto", "vec": swap._refs(*swap._models(), [Path(r) for r in refs])})
        faces = swap.read_faces(video, info, pdir / "cenas", progress)
        folks = swap.people(faces, pdir / "cenas")
    except (swap.SwapError, ugc.UgcError) as err:
        raise gr.Error(str(err))
    for p in folks:
        p["name"] = swap.who(faces, p, book)
    proj = {"swap": True, "video": video.name, "info": info.__dict__, "refs": refs, "people": folks, "stock_used": []}
    save(pdir, proj)
    if not folks and not refs:
        raise gr.Error("Não achei nenhum rosto nesse vídeo.")
    on = [p["id"] for p in folks if p["name"]]
    rows, gallery, msg = _sw_pick(str(pdir), on)
    lead = f"👥 Achei **{len(folks)} pessoa(s)**. "
    if on:
        lead += "Já marquei " + ", ".join(f"a {p['id']} ({p['name']})" for p in folks if p["name"]) + ". "
    lead += "Marque embaixo quem tem que sair." if not on else "Confira e marque mais alguém, se precisar."
    choices = [(f"Pessoa {p['id']} · {len(p['shots'])} cena(s)" + (f" · {p['name']}" if p["name"] else ""), p["id"]) for p in folks]
    return (str(pdir), [(p["photos"][0], f"Pessoa {p['id']}") for p in folks], gr.update(choices=choices, value=on), rows, gallery,
            lead + ("\n\n" + msg if on or refs else ""), None, None)


def _sw_pick(pdir, ids):
    """Marca as cenas das pessoas escolhidas (e das fotos enviadas)."""
    proj = load(pdir)
    info, folder = media.VideoInfo(**proj["info"]), Path(pdir) / "cenas"
    mine = [p for p in proj["people"] if p["id"] in (ids or [])]
    try:
        refs = swap._refs(*swap._models(), [Path(r) for r in proj["refs"]]) if proj["refs"] else None
    except (swap.SwapError, ugc.UgcError) as err:
        raise gr.Error(str(err))
    scenes = swap.decide(swap.load_faces(folder), info, folder, refs, {i for p in mine for i in p["faces"]})
    proj.update(shots=scenes, picked=[p["id"] for p in mine])
    save(pdir, proj)
    found = [s for s in scenes if s["found"]]
    idea = iter(SW_IDEAS * (len(scenes) // len(SW_IDEAS) + 1))
    rows = [[s["id"], s["found"], fmt_t(s["f0"] / info.fps), fmt_t(s["f1"] / info.fps), next(idea)] for s in scenes]
    secs = sum(s["f1"] - s["f0"] for s in found) / info.fps
    msg = (f"🔴 **{len(found)} de {len(scenes)} cenas** vão ser trocadas ({secs:.0f} s). Confira nas imagens e ajuste **troca** se precisar."
           if found else "Ninguém marcado ainda: o vídeo fica como está.")
    return rows, [(s["thumb"], f"{'🔴 ' if s['found'] else ''}#{s['id']}") for s in scenes], msg


def step_sw_pick(pdir, ids):
    _sw_need(pdir)
    return _sw_pick(pdir, ids)


def step_sw_remember(pdir, ids, name):
    proj = _sw_need(pdir)
    mine = [p for p in proj["people"] if p["id"] in (ids or [])]
    if len(mine) != 1:
        raise gr.Error("Marque só uma pessoa para guardar.")
    if not (name or "").strip():
        raise gr.Error("Escreva um nome, para você saber quem é na lista.")
    try:
        swap.remember(swap.vectors(swap.load_faces(Path(pdir) / "cenas"), mine, 12), name.strip()[:60], SW_BOOK)
    except (swap.SwapError, ugc.UgcError) as err:
        raise gr.Error(str(err))
    return "", sw_book(), f"⭐ Guardei **{name.strip()}**. Nos próximos vídeos ele já vem marcado para sair."


def sw_book():
    return gr.update(choices=[(k["name"], str(k["file"])) for k in swap.known(SW_BOOK)], value=[])


def step_sw_forget(files):
    for f in files or []:
        f = Path(f)
        if f.parent.resolve() == SW_BOOK.resolve():
            f.unlink(missing_ok=True)
    return sw_book()


def _sw_blocks(proj, table, join=True) -> list[dict]:
    """Só as cenas marcadas. Vizinhas curtas são juntadas."""
    rows = table.values.tolist() if hasattr(table, "values") else (table or [])
    on = {int(r[0]): str(r[4] or "").strip() for r in rows if r and str(r[1]).lower() in ("true", "1", "1.0")}
    fps, out = proj["info"]["fps"], []
    for s in proj["shots"]:
        if s["id"] not in on:
            continue
        last = out[-1] if out else None
        if join and last and s["f0"] - last["f1"] <= 1 and last["f1"] - last["f0"] < SW_BLOCK * fps:
            last["f1"] = s["f1"]
        else:
            out.append({"id": s["id"], "f0": s["f0"], "f1": s["f1"], "query": on[s["id"]]})
    return out


@one_at_a_time
def step_sw_video(pdir, table, how, query, own, progress=gr.Progress()):
    proj = _sw_need(pdir)
    info, folder, video = media.VideoInfo(**proj["info"]), Path(pdir) / "cenas", Path(pdir) / proj["video"]
    items = _sw_blocks(proj, table, how != SW_BLUR)
    if not items:
        raise gr.Error("Marque “troca” em pelo menos uma cena.")
    if how == SW_OWN:
        own = [f for f in (own or []) if f]
        if not own:
            raise gr.Error("Envie as fotos ou vídeos que vão entrar no lugar.")
        for k, i in enumerate(items):
            i.update(how="cobrir", file=own[k % len(own)])
    elif how == SW_BLUR:
        for i in items:
            i["how"] = "desfocar"
    else:
        if not stock.key():
            raise gr.Error("Conecte a chave grátis do Pixabay, aqui ao lado.")
        used = set(proj["stock_used"])          # gerar de novo traz outras cenas
        try:
            for k, i in enumerate(items):
                q = (query or "").strip() or i["query"] or SW_IDEAS[k % len(SW_IDEAS)]
                progress(0.3 * k / len(items), desc=f"Buscando a cena {k + 1} de {len(items)}: {q}")
                secs, ratio = (i["f1"] - i["f0"]) / info.fps, info.width / max(info.height, 1)
                v = stock.pick(stock.search(q, ratio, "pt"), secs, used) or stock.pick(stock.search(SW_IDEAS[k % len(SW_IDEAS)], ratio, "pt"), secs, used)
                if not v:
                    raise gr.Error(f"Acabaram as cenas para “{q}”. Escreva outra busca.")
                used.add(v["id"])
                f = folder / f"pixabay_{v['id']}.mp4"
                i.update(how="cobrir", file=str(f if f.exists() else stock.download(v, info.height, f)))
        except stock.StockError as err:
            raise gr.Error(str(err))
        proj["stock_used"] = sorted(used)
        save(pdir, proj)
    out = Path(pdir) / f"{Path(pdir).name}_final.mp4"
    try:
        faces = swap.load_faces(folder)
        refs = swap.vectors(faces, [p for p in proj["people"] if p["id"] in proj["picked"]])
        if proj["refs"]:
            refs = np.concatenate([refs, swap._refs(*swap._models(), [Path(r) for r in proj["refs"]])])
        if how == SW_BLUR and not len(refs):
            raise gr.Error("Para desfocar, marque a pessoa em “Quem tem que sair?”.")
        swap.render(video, info, items, refs, out, folder, progress)
    except (swap.SwapError, ugc.UgcError, RuntimeError) as err:
        raise gr.Error(str(err), duration=None)
    msg = (f"✅ Pronto: {len(items)} trecho(s) trocado(s), {sum(i['f1'] - i['f0'] for i in items) / info.fps:.0f} s no total. O som é o original. "
           f"Salvo em:\n`{out}`")
    if how == SW_STOCK:
        msg += "\n\n🔁 Não gostou das cenas? Clique em gerar de novo: ele traz outras."
    return str(out), str(out), msg + "\n\n👂 A pessoa saiu da imagem, mas a fala continua. Confira se o texto ainda fala dela."


def sw_to_translate(f):
    if not f:
        raise gr.Error("Gere o vídeo primeiro.")
    gr.Info("Pronto. Abra a aba 🌍 Traduzir vídeo.")
    return f


# ------------------------------------------------------------------ filtro de falha

GL_FREE = "Escolher a área"
GL_CLIPS = Path(tempfile.gettempdir()) / "rygen_previas"


def _gl_area(area, x, y, w, h):
    if area != GL_FREE:
        return glitch.AREAS[area]
    box = ((x - w / 2) / 100, (y - h / 2) / 100, (x + w / 2) / 100, (y + h / 2) / 100)
    return tuple(min(max(v, 0.0), 1.0) for v in box)


def gl_load(video_file):
    """Ajusta as barras de tempo ao tamanho do vídeo."""
    if not video_file:
        return gr.update(), gr.update(), [], *_gl_list([])
    d = round(media.probe(video_file).duration, 1)
    if d < 0.2:
        raise gr.Error("Não consegui ler esse vídeo: ele está vazio, incompleto ou é uma imagem. Baixe de novo ou tente em mp4.")
    return gr.update(maximum=d, value=0), gr.update(maximum=d, value=min(2.0, d)), [], *_gl_list([])


def _gl_part(kind, force, t0, t1, area, x, y, w, h):
    return {"t0": t0, "t1": t1, "kind": kind, "force": force / 100, "area": _gl_area(area, x, y, w, h), "where": area,
            "soft": area == GL_FREE}


def gl_frame(video_file, t, kind, force, area, x, y, w, h):
    """Enquanto a barra anda: a imagem daquele instante, já com o filtro."""
    if not video_file:
        return gr.update(), gr.update()
    try:
        fr = glitch.frame_at(Path(video_file), media.probe(video_file), t)
    except (glitch.GlitchError, RuntimeError, OSError):
        return gr.update(), gr.update()
    part = _gl_part(kind, force, 0, 1e9, area, x, y, w, h)
    return gr.update(value=glitch.apply(fr, t, [part])[..., ::-1], visible=True, label=f"Imagem em {fmt_t(t)}"), gr.update(visible=False)


def gl_clip(video_file, parts, kind, force, t0, t1, area, x, y, w, h):
    """Quando a barra para: um vídeo curto do trecho, com o filtro."""
    if not video_file:
        return gr.update(visible=False), gr.update(value=None, visible=True)
    t1 = max(t1, t0 + 0.3)
    now = _gl_part(kind, force, t0, t1, area, x, y, w, h)
    others = [p for p in parts if (p["t0"], p["t1"]) != (t0, t1)]
    GL_CLIPS.mkdir(parents=True, exist_ok=True)
    for old in sorted(GL_CLIPS.glob("*.mp4"), key=lambda f: f.stat().st_mtime)[:-5]:
        old.unlink(missing_ok=True)
    try:
        out = glitch.clip(Path(video_file), media.probe(video_file), [*others, now], t0, t1, GL_CLIPS / f"previa_{time.time_ns()}.mp4")
    except (glitch.GlitchError, RuntimeError, OSError) as err:
        raise gr.Error(str(err))
    cut = " (só os 8 primeiros segundos)" if t1 - t0 > 8 else ""
    return gr.update(visible=False), gr.update(value=str(out), visible=True, label=f"Prévia de {fmt_t(t0)} a {fmt_t(t1)}{cut}")


def _gl_list(parts):
    """O que aparece na tela depois de mexer nos trechos: lista, opções de tirar e o texto do botão."""
    if parts:
        text = f"**{len(parts)} trecho(s) no vídeo:**\n" + "\n".join(
            f"{k}. **{fmt_t(p['t0'])} a {fmt_t(p['t1'])}** · {p['kind']} · {p['force']:.0%} · {p['where']}" for k, p in enumerate(parts, 1))
    else:
        text = "Nenhum trecho adicionado ainda. Ajuste as barras e clique em **➕ Adicionar este trecho**, quantas vezes quiser."
    ch = [(f"{k} · {fmt_t(p['t0'])} a {fmt_t(p['t1'])}", k) for k, p in enumerate(parts, 1)]
    return (text, gr.update(choices=ch, value=[], visible=bool(parts)), gr.update(visible=bool(parts)),
            f"Gerar vídeo com {len(parts)} trecho(s)" if parts else "Gerar vídeo com o trecho das barras")


def _gl_check(video_file, t0, t1):
    if not video_file:
        raise gr.Error("Envie o vídeo.")
    if t1 - t0 < 0.1:
        raise gr.Error("O fim precisa ser depois do começo.")


def gl_add(video_file, parts, kind, force, t0, t1, area, x, y, w, h):
    _gl_check(video_file, t0, t1)
    if any(p["t0"] < t1 and t0 < p["t1"] and p["where"] == area != GL_FREE for p in parts):
        raise gr.Error("Já existe um filtro nesse pedaço. Mude o começo e o fim, ou tire o outro antes.")
    parts = sorted([*parts, _gl_part(kind, force, t0, t1, area, x, y, w, h)], key=lambda p: p["t0"])
    # as barras já pulam para a frente, prontas para o próximo trecho
    total, size = round(media.probe(video_file).duration, 1), t1 - t0
    a = round(min(t1 + max(size, 2), max(total - size, 0)), 1)
    gr.Info(f"Trecho adicionado. Já são {len(parts)}. As barras foram para o próximo.")
    return parts, *_gl_list(parts), a, round(min(a + size, total), 1)


def gl_spread(video_file, parts, times, kind, force, t0, t1, area, x, y, w, h):
    """Repete o trecho das barras em pontos espalhados do começo ao fim do vídeo."""
    _gl_check(video_file, t0, t1)
    total, size = media.probe(video_file).duration, t1 - t0
    room = total - size - t0
    times = min(int(times), max(int(room / (size + 0.5)), 1))
    new = []
    for k in range(times):
        a = round(t0 + room * k / times, 1)
        if not any(p["t0"] < a + size and a < p["t1"] for p in parts):
            new.append(_gl_part(kind, force, a, round(a + size, 1), area, x, y, w, h))
    if not new:
        raise gr.Error("Não sobrou espaço livre no vídeo para esses trechos.")
    parts = sorted([*parts, *new], key=lambda p: p["t0"])
    gr.Info(f"{len(new)} trecho(s) espalhados pelo vídeo.")
    return parts, *_gl_list(parts)


GL_FACE, GL_SCENE = "Só no rosto", "Na cena inteira"


@one_at_a_time
def gl_person(video_file, photos, where, parts, kind, force, progress=gr.Progress()):
    """Acha a pessoa da foto e põe o filtro em todas as partes em que ela aparece."""
    if not video_file:
        raise gr.Error("Envie o vídeo.")
    photos = [Path(p) for p in photos or [] if p]
    if not photos:
        raise gr.Error("Envie a foto da pessoa.")
    src = Path(video_file)
    folder = captions.CACHE / f"{captions.file_key(src)}_rostos"
    folder.mkdir(parents=True, exist_ok=True)
    info = media.probe(src)
    try:
        runs = glitch.follow(src, info, photos, folder, progress)
    except (swap.SwapError, ugc.UgcError) as err:
        raise gr.Error(str(err))
    if not runs:
        raise gr.Error("Não achei essa pessoa no vídeo. Tente outra foto: de frente, nítida e só com ela.")
    name = f"pessoa da foto, {'no rosto' if where == GL_FACE else 'cena inteira'}"
    new = [{"t0": round(a, 3), "t1": round(b, 3), "kind": kind, "force": force / 100, "area": (0, 0, 1, 1), "where": name, "boxes": f,
            "whole": where == GL_SCENE} for a, b, f in runs]
    parts = sorted([*[p for p in parts if not (p.get("boxes") == runs[0][2])], *new], key=lambda p: p["t0"])
    first = max(new, key=lambda p: p["t1"] - p["t0"])
    GL_CLIPS.mkdir(parents=True, exist_ok=True)
    out = glitch.clip(src, info, parts, first["t0"], first["t1"], GL_CLIPS / f"previa_{time.time_ns()}.mp4")
    gr.Info(f"Achei a pessoa em {len(new)} parte(s), {sum(b - a for a, b, _ in runs):.0f} segundos no total. Confira a prévia.")
    return (parts, *_gl_list(parts), gr.update(visible=False),
            gr.update(value=str(out), visible=True, label=f"Prévia de {fmt_t(first['t0'])} a {fmt_t(first['t1'])}"))


def gl_drop(parts, ks):
    parts = [p for i, p in enumerate(parts, 1) if i not in (ks or [])]
    return parts, *_gl_list(parts)


@one_at_a_time
def step_gl_video(video_file, parts, kind, force, t0, t1, area, x, y, w, h, noise, progress=gr.Progress()):
    if not video_file:
        raise gr.Error("Envie o vídeo.")
    if not parts:            # quem não clicou em Adicionar quer o que está na tela
        _gl_check(video_file, t0, t1)
        parts = [_gl_part(kind, force, t0, t1, area, x, y, w, h)]
    src = Path(video_file)
    pdir = PROJECTS / f"filtro_{re.sub(r'[^A-Za-z0-9_-]+', '_', src.stem)[:40]}_{time.strftime('%Y%m%d-%H%M%S')}"
    pdir.mkdir(parents=True)
    info = media.probe(src)
    parts = [{**p, "t1": min(p["t1"], info.duration) if p["t1"] < info.duration - 0.15 else info.duration + 1} for p in parts]
    out = pdir / f"{pdir.name}_final.mp4"
    try:
        glitch.render(src, info, parts, out, noise, pdir, progress)
    except (glitch.GlitchError, RuntimeError) as err:
        raise gr.Error(str(err), duration=None)
    return str(out), str(out), f"✅ Pronto: {len(parts)} trecho(s) com filtro. O resto do vídeo ficou igual. Salvo em:\n`{out}`"


# ------------------------------------------------------------------ histórico

HS_ALL = "Tudo"
HS_HEADERS = ["#", "quando", "o que foi feito", "vídeo", "tamanho"]


def _hs_kind(d: Path, f: Path) -> str:
    try:
        p = load(str(d))
    except (OSError, ValueError):
        p = {}
    if re.search(r"_gancho\d+$", f.stem):
        return "Recriar anúncio (gancho)"
    if d.name.startswith("ugc_"):
        return "Criar UGC"
    if d.name.startswith("filtro_"):
        return "Filtro de falha"
    if p.get("swap"):
        return "Trocar pessoa"
    if p.get("recreate"):
        return "Recriar anúncio"
    if f.name == "video_som_limpo.mp4":
        return "Som consertado"
    if p.get("target_lang"):
        return f"Tradução → {LANG_NAMES.get(p['target_lang'], p['target_lang'])}"
    return "Correção de fala"


def hs_items() -> list[dict]:
    """Todos os vídeos prontos da pasta de projetos, do mais novo para o mais antigo."""
    out = []
    for d in PROJECTS.iterdir():
        if not d.is_dir() or d.name.startswith("_"):
            continue
        for f in d.glob("*.mp4"):
            if f.stem.startswith(d.name) or f.name == "video_som_limpo.mp4":
                st = f.stat()
                if st.st_size:
                    out.append({"file": str(f), "at": st.st_mtime, "size": st.st_size, "kind": _hs_kind(d, f),
                                "name": re.sub(r"^(ugc|filtro|pessoa)_(?=.)|_\d{8}-\d{6}$", "", d.name) or d.name})
    return sorted(out, key=lambda i: -i["at"])


def hs_list(kind=HS_ALL, text=""):
    items = hs_items()
    kinds = sorted({i["kind"].split(" →")[0].split(" (")[0] for i in items})
    text = (text or "").strip().lower()
    show = [i for i in items if (not kind or kind == HS_ALL or i["kind"].startswith(kind)) and (text in i["name"].lower() or text in i["kind"].lower())]
    rows = [[k, time.strftime("%d/%m/%Y %H:%M", time.localtime(i["at"])), i["kind"], i["name"], f"{i['size'] / 1e6:.0f} MB"] for k, i in enumerate(show, 1)]
    msg = f"**{len(show)} vídeo(s).** Clique numa linha para assistir e baixar." if show else "Nenhum vídeo encontrado."
    return rows, [i["file"] for i in show], gr.update(choices=[HS_ALL, *kinds], value=kind if kind in kinds else HS_ALL), msg


def hs_pick(files, evt: gr.SelectData):
    try:
        k = int(evt.row_value[0])
        f = files[k - 1]
    except (TypeError, ValueError, IndexError):
        return gr.update(), gr.update(), "Clique numa linha da lista."
    if not Path(f).exists():
        return None, None, "Esse vídeo não está mais na pasta. Clique em **🔄 Atualizar**."
    return f, f, f"**#{k}** · salvo em:\n`{f}`"


def open_projects_folder():
    try:
        os.startfile(str(PROJECTS))  # type: ignore[attr-defined]
    except Exception:
        webbrowser.open(PROJECTS.as_uri())


# ------------------------------------------------------------------ interface

CSS = """
thead th .header.text { white-space: nowrap !important; }
#titulo h1 {margin-bottom: 0}
.passo {border-left: 4px solid #f97316; padding-left: 10px}
"""

CAPS0, STYLE0 = last_style()

with gr.Blocks(title="Rygen") as demo:
    cap_style = gr.State(STYLE0)
    pdir = gr.State(None)
    gr.Markdown("# 🎙️ Rygen\nTraduza vídeos com voz parecida, sotaque nativo e legendas novas, corrija o que você falou errado ou crie vídeos UGC com uma foto.",
                elem_id="titulo")

    with gr.Accordion("⚡ Desempenho", open=False):
        pw_mode = gr.Radio([power.FAST, power.LIGHT], value=power.mode(), show_label=False,
                           info="Nos dois modos a qualidade é a mesma e o que você abrir passa na frente. O leve demora mais.")
        pw_old = gr.Checkbox(label="Mostrar também as abas antigas (1 a 5), para corrigir uma fala passo a passo")
    with gr.Tab("🌍 Traduzir vídeo"):
        with gr.Row():
            with gr.Column():
                tr_video = gr.File(label="Vídeo", file_types=["video"])
                tr_lang = gr.Dropdown(list(LANGS), value=None, label="Traduzir para (escolha um idioma diferente do vídeo)")
                tr_voice = gr.Radio([V_TIMBRE, V_NATIVE, V_CLONE], value=V_TIMBRE, label="Voz")
                tr_kind = gr.Radio([K_AUTO, *KINDS], value=K_AUTO, label="A pessoa do vídeo tem voz…", info="Com mais de uma pessoa, vale para quem fala mais")
                tr_people = gr.Dropdown(list(PEOPLE), value=list(PEOPLE)[0], label="Quantas pessoas falam",
                                        info="Cada pessoa ganha uma voz diferente. Se ele errar a conta, diga quantas são")
                tr_pick = gr.Dropdown([("Automática (tom mais próximo do original)", AUTO_VOICE)], value=AUTO_VOICE, label="Qual voz",
                                      info="Escolha o idioma e se a voz é feminina ou masculina para ver as opções")
                tr_sample = gr.Audio(label="Amostra", type="filepath", interactive=False, visible=False, autoplay=True)
                with gr.Accordion("🎙️ Usar a voz de um áudio meu (opcional)", open=False):
                    gr.Markdown("Envie ou grave **6 a 30 segundos** de uma pessoa falando, sem música. O vídeo sai com essa voz "
                                "no lugar da original. Vale para as opções **timbre** e **clonar**.")
                    tr_vfile = gr.Audio(label="Áudio com a voz", type="filepath", sources=["upload", "microphone"])
                tr_caps = gr.Radio(list(CAPS), value=CAPS0, label="Legendas no novo idioma")
                with gr.Accordion("🎵 Som de fundo e música", open=True):
                    sd_back = gr.Radio([SOUND_KEEP, SOUND_OFF], value=SOUND_KEEP, label="Som que já existe no vídeo")
                    with gr.Row():
                        sd_track = gr.Dropdown([NO_MUSIC, *music.tracks()], value="", label="Pôr uma música", scale=2)
                        sd_vol = gr.Slider(5, 100, value=30, step=5, label="Volume da música (%)", scale=2)
                    sd_play = gr.Audio(label="Ouvir a música", type="filepath", interactive=False, visible=False)
                    with gr.Accordion("Buscar mais músicas grátis ou usar uma minha", open=False):
                        gr.Markdown("A busca só mostra músicas **CC0**: uso comercial liberado, sem dar crédito. Não precisa de chave.")
                        with gr.Row():
                            sd_query = gr.Dropdown(list(music.MOODS), value=None, allow_custom_value=True, label="Tipo de música", info="Ou escreva em inglês (umas 10 buscas por dia)", scale=2)
                            btn_sd_find = gr.Button("🔎 Buscar", scale=1)
                        sd_found = gr.State([])
                        sd_hits = gr.Dropdown([], label="Achadas (clique para ouvir)")
                        sd_hear = gr.Audio(label="Ouvir", type="filepath", interactive=False)
                        btn_sd_keep = gr.Button("⭐ Usar esta e guardar na lista")
                        sd_own = gr.Audio(label="Ou envie uma música sua", type="filepath", sources=["upload"])
                        btn_sd_own = gr.Button("Usar a minha música")
                    btn_sound = gr.Button("🎵 Trocar só o som do vídeo pronto")
                tr_ok = gr.Checkbox(label="As vozes e a imagem são minhas ou as pessoas autorizaram o uso")
                with gr.Row():
                    btn_text = gr.Button("1) Traduzir texto", variant="primary")
                    btn_audio = gr.Button("2) Ouvir os áudios", variant="primary")
                    btn_video = gr.Button("3) Gerar vídeo", variant="primary")
                btn_all = gr.Button("✨ Fazer tudo em 1 clique (traduz, revisa, dubla e legenda)")
            with gr.Column():
                tr_status = gr.Markdown()
                tr_out = gr.Video(label="Vídeo traduzido", interactive=False)
                tr_file = gr.File(label="Baixar", interactive=False)
        with gr.Accordion("📋 Fila: vários vídeos de uma vez", open=True):
            gr.Markdown("Escolha as opções acima, jogue todos os vídeos aqui e clique em **Pôr na fila**. Ele faz um por um, e dá para pôr mais enquanto "
                        "trabalha. Cada vídeo guarda as opções do momento em que entrou na fila.")
            with gr.Row():
                with gr.Column(scale=1):
                    fq_files = gr.File(label="Vídeos", file_types=["video"], file_count="multiple", height=160)
                    btn_fq = gr.Button("➕ Pôr na fila", variant="primary")
                    with gr.Row():
                        btn_fq_go = gr.Button("▶️ Continuar a fila", size="sm")
                        btn_fq_stop = gr.Button("⏸️ Parar depois deste", size="sm")
                    btn_fq_again = gr.Button("🔁 Tentar de novo os que deram erro", size="sm")
                with gr.Column(scale=2):
                    fq_text = gr.Markdown("Fila vazia.")
                    fq_table = gr.Dataframe(headers=FILA_HEAD, datatype=["number", "str", "str", "str"], interactive=False, wrap=True, show_label=False)
                    with gr.Row():
                        fq_sel = gr.Dropdown([], multiselect=True, label="Tirar da lista", scale=3)
                        btn_fq_del = gr.Button("🗑️ Tirar", scale=1)
            with gr.Row():
                fq_video = gr.Video(label="Vídeo escolhido na lista", interactive=False, height=360)
                fq_file = gr.File(label="Baixar", interactive=False)
            fq_seen, fq_clock = gr.State(None), gr.Timer(3)
        with gr.Accordion("👥 Vozes de cada pessoa", open=True, visible=False) as cast_box:
            gr.Markdown("Ouça como cada uma fala no original. A **pessoa 1** usa a voz escolhida lá em cima. Se uma frase ficou com a pessoa errada, "
                        "mude o número na coluna **quem fala** da tabela. Depois clique em **3) Gerar vídeo**.")
            cast_rows, cast_picks = [], []
            for _k in range(1, CAST_MAX + 1):
                with gr.Row(visible=False) as _row:
                    _a = gr.Audio(type="filepath", interactive=False, scale=2)
                    cast_rows += [_row, _a]
                    if _k > 1:
                        _d = gr.Dropdown([], label=f"Voz nova da pessoa {_k}", scale=2)
                        cast_rows.append(_d)
                        cast_picks.append((_k, _d))
        with gr.Accordion("🎨 Estilo das legendas", open=True):
            with gr.Row():
                with gr.Column(scale=3):
                    st_gallery = gr.Gallery(style_gallery(), columns=4, height="auto", allow_preview=False, show_label=False,
                                            interactive=False)
                    st_name = gr.Markdown(f"Estilo escolhido: **{STYLE0['preset']}**")
                    st_preset = gr.State(STYLE0["preset"])
                    _c = style_controls(STYLE0)
                    with gr.Row():
                        st_font = gr.Dropdown(list(styles.FONTS), value=_c[0], label="Fonte")
                        st_words = gr.Dropdown(list(styles.WORDS), value=_c[5], label="Palavras por vez")
                        st_pos = gr.Dropdown(list(styles.POSITIONS), value=_c[6], label="Posição",
                                             info="Com legenda antiga na imagem, a nova fica por cima dela")
                    with gr.Row():
                        st_color = gr.ColorPicker(value=_c[1], label="Cor da letra")
                        st_active = gr.ColorPicker(value=_c[2], label="Cor da palavra falada")
                    with gr.Row():
                        st_size = gr.Slider(60, 200, value=_c[3], step=5, label="Tamanho (%)")
                        st_upper = gr.Checkbox(value=_c[4], label="TUDO MAIÚSCULO")
                with gr.Column(scale=2):
                    st_preview = gr.Image(label="Prévia (no vídeo final, a legenda antiga some)", interactive=False, height=520, format="png")
                    btn_caps = gr.Button("💬 Refazer só as legendas do vídeo pronto", variant="primary")
        with gr.Accordion("📂 Abrir um vídeo que já traduzi", open=False):
            with gr.Row():
                done_list = gr.Dropdown(done_projects(), label="Vídeos prontos", scale=4)
                btn_done = gr.Button("Abrir", scale=1)
        tr_review = gr.Dataframe(headers=REVIEW_HEADERS, datatype=["number", "number", "str", "str", "str", "str"], interactive=True,
                                 wrap=True, label="Tradução revisada pela IA", column_widths=["5%", "8%", "25%", "25%", "20%", "17%"])
        with gr.Accordion("🎧 Ouvir e escolher os áudios", open=False) as au_box:
            gr.Markdown("Clique em **2) Ouvir os áudios** para gerar as vozes sem montar o vídeo. O que estiver escolhido aqui é o "
                        "que entra no vídeo.")
            au_all = gr.Audio(label="Todas as frases seguidas", type="filepath", interactive=False)
            with gr.Row():
                btn_prev = gr.Button("◀ Anterior", scale=1)
                au_phrase = gr.Dropdown([], label="Frase", scale=6)
                btn_next = gr.Button("Próxima ▶", scale=1)
            au_text = gr.Markdown()
            with gr.Row():
                with gr.Column():
                    au_before = gr.Audio(label="Original", type="filepath", interactive=False)
                with gr.Column():
                    au_now = gr.Audio(label="Áudio escolhido para o vídeo", type="filepath", interactive=False)
                    au_ver = gr.Radio([], label="Versões desta frase (clique para usar)")
            with gr.Row():
                with gr.Column():
                    au_src = gr.Dropdown([], label="Fazer outra versão com a voz")
                    btn_ver = gr.Button("🔁 Gerar outra versão desta frase")
                with gr.Column():
                    au_own = gr.Audio(label="…ou use a sua gravação nesta frase", type="filepath", sources=["upload", "microphone"])
                    btn_own = gr.Button("Usar esta gravação")
        with gr.Accordion("Opcional: usar outra IA na tradução (ChatGPT, Gemini, Claude…)", open=False):
            gr.Markdown("Copie o texto da esquerda, cole na IA e traga a resposta para a direita.")
            with gr.Row():
                tr_prompt = gr.Textbox(label="Copie isto", lines=8, interactive=False, buttons=["copy"])
                tr_pasted = gr.Textbox(label="Cole aqui a resposta", lines=8)
            btn_ai = gr.Button("Usar esta tradução")

    with gr.Tab("🎬 Criar UGC"):
        gr.Markdown("Transforme uma **foto** e um **texto** numa pessoa falando para a câmera. A voz e a montagem são feitas no "
                    "seu PC. A foto e a voz vão para uma página pública do Hugging Face (Vidu S3 ou SoulX-FlashHead), que gera a pessoa falando.")
        ug_dir = gr.State(None)
        with gr.Row():
            with gr.Column():
                ug_photo = gr.Image(label="Foto da pessoa (nítida, da cintura para cima, com as mãos aparecendo)", type="filepath",
                                    sources=["upload", "clipboard"], height=300)
                ug_text = gr.Textbox(label="O que a pessoa vai falar (ou o roteiro inteiro)", lines=5,
                                     info="Pode colar uma tabela Tempo | Cena | Fala: só a fala é lida. Para pedir um gesto, use colchetes.",
                                     placeholder="Ex.: [mostra as palmas] Você sabia que dá para organizar a semana em cinco minutos?")
                with gr.Row():
                    ug_lang = gr.Dropdown(UGC_LANGS, value="Português", label="Idioma do texto")
                    _v = ugc_voices("Português")[0]
                    ug_voice = gr.Dropdown(_v["choices"], value=_v["value"], label="Voz")
                ug_sample = gr.Audio(label="Amostra", type="filepath", interactive=False, visible=False, autoplay=True)
                with gr.Accordion("🎙️ Usar a minha gravação no lugar do texto (opcional)", open=False):
                    ug_own = gr.Audio(label="Áudio com a fala completa", type="filepath", sources=["upload", "microphone"])
                btn_ug_voice = gr.Button("1) Ouvir a voz", variant="primary")
                ug_audio = gr.Audio(label="Voz pronta", type="filepath", interactive=False)
                with gr.Row():
                    ug_fmt = gr.Dropdown(list(ugc.SIZES), value=list(ugc.SIZES)[0], label="Formato")
                    ug_quality = gr.Dropdown(list(ugc.QUALITY), value=list(ugc.QUALITY)[0], label="Movimento")
                    ug_caps = gr.Dropdown([NO_CAPS, *styles.PRESETS], value="Viral", label="Estilo da legenda")
                ug_cam = gr.Checkbox(value=True, label="Câmera viva: zoom leve a cada corte (só no modo rosto)")
                gr.Markdown("⚠️ **Corpo e mãos** usa o **Vidu S3**. A licença permite uso comercial, menos nos **Estados Unidos, União "
                            "Europeia, Reino Unido e Coreia do Sul**. Para anúncio nesses lugares, use **Só o rosto**.")
                ug_ok = gr.Checkbox(label="A pessoa da foto sou eu, foi inventada por IA ou autorizou ESTE vídeo com ESTA fala, e posso usar a voz")
                btn_ug_video = gr.Button("2) Criar vídeo", variant="primary")
            with gr.Column():
                ug_status = gr.Markdown()
                ug_out = gr.Video(label="Vídeo UGC", interactive=False)
                ug_file = gr.File(label="Baixar", interactive=False)
                gr.Markdown("ℹ️ **Em anúncio, use a pessoa como apresentadora.** Depoimento de cliente (“eu usei e funcionou”) só vale "
                            "com cliente de verdade: com pessoa inventada é propaganda enganosa e pode derrubar a sua conta.")
                with gr.Accordion("🔑 Conta grátis do Hugging Face (aumenta a cota)", open=True):
                    ug_acc = gr.Markdown()
                    gr.Markdown("1. Crie a conta em [huggingface.co/join](https://huggingface.co/join).\n"
                                "2. Abra [Access Tokens](https://huggingface.co/settings/tokens), clique em **Create new token** e "
                                "escolha o tipo **Read**.\n3. Cole a chave aqui. Ela fica só neste PC. Não mande para ninguém.")
                    ug_token = gr.Textbox(label="Chave (começa com hf_)", type="password")
                    btn_ug_token = gr.Button("Conectar")
                with gr.Accordion("📂 Continuar um UGC que já comecei", open=False):
                    ug_list = gr.Dropdown(ugc_projects(), value=None, label="Projetos UGC")
                    btn_ug_open = gr.Button("Abrir")

    with gr.Tab("♻️ Recriar anúncio"):
        gr.Markdown("Envie um anúncio. O Rygen marca as **falas agressivas** e troca só elas por versões **fortes e verdadeiras**. O resto do vídeo "
                    "fica como está. Para ficar forte sem promessa falsa, a IA vende em cima dos **fatos** que você escrever.")
        rc_dir = gr.State(None)
        with gr.Row():
            with gr.Column():
                rc_video = gr.File(label="Vídeo do anúncio", file_types=["video"])
                rc_facts = gr.Textbox(label="O que é verdade sobre o produto", lines=5,
                                      info="Só escreva o que você consegue provar. É daqui que sai a força da oferta.",
                                      placeholder="Ex.: curso em vídeo com 12 aulas de 5 minutos; US$ 47 em pagamento único; acesso para sempre; "
                                                  "bônus: guia em PDF; garantia de 30 dias com devolução do dinheiro.")
                rc_level = gr.Radio(list(recreate.LEVELS), value=list(recreate.LEVELS)[0], label="Tom das falas novas")
                rc_mood = gr.Dropdown(list(recreate.STYLES), value="Direto", label="Jeito de falar")
                btn_rc_find = gr.Button("1) Achar o que é agressivo", variant="primary")
            with gr.Column():
                rc_status = gr.Markdown()
                rc_out = gr.Video(label="Anúncio recriado", interactive=False, height=460)
                rc_file = gr.File(label="Baixar", interactive=False, file_count="multiple")
        gr.Markdown("**Como ler a tabela:** marque **troca** nas falas que vão mudar e edite a **fala nova** (vazia = a fala é cortada). Em **cena por "
                    "cima**, descreva a imagem que cobre a fala (vazia = fica a imagem atual). Em **por quê**, 🖼️ é problema na imagem. "
                    "O Rygen não lê o **texto escrito na imagem**, como “suaviza suas rugas”: confira você e cubra com uma cena.")
        rc_table = gr.Dataframe(headers=RC_HEADERS, datatype=["number", "bool", "str", "str", "str", "str", "str"], interactive=True, wrap=True,
                                label="Falas do anúncio", column_widths=["5%", "8%", "20%", "22%", "15%", "15%", "15%"])
        with gr.Row():
            with gr.Column():
                rc_voice = gr.Radio([V_CLONE, V_TIMBRE, V_NATIVE], value=V_CLONE, label="Voz das falas novas",
                                    info="Clonar combina mais com as falas que ficaram")
                rc_kind = gr.Radio(list(KINDS), value=None, label="A pessoa do vídeo tem voz… (não precisa para clonar)")
                rc_pick = gr.Dropdown([("Automática (tom mais próximo do original)", AUTO_VOICE)], value=AUTO_VOICE, label="Qual voz", visible=False)
                with gr.Accordion("🎙️ Usar a voz de um áudio meu (opcional)", open=False):
                    rc_vfile = gr.Audio(label="Áudio com a voz (6 a 30 segundos)", type="filepath", sources=["upload", "microphone"])
                with gr.Row():
                    rc_caps = gr.Radio(list(CAPS), value=CAPS0, label="Legendas")
                    rc_style = gr.Dropdown(list(styles.PRESETS), value="Viral", label="Estilo da legenda")
                rc_ok = gr.Checkbox(label="O vídeo é meu, ou quem aparece autorizou estas falas novas com a voz e a imagem")
                rc_true = gr.Checkbox(label="O que ficou no anúncio é verdade e eu consigo provar")
                with gr.Row():
                    btn_rc_voice = gr.Button("2) Ouvir as falas novas", variant="primary")
                    btn_rc_video = gr.Button("3) Gerar vídeo", variant="primary")
                rc_audio = gr.Audio(label="Falas novas", type="filepath", interactive=False)
                with gr.Row():
                    rc_say = gr.Dropdown([], label="Não gostou de uma?", scale=3)
                    btn_rc_again = gr.Button("🔁 Gerar de novo", scale=1)
            with gr.Column():
                with gr.Accordion("🎞️ Cenas por cima das falas trocadas", open=True):
                    gr.Markdown("A cena esconde a boca, que não acompanha a fala nova, e tira do vídeo a imagem que reprova (**🖼️** na tabela). "
                                "O texto da cena é o que o Rygen procura.")
                    btn_rc_stock = gr.Button("🔎 Buscar cenas prontas para tudo (grátis)", variant="primary")
                    rc_stock = gr.Markdown(rc_stock_status())
                    with gr.Accordion("🔑 Conectar o Pixabay (uma vez só)", open=not stock.key()):
                        gr.Markdown("1. Crie a conta grátis em [pixabay.com](https://pixabay.com/accounts/register/) e entre nela.\n2. Abra "
                                    "[pixabay.com/api/docs](https://pixabay.com/api/docs/#api_search_videos). A chave aparece em verde, na linha **key**.\n"
                                    "3. Cole aqui. Ela fica só neste PC.")
                        rc_key = gr.Textbox(label="Chave do Pixabay", type="password")
                        btn_rc_key = gr.Button("Conectar")
                    gr.Markdown("Vídeos fornecidos por [Pixabay](https://pixabay.com). Não use a pessoa da cena como se fosse cliente ou recomendasse "
                                "o produto.")
                    gr.Markdown("**Ou crie com IA na nuvem** (usa a cota grátis do Hugging Face, conectada na aba **Criar UGC**):")
                    rc_mode = gr.Radio(list(RC_KINDS), value=list(RC_KINDS)[0], label="Tipo de cena")
                    btn_rc_scene = gr.Button("Criar as cenas da tabela")
                    with gr.Row():
                        rc_phrase = gr.Dropdown([], label="Fala")
                        rc_own = gr.File(label="Sua foto ou vídeo", file_types=["image", "video"], height=110)
                    btn_rc_other = gr.Button("🔁 Outra opção do Pixabay para esta fala")
                    with gr.Row():
                        btn_rc_own = gr.Button("Usar nesta fala")
                        btn_rc_none = gr.Button("Voltar à imagem original")
                    rc_gallery = gr.Gallery(label="Cenas prontas", columns=4, height="auto", interactive=False)
                with gr.Accordion("🪝 Testar aberturas (ganchos)", open=True):
                    gr.Markdown("Gera o mesmo anúncio com aberturas diferentes, para você testar qual prende mais.")
                    rc_hooks = gr.Textbox(label="Ganchos, um por linha", lines=3)
                    with gr.Row():
                        btn_rc_hooks = gr.Button("Sugerir 3 ganchos")
                        btn_rc_vers = gr.Button("Gerar um vídeo por gancho")
                with gr.Accordion("📂 Continuar um anúncio que já comecei", open=False):
                    rc_list = gr.Dropdown(rc_projects(), value=None, label="Anúncios")
                    btn_rc_open = gr.Button("Abrir")

    with gr.Tab("🙈 Trocar pessoa"):
        gr.Markdown("Envie o criativo: o Rygen acha **todas as pessoas** que aparecem e você marca quem tem que sair, como alguém famoso. Nas cenas dela entra "
                    "outra coisa, e o som continua o mesmo. **Vai traduzir também? Troque a pessoa primeiro**, no vídeo original, e traduza o resultado: "
                    "assim as legendas novas ficam por cima das cenas novas.")
        sw_dir = gr.State(None)
        with gr.Row():
            with gr.Column():
                sw_video = gr.File(label="Vídeo", file_types=["video"])
                btn_sw_find = gr.Button("1) Achar as pessoas", variant="primary")
                sw_faces = gr.Gallery(label="Pessoas do vídeo", columns=4, height="auto", interactive=False)
                sw_pick = gr.CheckboxGroup([], label="2) Quem tem que sair?", info="A mesma pessoa pode aparecer duas vezes, por causa do ângulo: marque as duas")
                with gr.Accordion("⭐ Lista de quem nunca pode aparecer", open=False):
                    gr.Markdown("Marque uma pessoa acima, dê um nome e guarde. Nos próximos vídeos ela já vem marcada sozinha. Fica só neste PC.")
                    with gr.Row():
                        sw_name = gr.Textbox(label="Nome", scale=3)
                        btn_sw_keep = gr.Button("Guardar", scale=1)
                    sw_list = gr.CheckboxGroup([(k["name"], str(k["file"])) for k in swap.known(SW_BOOK)], label="Guardadas")
                    btn_sw_forget = gr.Button("Apagar as marcadas da lista")
                with gr.Accordion("📷 Já tenho uma foto da pessoa (opcional)", open=False):
                    sw_photos = gr.File(label="Envie antes de clicar em 1). Duas ou três fotos acertam mais", file_types=["image"], file_count="multiple")
                sw_how = gr.Radio([SW_STOCK, SW_OWN, SW_BLUR], value=SW_STOCK, label="O que colocar no lugar")
                sw_query = gr.Textbox(label="Buscar a mesma coisa para todas as cenas (opcional)", placeholder="Ex.: spa · creme mãos · natureza",
                                      info="Vazio = usa a busca de cada linha da tabela")
                sw_own = gr.File(label="Suas fotos ou vídeos (entram na ordem e repetem se faltar)", file_types=["image", "video"],
                                 file_count="multiple", visible=False)
                with gr.Accordion("🔑 Conectar o Pixabay (uma vez só)", open=not stock.key()):
                    gr.Markdown("Entre na sua conta em [pixabay.com](https://pixabay.com), abra [pixabay.com/api/docs](https://pixabay.com/api/docs/) e copie a "
                                "chave. Se já conectou na aba **Recriar anúncio**, não precisa repetir.")
                    sw_key = gr.Textbox(label="Chave do Pixabay", type="password")
                    btn_sw_key = gr.Button("Conectar")
                    sw_stock = gr.Markdown(rc_stock_status())
                btn_sw_video = gr.Button("3) Gerar vídeo sem a pessoa", variant="primary")
            with gr.Column():
                sw_status = gr.Markdown()
                sw_out = gr.Video(label="Vídeo pronto", interactive=False, height=460)
                sw_file = gr.File(label="Baixar", interactive=False)
                btn_sw_tr = gr.Button("🌍 Mandar para a aba Traduzir vídeo")
        sw_table = gr.Dataframe(headers=SW_HEADERS, datatype=["number", "bool", "str", "str", "str"], interactive=True,
                                label="Cenas do vídeo")
        sw_gallery = gr.Gallery(label="Cenas (🔴 = a pessoa aparece)", columns=8, height="auto", interactive=False)
        gr.Markdown("Vídeos fornecidos por [Pixabay](https://pixabay.com). A pessoa que entrar no lugar não pode ser apresentada como cliente, nem como o "
                    "“antes e depois” do produto. As fotos ficam só neste PC.")

    with gr.Tab("📺 Filtro de falha"):
        gr.Markdown("Coloca efeito de falha (TV com defeito, cores separadas, distorção) só na parte do vídeo que você escolher. **Faça por último**, no vídeo "
                    "já traduzido: antes disso, o filtro atrapalha a leitura das legendas antigas.")
        gl_parts = gr.State([])
        with gr.Row():
            with gr.Column():
                gl_video = gr.File(label="Vídeo", file_types=["video"])
                gl_kind = gr.Dropdown(list(glitch.KINDS), value=list(glitch.KINDS)[0], label="Filtro")
                gl_force = gr.Slider(20, 200, value=100, step=5, label="Força (%)")
                with gr.Row():
                    gl_t0 = gr.Slider(0, 60, value=0, step=0.1, label="Começa em (segundos)")
                    gl_t1 = gr.Slider(0, 60, value=2, step=0.1, label="Termina em (segundos)")
                gl_area = gr.Dropdown([*glitch.AREAS, GL_FREE], value="Tela inteira", label="Onde na imagem")
                with gr.Row(visible=False) as gl_box:
                    gl_x = gr.Slider(0, 100, value=50, step=1, label="Centro: esquerda → direita (%)")
                    gl_y = gr.Slider(0, 100, value=40, step=1, label="Centro: cima → baixo (%)")
                    gl_w = gr.Slider(5, 100, value=50, step=1, label="Largura (%)")
                    gl_h = gr.Slider(5, 100, value=40, step=1, label="Altura (%)")
                btn_gl_add = gr.Button("➕ Adicionar este trecho", variant="primary")
                with gr.Row():
                    gl_times = gr.Slider(2, 15, value=4, step=1, label="Ou repita o mesmo trecho pelo vídeo: quantas vezes?", scale=2)
                    btn_gl_spread = gr.Button("🔀 Espalhar pelo vídeo", scale=1)
                with gr.Accordion("🔎 Achar uma pessoa sozinho e aplicar em todas as partes dela", open=True):
                    gr.Markdown("Envie a foto: o Rygen acha a pessoa no vídeo inteiro, segue o rosto e aplica o filtro escolhido acima. "
                                "Aqui o rosto fica **escondido de verdade**, com borrão por baixo da falha.")
                    gl_photos = gr.File(label="Foto da pessoa (2 ou 3 fotos acertam mais)", file_types=["image"], file_count="multiple", height=120)
                    gl_where = gr.Radio([GL_FACE, GL_SCENE], value=GL_FACE, label="Onde pôr o filtro")
                    btn_gl_person = gr.Button("Achar a pessoa e aplicar", variant="primary")
                gl_text = gr.Markdown(_gl_list([])[0])
                gl_del = gr.CheckboxGroup([], label="Marque para tirar", visible=False)
                btn_gl_del = gr.Button("🗑️ Tirar os marcados", visible=False)
                gl_noise = gr.Checkbox(label="Pôr som de estática baixinho nos trechos com filtro")
                btn_gl_make = gr.Button("Gerar vídeo com o trecho das barras", variant="primary")
            with gr.Column():
                gl_shot = gr.Image(label="Imagem", interactive=False, height=460, visible=False)
                gl_clip_out = gr.Video(label="Prévia do trecho", interactive=False, height=460, autoplay=True, loop=True)
                gr.Markdown("Arraste as barras para ver a imagem de cada instante. Quando você solta, a prévia toca o trecho com o filtro.")
                gl_status = gr.Markdown()
                gl_out = gr.Video(label="Vídeo pronto", interactive=False, height=460)
                gl_file = gr.File(label="Baixar", interactive=False)

    with gr.Tab("🕘 Histórico") as hs_tab:
        gr.Markdown("Tudo o que você já gerou, do mais novo para o mais antigo.")
        hs_files = gr.State([])
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Row():
                    hs_kind = gr.Dropdown([HS_ALL], value=HS_ALL, label="Mostrar")
                    hs_text = gr.Textbox(label="Procurar pelo nome")
                    btn_hs = gr.Button("🔄 Atualizar")
                hs_table = gr.Dataframe(headers=HS_HEADERS, datatype=["number", "str", "str", "str", "str"], interactive=False, label="Vídeos prontos",
                                        wrap=True, column_widths=["8%", "20%", "26%", "33%", "13%"], max_height=640)
            with gr.Column(scale=2):
                hs_msg = gr.Markdown()
                hs_video = gr.Video(label="Vídeo", interactive=False, height=460)
                hs_file = gr.File(label="Baixar", interactive=False)
                btn_hs_folder = gr.Button("📂 Abrir a pasta dos projetos")

    with gr.Tab("1 · Transcrever", visible=False) as old_tab1:
        with gr.Row():
            with gr.Column():
                video_in = gr.File(label="Seu vídeo (mp4, mov, mkv…)", file_types=["video"])
                whisper_size = gr.Dropdown(["small", "medium", "large-v3"], value="small",
                                           label="Precisão da transcrição",
                                           info="small = rápido · medium = melhor · large-v3 = o melhor, bem mais lento")
                video_lang = gr.Dropdown([AUTO, *LANGS], value=AUTO, label="Idioma falado no vídeo")
                btn_tr = gr.Button("Transcrever", variant="primary")
            status1 = gr.Markdown()

    with gr.Tab("2 · Corrigir texto", visible=False) as old_tab2:
        gr.Markdown("Edite o texto **do jeito que você queria ter falado** — troque, apague ou acrescente palavras. "
                    "Não precisa mexer na pontuação.", elem_classes="passo")
        original_box = gr.Textbox(label="Transcrição original (só leitura)", lines=4, interactive=False)
        edited_box = gr.Textbox(label="Texto corrigido", lines=10)
        with gr.Row():
            pause = gr.Slider(0.1, 0.5, value=0.18, step=0.02, label="Pausa mínima para cortar (s)",
                              info="Maior = regrava frases mais longas (mais natural); menor = trechos mais curtos")
            btn_find = gr.Button("Encontrar mudanças", variant="primary")
        edits_md = gr.Markdown()
        table = gr.Dataframe(headers=TABLE_HEADERS, datatype=["number", "number", "number", "str", "str", "str"],
                             interactive=True, label="Trechos que serão regravados (você pode ajustar o texto e o modo)",
                             wrap=True)
        gr.Markdown(MODE_HELP)
        with gr.Accordion("🎧 Trecho da sua voz usado para clonar", open=True):
            gr.Markdown("Escolhido automaticamente: fala contínua, sem ruído e longe dos erros. "
                        "Se tiver música ou barulho, troque o início/fim para um trecho mais limpo (6–15 s).")
            with gr.Row():
                ref_t0 = gr.Number(label="Início (s)")
                ref_t1 = gr.Number(label="Fim (s)")
                btn_ref = gr.Button("Usar este trecho")
            ref_text = gr.Textbox(label="O que você fala nesse trecho", interactive=False)
            ref_audio = gr.Audio(label="Ouvir", type="filepath", interactive=False)

    with gr.Tab("3 · Gerar voz", visible=False) as old_tab3:
        gr.Markdown("Abra o **Voicebox** no seu PC antes. Na 1ª vez ele baixa o modelo escolhido.", elem_classes="passo")
        with gr.Row():
            vb_url = gr.Textbox(value=DEFAULT_URL, label="Endereço do Voicebox")
            btn_vb = gr.Button("Testar conexão")
        vb_status = gr.Markdown()
        with gr.Row():
            engine = gr.Dropdown(list(ENGINES), value=list(ENGINES)[0], label="Motor de voz")
            room = gr.Checkbox(value=True, label="Misturar o ruído ambiente do vídeo",
                               info="Deixa o trecho novo com o mesmo 'ar' da gravação")
            gain = gr.Slider(-6, 6, value=0, step=0.5, label="Ajuste de volume (dB)")
        btn_gen = gr.Button("Gerar todos os trechos com a minha voz", variant="primary")
        gen_status = gr.Markdown()
        with gr.Row():
            pick = gr.Dropdown(label="Ouvir trecho", choices=[])
        pick_info = gr.Markdown()
        with gr.Row():
            a_before = gr.Audio(label="Antes (original)", type="filepath", interactive=False)
            a_after = gr.Audio(label="Depois (sua voz clonada)", type="filepath", interactive=False)
        with gr.Row():
            btn_regen = gr.Button("🔁 Gerar de novo este trecho")
            custom = gr.Audio(label="…ou use um áudio seu para este trecho", type="filepath", sources=["upload", "microphone"])
            btn_custom = gr.Button("Usar este áudio")

    with gr.Tab("4 · Lip-sync (Colab)", visible=False) as old_tab4:
        with gr.Row():
            with gr.Column():
                btn_pkg = gr.Button("1) Criar pacote para o Colab", variant="primary")
                pkg_file = gr.File(label="Pacote para enviar ao Colab", interactive=False)
                pkg_status = gr.Markdown()
                res_zip = gr.File(label="3) Envie aqui o resultado_lipsync.zip", file_types=[".zip"])
                btn_res = gr.Button("Carregar resultado")
                res_status = gr.Markdown()
                res_prev = gr.Video(label="Prévia do 1º trecho com lip-sync", interactive=False)
            with gr.Column():
                gr.Markdown(
                    "### 2) No Google Colab\n"
                    "1. Acesse **colab.research.google.com** → *Arquivo → Fazer upload de notebook* e escolha "
                    "`colab/Rygen_MuseTalk.ipynb` (está na pasta do Rygen).\n"
                    "2. Menu *Ambiente de execução → Alterar tipo* → **GPU T4**.\n"
                    "3. Clique em **Executar tudo** (Ctrl+F9). A 1ª célula instala tudo (~8 min).\n"
                    "4. Quando pedir, envie o **pacote_colab_….zip** criado aqui.\n"
                    "5. No fim ele baixa sozinho o **resultado_lipsync.zip**.\n\n"
                    "Dica: um trecho de 5 s leva ~1 min na T4 grátis."
                )
                gr.File(value=str(COLAB_NOTEBOOK) if COLAB_NOTEBOOK.exists() else None,
                        label="Notebook do Colab", interactive=False)

    with gr.Tab("5 · Vídeo final", visible=False) as old_tab5:
        with gr.Row():
            btn_quick = gr.Button("Prévia rápida (sem lip-sync)")
            btn_final = gr.Button("Montar vídeo final", variant="primary")
            btn_folder = gr.Button("📂 Abrir pasta dos projetos")
        final_status = gr.Markdown()
        final_video = gr.Video(label="Resultado", interactive=False)
        final_file = gr.File(label="Baixar", interactive=False)

    # ---- ligações
    text_out = [pdir, original_box, tr_review, tr_prompt, tr_pasted, tr_status]
    video_in_ = [pdir, tr_review, tr_voice, tr_kind, tr_pick, tr_vfile, tr_caps, cap_style, tr_ok, vb_url, engine, sd_back, sd_track, sd_vol]
    video_out = [tr_out, tr_file, tr_status, edited_box, table, ref_t0, ref_t1, ref_text, ref_audio, pick,
                 au_all, au_phrase, au_src]
    shown = [tr_out, tr_file, tr_status]
    btn_text.click(step_translate_text, [tr_video, tr_lang, tr_kind, whisper_size, tr_caps, tr_people], text_out)
    st_ctrl = [st_font, st_color, st_active, st_size, st_upper, st_words, st_pos]
    pv_in, pv_out = [tr_video, tr_lang, tr_caps, st_preset, *st_ctrl], [st_preview, cap_style]
    quiet = {"show_progress": "hidden", "trigger_mode": "always_last"}
    st_gallery.select(choose_preset, None, [st_preset, st_name, *st_ctrl], show_progress="hidden").then(
        make_preview, pv_in, pv_out, **quiet)
    for c in (st_font, st_active, st_color, st_size, st_upper, st_words, st_pos):
        (c.release if c is st_size else c.input)(make_preview, pv_in, pv_out, **quiet)
    for c in (tr_video, tr_lang, tr_caps):
        c.change(make_preview, pv_in, pv_out, **quiet)
    demo.load(make_preview, pv_in, pv_out, **quiet)
    demo.load(lambda: gr.update(choices=done_projects()), None, done_list, show_progress="hidden")
    btn_done.click(open_done, done_list, [pdir, tr_out, tr_file, tr_status, tr_video, tr_lang, original_box, tr_review,
                                          edited_box, table, ref_t0, ref_t1, ref_text, pick, au_all, au_phrase, au_src])
    for c in (tr_lang, tr_voice, tr_kind):
        c.change(voice_options, [tr_lang, tr_voice, tr_kind], [tr_pick, tr_sample], show_progress="hidden")
    tr_pick.input(play_sample, [tr_pick, tr_lang], tr_sample, show_progress="hidden")
    phrase_out = [au_before, au_ver, au_now, au_text]
    btn_audio.click(step_check_choices, [tr_video, tr_lang, tr_voice, tr_kind, tr_ok, vb_url], None).success(
        step_make_audios, [pdir, tr_review, tr_voice, tr_kind, tr_pick, tr_vfile, tr_ok, vb_url, engine],
        [tr_status, au_box, au_all, au_phrase, au_src, pick]).success(show_phrase, [pdir, au_phrase], phrase_out)
    au_phrase.change(show_phrase, [pdir, au_phrase], phrase_out, show_progress="hidden")
    au_ver.input(pick_version, [pdir, au_phrase, au_ver], au_now, show_progress="hidden").then(
        lambda d: _join_audios(d, load(d)), pdir, au_all, show_progress="hidden")
    btn_prev.click(lambda d, i: next_phrase(d, i, -1), [pdir, au_phrase], au_phrase, show_progress="hidden")
    btn_next.click(lambda d, i: next_phrase(d, i, 1), [pdir, au_phrase], au_phrase, show_progress="hidden")
    btn_ver.click(step_new_version, [pdir, au_phrase, au_src, vb_url, engine], [*phrase_out, au_all])
    btn_own.click(step_own_audio, [pdir, au_phrase, au_own], [*phrase_out, au_all])
    pdir.change(cast_ui, pdir, [cast_box, *cast_rows], show_progress="hidden")
    for k, d in cast_picks:
        d.input(functools.partial(lambda n, p, v: cast_pick(p, n, v), k), [pdir, d], None, show_progress="hidden")
    sd_track.input(music_choose, sd_track, [sd_play, sd_back], show_progress="hidden")
    btn_sd_find.click(music_search, sd_query, [sd_found, sd_hits, sd_hear])
    sd_hits.input(music_hear, [sd_found, sd_hits], sd_hear)
    for ev in (btn_sd_keep.click(music_keep, [sd_found, sd_hits, sd_hear], sd_track), btn_sd_own.click(music_upload, sd_own, [sd_track, sd_own])):
        ev.success(music_choose, sd_track, [sd_play, sd_back], show_progress="hidden")
    btn_sound.click(step_sound_only, [pdir, sd_back, sd_track, sd_vol], shown)
    demo.load(music_list, None, sd_track, show_progress="hidden")
    fq_out = [fq_table, fq_text, fq_sel, fq_seen]
    btn_fq.click(fila_add, [fq_files, tr_lang, tr_voice, tr_kind, tr_pick, tr_vfile, tr_caps, cap_style, tr_ok, vb_url, engine, whisper_size, tr_people,
                            sd_back, sd_track, sd_vol], [fq_files, *fq_out])
    btn_fq_go.click(fila_resume, None, fq_out, show_progress="hidden")
    btn_fq_stop.click(fila_stop, None, fq_out, show_progress="hidden")
    btn_fq_again.click(fila_again, None, fq_out, show_progress="hidden")
    btn_fq_del.click(fila_remove, fq_sel, fq_out, show_progress="hidden")
    fq_table.select(fila_pick, None, [fq_video, fq_file], show_progress="hidden")
    fq_clock.tick(fila_view, fq_seen, fq_out, show_progress="hidden")
    demo.load(fila_view, None, fq_out, show_progress="hidden")
    btn_caps.click(step_captions_only, [pdir, tr_caps, cap_style], shown)
    btn_ai.click(step_use_ai, [pdir, tr_pasted], [tr_review, tr_status])
    btn_video.click(step_check_choices, [tr_video, tr_lang, tr_voice, tr_kind, tr_ok, vb_url], None).success(
        clear_result, None, shown).success(step_make_video, video_in_, video_out)
    btn_all.click(step_check_choices, [tr_video, tr_lang, tr_voice, tr_kind, tr_ok, vb_url], None).success(
        clear_result, None, shown).success(
        step_translate_text, [tr_video, tr_lang, tr_kind, whisper_size, tr_caps, tr_people], text_out).success(
        step_make_video, video_in_, video_out)
    btn_tr.click(step_transcribe, [video_in, whisper_size, video_lang], [pdir, original_box, edited_box, status1])
    btn_find.click(step_find_edits, [pdir, edited_box, pause],
                   [table, edits_md, ref_t0, ref_t1, ref_text, ref_audio])
    btn_ref.click(step_update_reference, [pdir, ref_t0, ref_t1], [ref_text, ref_audio])
    btn_vb.click(step_check_voicebox, [vb_url], [vb_status])
    btn_gen.click(step_generate_all, [pdir, table, vb_url, engine, room, gain], [pick, gen_status]).then(
        step_preview_edit, [pdir, pick], [a_before, a_after, pick_info])
    pick.change(step_preview_edit, [pdir, pick], [a_before, a_after, pick_info])
    btn_regen.click(step_regen_one, [pdir, pick, vb_url, engine, room, gain], [a_after, gen_status])
    btn_custom.click(step_upload_custom, [pdir, pick, custom, room, gain], [a_after, gen_status])
    btn_pkg.click(step_make_package, [pdir, table], [pkg_file, pkg_status])
    btn_res.click(step_load_results, [pdir, res_zip], [res_prev, res_status])
    btn_quick.click(step_quick, [pdir, table], [final_video, final_file, final_status])
    btn_final.click(step_final, [pdir, table], [final_video, final_file, final_status])
    btn_folder.click(open_projects_folder)
    ug_lang.input(ugc_voices, ug_lang, [ug_voice, ug_sample], show_progress="hidden")
    for ev in (ug_text.input, ug_lang.input, ug_voice.input, ug_own.upload, ug_own.stop_recording, ug_own.clear):
        ev(lambda: (None, None), None, [ug_dir, ug_audio], show_progress="hidden")    # mudou a fala: a voz antiga não vale mais
    ug_voice.input(play_sample, [ug_voice, ug_lang], ug_sample, show_progress="hidden")
    btn_ug_voice.click(step_ugc_voice, [ug_text, ug_lang, ug_voice, ug_own, vb_url], [ug_dir, ug_audio, ug_status, ug_list])
    btn_ug_video.click(step_ugc_video, [ug_dir, ug_photo, ug_fmt, ug_quality, ug_caps, ug_cam, ug_ok], [ug_out, ug_file, ug_status])
    btn_ug_token.click(ugc_connect, ug_token, [ug_token, ug_acc])
    btn_ug_open.click(ugc_open, ug_list, [ug_dir, ug_text, ug_lang, ug_voice, ug_audio, ug_photo, ug_out, ug_file, ug_status])
    demo.load(ugc_account, None, ug_acc, show_progress="hidden")
    demo.load(lambda: gr.update(choices=ugc_projects()), None, ug_list, show_progress="hidden")
    rc_v = [rc_voice, rc_kind, rc_pick, rc_vfile]
    btn_rc_find.click(step_rc_analyse, [rc_video, rc_facts, rc_level, rc_mood, whisper_size], [rc_dir, rc_table, rc_status, rc_phrase, rc_list, rc_hooks]).success(
        lambda: (None, None, None, [], gr.update(choices=[], value=None)), None, [rc_out, rc_file, rc_audio, rc_gallery, rc_say], show_progress="hidden")
    for c in (rc_voice, rc_kind):
        c.change(rc_voice_options, [rc_dir, rc_voice, rc_kind], rc_pick, show_progress="hidden")
    btn_rc_voice.click(step_rc_listen, [rc_dir, rc_table, *rc_v, rc_ok, rc_true, vb_url, engine], [rc_status, rc_audio, rc_say])
    btn_rc_again.click(step_rc_again, [rc_dir, rc_say, vb_url, engine], rc_audio)
    btn_rc_video.click(step_rc_video, [rc_dir, rc_table, *rc_v, rc_caps, rc_style, rc_ok, rc_true, vb_url, engine], [rc_out, rc_file, rc_status])
    btn_rc_stock.click(step_rc_stock, [rc_dir, rc_table], [rc_status, rc_gallery])
    btn_rc_other.click(step_rc_stock_other, [rc_dir, rc_table, rc_phrase], [rc_status, rc_gallery])
    btn_rc_key.click(rc_stock_connect, rc_key, [rc_key, rc_stock])
    btn_rc_scene.click(step_rc_scenes, [rc_dir, rc_table, rc_mode], [rc_status, rc_gallery])
    show_scenes = lambda d: _rc_gallery(load(d)) if d else []
    btn_rc_own.click(step_rc_own_scene, [rc_dir, rc_table, rc_phrase, rc_own], [rc_status, rc_table, rc_own]).success(show_scenes, rc_dir, rc_gallery)
    btn_rc_none.click(lambda d, t, p: step_rc_own_scene(d, t, p, None, True), [rc_dir, rc_table, rc_phrase], [rc_status, rc_table, rc_own]).success(
        show_scenes, rc_dir, rc_gallery)
    btn_rc_hooks.click(step_rc_hooks, [rc_dir, rc_table, rc_facts, rc_level], rc_hooks)
    btn_rc_vers.click(step_rc_versions, [rc_dir, rc_table, rc_hooks, *rc_v, rc_caps, rc_style, rc_ok, rc_true, vb_url, engine], [rc_out, rc_file, rc_status])
    btn_rc_open.click(rc_open, rc_list, [rc_dir, rc_table, rc_status, rc_phrase, rc_facts, rc_gallery, rc_out, rc_file])
    demo.load(lambda: gr.update(choices=rc_projects()), None, rc_list, show_progress="hidden")
    btn_sw_find.click(step_sw_find, [sw_video, sw_photos], [sw_dir, sw_faces, sw_pick, sw_table, sw_gallery, sw_status, sw_out, sw_file])
    sw_pick.input(step_sw_pick, [sw_dir, sw_pick], [sw_table, sw_gallery, sw_status], show_progress="hidden")
    btn_sw_keep.click(step_sw_remember, [sw_dir, sw_pick, sw_name], [sw_name, sw_list, sw_status])
    btn_sw_forget.click(step_sw_forget, sw_list, sw_list)
    demo.load(sw_book, None, sw_list, show_progress="hidden")
    sw_how.change(lambda h: (gr.update(visible=h == SW_OWN), gr.update(visible=h == SW_STOCK)), sw_how, [sw_own, sw_query], show_progress="hidden")
    btn_sw_key.click(rc_stock_connect, sw_key, [sw_key, sw_stock])
    btn_sw_video.click(step_sw_video, [sw_dir, sw_table, sw_how, sw_query, sw_own], [sw_out, sw_file, sw_status])
    btn_sw_tr.click(sw_to_translate, sw_file, tr_video)
    pw_mode.change(power.set_mode, pw_mode, None, show_progress="hidden")
    demo.load(power.mode, None, pw_mode, show_progress="hidden")
    gl_look = [gl_kind, gl_force, gl_area, gl_x, gl_y, gl_w, gl_h]
    gl_set = [gl_kind, gl_force, gl_t0, gl_t1, gl_area, gl_x, gl_y, gl_w, gl_h]
    gl_seen, gl_now = [gl_shot, gl_clip_out], [gl_video, gl_parts, *gl_set]
    gl_lists = [gl_parts, gl_text, gl_del, btn_gl_del, btn_gl_make]
    gl_video.change(gl_load, gl_video, [gl_t0, gl_t1, *gl_lists], show_progress="hidden").then(gl_clip, gl_now, gl_seen, show_progress="minimal")
    gl_area.change(lambda a: gr.update(visible=a == GL_FREE), gl_area, gl_box, show_progress="hidden")
    for c in (gl_t0, gl_t1):                 # andando: imagem; parou: vídeo
        c.input(gl_frame, [gl_video, c, *gl_look], gl_seen, show_progress="hidden", trigger_mode="always_last")
    for c in (gl_t0, gl_t1, gl_force, gl_x, gl_y, gl_w, gl_h):
        c.release(gl_clip, gl_now, gl_seen, show_progress="minimal", trigger_mode="always_last")
    for c in (gl_kind, gl_area):
        c.change(gl_clip, gl_now, gl_seen, show_progress="minimal", trigger_mode="always_last")
    btn_gl_add.click(gl_add, gl_now, [*gl_lists, gl_t0, gl_t1]).success(gl_clip, gl_now, gl_seen, show_progress="minimal")
    btn_gl_person.click(gl_person, [gl_video, gl_photos, gl_where, gl_parts, gl_kind, gl_force], [*gl_lists, *gl_seen])
    btn_gl_del.click(gl_drop, [gl_parts, gl_del], gl_lists)
    btn_gl_make.click(step_gl_video, [gl_video, gl_parts, *gl_set, gl_noise], [gl_out, gl_file, gl_status])
    pw_old.change(lambda on: [gr.update(visible=on)] * 5, pw_old, [old_tab1, old_tab2, old_tab3, old_tab4, old_tab5], show_progress="hidden")
    hs_out = [hs_table, hs_files, hs_kind, hs_msg]
    hs_tab.select(hs_list, [hs_kind, hs_text], hs_out, show_progress="hidden")
    btn_hs.click(hs_list, [hs_kind, hs_text], hs_out)
    hs_kind.input(hs_list, [hs_kind, hs_text], hs_out, show_progress="hidden")
    hs_text.submit(hs_list, [hs_kind, hs_text], hs_out, show_progress="hidden")
    hs_table.select(hs_pick, hs_files, [hs_video, hs_file, hs_msg])
    btn_hs_folder.click(open_projects_folder)


if __name__ == "__main__":
    start_log()
    power.apply()
    demo.queue().launch(inbrowser=True, server_name="127.0.0.1", allowed_paths=[str(APP_DIR)], css=CSS)
