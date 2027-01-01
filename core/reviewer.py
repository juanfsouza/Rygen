"""Traduz e revisa com uma IA que roda no próprio PC (Gemma 4 E4B, licença Apache 2.0, via llama.cpp, licença MIT).

Passos: traduz com o contexto do vídeo inteiro → compara com o original → corrige o que mudou de sentido →
encurta o que não cabe no tempo → explica em português o que cada frase final quer dizer.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / ".ia_revisora"
BUILD = "b13723"
ZIP_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/llama-{BUILD}-bin-win-vulkan-x64.zip"
ZIP_SHA = "739307e99597efa807d3690d4a3ead65d5a2239006b55f6073b507b4a58776a0"
MODEL = ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf")
ENGLISH = {"en": "English", "es": "Spanish", "pt": "Brazilian Portuguese", "fr": "French", "it": "Italian",
           "de": "German", "ru": "Russian", "ja": "Japanese", "ko": "Korean", "zh": "Chinese"}
EYES = (MODEL[0], "mmproj-F16.gguf")     # a parte da IA que enxerga imagens (1 GB)
BATCH = 20
MAX_CPS = 22     # letras por segundo ao encurtar
TOO_LONG = 25    # só encurta acima disto; antes, o app acelera um pouco a fala e desacelera a imagem
KEEP = 0.72      # não aceita cortar mais que isso da frase


class ReviewerError(RuntimeError):
    pass


def _server_exe(progress) -> str:
    custom = os.environ.get("RYGEN_LLAMA")
    if custom:
        return custom
    found = next(BIN.rglob("llama-server.exe"), None) if BIN.exists() else None
    if found:
        return str(found)
    if os.name != "nt":
        raise ReviewerError("a IA revisora só está preparada para Windows")
    progress(0.1, desc="Baixando o programa da IA revisora (só na 1ª vez)")
    BIN.mkdir(exist_ok=True)
    tmp = BIN / "llama.zip"
    try:
        with urllib.request.urlopen(ZIP_URL, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
    except OSError as err:
        raise ReviewerError(f"o download do programa dela falhou ({err}). Confira a internet ou o antivírus") from err
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != ZIP_SHA:
        tmp.unlink()
        raise ReviewerError("o programa da IA veio corrompido; tente de novo")
    with zipfile.ZipFile(tmp) as z:
        z.extractall(BIN / BUILD)
    tmp.unlink()
    return str(next(BIN.rglob("llama-server.exe")))


def _model(progress, which=None, size="5 GB") -> str:
    from huggingface_hub import hf_hub_download
    which = which or MODEL
    try:
        return hf_hub_download(*which, local_files_only=True)
    except Exception:
        progress(0.1, desc=f"Baixando a IA ({size}, só na 1ª vez, pode demorar bastante)")
    try:
        return hf_hub_download(*which)
    except Exception as err:
        print("Download da IA:", repr(err)[:500], flush=True)
        full = "No space" in str(err) or getattr(err, "errno", 0) == 28 or getattr(err, "winerror", 0) == 112
        raise ReviewerError("o disco está cheio: ela precisa de uns 6 GB livres" if full else
                            f"o download dela falhou ({type(err).__name__}). Confira a internet e tente de novo: continua de onde parou") from err


def _explain(code: int | None) -> str:
    """O motivo de a IA não ter aberto, em palavras."""
    if code is not None and code & 0xFFFFFFFF in (0xC0000135, 0xC000007B, 0xC0000139):
        return ("falta o Microsoft Visual C++ neste PC. Baixe em https://aka.ms/vs/17/release/vc_redist.x64.exe, instale, reinicie o PC e tente "
                "de novo")
    if code is not None and code & 0xFFFFFFFF == 0xC000001D:
        return "o processador deste PC não tem um recurso que a IA usa"
    try:
        lines = (ROOT / "ia_revisora.log").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    bad = [l for l in lines if re.search(r"error|failed|unable|not found|out of memory", l, re.I)]
    tail = " | ".join(x.split(":", 1)[-1].strip()[:160] for x in (bad or lines)[-2:])
    return f"ela não abriu (código {code}). {tail}".strip()


class _AI:
    # 1º placa de vídeo; 2º placa com menos carga; 3º só o processador (lento, mas funciona)
    MODES = ([], ["-ngl", "16", "-b", "256", "-ub", "128"], ["-ngl", "0"])

    def __init__(self, progress, eyes=False):
        self.exe, self.model = _server_exe(progress), _model(progress)
        self.extra = ["--mmproj", _model(progress, EYES, "1 GB"), "--image-min-tokens", "280", "--image-max-tokens", "280"] if eyes else []
        self.log = open(ROOT / "ia_revisora.log", "w", encoding="utf-8", errors="replace")
        self.p, self.mode, self.progress, self.reason = None, 0, progress, ""
        try:
            self._open()
        except BaseException:
            self.close()
            raise

    def _open(self):
        while self.mode < len(self.MODES):
            self.progress(0.12, desc="Abrindo a IA revisora…" if self.mode < 2 else
                          "Abrindo a IA revisora só no processador… vai demorar mais")
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                self.url = f"http://127.0.0.1:{s.getsockname()[1]}"
            self.p = subprocess.Popen(
                [self.exe, "-m", self.model, "--host", "127.0.0.1", "--port", self.url.rsplit(":", 1)[1], "-c", "8192",
                 "-np", "1", "--reasoning-budget", "0", *self.MODES[self.mode], *self.extra],
                stdout=self.log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if self._ready():
                return
            self._next("não abriu")
        raise ReviewerError(self.reason or "ela não abriu (pode faltar memória; usa uns 6 GB)")

    def _next(self, why):
        code = self.p.poll()
        self.close(log=False)
        self.reason = _explain(code)
        print(f"IA revisora {why} no modo {self.mode + 1} (código {code}).", flush=True)
        self.mode += 1

    def _ready(self, wait=300) -> bool:
        t0 = time.time()
        while time.time() - t0 < wait and self.p.poll() is None:
            try:
                if self._http("get", "/health", timeout=3).ok:
                    self._http("post", "/completion", json={"prompt": "Oi", "n_predict": 1}, timeout=240).raise_for_status()
                    return True
            except requests.RequestException:
                pass
            time.sleep(1)
        return False

    def _http(self, method, path, **kw):
        with requests.Session() as s:
            s.trust_env = False   # nunca passar por proxy: é tudo local
            return s.request(method, self.url + path, **kw)

    def ask(self, system: str, lines: list[tuple[int, str]], fields: list[str], hint: str) -> dict[int, dict]:
        """Manda linhas numeradas e recebe um item por linha."""
        item = {"type": "object", "additionalProperties": False, "required": ["n", *fields],
                "properties": {"n": {"type": "integer"},
                               **{f: ({"type": "string", "enum": ["ok", "wrong"]} if f == "verdict" else {"type": "string"})
                                  for f in fields}}}
        schema = {"type": "array", "items": item, "minItems": len(lines), "maxItems": len(lines)}
        body = {"messages": [{"role": "system", "content": system},
                             {"role": "user", "content": "\n".join(f"{n}. {t}" for n, t in lines) + f"\n\n{hint}"}],
                "temperature": 0.1, "max_tokens": 4000, "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}}
        bad_json = 0
        while True:
            try:
                r = self._http("post", "/v1/chat/completions", json=body, timeout=900)
                r.raise_for_status()
                data = json.loads(r.json()["choices"][0]["message"]["content"])
                break
            except (ValueError, KeyError) as err:   # resposta cortada ou fora do formato
                bad_json += 1
                if bad_json > 1:
                    raise ReviewerError("a IA revisora respondeu fora do formato") from err
                body["temperature"] = 0.4
            except requests.RequestException as err:   # caiu ou travou: reabre com menos carga e repete só este pedido
                self._next(f"parou ({type(err).__name__})")
                if self.mode >= len(self.MODES):
                    raise ReviewerError("a IA revisora parou três vezes") from err
                self._open()
        ids = {n for n, _ in lines}
        return {d["n"]: d for d in data if d["n"] in ids}

    def look(self, jpg: bytes, system: str, fields: dict[str, str]) -> dict:
        """Descreve uma imagem, com um texto curto em cada campo."""
        schema = {"type": "object", "additionalProperties": False, "required": list(fields),
                  "properties": {k: {"type": "string"} for k in fields}}
        ask = "Return JSON, a few words in each field:\n" + "\n".join(f"- {k}: {v}" for k, v in fields.items())
        url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
        r = self._http("post", "/v1/chat/completions", timeout=300, json={
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": ask}]}],
            "temperature": 0.1, "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}})
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])

    def close(self, log=True):
        if self.p and self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        if log:
            self.log.close()


def _nums(t: str) -> list[str]:
    return sorted(re.findall(r"\d+", t))


def _limit(e: dict) -> int:
    return max(int((e["t_end"] - e["t_start"]) * MAX_CPS), 12)


def translate_and_review(edits: list[dict], source: str, target: str, progress, speaker: str = "", cast: str = "") -> None:
    """Preenche em cada frase: new_text, first_text, why, meaning e doubt."""
    S, T = ENGLISH[source], ENGLISH[target]
    ai = _AI(progress)
    try:
        batches = [edits[i:i + BATCH] for i in range(0, len(edits), BATCH)]
        steps, done = len(batches) * 4, [0]

        def tick(desc):
            progress(0.15 + 0.8 * done[0] / steps, desc=desc)
            done[0] += 1

        translator = (
            f"You are a professional dubbing translator from {S} to {T}. Translate every numbered line the way a native "
            f"{T} speaker would say it out loud. The source is an automatic transcript: fix obviously misheard words using "
            "context. Never invent, add or drop information, never repeat. Keep people's names and titles. A sentence may "
            "continue on the next line. Keep each line about as short as the original so it fits the seconds. Copy every "
            "number written in digits exactly, in digits. Use the same form of address in all lines."
            + (f" The speaker is a {speaker}; use the matching grammatical gender." if speaker and not cast else "") + cast)
        if source == target:    # só refaz a fala: corrige a transcrição, sem traduzir
            translator = (
                f"You fix automatic transcripts of spoken {T}. The speaker has a foreign accent, so some words were misheard. "
                f"Rewrite every numbered line in correct, natural {T}, repairing misheard words and grammar using context. "
                "Keep the same meaning, order and length. Never invent, add or drop information. A sentence may continue on "
                "the next line. Keep names, titles and numbers." + (f" The speaker is a {speaker}." if speaker and not cast else "") + cast)
        reviewer = (
            f"You are a strict bilingual reviewer. Compare each {T} line with the {S} original. Set verdict to 'ok' if the "
            "meaning is the same, or 'wrong' if something was invented, dropped, repeated or changed. Natural rephrasing is "
            "'ok'. In reason explain in Brazilian Portuguese in a few words.")
        spaced = target not in ("ja", "zh", "ko")

        def review(items):
            if not items:
                return {}
            r = ai.ask(reviewer, [(e["id"], f"{S}: {e['old_text']}\n   {T}{' (corrected)' if source == target else ''}: {e['new_text']}") for e in items],
                       ["reason", "verdict"], "Return a JSON list with n, reason, verdict.")
            bad = {n: d["reason"].strip() for n, d in r.items() if d["verdict"] == "wrong"}
            for e in items:   # números: conferência exata, sem depender da IA
                if _nums(e["old_text"]) != _nums(e["new_text"]) and _nums(e["old_text"]):
                    bad[e["id"]] = "número diferente do original"
            return bad

        prev = ""
        for b, part in enumerate(batches, 1):
            of = f" (parte {b} de {len(batches)})" if len(batches) > 1 else ""
            tick(("IA corrigindo o texto…" if source == target else "IA traduzindo com o contexto do vídeo…") + of)
            ctx = f"\nPrevious lines, already translated, only for context:\n{prev}" if prev else ""
            got = ai.ask(translator + ctx, [(e["id"], f"({e['t_end'] - e['t_start']:.0f}s) {e['old_text']}") for e in part],
                         ["translation"], f"Return a JSON list with n and translation (the {T} translation, without the seconds).")
            for e in part:
                txt = re.sub(r"^\(\d+\s*s\)\s*", "", got.get(e["id"], {}).get("translation", "")).strip()
                e.update(new_text=txt or e["new_text"], why="", doubt="", meaning="")
                e["first_text"] = e["new_text"]

            tick("IA conferindo se o sentido é o mesmo…" + of)
            bad = review(part)
            fix = [e for e in part if e["id"] in bad]
            if fix:
                new = ai.ask(translator + " You are fixing lines that a reviewer rejected. Solve the problem described.",
                             [(e["id"], f"({e['t_end'] - e['t_start']:.0f}s) {S}: {e['old_text']}\n   rejected {T}: "
                                        f"{e['new_text']}\n   problem: {bad[e['id']]}") for e in fix],
                             ["translation"], f"Return a JSON list with n and translation (the corrected {T} line).")
                for e in fix:
                    txt = new.get(e["id"], {}).get("translation", "").strip()
                    if txt and txt != e["new_text"]:
                        e.update(new_text=txt, why=f"corrigida: {bad[e['id']]}")
                still = review(fix)
                for e in fix:
                    e["doubt"] = still.get(e["id"], "")

            tick("IA ajustando frases ao tempo do vídeo…" + of)
            long = [e for e in part if spaced and not e["doubt"] and len(e["new_text"]) > max((e["t_end"] - e["t_start"]) * TOO_LONG, 30)]
            if long:
                new = ai.ask(f"You lightly tighten {T} dubbing lines. Remove only filler words and pick shorter synonyms. It must "
                             "stay a complete, natural spoken sentence, with the same facts, promises, names, numbers and tone. "
                             f"Never write in telegraphic or headline style. Answer in {T}.",
                             [(e["id"], f"(about {max(_limit(e), int(len(e['new_text']) * 0.8))} characters) {e['new_text']}") for e in long],
                             ["short"], "Return a JSON list with n and short.")
                old = {e["id"]: e["new_text"] for e in long}
                changed = []
                for e in long:
                    txt = re.sub(r"^\(about[^)]*\)\s*", "", new.get(e["id"], {}).get("short", "")).strip()
                    if txt and KEEP * len(e["new_text"]) <= len(txt) < len(e["new_text"]):
                        e["new_text"] = txt
                        changed.append(e)
                worse = review(changed)
                for e in changed:
                    if e["id"] in worse:
                        e["new_text"] = old[e["id"]]    # encurtar mudou o sentido: volta
                    else:
                        e["why"] = (e["why"] + "; " if e["why"] else "") + "mais curta para caber no tempo, mesmo sentido"

            tick("IA explicando em português…" + of)
            if target != "pt":
                m = ai.ask(f"You help a Brazilian who does not speak {T}. For each line write, in Brazilian Portuguese, exactly "
                           f"what the {T} text says. Do not improve or correct it.",
                           [(e["id"], e["new_text"]) for e in part], ["portuguese"], "Return a JSON list with n and portuguese.")
                for e in part:
                    e["meaning"] = m.get(e["id"], {}).get("portuguese", "").strip()
            prev = "\n".join(f"{S}: {e['old_text']} | {T}: {e['new_text']}" for e in part[-3:])
    finally:
        ai.close()
