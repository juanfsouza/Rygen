"""Cliente da API local do Voicebox (http://127.0.0.1:17493).

Fluxo: cria um perfil de voz clonada -> envia o trecho limpo da sua voz como
amostra -> pede a geração da frase corrigida -> espera terminar -> baixa o áudio.
"""
from __future__ import annotations

import time
from pathlib import Path

import requests

DEFAULT_URL = "http://127.0.0.1:17493"

ENGINES = {
    "Qwen3-TTS 1.7B (melhor qualidade)": ("qwen", "1.7B"),
    "Qwen3-TTS 0.6B (mais leve)": ("qwen", "0.6B"),
    "Chatterbox (multilíngue)": ("chatterbox", None),
}


class VoiceboxError(RuntimeError):
    pass


class Voicebox:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 30):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _req(self, method: str, path: str, **kw):
        try:
            r = requests.request(method, self.base + path, timeout=kw.pop("timeout", self.timeout), **kw)
        except requests.ConnectionError as e:
            raise VoiceboxError(
                "Não consegui falar com o Voicebox. Abra o app do Voicebox no seu PC "
                f"e confira se o endereço está certo ({self.base})."
            ) from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            raise VoiceboxError(f"Voicebox respondeu {r.status_code}: {detail}")
        return r

    def health(self) -> dict:
        return self._req("GET", "/health").json()

    def find_profile(self, name: str) -> dict | None:
        for p in self._req("GET", "/profiles").json():
            if p.get("name") == name:
                return p
        return None

    def create_profile(self, name: str, ref_wav: str | Path, ref_text: str,
                       engine: str = "qwen", language: str = "pt") -> dict:
        existing = self.find_profile(name)
        if existing:
            self._req("DELETE", f"/profiles/{existing['id']}")
        prof = self._req("POST", "/profiles", json={
            "name": name[:100],
            "description": "Criado pelo Rygen",
            "language": language,
            "voice_type": "cloned",
            "default_engine": engine,
        }).json()
        with open(ref_wav, "rb") as f:
            self._req(
                "POST", f"/profiles/{prof['id']}/samples",
                files={"file": (Path(ref_wav).name, f, "audio/wav")},
                data={"reference_text": ref_text[:1000]},
                timeout=300,
            )
        return prof

    def preset_profile(self, voice_id: str, language: str) -> dict:
        """Perfil com uma voz nativa pronta do Kokoro."""
        name = f"Rygen · nativa {voice_id}"
        return self.find_profile(name) or self._req("POST", "/profiles", json={
            "name": name, "description": "Criado pelo Rygen", "language": language,
            "voice_type": "preset", "preset_engine": "kokoro", "preset_voice_id": voice_id,
        }).json()

    def generate(self, profile_id: str, text: str, out_path: str | Path, engine: str = "qwen",
                 model_size: str | None = "1.7B", language: str = "pt", seed: int | None = None,
                 max_wait: float = 3600) -> Path:
        body = {"profile_id": profile_id, "text": text, "language": language,
                "engine": engine, "normalize": True}
        if model_size:
            body["model_size"] = model_size
        if seed is not None:
            body["seed"] = int(seed)
        gen = self._req("POST", "/generate", json=body, timeout=120).json()
        gid = gen["id"]
        t0 = time.time()
        status = gen.get("status", "generating")
        while status not in ("completed", "failed"):
            if time.time() - t0 > max_wait:
                raise VoiceboxError("O Voicebox demorou demais para gerar o áudio.")
            time.sleep(1.0)
            info = self._req("GET", f"/history/{gid}").json()
            status = info.get("status", "completed")
            if status == "failed":
                raise VoiceboxError(f"Geração falhou: {info.get('error')}")
        r = self._req("GET", f"/audio/{gid}", timeout=120)
        Path(out_path).write_bytes(r.content)
        return Path(out_path)
