"""Transcrição com marcação de tempo por palavra (faster-whisper, roda na CPU)."""
from __future__ import annotations

import gc
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import media, power

_MODEL_CACHE: dict[str, object] = {}


@dataclass
class Word:
    text: str
    start: float
    end: float
    prob: float = 1.0


def load_model(size: str = "small"):
    from faster_whisper import WhisperModel

    if size not in _MODEL_CACHE:
        # int8 na CPU: rápido o bastante numa máquina comum, não precisa de GPU NVIDIA
        _MODEL_CACHE[size] = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=power.threads())
    return _MODEL_CACHE[size]


def unload_models() -> None:
    """Libera a memória do Whisper (o tradutor precisa de ~3 GB)."""
    _MODEL_CACHE.clear()
    gc.collect()


def _audio(wav_path: str) -> np.ndarray:
    """Som em 16 kHz mono. Lido aqui, e não pelo faster-whisper, que quebra com o PyAV 19 (erro metadata_errors)."""
    x, sr = media.read_audio(wav_path)
    if sr != 16000:
        with tempfile.TemporaryDirectory() as d:
            x, _ = media.read_audio(media.to_wav(wav_path, Path(d) / "a.wav", sr=16000, channels=1))
    return x.mean(axis=1).astype(np.float32)


# palavras muito comuns que só existem (ou quase) em cada idioma
_COMMON = {
    "en": set("the and of to is that you it for with this are your my from have was what not they which at".split()),
    "fr": set("le les des est et une du dans qui il ce pour pas vous au sur avec je cette nous mais ou".split()),
    "es": set("el los las y una es con para su lo como más pero este del al muy usted yo sin hay".split()),
    "pt": set("o os as e uma é com para não um do da em você mais isso ao muito eu sem tem".split()),
    "it": set("il gli e di che è una per non con della sono questo del nel anche più ma ha lo".split()),
}


def detect_language(wav_path: str, size: str = "small") -> str:
    """Idioma falado no vídeo (código de 2 letras), ouvindo até ~2 min."""
    model, audio = load_model(size), _audio(wav_path)
    win = 15 * 16000
    starts = list(range(0, max(len(audio) - win // 2, 1), win))
    starts = starts[::max(1, len(starts) // 8)][:8]     # até 8 pedaços espalhados pelo vídeo
    score: dict[str, float] = {}
    for a in starts:
        for lang, p in model.detect_language(audio=audio[a:a + win])[2]:
            score[lang] = score.get(lang, 0) + p / len(starts)
    best = sorted(score, key=score.get, reverse=True)[:3]
    if len(best) < 2 or score[best[1]] < 0.12 or best[0] not in _COMMON:
        return best[0]
    # na dúvida (sotaque forte engana o detector), olha em que língua saem as palavras
    votes = dict.fromkeys(best, 0)
    for lang in best[:2]:
        segs, _ = model.transcribe(audio[:45 * 16000], language=lang, condition_on_previous_text=False)
        words = re.findall(r"[^\W\d_]+", " ".join(s.text for s in segs).lower())
        for b in best:
            votes[b] += sum(w in _COMMON.get(b, ()) for w in words)
    return max(best, key=lambda b: (votes[b], score[b]))


def transcribe(wav_path: str, size: str = "small", language: str = "pt", progress=None, beam: int = 5) -> list[Word]:
    model = load_model(size)
    segments, info = model.transcribe(
        _audio(wav_path),
        language=language,
        word_timestamps=True,
        vad_filter=False,  # manter pausas reais: são elas que definem onde cortar
        beam_size=beam,
        condition_on_previous_text=False,
    )
    words: list[Word] = []
    total = max(info.duration, 0.01)
    for seg in segments:
        for w in seg.words or []:
            txt = w.word.strip()
            if txt:
                words.append(Word(txt, float(w.start), float(w.end), float(w.probability)))
        if progress:
            progress(min(seg.end / total, 1.0), desc=f"Transcrevendo… {seg.end:.0f}s de {total:.0f}s")
    return words


def words_to_dicts(words: list[Word]) -> list[dict]:
    return [asdict(w) for w in words]


def dicts_to_words(items: list[dict]) -> list[Word]:
    return [Word(**d) for d in items]
