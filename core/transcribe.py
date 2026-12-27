"""Transcrição com marcação de tempo por palavra (faster-whisper, roda na CPU)."""
from __future__ import annotations

import gc
from dataclasses import asdict, dataclass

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
        _MODEL_CACHE[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _MODEL_CACHE[size]


def unload_models() -> None:
    """Libera a memória do Whisper (o tradutor precisa de ~3 GB)."""
    _MODEL_CACHE.clear()
    gc.collect()


def detect_language(wav_path: str, size: str = "small") -> str:
    """Idioma falado no vídeo (código de 2 letras), ouvindo até ~2 min."""
    from faster_whisper.audio import decode_audio

    lang, _, _ = load_model(size).detect_language(audio=decode_audio(wav_path), language_detection_segments=4)
    return lang


def transcribe(wav_path: str, size: str = "small", language: str = "pt", progress=None) -> list[Word]:
    model = load_model(size)
    segments, info = model.transcribe(
        wav_path,
        language=language,
        word_timestamps=True,
        vad_filter=False,  # manter pausas reais: são elas que definem onde cortar
        beam_size=5,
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
