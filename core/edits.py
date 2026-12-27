"""Compara a transcrição original com o texto editado e acha os trechos a regravar.

Cada mudança é ampliada até a pausa natural mais próxima (antes e depois),
para que a voz nova seja gerada como frase inteira — fica bem mais natural do
que colar uma palavra solta.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from .transcribe import Word

_PUNCT = re.compile(r"[^\w]+", re.UNICODE)


def norm(tok: str) -> str:
    n = _PUNCT.sub("", tok.lower())
    return n or tok


@dataclass
class Edit:
    id: int
    w_start: int          # índice da primeira palavra original do trecho
    w_end: int            # índice exclusivo
    t_start: float        # corte no vídeo (s)
    t_end: float
    old_text: str
    new_text: str
    changes: list[str] = field(default_factory=list)  # resumo "antes → depois"

    @property
    def is_delete(self) -> bool:
        return not self.new_text.strip()


def _boundary_map(opcodes, n_old: int) -> list[int]:
    """Para cada fronteira entre palavras antigas (0..n), a fronteira correspondente no texto novo."""
    m = [0] * (n_old + 1)
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for k in range(i2 - i1 + 1):
                m[i1 + k] = j1 + k
        else:
            for i in range(i1, i2 + 1):
                m[i] = j1 if i < i2 else j2
    return m


def _gap_before(words: list[Word], i: int) -> float:
    if i <= 0:
        return 99.0
    if i >= len(words):
        return 99.0
    return words[i].start - words[i - 1].end


def find_edits(
    words: list[Word],
    edited_text: str,
    pause: float = 0.18,
    max_expand: int = 10,
    duration: float | None = None,
) -> list[Edit]:
    old_tokens = [w.text for w in words]
    new_tokens = edited_text.split()
    sm = difflib.SequenceMatcher(
        a=[norm(t) for t in old_tokens], b=[norm(t) for t in new_tokens], autojunk=False
    )
    ops = sm.get_opcodes()
    bmap = _boundary_map(ops, len(old_tokens))
    n = len(words)

    raw: list[tuple[int, int, str]] = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        a_txt = " ".join(old_tokens[i1:i2]) or "∅"
        b_txt = " ".join(new_tokens[j1:j2]) or "∅"
        # inserção pura: ancora na palavra vizinha
        lo, hi = i1, i2
        if lo == hi:
            lo, hi = max(lo - 1, 0), min(hi + 1, n)
        raw.append((lo, hi, f"{a_txt} → {b_txt}"))

    # amplia até pausas naturais
    spans: list[list] = []
    for lo, hi, desc in raw:
        a = lo
        best_a, best_gap = lo, _gap_before(words, lo)
        steps = 0
        while a > 0 and _gap_before(words, a) < pause and steps < max_expand:
            a -= 1
            steps += 1
            g = _gap_before(words, a)
            if g > best_gap:
                best_a, best_gap = a, g
        if _gap_before(words, a) < pause:
            a = best_a
        b = hi
        best_b, best_gap = hi, _gap_before(words, hi)
        steps = 0
        while b < n and _gap_before(words, b) < pause and steps < max_expand:
            b += 1
            steps += 1
            g = _gap_before(words, b)
            if g > best_gap:
                best_b, best_gap = b, g
        if _gap_before(words, b) < pause:
            b = best_b
        spans.append([a, b, [desc]])

    # junta trechos que se tocam
    spans.sort()
    merged: list[list] = []
    for s in spans:
        if merged and s[0] < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], s[1])
            merged[-1][2] += s[2]
        else:
            merged.append(s)

    end_of_media = duration if duration else (words[-1].end + 0.5 if words else 0)
    edits: list[Edit] = []
    for k, (a, b, descs) in enumerate(merged, 1):
        # corte no meio da pausa, no máximo 0,15 s longe da palavra
        if a > 0:
            prev_end = words[a - 1].end
            t0 = max(prev_end, words[a].start - min((words[a].start - prev_end) / 2, 0.15))
        else:
            t0 = max(0.0, words[0].start - 0.15)
        if b < n:
            nxt = words[b].start
            t1 = min(nxt, words[b - 1].end + min((nxt - words[b - 1].end) / 2, 0.15))
        else:
            t1 = min(end_of_media, words[b - 1].end + 0.15)
        edits.append(
            Edit(
                id=k,
                w_start=a,
                w_end=b,
                t_start=round(t0, 3),
                t_end=round(t1, 3),
                old_text=" ".join(old_tokens[a:b]),
                new_text=" ".join(new_tokens[bmap[a]:bmap[b]]),
                changes=descs,
            )
        )
    return edits


def pick_reference(
    words: list[Word], edits: list[Edit], min_len: float = 6.0, max_len: float = 14.0
) -> tuple[float, float, str] | None:
    """Escolhe um trecho de fala contínua, sem edições, para clonar a voz."""
    if not words:
        return None
    blocked = [(e.t_start - 0.3, e.t_end + 0.3) for e in edits]

    def free(t0, t1):
        return all(t1 <= b0 or t0 >= b1 for b0, b1 in blocked)

    best = None
    n = len(words)
    for i in range(n):
        if i > 0 and words[i].start - words[i - 1].end < 0.12:
            continue  # começa em pausa
        for j in range(i, n):
            t0, t1 = words[i].start, words[j].end
            if t1 - t0 > max_len:
                break
            if t1 - t0 < min_len:
                continue
            if j + 1 < n and words[j + 1].start - words[j].end < 0.12:
                continue  # termina em pausa
            if not free(t0, t1):
                continue
            seg = words[i : j + 1]
            conf = sum(w.prob for w in seg) / len(seg)
            # densidade de fala alta + confiança alta = trecho limpo
            speech = sum(w.end - w.start for w in seg) / (t1 - t0)
            score = conf * 2 + speech + min(t1 - t0, 10) / 10
            if best is None or score > best[0]:
                best = (score, max(0.0, t0 - 0.05), t1 + 0.05, " ".join(w.text for w in seg))
    if best is None:  # vídeo curto: pega a maior sequência contínua sem edições
        runs, cur = [], []
        for w in words:
            if free(w.start, w.end):
                cur.append(w)
            elif cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        run = max(runs, key=lambda r: r[-1].end - r[0].start) if runs else words
        return (max(0.0, run[0].start - 0.05), run[-1].end + 0.05, " ".join(w.text for w in run))
    return best[1], best[2], best[3]
