"""Legendas: apaga as antigas gravadas na imagem e escreve as novas no idioma do áudio gerado.

Leitura do texto na imagem: RapidOCR (Apache 2.0). Fonte: Poppins (SIL Open Font License).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import subprocess
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import media, power, styles
from .transcribe import transcribe

ROOT = Path(__file__).resolve().parent.parent
STEP = 0.2               # lê a imagem 5 vezes por segundo
NO_SPACE = ("ja", "zh")
WIN = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
FONTS = {
    "ru": [WIN / "arialbd.ttf", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")],
    "ja": [WIN / "YuGothB.ttc", WIN / "meiryob.ttc", WIN / "msgothic.ttc",
           Path("/usr/share/fonts/truetype/fonts-japanese-gothic.ttf")],
    "zh": [WIN / "msyhbd.ttc", WIN / "msyh.ttc", WIN / "simhei.ttf", Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")],
    "ko": [WIN / "malgunbd.ttf", WIN / "malgun.ttf", Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")],
}


@dataclass
class W:
    text: str
    t0: float
    t1: float
    edit: int = 0


@dataclass
class Cue:
    words: list
    t0: float
    t1: float


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if c.isalnum())


# ---------------------------------------------------------------- tempos

def _timeline(pieces) -> list[tuple]:
    out, clock = [], 0.0
    for p in pieces:
        d = p.duration if p.kind == "new" else p.t1 - p.t0
        out.append((p, clock, d))
        clock += d
    return out


def old_words(proj: dict, pieces) -> list[W]:
    """Palavras originais no tempo do vídeo novo (as legendas antigas seguem a fala antiga)."""
    edits = {e["id"]: e for e in proj["edits"]}
    out = []
    for p, clock, d in _timeline(pieces):
        a, b = (edits[p.edit_id]["t_start"], edits[p.edit_id]["t_end"]) if p.kind == "new" else (p.t0, p.t1)
        k = d / max(b - a, 1e-3)
        out += [W(w["text"], clock + (w["start"] - a) * k, clock + (w["end"] - a) * k)
                for w in proj["words"] if a - 0.05 <= w["start"] < b]
    return out


def new_words(proj: dict, pieces, audio_16k: Path, lang: str) -> list[W]:
    """Palavras novas com tempo: estimadas pelo tamanho e ajustadas ouvindo o áudio gerado."""
    edits = {e["id"]: e for e in proj["edits"]}
    try:
        heard = [] if lang in NO_SPACE else transcribe(str(audio_16k), "small", lang, beam=1)     # o texto já é conhecido: só interessa o tempo
    except Exception:
        heard = []
    out: list[W] = []
    for p, clock, d in _timeline(pieces):
        if p.kind != "new":
            if proj.get("recreate"):     # no Recriar, as falas mantidas também ganham legenda
                for ph in proj["phrases"]:
                    for w in proj["words"][ph["w_start"]:ph["w_end"]]:
                        if p.t0 <= (w["start"] + w["end"]) / 2 < p.t1:
                            out.append(W(w["text"].strip(), clock + max(w["start"] - p.t0, 0), clock + min(w["end"], p.t1) - p.t0, -ph["id"]))
            continue
        e = edits[p.edit_id]
        text = e["new_text"].strip()
        toks = re.findall(r"[A-Za-z0-9]+|.[、。，．！？!?,.…」』）)]*", text.replace(" ", "")) if lang in NO_SPACE else text.split()
        if not toks:
            continue
        a, b = clock + e["lead"], clock + d - e["tail"]
        size = np.array([len(_norm(t)) + 1.5 + 2.5 * bool(re.search(r"[.,;:!?…、。]$", t)) for t in toks], float)
        edge = a + (b - a) * np.concatenate([[0], np.cumsum(size) / size.sum()])
        starts = edge[:-1].copy()
        near = [h for h in heard if clock - 0.1 <= (h.start + h.end) / 2 <= clock + d + 0.1]
        if near:
            sm = difflib.SequenceMatcher(a=[_norm(t) for t in toks], b=[_norm(h.text) for h in near], autojunk=False)
            fix = {m.a + k: near[m.b + k].start for m in sm.get_matching_blocks() for k in range(m.size)}
            if len(fix) >= max(2, len(toks) * 0.4):   # interpola as que não foram reconhecidas
                xs = sorted(fix)
                ys = np.maximum.accumulate([fix[x] for x in xs])
                shift = np.interp(range(len(toks)), xs, [y - starts[x] for x, y in zip(xs, ys)])
                starts = np.maximum.accumulate(np.clip(starts + shift, clock, b))
        ends = np.append(starts[1:], b)
        out += [W(t, float(s), float(max(en, s + 0.05)), e["id"]) for t, s, en in zip(toks, starts, ends)]
    return out


def make_cues(words: list[W], lang: str, most: int = 0, scale: float = 1.0) -> list[Cue]:
    """Agrupa em blocos curtos, sem misturar frases. `most`: máximo de palavras por vez (0 = livre)."""
    limit = int(max(16 if lang in NO_SPACE else 32, 1) / max(scale, 0.9))
    if lang in NO_SPACE and most:
        most *= 3    # aqui cada "palavra" é um ou dois caracteres
    glue = 0 if lang in NO_SPACE else 1
    groups: list[list[W]] = []
    for w in words:
        cur = groups[-1] if groups else None
        size = sum(len(x.text) + glue for x in cur) if cur else 0
        full = bool(cur) and bool(most) and len(cur) >= most and (most > 1 or cur[-1].t1 - cur[0].t0 >= 0.2)
        if (not cur or cur[-1].edit != w.edit or full or size + len(w.text) > limit
                or ((len(cur) >= 2 or most) and re.search(r"[.!?…:;。！？]$", cur[-1].text))
                or (size >= limit * 0.55 and re.search(r"[,、，]$", cur[-1].text))):
            groups.append([w])
        else:
            cur.append(w)
    for i in range(len(groups) - 1 if most != 1 else 0, 0, -1):   # evita uma palavrinha sozinha no fim da frase
        g, before = groups[i], groups[i - 1]
        if (len(g) == 1 and before[-1].edit == g[0].edit and len(before) >= 3
                and not re.search(r"[.!?…。]$", before[-1].text)):
            g.insert(0, before.pop())
    cues = [Cue(g, g[0].t0, g[-1].t1) for g in groups if g]
    for a, b in zip(cues, cues[1:]):
        a.t1 = b.t0 if b.t0 - a.t1 < 0.6 else a.t1 + 0.2
    return cues


# ---------------------------------------------------------------- legendas antigas

def _frames(video: Path, info, fps: float | None = None):
    vf = ["-vf", f"fps={fps}"] if fps else []
    p = subprocess.Popen([media.FFMPEG, "-v", "error", "-i", str(video), "-an", *vf, "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 7)
    n = info.width * info.height * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(info.height, info.width, 3)
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


CACHE = Path(__file__).resolve().parent.parent / "projetos" / "_cache"
_scans: dict[str, "_Scan"] = {}


def file_key(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while part := f.read(1 << 22):
            h.update(part)
    return h.hexdigest()[:20]


class _Scan:
    """Lê os textos da imagem do vídeo original. Pode rodar por trás, enquanto a IA traduz e a voz é feita."""

    def __init__(self, video: Path, info):
        self.at, self.out, self.err = 0.0, None, None
        self.t = threading.Thread(target=self._go, args=(video, info), daemon=True)
        self.t.start()

    def _go(self, video, info):
        try:
            self.out = _read_text(video, info, lambda v: setattr(self, "at", v))
        except Exception as err:
            self.err = err


def start_scan(video: Path, info) -> str:
    """Começa a leitura, se ainda não foi feita. Devolve a chave do vídeo."""
    key = file_key(video)
    if not (CACHE / f"{key}_texto.json").exists() and key not in _scans:
        _scans[key] = _Scan(video, info)
    return key


def screen_text(video: Path, info, progress=None) -> list:
    """[(tempo, caixas com texto)] do vídeo original. Guardado: traduzir o mesmo vídeo de novo não lê outra vez."""
    key = start_scan(video, info)
    f = CACHE / f"{key}_texto.json"
    if scan := _scans.get(key):
        while scan.t.is_alive():
            if progress:
                progress(min(scan.at, 1.0), desc=f"Procurando as legendas antigas… {min(int(100 * scan.at), 100)}%")
            scan.t.join(0.7)
        _scans.pop(key, None)
        if scan.err:
            raise scan.err
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(scan.out), encoding="utf-8")
    return [(t, [tuple(b) for b in bs]) for t, bs in json.loads(f.read_text(encoding="utf-8"))]


def _read_text(video: Path, info, tell) -> list:
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    from rapidocr_onnxruntime import RapidOCR

    n = max(min(power.cores() // 3, 5), 1)
    each, own = max(power.cores() // n, 1), threading.local()

    def read(fr):
        if not hasattr(own, "ocr"):
            own.ocr = RapidOCR(intra_op_num_threads=each, inter_op_num_threads=1)
        k = min(1.0, 960 / max(fr.shape[:2]))
        img = cv2.resize(fr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else fr
        # primeiro só acha onde há texto; lê apenas o que tem tamanho de legenda (rótulo miúdo de pôster ou produto não interessa)
        found, _ = own.ocr(img, use_cls=False, use_rec=False)
        spots = [np.array(b, np.float32) for b in found or []]
        spots = [b for b in spots if np.ptp(b[:, 1]) >= img.shape[0] * 0.016]
        if not spots:
            return []
        read_, _ = own.ocr.text_rec(own.ocr.get_crop_img_list(img, spots))
        out = []
        for b, (txt, conf) in zip(spots, read_):
            b = b / k
            if float(conf) > 0.5 and _norm(txt):
                out.append([*map(float, b.min(0)), *map(float, b.max(0)), _norm(txt)])
        return out

    raw, last, job, total = [], None, None, max(int(info.duration / STEP), 1)
    with ThreadPoolExecutor(n) as pool:
        for i, fr in enumerate(_frames(video, info, 1 / STEP)):
            small = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (90, 160), interpolation=cv2.INTER_AREA).astype(np.int16)
            if last is None or np.percentile(np.abs(small - last), 99.5) > 6:
                job, last = pool.submit(read, fr), small
            raw.append((i * STEP, job))
            if i >= 3 * n:                      # não acumula quadros na memória
                raw[i - 3 * n][1].result()
            tell(max(i - 3 * n, 0) / total)
        return [[t, j.result()] for t, j in raw]


def _on_new_clock(raw: list, proj: dict, pieces, total: float) -> list:
    """Leva o que foi lido no vídeo original para o tempo do vídeo novo."""
    edits, line, out, k = {e["id"]: e for e in proj["edits"]}, _timeline(pieces), [], 0
    for i in range(max(int(np.ceil(total / STEP)), 1)):
        t = i * STEP
        while k + 1 < len(line) and t >= line[k][1] + line[k][2]:
            k += 1
        p, clock, d = line[k]
        e = edits.get(p.edit_id) if p.kind == "new" else None
        if e and e.get("scene"):                # cena nova por cima: não tem legenda antiga ali
            out.append((t, []))
            continue
        a, b = (e["t_start"], e["t_end"]) if e else (p.t0, p.t1)
        src = a + (t - clock) * (b - a) / max(d, 1e-3)
        out.append((t, raw[min(max(int(round(src / STEP)), 0), len(raw) - 1)][1] if raw else []))
    return out


def find_old(raw: list, spoken: list[W]) -> list[tuple[float, list]]:
    """[(tempo, caixas)] só do texto que acompanha a fala; rótulos e outros textos ficam de fora."""
    def said(t, txt):
        slack = 4.0 if len(txt) >= 7 else 1.0   # texto longo é inconfundível: aceita legenda fora de sincronia
        ws = [_norm(w.text) for w in spoken if w.t0 - slack <= t <= w.t1 + slack]
        if len(txt) <= 3:
            return txt in ws
        talk = "".join(ws)
        m = difflib.SequenceMatcher(None, txt, talk, autojunk=False)
        return sum(b.size for b in m.get_matching_blocks() if b.size >= 3) >= 0.7 * len(txt)

    hit = [(t, [b for b in bs if said(t, b[4])]) for t, bs in raw]
    # a legenda tem um tamanho só no vídeo: texto bem menor que ela é rótulo, pôster ou letra miúda
    tall = sorted((b[3] - b[1], (b[2] - b[0]) * (b[3] - b[1])) for _, h in hit for b in h)
    if tall:
        half, acc = sum(a for _, a in tall) / 2, 0.0
        for size, a in tall:
            acc += a
            if acc >= half:
                break
        big = lambda bs: [b for b in bs if b[3] - b[1] >= 0.5 * size]
        raw, hit = [(t, big(bs)) for t, bs in raw], [(t, big(bs)) for t, bs in hit]
    out = []
    for i, (t, bs) in enumerate(raw):
        near = [b for _, h in hit[max(0, i - 5):i + 6] for b in h]   # mesma faixa da legenda em ±1 s
        keep = []
        for b in bs:
            h, cy = b[3] - b[1], (b[1] + b[3]) / 2
            if b in hit[i][1] or any(n[1] - 0.8 * h < cy < n[3] + 0.8 * h and 0.5 < (n[3] - n[1]) / max(h, 1) < 2
                                     and b[0] < n[2] + 2 * h and b[2] > n[0] - 2 * h for n in near):
                keep.append(b[:4])
        out.append((t, keep))
    return out


# ---------------------------------------------------------------- desenho

class _Painter:
    def __init__(self, w: int, h: int, lang: str, style: styles.Style, sample: str = ""):
        self.W, self.H, self.lang, self.st = w, h, lang, style
        self.path = self._pick_font(style.font, lang, sample)
        self.size = max(int(min(w * 0.058, h * 0.05) * style.size), 12)
        self.fonts = {}
        self.draw = styles.Drawer(style, self.font)

    @staticmethod
    def _pick_font(name: str, lang: str, sample: str) -> Path:
        """A fonte escolhida, se tiver todas as letras do texto; senão, uma que tenha."""
        from PIL import ImageFont
        want = styles.FONT_DIR / name
        safe = [styles.FONT_DIR / "Montserrat-ExtraBold.ttf", styles.FONT_DIR / "Poppins-Bold.ttf"]
        chars = {c for c in sample if c.isalpha()} or set({"ru": "Жщ", "ja": "あ漢", "zh": "汉字", "ko": "한글"}.get(lang, "Aé"))
        for f in [want, *FONTS.get(lang, []), *safe]:
            if not f.exists():
                continue
            font = ImageFont.truetype(str(f), 32)
            none = bytes(font.getmask("\uffff"))
            if all(bytes(font.getmask(c)) != none for c in chars):
                return f
        return next(f for f in [want, *safe] if f.exists())

    def texts(self, words) -> list[str]:
        return [w.text.upper() if self.st.upper else w.text for w in words]

    def font(self, size):
        from PIL import ImageFont
        if size not in self.fonts:
            self.fonts[size] = ImageFont.truetype(str(self.path), size)
        return self.fonts[size]

    def gap(self, size) -> float:
        extra = size * (0.14 if self.st.mark == "caixa" else 0) + size * self.st.outline
        return 0 if self.lang in NO_SPACE else self.font(size).getlength(" ") + extra

    def layout(self, words, size, room):
        """(linhas, larguras das linhas, largura total, altura total) no tamanho pedido."""
        f = self.font(size)
        sp = self.gap(size)
        width = [f.getlength(t) for t in self.texts(words)]
        full = lambda r: sum(width[i] for i in r) + sp * (len(r) - 1)
        n, every = len(words), list(range(len(words)))
        rows = [every]
        if n > 1 and full(every) > room * 0.62:
            k = min(range(1, n), key=lambda k: max(full(every[:k]), full(every[k:])))
            rows = [every[:k], every[k:]]
            if max(map(full, rows)) > room:
                rows, cur = [], []
                for i in every:
                    if cur and full(cur + [i]) > room:
                        rows.append(cur)
                        cur = []
                    cur.append(i)
                rows.append(cur)
        lens = [full(r) for r in rows]
        return rows, lens, max(lens) + 1.1 * size, int(size * 1.28) * len(rows) + 0.64 * size

    def rect(self, cue: Cue, area, y: float):
        """Caixa da legenda e tamanho da letra. Com texto antigo embaixo, a caixa cobre ele todo."""
        size, room = self.size, self.W * 0.86
        _, _, w, h = self.layout(cue.words, size, room)
        if not area:
            x0, y0, x1, y1 = self.W / 2 - w / 2, y - h / 2, self.W / 2 + w / 2, y + h / 2
        else:
            aw, ah = area[2] - area[0], area[3] - area[1]
            for big in range(int(size * 2.3), size, -1):   # letra maior quando o espaço permite
                _, _, bw, bh = self.layout(cue.words, big, max(aw - 1.1 * big, room))
                if bw <= max(aw, w) and bh <= max(ah, h):
                    size, w, h = big, bw, bh
                    break
            cx, cy = (area[0] + area[2]) / 2, (area[1] + area[3]) / 2
            if abs(cx - self.W / 2) < self.W * 0.15:
                half = max(self.W / 2 - area[0], area[2] - self.W / 2, w / 2)
                x0, x1 = self.W / 2 - half, self.W / 2 + half
            else:
                x0, x1 = min(area[0], cx - w / 2), max(area[2], cx + w / 2)
            y0, y1 = min(area[1], cy - h / 2), max(area[3], cy + h / 2)
        bw, bh = min(int(x1 - x0), self.W - 4), min(int(y1 - y0), self.H - 4)
        return int(np.clip(x0, 2, self.W - bw - 2)), int(np.clip(y0, 2, self.H - bh - 2)), bw, bh, size

    def paint(self, fr, cid, cue: Cue, active: int, rect, solid: bool, age: float) -> None:
        """Desenha a legenda no quadro. `solid`: esconde o texto antigo que está embaixo."""
        x, y, w, h, size = rect
        rows, lens, _, _ = self.layout(cue.words, size, max(w - 1.1 * size, 10) if w > self.W * 0.86 else self.W * 0.86)
        if max(lens) > w:
            rows, lens, _, _ = self.layout(cue.words, size, max(w - 0.6 * size, 10))
        styles.paste(fr, self.draw.box(w, h, self.size, solid), x, y)
        im = self.draw.text(cid, self.texts(cue.words), rows, lens, w, h, size, int(size * 1.28), self.gap(size), active)
        im, down = styles.animate(im, self.st.anim, age, size)
        p = self.draw.pad(size)
        styles.paste(fr, im, x - p, int(y - p + down))


def _letters(roi: np.ndarray, h: float) -> np.ndarray:
    """Máscara só das letras: traços finos que se destacam do fundo, ou cor viva de destaque, com contorno e brilho."""
    import cv2
    k = max(int(h * 0.42) | 1, 5)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    chan = roi.min(axis=2)                       # letra branca tem todos os canais altos
    light = cv2.morphologyEx(chan, cv2.MORPH_TOPHAT, ker)
    val = cv2.morphologyEx(roi.max(axis=2), cv2.MORPH_TOPHAT, ker)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    neon = (hsv[..., 0] > 22) & (hsv[..., 0] < 75) & (hsv[..., 1] > 110) & (hsv[..., 2] > 130)
    m = (((light > 14) & (chan > 135)) | ((val > 40) & (hsv[..., 2] > 170)) | neon).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    g = max(int(h * 0.20), 2)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))


def _erase(fr: np.ndarray, boxes: list) -> None:
    """Apaga só as letras e reconstrói o fundo a partir dos vizinhos de cada traço."""
    import cv2
    H, Wd = fr.shape[:2]
    for x0, y0, x1, y1 in boxes:
        h = min(y1 - y0, x1 - x0)
        a, b = max(int(x0 - 0.35 * h), 0), min(int(x1 + 0.35 * h), Wd)
        c, d = max(int(y0 - 0.5 * h), 0), min(int(y1 + 0.5 * h), H)
        m = max(int(0.4 * h), 6)
        A, B, C, D = max(a - m, 0), min(b + m, Wd), max(c - m, 0), min(d + m, H)
        roi = fr[C:D, A:B].copy()
        mask = np.zeros(roi.shape[:2], np.uint8)
        mask[c - C:d - C, a - A:b - A] = _letters(roi, h)[c - C:d - C, a - A:b - A]
        if not mask.any():
            continue
        k = min(1.0, 36 / max(h, 1))
        sm = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        sk = (cv2.resize(mask, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        fill = cv2.resize(cv2.inpaint(sm, sk, 3, cv2.INPAINT_TELEA), (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_CUBIC)
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(h * 0.03, 0.8))[..., None]
        soft = np.maximum(soft, mask[..., None])
        fr[C:D, A:B] = (roi * (1 - soft) + fill * soft).astype(np.uint8)


def _blocks(boxes: list) -> list:
    """Junta linhas vizinhas em blocos, já com a folga da sombra."""
    out = [(b[0] - 0.25 * (b[3] - b[1]), b[1] - 0.14 * (b[3] - b[1]), b[2] + 0.25 * (b[3] - b[1]),
            b[3] + 0.30 * (b[3] - b[1]), b[3] - b[1]) for b in boxes]
    joined = True
    while joined:
        joined = False
        for i in range(len(out)):
            for k in range(i + 1, len(out)):
                a, b = out[i], out[k]
                near = 0.4 * min(a[4], b[4])
                if a[1] - near < b[3] and b[1] - near < a[3] and a[0] - 2 * near < b[2] and b[0] - 2 * near < a[2]:
                    out[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]))
                    del out[k]
                    joined = True
                    break
            if joined:
                break
    return out


def _fill_gaps(cues: list[Cue], old: list) -> None:
    """Enquanto houver texto antigo na tela, a legenda nova fica por cima dele."""
    marks = [t for t, b in old if b]
    for i, c in enumerate(cues):
        end = cues[i + 1].t0 if i + 1 < len(cues) else c.t1 + 1.5
        if end > c.t1 and any(c.t1 - STEP <= t <= end for t in marks):
            last = max(t for t in marks if t <= end + STEP)
            c.t1 = min(end, max(c.t1, last + 2 * STEP), c.t1 + 1.5)
    if cues and cues[0].t0 < 1.5 and any(t < cues[0].t0 for t in marks):
        cues[0].t0 = 0.0


def _places(cues: list[Cue], old: list, info, painter: _Painter) -> list[list]:
    """Para cada legenda, [(a partir de quando, retângulo)]: por cima da antiga, seguindo se ela mudar de lugar."""
    def main(boxes):
        blocks = [b for b in _blocks(boxes) if b[3] - b[1] <= info.height * 0.30]
        return max(blocks, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if blocks else None

    mids = [(b[1] + b[3]) / 2 for _, bs in old for b in bs]
    prev = float(np.median(mids)) if mids else info.height * 0.80
    fixed = {"top": 0.16, "middle": 0.5, "bottom": 0.80}.get(painter.st.pos)
    if fixed and not mids:
        prev = info.height * fixed
    seen = [(t, main(bs)) for t, bs in old]
    out, last = [], None
    for c in cues:
        runs = []    # trechos em que o texto antigo fica no mesmo lugar: [início, fim, caixas]
        for t, area in seen:
            if not area or not c.t0 - 1.5 * STEP <= t <= c.t1 + 1.5 * STEP:
                continue
            cy = (area[1] + area[3]) / 2
            if runs and abs(cy - runs[-1][3]) < info.height * 0.07:
                runs[-1][1] = t
                runs[-1][2].append(area)
            else:
                runs.append([t, t, [area], cy])
        inside = [r for r in runs if r[1] >= c.t0 and r[0] < c.t1] or runs[:1]
        spots = []
        for k, r in enumerate(inside):
            area = tuple(f(b[n] for b in r[2]) for n, f in enumerate((min, min, max, max)))
            prev = (area[1] + area[3]) / 2
            rect = painter.rect(c, area, prev)
            if last and rect[4] == last[4] and rect[3] == last[3] and abs(rect[1] - last[1]) <= 6:
                rect = (rect[0], last[1], *rect[2:])   # evita tremidinha de poucos pixels
            last = rect
            spots.append((c.t0 if k == 0 else r[0] - STEP / 2, rect, True))
        out.append(spots or [(c.t0, painter.rect(c, None, prev), False)])
    return out


def _analyse(src: Path, proj: dict, pieces, lang: str, cover: bool, info, workdir: Path, progress) -> tuple[list, list]:
    """Tempo das palavras e lugar das legendas antigas. Guarda o resultado para trocar só o estilo sem refazer tudo."""
    f, stat = workdir / "legenda_dados.json", src.stat()
    sign = [stat.st_size, int(stat.st_mtime), lang, [e["new_text"] for e in proj["edits"]]]
    try:
        saved = json.loads(f.read_text(encoding="utf-8"))
        if saved["sign"] != sign:
            saved = {}
    except (OSError, ValueError, KeyError):
        saved = {}
    if "words" not in saved:
        if progress:
            progress(0.0, desc="Marcando o tempo das novas legendas…")
        a16 = media.to_wav(src, workdir / "final_16k.wav", sr=16000, channels=1)
        saved["words"] = [[w.text, w.t0, w.t1, w.edit] for w in new_words(proj, pieces, a16, lang)]
    if cover and "old" not in saved:
        whole = media.VideoInfo(**proj["info"])
        raw = _on_new_clock(screen_text(workdir.parent / proj["video"], whole, progress), proj, pieces, info.duration)
        saved["old"] = [[t, [[float(v) for v in b] for b in bs]] for t, bs in find_old(raw, old_words(proj, pieces))]
    f.write_text(json.dumps({**saved, "sign": sign}, ensure_ascii=False), encoding="utf-8")
    return [W(*w) for w in saved["words"]], [(t, [tuple(b) for b in bs]) for t, bs in saved["old"]] if cover else []


def preview(fr: np.ndarray, text: str, style: dict | None, lang: str = "pt", cover: bool = False) -> np.ndarray:
    """Um quadro BGR com a legenda no estilo escolhido."""
    st = styles.load(style)
    H, Wd = fr.shape[:2]
    p = _Painter(Wd, H, lang, st, text)
    cue = make_cues([W(t, i * 0.4, i * 0.4 + 0.4) for i, t in enumerate(text.split())], lang, st.words, st.size)[0]
    y = H * {"top": 0.16, "middle": 0.5}.get(st.pos if not cover else "", 0.80)
    fr = fr.copy()
    p.paint(fr, 0, cue, min(1, len(cue.words) - 1), p.rect(cue, None, y), cover, 9)
    return fr


def apply(src: Path, out: Path, proj: dict, pieces, lang: str, cover: bool, workdir: Path, crf: int = 18, progress=None) -> dict:
    info = media.probe(src)
    st = styles.load(proj.get("caption_style"))
    words, old = _analyse(src, proj, pieces, lang, cover, info, workdir, progress)
    cues = make_cues(words, lang, st.words, st.size)
    painter = _Painter(info.width, info.height, lang, st, "".join(w.text for w in words))
    _fill_gaps(cues, old)
    rects = _places(cues, old, info, painter)

    enc = subprocess.Popen(
        [media.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{info.width}x{info.height}",
         "-r", f"{info.fps:.3f}", "-i", "-", "-i", str(src), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset",
         "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE, stderr=open(workdir / "legenda.log", "wb"))
    total, ci = max(int(info.duration * info.fps), 1), 0

    def clean(n, fr):
        """Apaga a legenda antiga: é a parte pesada, e cada quadro é independente."""
        fr = fr.copy()
        if old:
            i = int(n / info.fps / STEP)
            seen = {tuple(b) for j in (i - 1, i, i + 1) if 0 <= j < len(old) for b in old[j][1]}
            _erase(fr, _merge(list(seen)))
        return fr

    try:
        for n, fr in enumerate(_ahead(clean, _frames(src, info))):
            t = n / info.fps
            while ci < len(cues) and t >= cues[ci].t1:
                ci += 1
            if ci < len(cues) and t >= cues[ci].t0:
                c = cues[ci]
                act = max((k for k, w in enumerate(c.words) if t >= w.t0), default=0)
                k = max(k for k, spot in enumerate(rects[ci]) if k == 0 or t >= spot[0])
                painter.paint(fr, (ci, k), c, act if lang not in NO_SPACE else -1, rects[ci][k][1], rects[ci][k][2],
                              t - c.t0 if c.t0 > 0.05 else 9)   # a 1ª já aparece pronta, para a capa do vídeo
            enc.stdin.write(fr.tobytes())
            if progress and n % 60 == 0:
                progress(min(n / total, 1.0), desc=f"Escrevendo as novas legendas… {min(100 * n // total, 100)}%")
        enc.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    if enc.wait() != 0:
        raise RuntimeError("a gravação das legendas falhou: "
                           + (workdir / "legenda.log").read_text(encoding="utf-8", errors="replace")[-300:])
    write_srt(cues, out.with_suffix(".srt"), lang)
    return {"cues": len(cues), "covered": sum(1 for _, b in old if b) * STEP}


def _ahead(fn, items):
    """fn(n, item) em vários núcleos, devolvendo na ordem."""
    import cv2
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    n, before, wait = power.workers(8), cv2.getNumThreads(), deque()
    cv2.setNumThreads(1)                 # o ganho vem de tratar vários quadros juntos
    try:
        with ThreadPoolExecutor(n) as pool:
            for i, x in enumerate(items):
                wait.append(pool.submit(fn, i, x))
                if len(wait) > 2 * n:
                    yield wait.popleft().result()
            while wait:
                yield wait.popleft().result()
    finally:
        cv2.setNumThreads(before)


def _merge(boxes: list) -> list:
    """Junta caixas que se sobrepõem, para apagar cada área uma vez só."""
    out = []
    for b in sorted(boxes):
        for i, o in enumerate(out):
            ov = min(b[3], o[3]) - max(b[1], o[1])
            if ov > 0.5 * min(b[3] - b[1], o[3] - o[1]) and b[0] <= o[2] + 4:
                out[i] = (min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3]))
                break
        else:
            out.append(b)
    return out


def write_srt(cues: list[Cue], path: Path, lang: str) -> None:
    def ts(t):
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    glue = "" if lang in NO_SPACE else " "
    path.write_text("\n".join(f"{i}\n{ts(c.t0)} --> {ts(c.t1)}\n{glue.join(w.text for w in c.words)}\n"
                              for i, c in enumerate(cues, 1)), encoding="utf-8")
