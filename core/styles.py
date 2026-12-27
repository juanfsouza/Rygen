"""Estilos de legenda: fontes, cores, caixas, destaque da palavra falada e animações."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "fontes"
FONTS = {
    "Montserrat (moderna)": "Montserrat-ExtraBold.ttf", "Poppins (limpa)": "Poppins-Bold.ttf",
    "Inter (discreta)": "Inter-Bold.ttf", "Rubik (arredondada forte)": "Rubik-ExtraBold.ttf",
    "Archivo Black (pesada)": "ArchivoBlack.ttf", "Anton (impacto)": "Anton.ttf",
    "Bebas Neue (alta e fina)": "BebasNeue.ttf", "Oswald (condensada)": "Oswald-SemiBold.ttf",
    "Fredoka (simpática)": "Fredoka-SemiBold.ttf", "Bangers (quadrinhos)": "Bangers.ttf",
    "Permanent Marker (pincel)": "PermanentMarker.ttf", "Playfair (elegante)": "PlayfairDisplay-BoldItalic.ttf",
}
FONT_LABEL = {v: k for k, v in FONTS.items()}
POSITIONS = {"Automática": "auto", "Em cima": "top", "No meio": "middle", "Embaixo": "bottom"}
WORDS = {"Padrão do estilo": 0, "1 palavra por vez": 1, "Até 2 palavras": 2, "Até 3 palavras": 3, "Até 5 palavras": 5}


@dataclass
class Style:
    font: str = "Poppins-Bold.ttf"
    color: str = "#FFFFFF"
    active: str = "#FFE228"
    mark: str = "cor"          # palavra falada: cor | caixa | linha | nenhum
    box: str = ""              # cor da caixa de fundo; vazio = sem caixa
    box_alpha: float = 0.92
    outline: float = 0.0       # contorno, em fração do tamanho da letra
    outline_color: str = "#000000"
    shadow: float = 0.0        # sombra suave
    glow: str = ""             # cor do brilho
    anim: str = ""             # pop | subir | fade
    upper: bool = False
    size: float = 1.0
    words: int = 0             # máximo de palavras por vez; 0 = frase curta
    pos: str = "auto"


PRESETS = {
    "Clássica": Style(box="#0E0E10"),
    "Viral": Style("Montserrat-ExtraBold.ttf", active="#22E06B", outline=.13, shadow=.5, anim="pop", upper=True,
                   size=1.12, words=3),
    "Destaque em caixa": Style("Montserrat-ExtraBold.ttf", active="#7C3AED", mark="caixa", outline=.09, shadow=.45,
                               anim="pop", upper=True, size=1.08, words=4),
    "Palavra por palavra": Style("ArchivoBlack.ttf", color="#FFE228", active="#FFE228", mark="nenhum", outline=.12,
                                 shadow=.5, anim="pop", upper=True, size=1.7, words=1),
    "Impacto": Style("Anton.ttf", active="#FF3B30", outline=.10, shadow=.6, anim="subir", upper=True, size=1.35, words=4),
    "Neon": Style("Rubik-ExtraBold.ttf", active="#FFF04D", glow="#19D3FF", shadow=.3, anim="fade", size=1.1, words=4),
    "Minimalista": Style("Inter-Bold.ttf", mark="nenhum", shadow=.7, anim="fade", size=.85),
    "Caixa clara": Style("Poppins-Bold.ttf", color="#16181D", active="#E11D48", box="#FFFFFF", box_alpha=.97, anim="subir"),
    "Cinema": Style("BebasNeue.ttf", active="#FFC53D", mark="linha", shadow=.8, anim="fade", upper=True, size=1.35),
    "Elegante": Style("PlayfairDisplay-BoldItalic.ttf", active="#F3C98B", shadow=.75, anim="fade", size=1.12),
    "Divertida": Style("Bangers.ttf", active="#FFD60A", outline=.14, outline_color="#1B1464", anim="pop", upper=True,
                       size=1.3, words=3),
    "Pincel": Style("PermanentMarker.ttf", active="#FF8A00", outline=.08, shadow=.5, anim="subir", size=1.08, words=4),
}
DEFAULT = "Clássica"


def rgb(c: str) -> tuple[int, int, int]:
    """Aceita #RGB, #RRGGBB e rgb(a)(…), que é como a tela pode devolver a cor."""
    c = (c or "").strip()
    n = re.findall(r"[\d.]+", c) if c.lower().startswith("rgb") else None
    if n and len(n) >= 3:
        return tuple(min(255, max(0, int(float(x)))) for x in n[:3])
    h = c.lstrip("#")
    h = "".join(x * 2 for x in h) if len(h) in (3, 4) else h
    try:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return 255, 255, 255


def custom(preset: str, **changes) -> dict:
    """Estilo pronto + ajustes da pessoa, em formato que dá para salvar."""
    st = PRESETS.get(preset, PRESETS[DEFAULT])
    return {"preset": preset, **asdict(replace(st, **{k: v for k, v in changes.items() if v is not None}))}


def load(d: dict | None) -> Style:
    d = d or {}
    return Style(**{k: d[k] for k in Style.__dataclass_fields__ if k in d})


class Drawer:
    """Desenha a caixa e o texto de uma legenda (RGBA), com folga em volta para contorno, brilho e animação."""

    def __init__(self, style: Style, font_getter):
        self.st, self.font = style, font_getter
        self.cache: dict = {}

    def pad(self, size: int) -> int:
        return int(size * 0.7)

    def box(self, w: int, h: int, size: int, solid: bool) -> np.ndarray | None:
        """`solid`: há texto antigo embaixo, então precisa esconder mesmo nos estilos sem caixa."""
        if not self.st.box and not solid:
            return None
        key = ("box", w, h, solid)
        if key not in self.cache:
            from PIL import Image, ImageDraw
            fill = rgb(self.st.box) if self.st.box else (14, 14, 16)
            a = max(self.st.box_alpha, 0.93) if solid else self.st.box_alpha
            im = Image.new("RGBA", (w * 2, h * 2), (*fill, 0))
            ImageDraw.Draw(im).rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), radius=int(size * 0.9), fill=(*fill, int(255 * a)))
            self.cache[key] = np.array(im.resize((w, h), Image.LANCZOS))
        return self.cache[key]

    def text(self, key, texts, rows, lens, w: int, h: int, size: int, lh: int, sp: float, active: int) -> np.ndarray:
        key = ("t", key, active)
        if key in self.cache:
            return self.cache[key]
        if len(self.cache) > 80:
            self.cache.clear()
        from PIL import Image, ImageDraw, ImageFilter
        st, f, P = self.st, self.font(size), self.pad(size)
        W, H = w + 2 * P, h + 2 * P
        spots, top = [], P + (h - lh * len(rows)) / 2
        for r, (row, ln) in enumerate(zip(rows, lens)):
            x, y = P + (w - ln) / 2, top + r * lh + lh / 2
            for i in row:
                n = f.getlength(texts[i])
                spots.append((i, x, y, n))
                x += n + sp
        cap = f.getbbox("H", anchor="lm")      # centraliza pela altura real das maiúsculas
        dy = -(cap[1] + cap[3]) / 2
        edge = max(int(size * st.outline), 1) if st.outline else 0
        clear = lambda c: Image.new("RGBA", (W, H), (*c, 0))

        def write(im, color=None, stroke=0):
            d = ImageDraw.Draw(im)
            for i, x, y, _ in spots:
                on = i == active and st.mark in ("cor", "linha")
                c = color or (rgb(st.active) if on else rgb(st.color))
                d.text((x, y + dy), texts[i], font=f, anchor="lm", fill=(*c, 255), stroke_width=stroke, stroke_fill=(*c, 255))

        out = clear((0, 0, 0))
        if st.shadow:
            sh = clear((0, 0, 0))
            write(sh, (0, 0, 0), edge + max(size // 24, 1))
            sh = sh.filter(ImageFilter.GaussianBlur(size * 0.10))
            moved = clear((0, 0, 0))
            moved.paste(sh, (0, int(size * 0.06)))
            a = moved.getchannel("A").point(lambda v: min(255, int(v * 1.6 * st.shadow)))
            moved.putalpha(a)
            out.alpha_composite(moved)
        if st.glow:
            g = rgb(st.glow)
            for blur, k in ((0.28, 1.0), (0.10, 1.3)):
                gl = clear(g)
                write(gl, g, max(size // 16, 1))
                gl = gl.filter(ImageFilter.GaussianBlur(size * blur))
                gl.putalpha(gl.getchannel("A").point(lambda v, k=k: min(255, int(v * k))))
                out.alpha_composite(gl)
        if st.mark in ("caixa", "linha"):
            for i, x, y, n in spots:
                if i != active:
                    continue
                d = ImageDraw.Draw(out)
                if st.mark == "caixa":
                    d.rounded_rectangle((x - size * .16, y - lh * .49, x + n + size * .16, y + lh * .49),
                                        radius=int(size * .24), fill=(*rgb(st.active), 255))
                else:
                    d.rounded_rectangle((x, y + size * .44, x + n, y + size * .54), radius=int(size * .05),
                                        fill=(*rgb(st.active), 255))
        if edge:
            write(out, rgb(st.outline_color), edge)
        write(out)
        self.cache[key] = np.array(out)
        return self.cache[key]


def animate(im: np.ndarray, kind: str, age: float, size: int) -> tuple[np.ndarray, float]:
    """(imagem, deslocamento vertical) do texto `age` segundos depois de entrar."""
    import cv2
    T = 0.16
    if not kind or age >= T:
        return im, 0.0
    p = max(age, 0) / T
    out = im.copy()
    out[..., 3] = (out[..., 3] * min(1.0, (0.55 if kind != "fade" else 0.25) + p * (1.6 if kind != "fade" else 0.75))).astype(np.uint8)
    if kind == "subir":
        return out, size * 0.45 * (1 - p) ** 2
    if kind == "pop":
        c = 1.9
        k = 1 + (c + 1) * (p - 1) ** 3 + c * (p - 1) ** 2      # passa um pouco do tamanho e volta
        k = 0.72 + 0.28 * k
        h, w = im.shape[:2]
        M = np.float32([[k, 0, w / 2 * (1 - k)], [0, k, h / 2 * (1 - k)]])
        pre = out.astype(np.float32)
        pre[..., :3] *= pre[..., 3:] / 255
        pre = cv2.warpAffine(pre, M, (w, h), flags=cv2.INTER_LINEAR)
        pre[..., :3] /= np.maximum(pre[..., 3:] / 255, 1e-3)
        out = np.clip(pre, 0, 255).astype(np.uint8)
    return out, 0.0


def paste(fr: np.ndarray, im: np.ndarray | None, x: int, y: int) -> None:
    """Cola RGBA num quadro BGR, cortando o que sair da tela."""
    if im is None:
        return
    H, W = fr.shape[:2]
    h, w = im.shape[:2]
    a, b, c, d = max(x, 0), min(x + w, W), max(y, 0), min(y + h, H)
    if a >= b or c >= d:
        return
    cut = im[c - y:d - y, a - x:b - x]
    al = cut[..., 3:].astype(np.float32) / 255
    fr[c:d, a:b] = (fr[c:d, a:b] * (1 - al) + cut[..., 2::-1] * al).astype(np.uint8)
