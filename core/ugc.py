"""Criar UGC: foto + voz -> pessoa falando, usando a página grátis do SoulX-FlashHead no Hugging Face."""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import requests

from . import assemble, captions, media

ROOT = Path(__file__).resolve().parent.parent
SPACE = "Soul-AILab/SoulX-FlashHead"
FPS, SIDE = 25, 512
MAX_PART = 10.0            # s por pedido: a página corta o que passa de 60 s de placa
SIZES = {"Vertical 9:16 (Reels, TikTok, Shorts)": (1080, 1920), "Quadrado 1:1 (feed)": (1080, 1080),
         "Horizontal 16:9 (YouTube)": (1920, 1080)}
BODY_SPACE = "hugging-apps/vidu-s3-avatar"
BODY_PART = 6.0            # s por pedido: trechos curtos cabem mais vezes na cota grátis
QUALITY = {"Corpo e mãos (Vidu S3, mais real)": "body", "Só o rosto (SoulX, rende mais)": "pro",
           "Só o rosto, rápido": "lite"}
PAUSE = 0.28               # s entre as frases


class UgcError(RuntimeError):
    pass


class QuotaError(UgcError):
    pass


# ---------------------------------------------------------------- conta

def account() -> str | None:
    """Nome da conta do Hugging Face conectada neste PC."""
    from huggingface_hub import HfApi, get_token
    if not get_token():
        return None
    try:
        return HfApi().whoami().get("name")
    except Exception:
        return None


def connect(token: str) -> str:
    from huggingface_hub import HfApi, login
    token = (token or "").strip()
    if not token.startswith("hf_"):
        raise UgcError("A chave do Hugging Face começa com hf_. Copie de novo.")
    try:
        name = HfApi(token=token).whoami()["name"]
    except Exception as err:
        raise UgcError("O Hugging Face não aceitou essa chave. Crie outra do tipo Read e tente de novo.") from err
    new = {"skip_if_logged_in": False} if "skip_if_logged_in" in inspect.signature(login).parameters else {}
    login(token=token, add_to_git_credential=False, **new)    # fica na pasta do usuário do Windows, fora da pasta do Rygen
    return name


# ---------------------------------------------------------------- foto

def find_face(img: np.ndarray) -> tuple[float, float, float, float] | None:
    """Maior rosto da foto: x, y, largura, altura."""
    import cv2
    h, w = img.shape[:2]
    k = min(1.0, 640 / max(h, w))
    small = cv2.resize(img, (max(int(w * k), 1), max(int(h * k), 1)), interpolation=cv2.INTER_AREA)
    # lê pelo Python: o OpenCV não abre caminhos com acento no Windows
    model = np.frombuffer((ROOT / "modelos" / "rosto_yunet.onnx").read_bytes(), np.uint8)
    det = cv2.FaceDetectorYN.create("onnx", model, np.empty(0, np.uint8), (small.shape[1], small.shape[0]), 0.6)
    faces = det.detect(small)[1]
    if faces is None:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])[:4] / k
    return float(x), float(y), float(fw), float(fh)


def read_photo(path: str | Path) -> np.ndarray:
    import cv2
    from PIL import Image, ImageOps
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception as err:
        raise UgcError("Não consegui abrir a foto. Use JPG ou PNG.") from err
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def frame_photo(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Corta a foto no formato do vídeo e diz qual quadrado, em volta do rosto, será animado."""
    import cv2
    W, H = size
    face = find_face(img)
    if face is None:
        raise UgcError("Não achei um rosto de frente na foto. Use uma foto nítida, com a pessoa olhando para a câmera.")
    x, y, fw, fh = face
    ih, iw = img.shape[:2]
    k = max(W / iw, H / ih)
    area = (0, 0, W, H)
    if fh * k * 1.5 > min(W, H):      # rosto grande demais: mostra a foto inteira sobre ela mesma desfocada
        k = min(W / iw, H / ih)
        w, h = round(iw * k), round(ih * k)
        px, py = (W - w) // 2, (H - h) // 2
        z = max(W / iw, H / ih)
        back = cv2.resize(img, (max(round(iw * z), W), max(round(ih * z), H)))
        oy, ox = (back.shape[0] - H) // 2, (back.shape[1] - W) // 2
        small = cv2.resize(back[oy:oy + H, ox:ox + W], (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        out = (cv2.resize(cv2.GaussianBlur(small, (0, 0), 9), (W, H)) * 0.6).astype(np.uint8)
        out[py:py + h, px:px + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        cx, cy, area = -px / k, -py / k, (px, py, w, h)
    else:
        cw, ch = W / k, H / k
        cx = min(max(x + fw / 2 - cw / 2, 0), iw - cw)
        cy = min(max(y + fh / 2 - ch * 0.40, 0), ih - ch)
        out = cv2.resize(img[round(cy):round(cy + ch), round(cx):round(cx + cw)], (W, H),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    fx, fy, fh = (x + fw / 2 - cx) * k, (y + fh / 2 - cy) * k, fh * k
    ax, ay, aw, ah = area
    side = int(min(max(fh * 1.9, SIDE * 0.7), aw, ah))
    if fh * 1.15 > side:
        raise UgcError("O rosto ocupa quase a foto toda. Use uma foto mais aberta, com cabelo e ombros aparecendo.")
    bx = int(min(max(fx - side / 2, ax), ax + aw - side))
    by = int(min(max(fy - side * 0.47, ay), ay + ah - side))
    return out, (bx, by, side)


def frame_body(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], bool]:
    """Modo corpo: devolve a foto que vai para a nuvem, o fundo do vídeo, onde o vídeo encaixa e se encheu a tela.

    Se cortar no formato tiraria muito da pessoa (as mãos, por exemplo), mantém a foto inteira sobre um fundo desfocado."""
    import cv2
    W, H = size
    face = find_face(img)
    if face is None:
        raise UgcError("Não achei um rosto na foto. Use uma foto nítida, com a pessoa olhando para a câmera.")
    x, y, fw, fh = face
    ih, iw = img.shape[:2]
    full = min(iw / ih, W / H) / max(iw / ih, W / H) >= 0.8
    if full:
        w, h = (iw, iw * H / W) if iw / ih < W / H else (ih * W / H, ih)
        cx = min(max(x + fw / 2 - w / 2, 0), iw - w)
        cy = min(max(y + fh / 2 - h * 0.36, 0), ih - h)
        img, box = img[round(cy):round(cy + h), round(cx):round(cx + w)], (0, 0, W, H)
        back = np.zeros((H, W, 3), np.uint8)
    else:
        k = min(W / iw, H / ih)
        w, h = round(iw * k) // 2 * 2, round(ih * k) // 2 * 2
        box = ((W - w) // 2, (H - h) // 2, w, h)
        z = max(W / iw, H / ih)
        big = cv2.resize(img, (max(round(iw * z), W), max(round(ih * z), H)))
        oy, ox = (big.shape[0] - H) // 2, (big.shape[1] - W) // 2
        small = cv2.resize(big[oy:oy + H, ox:ox + W], (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        back = (cv2.resize(cv2.GaussianBlur(small, (0, 0), 9), (W, H)) * 0.6).astype(np.uint8)
    k = min(1.0, 1536 / max(img.shape[:2]))
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return img, back, box, full


# ---------------------------------------------------------------- áudio

_SPEECH = re.compile(r"^(fala|falas|voz|locu[cç][aã]o|[aá]udio|narra[cç][aã]o|speech|voice|dialogue|di[aá]logo|texto falado|gui[oó]n)\b", re.I)
_ACTION = re.compile(r"^(cena|cenas|a[cç][aã]o|gestos?|visual|imagem|v[ií]deo|scene|action|escena|acci[oó]n)\b", re.I)
_SKIP = re.compile(r"^(texto na tela|texto em tela|legenda|texto en pantalla|on.?screen text|tempo|time|tiempo|dura[cç][aã]o|"
                   r"cta|observa[cç][aã]o|obs|nota|m[uú]sica|trilha|t[ií]tulo)\b[^:]{0,25}:", re.I)
_TIME = re.compile(r"^\W*\d+([:.,]\d+)?\s*(s|seg\w*)?\s*([-–—a]|até)\s*\d+([:.,]\d+)?\s*(s|seg\w*)?\W*$", re.I)


def _unquote(t: str) -> str:
    t = re.sub(r"[*_`]{1,3}", "", t).strip()
    q = re.findall(r"[“\"«]([^”\"»]+)[”\"»]", t)
    return " ".join(x.strip() for x in q) if q and sum(map(len, q)) > len(t) * 0.6 else t


def parse_script(text: str) -> tuple[list[dict], bool]:
    """Separa o que é falado do que é cena. Aceita tabela (Tempo | Cena | Fala), linhas "Fala: ..." e [gestos] no texto.

    Devolve [{"say": fala, "do": cena}] e se era um roteiro."""
    rows = [ln for ln in text.splitlines() if ln.strip()]
    cells = [[c.strip() for c in re.split(r"\t|\|", ln.strip().strip("|"))] for ln in rows]
    head = next((i for i, c in enumerate(cells) if len(c) > 1 and any(_SPEECH.match(re.sub(r"\W+", " ", x).strip()) for x in c)
                 and sum(map(len, c)) < 90), None)
    if head is not None:
        names = [re.sub(r"\W+", " ", x).strip() for x in cells[head]]
        say = next(i for i, x in enumerate(names) if _SPEECH.match(x))
        do = next((i for i, x in enumerate(names) if _ACTION.match(x)), None)
        out = []
        for c in cells[head + 1:]:
            if len(c) <= say or set("".join(c)) <= set("-: "):
                continue
            t = _unquote(c[say])
            if re.search(r"\w", t):
                out.append({"say": t, "do": c[do] if do is not None and do < len(c) else ""})
        if out:
            return out, True
    labels = [re.match(r"^\W*([^:]{2,30}):\s*(.*)$", ln) for ln in rows]
    if any(m and _SPEECH.match(m[1].strip()) for m in labels):
        out, do = [], ""
        for m in labels:
            if m and _ACTION.match(m[1].strip()):
                do = m[2].strip()
            elif m and _SPEECH.match(m[1].strip()) and re.search(r"\w", m[2]):
                out.append({"say": _unquote(m[2]), "do": do})
                do = ""
        return out, True
    keep = [ln for ln in rows if not _SKIP.match(ln.strip()) and not _TIME.match(ln.strip())]
    out = []
    for ln in keep:
        for do, say in re.findall(r"(?:\[([^\]]+)\])?([^\[]*)", ln):
            if re.search(r"\w", say):
                out.append({"say": _unquote(say), "do": do.strip()})
            elif do.strip() and out:
                out[-1]["do"] = (out[-1]["do"] + "; " + do.strip()).strip("; ")
    return out, len(keep) < len(rows) or "[" in text


def sentences(text: str, longest: int = 220) -> list[str]:
    """Frases do roteiro; as muito longas são divididas na vírgula."""
    out = []
    # "Dra. Jolie" não é fim de frase
    text = re.sub(r"\b(Dr|Dra|Drs|Sr|Sra|Srta|Prof|Profa|Mr|Mrs|Ms|St|Sto|Sta|Dott|Dott\.ssa|Mme|vs|etc|aprox|n[ºo])\.\s+(?=\S)", "\\1.\u00a0", text,
                  flags=re.I)
    for s in re.split(r"(?<=[.!?…。！？])[ \t]+|\n+", text.strip()):
        s = s.strip()
        while len(s) > longest:
            cut = max(s.rfind(", ", 40, longest), s.rfind("; ", 40, longest))
            cut = cut + 1 if cut > 0 else (s.rfind(" ", 40, longest) if s.rfind(" ", 40, longest) > 0 else longest)
            out.append(s[:cut].strip())
            s = s[cut:].strip()
        if re.search(r"\w", s):
            out.append(s)
    return [s.replace("\u00a0", " ") for s in out]


def join_voice(wavs: list[Path], out: Path) -> list[dict]:
    """Junta as frases com uma pausa curta. Devolve onde cada uma ficou."""
    parts, spans, clock, sr = [], [], 0, 48000
    for k, w in enumerate(wavs):
        mono, _ = media.read_audio(media.to_wav(w, Path(w).with_suffix(".48.wav"), sr=sr, channels=1))
        x = assemble.trim_silence(mono, sr)
        gap = np.zeros((int(sr * (PAUSE if k < len(wavs) - 1 else 0.35)), 1), np.float32)
        spans.append({"t0": clock / sr, "t1": (clock + len(x)) / sr, "end": (clock + len(x) + len(gap)) / sr})
        parts += [x.reshape(-1, 1), gap]
        clock += len(x) + len(gap)
    assemble.save_wav(out, np.concatenate(parts), sr)
    return spans


def split_parts(wav: Path, bounds: list[float], longest: float = MAX_PART) -> list[tuple[float, float]]:
    """Trechos de até `longest` s, cortados entre frases ou, se a frase for longa, no ponto mais quieto."""
    x, sr = media.read_audio(wav)
    x = x.mean(axis=1)
    total, out, a = len(x) / sr, [], 0.0
    while total - a > longest:
        ok = [b for b in bounds if a + longest * 0.3 <= b <= a + longest and total - b > 1]
        if ok:
            b = ok[-1]
        else:
            win, lo, hi = int(sr * .1), int((a + longest * .55) * sr), int((a + longest) * sr)
            i = min(range(lo, hi - win, win // 2), key=lambda s: float(np.mean(x[s:s + win] ** 2)))
            b = (i + win / 2) / sr
        out.append((a, b))
        a = b
    return out + [(a, total)]


def gpu_seconds(parts, quality: str) -> float:
    """Estimativa do gasto de cota, medida nas páginas. O modo corpo usa uma placa que conta em dobro."""
    if quality == "body":
        return sum(2 * (6 + 3.7 * (b - a)) for a, b in parts)
    return sum(14 + (b - a) * (3.5 if quality == "pro" else 1.5) for a, b in parts)


# ---------------------------------------------------------------- nuvem

def _friendly(err: Exception) -> UgcError:
    t = str(err) or type(err).__name__
    low = t.lower()
    if "429" in t or "rate limit" in low:
        return QuotaError("O Hugging Face limitou os pedidos do seu endereço por enquanto.")
    if "401" in t or "invalid user token" in low:
        return UgcError("A chave do Hugging Face não vale mais. Crie outra e conecte de novo.")
    if "quota" in low or "exceeded" in low or "runs limit" in low:
        wait = re.search(r"[Tt]ry again in ([\d:]+)", t)
        return QuotaError("A cota grátis do Hugging Face acabou por hoje"
                          + (f" (volta em {wait[1]})" if wait else "") + ".")
    if "gpu task aborted" in low or "timeout" in low or "time out" in low:
        return UgcError("A página do Hugging Face demorou demais nesse trecho. Tente de novo ou use a opção mais rápida.")
    return UgcError(f"A página do Hugging Face não conseguiu gerar o vídeo: {t[:300]}")


def animate(photo: Path, wav: Path, out: Path, quality: str, say=None, prompt: str = "", seconds: float = 0) -> Path:
    """Manda um trecho para a nuvem e salva o que voltou, num arquivo .mp4 sem som, a 25 quadros por segundo."""
    from gradio_client import Client, handle_file
    from huggingface_hub import get_token
    try:
        c = Client(BODY_SPACE if quality == "body" else SPACE, token=get_token(), verbose=False, download_files=False)
        if quality == "body":
            job = c.submit(handle_file(str(photo)), handle_file(str(wav)), prompt, seconds, 42, None, None, None,
                           api_name="/generate")
        else:
            job = c.submit("models/SoulX-FlashHead-1_3B", "models/wav2vec2-base-960h", quality, handle_file(str(photo)),
                           handle_file(str(wav)), 9999, False, api_name="/run_inference_streaming")
        t0 = time.time()
        while not job.done():
            if time.time() - t0 > 900:
                job.cancel()
                raise UgcError("A fila do Hugging Face está muito longa agora. Tente mais tarde.")
            st = job.status()
            if say:
                say(f"fila: {st.rank + 1}º lugar" if st.rank else "gerando na nuvem")
            time.sleep(1.5)
        if job.exception():
            raise job.exception()
        got = job.outputs()
    except UgcError:
        raise
    except Exception as err:
        print("Hugging Face:", repr(err)[:500], flush=True)
        raise _friendly(err) from err
    if not got:
        raise UgcError("A página do Hugging Face terminou sem devolver vídeo. Tente de novo.")
    return _download(got[-1], out, quality == "body")


def _download(answer, out: Path, whole: bool = False) -> Path:
    """Baixa o vídeo da nuvem. No modo rosto ele volta como uma lista de pedaços (.m3u8), que são juntados."""
    v = answer.get("video", answer) if isinstance(answer, dict) else {}
    url = v.get("url") if isinstance(v, dict) else None
    if not url:
        raise UgcError("A página do Hugging Face mudou o formato da resposta. Me avise para eu ajustar o Rygen.")
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        links = [urljoin(r.url, ln.strip()) for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")] \
            if r.content[:7] == b"#EXTM3U" else [r.url]
        tmp = []
        for k, ln in enumerate(links):
            p = out.with_name(f"{out.stem}_{k:02d}.ts")
            q = requests.get(ln, timeout=120)
            q.raise_for_status()
            p.write_bytes(q.content)
            tmp.append(p)
    except requests.RequestException as err:
        raise UgcError("A internet caiu ao baixar o vídeo da nuvem. Tente de novo.") from err
    if whole:
        # 24 -> 25 quadros por segundo; o 1º quadro é a própria foto, antes do som começar
        try:
            media.run(["-i", str(tmp[0]), "-an", "-vf", f"trim=start_frame=1,setpts=PTS-STARTPTS,fps={FPS}", "-c:v", "libx264",
                       "-crf", "12", "-pix_fmt", "yuv420p", str(out)])
        except RuntimeError as err:
            raise UgcError("O vídeo voltou com defeito da nuvem. Tente de novo.") from err
        tmp[0].unlink(missing_ok=True)
        return out
    enc = _writer(out, SIDE, SIDE, 12)
    n = 0
    for p in tmp:
        for fr in _read(p, SIDE, SIDE):
            enc.stdin.write(fr.tobytes())
            n += 1
    _close(enc)
    for p in tmp:
        try:
            p.unlink()
        except OSError:
            pass
    if not n:
        raise UgcError("O vídeo voltou vazio da nuvem. Tente de novo.")
    return out


# ---------------------------------------------------------------- montagem

def _writer(out: Path, w: int, h: int, crf: int, audio: Path | None = None) -> subprocess.Popen:
    a = ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac",
         "-b:a", "192k"] if audio else []
    return subprocess.Popen([media.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r",
                             str(FPS), "-i", "-", *a, "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt",
                             "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)


def _close(enc) -> None:
    enc.stdin.close()
    if enc.wait():
        raise UgcError("Não consegui gravar o vídeo. Veja se há espaço no disco.")


def _read(path: Path, w: int, h: int):
    # sem repetir nem pular quadros: cada um corresponde a 1/25 s da fala
    p = subprocess.Popen([media.FFMPEG, "-v", "error", "-i", str(path), "-an", "-fps_mode", "passthrough", "-vf",
                          f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    size = w * h * 3
    try:
        while len(b := p.stdout.read(size)) == size:
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.wait()


def _feather(side: int, box, size) -> np.ndarray:
    """Máscara do encaixe: some aos poucos perto da borda, menos nas laterais do próprio vídeo."""
    import cv2
    bx, by, _ = box
    W, H = size
    m = np.zeros((side, side), np.uint8)
    g = max(int(side * 0.07), 2)
    m[0 if by <= 0 else g:side if by + side >= H else side - g, 0 if bx <= 0 else g:side if bx + side >= W else side - g] = 255
    return cv2.GaussianBlur(m, (0, 0), side * 0.024, borderType=cv2.BORDER_REPLICATE)


def build(photo: np.ndarray, box, clips: list[Path], parts, audio: Path, out: Path, camera: bool, progress=None) -> None:
    """Encaixa o rosto animado na foto e junta os trechos. A câmera mexe de leve e aproxima a cada corte."""
    import cv2
    H, W = photo.shape[:2]
    bx, by, side = box
    a = cv2.merge([_feather(side, box, (W, H))] * 3).astype(np.float32) / 255
    base = photo[by:by + side, bx:bx + side].astype(np.float32) * (1 - a)
    cx, cy = bx + side / 2, by + side * 0.45
    total = round(parts[-1][1] * FPS)
    enc, n = _writer(out, W, H, 17, audio), 0
    try:
        for k, (clip, (_, t1)) in enumerate(zip(clips, parts)):
            frames, last = _read(clip, SIDE, SIDE), None
            while n < round(t1 * FPS):
                fr = next(frames, None)
                last = fr if fr is not None else last
                if last is None:
                    raise UgcError(f"O trecho {k + 1} veio sem imagem. Clique de novo para refazer.")
                face = cv2.resize(last, (side, side), interpolation=cv2.INTER_CUBIC if side > SIDE else cv2.INTER_AREA)
                full = photo.copy()
                full[by:by + side, bx:bx + side] = cv2.add(cv2.multiply(face.astype(np.float32), a), base).astype(np.uint8)
                if camera:
                    t = n / FPS
                    z = (1.12 if k % 2 else 1.02) + 0.006 * math.sin(t * 0.7)
                    dx, dy = W * 0.003 * math.sin(t * 0.9), H * 0.002 * math.sin(t * 1.3 + 1)
                    tx = min(0, max(W - W * z, cx - cx * z + dx))
                    ty = min(0, max(H - H * z, cy - cy * z + dy))
                    full = cv2.warpAffine(full, np.float32([[z, 0, tx], [0, z, ty]]), (W, H), flags=cv2.INTER_LINEAR)
                enc.stdin.write(full.tobytes())
                n += 1
                if progress and n % 50 == 0:
                    progress(n / total, desc=f"Montando o vídeo… {100 * n // total}%")
            frames.close()
    finally:
        _close(enc)


def build_body(back: np.ndarray, box, clips: list[Path], parts, audio: Path, out: Path, progress=None) -> None:
    """Junta os trechos do modo corpo. Não corta nem aproxima: a marca "AI-generated" do canto tem de continuar visível."""
    H, W = back.shape[:2]
    x, y, w, h = box
    total, n = round(parts[-1][1] * FPS), 0
    enc = _writer(out, W, H, 17, audio)
    try:
        for k, (clip, (_, t1)) in enumerate(zip(clips, parts)):
            frames, last = _read(clip, w, h), None
            while n < round(t1 * FPS):
                fr = next(frames, None)
                last = fr if fr is not None else last
                if last is None:
                    raise UgcError(f"O trecho {k + 1} veio sem imagem. Clique de novo para refazer.")
                full = back.copy()
                full[y:y + h, x:x + w] = last
                enc.stdin.write(full.tobytes())
                n += 1
                if progress and n % 50 == 0:
                    progress(n / total, desc=f"Montando o vídeo… {100 * n // total}%")
            frames.close()
    finally:
        _close(enc)


# ---------------------------------------------------------------- gestos

_GESTURES = [
    "raises both open palms to chest height while explaining, then lets them settle lower",
    "touches fingertips together at chest height, then opens the hands outward to stress a word",
    "counts lightly on the fingers of one hand, then relaxes the hand",
    "places one hand on the upper chest with a small sincere nod, then opens the palm toward the camera",
    "leans slightly toward the camera with raised eyebrows and turns one palm up as if asking a question",
    "points gently toward the camera with one hand, then lowers it with a small smile",
]


def plan_gestures(edits: list[dict], progress) -> None:
    """Escreve, em inglês, o gesto de cada frase (campo "move"). Usa a IA local; sem ela, varia gestos prontos."""
    todo = [e for e in edits if not e.get("move")]
    if not todo:
        return
    try:
        from .reviewer import _AI
        ai = _AI(progress)
        try:
            got = ai.ask(
                "You direct a person talking to a phone camera on a stand, filmed in ONE fixed shot from the waist up. For each "
                "numbered line you get the spoken words and sometimes a scene note. Write one short English sentence with the "
                "body and hand movement the person makes while saying it, in the third person (like: raises both palms to chest "
                "height). Follow the scene note when it can be done in this fixed shot with EMPTY hands. Never mention a phone, a "
                "button, a spoon or any other object, a cut, a close-up or a new place: use a natural matching gesture instead. Vary the gestures between lines. Everyday, relaxed and small, both hands visible when possible, never "
                "covering the mouth. Do not mention the spoken words.",
                [(e["id"], f"spoken: {e['new_text']}" + (f"\n   scene note: {e['do']}" if e.get("do") else "")) for e in todo],
                ["movement"], "Return a JSON list with n and movement.")
        finally:
            ai.close()
        for e in todo:
            e["move"] = got.get(e["id"], {}).get("movement", "").strip()
            e["move"] = re.sub(r"^(the person|she|he|they|<Subject1>)\s+", "", e["move"], flags=re.I)
            e["move"] = e["move"][:1].lower() + e["move"][1:]
    except Exception as err:
        print("IA dos gestos:", repr(err)[:300], flush=True)
    for k, e in enumerate(todo):
        e["move"] = e.get("move") or _GESTURES[k % len(_GESTURES)]


_BODY_PROMPT = """# Visual Style
A photorealistic smartphone video, casual user-generated look, natural light, real skin texture.

# Static Description
<Subject1>: the same adult person as in the first frame, with the same face, hair and clothes. <Scene1>: the same place as in the first frame. The background, light and objects stay in place.

# Shot Overview
In <Scene1>, <Subject1> talks to the viewer like to a friend and gestures naturally.

# Dynamic Description
The camera is a phone on a stand and keeps the framing of the first frame, with an almost imperceptible sway. <Subject1> {move}. The movement is relaxed and unhurried, follows the rhythm of the speech and ends softly. Shoulders and torso take part with small weight shifts, the head moves slightly, the hair follows. Natural blinks, eyebrows lift on key words, a short breath between phrases. Hands have five well-formed fingers, stay inside the frame and never cover the mouth.

While speaking, the mouth opens naturally, narrows, and briefly closes, following the speech. In pauses the lips rest closed.

# Frame Overlays
No subtitles, graphics or added text."""


def body_prompt(edits: list[dict], a: float, b: float) -> str:
    """Instruções do trecho [a, b]: um gesto por frase, no tempo dela."""
    seg, t = [], 0.0
    for e in edits:
        t0, t = t, t + e["dur"]
        s0, s1 = max(t0, a) - a, min(t, b) - a
        if s1 - s0 < 0.4:
            continue
        s0 = round(s0 * 2) / 2
        if seg and s0 - seg[-1]["time_range"][0] < 1.5:      # frases curtinhas dividem o mesmo gesto
            continue
        seg.append({"time_range": [s0, 0], "prompt": _BODY_PROMPT.format(move=e["move"].strip().rstrip(".")[:300])})
    seg = seg or [{"time_range": [0, 0], "prompt": _BODY_PROMPT.format(move=_GESTURES[0])}]
    seg[0]["time_range"][0] = 0.0
    for k, x in enumerate(seg):
        x["time_range"][1] = seg[k + 1]["time_range"][0] if k + 1 < len(seg) else math.ceil((b - a) * 2) / 2
    return json.dumps(seg, ensure_ascii=False)


def add_captions(src: Path, out: Path, edits: list[dict], style: dict, lang: str, workdir: Path, progress=None) -> None:
    pieces = [assemble.Piece("new", edit_id=e["id"], duration=e["dur"]) for e in edits]
    captions.apply(src, out, {"edits": edits, "caption_style": style}, pieces, lang, False, workdir, progress=progress)


def sign(*things) -> str:
    h = hashlib.sha1()
    for t in things:
        h.update(t.read_bytes() if isinstance(t, Path) else json.dumps(t).encode())
    return h.hexdigest()[:12]
