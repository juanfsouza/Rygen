"""Trocar pessoa: acha no vídeo a pessoa das fotos enviadas e cobre as cenas dela com outra imagem ou desfoca o rosto."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import media, recreate, ugc

ROOT = Path(__file__).resolve().parent.parent / "modelos"
SURE, MAYBE = 0.40, 0.30        # semelhança do rosto (SFace; o limite sugerido pelos autores é 0,363)
SIDE = 640


class SwapError(RuntimeError):
    pass


def _models():
    """Detector e reconhecedor de rosto, que já vêm na pasta do Rygen. Tudo roda neste PC."""
    import cv2
    path = ROOT / "rosto_sface.onnx"
    if not path.exists():
        raise SwapError("Falta o arquivo modelos/rosto_sface.onnx na pasta do Rygen.")
    try:
        path.relative_to(ROOT).as_posix().encode("ascii"), str(ROOT).encode("ascii")
    except UnicodeEncodeError:          # o OpenCV não abre caminho com acento no Windows
        raise SwapError("A pasta do Rygen tem acento no caminho. Mova para uma pasta sem acento.") from None
    return (cv2.FaceDetectorYN.create(str(ROOT / "rosto_yunet.onnx"), "", (320, 320), 0.7), cv2.FaceRecognizerSF.create(str(path), ""))


def _faces(det, img) -> list:
    det.setInputSize((img.shape[1], img.shape[0]))
    f = det.detect(img)[1]
    return [] if f is None else list(f)


def _shrink(img, side=SIDE):
    import cv2
    k = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img


def _refs(det, rec, photos: list[Path]) -> np.ndarray:
    out = []
    for p in photos:
        img = _shrink(ugc.read_photo(p), 900)
        fs = _faces(det, img)
        if not fs:
            raise SwapError(f"Não achei um rosto na foto {Path(p).name}. Use uma foto de frente e nítida.")
        if len(fs) > 1:
            big = sorted(fs, key=lambda f: -f[2] * f[3])
            if big[1][2] * big[1][3] > 0.35 * big[0][2] * big[0][3]:
                raise SwapError(f"A foto {Path(p).name} tem mais de uma pessoa. Recorte só quem você quer trocar.")
            fs = big
        out.append(_vec(rec, img, fs[0]))
    return np.stack(out)


def _vec(rec, img, face) -> np.ndarray:
    v = rec.feature(rec.alignCrop(img, face)).ravel().astype(np.float64)
    return v / max(np.linalg.norm(v), 1e-9)


def frames(video: Path, info):
    """Quadros já na rotação certa e em velocidade constante: o quadro n está em n / fps."""
    w, h = info.width // 2 * 2, info.height // 2 * 2
    p = subprocess.Popen([media.FFMPEG, "-v", "error", "-i", str(video), "-map", "0:v:0", "-vf", f"scale={w}:{h},setsar=1", "-r", f"{info.fps:.3f}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    try:
        while True:
            b = p.stdout.read(w * h * 3)
            if len(b) < w * h * 3:
                return
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def read_faces(video: Path, info, folder: Path, progress) -> dict:
    """Lê o vídeo uma vez: onde muda de cena e todos os rostos, 5 vezes por segundo. Fica em `folder` para não reler."""
    import cv2
    det, rec = _models()
    step, total = max(round(info.fps / 5), 1), max(info.duration * info.fps, 1)
    cuts, at, vec, box, prev, n, last = [0], [], [], [], None, 0, 0
    (folder / "quadros").mkdir(parents=True, exist_ok=True)
    for n, fr in enumerate(frames(video, info)):
        g = cv2.resize(fr, (32, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
        # a parte de baixo muda com a legenda, então pesa menos
        diff = np.abs(g - prev).mean(axis=2) if prev is not None else None
        prev = g
        if diff is not None and n - cuts[-1] >= 5 and np.median(diff) > 9 and diff.mean() > 14:
            cuts.append(n)
        if (n - cuts[-1]) % step == 0:
            img = _shrink(fr)
            for f in _faces(det, img):
                if f[3] >= 18:
                    at.append(n)
                    vec.append(_vec(rec, img, f))
                    box.append([*map(float, f[:4]), float(f[-1])])
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(folder / "quadros" / f"{n}.jpg"))
            if n - last >= info.fps * 2:
                last = n
                progress(0.05 + 0.9 * n / total, desc="Procurando as pessoas do vídeo…")
    np.savez(folder / "rostos.npz", cuts=cuts, end=n + 1, at=np.array(at, int), vec=np.array(vec).reshape(-1, 128), box=np.array(box).reshape(-1, 5))
    return load_faces(folder)


def load_faces(folder: Path) -> dict:
    with np.load(folder / "rostos.npz") as z:
        return {k: z[k] for k in z.files}


def _frame(folder: Path, n: int):
    import cv2
    return cv2.imdecode(np.fromfile(str(folder / "quadros" / f"{n}.jpg"), np.uint8), cv2.IMREAD_COLOR)


def people(d: dict, folder: Path) -> list[dict]:
    """Junta os rostos por pessoa: [{id, shots, photos}], de quem mais aparece para quem menos aparece."""
    import cv2
    shot = np.searchsorted(d["cuts"], d["at"], side="right") - 1
    groups = []                          # 1º dentro de cada cena, onde o rosto muda pouco
    for k in np.unique(shot):
        here = []
        for i in np.where(shot == k)[0]:
            best = max(here, key=lambda g: float((d["vec"][g] @ d["vec"][i]).max()), default=None)
            taken = best is not None and d["at"][best[-1]] == d["at"][i]      # duas pessoas no mesmo quadro nunca são a mesma
            if best is not None and not taken and float((d["vec"][best] @ d["vec"][i]).max()) > 0.45:
                best.append(int(i))
            else:
                here.append([int(i)])
        groups += here
    clash = lambda a, b: bool(set(d["at"][a]) & set(d["at"][b]))

    def near(a, b):
        m = d["vec"][a] @ d["vec"][b].T      # vale o melhor lado de cada rosto: de frente com de frente
        return 0.5 * (float(np.sort(m.max(1))[-3:].mean()) + float(np.sort(m.max(0))[-3:].mean()))

    while len(groups) > 1:               # depois entre cenas, sempre o par mais parecido
        s, i, j = max((near(a, b), i, j) for i, a in enumerate(groups) for j, b in enumerate(groups) if i < j and not clash(a, b)) \
            if any(not clash(a, b) for i, a in enumerate(groups) for b in groups[i + 1:]) else (0, 0, 0)
        if s < 0.42:
            break
        groups[i] += groups.pop(j)
    out = []
    for g in groups:
        shots = sorted({int(shot[i]) for i in g})
        size = max(d["box"][i][3] for i in g)
        if len(g) < 3 or size < 34:      # passou de relance ou é só um borrão no fundo
            continue
        out.append({"faces": g, "shots": shots})
    out.sort(key=lambda p: -len(p["faces"]))
    for k, p in enumerate(out, 1):
        p.update(id=k, photos=[])
        edge = lambda i: 0.6 if np.abs(np.append(d["cuts"], d["end"]) - d["at"][i]).min() < 6 else 1.0     # perto do corte pode ter transição
        rank = sorted(p["faces"], key=lambda i: -d["box"][i][3] * d["box"][i][4] * edge(i))
        for i in rank:                   # até 3 fotos, de preferência bem diferentes entre si
            if len(p["photos"]) == 3:
                break
            if p["photos"] and max(float(d["vec"][i] @ d["vec"][j]) for j in p["used"]) > 0.8:
                continue
            p.setdefault("used", []).append(i)
            img, (x, y, w, h, _) = _frame(folder, int(d["at"][i])), d["box"][i]
            m = 0.45 * max(w, h)
            cut = img[max(int(y - m), 0):int(y + h + m), max(int(x - m), 0):int(x + w + m)]
            f = folder / f"pessoa_{k}_{len(p['photos']) + 1}.png"
            cv2.imencode(".png", cv2.resize(cut, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))[1].tofile(str(f))
            p["photos"].append(str(f))
        p.pop("used", None)
    return out


def vectors(d: dict, folks: list[dict], most: int = 40) -> np.ndarray:
    """Os rostos das pessoas escolhidas, espalhados pelos vários ângulos."""
    out = [d["vec"][p["faces"][:: max(len(p["faces"]) // most, 1)]] for p in folks]
    return np.concatenate(out) if out else np.zeros((0, 128))


def decide(d: dict, info, folder: Path, refs: np.ndarray | None, own: set[int] = frozenset()) -> list[dict]:
    """Em quais cenas aparece alguém de `refs`. `own`: rostos que já se sabe que são da pessoa."""
    import cv2
    sim = (d["vec"] @ refs.T).max(axis=1) if refs is not None and len(refs) and len(d["vec"]) else np.zeros(len(d["at"]))
    sim = np.array([1.0 if i in own else s for i, s in enumerate(sim)])
    cuts, out = [int(c) for c in d["cuts"]], []
    for k, a in enumerate(cuts):
        b = cuts[k + 1] if k + 1 < len(cuts) else int(d["end"])
        ids = [i for i in range(len(sim)) if a <= d["at"][i] < b]
        best = {}
        for i in ids:                    # o melhor rosto de cada quadro
            n = int(d["at"][i])
            best[n] = max(best.get(n, -1.0), float(sim[i]))
        top = max(best.values(), default=0.0)
        good = sorted(n for n, s in best.items() if s >= MAYBE)
        found = top >= SURE or sum(s >= 0.35 for s in best.values()) >= 3
        t0, t1 = a, b
        if found and b - a > 4 * info.fps:        # cena longa: cobre só enquanto a pessoa aparece
            m = 0.4 * info.fps
            t0 = max(a, round(good[0] - m)) if good[0] - m - a > 0.8 * info.fps else a
            t1 = min(b, round(good[-1] + m)) if b - good[-1] - m > 0.8 * info.fps else b
        show = max(best, key=best.get) if found else a
        jpg = folder / f"cena_{k + 1:03d}.jpg"
        if (img := _frame(folder, show)) is not None:
            cv2.imencode(".jpg", _shrink(img, 420))[1].tofile(str(jpg))
        out.append({"id": k + 1, "f0": int(t0), "f1": int(t1), "found": bool(found), "score": round(top, 2), "faces": len(best), "thumb": str(jpg)})
    return out


def scan(video: Path, info, photos: list[Path], folder: Path, progress) -> list[dict]:
    """Divide o vídeo em cenas e diz em quais a pessoa das fotos aparece."""
    refs = _refs(*_models(), photos)
    return decide(read_faces(video, info, folder, progress), info, folder, refs)


# ------------------------------------------------------------------ lista de quem nunca pode aparecer

def remember(refs: np.ndarray, name: str, book: Path) -> None:
    """Guarda a pessoa na lista deste PC, para ser marcada sozinha nos próximos vídeos."""
    import json
    book.mkdir(parents=True, exist_ok=True)
    key = f"{len(list(book.glob('*.json'))) + 1:03d}_{abs(hash((name, len(refs), float(refs.sum())))) % 10 ** 6}"
    (book / f"{key}.json").write_text(json.dumps({"name": name, "vec": refs.round(5).tolist()}, ensure_ascii=False), encoding="utf-8")


def known(book: Path) -> list[dict]:
    import json
    out = []
    for f in sorted(book.glob("*.json")) if book.exists() else []:
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
            out.append({"file": f, "name": j["name"], "vec": np.array(j["vec"])})
        except (OSError, ValueError, KeyError):
            continue
    return out


def who(d: dict, person: dict, book: list[dict]) -> str | None:
    """Nome de quem está na lista e bate com esta pessoa do vídeo."""
    best = max(((float(np.sort((d["vec"][person["faces"]] @ k["vec"].T).max(axis=1))[-3:].mean()), k["name"]) for k in book), default=(0, None))
    return best[1] if best[0] >= 0.45 else None


def _blur(fr, box):
    import cv2
    x, y, w, h = box
    H, W = fr.shape[:2]
    cx, cy, rx, ry = x + w / 2, y + h / 2, w * 0.78, h * 0.78
    x0, x1, y0, y1 = (int(np.clip(v, 0, m)) for v, m in ((cx - rx, W), (cx + rx, W), (cy - ry, H), (cy + ry, H)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    part = fr[y0:y1, x0:x1]
    tiny = cv2.resize(part, (max(int(6 * rx / ry), 3), 7), interpolation=cv2.INTER_AREA)
    soft = cv2.resize(tiny, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    m = np.clip((1 - d) / 0.12, 0, 1)[..., None]
    fr[y0:y1, x0:x1] = (part * (1 - m) + soft * m).astype(np.uint8)


def _track(video: Path, info, spans: list[tuple[int, int]], refs: np.ndarray, progress) -> dict[int, list]:
    """Caixa do rosto da pessoa em cada quadro dos trechos que vão ser desfocados."""
    det, rec = _models()
    raw = {}
    span_of = lambda n: next((s for s in spans if s[0] <= n < s[1]), None)
    end, box = max(s[1] for s in spans), {}
    for n, fr in enumerate(frames(video, info)):
        if n >= end:
            break
        s = span_of(n)
        if not s:
            continue
        img = _shrink(fr)
        k = fr.shape[0] / img.shape[0]
        fs = _faces(det, img)
        if not fs:
            continue
        val = [float((refs @ _vec(rec, img, f)).max()) for f in fs]
        old = box.get(s)
        near = [(-1 if old is None else 1 - np.hypot(f[0] + f[2] / 2 - old[0] - old[2] / 2, f[1] + f[3] / 2 - old[1] - old[3] / 2) / max(old[2], 1)) for f in fs]
        i = int(np.argmax([v + (0.5 if q > 0.4 else 0) for v, q in zip(val, near)]))
        if val[i] < MAYBE and near[i] < 0.4 and len(fs) > 1:
            continue
        box[s] = fs[i][:4].copy()
        raw.setdefault(s, {})[n] = fs[i][:4] * k
    out = {}
    for s, d in raw.items():             # completa os quadros em que o rosto virou e suaviza o tremido
        ks = np.array(sorted(d))
        b = np.stack([d[i] for i in ks])
        full = np.stack([np.interp(np.arange(*s), ks, b[:, c]) for c in range(4)], axis=1)
        pad = np.pad(full, ((2, 2), (0, 0)), mode="edge")
        full = sum(pad[i : len(pad) - 4 + i] for i in range(5)) / 5
        for i, n in enumerate(range(*s)):
            out[n] = full[i]
    return out


def render(video: Path, info, items: list[dict], refs: np.ndarray, out: Path, work: Path, progress) -> list[int]:
    """items: {id, f0, f1, how: "cobrir"|"desfocar", file}. Devolve as cenas em que não deu para desfocar."""
    import cv2
    w, h = info.width // 2 * 2, info.height // 2 * 2
    cover, blur = [i for i in items if i["how"] == "cobrir"], [i for i in items if i["how"] == "desfocar"]
    for k, i in enumerate(cover):
        progress(0.35 + 0.15 * k / len(cover), desc=f"Encaixando a cena {i['id']}…")
        i["clip"] = recreate.fit_clip(Path(i["file"]), w, h, (i["f1"] - i["f0"] + 2) / info.fps, info.fps, work / f"pronta_{i['id']:03d}.mp4")
    boxes = _track(video, info, [(i["f0"], i["f1"]) for i in blur], refs, progress) if blur else {}
    lost = [i["id"] for i in blur if i["f0"] not in boxes]
    if lost:
        raise SwapError(f"Não consegui acompanhar o rosto nas cenas {lost}. Nelas, use uma cena por cima em vez de desfocar.")
    p = subprocess.Popen([media.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{info.fps:.3f}", "-i", "-",
                          "-i", str(video), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
                          "-c:a", "copy" if video.suffix.lower() in (".mp4", ".mov", ".m4v") else "aac", "-movflags", "+faststart", str(out)],
                         stdin=subprocess.PIPE)
    total, cap, now, keep = max(info.duration * info.fps, 1), None, None, None
    try:
        for n, fr in enumerate(frames(video, info)):
            i = next((i for i in cover if i["f0"] <= n < i["f1"]), None)
            if i:
                if now is not i:
                    cap, now = cv2.VideoCapture(str(i["clip"])), i
                ok, new = cap.read()
                keep = new if ok else keep          # clipe um quadro mais curto: segura o último
                fr = keep if keep is not None else fr
            else:
                now = None
                if n in boxes:
                    fr = fr.copy()
                    _blur(fr, boxes[n])
            p.stdin.write(np.ascontiguousarray(fr).tobytes())
            if n % 25 == 0:
                progress(0.55 + 0.44 * min(n / total, 1), desc="Montando o vídeo…")
    except BrokenPipeError:
        pass
    p.stdin.close()
    if p.wait():
        raise SwapError("O ffmpeg não conseguiu montar o vídeo.")
    return out
