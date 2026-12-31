"""Recriar: acha as falas agressivas de um anúncio, sugere versões fortes sem promessa falsa e cria cenas para cobrir a troca."""
from __future__ import annotations

import base64
import difflib
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from . import media, ugc
from .reviewer import _AI, ENGLISH
from .translate import LANG_NAMES

IMAGE_SPACE = "prithivMLmods/Flux.2-Klein-Edit-Ultra-Fast"    # FLUX.2 klein 4B, Apache 2.0
VIDEO_SPACE = "zerogpu-aoti/wan2-2-fp8da-aoti-faster"        # Wan 2.2 14B, Apache 2.0
SCENE_MAX = 5.0
STYLES = {
    "Direto": "",
    "Terceira pessoa (fala do público, não de quem assiste)":
        "STYLE: third person. Talk about the audience or the scene, never about the viewer: 'Made for women who want five minutes for themselves.' Do not "
        "say that many people use it unless the facts say so.",
    "História do dia a dia":
        "STYLE: a tiny everyday scene in present tense (place, moment, gesture) with the product in it. It is not a testimonial and nobody gets a result.",
    "Jogo de palavras":
        "STYLE: a playful, memorable play on words about the product or the routine. Every reading of the line must be true and innocent; the second "
        "meaning must never hint at the old promise.",
}
LEVELS = {"Forte, dentro das regras (recomendado)": "strong", "Mais leve": "soft"}

# Sinais que quase sempre dão reprovação. É só uma rede de segurança: a IA lê todas as frases.
_FLAGS = [
    ("resultado com prazo", r"\b(in|en|em|dans|in soli|within|after|por) (just |only |apenas |solo |só |seulement )?(\d+|one|two|three|seven|ten|"
                            r"uma|duas|três|sete|dez|siete|diez|sept|dix) (days?|weeks?|hours?|minutes?|dias?|semanas?|horas?|minutos?|días?|"
                            r"jours?|semaines?|heures?|giorni|settimane|ore)\b|\b(by|no|al|el) (day|dia|día) \d+"),
    ("garantia de resultado", r"\b(guarante\w*|garant\w*|100 ?%|sem falhar|sin fallar|never fails?|works? for everyone|funciona (para|pra) todos?)\b"),
    ("promessa de cura ou milagre", r"\b(cures?|cured|cura[rmn]?|curó|curou|guéri\w*|mirac\w*|milagr\w*|eliminat\w*|elimina\w*|éliminer?|erase[sd]?|"
                                    r"desaparec\w*|disappear\w*|vanish\w*|for good|para siempre|para sempre|pour de bon)\b"),
    ("ataque a médicos ou indústria", r"\b(doctors?|dermatologists?|médicos?|dermatolog\w*|big pharma|ind[uú]str\w*|industry|laborat[oó]rios?)\b"
                                      r".{0,40}\b(hate|hide|hiding|don'?t want|odeia\w*|odian?|escond\w*|ocult\w*|n[aã]o querem|no quieren|détest\w*)\b"),
    ("segredo ou urgência falsa", r"\b(before (it'?s|they) (taken|take)|taken down|don'?t know (how long|for how long|how much)|sair do ar|"
                                  r"n[aã]o sei (por|at[eé]) quan\w*|no s[eé] (cu[aá]nto|hasta)|je ne sais pas combien|forbidden|proibid\w*|prohibid\w*)\b"),
]


_FLAGS += [
    ("promete mudar a pele", r"\b(tensar|reafirmar|rejuvenecer|tighten\w*|firm up|smooth out|firmar|esticar|rejuvenescer|raffermir|lisser)\b.{0,25}\b(piel|rostro|cara|"
                             r"skin|face|lines|pele|rosto|peau|visage)\b"),
    ("foto de antes e depois", r"\b(foto|photo|picture|taken)\b.{0,30}\b(hace|ago|h[aá]|atr[aá]s|il y a)\b|\bantes (y|e) (después|depois)\b|\bbefore and after\b"),
    ("ataque a tratamento médico", r"\b(botox|surgery|cirurg\w+|cirug\w+|chirurgie|fillers?|preenchimento|rellenos?|injections?|inje\w+|ozempic|medicines?|rem[eé]dios?)\b"
                                   r".{0,90}\b(paraly\w+|paralis\w+|paraliz\w+|danger\w*|perig\w+|peligr\w+|aging|envelhec\w+|envejec\w+|destro\w+|destru\w+|ruin\w*|toxic\w*|t[oó]xic\w*|vieilli\w+)\b"),
    ("compara com procedimento médico", r"\b(compared? to|comparad[oa]s? (a|com|con)|comparables? à|like|como|better than|melhor que|mejor que)\b.{0,30}\b(botox|surgery|cirurg\w+|cirug\w+|"
                                        r"harmoni[zs]a\w+|armoniza\w+|facelift|lifting|clinic|cl[ií]nica)\b"),
    ("promete mudar a aparência", r"\b(years? younger|anos? mais jovem|años? más joven|ans de moins|wrinkle[- ]free|free of wrinkles|sem rugas|sin arrugas|sans rides|"
                                  r"got rid of|pull (those|these|the) \w+ away|gained? back \w+ years)\b"),
    ("fala da idade de quem assiste", r"\b(after|once) you (turn|hit|are) \d+|depois d(os|e) \d+ anos|después de los \d+|après \d+ ans"),
    ("depoimento de resultado", r"\b(my results?|meus? resultados?|mis? resultados?|mes résultats|I used to|I lost \d+|perdi \d+|perdí \d+|j'ai perdu \d+)\b"),
]


def flags(text: str) -> list[str]:
    return [name for name, rx in _FLAGS if re.search(rx, text, re.I)]


_RULES = """What makes a line AGGRESSIVE (verdict "wrong"):
- promises a result, a number or a deadline as if it were certain ("in 7 days", "guaranteed", "eliminates wrinkles", "for good"), or says other people will notice the result;
- claims a cure, a miracle, or a body or medical effect stated as fact ("triggers collagen", "it unfolds the lines", "melts fat");
- says a medical treatment (Botox, surgery, medicine) is bad, or that the trick replaces it;
- shames the viewer's body, face, age, money or health, or says the viewer has that problem;
- a testimonial of a result ("I lost", "my wrinkles disappeared", "I got my results");
- secret, conspiracy or enemy ("doctors hate this", "they hide it from you");
- fake scarcity or urgency ("before it is taken down");
- fear, guilt or illness used to push a click.
Everything else is "ok": curiosity, confident tone, telling what the product is or how it is done, a real price, a real bonus, a direct call to action, "click now"."""

_PROOF = re.compile(r"\b(prov(ed|en|ado|ada|ou)|comprovad\w*|comprobad\w*|demostrad\w*|prouvé\w*|stud(y|ies)|estud(o|os|io|ios)|études?|scien\w+|cient[ií]\w+|"
                    r"scientifi\w+|discover(ed|y)|descobert\w*|descubiert\w*|découvert\w*|doctors?|dr\.?|dra\.?|doutora?|m[eé]dic[oa]s?|doctora?|docteure?|"
                    r"muscles?|músculos?|hormon\w+|hormôn\w+|collagen|colágen\w+|collagène|metabol\w+|toxin\w*|toxinas?|nerv\w+|skin problem|energy points|"
                    r"specialist|especialista|spécialiste|women of|mulheres d[eo]|mujeres de|femmes d)\b", re.I)


def _writer(T: str, level: str, facts: str, style: str = "") -> str:
    tone = ("Keep it STRONG and confident, like the best big-brand ads: short, concrete, sensory, clear desire, clear reason to act now. Never bland, "
            "never a disclaimer." if level == "strong" else "Make it light and friendly: an invitation, no pressure.")
    return (f"You are a senior direct-response copywriter who rewrites risky ad lines in {T}. {tone}\n"
            "TRUE FACTS about the product, the only claims you may make:\n" + (facts.strip()[:2000] or
            "(none given: only say what the script itself shows the person will watch, learn or do, and how simple it is)") + "\n"
            "Throw the old promise away and write a NEW selling point for that moment, taken from the facts: what it is, what the person will see and "
            "do, how little time or effort it takes, what is included, the price, the real guarantee, the invitation to act. Never say or hint that "
            "the body, the face, the health or the money will change, that others will notice, or that the speaker got a result. No 'may', 'can' or "
            "'helps' in front of the old promise. No invented facts, numbers, studies or testimonials. Do not repeat a selling point used in another "
            f"line. {STYLES.get(style, '')} Same speaker, about the same length, natural spoken {T}, one or two sentences.\n"
            "Examples of the job (style only, do not copy):\n"
            "- 'In 7 days your belly is gone.' -> 'Seven short classes. Press play, follow along, done.'\n"
            "- 'Dentists hate this trick.' -> 'I put the whole routine in one video, step by step.'\n"
            "- 'Everyone will ask what you did.' -> 'Five minutes. Your bathroom mirror. That is the whole setup.'")


def analyse(items: list[dict], lang: str, level: str, facts: str, progress, style: str = "") -> None:
    """Preenche em cada frase: risk, why, new_text, meaning, scene e doubt."""
    T = ENGLISH.get(lang, LANG_NAMES.get(lang, lang))
    ai = _AI(progress)
    try:
        n = 12
        for i in range(0, len(items), n):
            part = items[i:i + n]
            of = f" ({min(i + n, len(items))} de {len(items)})" if len(items) > n else ""
            progress(0.3 + 0.4 * i / len(items), desc="IA lendo cada fala do anúncio…" + of)
            got = ai.ask("You review short video ads for Meta, Google and TikTok. Be strict.\n" + _RULES + "\nRead each numbered line with the lines "
                         "around it. In \"problem\" explain in one short sentence, in Brazilian Portuguese, what the line claims that is aggressive "
                         "(empty when nothing is).", [(e["id"], e["old_text"]) for e in part], ["problem", "verdict"],
                         "Return a JSON list with n, problem and verdict.")
            for e in part:
                g, f = got.get(e["id"], {}), flags(e["old_text"])
                e["risk"] = g.get("verdict") == "wrong" or bool(f)
                e["why"] = (g.get("problem", "").strip() if g.get("verdict") == "wrong" else "") or ", ".join(f)
                e["proof"] = not e["risk"] and bool(_PROOF.search(e["old_text"]))
        rest = [e for e in items if not e["risk"] and not e["proof"]]
        for i in range(0, len(rest), 15):
            progress(0.68, desc="IA procurando afirmações que precisam de prova…")
            got = ai.ask("You fact-check video ads. A line is \"wrong\" only if it states as a fact how the body, a disease, a muscle, a hormone or the skin "
                         "works, where a method comes from, or that the product surely works. Instructions, invitations and descriptions are \"ok\".",
                         [(e["id"], e["old_text"]) for e in rest[i:i + 15]], ["claim", "verdict"],
                         "Return a JSON list with n, claim (empty if none) and verdict.")
            for e in rest[i:i + 15]:
                e["proof"] = got.get(e["id"], {}).get("verdict") == "wrong"
        bad = [e for e in items if e["risk"]]
        script = "The whole ad, for context:\n" + " ".join(e["old_text"] for e in items)[:3500]
        for k, e in enumerate(bad):
            e["angle"] = k
        for i in range(0, len(bad), 10):
            part, before = bad[i:i + 10], bad[:i]
            progress(0.7 + 0.2 * i / len(bad), desc=f"IA reescrevendo as falas agressivas… {i + len(part)} de {len(bad)}")
            _rewrite(ai, part, T, level, facts, script, style=style)
            again = _still_bad(ai, part, before, facts)
            if again:
                _rewrite(ai, again, T, level, facts, script, retry=True, style=style)
                for e in _still_bad(ai, again, before + [x for x in part if x not in again], facts):
                    e.update(new_text="", doubt="não achei versão honesta para esta fala: sugiro cortar, ou escreva a sua")
        _describe(ai, [e for e in items if e["new_text"] and (e["risk"] or e.get("image_bad"))], lang, progress)
    finally:
        ai.close()


def _describe(ai, items, lang, progress) -> None:
    for i in range(0, len(items), 12):
        progress(0.95, desc="IA explicando em português e pensando nas cenas…")
        part = items[i:i + 12]
        got = ai.ask("For each spoken ad line give: \"portuguese\": what it says, in Brazilian Portuguese; \"scene\": in Brazilian Portuguese, one short "
                     "description of a simple real-life b-roll shot that fits the line (an object, hands, a place or a routine; no faces, no close-up of skin, cheek, forehead or jaw, no "
                     "before-and-after, no text, no logos, nothing medical).", [(e["id"], e["new_text"]) for e in part], ["portuguese", "scene"],
                     "Return a JSON list with n, portuguese and scene.")
        for e in part:
            g = got.get(e["id"], {})
            e["meaning"] = g.get("portuguese", "").strip() if lang != "pt" and e["risk"] else ""
            e["scene"] = g.get("scene", "").strip()


_ANGLES = ("what the person will see in the video or product, concretely", "how little time or effort it takes", "how it is done, one physical step",
           "price, access or what is included", "who teaches it and in what way", "the moment of the day and the place where the person does it",
           "a short bold invitation to start tonight", "how simple it is: what the person does NOT need")


def _same(a: str, b: str) -> bool:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.72


def _rewrite(ai, part, T, level, facts, script, retry=False, style="") -> None:
    lines = [(e["id"], f"{e['old_text']}\n   problem: {e['why']}\n   angle for the new line: {_ANGLES[(e.get('angle', 0) + 3 * retry) % len(_ANGLES)]}" + (f"\n   REJECTED (risky, or repeats another line): {e['new_text']}" if retry else ""))
             for e in part]
    got = ai.ask(_writer(T, level, facts, style) + "\n\n" + script, lines, ["rewrite"], f"Return a JSON list with n and rewrite (the new {T} line).")
    for e in part:
        t = got.get(e["id"], {}).get("rewrite", "").strip().strip('"“”')
        e["new_text"] = t or e["new_text"]


# Palavras da promessa antiga: só voltam na fala nova se estiverem nos fatos que a pessoa escreveu
_PROMISE = re.compile(r"\b(wrinkle|fold|harmoni|lifting|collagen|younger|rejuven|slim|fat|pain|cure|rug|colágen|colagen|jove[mn]|juven|emagre|adelgaz|gordur|"
                      r"grasa|dor|dolor|arrug|rides?\b|collagèn|maigr|douleur|rich|rico|renda extra)\w*", re.I)


# O que a IA não pode inventar numa fala nova: resultado visível, prova ou pele perfeita
_INVENTED = re.compile(r"\b(see|feel|notice|ver|sentir|notar|verás|sentirás|voir|remarquer)\b.{0,20}\b(difference|diferen[cç]i?a|cambio|change|mudança|différence|result\w*)\b"
                       r"|\b(proven|tested|probad[oa]|comprobad[oa]|comprovad[oa]|testad[oa]|aprovad[oa]|aprobad[oa]|prouvée?)\b"
                       r"|\b(piel|skin|pele|peau|rostro|rosto|face)\b.{0,12}\b(firme|radiante|luminos[ao]|joven|jovem|lis[ao]|perfeit[ao]|perfect[ao]?|firm|radiant|glowing|"
                       r"smooth|youthful|ferme)\b|\b(firm|radiant|glowing|smooth|youthful|perfect)\b.{0,8}\b(skin|face)\b"
                       r"|\b(liberar|release|soltar)\b.{0,25}\b(tensi[oó]n|tension|tensão|l[ií]quid\w*|fluid)\b", re.I)


def _leftover(new: str, old: str, facts: str) -> bool:
    grab = lambda t: {m[1].lower() for m in _PROMISE.finditer(t)}
    return bool((grab(new) & grab(old)) - grab(facts)) or bool(_INVENTED.search(new))


def _still_bad(ai, part, others=(), facts="") -> list[dict]:
    """Relê só a fala nova (sem a antiga, que confunde a IA) e devolve as arriscadas e as repetidas."""
    got = ai.ask("You check single lines of short video ads. A line is \"wrong\" only if its own words state or imply one of these: a change in the "
                 "viewer's or speaker's body, face, health or money; other people noticing a result; a cure or medical effect; a guarantee of result; a "
                 "hidden secret or an enemy; fake scarcity; shaming the viewer. Describing the product, the steps, the time it takes, the price, the "
                 "teacher, or inviting the viewer to watch or start is \"ok\". Do not guess beyond the words.",
                 [(e["id"], e["new_text"]) for e in part], ["words", "verdict"],
                 "Return a JSON list with n, words (copy the risky words, empty if none) and verdict.")
    out, seen = [], [e["new_text"] for e in others if e["new_text"]]
    for e in part:
        g = got.get(e["id"], {})
        if (g.get("verdict") == "wrong" and g.get("words", "").strip()) or flags(e["new_text"]) or _leftover(e["new_text"], e["old_text"], facts) or any(_same(e["new_text"], x) for x in seen):
            out.append(e)
        else:
            seen.append(e["new_text"])
    return out


_SEE = {"see": "who or what is in the frame, what they do, how close the camera is, light and colors",
        "skin": "skin of the face or body: smooth or with visible wrinkles, eye bags, sagging, spots; say if none is visible",
        "mood": "facial expression: smiling, talking, neutral, tired, sad, in pain"}
CLOSE = 0.65       # rosto ocupando mais que isto da altura do quadro = close extremo


def _shots(video: Path, duration: float) -> list[tuple[float, float, bytes, float]]:
    """Uma imagem por cena: (início, fim, jpg, tamanho do rosto)."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step, n, frames = max(round(fps / 2), 1), 0, []
    while cap.grab():
        if n % step == 0:
            ok, fr = cap.retrieve()
            if ok:
                k = 640 / max(fr.shape[:2])
                fr = cv2.resize(fr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                frames.append((n / fps, fr, cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (24, 32)).astype(np.float32)))
        n += 1
    cap.release()
    groups = []
    for f in frames:
        if groups and np.abs(f[2] - groups[-1][-1][2]).mean() < 22:
            groups[-1].append(f)
        else:
            groups.append([f])
    det = cv2.FaceDetectorYN.create("onnx", np.fromfile(str(Path(__file__).resolve().parent.parent / "modelos" / "rosto_yunet.onnx"), np.uint8),
                                    np.empty(0, np.uint8), (320, 320), 0.6)
    out = []
    for k, g in enumerate(groups):
        fr = g[len(g) // 2][1]
        det.setInputSize((fr.shape[1], fr.shape[0]))
        faces = det.detect(fr)[1]
        size = 0.0 if faces is None else float(max(x[3] for x in faces)) / fr.shape[0]
        end = groups[k + 1][0][0] if k + 1 < len(groups) else duration
        out.append((g[0][0], end, cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), size))
    return out


def _image_reason(d: dict, size: float) -> str:
    """Decide por regras fixas, a partir do que a IA descreveu e do tamanho do rosto."""
    clean = lambda k: re.sub(r"\b(no|not|without|none|free of)\b[^.;]*", "", d.get(k, "").lower())
    see, skin, mood = clean("see"), clean("skin"), clean("mood")
    if re.search(r"microscop|cross.section|tissue|cellular|skin layers?|layers? of (the )?skin|blood|surg|needle|syringe|open wound", see) or (
            not size and re.search(r"anatom|muscle|skull|organ\b|dermis|vein|vessel|fib(er|re)", see)):
        return "anatomia, corte de pele ou procedimento"
    if re.search(r"slim(e|y)|pus\b|mucus|thick (liquid|fluid)", see):
        return "líquido ou gosma"
    if re.search(r"pain|cry|sad|distress|scared|fear", mood):
        return "rosto triste ou com dor"
    if re.search(r"wrinkl|eye bags|bags under|sagging|spots|acne|blemish", skin) and not re.search(r"smil|happy|talk|speak", mood):
        return "rosto sério com rugas ou manchas em destaque, com cara de “antes”"
    return "close extremo no rosto" if size >= CLOSE else ""


def screen_images(video: Path, items: list[dict], duration: float, progress) -> None:
    """Olha as cenas e marca em cada fala: image_bad (motivo)."""
    shots = _shots(video, duration)
    ai = _AI(progress, eyes=True)
    try:
        seen = []
        for k, (a, b, jpg, size) in enumerate(shots, 1):
            if size >= CLOSE or b - a < 0.6:      # o tamanho do rosto já responde, ou a cena é um piscar
                seen.append({})
                continue
            progress(0.15 + 0.15 * k / len(shots), desc=f"IA olhando as cenas do vídeo… {k} de {len(shots)}")
            try:
                seen.append(ai.look(jpg, "You look at one frame of a video ad and report exactly what is visible. Ignore captions, buttons and arrows drawn "
                                         "on top.", _SEE))
            except ValueError:
                seen.append({})
            print(f"cena {a:.1f}-{b:.1f}s rosto {size:.2f}:", seen[-1], flush=True)
    finally:
        ai.close()
    for e in items:
        why = []
        for (a, b, _, size), d in zip(shots, seen):
            if min(b, e["t_end"]) - max(a, e["t_start"]) > 0.4:
                why.append(_image_reason(d, size))
        e["image_bad"] = "; ".join(dict.fromkeys(w for w in why if w))


def stock_queries(edits: list[dict], progress) -> dict[int, str]:
    """Do texto da cena para 2 a 4 palavras de busca em inglês."""
    ai = _AI(progress)
    try:
        got = ai.ask("Turn each b-roll idea into a stock video search query: 2 to 4 plain English words naming the main visible thing. Prefer objects, hands, "
                     "rooms and nature. No close-up of faces, no wrinkles, nothing medical, no brands.", [(e["id"], e["scene"]) for e in edits], ["query"],
                     "Return a JSON list with n and query.")
        out = {}
        for n, g in got.items():            # nada de pele ou rosto em close: é o que faz o YouTube limitar
            q = " ".join(w for w in g["query"].split() if not re.match(r"(?i)(face|facial|cheek|jaw|forehead|temple|skin|wrinkle|eye|mouth|lip|neck|close)", w))
            out[n] = q if len(q.split()) > 1 else "morning bathroom routine"
        return out
    finally:
        ai.close()


def hooks(items: list[dict], lang: str, level: str, facts: str, progress) -> list[str]:
    """Três aberturas diferentes para testar contra a original."""
    T = ENGLISH.get(lang, LANG_NAMES.get(lang, lang))
    kinds = ("a bold, surprising TRUE statement about the product", "start in the middle of the action: a direct instruction the viewer can do right now",
             "a curious, specific question about the routine, not about the viewer's body or problems")
    ai = _AI(progress)
    try:
        progress(0.4, desc="IA criando 3 ganchos…")
        script = "The whole ad, for context:\n" + " ".join(e["new_text"] if e["risk"] else e["old_text"] for e in items)[:3000]
        rows = [{"id": k, "old_text": items[0]["old_text"], "new_text": "", "why": "weak opening"} for k in (1, 2, 3)]
        for _ in range(2):
            todo = [r for r in rows if not r["new_text"]]
            if not todo:
                break
            got = ai.ask(_writer(T, level, facts) + "\nNow write OPENING lines (hooks) for the first three seconds: at most 12 words, they must stop the "
                         "scroll and also work as text on a muted screen.\n\n" + script, [(r["id"], "hook type: " + kinds[r["id"] - 1]) for r in todo],
                         ["rewrite"], f"Return a JSON list with n and rewrite (the hook in {T}).")
            for r in todo:
                r["new_text"] = got.get(r["id"], {}).get("rewrite", "").strip().strip('"“”')
            for r in _still_bad(ai, todo, [r for r in rows if r not in todo], facts):
                r["new_text"] = ""
        return [r["new_text"] for r in rows if r["new_text"]]
    finally:
        ai.close()


# ---------------------------------------------------------------- cenas de apoio

def scene_seconds(n: int) -> float:
    """Gasto estimado da cota para n cenas (imagem + movimento)."""
    return n * (12 + 45)


def scene_prompts(edits: list[dict], progress) -> dict[int, tuple[str, str]]:
    """Do português para as instruções em inglês: a imagem e o movimento."""
    try:
        ai = _AI(progress)
        try:
            got = ai.ask("You turn b-roll ideas into prompts. \"image\": one detailed sentence describing a realistic smartphone photo (subject, place, "
                         "light, framing). \"motion\": one short sentence with one simple slow movement in that shot. No text, no logos, no brands, "
                         "no famous people, no children, nothing sexual, no injuries.",
                         [(e["id"], e["scene"]) for e in edits], ["image", "motion"], "Return a JSON list with n, image and motion, in English.")
        finally:
            ai.close()
    except Exception as err:
        print("IA das cenas:", repr(err)[:300], flush=True)
        got = {}
    return {e["id"]: (got.get(e["id"], {}).get("image") or e["scene"],
                      got.get(e["id"], {}).get("motion") or "slow natural movement, slight handheld camera") for e in edits}


def _call(space: str, api: str, *args, say=None):
    from gradio_client import Client
    from huggingface_hub import get_token
    try:
        job = Client(space, token=get_token(), verbose=False).submit(*args, api_name=api)
        t0 = time.time()
        while not job.done():
            if time.time() - t0 > 900:
                job.cancel()
                raise ugc.UgcError("A fila do Hugging Face está muito longa agora. Tente mais tarde.")
            if say:
                r = job.status().rank
                say(f"fila: {r + 1}º lugar" if r else "gerando na nuvem")
            time.sleep(1.5)
        return job.result()
    except ugc.UgcError:
        raise
    except Exception as err:
        print("Hugging Face:", repr(err)[:500], flush=True)
        raise ugc._friendly(err) from err


def make_image(prompt: str, w: int, h: int, out: Path, say=None) -> Path:
    k = 1024 / max(w, h)
    r = _call(IMAGE_SPACE, "/edit_image", "[]", prompt + " Realistic candid smartphone photo, natural light, no text, no logos.", 7, False,
              max(256, round(w * k / 8) * 8), max(256, round(h * k / 8) * 8), 4, 1.0, say=say)
    data = (r or {}).get("image", "") if isinstance(r, dict) else ""
    if "," not in data:
        raise ugc.UgcError("A página de imagens do Hugging Face mudou o formato da resposta. Me avise para eu ajustar o Rygen.")
    out.write_bytes(base64.b64decode(data.split(",", 1)[1]))
    return out


def animate_image(img: Path, motion: str, seconds: float, out: Path, say=None) -> Path:
    from gradio_client import handle_file
    r = _call(VIDEO_SPACE, "/generate_video", handle_file(str(img)), motion, 4,
              "text, subtitles, watermark, logo, deformed hands, extra fingers, distorted face, static, jpeg artifacts",
              float(min(max(seconds, 2.0), SCENE_MAX)), 1, 1, 7, False, say=say)
    v = r[0] if isinstance(r, (list, tuple)) else r
    v = v.get("video") if isinstance(v, dict) else v
    if not v or not Path(v).exists():
        raise ugc.UgcError("A página de vídeo do Hugging Face terminou sem devolver a cena. Tente de novo.")
    out.write_bytes(Path(v).read_bytes())
    return out


def fit_clip(src: Path, w: int, h: int, seconds: float, fps: float, out: Path) -> Path:
    """Ajusta uma foto ou um vídeo ao tamanho e à duração do trecho. A foto ganha um zoom lento."""
    import cv2
    w, h = w // 2 * 2, h // 2 * 2
    crop = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},setsar=1"
    enc = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(out)]
    if src.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        img = ugc.read_photo(src)
        k = max(w / img.shape[1], h / img.shape[0]) * 1.001
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        y, x = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
        img, n = img[y:y + h, x:x + w], max(round(seconds * fps), 1)
        p = subprocess.Popen([media.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
                              "-i", "-", *enc], stdin=subprocess.PIPE)
        for i in range(n):
            z = 1 + 0.08 * i / n
            M = np.float32([[z, 0, w / 2 * (1 - z)], [0, z, h / 2 * (1 - z)]])
            p.stdin.write(cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR).tobytes())
        p.stdin.close()
        if p.wait():
            raise ugc.UgcError("Não consegui preparar a foto.")
        return out
    have = media.probe(src).duration or seconds
    if have >= seconds:
        vf = crop
    elif seconds / have <= 1.5:                    # estica um pouco
        vf = f"setpts={seconds / have:.5f}*PTS,{crop}"
    else:                                          # vai e volta, sem salto
        vf = f"{crop},split[a][b];[b]reverse[r];[a][r]concat=n=2,loop=loop=20:size=32767:start=0,setpts=N/({fps:.3f}*TB)"
    head = [] if have >= seconds or seconds / have <= 1.5 else ["-r", f"{fps:.3f}"]
    media.run([*head, "-i", str(src), "-filter_complex" if "[" in vf else "-vf", vf + ("" if "[" in vf else f",fps={fps:.3f}"), "-t", f"{seconds:.3f}", *enc])
    return out
