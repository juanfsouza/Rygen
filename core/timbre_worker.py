"""Roda dentro do .venv_timbre, separado do app. Fica aberto e recebe um trabalho por linha."""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import soundfile as sf
import torch

if os.environ.get("RYGEN_THREADS"):
    torch.set_num_threads(int(os.environ["RYGEN_THREADS"]))
from chatterbox.vc import ChatterboxVC

CORES = int(os.environ.get("RYGEN_THREADS") or os.cpu_count() or 4)
model = ChatterboxVC.from_pretrained("cpu")
now, where = None, "processador"
if os.environ.get("RYGEN_GPU"):
    try:
        import timbre_gpu
        where = timbre_gpu.attach(model, os.environ["RYGEN_GPU"])
    except Exception as err:
        where = "processador (" + " ".join(repr(err).split())[:200] + ")"
# no processador, várias frases ao mesmo tempo rendem mais que uma frase em muitos núcleos
SIDE = 1 if where == "placa de vídeo" else int(os.environ.get("RYGEN_SIDE") or max(1, min(CORES // 5, 3)))
pool = ThreadPoolExecutor(SIDE, initializer=lambda: torch.set_num_threads(max(CORES // SIDE, 1)))
print("ONDE " + where, flush=True)
print("PRONTO", flush=True)


def convert(w):
    sf.write(f"{w}.timbre.wav", model.generate(w).squeeze().cpu().numpy(), model.sr)


for line in sys.stdin:
    try:
        job = json.load(open(line.strip(), encoding="utf-8"))
        key = (job["ref"], os.path.getmtime(job["ref"]))
        if key != now:
            model.set_target_voice(job["ref"])
            now = key
        for k, f in enumerate(as_completed([pool.submit(convert, w) for w in job["wavs"]]), 1):
            f.result()
            print(f"FEITO {k}", flush=True)
        print("FIM", flush=True)
    except Exception as err:
        print("ERRO " + " ".join(repr(err).split())[:400], flush=True)
