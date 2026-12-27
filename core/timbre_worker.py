"""Roda dentro do .venv_timbre, separado do app."""
import json
import sys

import soundfile as sf
from chatterbox.vc import ChatterboxVC

job = json.load(open(sys.argv[1], encoding="utf-8"))
model = ChatterboxVC.from_pretrained("cpu")
model.set_target_voice(job["ref"])
for k, w in enumerate(job["wavs"], 1):
    out = model.generate(w)
    sf.write(f"{w}.timbre.wav", out.squeeze().cpu().numpy(), model.sr)
    print(f"FEITO {k}", flush=True)
