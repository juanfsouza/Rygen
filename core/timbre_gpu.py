"""Leva a rede pesada do conversor de timbre para a placa de vídeo (DirectML: AMD, NVIDIA ou Intel). Roda no .venv_timbre."""
import os
import time

import numpy as np
import torch
from torch import nn


class _Plain(nn.Module):
    """A mesma rede, sem as máscaras: aqui o áudio nunca tem sobra para mascarar."""

    def __init__(self, est):
        super().__init__()
        self.e = est

    def forward(self, x, mu, t, spks, cond):
        e, n = self.e, x.shape[-1]
        ones = torch.ones_like(x[:, :1])
        t = e.time_mlp(e.time_embeddings(t))
        x = torch.cat([x, mu, spks.unsqueeze(-1).expand(-1, -1, n), cond], dim=1)

        def run(x, resnet, blocks):
            x = resnet(x, ones, t).transpose(1, 2)
            for b in blocks:
                x = b(hidden_states=x, attention_mask=None, timestep=t)
            return x.transpose(1, 2)

        hid = []
        for res, blocks, down in e.down_blocks:
            x = run(x, res, blocks)
            hid.append(x)
            x = down(x)
        for res, blocks in e.mid_blocks:
            x = run(x, res, blocks)
        for res, blocks, up in e.up_blocks:
            x = up(run(torch.cat([x, hid.pop()], dim=1), res, blocks))
        return e.final_proj(e.final_block(x, ones))


def example(n):
    g = torch.Generator().manual_seed(3)
    r = lambda *s: torch.randn(*s, generator=g)
    return r(2, 80, n), r(2, 80, n), torch.full((2,), 0.4), r(2, 80), r(2, 80, n)


def export(est, path):
    names = ["x", "mu", "t", "spks", "cond"]
    tmp = str(path) + ".tmp"
    with torch.no_grad():
        torch.onnx.export(_Plain(est).eval(), example(120), tmp, input_names=names, output_names=["y"], opset_version=17, dynamo=False,
                          dynamic_axes={**{k: {2: "n"} for k in ("x", "mu", "cond", "y")}})
    os.replace(tmp, path)


def attach(model, path, providers=("DmlExecutionProvider",)) -> str:
    """Troca a rede pela versão da placa de vídeo, só se ela der o mesmo resultado e for mais rápida. Devolve o que ficou."""
    import onnxruntime as ort
    est = model.s3gen.flow.decoder.estimator
    have = [p for p in providers if p in ort.get_available_providers()]
    if not have or est.meanflow or len(est.down_blocks) != 1:
        return "processador (sem suporte à placa de vídeo)"
    if not os.path.exists(path):
        print("PREPARANDO", flush=True)
        export(est, path)
    opt = ort.SessionOptions()
    opt.enable_mem_pattern = False          # exigência do DirectML
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.log_severity_level = 3
    s = ort.InferenceSession(str(path), opt, providers=list(dict.fromkeys([*have, "CPUExecutionProvider"])))
    if s.get_providers()[0] != have[0]:
        return "processador (a placa de vídeo não abriu)"

    def fast(x, mask, mu, t, spks=None, cond=None, r=None):
        y = s.run(None, {k: v.detach().cpu().numpy() for k, v in (("x", x), ("mu", mu), ("t", t), ("spks", spks), ("cond", cond))})[0]
        return torch.from_numpy(y)

    a = example(900)
    with torch.inference_mode():
        fast(a[0], None, *a[1:])            # a 1ª prepara a placa
        t0 = time.time()
        y = fast(a[0], None, *a[1:])
        t1 = time.time()
        z = est(a[0], torch.ones_like(a[0][:, :1]), *a[1:])
        t2 = time.time()
    gap = float((y - z).abs().max() / z.abs().max())
    print(f"placa {t1 - t0:.2f}s, processador {t2 - t1:.2f}s, diferença {gap:.5f}", flush=True)
    if not np.isfinite(gap) or gap > 0.02:
        return "processador (a placa de vídeo deu resultado diferente)"
    if t1 - t0 > 0.8 * (t2 - t1):
        return "processador (mais rápido que a placa de vídeo)"
    est.forward = fast
    return "placa de vídeo"
