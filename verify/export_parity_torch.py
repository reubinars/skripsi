"""verify/export_parity_torch.py — LANGKAH 1 dan 2, sisi PyTorch (CPU).

    python -m verify.export_parity_torch                 # ketiga arsitektur
    python -m verify.export_parity_torch --arch resnet8

Menyimpan bobot dan aktivasi model PyTorch dalam TATA LETAK KERAS ke
verify/evidence/v2/parity/parity_{arch}.npz, memakai bobot awal kanonik dari common/weights.py.

Statistik BatchNorm sengaja diganggu (--perturb-bn, menyala secara bawaan)
supaya tiap lapisan BN membawa angka yang berbeda. Kalau tidak, seluruh BN
berada pada nilai awal yang sama dan lapisan yang TERTUKAR pun tetap lolos —
persis risiko yang dijelaskan pada patch-resnet8-keras.md.
"""

import argparse
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn

from common.arch import describe
from common.weights import keras_dense_to_torch
from torch_side.models import build_model, load_canonical

INPUT_SIZE = 32
BATCH = 8
SEED = 0
OUT_DIR = "verify/evidence/v2/parity"

PARAM_TYPES = (nn.Conv2d, nn.Linear, nn.BatchNorm2d)
KIND = {nn.Conv2d: "conv", nn.Linear: "dense", nn.BatchNorm2d: "bn"}


def perturb_bn(model: nn.Module, seed: int = 1234) -> None:
    """Beri tiap BatchNorm gamma/beta/mean/var yang berbeda-beda."""
    g = np.random.default_rng(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                c = m.num_features
                m.weight.copy_(torch.from_numpy(g.uniform(0.5, 1.5, c).astype("float32")))
                m.bias.copy_(torch.from_numpy(g.uniform(-0.5, 0.5, c).astype("float32")))
                m.running_mean.copy_(torch.from_numpy(g.uniform(-1.0, 1.0, c).astype("float32")))
                m.running_var.copy_(torch.from_numpy(g.uniform(0.5, 2.0, c).astype("float32")))


def export(arch: str, variant: str, bn: str, perturb: bool, out_dir: str) -> str:
    print("=" * 70)
    print(f"PyTorch — {arch}" + (f" (varian {variant})" if arch == "custom" else ""))

    torch.manual_seed(SEED)
    # Dropout dimatikan: model dievaluasi pada mode eval, jadi tidak berpengaruh,
    # tetapi menegaskan bahwa yang dibandingkan murni fungsi deterministik.
    model = build_model(arch, variant, INPUT_SIZE, bn=bn, dropout=False)
    info = load_canonical(model, arch, variant, SEED, INPUT_SIZE)
    if perturb:
        perturb_bn(model)
    model.eval()

    jejak = []
    handles = []
    for n, m in [(n, m) for n, m in model.named_modules() if not list(m.children())]:
        def hook(mod, inp, out, nm=n, keep=isinstance(m, PARAM_TYPES)):
            a = out.detach().numpy()
            jejak.append((nm, a.shape, a if keep else None))
        handles.append(m.register_forward_hook(hook))

    rng = np.random.default_rng(SEED)
    x_nhwc = rng.uniform(-1.0, 1.0, (BATCH, INPUT_SIZE, INPUT_SIZE, 1)).astype("float32")
    with torch.no_grad():
        logits = model(torch.from_numpy(x_nhwc.transpose(0, 3, 1, 2))).numpy()
    for h in handles:
        h.remove()

    aktivasi = {n: a for n, _, a in jejak if a is not None}
    spec = describe(arch, variant, INPUT_SIZE)
    flatten_from = {L["name"]: L.get("flatten_from")
                    for L in spec["layers"] if L["kind"] == "dense"}

    mods = [(n, m) for n, m in model.named_modules() if isinstance(m, PARAM_TYPES)]
    store = {"input": x_nhwc, "logits": logits}
    names, kinds = [], []

    for idx, (name, m) in enumerate(mods):
        kind = KIND[type(m)]
        names.append(name)
        kinds.append(kind)

        if kind == "conv":
            ws = [m.weight.detach().numpy().transpose(2, 3, 1, 0)]      # OIHW -> HWIO
            if m.bias is not None:
                ws.append(m.bias.detach().numpy())
        elif kind == "dense":
            ff = flatten_from.get(name.replace(".", "_"))
            w = m.weight.detach().numpy()
            if ff is not None:
                # kebalikan keras_dense_to_torch: (out,in) PyTorch -> (in,out) Keras
                h, s, c = (int(v) for v in ff)
                w = w.T.reshape(c, h, s, w.shape[0]).transpose(1, 2, 0, 3).reshape(h * s * c, -1)
            else:
                w = w.T
            ws = [w, m.bias.detach().numpy()]
        else:
            ws = [m.weight.detach().numpy(), m.bias.detach().numpy(),
                  m.running_mean.detach().numpy(), m.running_var.detach().numpy()]

        store[f"nw{idx}"] = np.array(len(ws))
        for j, w in enumerate(ws):
            store[f"w{idx}_{j}"] = np.ascontiguousarray(w)

        a = aktivasi[name]
        store[f"act{idx}"] = a.transpose(0, 2, 3, 1) if a.ndim == 4 else a

    bnmods = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    meta = {
        "arch": arch, "variant": variant if arch == "custom" else "base",
        "bn_kondisi": bn, "names": names, "kinds": kinds, "perturb_bn": bool(perturb),
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "init_checksum": info["init_checksum"],
        "bn_eps": float(bnmods[0].eps) if bnmods else None,
        "bn_momentum": float(bnmods[0].momentum) if bnmods else None,
        "torch_version": torch.__version__,
    }
    store["meta"] = np.array(json.dumps(meta))

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"parity_{arch}.npz")
    np.savez_compressed(out, **store)
    print(f"  {len(mods)} lapisan berparameter, {meta['param_count']:,} parameter -> {out}")
    print(f"  bobot awal kanonik {info['init_checksum']}"
          + ("  (statistik BN diganggu untuk uji pemasangan)" if perturb else ""))
    if bnmods:
        print(f"  BatchNorm epsilon {meta['bn_eps']:g}, momentum {meta['bn_momentum']:g}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="all", choices=["all", "lenet5", "custom", "resnet8"])
    ap.add_argument("--variant", default="V0")
    ap.add_argument("--bn", default="matched", choices=["matched", "keras_default"])
    ap.add_argument("--no-perturb-bn", action="store_true")
    ap.add_argument("--out-dir", default=OUT_DIR)
    a = ap.parse_args()
    for arch in (["lenet5", "custom", "resnet8"] if a.arch == "all" else [a.arch]):
        export(arch, a.variant if arch == "custom" else "base", a.bn,
               not a.no_perturb_bn, a.out_dir)
    print("\nSelesai. Jalankan verify_parity_tf.py di environment TensorFlow.")


if __name__ == "__main__":
    main()
