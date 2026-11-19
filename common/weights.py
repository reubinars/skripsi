"""common/weights.py — bobot awal kanonik. HANYA numpy + stdlib.

Kekurangan nomor 1, 7, dan 8: seed yang sama tidak menghasilkan bobot yang sama
di kedua framework, mode He berbeda (fan_out lawan fan_in), dan lapisan keluaran
memakai bawaan masing-masing. Semuanya hilang kalau bobot awal dibangkitkan
sekali oleh NumPy lalu disuntikkan ke ketiga lengan.

    python -m common.weights --arch all --seeds 0-9

Berkas keluaran: cache/init/init_{arch}_{variant}_{seed}.npz
Isi: satu larik per bobot, kunci "{nama_lapisan}/{i}", dalam tata letak Keras.
     Ditambah kunci "__meta__" berisi JSON (arsitektur, urutan lapisan, checksum).
"""

import argparse
import json
import os
from typing import Any, Dict, List

import numpy as np

from common.arch import (INIT_HE_FAN_IN, INIT_HE_FAN_OUT, INIT_PT_DEFAULT,
                         describe)
from common.data import checksum

INIT_DIR = os.environ.get("SKRIPSI_INIT_DIR", "cache/init")


def _rng(seed: int, arch: str, variant: str, idx: int) -> np.random.Generator:
    """Aliran acak terpisah per lapisan supaya stabil terhadap perubahan urutan."""
    import hashlib
    tag = int(hashlib.sha256(f"{arch}/{variant}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence([int(seed), tag, int(idx)]))


def generate(arch: str, variant: str = "V0", seed: int = 0,
             input_size: int = 32) -> Dict[str, np.ndarray]:
    """Bangkitkan seluruh bobot awal satu model dalam tata letak Keras."""
    spec = describe(arch, variant, input_size)
    keluar: Dict[str, np.ndarray] = {}

    for i, L in enumerate(spec["layers"]):
        g = _rng(seed, arch, variant, i)
        nama, kind = L["name"], L["kind"]

        if kind == "bn":
            c = L["shape"][0]
            keluar[f"{nama}/0"] = np.ones(c, np.float32)    # gamma
            keluar[f"{nama}/1"] = np.zeros(c, np.float32)   # beta
            keluar[f"{nama}/2"] = np.zeros(c, np.float32)   # moving_mean
            keluar[f"{nama}/3"] = np.ones(c, np.float32)    # moving_var
            continue

        bentuk, init = L["shape"], L["init"]
        if init == INIT_HE_FAN_OUT:
            w = g.normal(0.0, np.sqrt(2.0 / L["fan_out"]), bentuk).astype(np.float32)
            b = np.zeros(L["bias_shape"], np.float32)
        elif init == INIT_HE_FAN_IN:
            w = g.normal(0.0, np.sqrt(2.0 / L["fan_in"]), bentuk).astype(np.float32)
            b = np.zeros(L["bias_shape"], np.float32)
        elif init == INIT_PT_DEFAULT:
            # kaiming_uniform_(a=sqrt(5)) menyusut menjadi U(+-1/sqrt(fan_in)),
            # dan bias torch.nn memakai batas yang sama.
            batas = 1.0 / np.sqrt(L["fan_in"])
            w = g.uniform(-batas, batas, bentuk).astype(np.float32)
            b = g.uniform(-batas, batas, L["bias_shape"]).astype(np.float32)
        else:
            raise ValueError(f"Skema inisialisasi tidak dikenal: {init}")

        keluar[f"{nama}/0"] = w
        if L["bias"]:
            keluar[f"{nama}/1"] = b
    return keluar


def path_for(arch: str, variant: str, seed: int, init_dir: str = INIT_DIR) -> str:
    v = variant if arch == "custom" else "base"
    return os.path.join(init_dir, f"init_{arch}_{v}_{seed}.npz")


def build_file(arch: str, variant: str, seed: int, input_size: int = 32,
               init_dir: str = INIT_DIR) -> str:
    spec = describe(arch, variant, input_size)
    w = generate(arch, variant, seed, input_size)
    meta = {
        "arch": arch, "variant": spec["variant"], "seed": int(seed),
        "input_size": int(input_size),
        "order": [L["name"] for L in spec["layers"]],
        "kinds": {L["name"]: L["kind"] for L in spec["layers"]},
        "flatten_from": {L["name"]: L.get("flatten_from")
                         for L in spec["layers"] if L["kind"] == "dense"},
        "trainable_params": spec["trainable_params"],
        "checksum": checksum(np.concatenate([w[k].ravel() for k in sorted(w)])),
    }
    out = path_for(arch, variant, seed, init_dir)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, __meta__=np.array(json.dumps(meta)), **w)
    return out


def load_file(arch: str, variant: str, seed: int, input_size: int = 32,
              init_dir: str = INIT_DIR, autobuild: bool = True):
    """Muat bobot kanonik. Gagal muat berarti keluar dengan kode bukan nol."""
    p = path_for(arch, variant, seed, init_dir)
    if not os.path.exists(p):
        if not autobuild:
            raise SystemExit(f"GALAT: bobot awal kanonik tidak ada: {p}")
        build_file(arch, variant, seed, input_size, init_dir)
    d = np.load(p, allow_pickle=True)
    meta = json.loads(str(d["__meta__"]))
    if meta["arch"] != arch or meta["seed"] != int(seed):
        raise SystemExit(f"GALAT: metadata {p} tidak cocok dengan permintaan.")
    bobot = {k: np.asarray(d[k], dtype=np.float32) for k in d.files if k != "__meta__"}

    validasi_bentuk(bobot, arch, variant, input_size, p)
    return bobot, meta


def validasi_bentuk(bobot: Dict[str, np.ndarray], arch: str, variant: str,
                    input_size: int, sumber: str) -> None:
    """Tegakkan kecocokan bentuk terhadap deskripsi arsitektur.

    Kalau tidak cocok, hentikan; jangan pernah diam-diam memakai bobot bawaan
    framework.
    """
    spec = describe(arch, variant, input_size)
    for L in spec["layers"]:
        harus = ([L["shape"], L["bias_shape"], L["bias_shape"], L["bias_shape"]]
                 if L["kind"] == "bn"
                 else [L["shape"]] + ([L["bias_shape"]] if L["bias"] else []))
        for j, bentuk in enumerate(harus):
            kunci = f"{L['name']}/{j}"
            if kunci not in bobot:
                raise SystemExit(f"GALAT: {sumber} tidak memuat {kunci}.")
            if tuple(bobot[kunci].shape) != tuple(bentuk):
                raise SystemExit(
                    f"GALAT: bentuk {kunci} pada {sumber} adalah {bobot[kunci].shape}, "
                    f"seharusnya {tuple(bentuk)}.")


# --------------------------------------------------------------------------
# Bobot TERLATIH — format yang sama persis dengan bobot awal kanonik
# --------------------------------------------------------------------------
def save_trained(path: str, bobot: Dict[str, np.ndarray], arch: str, variant: str,
                 meta: Dict[str, Any], input_size: int = 32) -> str:
    """Simpan bobot hasil pelatihan dalam tata letak Keras.

    Formatnya sengaja sama dengan init_*.npz, supaya bobot hasil latih PyTorch
    maupun TensorFlow dapat dimuat oleh pemuat yang kesepadanannya sudah
    dibuktikan verify/verify_parity_tf.py — tanpa pemetaan bobot baru.
    """
    validasi_bentuk(bobot, arch, variant, input_size, path)
    isi = dict(meta)
    isi.update({"arch": arch, "variant": variant if arch == "custom" else "base",
                "input_size": int(input_size), "jenis": "bobot_terlatih",
                "checksum": checksum(np.concatenate(
                    [bobot[k].ravel() for k in sorted(bobot)]))})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, __meta__=np.array(json.dumps(isi)),
             **{k: np.ascontiguousarray(v, dtype=np.float32) for k, v in bobot.items()})
    return isi["checksum"]


def load_trained(path: str, arch: str, variant: str, input_size: int = 32):
    if not os.path.exists(path):
        raise SystemExit(f"GALAT: bobot terlatih tidak ada: {path}")
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["__meta__"]))
    if meta.get("arch") != arch:
        raise SystemExit(f"GALAT: {path} berisi arsitektur {meta.get('arch')}, bukan {arch}.")
    bobot = {k: np.asarray(d[k], dtype=np.float32) for k in d.files if k != "__meta__"}
    validasi_bentuk(bobot, arch, variant, input_size, path)
    return bobot, meta


def torch_dense_to_keras(w: np.ndarray, flatten_from) -> np.ndarray:
    """Kebalikan keras_dense_to_torch: (out,in) PyTorch -> (in,out) Keras."""
    if flatten_from is None:
        return np.ascontiguousarray(w.T)
    h, s, c = (int(v) for v in flatten_from)
    assert h * s * c == w.shape[1], (flatten_from, w.shape)
    return np.ascontiguousarray(
        w.T.reshape(c, h, s, w.shape[0]).transpose(1, 2, 0, 3).reshape(h * s * c, -1))


def keras_dense_to_torch(w: np.ndarray, flatten_from) -> np.ndarray:
    """Ubah bobot Dense tata letak Keras (in,out) menjadi tata letak PyTorch (out,in).

    Kalau lapisan berada tepat sesudah perataan tensor 4D, urutan kolomnya juga
    dipermutasi: Keras meratakan (H, W, C) sedangkan PyTorch (C, H, W).
    """
    if flatten_from is None:
        return np.ascontiguousarray(w.T)
    h, s, c = (int(v) for v in flatten_from)
    assert h * s * c == w.shape[0], (flatten_from, w.shape)
    return np.ascontiguousarray(
        w.reshape(h, s, c, w.shape[1]).transpose(2, 0, 1, 3)
         .reshape(h * s * c, w.shape[1]).T)


def _parse_seeds(teks: str) -> List[int]:
    keluar: List[int] = []
    for bagian in teks.split(","):
        if "-" in bagian:
            a, b = bagian.split("-")
            keluar.extend(range(int(a), int(b) + 1))
        else:
            keluar.append(int(bagian))
    return keluar


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="all")
    ap.add_argument("--variant", default="V0")
    ap.add_argument("--variants", default=None,
                    help="daftar varian custom, misalnya V0,V1,...,V7")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--input-size", type=int, default=32)
    ap.add_argument("--init-dir", default=INIT_DIR)
    a = ap.parse_args()

    arsitektur = ["lenet5", "custom", "resnet8"] if a.arch == "all" else [a.arch]
    varian = a.variants.split(",") if a.variants else [a.variant]
    for arch in arsitektur:
        vs = varian if arch == "custom" else ["base"]
        for v in vs:
            for s in _parse_seeds(a.seeds):
                p = build_file(arch, v, s, a.input_size, a.init_dir)
                _, m = load_file(arch, v, s, a.input_size, a.init_dir)
                print(f"{p}  {m['trainable_params']:>9,} par  {m['checksum']}")


if __name__ == "__main__":
    main()
