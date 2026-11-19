"""verify/verify_parity_tf.py — LANGKAH 1 dan 2, sisi TensorFlow (CPU).

    python -m verify.verify_parity_tf                 # ketiga arsitektur
    python -m verify.verify_parity_tf --arch resnet8

Empat hal yang ditangani skrip ini:

1. Keras memanggang fungsi aktivasi ke dalam lapisan (Conv2D(activation="relu")),
   sedangkan PyTorch menerapkannya di luar modul. Aktivasi PyTorch karenanya
   dilewatkan dulu ke fungsi aktivasi yang sama sebelum dibandingkan.
2. Pemasangan lapisan memakai NAMA, bukan bentuk bobot. Nama PyTorch
   "block2.conv1" dianggap sama dengan nama Keras "block2_conv1". Kalau ada
   satu saja nama yang tidak ketemu, skrip GAGAL, bukan menebak lewat bentuk.
3. Keluaran akhir Keras sudah berupa probabilitas, jadi perbandingan utamanya
   pada logit yang dipusatkan agar selisih tidak tertelan pemampatan Softmax.
4. Selain menyuntikkan bobot PyTorch, skrip memeriksa bahwa pemuat bobot
   kanonik Keras (tf_side.models.load_canonical) menghasilkan angka yang sama
   dengan pemuat PyTorch — inilah kriteria lulus Langkah 2.

Berjalan di CPU. Tidak mengubah berkas apa pun.
"""

import argparse
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf

from common.weights import load_file
from tf_side.models import build_model, load_canonical

ATOL = 1e-5
INPUT_SIZE = 32
IN_DIR = "verify/evidence/v2/parity"

AKTIVASI = {
    "linear": lambda z: z,
    "relu": lambda z: np.maximum(z, 0.0),
    "tanh": np.tanh,
    "sigmoid": lambda z: 1.0 / (1.0 + np.exp(-z)),
    "softmax": lambda z: (lambda e: e / e.sum(-1, keepdims=True))(
        np.exp(z - z.max(-1, keepdims=True))),
}


def nama_aktivasi(layer) -> str:
    act = getattr(layer, "activation", None)
    return getattr(act, "__name__", "linear") if act is not None else "linear"


def pasangkan(names, layers):
    """Pemasangan berdasarkan nama saja. Gagal -> (None, nama yang hilang)."""
    by_name = {l.name: l for l in layers}
    hasil, hilang = [], []
    for nm in names:
        kunci = nm.replace(".", "_")
        if kunci in by_name:
            hasil.append(by_name[kunci])
        else:
            hilang.append(f"{nm} -> {kunci}")
    return (None, hilang) if hilang else (hasil, [])


def periksa_konstanta(model, meta):
    out = []
    bn = [l for l in model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    if bn and meta["bn_eps"] is not None:
        ke, km = float(bn[0].epsilon), float(bn[0].momentum)
        pe, pm = meta["bn_eps"], meta["bn_momentum"]
        out.append(f"  BatchNorm epsilon  : PyTorch {pe:g} | Keras {ke:g}")
        out.append(f"  BatchNorm momentum : PyTorch {pm:g} | Keras {km:g}"
                   f"  (setara PyTorch {1.0 - km:g})")
        if abs(pe - ke) > 1e-12:
            out.append("    !! epsilon BERBEDA — memengaruhi seluruh aktivasi ternormalisasi")
        if abs(pm - (1.0 - km)) > 1e-12:
            out.append("    !! momentum TIDAK setara setelah konversi konvensi")
    for l in model.layers:
        if isinstance(l, tf.keras.layers.Conv2D):
            s = l.strides[0] if isinstance(l.strides, (tuple, list)) else l.strides
            if s != 1 and l.padding == "same" and l.kernel_size[0] > 1:
                out.append(f"    !! '{l.name}': stride {s} dengan padding='same'. "
                           "Keras memberi padding asimetris, PyTorch simetris")
    return out


def periksa_pemuat_kanonik(arch, variant, urut, names, bn):
    """Langkah 2: pemuat kanonik kedua sisi harus menaruh angka yang sama."""
    model = build_model(arch, variant, INPUT_SIZE, bn=bn, dropout=False)
    load_canonical(model, arch, variant, 0, INPUT_SIZE)
    bobot, _ = load_file(arch, variant, 0, INPUT_SIZE)
    beda = 0.0
    for l in model.layers:
        if not l.weights:
            continue
        for j, w in enumerate(l.get_weights()):
            beda = max(beda, float(np.max(np.abs(w - bobot[f"{l.name}/{j}"]))))
    return beda


def verifikasi(arch, in_dir, bn):
    berkas = os.path.join(in_dir, f"parity_{arch}.npz")
    if not os.path.exists(berkas):
        print(f"LEWAT {arch}: {berkas} tidak ada. Jalankan export_parity_torch.py dulu.")
        return None

    d = np.load(berkas, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    names, variant = meta["names"], meta["variant"]

    print("=" * 78)
    print(f"ARSITEKTUR: {arch}" + (f" (varian {variant})" if arch == "custom" else ""))
    print("=" * 78)

    model = build_model(arch, variant, INPUT_SIZE, bn=bn, dropout=False)
    layers = [l for l in model.layers if l.weights]

    n_k = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    print(f"Parameter : PyTorch {meta['param_count']:,} | Keras terlatih {n_k:,}"
          + ("" if meta["param_count"] == n_k else "   <-- BERBEDA"))
    for baris in periksa_konstanta(model, meta):
        print(baris)

    if len(layers) != len(names):
        print(f"\nHASIL: TIDAK SEPADAN. Jumlah lapisan berparameter berbeda "
              f"(PyTorch {len(names)}, Keras {len(layers)}).")
        return False

    urut, hilang = pasangkan(names, layers)
    if urut is None:
        print("\nHASIL: TIDAK SEPADAN. Pemasangan berdasarkan nama gagal untuk: "
              + ", ".join(hilang))
        return False
    print(f"Pemasangan lapisan memakai NAMA untuk seluruh {len(urut)} lapisan.")

    beda_kanonik = periksa_pemuat_kanonik(arch, variant, urut, names, bn)
    print(f"Bobot awal kanonik pada Keras: maks |selisih| terhadap .npz "
          f"= {beda_kanonik:.3e}")

    for i, layer in enumerate(urut):
        baru = [d[f"w{i}_{j}"] for j in range(int(d[f"nw{i}"]))]
        lama = layer.get_weights()
        if len(lama) != len(baru) or any(a.shape != b.shape for a, b in zip(lama, baru)):
            print(f"\nHASIL: TIDAK SEPADAN pada '{names[i]}' -> '{layer.name}'.")
            print(f"  Keras   : {[a.shape for a in lama]}")
            print(f"  PyTorch : {[b.shape for b in baru]}")
            return False
        layer.set_weights(baru)
    print("Bobot PyTorch berhasil disuntikkan ke model Keras.")

    x = d["input"]
    probe = tf.keras.Model(inputs=model.inputs, outputs=[l.output for l in urut])
    keluaran = probe.predict(x, verbose=0)
    if not isinstance(keluaran, list):
        keluaran = [keluaran]

    print(f"\n{'lapisan PyTorch':<22}{'lapisan Keras':<20}{'aktivasi':<10}"
          f"{'maks |selisih|':>14}  status")
    print("-" * 78)

    gagal = []
    for i, (nm, layer, k_act) in enumerate(zip(names, urut, keluaran)):
        fn = nama_aktivasi(layer)
        a = AKTIVASI.get(fn, AKTIVASI["linear"])(d[f"act{i}"])
        b = np.asarray(k_act)
        if a.shape != b.shape:
            print(f"{nm:<22}{layer.name:<20}{fn:<10}{'bentuk beda':>14}  GAGAL")
            gagal.append(nm)
            continue
        sel = float(np.max(np.abs(a - b)))
        ok = sel <= ATOL
        print(f"{nm:<22}{layer.name:<20}{fn:<10}{sel:>14.3e}  {'ok' if ok else 'GAGAL'}")
        if not ok:
            gagal.append(nm)

    p_k = np.asarray(model.predict(x, verbose=0))
    pusat = lambda z: z - z.mean(axis=1, keepdims=True)
    d_logit = float(np.max(np.abs(
        pusat(np.log(np.clip(p_k, 1e-30, None))) - pusat(d["logits"]))))
    e = np.exp(d["logits"] - d["logits"].max(1, keepdims=True))
    p_pt = e / e.sum(1, keepdims=True)
    print("-" * 78)
    print(f"Logit dipusatkan             maks |selisih| = {d_logit:.3e}"
          f"   (ambang {ATOL:g})")
    print(f"Probabilitas keluaran        maks |selisih| = "
          f"{np.max(np.abs(p_pt - p_k)):.3e}   "
          f"prediksi sama {int((p_pt.argmax(1) == p_k.argmax(1)).sum())}/{len(x)}")

    if gagal or d_logit > ATOL or beda_kanonik > 0.0:
        print("\nHASIL: TIDAK SEPADAN."
              + (f" Divergensi pertama pada '{gagal[0]}'." if gagal else "")
              + (" Pemuat bobot kanonik tidak identik." if beda_kanonik > 0.0 else ""))
        return False
    print("\nHASIL: SEPADAN. Kedua model menghitung fungsi yang sama.")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="all", choices=["all", "lenet5", "custom", "resnet8"])
    ap.add_argument("--bn", default="matched", choices=["matched", "keras_default"])
    ap.add_argument("--in-dir", default=IN_DIR)
    a = ap.parse_args()
    daftar = ["lenet5", "custom", "resnet8"] if a.arch == "all" else [a.arch]
    hasil = {k: verifikasi(k, a.in_dir, a.bn) for k in daftar}
    print("\n" + "=" * 78)
    print(f"RINGKASAN  (tensorflow {tf.__version__}, toleransi {ATOL:g})")
    for k, v in hasil.items():
        print(f"  {k:<10}: " + ("SEPADAN" if v else "TIDAK SEPADAN" if v is False else "dilewat"))
    raise SystemExit(0 if all(v for v in hasil.values() if v is not None) else 1)


if __name__ == "__main__":
    main()
