"""tf_side/prediksi_uji.py — prediksi ASLI Keras atas data uji, dari bobot terlatih.

Dipanggil export_demo.py (environment PyTorch) lewat subprocess. Hasilnya
menjadi pembanding untuk membuktikan bahwa bobot hasil latih TensorFlow yang
dipindah ke graf PyTorch lalu diekspor ke ONNX menghitung fungsi yang sama.

    python -m tf_side.prediksi_uji --bobot demo_export/bobot_tensorflow.npz \\
        --out demo_export/_keras_asli.npz
"""

import argparse
import os
import sys

# --gpu-deterministik: jalankan di GPU dengan setup() yang sama dengan pelatihan
# (op determinism menyala), supaya evaluasinya setara dengan evaluasi skripsi.
if "--gpu-deterministik" not in sys.argv:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

from common.data import load_splits
from tf_side.models import build_model, load_npz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bobot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="custom")
    ap.add_argument("--variant", default="V0")
    ap.add_argument("--gpu-deterministik", action="store_true")
    a = ap.parse_args()
    if a.gpu_deterministik:
        from tf_side.common_tf import setup
        setup(0)

    model = build_model(a.arch, a.variant, 32, dropout=True)
    info = load_npz(model, a.arch, a.variant, a.bobot)
    x = load_splits(seed=0)["x_test"]
    probs = np.concatenate([np.asarray(model(x[i:i + 500], training=False))
                            for i in range(0, len(x), 500)])
    np.savez(a.out, probs=probs.astype(np.float32), pred=probs.argmax(1),
             checksum_bobot=np.array(info["checksum"]),
             tf_version=np.array(tf.__version__))
    print(f"prediksi Keras asli: {len(probs)} citra -> {a.out}")


if __name__ == "__main__":
    main()
