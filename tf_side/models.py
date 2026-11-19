"""tf_side/models.py — padanan Keras dengan nama lapisan eksplisit.

Tiga hal yang membuat ResNet-8 Keras sebelumnya bukan arsitektur yang sama
dengan versi PyTorch (lihat patch-resnet8-keras.md):

1. Konvolusi 3x3 stride 2 memakai padding="same", yang pada Keras asimetris
   (nol di atas-kiri, satu baris tambahan di bawah-kanan) sedangkan PyTorch
   padding=1 simetris. Diganti ZeroPadding2D(1) + padding="valid".
2. Epsilon BatchNorm bawaan Keras 1e-3, PyTorch 1e-5 — seratus kali lipat.
3. Momentum BatchNorm berkonvensi terbalik: 0,1 PyTorch setara 0,9 Keras.

Kondisi "matched" menyamakan nomor 2 dan 3; kondisi "keras_default" sengaja
membiarkan bawaan Keras untuk keperluan ablasi.
"""

from typing import Any, Dict

import numpy as np
import tensorflow as tf

from common.arch import CUSTOM_VARIANTS, describe
from common.weights import load_file, load_trained

BN_KONDISI = {
    "matched": {"epsilon": 1e-5, "momentum": 0.9},     # setara PyTorch eps 1e-5, mom 0,1
    "keras_default": {"epsilon": 1e-3, "momentum": 0.99},
}

ADAM = {"learning_rate": 1e-3, "beta_1": 0.9, "beta_2": 0.999, "epsilon": 1e-7}


def _bn(bn: str, name: str) -> tf.keras.layers.BatchNormalization:
    return tf.keras.layers.BatchNormalization(name=name, **BN_KONDISI[bn])


def build_lenet5(input_size: int) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_size, input_size, 1)),
        tf.keras.layers.Conv2D(6, 5, activation="tanh", name="conv1"),
        tf.keras.layers.AveragePooling2D(2, name="pool1"),
        tf.keras.layers.Conv2D(16, 5, activation="tanh", name="conv2"),
        tf.keras.layers.AveragePooling2D(2, name="pool2"),
        tf.keras.layers.Conv2D(120, 5, activation="tanh", name="conv3"),
        tf.keras.layers.Flatten(name="flatten"),
        tf.keras.layers.Dense(84, activation="tanh", name="fc1"),
        tf.keras.layers.Dense(10, activation="softmax", name="fc2"),
    ], name="lenet5")


def build_custom_cnn(variant: Dict[str, Any], input_size: int,
                     dropout: bool = True) -> tf.keras.Model:
    f1, f2 = variant["filters"]
    L = [tf.keras.layers.Input(shape=(input_size, input_size, 1)),
         tf.keras.layers.Conv2D(f1, 3, activation="relu", name="conv1"),
         tf.keras.layers.MaxPooling2D(2, name="pool1"),
         tf.keras.layers.Conv2D(f2, 3, activation="relu", name="conv2")]
    if variant["pool2"]:
        L.append(tf.keras.layers.MaxPooling2D(2, name="pool2"))
    if variant["conv3"]:
        L.append(tf.keras.layers.Conv2D(128, 3, activation="relu", name="conv3"))
    L += [tf.keras.layers.Flatten(name="flatten"),
          tf.keras.layers.Dense(variant["dense"], activation="relu", name="fc1"),
          tf.keras.layers.Dropout(variant["dropout"] if dropout else 0.0, name="drop"),
          tf.keras.layers.Dense(10, activation="softmax", name="fc2")]
    return tf.keras.Sequential(L, name="custom")


def resnet_block(x, filters: int, stride: int, projection: bool, tag: str, bn: str):
    if stride != 1:
        # Padding eksplisit dan simetris, persis seperti PyTorch padding=1.
        y = tf.keras.layers.ZeroPadding2D(padding=1, name=f"{tag}_pad1")(x)
        y = tf.keras.layers.Conv2D(filters, 3, strides=stride, padding="valid",
                                   use_bias=False, name=f"{tag}_conv1")(y)
    else:
        y = tf.keras.layers.Conv2D(filters, 3, strides=1, padding="same",
                                   use_bias=False, name=f"{tag}_conv1")(x)
    y = _bn(bn, f"{tag}_bn1")(y)
    y = tf.keras.layers.ReLU(name=f"{tag}_relu1")(y)
    y = tf.keras.layers.Conv2D(filters, 3, strides=1, padding="same",
                               use_bias=False, name=f"{tag}_conv2")(y)
    y = _bn(bn, f"{tag}_bn2")(y)

    if projection:
        # Kernel 1x1 tidak terpengaruh masalah padding.
        x = tf.keras.layers.Conv2D(filters, 1, strides=stride, padding="same",
                                   use_bias=False, name=f"{tag}_proj_0")(x)
        x = _bn(bn, f"{tag}_proj_1")(x)

    y = tf.keras.layers.Add(name=f"{tag}_add")([x, y])
    return tf.keras.layers.ReLU(name=f"{tag}_relu2")(y)


def build_resnet8(input_size: int, bn: str = "matched") -> tf.keras.Model:
    inputs = tf.keras.layers.Input(shape=(input_size, input_size, 1))
    x = tf.keras.layers.Conv2D(16, 3, strides=1, padding="same", use_bias=False,
                               name="conv")(inputs)
    x = _bn(bn, "bn")(x)
    x = tf.keras.layers.ReLU(name="relu")(x)
    x = resnet_block(x, 16, 1, False, "block1", bn)
    x = resnet_block(x, 32, 2, True, "block2", bn)
    x = resnet_block(x, 64, 2, True, "block3", bn)
    x = tf.keras.layers.GlobalAveragePooling2D(name="pool")(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax", name="fc")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="resnet8")


def build_model(arch: str, variant: str = "V0", input_size: int = 32,
                bn: str = "matched", dropout: bool = True) -> tf.keras.Model:
    if arch == "lenet5":
        return build_lenet5(input_size)
    if arch == "custom":
        if variant not in CUSTOM_VARIANTS:
            raise ValueError(f"Varian custom tidak dikenal: {variant}")
        return build_custom_cnn(CUSTOM_VARIANTS[variant], input_size, dropout)
    if arch == "resnet8":
        return build_resnet8(input_size, bn)
    raise ValueError(f"Arsitektur tidak dikenal: {arch}")


def make_optimizer(lr: float = ADAM["learning_rate"]) -> tf.keras.optimizers.Optimizer:
    """Adam dengan seluruh konstanta ditetapkan eksplisit (kekurangan 6)."""
    return tf.keras.optimizers.Adam(learning_rate=lr, beta_1=ADAM["beta_1"],
                                    beta_2=ADAM["beta_2"], epsilon=ADAM["epsilon"])


# --------------------------------------------------------------------------
# Pemuat bobot kanonik — pemasangan berdasarkan NAMA
# --------------------------------------------------------------------------
def _suntik(model: tf.keras.Model, spec: Dict[str, Any],
            bobot: Dict[str, np.ndarray]) -> int:
    """Pasang bobot tata letak Keras berdasarkan NAMA lapisan."""
    by_name = {l.name: l for l in model.layers if l.weights}
    nama_spec = [L["name"] for L in spec["layers"]]
    if sorted(by_name) != sorted(nama_spec):
        raise SystemExit(
            "GALAT: nama lapisan Keras tidak cocok dengan deskripsi arsitektur.\n"
            f"  Keras      : {sorted(by_name)}\n  spesifikasi: {sorted(nama_spec)}")

    for L in spec["layers"]:
        nama = L["name"]
        if L["kind"] == "bn":
            baru = [bobot[f"{nama}/{j}"] for j in range(4)]
        else:
            baru = [bobot[f"{nama}/0"]] + ([bobot[f"{nama}/1"]] if L["bias"] else [])
        lama = by_name[nama].get_weights()
        if len(lama) != len(baru) or any(tuple(a.shape) != tuple(b.shape)
                                         for a, b in zip(lama, baru)):
            raise SystemExit(
                f"GALAT: bentuk bobot '{nama}' tidak cocok.\n"
                f"  Keras   : {[tuple(a.shape) for a in lama]}\n"
                f"  kanonik : {[tuple(b.shape) for b in baru]}")
        by_name[nama].set_weights(baru)

    n_par = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    if n_par != spec["trainable_params"]:
        raise SystemExit(f"GALAT: parameter terlatih {n_par:,} != "
                         f"{spec['trainable_params']:,} menurut deskripsi.")
    return n_par


def load_canonical(model: tf.keras.Model, arch: str, variant: str, seed: int,
                   input_size: int = 32, init_dir: str = None) -> Dict[str, Any]:
    kwargs = {} if init_dir is None else {"init_dir": init_dir}
    bobot, meta = load_file(arch, variant, seed, input_size, **kwargs)
    n_par = _suntik(model, describe(arch, variant, input_size), bobot)
    return {"dimuat": True, "berkas": meta.get("checksum"),
            "init_checksum": meta["checksum"], "trainable_params": n_par,
            "sumber": "common/weights.py"}


def load_npz(model: tf.keras.Model, arch: str, variant: str, path: str,
             input_size: int = 32) -> Dict[str, Any]:
    """Muat bobot TERLATIH dari jalur sembarang (hasil --save-model)."""
    bobot, meta = load_trained(path, arch, variant, input_size)
    n_par = _suntik(model, describe(arch, variant, input_size), bobot)
    return {"dimuat": True, "checksum": meta["checksum"], "trainable_params": n_par,
            "meta": meta}


def ekspor_bobot(model: tf.keras.Model, arch: str, variant: str,
                 input_size: int = 32) -> Dict[str, np.ndarray]:
    """Bobot model Keras berkunci nama lapisan — sudah dalam tata letak Keras."""
    spec = describe(arch, variant, input_size)
    by_name = {l.name: l for l in model.layers if l.weights}
    keluar: Dict[str, np.ndarray] = {}
    for L in spec["layers"]:
        for j, w in enumerate(by_name[L["name"]].get_weights()):
            keluar[f"{L['name']}/{j}"] = np.asarray(w, dtype=np.float32)
    return keluar


if __name__ == "__main__":
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    for arch, v in (("lenet5", "base"), ("custom", "V0"), ("resnet8", "base")):
        m = build_model(arch, v)
        info = load_canonical(m, arch, v, 0)
        print(f"{arch:<8} {info['trainable_params']:>9,} par  "
              f"init {info['init_checksum']}  lapisan berbobot "
              f"{len([l for l in m.layers if l.weights])}")
