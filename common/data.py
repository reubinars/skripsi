"""common/data.py — pemuat MNIST bersama. HANYA numpy + stdlib.

Menjamin ketiga lengan melihat larik yang sama persis:
  * dibaca langsung dari berkas IDX (bukan cache Keras, bukan torchvision),
  * padding 28 -> 32 dilakukan SEBELUM normalisasi sehingga bingkai bernilai
    -1 (latar), bukan 0 (abu-abu) — kekurangan nomor 10,
  * pembagian 90:10 dari permutasi NumPy,
  * urutan tiap epoch dari NumPy, bukan dari DataLoader maupun tf.data,
  * pemotongan batch dilakukan sekali di awal sebagai irisan NumPy.

Swa-uji:
    python -m common.data --selftest
"""

import argparse
import hashlib
import os
from typing import Dict, List, Tuple

import numpy as np

INPUT_SIZE = 32
VAL_FRACTION = 0.1
DEFAULT_DATA_DIR = os.environ.get("SKRIPSI_DATA_DIR", "./data")


# --------------------------------------------------------------------------
# Pembacaan IDX
# --------------------------------------------------------------------------
def _resolve_mnist_raw_dir(data_dir: str) -> str:
    berkas = ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
              "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")
    for kandidat in (os.path.join(data_dir, "MNIST", "raw"),
                     os.path.join(data_dir, "mnist", "raw"),
                     os.path.join(data_dir, "raw"), data_dir):
        if all(os.path.exists(os.path.join(kandidat, n)) for n in berkas):
            return kandidat
    raise FileNotFoundError(
        f"Berkas IDX MNIST tidak ditemukan di bawah {data_dir!r}.")


def _load_idx_images(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic, n, rows, cols = np.frombuffer(f.read(16), dtype=">i4")
        if int(magic) != 2051:
            raise ValueError(f"Magic citra tak terduga di {path}: {int(magic)}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(int(n), int(rows), int(cols))


def _load_idx_labels(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic, n = np.frombuffer(f.read(8), dtype=">i4")
        if int(magic) != 2049:
            raise ValueError(f"Magic label tak terduga di {path}: {int(magic)}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(int(n))


# --------------------------------------------------------------------------
# Prapemrosesan
# --------------------------------------------------------------------------
def pad_then_normalize(x_uint8: np.ndarray, input_size: int = INPUT_SIZE) -> np.ndarray:
    """Padding pada skala mentah [0,255] lalu normalisasi ke [-1,1].

    Urutan ini penting: bingkai diisi 0 pada skala mentah, yang setelah
    normalisasi menjadi -1, yaitu warna latar MNIST. Kalau normalisasi
    dilakukan lebih dahulu, bingkai bernilai 0 pada skala [-1,1], yaitu abu-abu.
    """
    pad = max((input_size - x_uint8.shape[1]) // 2, 0)
    if pad > 0:
        x_uint8 = np.pad(x_uint8, ((0, 0), (pad, pad), (pad, pad)),
                         mode="constant", constant_values=0)
    x = x_uint8.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return np.ascontiguousarray(x[..., None])          # NHWC, float32


def split_train_val(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pembagian 90:10 dari permutasi NumPy. Sama di ketiga lengan."""
    idx = np.random.default_rng(_spawn(seed, "split")).permutation(n)
    potong = int(round((1.0 - VAL_FRACTION) * n))
    return idx[:potong], idx[potong:]


def _spawn(seed: int, label: str, extra: int = 0) -> np.random.SeedSequence:
    """Turunkan aliran acak stabil dari (seed, label, extra)."""
    tag = int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)
    return np.random.SeedSequence([int(seed), tag, int(extra)])


# --------------------------------------------------------------------------
# API utama
# --------------------------------------------------------------------------
def load_splits(data_dir: str = DEFAULT_DATA_DIR, seed: int = 0,
                input_size: int = INPUT_SIZE) -> Dict[str, np.ndarray]:
    """Kembalikan x_train/y_train/x_val/y_val/x_test/y_test siap pakai (NHWC)."""
    raw = _resolve_mnist_raw_dir(data_dir)
    xtr = _load_idx_images(os.path.join(raw, "train-images-idx3-ubyte"))
    ytr = _load_idx_labels(os.path.join(raw, "train-labels-idx1-ubyte"))
    xte = _load_idx_images(os.path.join(raw, "t10k-images-idx3-ubyte"))
    yte = _load_idx_labels(os.path.join(raw, "t10k-labels-idx1-ubyte"))

    x = pad_then_normalize(xtr, input_size)
    y = ytr.astype(np.int64)
    i_tr, i_val = split_train_val(len(x), seed)
    return {
        "x_train": np.ascontiguousarray(x[i_tr]), "y_train": np.ascontiguousarray(y[i_tr]),
        "x_val": np.ascontiguousarray(x[i_val]), "y_val": np.ascontiguousarray(y[i_val]),
        "x_test": pad_then_normalize(xte, input_size),
        "y_test": yte.astype(np.int64),
    }


def epoch_order(n: int, seed: int, epoch: int) -> np.ndarray:
    """Permutasi indeks untuk satu epoch. Deterministik atas (n, seed, epoch)."""
    return np.random.default_rng(_spawn(seed, "epoch", epoch)).permutation(n)


def batch_bounds(n: int, batch_size: int, drop_last: bool = False) -> List[Tuple[int, int]]:
    """Batas irisan batch. Batch terakhir yang tidak penuh tetap dipakai."""
    keluar = [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]
    if drop_last and keluar and keluar[-1][1] - keluar[-1][0] < batch_size:
        keluar.pop()
    return keluar


def checksum(a: np.ndarray) -> str:
    """Sidik jari isi larik, tidak bergantung framework."""
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------
def _selftest(data_dir: str) -> int:
    print(f"numpy {np.__version__}")
    d = load_splits(data_dir, seed=0)
    for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test"):
        print(f"  {k:<8} {str(d[k].shape):<22} {str(d[k].dtype):<8} {checksum(d[k])}")

    x = d["x_train"]
    assert x.shape[1:] == (INPUT_SIZE, INPUT_SIZE, 1), x.shape
    assert len(d["x_train"]) == 54000 and len(d["x_val"]) == 6000
    # Bingkai hasil padding harus tepat -1 (latar), bukan 0 (abu-abu).
    tepi = float(np.max(np.abs(x[:, 0, :, 0] + 1.0)))
    assert tepi == 0.0, f"bingkai padding bukan -1 (maks simpangan {tepi})"
    print(f"  bingkai padding = -1  : ya (maks simpangan {tepi:g})")
    print(f"  rentang nilai         : [{x.min():.1f}, {x.max():.1f}]")

    p1 = epoch_order(54000, 7, 3)
    p2 = epoch_order(54000, 7, 3)
    assert np.array_equal(p1, p2), "epoch_order tidak stabil"
    assert not np.array_equal(p1, epoch_order(54000, 7, 4))
    assert np.array_equal(np.sort(p1), np.arange(54000))
    print(f"  epoch_order(54000,7,3): {checksum(p1)}  (stabil, permutasi sah)")

    b = batch_bounds(54000, 128)
    assert b[0] == (0, 128) and b[-1] == (53888, 54000) and len(b) == 422
    print(f"  batch 128             : {len(b)} batch, terakhir "
          f"{b[-1][1] - b[-1][0]} contoh")
    print("SELFTEST OK")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    a = ap.parse_args()
    raise SystemExit(_selftest(a.data_dir) if a.selftest else 0)
