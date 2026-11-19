"""common/corrupt.py — sembilan citra uji terdegradasi, dibangkitkan sekali.

Kekurangan nomor 9: sebelumnya Gaussian noise dan Salt & Pepper dibangkitkan
oleh RNG masing-masing framework, sehingga realisasi gangguannya berbeda dan
selisih robustness bercampur dengan selisih realisasi derau. Di sini seluruh
gangguan dibangkitkan NumPy satu kali, disimpan sebagai .npy, lalu dibaca
ketiga lengan.

    python -m common.corrupt --build
    python -m common.corrupt --checksums     # dipakai Langkah 5

Catatan Gaussian blur: konvolusi memakai padding konstan -1, yaitu warna latar
MNIST pada skala [-1, 1]. Padding nol (bawaan conv2d kedua framework) akan
menerbitkan cincin terang di tepi citra — kekeliruan yang sejenis dengan
kekurangan nomor 10.
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np

from common.data import DEFAULT_DATA_DIR, checksum, load_splits

CORRUPT_DIR = os.environ.get("SKRIPSI_CORRUPT_DIR", "cache/corrupt")

GANGGUAN: Tuple[Tuple[str, float], ...] = (
    ("gaussian_noise", 0.1), ("gaussian_noise", 0.2), ("gaussian_noise", 0.3),
    ("gaussian_blur", 0.5), ("gaussian_blur", 1.0), ("gaussian_blur", 1.5),
    ("salt_pepper", 0.05), ("salt_pepper", 0.10), ("salt_pepper", 0.20),
)
JENIS = ("gaussian_noise", "gaussian_blur", "salt_pepper")


def nama_kondisi(jenis: str, level: float) -> str:
    return f"{jenis}_{level:g}"


def _seed_gangguan(jenis: str, level: float) -> np.random.SeedSequence:
    import hashlib
    tag = int(hashlib.sha256(nama_kondisi(jenis, level).encode()).hexdigest()[:8], 16)
    return np.random.SeedSequence([20250821, tag])


def gaussian_kernel2d(sigma: float) -> np.ndarray:
    radius = int(round(3 * sigma))
    k = np.arange(2 * radius + 1, dtype=np.float64) - radius
    k1 = np.exp(-(k ** 2) / (2.0 * sigma ** 2))
    k1 /= k1.sum()
    k2 = np.outer(k1, k1)
    return (k2 / k2.sum()).astype(np.float32)


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Konvolusi separabel dengan padding konstan -1 (latar MNIST)."""
    ker = gaussian_kernel2d(sigma)
    k1 = ker[ker.shape[0] // 2, :] / ker[ker.shape[0] // 2, :].sum()
    r = len(k1) // 2
    y = x[..., 0].astype(np.float32)
    p = np.pad(y, ((0, 0), (0, 0), (r, r)), mode="constant", constant_values=-1.0)
    y = np.einsum("nhwk,k->nhw", np.lib.stride_tricks.sliding_window_view(p, len(k1), axis=2),
                  k1.astype(np.float32))
    p = np.pad(y, ((0, 0), (r, r), (0, 0)), mode="constant", constant_values=-1.0)
    y = np.einsum("nkhw,k->nhw",
                  np.moveaxis(np.lib.stride_tricks.sliding_window_view(p, len(k1), axis=1), 3, 1),
                  k1.astype(np.float32))
    return y[..., None].astype(np.float32)


def apply_corruption(x: np.ndarray, jenis: str, level: float) -> np.ndarray:
    """Terapkan satu gangguan pada citra ternormalisasi [-1, 1] (NHWC)."""
    g = np.random.default_rng(_seed_gangguan(jenis, level))
    if jenis == "gaussian_noise":
        y = x + g.normal(0.0, level, x.shape).astype(np.float32)
    elif jenis == "gaussian_blur":
        y = _blur(x, level)
    elif jenis == "salt_pepper":
        r = g.random(x.shape, dtype=np.float32)
        y = x.copy()
        y[r < level / 2] = 1.0
        y[r > 1 - level / 2] = -1.0
    else:
        raise ValueError(f"Jenis gangguan tidak dikenal: {jenis}")
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def path_for(jenis: str, level: float, corrupt_dir: str = CORRUPT_DIR) -> str:
    return os.path.join(corrupt_dir, f"{nama_kondisi(jenis, level)}.npy")


def build(data_dir: str = DEFAULT_DATA_DIR, corrupt_dir: str = CORRUPT_DIR,
          seed: int = 0, force: bool = False) -> Dict[str, str]:
    """Bangkitkan sembilan berkas .npy plus manifest berisi checksum."""
    os.makedirs(corrupt_dir, exist_ok=True)
    d = load_splits(data_dir, seed=seed)
    x = d["x_test"]
    manifest: Dict[str, str] = {"clean": checksum(x)}
    for jenis, level in GANGGUAN:
        p = path_for(jenis, level, corrupt_dir)
        if force or not os.path.exists(p):
            np.save(p, apply_corruption(x, jenis, level))
        manifest[nama_kondisi(jenis, level)] = checksum(np.load(p, mmap_mode="r"))
    with open(os.path.join(corrupt_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load(jenis: str, level: float, corrupt_dir: str = CORRUPT_DIR) -> np.ndarray:
    p = path_for(jenis, level, corrupt_dir)
    if not os.path.exists(p):
        raise SystemExit(f"GALAT: berkas gangguan tidak ada: {p}. "
                         "Jalankan `python -m common.corrupt --build` lebih dahulu.")
    return np.load(p, mmap_mode="r")


def checksums(corrupt_dir: str = CORRUPT_DIR, data_dir: str = DEFAULT_DATA_DIR,
              seed: int = 0) -> Dict[str, str]:
    """Checksum yang dicetak ketiga lengan pada Langkah 5."""
    keluar = {"clean": checksum(load_splits(data_dir, seed=seed)["x_test"])}
    for jenis, level in GANGGUAN:
        keluar[nama_kondisi(jenis, level)] = checksum(load(jenis, level, corrupt_dir))
    return keluar


def daftar_kondisi() -> List[Tuple[str, float]]:
    return list(GANGGUAN)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--checksums", action="store_true")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--corrupt-dir", default=CORRUPT_DIR)
    a = ap.parse_args()
    if a.build:
        m = build(a.data_dir, a.corrupt_dir, force=a.force)
    else:
        m = checksums(a.corrupt_dir, a.data_dir)
    for k, v in m.items():
        print(f"  {k:<22} {v}")
