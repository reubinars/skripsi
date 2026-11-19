"""common/metrics.py — seluruh metrik diturunkan dari confusion matrix.

HANYA numpy + stdlib; tanpa scikit-learn dan tanpa rutin evaluasi bawaan
framework. Dengan begitu ketiga lengan menghitung angka dengan cara yang
persis sama (kekurangan nomor 14: PyTorch sebelumnya merata-ratakan akurasi
per batch tanpa bobot, sehingga batch terakhir yang tidak penuh berbobot
berlebih).
"""

from typing import Any, Dict, Optional, Sequence

import numpy as np

N_CLASSES = 10


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     n: int = N_CLASSES) -> np.ndarray:
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    y_pred = np.asarray(y_pred).astype(np.int64).ravel()
    assert y_true.shape == y_pred.shape
    cm = np.bincount(y_true * n + y_pred, minlength=n * n).reshape(n, n)
    return cm.astype(np.int64)          # baris = kelas sebenarnya


def metrics_from_cm(cm: np.ndarray) -> Dict[str, Any]:
    cm = np.asarray(cm, dtype=np.float64)
    total = cm.sum()
    tp = np.diag(cm)
    dukungan = cm.sum(axis=1)
    diprediksi = cm.sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        presisi = np.where(diprediksi > 0, tp / np.maximum(diprediksi, 1e-12), 0.0)
        recall = np.where(dukungan > 0, tp / np.maximum(dukungan, 1e-12), 0.0)
        f1 = np.where(presisi + recall > 0,
                      2 * presisi * recall / np.maximum(presisi + recall, 1e-12), 0.0)
        akurasi_kelas = recall

    return {
        "accuracy": float(tp.sum() / total) if total else float("nan"),
        "macro_precision": float(presisi.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_accuracy": [float(v) for v in akurasi_kelas],
        "per_class_precision": [float(v) for v in presisi],
        "per_class_recall": [float(v) for v in recall],
        "per_class_f1": [float(v) for v in f1],
        "support": [int(v) for v in dukungan],
        "n": int(total),
    }


def cross_entropy_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    """Rata-rata terbobot contoh (bukan rata-rata per batch)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y).astype(np.int64).ravel()
    pilih = np.clip(p[np.arange(len(y)), y], 1e-12, None)
    return float(-np.log(pilih).mean())


def cross_entropy_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1))
    y = np.asarray(y).astype(np.int64).ravel()
    return float((lse - z[np.arange(len(y)), y]).mean())


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                         loss: Optional[float] = None) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred)
    hasil = metrics_from_cm(cm)
    hasil["confusion_matrix"] = cm.tolist()
    if loss is not None:
        hasil["loss"] = float(loss)
    return hasil


# --------------------------------------------------------------------------
# Ketidakpastian (kekurangan 21, 23, 24)
# --------------------------------------------------------------------------
def bootstrap_ci(nilai: Sequence[float], n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 12345, stat=np.mean):
    """Selang kepercayaan bootstrap persentil untuk statistik atas pengulangan."""
    v = np.asarray([x for x in nilai if np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return (float("nan"), float("nan"))
    if v.size == 1:
        return (float(v[0]), float(v[0]))
    g = np.random.default_rng(seed)
    contoh = v[g.integers(0, v.size, size=(n_boot, v.size))]
    s = stat(contoh, axis=1)
    return (float(np.percentile(s, 100 * alpha / 2)),
            float(np.percentile(s, 100 * (1 - alpha / 2))))


def bootstrap_ci_diff(a: Sequence[float], b: Sequence[float], paired: bool = True,
                      n_boot: int = 10000, alpha: float = 0.05, seed: int = 12345):
    """CI bootstrap untuk selisih rata-rata a - b.

    Kalau berpasangan (seed yang sama pada kedua sel), yang di-resample adalah
    pasangannya, bukan kedua sampel secara terpisah.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    g = np.random.default_rng(seed)
    if paired:
        m = min(len(a), len(b))
        d = a[:m] - b[:m]
        if m == 0:
            return (float("nan"), float("nan"))
        if m == 1:
            return (float(d[0]), float(d[0]))
        idx = g.integers(0, m, size=(n_boot, m))
        s = d[idx].mean(axis=1)
    else:
        if len(a) == 0 or len(b) == 0:
            return (float("nan"), float("nan"))
        sa = a[g.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
        sb = b[g.integers(0, len(b), size=(n_boot, len(b)))].mean(axis=1)
        s = sa - sb
    return (float(np.percentile(s, 100 * alpha / 2)),
            float(np.percentile(s, 100 * (1 - alpha / 2))))


def ringkas(nilai: Sequence[float], n_boot: int = 10000, seed: int = 12345) -> Dict[str, float]:
    """Rata-rata, simpangan baku (ddof=1), galat baku, CI bootstrap, CV."""
    v = np.asarray([x for x in nilai if np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        kosong = float("nan")
        return {"n": 0, "mean": kosong, "std": kosong, "median": kosong,
                "sem": kosong, "ci_low": kosong, "ci_high": kosong,
                "cv": kosong, "min": kosong, "max": kosong}
    std = float(v.std(ddof=1)) if v.size > 1 else 0.0
    lo, hi = bootstrap_ci(v, n_boot=n_boot, seed=seed)
    rata = float(v.mean())
    return {
        "n": int(v.size), "mean": rata, "std": std, "median": float(np.median(v)),
        "sem": float(std / np.sqrt(v.size)) if v.size > 1 else 0.0,
        "ci_low": lo, "ci_high": hi,
        "cv": float(std / abs(rata)) if rata != 0 else float("nan"),
        "min": float(v.min()), "max": float(v.max()),
    }


def sem_selisih(a: Sequence[float], b: Sequence[float], paired: bool = True) -> float:
    """Galat baku selisih rata-rata (kekurangan 23).

    Ambang "selisih < simpangan baku" memakai sigma run individual, padahal
    yang relevan untuk membandingkan dua RATA-RATA adalah galat baku selisih.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if paired:
        m = min(len(a), len(b))
        if m < 2:
            return float("nan")
        d = a[:m] - b[:m]
        return float(d.std(ddof=1) / np.sqrt(m))
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def cv_akurasi_dan_error(akurasi: Sequence[float]) -> Dict[str, float]:
    """Kekurangan 24: CV atas akurasi menyesatkan di dekat plafon.

    Dilaporkan bertiga: CV akurasi, CV error rate, dan simpangan baku dalam
    poin persen.
    """
    a = np.asarray([x for x in akurasi if np.isfinite(x)], dtype=np.float64)
    if a.size < 2:
        n = float("nan")
        return {"cv_accuracy": n, "cv_error": n, "std_pp": n,
                "mean_accuracy": float(a[0]) if a.size else n,
                "mean_error": float(1 - a[0]) if a.size else n}
    e = 1.0 - a
    return {
        "mean_accuracy": float(a.mean()), "mean_error": float(e.mean()),
        "cv_accuracy": float(a.std(ddof=1) / a.mean()) if a.mean() else float("nan"),
        "cv_error": float(e.std(ddof=1) / e.mean()) if e.mean() else float("nan"),
        "std_pp": float(a.std(ddof=1) * 100.0),
    }


if __name__ == "__main__":
    g = np.random.default_rng(0)
    y = g.integers(0, 10, 5000)
    p = np.where(g.random(5000) < 0.9, y, g.integers(0, 10, 5000))
    m = evaluate_predictions(y, p)
    print(f"akurasi {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  n={m['n']}")
    assert abs(m["accuracy"] - (y == p).mean()) < 1e-12
    r = ringkas([0.991, 0.992, 0.990, 0.993])
    print({k: round(v, 6) for k, v in r.items()})
    print(cv_akurasi_dan_error([0.991, 0.992, 0.990, 0.993]))
    print("sem selisih:", sem_selisih([1.0, 1.1, 0.9], [0.8, 0.85, 0.75]))
    print("OK")
