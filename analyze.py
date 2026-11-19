"""analyze.py — seluruh tabel dan gambar BAB IV. numpy + matplotlib saja.

    python analyze.py                       # baca results_v2/, tulis analysis_v2/
    python analyze.py --hasil results_v2 --keluar analysis_v2

Tidak mengimpor torch maupun tensorflow, jadi dapat dijalankan di environment
mana pun yang punya matplotlib. Berkas yang dihasilkan didaftar di Bagian 5
dokumen kerja; yang datanya belum ada dilewati dengan pesan, bukan dengan galat.
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.arch import CUSTOM_VARIANTS, describe
from common.metrics import (bootstrap_ci, bootstrap_ci_diff, cv_akurasi_dan_error,
                            ringkas, sem_selisih)

LENGAN_URUT = ["pt_loop", "tf_tape", "tf_fit"]
LENGAN_LABEL = {"pt_loop": "PyTorch (loop)", "tf_tape": "TF (GradientTape)",
                "tf_fit": "TF (model.fit)"}
ARCH_URUT = ["lenet5", "custom", "resnet8"]
ARCH_LABEL = {"lenet5": "LeNet-5", "custom": "CNN Custom", "resnet8": "ResNet-8"}
JENIS_LABEL = {"gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur",
               "salt_pepper": "Salt & pepper"}
DPI = 300
N_BOOT = 10000

# t kritis dua sisi alpha 0,05; nilainya sama persis dengan tabel di run.py
# supaya aturan keputusan pemilihan varian tidak bergantung modul mana yang
# menghitungnya.
T_KRITIS_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
               7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
               13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
               19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
               25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}

plt.rcParams.update({
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.facecolor": "white", "font.size": 10, "axes.grid": True,
    "grid.alpha": 0.3, "savefig.bbox": "tight", "savefig.dpi": DPI,
})


# ==========================================================================
# Pemuatan
# ==========================================================================
def muat(hasil_dir: str) -> List[Dict[str, Any]]:
    keluar = []
    if not os.path.isdir(hasil_dir):
        return keluar
    for nama in sorted(os.listdir(hasil_dir)):
        if not nama.endswith(".json") or nama.startswith("_"):
            continue
        with open(os.path.join(hasil_dir, nama)) as f:
            r = json.load(f)
        r["_berkas"] = nama
        keluar.append(r)
    return keluar


def sel(r: Dict[str, Any]) -> Tuple:
    return (r["lengan"], r["arch"], r["variant"], r["batch_size"], r["bn"], r["tahap"])


def epoch_target(riwayat: List[Dict[str, Any]], target: float) -> Optional[int]:
    for e in riwayat:
        if e["val_accuracy"] >= target:
            return e["epoch"]
    return None


def metrik_run(r: Dict[str, Any]) -> Dict[str, float]:
    """Seluruh metrik satu run dalam bentuk datar."""
    f, w, m, l = r["final"], r["waktu"], r["memori"], r["latensi"]
    d = {
        "test_accuracy": f["test"]["accuracy"],
        "test_macro_precision": f["test"]["macro_precision"],
        "test_macro_recall": f["test"]["macro_recall"],
        "test_macro_f1": f["test"]["macro_f1"],
        "test_loss": f["test"]["loss"],
        "val_accuracy": f["val"]["accuracy"],
        "val_macro_f1": f["val"]["macro_f1"],
        "val_loss": f["val"]["loss"],
        "train_total_s": w["train_total_s"],
        "train_median_epoch_s": w.get("train_median_epoch_s", float("nan")),
        "train_mean_epoch_s": w.get("train_mean_epoch_s", float("nan")),
        "val_total_s": w["val_total_s"],
        "total_s": w["total_s"],
        "throughput_img_per_s": l["throughput_img_per_s"],
        "latency_ms_per_image": l["latency_ms_per_image"],
        "latency_p50_ms": l["latency_p50_ms"],
        "latency_p95_ms": l["latency_p95_ms"],
        "peak_mb": m["peak_mb"],
        "current_mb": m["current_mb"],
        "alloc_peak_mb": m.get("alloc_peak_mb", float("nan")),
        "frag_inuse": m.get("frag_inuse", float("nan")),
        "frag_pool_pytorch": m.get("frag_pool_pytorch", float("nan")),
        "train_loss_akhir": r["epoch_history"][-1]["train_loss"],
    }
    # Koreksi 2026-11-17 (temuan review #1): peak_mb TIDAK sebanding antar
    # framework — sisi PyTorch berisi memori terpesan (reserved), sisi
    # TensorFlow berisi memori yang benar-benar terpakai (in-use). Besaran yang
    # sebanding adalah alloc_peak_mb: PyTorch max_memory_allocated, TensorFlow
    # get_memory_info peak (yang memang sudah in-use). peak_mb tetap disimpan
    # hanya untuk dibaca per lengan.
    d["mem_allocator_mb"] = d["alloc_peak_mb"]
    # Jejak memori tingkat perangkat dari nvidia-smi: puncak memory.used selama
    # epoch dikurangi cuplikan "mulai". Cuplikan "mulai" diambil sebelum
    # konteks CUDA dibuat di ketiga lengan, jadi angka ini mencakup konteks
    # CUDA, pustaka (cuDNN/cuBLAS), kernel yang dimuat, dan kolam allocator —
    # jejak proses secara utuh, bukan memori model saja.
    cu = r.get("termal", {}).get("cuplikan") or []
    awal = [c["memory_used"] for c in cu if c.get("tahap") == "mulai"
            and c.get("memory_used") is not None]
    ep = [c["memory_used"] for c in cu if str(c.get("tahap", "")).startswith("epoch")
          and c.get("memory_used") is not None]
    d["mem_perangkat_mb"] = float(max(ep) - awal[0]) if awal and ep else float("nan")

    # Diagnostik penurunan sesaat akurasi validasi (> 1 pp antar-epoch).
    # Koreksi 2026-11-17 (temuan review #7): kode ini hanya MENDETEKSI
    # penurunan; ia tidak menguji penyebabnya. Statistik berjalan BatchNorm
    # adalah hipotesis, bukan temuan. Pemulihan diukur eksplisit: penurunan
    # dihitung "pulih" bila akurasi epoch berikutnya kembali >= akurasi
    # sebelum penurunan.
    va = [e["val_accuracy"] for e in r["epoch_history"]]
    turun = [va[i - 1] - va[i] for i in range(1, len(va))]
    d["val_acc_median5"] = float(np.median(va[-5:]))
    d["n_kolaps_1pp"] = float(sum(1 for t in turun if t > 0.01))
    idx_turun = [i for i in range(1, len(va)) if va[i - 1] - va[i] > 0.01]
    ada_lanjut = [i for i in idx_turun if i + 1 < len(va)]
    d["n_kolaps_ada_lanjutan"] = float(len(ada_lanjut))
    d["n_kolaps_tak_pulih"] = float(sum(1 for i in ada_lanjut if va[i + 1] < va[i - 1]))
    d["kolaps_maks_pp"] = float(max(turun) * 100) if turun else float("nan")
    d["kolaps_di_epoch_akhir"] = float(1.0 if turun and turun[-1] > 0.01 else 0.0)
    d["selisih_akhir_vs_median5"] = float(va[-1] - np.median(va[-5:]))

    # Biaya per LANGKAH, bukan per epoch. Ini yang membuat teori kernel launch
    # overhead dapat diuji: kalau selisih antar-lengan berupa ongkos tetap per
    # pemanggilan kernel, waktu per langkah akan hampir sama pada batch 32 dan
    # batch 128, sedangkan waktu per citra akan berbeda empat kali lipat.
    # Jumlah data latih diturunkan dari ukuran data validasi (pembagian 90:10).
    n_train = int(round(f["val"]["n"] * 9))
    langkah = -(-n_train // r["batch_size"])          # pembulatan ke atas
    d["langkah_per_epoch"] = float(langkah)
    d["waktu_per_langkah_ms"] = d["train_median_epoch_s"] * 1000.0 / langkah
    d["waktu_per_citra_us"] = d["train_median_epoch_s"] * 1e6 / n_train

    e98 = epoch_target(r["epoch_history"], 0.98)
    e99 = epoch_target(r["epoch_history"], 0.99)
    # Koreksi 2026-11-17 (temuan review #12): run yang tidak pernah mencapai
    # ambang menjadi NaN dan terbuang diam-diam dari rata-rata. Karena itu
    # status capai (1/0) dicatat terpisah; epoch_ke_* hanyalah statistik
    # BERSYARAT atas run yang mencapai ambang dalam 15 epoch.
    d["capai_98"] = 1.0 if e98 else 0.0
    d["capai_99"] = 1.0 if e99 else 0.0
    d["epoch_ke_98"] = float(e98) if e98 else float("nan")
    d["epoch_ke_99"] = float(e99) if e99 else float("nan")
    for nama, v in r.get("robustness", {}).get("per_kondisi", {}).items():
        d[f"rob_{nama}_accuracy"] = v["accuracy"]
        d[f"rob_{nama}_drop"] = v["drop_absolut"]
        d[f"rob_{nama}_retensi"] = v["retensi_relatif"]
    return d


class Basis:
    """Kumpulan run yang sudah dikelompokkan per sel."""

    def __init__(self, runs: List[Dict[str, Any]]) -> None:
        self.runs = [r for r in runs if r.get("tag") != "det"]   # hanya 'det' dipisah
        self.det = [r for r in runs if r.get("tag") == "det"]
        self.semua = runs
        self.per_sel: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
        for r in self.runs:
            self.per_sel[sel(r)].append(r)
        self.metrik: Dict[Tuple, Dict[str, Dict[int, float]]] = {}
        for k, rs_ in self.per_sel.items():
            per_metrik: Dict[str, Dict[int, float]] = defaultdict(dict)
            for r in rs_:
                for nama, v in metrik_run(r).items():
                    per_metrik[nama][r["seed"]] = v
            self.metrik[k] = per_metrik

    def nilai(self, k: Tuple, metrik: str) -> List[float]:
        d = self.metrik.get(k, {}).get(metrik, {})
        return [d[s] for s in sorted(d)]

    def berpasangan(self, ka: Tuple, kb: Tuple, metrik: str) -> Tuple[List[float], List[float]]:
        a = self.metrik.get(ka, {}).get(metrik, {})
        b = self.metrik.get(kb, {}).get(metrik, {})
        seeds = sorted(set(a) & set(b))
        return [a[s] for s in seeds], [b[s] for s in seeds]

    def sel_tahap(self, tahap: str) -> List[Tuple]:
        return [k for k in self.per_sel if k[5] == tahap]


def tulis_csv(path: str, kolom: Sequence[str], baris: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kolom), extrasaction="ignore")
        w.writeheader()
        for b in baris:
            w.writerow({k: _fmt(b.get(k)) for k in kolom})
    print(f"  tulis {path}  ({len(baris)} baris)")


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        if not np.isfinite(v):
            return ""
        return f"{v:.10g}"
    return v


# ==========================================================================
# Tabel
# ==========================================================================
def _kepala(k: Tuple) -> Dict[str, Any]:
    return {"lengan": k[0], "arsitektur": k[1], "variant": k[2], "batch": k[3],
            "kondisi_bn": k[4], "tahap": k[5]}


def _stat(b: "Basis", k: Tuple, metrik: str, prefix: str) -> Dict[str, Any]:
    r = ringkas(b.nilai(k, metrik), n_boot=N_BOOT)
    return {f"{prefix}_mean": r["mean"], f"{prefix}_median": r["median"],
            f"{prefix}_std": r["std"],
            f"{prefix}_sem": r["sem"], f"{prefix}_ci_low": r["ci_low"],
            f"{prefix}_ci_high": r["ci_high"], f"{prefix}_cv": r["cv"]}


def urutan_sel(b: "Basis", tahapan: Sequence[str]) -> List[Tuple]:
    keluar = [k for k in b.per_sel if k[5] in tahapan]
    return sorted(keluar, key=lambda k: (k[5], ARCH_URUT.index(k[1]) if k[1] in ARCH_URUT else 9,
                                         k[2], k[3], k[4],
                                         LENGAN_URUT.index(k[0]) if k[0] in LENGAN_URUT else 9))


def tabel_klasifikasi(b: "Basis", out: str) -> None:
    baris = []
    for k in urutan_sel(b, ("A", "B", "C")):
        akurasi = b.nilai(k, "test_accuracy")
        r = _kepala(k)
        r["n"] = len(akurasi)
        for metrik, pre in (("test_accuracy", "accuracy"),
                            ("test_macro_precision", "macro_precision"),
                            ("test_macro_recall", "macro_recall"),
                            ("test_macro_f1", "macro_f1"),
                            ("val_accuracy", "val_accuracy"),
                            ("test_loss", "test_loss")):
            r.update(_stat(b, k, metrik, pre))
        r.update(cv_akurasi_dan_error(akurasi))
        baris.append(r)
    kolom = (["lengan", "arsitektur", "variant", "batch", "kondisi_bn", "tahap", "n"]
             + [f"{p}_{s}" for p in ("accuracy", "macro_precision", "macro_recall",
                                     "macro_f1", "val_accuracy", "test_loss")
                for s in ("mean", "median", "std", "sem", "ci_low", "ci_high", "cv")]
             + ["cv_accuracy", "cv_error", "std_pp", "mean_error"])
    tulis_csv(os.path.join(out, "t_klasifikasi.csv"), kolom, baris)


def tabel_konsistensi(b: "Basis", out: str) -> None:
    """CV setiap metrik dan hasil uji determinisme per sel."""
    det_index: Dict[Tuple, Dict[str, Any]] = {}
    for r in b.det:
        det_index[(r["lengan"], r["arch"], r["variant"], r["batch_size"],
                   r["bn"], r["tahap"], r["seed"])] = r

    baris = []
    for k in urutan_sel(b, ("A", "B", "C")):
        r = _kepala(k)
        r["n"] = len(b.nilai(k, "test_accuracy"))
        for metrik in ("test_accuracy", "test_macro_f1", "test_loss",
                       "train_median_epoch_s", "train_total_s", "mem_allocator_mb",
                       "throughput_img_per_s", "latency_ms_per_image"):
            r[f"cv_{metrik}"] = ringkas(b.nilai(k, metrik), n_boot=1)["cv"]
        cv = cv_akurasi_dan_error(b.nilai(k, "test_accuracy"))
        r["cv_error_rate"] = cv["cv_error"]
        r["std_akurasi_pp"] = cv["std_pp"]

        # Determinisme: run bertag 'det' dibandingkan dengan run berseed sama.
        pasangan = [x for x in b.per_sel[k] if x["seed"] == 0]
        d = det_index.get(k + (0,))
        if pasangan and d is not None:
            a = pasangan[0]
            r["determinisme_d_akurasi"] = abs(
                a["final"]["test"]["accuracy"] - d["final"]["test"]["accuracy"])
            r["determinisme_d_loss_maks"] = max(
                abs(x["train_loss"] - y["train_loss"])
                for x, y in zip(a["epoch_history"], d["epoch_history"]))
            r["determinisme_d_val_loss_maks"] = max(
                abs(x["val_loss"] - y["val_loss"])
                for x, y in zip(a["epoch_history"], d["epoch_history"]))
            r["determinisme_toleransi"] = 1e-8
            r["determinisme_lulus"] = int(
                r["determinisme_d_akurasi"] <= 1e-8
                and r["determinisme_d_loss_maks"] <= 1e-8
                and r["determinisme_d_val_loss_maks"] <= 1e-8)
        baris.append(r)
    kolom = (["lengan", "arsitektur", "variant", "batch", "kondisi_bn", "tahap", "n"]
             + [f"cv_{m}" for m in ("test_accuracy", "test_macro_f1", "test_loss",
                                    "train_median_epoch_s", "train_total_s",
                                    "mem_allocator_mb", "throughput_img_per_s",
                                    "latency_ms_per_image")]
             + ["cv_error_rate", "std_akurasi_pp", "determinisme_d_akurasi",
                "determinisme_d_loss_maks", "determinisme_d_val_loss_maks",
                "determinisme_toleransi", "determinisme_lulus"])
    tulis_csv(os.path.join(out, "t_konsistensi.csv"), kolom, baris)


def kondisi_robustness(b: "Basis") -> List[Tuple[str, str, float]]:
    keluar = []
    for k, per in b.metrik.items():
        for nama in per:
            if nama.startswith("rob_") and nama.endswith("_accuracy"):
                kondisi = nama[4:-9]
                jenis, _, level = kondisi.rpartition("_")
                keluar.append((kondisi, jenis, float(level)))
    return sorted(set(keluar), key=lambda t: (t[1], t[2]))


def tabel_robustness(b: "Basis", out: str) -> None:
    baris = []
    kondisi = kondisi_robustness(b)
    for k in urutan_sel(b, ("A", "B", "C")):
        bersih = b.nilai(k, "test_accuracy")
        for nama, jenis, level in kondisi:
            acc = b.nilai(k, f"rob_{nama}_accuracy")
            if not acc:
                continue
            r = _kepala(k)
            r.update({"jenis": jenis, "severity": level, "kondisi": nama,
                      "n": len(acc), "clean_accuracy_mean": float(np.mean(bersih))})
            for metrik, pre in ((f"rob_{nama}_accuracy", "accuracy"),
                                (f"rob_{nama}_drop", "drop_absolut"),
                                (f"rob_{nama}_retensi", "retensi_relatif")):
                r.update(_stat(b, k, metrik, pre))
            baris.append(r)
    kolom = (["lengan", "arsitektur", "variant", "batch", "kondisi_bn", "tahap",
              "jenis", "severity", "kondisi", "n", "clean_accuracy_mean"]
             + [f"{p}_{s}" for p in ("accuracy", "drop_absolut", "retensi_relatif")
                for s in ("mean", "median", "std", "sem", "ci_low", "ci_high", "cv")])
    tulis_csv(os.path.join(out, "t_robustness.csv"), kolom, baris)


def tabel_komputasi(b: "Basis", out: str) -> None:
    metrik = [("train_total_s", "waktu_latih_total"),
              ("train_median_epoch_s", "waktu_latih_epoch_median"),
              ("train_mean_epoch_s", "waktu_latih_epoch_rata"),
              ("val_total_s", "waktu_validasi_total"),
              ("total_s", "waktu_proses_total"),
              ("throughput_img_per_s", "throughput"),
              # Rata-rata antrean 200 panggilan batch-1 dengan satu sinkronisasi
              # di akhir: biaya per citra teramortisasi, bukan latensi permintaan.
              ("latency_ms_per_image", "latensi_batch1_antre_ms"),
              # p50/p95: sinkronisasi per panggilan — inilah latensi per citra.
              ("latency_p50_ms", "latensi_p50_ms"),
              ("latency_p95_ms", "latensi_p95_ms"),
              # Sebanding antar-framework: PT allocated vs TF in-use.
              ("mem_allocator_mb", "memori_allocator_puncak_mb"),
              # Jejak proses dari nvidia-smi (termasuk konteks CUDA & pustaka).
              ("mem_perangkat_mb", "memori_perangkat_mb"),
              # TIDAK sebanding antar-framework (PT reserved, TF in-use).
              ("peak_mb", "memori_peak_asli_per_lengan_mb"),
              ("current_mb", "memori_akhir_mb"),
              ("waktu_per_langkah_ms", "waktu_per_langkah_ms"),
              ("waktu_per_citra_us", "waktu_per_citra_us"),
              ("langkah_per_epoch", "langkah_per_epoch"),
              ("epoch_ke_98", "epoch_capai_98_bersyarat"),
              ("epoch_ke_99", "epoch_capai_99_bersyarat")]
    # Kolom fragmentasi dihapus (temuan review #1): (peak-current)/peak adalah
    # selisih waktu memori hidup, bukan ukuran fragmentasi allocator.
    baris = []
    for k in urutan_sel(b, ("A", "B", "C")):
        r = _kepala(k)
        r["n"] = len(b.nilai(k, "train_total_s"))
        for m, pre in metrik:
            r.update(_stat(b, k, m, pre))
        r["n_capai_98"] = int(sum(b.nilai(k, "capai_98")))
        r["n_capai_99"] = int(sum(b.nilai(k, "capai_99")))
        baris.append(r)
    kolom = (["lengan", "arsitektur", "variant", "batch", "kondisi_bn", "tahap", "n",
              "n_capai_98", "n_capai_99"]
             + [f"{p}_{s}" for _, p in metrik
                for s in ("mean", "median", "std", "sem", "ci_low", "ci_high", "cv")])
    tulis_csv(os.path.join(out, "t_komputasi.csv"), kolom, baris)


def tabel_interaksi(b: "Basis", out: str) -> None:
    """Kontras berpasangan per seed: d(arsitektur A) - d(arsitektur B).

    Kekurangan 22: interaksi sebelumnya hanya dibaca dari garis bersilangan,
    yang bisa muncul dari derau. Di sini setiap kontras punya selang kepercayaan.
    """
    metrik = ["test_accuracy", "test_macro_f1", "train_median_epoch_s",
              "train_total_s", "mem_allocator_mb", "mem_perangkat_mb",
              "throughput_img_per_s", "latency_ms_per_image"]
    baris = []
    for tahap in ("A", "C"):
        sel_tahap = [k for k in b.per_sel if k[5] == tahap]
        if not sel_tahap:
            continue
        batches = sorted({k[3] for k in sel_tahap})
        for batch in batches:
            for i, la in enumerate(LENGAN_URUT):
                for lb in LENGAN_URUT[i + 1:]:
                    for ai, arch_a in enumerate(ARCH_URUT):
                        for arch_b in ARCH_URUT[ai + 1:]:
                            ka = [k for k in sel_tahap if k[0] == la and k[1] == arch_a
                                  and k[3] == batch]
                            kb = [k for k in sel_tahap if k[0] == lb and k[1] == arch_a
                                  and k[3] == batch]
                            kc = [k for k in sel_tahap if k[0] == la and k[1] == arch_b
                                  and k[3] == batch]
                            kd = [k for k in sel_tahap if k[0] == lb and k[1] == arch_b
                                  and k[3] == batch]
                            if not (ka and kb and kc and kd):
                                continue
                            for m in metrik:
                                d1 = b.metrik[ka[0]].get(m, {})
                                d2 = b.metrik[kb[0]].get(m, {})
                                d3 = b.metrik[kc[0]].get(m, {})
                                d4 = b.metrik[kd[0]].get(m, {})
                                seeds = sorted(set(d1) & set(d2) & set(d3) & set(d4))
                                if len(seeds) < 2:
                                    continue
                                da = np.array([d1[s] - d2[s] for s in seeds])
                                db = np.array([d3[s] - d4[s] for s in seeds])
                                kontras = da - db
                                lo, hi = bootstrap_ci(kontras, n_boot=N_BOOT)
                                baris.append({
                                    "tahap": tahap, "batch": batch, "metrik": m,
                                    "lengan_a": la, "lengan_b": lb,
                                    "arsitektur_a": arch_a, "arsitektur_b": arch_b,
                                    "n_seed": len(seeds),
                                    "delta_arsitektur_a": float(da.mean()),
                                    "delta_arsitektur_b": float(db.mean()),
                                    "kontras": float(kontras.mean()),
                                    "sem_kontras": float(kontras.std(ddof=1) /
                                                         np.sqrt(len(seeds))),
                                    "ci_low": lo, "ci_high": hi,
                                    "ci_mengecualikan_nol": int(lo > 0 or hi < 0),
                                })
    kolom = ["tahap", "batch", "metrik", "lengan_a", "lengan_b", "arsitektur_a",
             "arsitektur_b", "n_seed", "delta_arsitektur_a", "delta_arsitektur_b",
             "kontras", "sem_kontras", "ci_low", "ci_high", "ci_mengecualikan_nol"]
    tulis_csv(os.path.join(out, "t_interaksi.csv"), kolom, baris)


def tabel_pendahuluan(b: "Basis", out: str) -> Dict[str, Any]:
    """Tahap 0: delapan varian CNN Custom, dipilih dengan akurasi VALIDASI."""
    sel0 = [k for k in b.per_sel if k[5] == "0"]
    baris = []
    if not sel0:
        tulis_csv(os.path.join(out, "t_pendahuluan.csv"),
                  ["variant", "catatan"], [{"variant": "-", "catatan": "Tahap 0 belum dijalankan"}])
        return {"terpilih": "V0", "tersedia": False}

    per_varian: Dict[str, Dict[str, float]] = defaultdict(dict)
    for k in sel0:
        for r in b.per_sel[k]:
            per_varian[r["variant"]][f"{r['lengan']}|{r['seed']}"] = \
                r["final"]["val"]["accuracy"]
    dasar = per_varian.get("V0", {})

    def _ci_t(d: np.ndarray) -> Tuple[float, float, float, float]:
        """Rata-rata, galat baku, dan CI95 uji-t (rumus tertutup)."""
        if len(d) < 2:
            return float("nan"), float("nan"), float("nan"), float("nan")
        m = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        tk = T_KRITIS_95.get(len(d) - 1, 1.96)
        return m, se, m - tk * se, m + tk * se

    for v in sorted(per_varian):
        nilai = per_varian[v]
        kunci = sorted(set(nilai) & set(dasar))
        r = ringkas(list(nilai.values()), n_boot=N_BOOT)
        # Koreksi 2026-11-17 (temuan review #5): kedua lengan pada seed yang
        # sama berbagi bobot awal dan urutan data, jadi 5 seed x 2 lengan
        # BUKAN sepuluh pengamatan bebas. Unit analisisnya seed: selisih
        # varian-V0 dirata-ratakan antar-lengan di dalam tiap seed (n = 5).
        # Versi gabungan (n = 10) disimpan dengan akhiran _gabungan hanya
        # untuk menelusuri angka naskah versi lama.
        d_gab = np.array([nilai[k] - dasar[k] for k in kunci], dtype=float)
        per_seed: Dict[str, List[float]] = defaultdict(list)
        for k in kunci:
            per_seed[k.split("|")[1]].append(nilai[k] - dasar[k])
        d = np.array([np.mean(x) for _, x in sorted(per_seed.items())], dtype=float)
        selisih, sem, ci_low, ci_high = _ci_t(d)
        _, sem_g, lo_g, hi_g = _ci_t(d_gab)
        bl, bh = (bootstrap_ci(d, n_boot=N_BOOT) if len(d) > 1
                  else (float("nan"), float("nan")))
        V0 = v == "V0"
        nan = float("nan")
        baris.append({
            "variant": v, "n": r["n"], "n_seed": len(d),
            "akurasi_val_mean": r["mean"], "akurasi_val_std": r["std"],
            "akurasi_val_ci_low": r["ci_low"], "akurasi_val_ci_high": r["ci_high"],
            "selisih_vs_V0": 0.0 if V0 else selisih,
            "sem_selisih": nan if V0 else sem,
            "ci95_t_low": nan if V0 else ci_low,
            "ci95_t_high": nan if V0 else ci_high,
            "ci95_bootstrap_low": nan if V0 else bl,
            "ci95_bootstrap_high": nan if V0 else bh,
            "t_hitung": (selisih / sem) if not V0 and sem else nan,
            "mengecualikan_nol": int(not V0 and np.isfinite(ci_low)
                                     and (ci_low > 0 or ci_high < 0)),
            "melampaui_ci95": int(not V0 and np.isfinite(ci_low) and ci_low > 0),
            "melampaui_galat_baku": int(not V0 and np.isfinite(sem) and selisih > sem),
            "sem_selisih_gabungan": nan if V0 else sem_g,
            "ci95_t_low_gabungan": nan if V0 else lo_g,
            "ci95_t_high_gabungan": nan if V0 else hi_g,
            "melampaui_galat_baku_gabungan": int(not V0 and np.isfinite(sem_g)
                                                 and selisih > sem_g),
            "parameter": describe("custom", v)["trainable_params"],
            "filters": str(CUSTOM_VARIANTS[v]["filters"]),
            "dropout": CUSTOM_VARIANTS[v]["dropout"],
            "dense": CUSTOM_VARIANTS[v]["dense"],
            "pool2": int(CUSTOM_VARIANTS[v]["pool2"]),
            "conv3": int(CUSTOM_VARIANTS[v]["conv3"]),
        })
    kandidat = [r["variant"] for r in baris if r["melampaui_ci95"]]
    terpilih = (max(kandidat, key=lambda v: [r for r in baris if r["variant"] == v][0]
                    ["selisih_vs_V0"]) if kandidat else "V0")
    for r in baris:
        r["terpilih"] = int(r["variant"] == terpilih)
    kolom = ["variant", "n", "n_seed", "akurasi_val_mean", "akurasi_val_std",
             "akurasi_val_ci_low", "akurasi_val_ci_high", "selisih_vs_V0",
             "sem_selisih", "t_hitung", "ci95_t_low", "ci95_t_high",
             "ci95_bootstrap_low", "ci95_bootstrap_high", "mengecualikan_nol",
             "melampaui_ci95", "melampaui_galat_baku", "terpilih",
             "sem_selisih_gabungan", "ci95_t_low_gabungan", "ci95_t_high_gabungan",
             "melampaui_galat_baku_gabungan", "parameter",
             "filters", "dropout", "dense", "pool2", "conv3"]
    tulis_csv(os.path.join(out, "t_pendahuluan.csv"), kolom, baris)
    return {"terpilih": terpilih, "tersedia": True, "kandidat": kandidat,
            "baris": baris}


def tabel_topologi(out: str) -> None:
    baris = []
    for arch in ARCH_URUT:
        varian = CUSTOM_VARIANTS if arch == "custom" else {"base": None}
        for v in varian:
            d = describe(arch, v if arch == "custom" else "base")
            baris.append({
                "arsitektur": arch, "label": ARCH_LABEL[arch],
                "variant": d["variant"],
                "parameter_terlatih": d["trainable_params"],
                "lapisan_berbobot": d["weighted_layers"],
                "modul_berparameter": d["param_modules"],
                "macs_per_citra": d["macs_per_image"],
                "flops_per_citra": d["flops_per_image"],
                "operasi_elemen_per_citra": d["elementwise_ops_per_image"],
                "flops_per_parameter": d["flops_per_image"] / d["trainable_params"],
            })
    kolom = ["arsitektur", "label", "variant", "parameter_terlatih", "lapisan_berbobot",
             "modul_berparameter", "macs_per_citra", "flops_per_citra",
             "operasi_elemen_per_citra", "flops_per_parameter"]
    tulis_csv(os.path.join(out, "t_topologi.csv"), kolom, baris)


def _banding(b: "Basis", ka: Tuple, kb: Tuple, metrik: Sequence[str],
             label_a: str, label_b: str, tambahan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Perbandingan berpasangan dua sel, memakai galat baku selisih."""
    baris = []
    for m in metrik:
        a, bb = b.berpasangan(ka, kb, m)
        if len(a) < 1:
            continue
        a_arr, b_arr = np.array(a), np.array(bb)
        lo, hi = bootstrap_ci_diff(a_arr, b_arr, paired=True, n_boot=N_BOOT)
        r = dict(tambahan)
        r.update({
            "metrik": m, "n_seed": len(a),
            "sel_a": label_a, "sel_b": label_b,
            "mean_a": float(a_arr.mean()), "mean_b": float(b_arr.mean()),
            "std_a": float(a_arr.std(ddof=1)) if len(a) > 1 else 0.0,
            "std_b": float(b_arr.std(ddof=1)) if len(a) > 1 else 0.0,
            "selisih": float((a_arr - b_arr).mean()),
            "sem_selisih": sem_selisih(a_arr, b_arr, paired=True),
            "rasio": float(a_arr.mean() / b_arr.mean()) if b_arr.mean() else float("nan"),
            "ci_low": lo, "ci_high": hi,
            "ci_mengecualikan_nol": int(np.isfinite(lo) and (lo > 0 or hi < 0)),
        })
        # Kekurangan 23: ambang yang benar untuk membandingkan RATA-RATA adalah
        # galat baku selisih, bukan simpangan baku run individual.
        r["melampaui_galat_baku"] = int(
            np.isfinite(r["sem_selisih"]) and r["sem_selisih"] > 0
            and abs(r["selisih"]) > r["sem_selisih"])
        baris.append(r)
    return baris


KOLOM_BANDING = ["metrik", "n_seed", "sel_a", "sel_b", "mean_a", "mean_b", "std_a",
                 "std_b", "selisih", "sem_selisih", "rasio", "ci_low", "ci_high",
                 "ci_mengecualikan_nol", "melampaui_galat_baku"]

METRIK_BANDING = ["test_accuracy", "test_macro_f1", "test_loss", "train_total_s",
                  "train_median_epoch_s", "waktu_per_langkah_ms", "waktu_per_citra_us",
                  "val_total_s", "mem_allocator_mb", "mem_perangkat_mb",
                  "throughput_img_per_s", "latency_ms_per_image", "latency_p50_ms"]


def tabel_ablasi_bn(b: "Basis", out: str) -> None:
    """ResNet-8 dengan BN disamakan lawan BN bawaan Keras (anomali CV 4%)."""
    baris = []
    for lengan in ("tf_tape", "tf_fit"):
        ka = [k for k in b.per_sel if k[0] == lengan and k[1] == "resnet8"
              and k[4] == "matched" and k[5] == "A"]
        kb = [k for k in b.per_sel if k[0] == lengan and k[1] == "resnet8"
              and k[4] == "keras_default" and k[5] == "B"]
        if not (ka and kb):
            continue
        baris += _banding(b, ka[0], kb[0], METRIK_BANDING,
                          f"{lengan}/BN disamakan", f"{lengan}/BN bawaan Keras",
                          {"lengan": lengan, "arsitektur": "resnet8"})
        for k, label in ((ka[0], "matched"), (kb[0], "keras_default")):
            cv = cv_akurasi_dan_error(b.nilai(k, "test_accuracy"))
            baris.append({"lengan": lengan, "arsitektur": "resnet8",
                          "metrik": f"cv_akurasi[{label}]", "n_seed": len(b.nilai(k, "test_accuracy")),
                          "sel_a": label, "sel_b": "-", "mean_a": cv["mean_accuracy"],
                          "selisih": cv["cv_accuracy"], "rasio": cv["cv_error"],
                          "std_a": cv["std_pp"]})
    if not baris:
        baris = [{"metrik": "-", "sel_a": "Tahap B belum dijalankan"}]
    tulis_csv(os.path.join(out, "t_ablasi_bn.csv"),
              ["lengan", "arsitektur"] + KOLOM_BANDING, baris)


def tabel_batchsize(b: "Basis", out: str) -> None:
    baris = []
    for lengan in LENGAN_URUT:
        for arch in ARCH_URUT:
            ka = [k for k in b.per_sel if k[0] == lengan and k[1] == arch
                  and k[3] == 32 and k[5] == "C"]
            kb = [k for k in b.per_sel if k[0] == lengan and k[1] == arch
                  and k[3] == 128 and k[5] == "A"]
            if not (ka and kb):
                continue
            baris += _banding(b, ka[0], kb[0], METRIK_BANDING,
                              f"{lengan}/{arch}/batch 32", f"{lengan}/{arch}/batch 128",
                              {"lengan": lengan, "arsitektur": arch})
    # Rasio waktu antar-lengan pada tiap batch: inti teori kernel launch overhead.
    for batch, tahap in ((128, "A"), (32, "C")):
        for arch in ARCH_URUT:
            for i, la in enumerate(LENGAN_URUT):
                for lb in LENGAN_URUT[i + 1:]:
                    ka = [k for k in b.per_sel if k[0] == la and k[1] == arch
                          and k[3] == batch and k[5] == tahap]
                    kb = [k for k in b.per_sel if k[0] == lb and k[1] == arch
                          and k[3] == batch and k[5] == tahap]
                    if not (ka and kb):
                        continue
                    a, bb = b.berpasangan(ka[0], kb[0], "train_median_epoch_s")
                    if not a:
                        continue
                    rasio = np.array(a) / np.array(bb)
                    lo, hi = bootstrap_ci(rasio, n_boot=N_BOOT)
                    baris.append({
                        "lengan": f"{la}/{lb}", "arsitektur": arch,
                        "metrik": f"rasio_waktu_epoch[batch {batch}]",
                        "n_seed": len(a), "sel_a": la, "sel_b": lb,
                        "mean_a": float(np.mean(a)), "mean_b": float(np.mean(bb)),
                        "rasio": float(rasio.mean()), "ci_low": lo, "ci_high": hi,
                    })
    if not baris:
        baris = [{"metrik": "-", "sel_a": "Tahap C belum dijalankan"}]
    tulis_csv(os.path.join(out, "t_batchsize.csv"),
              ["lengan", "arsitektur"] + KOLOM_BANDING, baris)


def tabel_lengan_tf(b: "Basis", out: str) -> None:
    """Selisih GradientTape lawan model.fit(): biaya antarmuka Keras."""
    baris = []
    for tahap in ("A", "B", "C"):
        for arch in ARCH_URUT:
            ka = [k for k in b.per_sel if k[0] == "tf_tape" and k[1] == arch and k[5] == tahap]
            kb = [k for k in b.per_sel if k[0] == "tf_fit" and k[1] == arch and k[5] == tahap]
            for x in ka:
                y = [k for k in kb if k[3] == x[3] and k[4] == x[4]]
                if not y:
                    continue
                baris += _banding(b, x, y[0], METRIK_BANDING,
                                  "tf_tape", "tf_fit",
                                  {"tahap": tahap, "arsitektur": arch, "batch": x[3],
                                   "kondisi_bn": x[4]})
    if not baris:
        baris = [{"metrik": "-", "sel_a": "belum ada data"}]
    tulis_csv(os.path.join(out, "t_lengan_tf.csv"),
              ["tahap", "arsitektur", "batch", "kondisi_bn"] + KOLOM_BANDING, baris)


def tabel_stabilitas_bn(b: "Basis", out: str) -> None:
    """Penurunan sesaat akurasi validasi (> 1 pp antar-epoch) per run.

    Pada ResNet-8, akurasi validasi sesekali turun beberapa poin persen pada
    satu epoch. Penurunan ini muncul di kedua framework. Tabel ini hanya
    mencatat kejadiannya dan apakah epoch berikutnya kembali ke akurasi
    sebelum penurunan; penyebabnya (misalnya statistik berjalan BatchNorm)
    tidak diuji di sini dan tetap berstatus hipotesis (koreksi 2026-11-17).

    Metrik epoch ke-15 sebagian bergantung pada apakah penurunan kebetulan
    jatuh di epoch terakhir, maka kejadiannya dibuat terlihat.
    """
    baris = []
    for k in urutan_sel(b, ("A", "B", "C")):
        for r in sorted(b.per_sel[k], key=lambda x: x["seed"]):
            m = metrik_run(r)
            baris.append({
                "lengan": k[0], "arsitektur": k[1], "variant": k[2], "batch": k[3],
                "kondisi_bn": k[4], "tahap": k[5], "seed": r["seed"],
                "test_accuracy": m["test_accuracy"],
                "val_accuracy_akhir": m["val_accuracy"],
                "val_accuracy_median5": m["val_acc_median5"],
                "selisih_akhir_vs_median5": m["selisih_akhir_vs_median5"],
                "n_kolaps_1pp": int(m["n_kolaps_1pp"]),
                "n_kolaps_ada_lanjutan": int(m["n_kolaps_ada_lanjutan"]),
                "n_kolaps_tak_pulih": int(m["n_kolaps_tak_pulih"]),
                "kolaps_maks_pp": m["kolaps_maks_pp"],
                "kolaps_di_epoch_akhir": int(m["kolaps_di_epoch_akhir"]),
                "train_loss_akhir": m["train_loss_akhir"],
            })
    kolom = ["lengan", "arsitektur", "variant", "batch", "kondisi_bn", "tahap", "seed",
             "test_accuracy", "val_accuracy_akhir", "val_accuracy_median5",
             "selisih_akhir_vs_median5", "n_kolaps_1pp", "n_kolaps_ada_lanjutan",
             "n_kolaps_tak_pulih", "kolaps_maks_pp", "kolaps_di_epoch_akhir",
             "train_loss_akhir"]
    tulis_csv(os.path.join(out, "t_stabilitas_bn.csv"), kolom, baris)


def gambar_stabilitas_bn(b: "Basis", out: str) -> None:
    """Kurva akurasi validasi per seed pada ResNet-8, memperlihatkan kolapsnya."""
    sel_r = [k for k in urutan_sel(b, ("A",)) if k[1] == "resnet8"]
    if not sel_r:
        return
    fig, axes = plt.subplots(1, len(sel_r), figsize=(3.6 * len(sel_r), 3.6), sharey=True)
    if len(sel_r) == 1:
        axes = [axes]
    for ax, k in zip(axes, sel_r):
        for r in sorted(b.per_sel[k], key=lambda x: x["seed"]):
            va = [e["val_accuracy"] * 100 for e in r["epoch_history"]]
            ax.plot(range(1, len(va) + 1), va, linewidth=0.9, alpha=0.8)
        ax.set_ylim(85, 100)
        ax.set_xlabel(f"Epoch — {LENGAN_LABEL.get(k[0], k[0])}")
    axes[0].set_ylabel("Akurasi validasi (%)")
    _simpan(fig, os.path.join(out, "g_stabilitas_bn.png"))


def tabel_lingkungan(runs: List[Dict[str, Any]], out: str) -> None:
    """Versi, GPU, CUDA, cuDNN, suhu dan clock rata-rata per tahap."""
    kelompok: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in runs:
        kelompok[(r["framework"], r["lengan"], r["tahap"])].append(r)
    baris = []
    for (fw, lengan, tahap), rs_ in sorted(kelompok.items()):
        env = rs_[0]["lingkungan"]
        suhu = [x["termal"]["ringkas"].get("suhu_rata") for x in rs_
                if x.get("termal", {}).get("ringkas")]
        suhu_maks = [x["termal"]["ringkas"].get("suhu_maks") for x in rs_
                     if x.get("termal", {}).get("ringkas")]
        clock = [x["termal"]["ringkas"].get("clock_sm_rata") for x in rs_
                 if x.get("termal", {}).get("ringkas")]
        util = [x["termal"]["ringkas"].get("utilisasi_rata") for x in rs_
                if x.get("termal", {}).get("ringkas")]
        bersih = lambda v: [x for x in v if x is not None]
        baris.append({
            "framework": fw, "lengan": lengan, "tahap": tahap, "n_run": len(rs_),
            "versi_framework": env.get("framework_version"),
            "versi_keras": env.get("keras_version", ""),
            "cuda": env.get("cuda_version"), "cudnn": env.get("cudnn_version"),
            "gpu": env.get("gpu_name") or env.get("device_name"),
            "driver": env.get("driver_version"),
            "gpu_memory_total": env.get("gpu_memory_total"),
            "python": env.get("python"), "numpy": env.get("numpy"),
            "platform": env.get("platform"),
            "cpu_count": env.get("cpu_count"),
            "determinisme": env.get("cudnn_deterministic", env.get("op_determinism")),
            "suhu_rata_C": float(np.mean(bersih(suhu))) if bersih(suhu) else float("nan"),
            "suhu_maks_C": float(np.max(bersih(suhu_maks))) if bersih(suhu_maks) else float("nan"),
            "clock_sm_rata_MHz": float(np.mean(bersih(clock))) if bersih(clock) else float("nan"),
            "utilisasi_gpu_rata_persen": (float(np.mean(bersih(util)))
                                          if bersih(util) else float("nan")),
            "waktu_mulai_pertama": min(x["lingkungan"].get("waktu_mulai", "") for x in rs_),
            "waktu_mulai_terakhir": max(x["lingkungan"].get("waktu_mulai", "") for x in rs_),
        })
    kolom = ["framework", "lengan", "tahap", "n_run", "versi_framework", "versi_keras",
             "cuda", "cudnn", "gpu", "driver", "gpu_memory_total", "python", "numpy",
             "platform", "cpu_count", "determinisme", "suhu_rata_C", "suhu_maks_C",
             "clock_sm_rata_MHz", "utilisasi_gpu_rata_persen", "waktu_mulai_pertama", "waktu_mulai_terakhir"]
    tulis_csv(os.path.join(out, "t_lingkungan.csv"), kolom, baris)


def tabel_lampiran_lr(out: str, hasil_lama: str = "legacy/results/results") -> None:
    """Kekurangan 29: sensitivitas learning rate dijalankan tetapi tak dilaporkan.

    Angkanya diambil dari hasil LAMA dan diberi tanda demikian, karena
    sensitivitas learning rate memang tidak diulang pada pipeline baru.
    """
    baris = []
    for akar, _, berkas in os.walk(hasil_lama):
        for nama in berkas:
            if not nama.endswith(".json"):
                continue
            try:
                with open(os.path.join(akar, nama)) as f:
                    d = json.load(f)
            except Exception:
                continue
            sens = d.get("learning_rate_sensitivity") if isinstance(d, dict) else None
            if not sens:
                continue
            for lr, isi in sens.items():
                akurasi = isi.get("accuracy", {})
                m = isi.get("metrics", {})
                baris.append({
                    "sumber": "pipeline lama (sebelum perbaikan)",
                    "framework": d.get("framework"),
                    "arsitektur": d.get("architecture"),
                    "variant": d.get("variant"),
                    "learning_rate": float(lr),
                    "akurasi_uji_mean_persen": akurasi.get("mean_accuracy"),
                    "akurasi_uji_std_persen": akurasi.get("std_accuracy"),
                    "akurasi_uji_min_persen": akurasi.get("worst_accuracy"),
                    "akurasi_uji_maks_persen": akurasi.get("best_accuracy"),
                    "waktu_latih_total_s": m.get("total_training_time", {}).get("mean"),
                    "memori_puncak_mb": m.get("peak_memory_mb", {}).get("mean"),
                })
    baris.sort(key=lambda r: (str(r["arsitektur"]), str(r["variant"]),
                              str(r["framework"]), -r["learning_rate"]))
    if not baris:
        baris = [{"sumber": "tidak ada hasil lama yang memuat learning_rate_sensitivity"}]
    kolom = ["sumber", "framework", "arsitektur", "variant", "learning_rate",
             "akurasi_uji_mean_persen", "akurasi_uji_std_persen",
             "akurasi_uji_min_persen", "akurasi_uji_maks_persen",
             "waktu_latih_total_s", "memori_puncak_mb"]
    tulis_csv(os.path.join(out, "t_lampiran_lr.csv"), kolom, baris)


def tulis_long_csv(b: "Basis", out: str) -> None:
    """Bentuk panjang: satu baris per (sel, seed, metrik)."""
    baris = []
    for k in sorted(b.per_sel, key=lambda x: (x[5], x[0], x[1], x[3], x[4])):
        for r in b.per_sel[k]:
            for nama, nilai in metrik_run(r).items():
                baris.append({"lengan": k[0], "arsitektur": k[1], "variant": k[2],
                              "batch": k[3], "kondisi_bn": k[4], "tahap": k[5],
                              "seed": r["seed"], "metrik": nama, "nilai": nilai})
    tulis_csv(os.path.join(out, "long.csv"),
              ["lengan", "arsitektur", "batch", "kondisi_bn", "seed", "metrik",
               "nilai", "tahap", "variant"], baris)


# ==========================================================================
# Gambar — PNG 300 dpi, latar putih, TANPA judul di dalam gambar
# ==========================================================================
WARNA = {"pt_loop": "#1f77b4", "tf_tape": "#ff7f0e", "tf_fit": "#2ca02c"}
MARKER = {"pt_loop": "o", "tf_tape": "s", "tf_fit": "^"}


def _simpan(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  tulis {path}")


def _sel_utama(b: "Basis", lengan: str, arch: str, tahap="A", batch=128, bn="matched"):
    k = [x for x in b.per_sel if x[0] == lengan and x[1] == arch and x[3] == batch
         and x[4] == bn and x[5] == tahap]
    return k[0] if k else None


def gambar_interaksi(b: "Basis", out: str, metrik: str, ylabel: str, nama: str,
                     skala: float = 1.0) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ada = False
    x = np.arange(len(ARCH_URUT))
    for lengan in LENGAN_URUT:
        y, lo, hi = [], [], []
        for arch in ARCH_URUT:
            k = _sel_utama(b, lengan, arch)
            v = b.nilai(k, metrik) if k else []
            if v:
                r = ringkas(v, n_boot=N_BOOT)
                y.append(r["mean"] * skala)
                lo.append((r["mean"] - r["ci_low"]) * skala)
                hi.append((r["ci_high"] - r["mean"]) * skala)
            else:
                y.append(np.nan); lo.append(0.0); hi.append(0.0)
        if np.any(np.isfinite(y)):
            ada = True
            ax.errorbar(x, y, yerr=[lo, hi], marker=MARKER[lengan], capsize=4,
                        color=WARNA[lengan], label=LENGAN_LABEL[lengan], linewidth=1.6)
    if not ada:
        plt.close(fig)
        return
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABEL[a] for a in ARCH_URUT])
    ax.set_xlabel("Arsitektur")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    _simpan(fig, os.path.join(out, nama))


def gambar_boxplot(b: "Basis", out: str) -> None:
    data, label, warna = [], [], []
    for arch in ARCH_URUT:
        for lengan in LENGAN_URUT:
            k = _sel_utama(b, lengan, arch)
            v = b.nilai(k, "test_accuracy") if k else []
            if v:
                data.append(np.array(v) * 100.0)
                label.append(f"{ARCH_LABEL[arch]}\n{LENGAN_LABEL[lengan]}")
                warna.append(WARNA[lengan])
    if not data:
        return
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": "black"})
    for kotak, c in zip(bp["boxes"], warna):
        kotak.set_facecolor(c)
        kotak.set_alpha(0.45)
    for i, v in enumerate(data, 1):
        ax.plot(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)),
                v, ".", color="black", markersize=3, alpha=0.6)
    ax.set_xticklabels(label, fontsize=7.5)
    ax.set_ylabel("Akurasi data uji (%)")
    _simpan(fig, os.path.join(out, "g_boxplot_akurasi.png"))


def gambar_kurva_belajar(b: "Basis", out: str) -> None:
    fig, axes = plt.subplots(2, len(ARCH_URUT), figsize=(11.0, 6.0), sharex=True)
    ada = False
    for j, arch in enumerate(ARCH_URUT):
        for lengan in LENGAN_URUT:
            k = _sel_utama(b, lengan, arch)
            if not k:
                continue
            runs = b.per_sel[k]
            n_ep = min(len(r["epoch_history"]) for r in runs)
            ep = np.arange(1, n_ep + 1)
            loss = np.array([[e["train_loss"] for e in r["epoch_history"][:n_ep]] for r in runs])
            acc = np.array([[e["val_accuracy"] for e in r["epoch_history"][:n_ep]] for r in runs])
            ada = True
            axes[0, j].plot(ep, loss.mean(0), color=WARNA[lengan], linewidth=1.5,
                            label=LENGAN_LABEL[lengan])
            axes[0, j].fill_between(ep, loss.min(0), loss.max(0), color=WARNA[lengan], alpha=0.15)
            axes[1, j].plot(ep, acc.mean(0) * 100, color=WARNA[lengan], linewidth=1.5)
            axes[1, j].fill_between(ep, acc.min(0) * 100, acc.max(0) * 100,
                                    color=WARNA[lengan], alpha=0.15)
        axes[0, j].set_yscale("log")
        axes[1, j].set_xlabel(f"Epoch — {ARCH_LABEL[arch]}")
    if not ada:
        plt.close(fig)
        return
    axes[0, 0].set_ylabel("Loss pelatihan")
    axes[1, 0].set_ylabel("Akurasi validasi (%)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    _simpan(fig, os.path.join(out, "g_kurva_belajar.png"))


def gambar_robustness(b: "Basis", out: str) -> None:
    kondisi = kondisi_robustness(b)
    jenis_ada = sorted({j for _, j, _ in kondisi})
    for jenis in jenis_ada:
        lvl = sorted({l for _, j, l in kondisi if j == jenis})
        fig, axes = plt.subplots(1, len(ARCH_URUT), figsize=(11.0, 3.6), sharey=True)
        ada = False
        for j, arch in enumerate(ARCH_URUT):
            ax = axes[j]
            for lengan in LENGAN_URUT:
                k = _sel_utama(b, lengan, arch)
                if not k:
                    continue
                y, lo, hi = [], [], []
                for level in lvl:
                    nama = f"rob_{jenis}_{level:g}_accuracy"
                    v = b.nilai(k, nama)
                    if not v:
                        y.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
                    r = ringkas(v, n_boot=N_BOOT)
                    y.append(r["mean"] * 100); lo.append(r["ci_low"] * 100)
                    hi.append(r["ci_high"] * 100)
                if np.any(np.isfinite(y)):
                    ada = True
                    ax.plot(lvl, y, marker=MARKER[lengan], color=WARNA[lengan],
                            label=LENGAN_LABEL[lengan], linewidth=1.5)
                    ax.fill_between(lvl, lo, hi, color=WARNA[lengan], alpha=0.15)
            ax.set_xlabel(f"Severity — {ARCH_LABEL[arch]}")
        if not ada:
            plt.close(fig)
            continue
        axes[0].set_ylabel("Akurasi data uji (%)")
        axes[0].legend(frameon=False, fontsize=8)
        _simpan(fig, os.path.join(out, f"g_robustness_{jenis}.png"))


def gambar_confusion(b: "Basis", out: str) -> None:
    kandidat = []
    for k in urutan_sel(b, ("A",)):
        v = b.nilai(k, "test_accuracy")
        if v:
            kandidat.append((float(np.mean(v)), k))
    if not kandidat:
        return
    kandidat.sort()
    for label, (akurasi, k) in (("terburuk", kandidat[0]), ("terbaik", kandidat[-1])):
        cm = np.mean([np.array(r["final"]["test"]["confusion_matrix"], dtype=float)
                      for r in b.per_sel[k]], axis=0)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-12)
        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                if norm[i, j] >= 0.005:
                    ax.text(j, i, f"{norm[i, j] * 100:.1f}", ha="center", va="center",
                            fontsize=6, color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xlabel(f"Prediksi — {LENGAN_LABEL[k[0]]}, {ARCH_LABEL[k[1]]} "
                      f"({akurasi * 100:.2f}%)")
        ax.set_ylabel("Kelas sebenarnya")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
        _simpan(fig, os.path.join(out, f"g_confusion_{label}.png"))


def gambar_flops_vs_rasio(b: "Basis", out: str) -> None:
    pasangan = [("tf_tape", "pt_loop"), ("tf_fit", "pt_loop"), ("tf_fit", "tf_tape")]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    ada = False
    for gaya, (sumbu, kunci, xlabel) in enumerate(
            [(axes[0], "flops_per_image", "FLOPs per citra"),
             (axes[1], "elementwise_ops_per_image", "Operasi elemen per citra")]):
        for (la, lb) in pasangan:
            xs, ys = [], []
            for arch in ARCH_URUT:
                ka, kb = _sel_utama(b, la, arch), _sel_utama(b, lb, arch)
                if not (ka and kb):
                    continue
                a, bb = b.berpasangan(ka, kb, "train_median_epoch_s")
                if not a:
                    continue
                xs.append(describe(arch, "V0")[kunci])
                ys.append(float(np.mean(np.array(a) / np.array(bb))))
            if xs:
                ada = True
                urut = np.argsort(xs)
                sumbu.plot(np.array(xs)[urut], np.array(ys)[urut], marker="o",
                           label=f"{la} / {lb}", linewidth=1.5)
                for x, y, arch in zip(xs, ys, ARCH_URUT):
                    sumbu.annotate(ARCH_LABEL[arch], (x, y), fontsize=7,
                                   textcoords="offset points", xytext=(4, 4))
        sumbu.set_xscale("log")
        sumbu.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
        sumbu.set_xlabel(xlabel)
    if not ada:
        plt.close(fig)
        return
    axes[0].set_ylabel("Rasio waktu latih per epoch")
    axes[0].legend(frameon=False, fontsize=8)
    _simpan(fig, os.path.join(out, "g_flops_vs_rasio.png"))


def gambar_ablasi_bn(b: "Basis", out: str) -> None:
    data, label, warna = [], [], []
    for lengan in ("tf_tape", "tf_fit"):
        for bn, tahap, tanda in (("matched", "A", "BN disamakan"),
                                 ("keras_default", "B", "BN bawaan")):
            k = [x for x in b.per_sel if x[0] == lengan and x[1] == "resnet8"
                 and x[4] == bn and x[5] == tahap]
            if not k:
                continue
            v = b.nilai(k[0], "test_accuracy")
            if v:
                data.append(np.array(v) * 100)
                label.append(f"{LENGAN_LABEL[lengan]}\n{tanda}")
                warna.append(WARNA[lengan])
    if len(data) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": "black"})
    for kotak, c in zip(bp["boxes"], warna):
        kotak.set_facecolor(c); kotak.set_alpha(0.45)
    for i, v in enumerate(data, 1):
        ax.plot(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.1, 0.1, len(v)),
                v, ".", color="black", markersize=4, alpha=0.7)
    ax.set_xticklabels(label, fontsize=8)
    ax.set_ylabel("Akurasi data uji ResNet-8 (%)")
    _simpan(fig, os.path.join(out, "g_ablasi_bn.png"))


def gambar_batchsize(b: "Basis", out: str) -> None:
    pasangan = [("tf_tape", "pt_loop"), ("tf_fit", "pt_loop")]
    lebar = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ada = False
    x = np.arange(len(ARCH_URUT))
    for i, (batch, tahap) in enumerate(((128, "A"), (32, "C"))):
        for j, (la, lb) in enumerate(pasangan):
            y = []
            for arch in ARCH_URUT:
                ka = [k for k in b.per_sel if k[0] == la and k[1] == arch
                      and k[3] == batch and k[5] == tahap]
                kb = [k for k in b.per_sel if k[0] == lb and k[1] == arch
                      and k[3] == batch and k[5] == tahap]
                if not (ka and kb):
                    y.append(np.nan); continue
                a, bb = b.berpasangan(ka[0], kb[0], "train_median_epoch_s")
                y.append(float(np.mean(np.array(a) / np.array(bb))) if a else np.nan)
            if np.any(np.isfinite(y)):
                ada = True
                ax.bar(x + (i * len(pasangan) + j) * lebar / 2 - lebar,
                       y, lebar / 2, label=f"{la}/{lb}, batch {batch}",
                       alpha=0.85)
    if not ada:
        plt.close(fig)
        return
    ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABEL[a] for a in ARCH_URUT])
    ax.set_ylabel("Rasio waktu latih per epoch")
    ax.legend(frameon=False, fontsize=8)
    _simpan(fig, os.path.join(out, "g_batchsize.png"))


def gambar_termal(hasil_dir: str, out: str) -> None:
    state = os.path.join(hasil_dir, "_state.json")
    if not os.path.exists(state):
        return
    with open(state) as f:
        s = json.load(f)
    rekaman = sorted(s.get("selesai", {}).values(), key=lambda r: r.get("selesai_pada", ""))
    if not rekaman:
        return
    suhu, clock, warna, idx = [], [], [], []
    for i, r in enumerate(rekaman):
        g = r.get("gpu_sesudah") or {}
        if g.get("suhu") is None:
            continue
        idx.append(i); suhu.append(g["suhu"]); clock.append(g.get("clock_sm", np.nan))
        warna.append(WARNA.get(r.get("lengan"), "grey"))
    if not idx:
        return
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.scatter(idx, suhu, c=warna, s=14)
    ax.plot(idx, suhu, color="grey", linewidth=0.7, alpha=0.6)
    ax.set_xlabel("Urutan eksekusi run")
    ax.set_ylabel("Suhu GPU (C)")
    ax2 = ax.twinx()
    ax2.plot(idx, clock, color="black", linewidth=0.9, linestyle="--", alpha=0.7)
    ax2.set_ylabel("Clock SM (MHz)")
    ax2.grid(False)
    tangan = [plt.Line2D([], [], marker="o", linestyle="", color=WARNA[l],
                         label=LENGAN_LABEL[l]) for l in LENGAN_URUT]
    tangan.append(plt.Line2D([], [], color="black", linestyle="--", label="Clock SM"))
    ax.legend(handles=tangan, frameon=False, fontsize=8, loc="lower right")
    _simpan(fig, os.path.join(out, "g_termal.png"))


# ==========================================================================
# summary.json dan temuan.md
# ==========================================================================
def bangun_summary(b: "Basis", pendahuluan: Dict[str, Any]) -> Dict[str, Any]:
    s: Dict[str, Any] = {"sel": {}, "pendahuluan": {}, "determinisme": {},
                         "perbandingan": [], "interaksi": [], "robustness": {}}
    for k in urutan_sel(b, ("A", "B", "C")):
        kunci = "|".join(str(x) for x in k)
        isi = {"lengan": k[0], "arsitektur": k[1], "variant": k[2], "batch": k[3],
               "kondisi_bn": k[4], "tahap": k[5],
               "n": len(b.nilai(k, "test_accuracy"))}
        for m in ("test_accuracy", "test_macro_f1", "test_macro_precision",
                  "test_macro_recall", "val_accuracy", "test_loss",
                  "train_total_s", "train_median_epoch_s", "val_total_s",
                  "waktu_per_langkah_ms", "waktu_per_citra_us", "langkah_per_epoch",
                  "mem_allocator_mb", "mem_perangkat_mb", "peak_mb",
                  "throughput_img_per_s", "latency_ms_per_image", "latency_p50_ms",
                  "latency_p95_ms", "capai_99", "epoch_ke_99"):
            isi[m] = ringkas(b.nilai(k, m), n_boot=N_BOOT)
        isi["cv"] = cv_akurasi_dan_error(b.nilai(k, "test_accuracy"))
        s["sel"][kunci] = isi

    s["pendahuluan"] = {kk: vv for kk, vv in pendahuluan.items() if kk != "baris"}
    if pendahuluan.get("baris"):
        s["pendahuluan"]["varian"] = pendahuluan["baris"]

    for k in urutan_sel(b, ("A", "B", "C")):
        det = [r for r in b.det if sel(r)[:6] == k and r["seed"] == 0]
        basis0 = [r for r in b.per_sel[k] if r["seed"] == 0]
        if det and basis0:
            a, d = basis0[0], det[0]
            s["determinisme"]["|".join(str(x) for x in k)] = {
                "d_akurasi": abs(a["final"]["test"]["accuracy"] - d["final"]["test"]["accuracy"]),
                "d_train_loss_maks": max(abs(x["train_loss"] - y["train_loss"])
                                         for x, y in zip(a["epoch_history"], d["epoch_history"])),
                "toleransi": 1e-8,
            }

    for arch in ARCH_URUT:
        for i, la in enumerate(LENGAN_URUT):
            for lb in LENGAN_URUT[i + 1:]:
                ka, kb = _sel_utama(b, la, arch), _sel_utama(b, lb, arch)
                if not (ka and kb):
                    continue
                for r in _banding(b, ka, kb, METRIK_BANDING, la, lb,
                                  {"arsitektur": arch, "tahap": "A", "batch": 128}):
                    s["perbandingan"].append(r)
    return s


def _cari(s: Dict[str, Any], lengan: str, arch: str, tahap="A", batch=128,
          bn="matched") -> Optional[Dict[str, Any]]:
    """Cari sel tanpa mengandaikan varian CNN Custom yang terpilih adalah V0."""
    for isi in s["sel"].values():
        if (isi["lengan"] == lengan and isi["arsitektur"] == arch
                and isi["batch"] == batch and isi["kondisi_bn"] == bn
                and isi["tahap"] == tahap):
            return isi
    return None


def tulis_temuan(b: "Basis", s: Dict[str, Any], out: str) -> None:
    L: List[str] = []
    A = L.append
    A("# Temuan berangka untuk BAB IV dan BAB V")
    A("")
    A("Setiap pernyataan menyebut angkanya dan berkas sumbernya. Seluruh angka "
      "berasal dari `results_v2/`, yaitu pipeline setelah perbaikan; hasil lama "
      "di `results/` tidak ditimpa dan dapat dibandingkan secara terpisah.")
    A("")

    # ---------------------------------------------------------------- RM 1
    A("## Rumusan Masalah 1 — perbandingan performa klasifikasi")
    A("")
    n = 0
    for arch in ARCH_URUT:
        baris = []
        for lengan in LENGAN_URUT:
            c = _cari(s, lengan, arch)
            if c and c["n"]:
                baris.append((lengan, c))
        if not baris:
            continue
        n += 1
        teks = "; ".join(
            f"{LENGAN_LABEL[l]} {c['test_accuracy']['mean'] * 100:.3f}% "
            f"(sb {c['test_accuracy']['std'] * 100:.3f}, CI95 "
            f"[{c['test_accuracy']['ci_low'] * 100:.3f}, "
            f"{c['test_accuracy']['ci_high'] * 100:.3f}], n={c['n']})"
            for l, c in baris)
        A(f"T1.{n} Pada {ARCH_LABEL[arch]}, akurasi data uji: {teks}. "
          f"[t_klasifikasi.csv]")
        rentang = (max(c["test_accuracy"]["mean"] for _, c in baris)
                   - min(c["test_accuracy"]["mean"] for _, c in baris))
        pembanding = [r for r in s["perbandingan"]
                      if r["arsitektur"] == arch and r["metrik"] == "test_accuracy"]
        melampaui = [r for r in pembanding if r["melampaui_galat_baku"]]
        n += 1
        A(f"T1.{n} Rentang akurasi antar-lengan pada {ARCH_LABEL[arch]} adalah "
          f"{rentang * 100:.3f} poin persen. Dari {len(pembanding)} pasangan lengan, "
          f"{len(melampaui)} pasangan selisihnya melampaui satu galat baku selisih. "
          f"Ini aturan pelaporan deskriptif, bukan uji signifikansi maupun uji "
          f"kesetaraan: selisih di bawah ambang berarti tidak terdeteksi, bukan "
          f"terbukti setara (tidak ada margin kesetaraan yang ditetapkan). "
          f"[t_klasifikasi.csv]")
    for arch in ARCH_URUT:
        for lengan in LENGAN_URUT:
            c = _cari(s, lengan, arch)
            if not c or not c["n"]:
                continue
            n += 1
            A(f"T1.{n} Konsistensi {LENGAN_LABEL[lengan]} pada {ARCH_LABEL[arch]}: "
              f"CV akurasi {c['cv']['cv_accuracy'] * 100:.3f}%, CV error rate "
              f"{c['cv']['cv_error'] * 100:.2f}%, simpangan baku "
              f"{c['cv']['std_pp']:.3f} poin persen. CV atas akurasi memang kecil "
              f"karena akurasinya dekat plafon; CV atas error rate menunjukkan "
              f"sebaran yang sebenarnya. [t_konsistensi.csv]")
    if s["determinisme"]:
        lulus = sum(1 for v in s["determinisme"].values()
                    if v["d_akurasi"] <= 1e-8 and v["d_train_loss_maks"] <= 1e-8)
        n += 1
        A(f"T1.{n} Uji determinisme dengan toleransi 1e-8: {lulus} dari "
          f"{len(s['determinisme'])} sel menghasilkan akurasi dan kurva loss yang "
          f"sama dalam toleransi itu. Toleransinya dicatat eksplisit, bukan "
          f"disebut sebagai kesamaan eksak. [t_konsistensi.csv]")

    # Kestabilan statistik BatchNorm — ditulis hanya kalau kolapsnya memang ada.
    terdampak = []
    for k in urutan_sel(b, ("A", "B", "C")):
        for r in b.per_sel[k]:
            m = metrik_run(r)
            if m["n_kolaps_1pp"] > 0:
                terdampak.append((k, r["seed"], m))
    if terdampak:
        akhir = [t for t in terdampak if t[2]["kolaps_di_epoch_akhir"] > 0]
        arsit = sorted({t[0][1] for t in terdampak})
        n_kej = int(sum(t[2]["n_kolaps_1pp"] for t in terdampak))
        n_lanj = int(sum(t[2]["n_kolaps_ada_lanjutan"] for t in terdampak))
        n_tak = int(sum(t[2]["n_kolaps_tak_pulih"] for t in terdampak))
        n += 1
        A(f"T1.{n} **Penurunan sesaat akurasi validasi.** Pada {len(terdampak)} run "
          f"(arsitektur: {', '.join(ARCH_LABEL.get(x, x) for x in arsit)}) terjadi "
          f"{n_kej} penurunan akurasi validasi lebih dari 1 poin persen antar-epoch. "
          f"Dari {n_lanj} penurunan yang masih punya epoch berikutnya, {n_tak} "
          f"belum kembali ke akurasi sebelum penurunan pada epoch berikutnya. "
          f"Penurunan muncul di kedua framework. Statistik berjalan BatchNorm "
          f"adalah penjelasan yang masuk akal tetapi belum diuji (tidak ada "
          f"kalibrasi ulang BN maupun checkpoint), sehingga berstatus hipotesis. "
          f"[t_stabilitas_bn.csv, g_stabilitas_bn.png]")
        n += 1
        A(f"T1.{n} Dari kejadian itu, {len(akhir)} kebetulan jatuh tepat pada epoch "
          f"ke-15, sehingga ikut menyeret metrik yang dilaporkan. "
          + ("; ".join(f"{LENGAN_LABEL.get(t[0][0], t[0][0])}/"
                       f"{ARCH_LABEL.get(t[0][1], t[0][1])} seed {t[1]} "
                       f"(akurasi uji {t[2]['test_accuracy'] * 100:.2f}%, median lima "
                       f"epoch terakhir {t[2]['val_acc_median5'] * 100:.2f}%)"
                       for t in akhir) if akhir else "Tidak ada.")
          + ". Karena itu setiap tabel memuat MEDIAN di samping rata-rata: median "
            "tidak terseret oleh satu run yang penurunannya kebetulan mendarat di "
            "epoch terakhir. Rata-rata tetap dilaporkan karena kegagalan ekor "
            "adalah bagian dari perilaku metode. [t_klasifikasi.csv kolom *_median]")
        for arch in arsit:
            baris_a = []
            for lengan in LENGAN_URUT:
                c = _cari(s, lengan, arch)
                if c and c["n"]:
                    baris_a.append((lengan, c))
            if len(baris_a) < 2:
                continue
            n += 1
            A(f"T1.{n} Akibatnya pada {ARCH_LABEL.get(arch, arch)}, rata-rata dan "
              f"median memberi gambaran berbeda: "
              + "; ".join(f"{LENGAN_LABEL[l]} rata-rata "
                          f"{c['test_accuracy']['mean'] * 100:.3f}% tetapi median "
                          f"{c['test_accuracy']['median'] * 100:.3f}%"
                          for l, c in baris_a)
              + ". Median menggambarkan run khas, rata-rata memuat kegagalan "
                "ekor; keduanya dilaporkan. [t_klasifikasi.csv]")
    A("")

    # ---------------------------------------------------------------- RM 2
    A("## Rumusan Masalah 2 — ketahanan terhadap degradasi citra")
    A("")
    n = 0
    kondisi = kondisi_robustness(b)
    for jenis in sorted({j for _, j, _ in kondisi}):
        lvl = sorted({l for _, j, l in kondisi if j == jenis})
        if not lvl:
            continue
        berat = lvl[-1]
        for arch in ARCH_URUT:
            bagian = []
            for lengan in LENGAN_URUT:
                k = _sel_utama(b, lengan, arch)
                if not k:
                    continue
                acc = b.nilai(k, f"rob_{jenis}_{berat:g}_accuracy")
                ret = b.nilai(k, f"rob_{jenis}_{berat:g}_retensi")
                dro = b.nilai(k, f"rob_{jenis}_{berat:g}_drop")
                if acc:
                    bagian.append((lengan, float(np.mean(acc)), float(np.mean(ret)),
                                   float(np.mean(dro))))
            if not bagian:
                continue
            n += 1
            teks = "; ".join(f"{LENGAN_LABEL[l]} {a * 100:.2f}% "
                             f"(drop {d * 100:.2f} pp, retensi {r * 100:.2f}%)"
                             for l, a, r, d in bagian)
            A(f"T2.{n} {JENIS_LABEL.get(jenis, jenis)} pada severity tertinggi "
              f"({berat:g}), {ARCH_LABEL[arch]}: {teks}. Retensi relatif "
              f"dilaporkan berdampingan dengan drop absolut karena keduanya "
              f"menjawab pertanyaan yang berbeda. [t_robustness.csv, "
              f"g_robustness_{jenis}.png]")
    n += 1
    A(f"T2.{n} Seluruh lengan dievaluasi atas larik terdegradasi yang SAMA, "
      f"dibangkitkan sekali oleh `common/corrupt.py` dan diverifikasi lewat "
      f"checksum yang tercatat di setiap berkas hasil. Selisih ketahanan yang "
      f"terbaca karenanya bukan selisih realisasi derau. [results_v2/*.json "
      f"kunci robustness.checksums]")
    A("")

    # ---------------------------------------------------------------- RM 3
    A("## Rumusan Masalah 3 — efisiensi komputasi")
    A("")
    n = 0
    for arch in ARCH_URUT:
        baris = [(l, _cari(s, l, arch)) for l in LENGAN_URUT]
        baris = [(l, c) for l, c in baris if c and c["n"]]
        if not baris:
            continue
        n += 1
        A(f"T3.{n} Waktu latih per epoch (median dalam run) pada {ARCH_LABEL[arch]}: "
          + "; ".join(f"{LENGAN_LABEL[l]} {c['train_median_epoch_s']['mean']:.3f} s "
                      f"(CI95 [{c['train_median_epoch_s']['ci_low']:.3f}, "
                      f"{c['train_median_epoch_s']['ci_high']:.3f}])"
                      for l, c in baris)
          + ". Waktu validasi dicatat terpisah dan batas timernya identik di "
            "ketiga lengan. [t_komputasi.csv]")
        n += 1
        A(f"T3.{n} Memori allocator puncak pada {ARCH_LABEL[arch]} (PyTorch "
          f"max_memory_allocated, TensorFlow get_memory_info peak — keduanya "
          f"memori tensor yang terpakai): "
          + "; ".join(f"{LENGAN_LABEL[l]} {c['mem_allocator_mb']['mean']:.1f} MB"
                      for l, c in baris)
          + ". Jejak memori GPU proses dari nvidia-smi (selisih terhadap cuplikan "
            "sebelum konteks CUDA dibuat, jadi termasuk konteks CUDA, pustaka, "
            "dan kolam allocator): "
          + "; ".join(f"{LENGAN_LABEL[l]} {c['mem_perangkat_mb']['mean']:.0f} MB"
                      for l, c in baris)
          + ". Kedua besaran menjawab pertanyaan berbeda dan urutannya tidak "
            "harus sama. Kolom peak_mb asli (PyTorch reserved, TensorFlow in-use) "
            "tidak sebanding antar-framework. [t_komputasi.csv]")
        n += 1
        A(f"T3.{n} Throughput dan latensi pada {ARCH_LABEL[arch]}: "
          + "; ".join(f"{LENGAN_LABEL[l]} {c['throughput_img_per_s']['mean']:.0f} "
                      f"citra/s pada batch 128, latensi p50 "
                      f"{c['latency_p50_ms']['mean']:.3f} ms dan p95 "
                      f"{c['latency_p95_ms']['mean']:.3f} ms per citra (batch 1, "
                      f"sinkronisasi per panggilan), biaya antre teramortisasi "
                      f"{c['latency_ms_per_image']['mean']:.3f} ms/citra"
                      for l, c in baris)
          + ". Angka antre teramortisasi berasal dari 200 panggilan batch-1 "
            "dengan satu sinkronisasi di akhir, sehingga bukan latensi "
            "permintaan. [t_komputasi.csv]")

    # Biaya per langkah lawan topologi — menjawab butir kerangka pikir.
    langkah = {}
    for batch, tahap in ((128, "A"), (32, "C")):
        for arch in ARCH_URUT:
            for lengan in LENGAN_URUT:
                c = _cari(s, lengan, arch, tahap=tahap, batch=batch)
                if c and c["n"]:
                    langkah[(arch, lengan, batch)] = c
    if langkah:
        n += 1
        contoh = [(a_, l) for a_ in ARCH_URUT for l in LENGAN_URUT
                  if (a_, l, 128) in langkah and (a_, l, 32) in langkah]
        rasio = [langkah[(a_, l, 32)]["waktu_per_langkah_ms"]["median"]
                 / langkah[(a_, l, 128)]["waktu_per_langkah_ms"]["median"]
                 for a_, l in contoh]
        rasio_citra = [langkah[(a_, l, 32)]["waktu_per_citra_us"]["median"]
                       / langkah[(a_, l, 128)]["waktu_per_citra_us"]["median"]
                       for a_, l in contoh]
        if rasio:
            A(f"T3.{n} **Waktu per langkah hampir tidak bergantung ukuran batch.** "
              f"Saat batch dikecilkan dari 128 ke 32, waktu per LANGKAH berubah "
              f"dengan rasio {min(rasio):.2f}-{max(rasio):.2f} pada {len(rasio)} "
              f"kombinasi, sedangkan waktu per CITRA membesar "
              f"{min(rasio_citra):.1f}-{max(rasio_citra):.1f} kali. Pola ini "
              f"konsisten dengan ongkos tetap per langkah. Sumber ongkos itu tidak "
              f"diukur langsung: peluncuran kernel, dispatch Python, penyalinan "
              f"host-ke-perangkat, pembacaan loss per batch, dan adaptor data Keras "
              f"semuanya termasuk di dalamnya. Memisahkannya memerlukan profiling. "
              f"[t_komputasi.csv, t_batchsize.csv, g_batchsize.png]")
        n += 1
        garis = []
        for arch in ARCH_URUT:
            top = describe(arch, "V0")
            c = langkah.get((arch, "pt_loop", 128))
            if c:
                garis.append(f"{ARCH_LABEL[arch]} "
                             f"{c['waktu_per_langkah_ms']['median']:.2f} ms/langkah "
                             f"({top['trainable_params']:,} parameter, "
                             f"{top['param_modules']} modul berparameter, "
                             f"{top['flops_per_image'] / 1e6:.1f} MFLOPs/citra)")
        A(f"T3.{n} **Pada tiga arsitektur ini, urutan ongkos per langkah mengikuti "
          f"jumlah modul, bukan jumlah parameter maupun FLOPs.** " + "; ".join(garis)
          + ". CNN Custom membawa FLOPs dan parameter jauh lebih banyak daripada "
            "LeNet-5 dengan ongkos per langkah yang serupa; ResNet-8 punya "
            "parameter paling sedikit tetapi modul terbanyak dan ongkos per langkah "
            "tertinggi. Dengan hanya tiga arsitektur, dan jumlah modul yang "
            "berimpit dengan keberadaan BatchNorm dan koneksi lewati, ini "
            "pengamatan deskriptif, bukan hubungan sebab yang teruji. "
            "[t_topologi.csv, t_komputasi.csv, g_flops_vs_rasio.png]")
    A("")

    # -------------------------------------------------- pola lintas arsitektur
    A("## Pola lintas arsitektur (kontras interaksi)")
    A("")
    p = os.path.join(out, "t_interaksi.csv")
    kontras = []
    if os.path.exists(p):
        with open(p) as f:
            for row in csv.DictReader(f):
                if row.get("metrik") in ("test_accuracy", "train_median_epoch_s") \
                        and row.get("ci_mengecualikan_nol") == "1":
                    kontras.append(row)
    n_total = 0
    if os.path.exists(p):
        with open(p) as f:
            n_total = sum(1 for _ in csv.DictReader(f))
    A(f"Tabel kontras memuat {n_total} baris; berikut kontras akurasi dan waktu "
      f"latih yang CI95-nya mengecualikan nol ({len(kontras)} baris, maksimal 12 "
      f"ditampilkan). Tidak ada koreksi multiplisitas, jadi daftar ini eksploratif: "
      f"dengan sebanyak itu kontras, sebagian diperkirakan muncul karena kebetulan.")
    A("")
    n = 0
    for row in kontras[:12]:
        n += 1
        A(f"P{n} Kontras {row['metrik']}: selisih {row['lengan_a']} - {row['lengan_b']} "
          f"pada {ARCH_LABEL.get(row['arsitektur_a'], row['arsitektur_a'])} adalah "
          f"{float(row['delta_arsitektur_a']):.6g}, sedangkan pada "
          f"{ARCH_LABEL.get(row['arsitektur_b'], row['arsitektur_b'])} adalah "
          f"{float(row['delta_arsitektur_b']):.6g}; kontrasnya "
          f"{float(row['kontras']):.6g} dengan CI95 "
          f"[{float(row['ci_low']):.6g}, {float(row['ci_high']):.6g}] yang tidak "
          f"memuat nol. [t_interaksi.csv]")
    if not kontras:
        A("P1 Tidak ada kontras interaksi yang selang kepercayaannya mengecualikan "
          "nol pada metrik akurasi maupun waktu latih. Artinya pola lintas "
          "arsitektur yang terbaca dari garis bersilangan tidak terbukti melampaui "
          "derau. [t_interaksi.csv]")
    A("")
    A("Versi CUDA/cuDNN kedua framework berbeda dan berimpit dengan faktor "
      "framework. Karena versi pustaka dapat memengaruhi jenis dan ukuran operasi "
      "secara berbeda, perbedaan versi dapat ikut membentuk pola lintas "
      "arsitektur, bukan hanya menggeser efek utama. Versi CUDA dan cuDNN kedua "
      "sisi tercatat di setiap berkas hasil. [t_lingkungan.csv]")
    A("")

    # -------------------------------------------------------- Tahap 0 dan ablasi
    A("## Penetapan level arsitektur, ablasi, dan batch size")
    A("")
    pend = s.get("pendahuluan", {})
    if pend.get("tersedia"):
        lama = [r["variant"] for r in pend.get("varian", [])
                if r["variant"] != "V0" and r.get("melampaui_galat_baku_gabungan")]
        A(f"S1 Tahap 0 bersifat eksploratif. Varian terpilih: "
          f"{pend.get('terpilih')}. Aturan yang tertulis di dokumen kerja sebelum "
          f"Tahap 0 (pertahankan V0 kecuali selisih validasi melampaui satu galat "
          f"baku) akan memilih "
          f"{', '.join(lama) if lama else 'tidak ada varian'}; aturan kemudian "
          f"diperketat menjadi CI95 yang mengecualikan nol setelah hasil Tahap 0 "
          f"terlihat, dan hasil data uji varian ikut dipertimbangkan saat itu "
          f"(docs/methodology/deviations.md bagian 14). Selang di bawah memakai "
          f"seed sebagai unit analisis (n = 5 seed, selisih dirata-ratakan "
          f"antar-lengan dalam tiap seed). [t_pendahuluan.csv]")
        for r in pend.get("varian", []):
            if r["variant"] == "V0":
                continue
            A(f"    - {r['variant']}: akurasi validasi "
              f"{r['akurasi_val_mean'] * 100:.3f}%, selisih terhadap V0 "
              f"{r['selisih_vs_V0'] * 100:+.3f} pp, galat baku selisih "
              f"{r['sem_selisih'] * 100:.3f} pp, CI95 "
              f"[{r['ci95_t_low'] * 100:+.3f}, {r['ci95_t_high'] * 100:+.3f}] pp, "
              f"{'mengecualikan nol' if r['mengecualikan_nol'] else 'memuat nol'}, "
              f"{r['parameter']:,} parameter.")
    else:
        A("S1 Tahap 0 belum dijalankan; level faktor arsitektur masih memakai V0 "
          "sebagai konfigurasi dasar. [t_pendahuluan.csv]")

    ablasi = []
    for lengan in ("tf_tape", "tf_fit"):
        a = _cari(s, lengan, "resnet8")
        bkeras = _cari(s, lengan, "resnet8", tahap="B", bn="keras_default")
        if a and bkeras and a["n"] and bkeras["n"]:
            ablasi.append((lengan, a, bkeras))
    if ablasi:
        for lengan, a, bk in ablasi:
            A(f"S2 Ablasi BatchNorm pada ResNet-8, {LENGAN_LABEL[lengan]}: dengan BN "
              f"disamakan akurasi {a['test_accuracy']['mean'] * 100:.3f}% "
              f"(CV error {a['cv']['cv_error'] * 100:.2f}%), dengan BN bawaan Keras "
              f"{bk['test_accuracy']['mean'] * 100:.3f}% (CV error "
              f"{bk['cv']['cv_error'] * 100:.2f}%). [t_ablasi_bn.csv, g_ablasi_bn.png]")
    else:
        A("S2 Tahap B (ablasi BatchNorm) belum dijalankan. [t_ablasi_bn.csv]")

    ada_c = any(k[3] == 32 for k in b.per_sel)
    if ada_c:
        A("S3 Faktor batch size dibandingkan pada batch 32 dan 128. Rasio waktu "
          "antar-lengan pada kedua batch tersedia di t_batchsize.csv dan "
          "g_batchsize.png. Rasio yang membesar pada batch kecil konsisten dengan "
          "ongkos tetap per langkah; sumber ongkos itu belum diukur langsung.")
    else:
        A("S3 Tahap C (batch 32) belum dijalankan. [t_batchsize.csv]")
    A("")

    # ---------------------------------------------------------------- BAB V
    A("## Jawaban ringkas tiap rumusan masalah (untuk BAB V)")
    A("")
    jawab = []
    for arch in ARCH_URUT:
        c = [(l, _cari(s, l, arch)) for l in LENGAN_URUT]
        c = [(l, x) for l, x in c if x and x["n"]]
        if c:
            terbaik = max(c, key=lambda t: t[1]["test_accuracy"]["mean"])
            jawab.append(f"{ARCH_LABEL[arch]} tertinggi pada {LENGAN_LABEL[terbaik[0]]} "
                         f"({terbaik[1]['test_accuracy']['mean'] * 100:.3f}%)")
    A(f"**RM 1.** Dengan bobot awal, urutan data, gangguan, dan hiperparameter "
      f"yang terekspos disamakan (semantik Adam dan BatchNorm tetap bawaan "
      f"masing-masing framework), perbedaan rata-rata akurasi antar-lengan "
      f"berukuran pecahan poin persen. " + ("; ".join(jawab) + ". " if jawab else "")
      + "Selisih di bawah satu galat baku berarti tidak terdeteksi pada lima "
        "seed, bukan terbukti setara. Angka lengkap beserta CI95 ada di "
        "t_klasifikasi.csv.")
    A("")
    A("**RM 2.** Ketahanan terhadap degradasi dilaporkan sebagai drop absolut DAN "
      "retensi relatif untuk sembilan kondisi (tiga jenis x tiga tingkat) atas "
      "larik terdegradasi yang identik di semua lengan. Rinciannya di "
      "t_robustness.csv dan tiga berkas g_robustness_*.png.")
    A("")
    A("**RM 3.** Efisiensi komputasi dipisah menjadi waktu latih, waktu validasi, "
      "throughput batch 128, latensi batch 1 (p50/p95), memori allocator puncak "
      "(PyTorch allocated, TensorFlow in-use), dan jejak memori GPU proses dari "
      "nvidia-smi. Rinciannya di t_komputasi.csv.")
    A("")
    A("**Keterbatasan yang tetap berlaku.** Dataset tunggal (MNIST saja); satu "
      "unit GPU; satu realisasi data terdegradasi; jumlah epoch dipatok 15; "
      "versi CUDA/cuDNN kedua framework berbeda dan berimpit dengan faktor "
      "framework; TF32 tidak dikendalikan; Adam memakai semantik epsilon bawaan "
      "masing-masing framework (nilai sama, posisi dalam rumus berbeda); "
      "BatchNorm memperbarui varians berjalan secara berbeda (tak bias vs bias); "
      "kesesuaian numerik antar-framework hanya diverifikasi pada forward pass "
      "mode evaluasi; model.fit dipanggil 15 kali dengan epochs=1 di dalam "
      "wilayah terukur. Masker dropout CNN Custom dibangkitkan RNG masing-masing "
      "framework.")
    A("")

    path = os.path.join(out, "temuan.md")
    os.makedirs(out, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"  tulis {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hasil", default="results_v2")
    ap.add_argument("--keluar", default="analysis_v2")
    ap.add_argument("--hasil-lama", default="legacy/results/results")
    a = ap.parse_args()
    # analysis_v2/ adalah bukti rilis asli dan tidak boleh ditimpa.
    if os.path.realpath(a.keluar) == os.path.realpath("analysis_v2"):
        raise SystemExit("analysis_v2/ adalah rilis asli yang dipertahankan; "
                         "arahkan --keluar ke direktori lain "
                         "(misalnya analysis_revisions/<nama>/).")

    runs = muat(a.hasil)
    if not runs:
        raise SystemExit(f"Tidak ada berkas hasil di {a.hasil}/.")
    print(f"Memuat {len(runs)} berkas hasil dari {a.hasil}/")
    b = Basis(runs)
    os.makedirs(a.keluar, exist_ok=True)

    print("Tabel:")
    tulis_long_csv(b, a.keluar)
    tabel_klasifikasi(b, a.keluar)
    tabel_konsistensi(b, a.keluar)
    tabel_robustness(b, a.keluar)
    tabel_komputasi(b, a.keluar)
    tabel_interaksi(b, a.keluar)
    pendahuluan = tabel_pendahuluan(b, a.keluar)
    tabel_topologi(a.keluar)
    tabel_ablasi_bn(b, a.keluar)
    tabel_batchsize(b, a.keluar)
    tabel_lengan_tf(b, a.keluar)
    tabel_stabilitas_bn(b, a.keluar)
    tabel_lingkungan(b.semua, a.keluar)
    tabel_lampiran_lr(a.keluar, a.hasil_lama)

    print("Gambar:")
    gambar_interaksi(b, a.keluar, "test_accuracy", "Akurasi data uji (%)",
                     "g_interaksi_akurasi.png", skala=100.0)
    gambar_interaksi(b, a.keluar, "train_median_epoch_s",
                     "Waktu latih per epoch (detik)", "g_interaksi_waktu.png")
    gambar_interaksi(b, a.keluar, "mem_allocator_mb",
                     "Memori allocator puncak (MB)\nPT allocated / TF in-use",
                     "g_interaksi_memori_allocator.png")
    gambar_interaksi(b, a.keluar, "mem_perangkat_mb",
                     "Jejak memori GPU proses (MB)\nnvidia-smi, termasuk konteks CUDA",
                     "g_interaksi_memori_perangkat.png")
    gambar_boxplot(b, a.keluar)
    gambar_kurva_belajar(b, a.keluar)
    gambar_robustness(b, a.keluar)
    gambar_confusion(b, a.keluar)
    gambar_flops_vs_rasio(b, a.keluar)
    gambar_ablasi_bn(b, a.keluar)
    gambar_stabilitas_bn(b, a.keluar)
    gambar_batchsize(b, a.keluar)
    gambar_termal(a.hasil, a.keluar)

    print("Ringkasan:")
    s = bangun_summary(b, pendahuluan)
    with open(os.path.join(a.keluar, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    print(f"  tulis {os.path.join(a.keluar, 'summary.json')}")
    tulis_temuan(b, s, a.keluar)
    print("Selesai.")


if __name__ == "__main__":
    main()
