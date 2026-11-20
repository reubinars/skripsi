"""demo.tools.export_custom — Langkah A3 dan A4 BRIEF-DEMO.md. Dijalankan di torch-env.

    /home/reubinars/miniconda3/envs/torch-env/bin/python -m demo.tools.export_custom

Prasyarat: `python3 -m demo.tools.retrain` sudah LULUS (Langkah A2), sehingga
demo_export/bobot_pytorch.npz dan bobot_tensorflow.npz ada dan terbukti
identik dengan model yang dilaporkan di skripsi.

Yang dikerjakan:
  A3  Kedua bobot dimuat ke graf CustomCNN PyTorch lewat pemetaan nama yang
      sudah diverifikasi, diekspor ke ONNX, lalu dibuktikan sepadan atas
      seluruh 10.000 citra uji: terhadap graf PyTorch, terhadap Keras asli
      (untuk bobot hasil latih TensorFlow), dan terhadap angka skripsi.
  A4  Paket serah-terima demo_export/ untuk proyek demo.

Kode keluar bukan nol kalau satu saja kriteria lulus gagal.
"""

import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

import common.corrupt as corrupt_mod
import common.data as data_mod
from common.arch import describe
from common.data import _load_idx_images, _load_idx_labels, _resolve_mnist_raw_dir
from torch_side.models import build_model, load_npz

AKAR = str(Path(__file__).resolve().parents[2])
ENVS = json.load(open(os.path.join(AKAR, "envs.json")))
SUMBER = {"pytorch": "pt_loop", "tensorflow": "tf_fit"}
TOL_LOGIT = 1e-4
N_GOLDEN = 32


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ke_nchw(x_nhwc: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x_nhwc.transpose(0, 3, 1, 2))


class Laporan:
    """Mencatat setiap pemeriksaan; dipakai untuk kode keluar dan LAPORAN-EKSPOR.md."""

    def __init__(self) -> None:
        self.baris = []
        self.lulus = True

    def cek(self, nama: str, ok: bool, rincian: str) -> None:
        self.lulus &= bool(ok)
        self.baris.append((nama, bool(ok), rincian))
        print(f"  {'LULUS' if ok else 'GAGAL':<6} {nama:<46} {rincian}", flush=True)


# --------------------------------------------------------------------------
# A3 — ekspor dan kesepadanan
# --------------------------------------------------------------------------
def prediksi_keras_asli(bobot: str, keluar: str) -> np.ndarray:
    tmp = os.path.join(keluar, "_keras_asli.npz")
    p = subprocess.run([ENVS["tf"], "-m", "tf_side.prediksi_uji", "--bobot", bobot,
                        "--out", tmp], cwd=AKAR, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stderr[-3000:], file=sys.stderr)
        raise SystemExit("GALAT: prediksi Keras asli gagal.")
    probs = np.load(tmp)["probs"]
    os.remove(tmp)
    return probs


def ekspor_satu(sumber: str, seed: int, keluar: str, x_nchw: np.ndarray,
                y: np.ndarray, lap: Laporan):
    import onnxruntime as ort

    lengan = SUMBER[sumber]
    bobot = os.path.join(keluar, f"bobot_{sumber}.npz")
    asli = json.load(open(os.path.join(
        AKAR, "results_v2", f"mnist_{lengan}_custom_V0_128_matched_{seed}.json")))
    akurasi_skripsi = asli["final"]["test"]["accuracy"]

    print(f"\n=== {sumber} (bobot hasil latih lengan {lengan}, seed {seed}) ===")
    model = build_model("custom", "V0", 32, dropout=True)
    info = load_npz(model, "custom", "V0", bobot)
    lap.cek(f"[{sumber}] seed bobot = {seed}", info["meta"]["seed"] == seed,
            f"seed di berkas {info['meta']['seed']}")
    lap.cek(f"[{sumber}] bobot = model skripsi (akurasi tersimpan)",
            info["meta"]["akurasi_uji"] == akurasi_skripsi,
            f"{info['meta']['akurasi_uji'] * 100:.2f}% lawan {akurasi_skripsi * 100:.2f}%")

    # Dropout HARUS mati sebelum ekspor.
    model.eval()
    with torch.no_grad():
        logit_torch = np.concatenate([model(torch.from_numpy(x_nchw[i:i + 500])).numpy()
                                      for i in range(0, len(x_nchw), 500)])

    onnx_path = os.path.join(keluar, f"model_{sumber}.onnx")
    torch.onnx.export(
        model, torch.zeros(1, 1, 32, 32), onnx_path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    sesi = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    logit_onnx = np.concatenate([sesi.run(["logits"], {"input": x_nchw[i:i + 500]})[0]
                                 for i in range(0, len(x_nchw), 500)])

    pred_onnx = logit_onnx.argmax(1)
    pred_torch = logit_torch.argmax(1)
    akurasi_onnx = float((pred_onnx == y).mean())
    d_logit = float(np.abs(logit_onnx - logit_torch).max())

    lap.cek(f"[{sumber}] akurasi ONNX = akurasi skripsi", akurasi_onnx == akurasi_skripsi,
            f"{akurasi_onnx * 100:.2f}% lawan {akurasi_skripsi * 100:.2f}%")
    lap.cek(f"[{sumber}] prediksi ONNX = graf PyTorch",
            bool((pred_onnx == pred_torch).all()),
            f"{int((pred_onnx == pred_torch).sum())}/{len(y)} sama")
    lap.cek(f"[{sumber}] maks |selisih logit| ONNX - PyTorch < {TOL_LOGIT:g}",
            d_logit < TOL_LOGIT, f"{d_logit:.2e}")

    if sumber == "tensorflow":
        # Inilah bukti bahwa bobot hasil latih TensorFlow yang dipindah ke graf
        # PyTorch tetap menghitung fungsi yang sama dengan model Keras aslinya.
        probs_keras = prediksi_keras_asli(bobot, keluar)
        pred_keras = probs_keras.argmax(1)
        d_prob = float(np.abs(softmax(logit_onnx) - probs_keras).max())
        lap.cek("[tensorflow] prediksi ONNX = Keras asli",
                bool((pred_onnx == pred_keras).all()),
                f"{int((pred_onnx == pred_keras).sum())}/{len(y)} sama")
        lap.cek("[tensorflow] maks |selisih probabilitas| ONNX - Keras < 1e-5",
                d_prob < 1e-5, f"{d_prob:.2e}")

    return {
        "berkas": os.path.basename(onnx_path), "sha256": sha256(onnx_path),
        "ukuran_byte": os.path.getsize(onnx_path),
        "lengan_sumber": lengan, "akurasi_uji": akurasi_onnx,
        "salah_klasifikasi": int((pred_onnx != y).sum()),
        "checksum_bobot": info["checksum"],
        "init_checksum": info["meta"]["init_checksum"],
        "berkas_hasil_skripsi": f"results_v2/mnist_{lengan}_custom_V0_128_matched_{seed}.json",
    }, logit_onnx


# --------------------------------------------------------------------------
# A4 — paket serah-terima
# --------------------------------------------------------------------------
def tulis_preprocess_ref(path: str) -> None:
    """Salinan VERBATIM fungsi prapemrosesan dan gangguan, diambil lewat inspect.

    Dengan inspect.getsource, kode yang ditulis ke paket adalah kode yang
    benar-benar dipakai pelatihan — bukan salinan tangan yang dapat bergeser.
    """
    bagian = [
        '"""preprocess_ref.py — salinan VERBATIM dari proyek skripsi.',
        "",
        "JANGAN diubah. Dibangkitkan otomatis oleh demo.tools.export_custom dengan",
        "inspect.getsource dari common/data.py dan common/corrupt.py.",
        "",
        "  pad_then_normalize : prapemrosesan yang IDENTIK dengan pelatihan",
        "  apply_corruption   : sembilan gangguan pada penelitian (RM 2)",
        "",
        "Hanya butuh numpy dan hashlib.",
        '"""',
        "",
        "import hashlib",
        "from typing import Tuple",
        "",
        "import numpy as np",
        "",
        "INPUT_SIZE = 32",
        f"GANGGUAN: Tuple[Tuple[str, float], ...] = {corrupt_mod.GANGGUAN!r}",
        "",
        "",
    ]
    for fn in (data_mod.pad_then_normalize, corrupt_mod.nama_kondisi,
               corrupt_mod._seed_gangguan, corrupt_mod.gaussian_kernel2d,
               corrupt_mod._blur, corrupt_mod.apply_corruption):
        bagian.append(inspect.getsource(fn))
        bagian.append("")
    with open(path, "w") as f:
        f.write("\n".join(bagian))


def uji_preprocess_mandiri(path: str, mentah: np.ndarray, harapan_nhwc: np.ndarray,
                          lap: Laporan) -> None:
    """Jalankan preprocess_ref.py di namespace kosong — tanpa akses ke repo ini."""
    ns: dict = {}
    exec(compile(open(path).read(), path, "exec"), ns)
    hasil = ns["pad_then_normalize"](mentah)
    lap.cek("preprocess_ref.py mandiri = pelatihan (bit demi bit)",
            hasil.dtype == harapan_nhwc.dtype and np.array_equal(hasil, harapan_nhwc),
            f"{len(mentah)} citra, bentuk {hasil.shape}")
    asli = corrupt_mod.apply_corruption(harapan_nhwc[:8], "salt_pepper", 0.2)
    salin = ns["apply_corruption"](harapan_nhwc[:8], "salt_pepper", 0.2)
    lap.cek("apply_corruption salinan = asli", np.array_equal(asli, salin),
            "salt & pepper 0,2 pada 8 citra")


def baca_csv(nama: str):
    with open(os.path.join(AKAR, "analysis_v2", nama)) as f:
        return list(csv.DictReader(f))


def hasil_skripsi() -> dict:
    """Angka penelitian untuk panel demo, dibaca dari analysis_v2 — bukan diketik."""
    f = lambda v: float(v) if v not in ("", None) else None
    klas = [r for r in baca_csv("t_klasifikasi.csv") if r["tahap"] == "A"]
    arsitektur = {}
    for r in klas:
        d = describe(r["arsitektur"], "V0")
        a = arsitektur.setdefault(r["arsitektur"], {
            "parameter": d["trainable_params"], "modul_berparameter": d["param_modules"],
            "flops_per_citra": d["flops_per_image"], "per_lengan": {}})
        a["per_lengan"][r["lengan"]] = {
            "akurasi_median": f(r["accuracy_median"]), "akurasi_mean": f(r["accuracy_mean"]),
            "akurasi_std": f(r["accuracy_std"]), "akurasi_ci_low": f(r["accuracy_ci_low"]),
            "akurasi_ci_high": f(r["accuracy_ci_high"]), "n": int(r["n"])}

    rob = {}
    for r in baca_csv("t_robustness.csv"):
        if r["tahap"] == "A" and r["arsitektur"] == "custom":
            rob.setdefault(r["lengan"], {})[r["kondisi"]] = {
                "jenis": r["jenis"], "severity": f(r["severity"]),
                "akurasi_median": f(r["accuracy_median"]),
                "retensi_median": f(r["retensi_relatif_median"]),
                "drop_median": f(r["drop_absolut_median"])}

    komp = {}
    for r in baca_csv("t_komputasi.csv"):
        if r["tahap"] == "A" and r["arsitektur"] == "custom":
            komp[r["lengan"]] = {
                "latensi_batch1_ms": f(r["latensi_batch1_ms_median"]),
                "throughput_citra_per_s": f(r["throughput_median"]),
                "waktu_latih_per_epoch_s": f(r["waktu_latih_epoch_median_median"]),
                "waktu_per_langkah_ms": f(r["waktu_per_langkah_ms_median"]),
                "memori_terpesan_mb": f(r["memori_terpesan_mb_median"])}

    return {
        "catatan": ("Angka PENELITIAN: Tahap A, 10 pengulangan per sel, GPU NVIDIA "
                    "GeForce RTX 3060 Laptop, framework asli. Tidak diukur oleh demo. "
                    "Statistik yang dipakai adalah median antar-pengulangan."),
        "sumber": ["analysis_v2/t_klasifikasi.csv", "analysis_v2/t_robustness.csv",
                   "analysis_v2/t_komputasi.csv"],
        "arsitektur": arsitektur,
        "robustness_cnn_custom": rob,
        "komputasi_cnn_custom": komp,
    }


def tulis_laporan(path: str, lap: Laporan, manifest: dict) -> None:
    L = ["# Laporan ekspor model demo", "",
         f"Dibangkitkan `demo.tools.export_custom` pada {manifest['dibuat_pada']}.", "",
         f"Model: CNN Custom V0, seed {manifest['seed']}, "
         f"{manifest['parameter']:,} parameter.", "",
         "| Hasil | Pemeriksaan | Rincian |", "|---|---|---|"]
    for nama, ok, rinci in lap.baris:
        L.append(f"| {'LULUS' if ok else '**GAGAL**'} | {nama} | {rinci} |")
    L += ["", f"**Kesimpulan: {'SELURUH PEMERIKSAAN LULUS' if lap.lulus else 'ADA YANG GAGAL'}**",
          "", "## Model", "",
          "| Sumber bobot | Akurasi uji | Salah klasifikasi | SHA-256 ONNX |",
          "|---|---|---|---|"]
    for k, m in manifest["model"].items():
        L.append(f"| {k} (lengan `{m['lengan_sumber']}`) | {m['akurasi_uji'] * 100:.2f}% | "
                 f"{m['salah_klasifikasi']} / 10.000 | `{m['sha256'][:16]}…` |")
    L += ["", f"Kedua model berbeda prediksi pada **{manifest['banding']['berbeda']}** "
              "dari 10.000 citra uji.", ""]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--keluar", default="demo_export")
    a = ap.parse_args()
    keluar = os.path.join(AKAR, a.keluar)
    for s in SUMBER:
        if not os.path.exists(os.path.join(keluar, f"bobot_{s}.npz")):
            raise SystemExit(f"GALAT: bobot_{s}.npz belum ada. Jalankan "
                             "`python3 -m demo.tools.retrain` (Langkah A2) lebih dahulu.")

    import onnx
    import onnxruntime as ort

    lap = Laporan()
    raw = _resolve_mnist_raw_dir(data_mod.DEFAULT_DATA_DIR)
    mentah = _load_idx_images(os.path.join(raw, "t10k-images-idx3-ubyte"))
    y = _load_idx_labels(os.path.join(raw, "t10k-labels-idx1-ubyte")).astype(np.int64)
    x_nhwc = data_mod.pad_then_normalize(mentah)
    x_nchw = ke_nchw(x_nhwc)
    lap.cek("data uji = data uji pelatihan (checksum)",
            data_mod.checksum(x_nhwc) == data_mod.checksum(data_mod.load_splits(seed=0)["x_test"]),
            data_mod.checksum(x_nhwc))

    print("A3 — ekspor ONNX dan kesepadanan", flush=True)
    model_info, logit = {}, {}
    for sumber in SUMBER:
        model_info[sumber], logit[sumber] = ekspor_satu(sumber, a.seed, keluar,
                                                         x_nchw, y, lap)

    print("\nA4 — paket serah-terima", flush=True)
    pred = {k: v.argmax(1) for k, v in logit.items()}
    berbeda = int((pred["pytorch"] != pred["tensorflow"]).sum())

    np.savez_compressed(os.path.join(keluar, "mnist_test.npz"), citra=mentah, label=y)
    np.savez_compressed(
        os.path.join(keluar, "prediksi_uji.npz"), label=y,
        pred_pytorch=pred["pytorch"], probs_pytorch=softmax(logit["pytorch"]).astype(np.float32),
        pred_tensorflow=pred["tensorflow"],
        probs_tensorflow=softmax(logit["tensorflow"]).astype(np.float32))
    np.savez(
        os.path.join(keluar, "golden.npz"),
        mentah=mentah[:N_GOLDEN], label=y[:N_GOLDEN],
        masukan=x_nchw[:N_GOLDEN],
        logit_pytorch=logit["pytorch"][:N_GOLDEN].astype(np.float32),
        logit_tensorflow=logit["tensorflow"][:N_GOLDEN].astype(np.float32))

    ref = os.path.join(keluar, "preprocess_ref.py")
    tulis_preprocess_ref(ref)
    uji_preprocess_mandiri(ref, mentah[:N_GOLDEN], x_nhwc[:N_GOLDEN], lap)

    with open(os.path.join(keluar, "hasil_skripsi.json"), "w") as f:
        json.dump(hasil_skripsi(), f, indent=1)
    shutil.copy(os.path.join(AKAR, "docs", "demo", "BRIEF-DEMO.md"), os.path.join(keluar, "BRIEF-DEMO.md"))

    manifest = {
        "arsitektur": "custom", "varian": "V0", "seed": a.seed,
        "parameter": describe("custom", "V0")["trainable_params"],
        "model": model_info,
        "banding": {"berbeda": berbeda, "dari": len(y)},
        "masukan": {"nama": "input", "bentuk": [None, 1, 32, 32], "dtype": "float32",
                    "rentang": [-1.0, 1.0], "latar": -1.0, "tata_letak": "NCHW"},
        "keluaran": {"nama": "logits", "jenis": "logit, BELUM softmax"},
        "prapemrosesan": [
            "citra uint8 28x28, digit putih di atas latar hitam",
            "pad_then_normalize (preprocess_ref.py): padding 28->32 dengan 0 pada "
            "skala mentah, lalu (x/255 - 0.5)/0.5",
            "transposisi NHWC -> NCHW"],
        "onnx": {"opset": 17, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
        "versi": {"torch": torch.__version__, "numpy": np.__version__},
        "dibuat_pada": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "lulus_seluruh_pemeriksaan": None,
    }
    lap.cek("kedua model memuat 10.000 prediksi", all(len(p) == len(y) for p in pred.values()),
            f"berbeda prediksi pada {berbeda} citra")
    manifest["lulus_seluruh_pemeriksaan"] = lap.lulus
    with open(os.path.join(keluar, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    tulis_laporan(os.path.join(keluar, "LAPORAN-EKSPOR.md"), lap, manifest)

    print("\n" + "=" * 74)
    print("LANGKAH A3-A4: " + ("LULUS" if lap.lulus else "GAGAL"))
    raise SystemExit(0 if lap.lulus else 1)


if __name__ == "__main__":
    main()
