"""demo.tools.export_architectures — perluasan A3/A4 untuk tab Banding Arsitektur demo.

    /home/reubinars/miniconda3/envs/torch-env/bin/python -m demo.tools.export_architectures

Prasyarat (Langkah A2 untuk arsitektur pembanding, keduanya harus LULUS):

    python3 -m demo.tools.retrain --arch lenet5  --seed 4 --keluar demo_export/banding_arsitektur
    python3 -m demo.tools.retrain --arch resnet8 --seed 5 --keluar demo_export/banding_arsitektur

Seed dipilih dengan aturan yang sama dengan CNN Custom (seed 2): seed yang
akurasi ujinya paling dekat ke median sel di KEDUA lengan (pt_loop, tf_fit).

Pemeriksaannya sama dengan demo.tools.export_custom: bobot = model skripsi, akurasi ONNX
= akurasi skripsi, prediksi ONNX = graf PyTorch (10.000/10.000), selisih logit
< 1e-4, dan untuk bobot hasil latih TensorFlow: prediksi ONNX = Keras asli.

Seluruh keluaran ditulis ke demo_export/banding_arsitektur/. Berkas paket CNN
Custom di demo_export/ tidak disentuh. Kode keluar bukan nol kalau satu saja
pemeriksaan gagal.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

import common.data as data_mod
from common.arch import describe
from common.data import _load_idx_images, _load_idx_labels, _resolve_mnist_raw_dir
from demo.tools.export_custom import ENVS, N_GOLDEN, SUMBER, TOL_LOGIT, Laporan, ke_nchw, sha256, softmax
from torch_side.models import build_model, load_npz

AKAR = str(Path(__file__).resolve().parents[2])
SEED = {"lenet5": 4, "resnet8": 5}
NAMA = {"custom": "CNN Custom V0", "lenet5": "LeNet-5", "resnet8": "ResNet-8"}


def prediksi_keras_asli(arch: str, bobot: str, keluar: str, gpu: bool = False,
                        tf32: bool = True) -> np.ndarray:
    """Probabilitas Keras asli. Bawaan: CPU (FP32), sama dengan demo.tools.export_custom."""
    tmp = os.path.join(keluar, f"_keras_asli_{arch}.npz")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0" if gpu else "")
    if not tf32:
        env["NVIDIA_TF32_OVERRIDE"] = "0"
    p = subprocess.run([ENVS["tf"], "-m", "tf_side.prediksi_uji", "--arch", arch,
                        "--bobot", bobot, "--out", tmp] + (["--gpu-deterministik"] if gpu else []),
                       cwd=AKAR, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        print(p.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"GALAT: prediksi Keras asli {arch} gagal.")
    probs = np.load(tmp)["probs"]
    os.remove(tmp)
    return probs


def ekspor_satu(arch: str, sumber: str, keluar: str, x_nchw: np.ndarray,
                y: np.ndarray, lap: Laporan):
    import onnxruntime as ort

    seed, lengan = SEED[arch], SUMBER[sumber]
    tag = f"[{arch}/{sumber}]"
    bobot = os.path.join(keluar, f"bobot_{arch}_{sumber}.npz")
    berkas_skripsi = f"results_v2/mnist_{lengan}_{arch}_base_128_matched_{seed}.json"
    akurasi_skripsi = json.load(open(os.path.join(AKAR, berkas_skripsi)))["final"]["test"]["accuracy"]

    print(f"\n=== {NAMA[arch]} — bobot hasil latih lengan {lengan}, seed {seed} ===")
    model = build_model(arch, "V0", 32)
    info = load_npz(model, arch, "V0", bobot)
    lap.cek(f"{tag} seed bobot = {seed}", info["meta"]["seed"] == seed,
            f"seed di berkas {info['meta']['seed']}")
    lap.cek(f"{tag} bobot = model skripsi (akurasi tersimpan)",
            info["meta"]["akurasi_uji"] == akurasi_skripsi,
            f"{info['meta']['akurasi_uji'] * 100:.2f}% lawan {akurasi_skripsi * 100:.2f}%")

    # BatchNorm (ResNet-8) HARUS memakai statistik berjalan, bukan statistik batch.
    model.eval()
    with torch.no_grad():
        logit_torch = np.concatenate([model(torch.from_numpy(x_nchw[i:i + 500])).numpy()
                                      for i in range(0, len(x_nchw), 500)])

    onnx_path = os.path.join(keluar, f"model_{arch}_{sumber}.onnx")
    torch.onnx.export(
        model, torch.zeros(1, 1, 32, 32), onnx_path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    sesi = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    logit_onnx = np.concatenate([sesi.run(["logits"], {"input": x_nchw[i:i + 500]})[0]
                                 for i in range(0, len(x_nchw), 500)])

    pred_onnx, pred_torch = logit_onnx.argmax(1), logit_torch.argmax(1)
    akurasi_onnx = float((pred_onnx == y).mean())
    d_logit = float(np.abs(logit_onnx - logit_torch).max())
    catatan_akurasi = None
    if akurasi_onnx == akurasi_skripsi or sumber != "tensorflow":
        lap.cek(f"{tag} akurasi ONNX = akurasi skripsi", akurasi_onnx == akurasi_skripsi,
                f"{akurasi_onnx * 100:.2f}% lawan {akurasi_skripsi * 100:.2f}%")
    else:
        # TensorFlow di GPU Ampere memakai TF32 secara bawaan, sehingga evaluasi
        # skripsi (GPU) dapat berbeda pada citra yang hampir seri dari evaluasi
        # FP32 (ONNX/CPU). Selisih ini hanya diterima kalau terbukti dua arah, di GPU
        # dengan op determinism seperti pelatihan: Keras GPU+TF32 = angka skripsi,
        # dan Keras GPU FP32 penuh = ONNX persis.
        p_tf32 = prediksi_keras_asli(arch, bobot, keluar, gpu=True, tf32=True).argmax(1)
        p_fp32 = prediksi_keras_asli(arch, bobot, keluar, gpu=True, tf32=False).argmax(1)
        acc_tf32 = float((p_tf32 == y).mean())
        beda = np.flatnonzero(p_tf32 != pred_onnx)
        ok = acc_tf32 == akurasi_skripsi and bool((p_fp32 == pred_onnx).all())
        catatan_akurasi = (f"Akurasi skripsi {akurasi_skripsi * 100:.2f}% diukur di GPU dengan TF32 "
                           f"(bawaan TensorFlow); evaluasi FP32 penuh (ONNX, Keras CPU, Keras GPU tanpa "
                           f"TF32) memberi {akurasi_onnx * 100:.2f}%. Berbeda prediksi pada citra "
                           f"{', '.join(f'#{i}' for i in beda)}.")
        lap.cek(f"{tag} akurasi ONNX = akurasi skripsi, atau selisih terbukti efek TF32", ok,
                f"ONNX {akurasi_onnx * 100:.2f}%, Keras GPU+TF32 {acc_tf32 * 100:.2f}%, "
                f"Keras GPU FP32 = ONNX {int((p_fp32 == pred_onnx).sum())}/{len(y)}; "
                f"beda pada citra {', '.join(f'#{i}' for i in beda)}")
    lap.cek(f"{tag} prediksi ONNX = graf PyTorch", bool((pred_onnx == pred_torch).all()),
            f"{int((pred_onnx == pred_torch).sum())}/{len(y)} sama")
    lap.cek(f"{tag} maks |selisih logit| ONNX - PyTorch < {TOL_LOGIT:g}",
            d_logit < TOL_LOGIT, f"{d_logit:.2e}")

    if sumber == "tensorflow":
        probs_keras = prediksi_keras_asli(arch, bobot, keluar)
        pred_keras = probs_keras.argmax(1)
        d_prob = float(np.abs(softmax(logit_onnx) - probs_keras).max())
        lap.cek(f"{tag} prediksi ONNX = Keras asli", bool((pred_onnx == pred_keras).all()),
                f"{int((pred_onnx == pred_keras).sum())}/{len(y)} sama")
        lap.cek(f"{tag} maks |selisih probabilitas| ONNX - Keras < 1e-5",
                d_prob < 1e-5, f"{d_prob:.2e}")

    return {
        "berkas": os.path.basename(onnx_path), "sha256": sha256(onnx_path),
        "ukuran_byte": os.path.getsize(onnx_path), "seed": seed,
        "lengan_sumber": lengan, "akurasi_uji": akurasi_onnx,
        "akurasi_skripsi": akurasi_skripsi, "catatan_akurasi": catatan_akurasi,
        "salah_klasifikasi": int((pred_onnx != y).sum()),
        "checksum_bobot": info["checksum"], "init_checksum": info["meta"]["init_checksum"],
        "berkas_hasil_skripsi": berkas_skripsi,
    }, logit_onnx


def robustness_penelitian() -> dict:
    """Median robustness ketiga arsitektur, dari analysis_v2 — bukan diketik."""
    keluar: dict = {}
    with open(os.path.join(AKAR, "analysis_v2", "t_robustness.csv")) as f:
        for r in csv.DictReader(f):
            if r["tahap"] != "A" or r["batch"] != "128" or r["kondisi_bn"] != "matched":
                continue
            keluar.setdefault(r["arsitektur"], {}).setdefault(r["lengan"], {})[r["kondisi"]] = {
                "akurasi_median": float(r["accuracy_median"]),
                "retensi_median": float(r["retensi_relatif_median"])}
    return keluar


def tulis_laporan(path: str, lap: Laporan, manifest: dict) -> None:
    L = ["# Laporan ekspor model pembanding arsitektur", "",
         f"Dibangkitkan `demo.tools.export_architectures` pada {manifest['dibuat_pada']}.", "",
         "Seed dipilih paling dekat ke median sel di kedua lengan: "
         + ", ".join(f"{NAMA[a]} seed {s}" for a, s in SEED.items()) + ".", "",
         "| Hasil | Pemeriksaan | Rincian |", "|---|---|---|"]
    L += [f"| {'LULUS' if ok else '**GAGAL**'} | {n} | {r} |" for n, ok, r in lap.baris]
    L += ["", f"**Kesimpulan: {'SELURUH PEMERIKSAAN LULUS' if lap.lulus else 'ADA YANG GAGAL'}**",
          "", "| Model | Seed | Akurasi uji | Salah klasifikasi | SHA-256 ONNX |", "|---|---|---|---|---|"]
    for arch, per_fw in manifest["model"].items():
        for fw, m in per_fw.items():
            L.append(f"| {NAMA[arch]} ({m['lengan_sumber']}) | {m['seed']} | {m['akurasi_uji'] * 100:.2f}% | "
                     f"{m['salah_klasifikasi']} / 10.000 | `{m['sha256'][:16]}…` |")
    catatan = [f"- **{NAMA[arch]} ({m['lengan_sumber']}):** {m['catatan_akurasi']}"
               for arch, per_fw in manifest["model"].items() for m in per_fw.values() if m["catatan_akurasi"]]
    if catatan:
        L += ["", "## Catatan akurasi", ""] + catatan
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keluar", default="demo_export/banding_arsitektur")
    a = ap.parse_args()
    keluar = os.path.join(AKAR, a.keluar)
    for arch in SEED:
        for s in SUMBER:
            if not os.path.exists(os.path.join(keluar, f"bobot_{arch}_{s}.npz")):
                raise SystemExit(f"GALAT: bobot_{arch}_{s}.npz belum ada. Jalankan "
                                 f"`python3 -m demo.tools.retrain --arch {arch} --seed {SEED[arch]} "
                                 f"--keluar {a.keluar}` lebih dahulu.")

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

    model_info: dict = {}
    logit: dict = {}
    for arch in SEED:
        for sumber in SUMBER:
            info, logit[f"{arch}_{sumber}"] = ekspor_satu(arch, sumber, keluar, x_nchw, y, lap)
            model_info.setdefault(arch, {})[sumber] = info

    pred = {k: v.argmax(1) for k, v in logit.items()}
    np.savez_compressed(
        os.path.join(keluar, "prediksi_banding.npz"), label=y,
        **{f"pred_{k}": v for k, v in pred.items()},
        **{f"probs_{k}": softmax(v).astype(np.float32) for k, v in logit.items()})
    np.savez(os.path.join(keluar, "golden_banding.npz"), masukan=x_nchw[:N_GOLDEN],
             **{f"logit_{k}": v[:N_GOLDEN].astype(np.float32) for k, v in logit.items()})
    lap.cek("seluruh model memuat 10.000 prediksi", all(len(p) == len(y) for p in pred.values()),
            f"{len(pred)} model")

    manifest = {
        "keterangan": "Model pembanding untuk tab Banding Arsitektur. Model utama (CNN Custom V0, "
                      "seed 2) tetap di ../manifest.json.",
        "aturan_seed": "akurasi uji paling dekat ke median sel di pt_loop dan tf_fit sekaligus",
        "seed": SEED,
        "parameter": {arch: describe(arch, "V0")["trainable_params"] for arch in SEED},
        "model": model_info,
        "robustness_penelitian": robustness_penelitian(),
        "masukan": {"nama": "input", "bentuk": [None, 1, 32, 32], "dtype": "float32",
                    "tata_letak": "NCHW"},
        "keluaran": {"nama": "logits", "jenis": "logit, BELUM softmax"},
        "onnx": {"opset": 17, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
        "versi": {"torch": torch.__version__, "numpy": np.__version__},
        "dibuat_pada": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "lulus_seluruh_pemeriksaan": lap.lulus,
    }
    with open(os.path.join(keluar, "manifest_banding.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    tulis_laporan(os.path.join(keluar, "LAPORAN-EKSPOR-BANDING.md"), lap, manifest)

    print("\n" + "=" * 74)
    print("EKSPOR BANDING ARSITEKTUR: " + ("LULUS" if lap.lulus else "GAGAL"))
    raise SystemExit(0 if lap.lulus else 1)


if __name__ == "__main__":
    main()
