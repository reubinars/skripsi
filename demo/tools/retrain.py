"""demo.tools.retrain — Langkah A2 BRIEF-DEMO.md. HANYA stdlib.

Melatih ulang satu arsitektur (bawaan: CNN Custom V0) pada seed terpilih di lengan pt_loop dan tf_fit,
menyimpan bobot terlatihnya, lalu membuktikan bahwa model hasil latih ulang
SAMA PERSIS dengan model yang dilaporkan di skripsi.

    python3 -m demo.tools.retrain              # seed 2
    python3 -m demo.tools.retrain --seed 5
    python3 -m demo.tools.retrain --arch lenet5 --seed 4 --keluar demo_export/banding_arsitektur

Keluaran ditulis ke demo_export/. Tidak ada yang ditulis ke results_v2/.
Kode keluar bukan nol kalau satu saja pemeriksaan gagal.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

AKAR = str(Path(__file__).resolve().parents[2])
ENVS = json.load(open(os.path.join(AKAR, "envs.json")))
LENGAN = {"pytorch": ("pt_loop", ENVS["torch"], "torch_side.run_one"),
          "tensorflow": ("tf_fit", ENVS["tf"], "tf_side.run_one_fit")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--keluar", default="demo_export")
    ap.add_argument("--arch", default="custom", choices=["custom", "lenet5", "resnet8"])
    a = ap.parse_args()
    # Nama berkas CNN Custom dipertahankan seperti semula; arsitektur lain diberi awalan.
    varian = "V0" if a.arch == "custom" else "base"
    awalan = "" if a.arch == "custom" else f"{a.arch}_"
    nama_arch = {"custom": "CNN Custom V0", "lenet5": "LeNet-5", "resnet8": "ResNet-8"}[a.arch]

    keluar = os.path.join(AKAR, a.keluar)
    latih = os.path.join(keluar, "latih_ulang")
    os.makedirs(latih, exist_ok=True)
    semua_lulus = True

    for sumber, (lengan, py, mod) in LENGAN.items():
        asli = os.path.join(AKAR, "results_v2",
                            f"mnist_{lengan}_{a.arch}_{varian}_128_matched_{a.seed}.json")
        out = os.path.join(latih, f"{awalan}{lengan}_seed{a.seed}.json")
        bobot = os.path.join(keluar, f"bobot_{awalan}{sumber}.npz")
        if os.path.abspath(out).startswith(os.path.join(AKAR, "results_v2")):
            raise SystemExit("GALAT: keluaran tidak boleh ke results_v2/.")
        if not os.path.exists(asli):
            raise SystemExit(f"GALAT: hasil skripsi pembanding tidak ada: {asli}")

        print("=" * 74)
        print(f"Latih ulang {lengan} / {nama_arch} / seed {a.seed}")
        print("=" * 74, flush=True)
        p = subprocess.run(
            [py, "-m", mod, "--arch", a.arch, "--variant", "V0", "--seed", str(a.seed),
             "--batch", "128", "--bn", "matched", "--dataset", "mnist",
             "--tahap", "demo", "--out", out, "--save-model", bobot],
            cwd=AKAR, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout[-3000:])
            print(p.stderr[-3000:], file=sys.stderr)
            raise SystemExit(f"GALAT: pelatihan ulang {lengan} gagal (kode {p.returncode}).")

        r_asli = json.load(open(asli))
        r_baru = json.load(open(out))
        cek = [
            ("akurasi uji", r_asli["final"]["test"]["accuracy"],
             r_baru["final"]["test"]["accuracy"]),
            ("akurasi validasi", r_asli["final"]["val"]["accuracy"],
             r_baru["final"]["val"]["accuracy"]),
            ("checksum bobot awal", r_asli["init"]["init_checksum"],
             r_baru["init"]["init_checksum"]),
            ("confusion matrix uji", r_asli["final"]["test"]["confusion_matrix"],
             r_baru["final"]["test"]["confusion_matrix"]),
            ("kurva loss latih", [e["train_loss"] for e in r_asli["epoch_history"]],
             [e["train_loss"] for e in r_baru["epoch_history"]]),
        ]
        print(f"{'pemeriksaan':<24}{'skripsi':>18}{'latih ulang':>18}  status")
        print("-" * 74)
        for nama, x, y in cek:
            sama = x == y
            semua_lulus &= sama
            tampil = lambda v: (f"{v * 100:.2f}%" if isinstance(v, float)
                                else v if isinstance(v, str) else "(larik)")
            print(f"{nama:<24}{tampil(x):>18}{tampil(y):>18}  "
                  f"{'SAMA' if sama else 'BEDA'}")
        if not all(x == y for _, x, y in cek):
            d = max(abs(u - v) for u, v in zip(cek[4][1], cek[4][2]))
            print(f"  selisih maks kurva loss: {d:.3e}")
        print(f"bobot terlatih -> {os.path.relpath(bobot, AKAR)}\n", flush=True)

    print("=" * 74)
    if semua_lulus:
        print(f"LANGKAH A2: LULUS. Model hasil latih ulang seed {a.seed} identik dengan "
              "model yang dilaporkan di skripsi.")
        raise SystemExit(0)
    print("LANGKAH A2: GAGAL. Lingkungan sudah berubah sejak eksperimen. Jangan "
          "memakai model ini sambil menyebut angka skripsi; laporkan lebih dahulu.")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
