"""verify/gates.py — kriteria lulus Langkah 3, 4, dan 5. HANYA stdlib.

    python verify/gates.py --step 3
    python verify/gates.py --step 4
    python verify/gates.py --step 5
    python verify/gates.py --step all

Skrip ini tidak mengimpor torch maupun tensorflow; ia memanggil ketiga lengan
sebagai subprocess, persis seperti run.py.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS = json.load(open(os.path.join(AKAR, "envs.json")))
LENGAN = {
    "pt_loop": (ENVS["torch"], "torch_side.run_one"),
    "tf_tape": (ENVS["tf"], "tf_side.run_one_tape"),
    "tf_fit": (ENVS["tf"], "tf_side.run_one_fit"),
}
ARSITEKTUR = ["lenet5", "custom", "resnet8"]
ATOL_LOSS = 1e-3
ATOL_DET = 1e-8


def jalankan(lengan, arch, out, epochs, seed=0, batch=128, bn="matched", extra=()):
    py, mod = LENGAN[lengan]
    cmd = [py, "-m", mod, "--arch", arch, "--seed", str(seed), "--batch", str(batch),
           "--bn", bn, "--dataset", "mnist", "--epochs", str(epochs),
           "--out", out, "--no-corrupt", "--no-latency", "--tahap", "gate", *extra]
    p = subprocess.run(cmd, cwd=AKAR, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-3000:])
        print(p.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"GAGAL menjalankan {lengan}/{arch}: kode {p.returncode}")
    with open(out) as f:
        return json.load(f)


def step3(tmp: str) -> bool:
    print("=" * 78)
    print("LANGKAH 3 — satu run pendek (1 epoch) di ketiga lengan, loss epoch "
          f"pertama harus berdekatan dalam {ATOL_LOSS:g}")
    print("=" * 78)
    print(f"{'arsitektur':<12}{'pt_loop':>12}{'tf_tape':>12}{'tf_fit':>12}"
          f"{'rentang':>12}  status")
    print("-" * 78)
    semua = True
    for arch in ARSITEKTUR:
        # Dropout dimatikan pada uji ini: masker dropout dibangkitkan RNG
        # masing-masing framework sehingga lintasan lossnya memang berbeda.
        extra = ("--disable-dropout",) if arch == "custom" else ()
        loss = {}
        for lengan in LENGAN:
            r = jalankan(lengan, arch, os.path.join(tmp, f"s3_{lengan}_{arch}.json"),
                         epochs=1, extra=extra)
            loss[lengan] = r["epoch_history"][0]["train_loss"]
        rentang = max(loss.values()) - min(loss.values())
        ok = rentang <= ATOL_LOSS
        semua &= ok
        print(f"{arch:<12}{loss['pt_loop']:>12.6f}{loss['tf_tape']:>12.6f}"
              f"{loss['tf_fit']:>12.6f}{rentang:>12.2e}  {'LULUS' if ok else 'GAGAL'}")
    print("-" * 78)
    print("Catatan: varian custom diuji dengan --disable-dropout karena masker "
          "dropout\n  dibangkitkan RNG masing-masing framework dan memang tidak "
          "dapat disamakan.")
    return semua


def step4(tmp: str) -> bool:
    print("=" * 78)
    print(f"LANGKAH 4 — determinisme: dua run seed identik, toleransi {ATOL_DET:g}")
    print("=" * 78)
    print(f"{'lengan':<10}{'arsitektur':<12}{'|d akurasi|':>14}{'maks |d loss|':>16}"
          f"{'kurva sama':>12}  status")
    print("-" * 78)
    semua = True
    for lengan in LENGAN:
        for arch in ARSITEKTUR:
            a = jalankan(lengan, arch, os.path.join(tmp, f"s4a_{lengan}_{arch}.json"), 3)
            b = jalankan(lengan, arch, os.path.join(tmp, f"s4b_{lengan}_{arch}.json"), 3)
            d_acc = abs(a["final"]["test"]["accuracy"] - b["final"]["test"]["accuracy"])
            d_loss = max(abs(x["train_loss"] - y["train_loss"])
                         for x, y in zip(a["epoch_history"], b["epoch_history"]))
            d_val = max(abs(x["val_loss"] - y["val_loss"])
                        for x, y in zip(a["epoch_history"], b["epoch_history"]))
            ok = d_acc <= ATOL_DET and d_loss <= ATOL_DET and d_val <= ATOL_DET
            semua &= ok
            print(f"{lengan:<10}{arch:<12}{d_acc:>14.2e}{d_loss:>16.2e}"
                  f"{'ya' if d_val <= ATOL_DET else 'tidak':>12}  "
                  f"{'LULUS' if ok else 'GAGAL'}")
    return semua


def step5() -> bool:
    print("=" * 78)
    print("LANGKAH 5 — checksum larik terdegradasi harus sama di ketiga lengan")
    print("=" * 78)
    keluaran = {}
    for lengan, (py, mod) in LENGAN.items():
        p = subprocess.run([py, "-m", mod, "--arch", "lenet5", "--seed", "0",
                            "--out", "/dev/null", "--print-corrupt-checksums"],
                           cwd=AKAR, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stderr[-2000:], file=sys.stderr)
            raise SystemExit(f"GAGAL mencetak checksum pada {lengan}")
        keluaran[lengan] = dict(
            baris.split() for baris in p.stdout.strip().splitlines() if len(baris.split()) == 2)
    kunci = sorted(keluaran["pt_loop"])
    print(f"{'kondisi':<24}{'pt_loop':<18}{'tf_tape':<18}{'tf_fit':<18}status")
    print("-" * 78)
    semua = True
    for k in kunci:
        v = [keluaran[l].get(k, "-") for l in LENGAN]
        ok = len(set(v)) == 1
        semua &= ok
        print(f"{k:<24}{v[0]:<18}{v[1]:<18}{v[2]:<18}{'sama' if ok else 'BEDA'}")
    return semua


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["3", "4", "5", "all"])
    a = ap.parse_args()
    hasil = {}
    with tempfile.TemporaryDirectory(prefix="gates_") as tmp:
        if a.step in ("3", "all"):
            hasil["Langkah 3"] = step3(tmp)
        if a.step in ("5", "all"):
            hasil["Langkah 5"] = step5()
        if a.step in ("4", "all"):
            hasil["Langkah 4"] = step4(tmp)
    print("\n" + "=" * 78)
    print("RINGKASAN GERBANG")
    for k, v in hasil.items():
        print(f"  {k}: {'LULUS' if v else 'GAGAL'}")
    raise SystemExit(0 if all(hasil.values()) else 1)


if __name__ == "__main__":
    main()
