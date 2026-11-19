"""run.py — penjadwal eksperimen. HANYA stdlib; tidak mengimpor framework apa pun.

    python run.py --stage 0        # eksperimen pendahuluan CNN Custom
    python run.py --stage A        # eksperimen utama
    python run.py --stage B        # ablasi BatchNorm
    python run.py --stage C        # faktor batch size
    python run.py --stage all
    python run.py --pilih-varian   # keputusan Tahap 0 saja

Sifat yang diminta Langkah 6:
  * menyelang-seling lengan supaya urutan eksekusi tidak terkonfound dengan
    kondisi termal (kekurangan 11),
  * jeda pendinginan 30 detik di antara run,
  * mencatat suhu dan clock sebelum dan sesudah tiap run,
  * dapat dilanjutkan: state di results_v2/_state.json, run yang sudah selesai
    dilewati tanpa diulang.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

AKAR = os.path.dirname(os.path.abspath(__file__))
HASIL_DIR = os.path.join(AKAR, "results_v2")
STATE = os.path.join(HASIL_DIR, "_state.json")
LOG = os.path.join(HASIL_DIR, "_scheduler.log")


def set_hasil_dir(path: str) -> None:
    """Ganti direktori keluaran (dipakai uji coba kecil supaya hasil sungguhan
    di results_v2/ tidak tercampur)."""
    global HASIL_DIR, STATE, LOG
    HASIL_DIR = os.path.abspath(path)
    STATE = os.path.join(HASIL_DIR, "_state.json")
    LOG = os.path.join(HASIL_DIR, "_scheduler.log")

ENVS = json.load(open(os.path.join(AKAR, "envs.json")))
MODUL = {
    "pt_loop": (ENVS["torch"], "torch_side.run_one"),
    "tf_tape": (ENVS["tf"], "tf_side.run_one_tape"),
    "tf_fit": (ENVS["tf"], "tf_side.run_one_fit"),
}
ARSITEKTUR = ["lenet5", "custom", "resnet8"]
VARIAN_CUSTOM = ["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7"]
VARIAN_TERPILIH_DEFAULT = "V0"


# --------------------------------------------------------------------------
# nvidia-smi
# --------------------------------------------------------------------------
def gpu_probe() -> Dict[str, Any]:
    try:
        keluar = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=temperature.gpu,clocks.current.sm,clocks.current.memory,"
             "utilization.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
        v = [x.strip() for x in keluar.strip().splitlines()[0].split(",")]
        return {"suhu": float(v[0]), "clock_sm": float(v[1]), "clock_mem": float(v[2]),
                "util": float(v[3]), "daya": float(v[4])}
    except Exception:
        return {}


def catat(pesan: str) -> None:
    baris = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {pesan}"
    print(baris, flush=True)
    os.makedirs(HASIL_DIR, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(baris + "\n")


# --------------------------------------------------------------------------
# Daftar pekerjaan
# --------------------------------------------------------------------------
def nama_berkas(j: Dict[str, Any]) -> str:
    v = j["variant"] if j["arch"] == "custom" else "base"
    ekor = f"_{j['tag']}" if j.get("tag") else ""
    return (f"{j['dataset']}_{j['lengan']}_{j['arch']}_{v}_{j['batch']}_"
            f"{j['bn']}_{j['seed']}{ekor}.json")


def pekerjaan(lengan, arch, seed, batch, bn, tahap, variant="V0", tag="",
              dataset="mnist", epochs=15, no_corrupt=False) -> Dict[str, Any]:
    j = {"lengan": lengan, "arch": arch, "seed": seed, "batch": batch, "bn": bn,
         "tahap": tahap, "variant": variant, "tag": tag, "dataset": dataset,
         "epochs": epochs, "no_corrupt": no_corrupt}
    j["id"] = nama_berkas(j)
    return j


def selang_seling(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Susun ulang supaya dua run berturut-turut tidak memakai lengan yang sama.

    Kalau semua run PyTorch dijalankan dalam satu blok dan semua TensorFlow di
    blok lain, selisih waktu yang terukur bercampur dengan pemanasan GPU.
    """
    ember: Dict[str, List[Dict[str, Any]]] = {}
    for j in jobs:
        ember.setdefault(j["lengan"], []).append(j)
    keluar: List[Dict[str, Any]] = []
    while any(ember.values()):
        for lengan in list(ember):
            if ember[lengan]:
                kandidat = ember[lengan].pop(0)
                keluar.append(kandidat)
    return keluar


def daftar_tahap(tahap: str, ulang: Optional[int] = None,
                 varian_terpilih: str = VARIAN_TERPILIH_DEFAULT,
                 epochs: int = 15) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []

    if tahap == "0":
        # Batch 128, 8 varian CNN Custom, dua lengan, 5 pengulangan.
        n = ulang or 5
        for seed in range(n):
            for v in VARIAN_CUSTOM:
                for lengan in ("pt_loop", "tf_fit"):
                    # Tag "tahap0" wajib: tanpanya berkas (custom, V0, 128,
                    # matched) Tahap 0 akan bertabrakan dengan berkas Tahap A
                    # yang namanya persis sama.
                    jobs.append(pekerjaan(lengan, "custom", seed, 128, "matched", "0",
                                          variant=v, tag="tahap0", epochs=epochs,
                                          no_corrupt=True))

    elif tahap == "A":
        n = ulang or 10
        for seed in range(n):
            for arch in ARSITEKTUR:
                for lengan in MODUL:
                    jobs.append(pekerjaan(lengan, arch, seed, 128, "matched", "A",
                                          variant=varian_terpilih, epochs=epochs))
        # Uji determinisme: satu pasangan tambahan berseed sama per sel.
        for arch in ARSITEKTUR:
            for lengan in MODUL:
                jobs.append(pekerjaan(lengan, arch, 0, 128, "matched", "A",
                                      variant=varian_terpilih, tag="det",
                                      epochs=epochs, no_corrupt=True))

    elif tahap == "B":
        # Ablasi BN: hanya lengan TensorFlow. Sisi PyTorch identik dengan Tahap A
        # karena nilai bawaannya memang sudah dipakai di sana.
        n = ulang or 10
        for seed in range(n):
            for lengan in ("tf_tape", "tf_fit"):
                jobs.append(pekerjaan(lengan, "resnet8", seed, 128, "keras_default", "B",
                                      epochs=epochs))

    elif tahap == "C":
        n = ulang or 5
        for seed in range(n):
            for arch in ARSITEKTUR:
                for lengan in MODUL:
                    jobs.append(pekerjaan(lengan, arch, seed, 32, "matched", "C",
                                          variant=varian_terpilih, epochs=epochs))
    else:
        raise ValueError(f"Tahap tidak dikenal: {tahap}")

    return selang_seling(jobs)


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
def muat_state() -> Dict[str, Any]:
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {"selesai": {}, "gagal": {}, "mulai": time.time()}


def simpan_state(s: Dict[str, Any]) -> None:
    os.makedirs(HASIL_DIR, exist_ok=True)
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(s, f, indent=1)
    os.replace(tmp, STATE)


def sudah_selesai(s: Dict[str, Any], j: Dict[str, Any]) -> bool:
    return j["id"] in s["selesai"] and os.path.exists(os.path.join(HASIL_DIR, j["id"]))


# --------------------------------------------------------------------------
# Eksekusi
# --------------------------------------------------------------------------
def jalankan(j: Dict[str, Any], cooldown: int, timeout: int) -> Dict[str, Any]:
    py, mod = MODUL[j["lengan"]]
    out = os.path.join(HASIL_DIR, j["id"])
    cmd = [py, "-m", mod, "--arch", j["arch"], "--variant", j["variant"],
           "--seed", str(j["seed"]), "--batch", str(j["batch"]), "--bn", j["bn"],
           "--dataset", j["dataset"], "--epochs", str(j["epochs"]),
           "--tahap", j["tahap"], "--out", out]
    if j.get("tag"):
        cmd += ["--tag", j["tag"]]
    if j.get("no_corrupt"):
        cmd.append("--no-corrupt")

    sebelum = gpu_probe()
    catat(f"MULAI  {j['id']}  suhu={sebelum.get('suhu')}C "
          f"clock_sm={sebelum.get('clock_sm')}MHz")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=AKAR, capture_output=True, text=True, timeout=timeout)
    durasi = time.perf_counter() - t0
    sesudah = gpu_probe()

    rekaman = {"id": j["id"], "lengan": j["lengan"], "arch": j["arch"],
               "variant": j["variant"], "seed": j["seed"], "batch": j["batch"],
               "bn": j["bn"], "tahap": j["tahap"], "tag": j.get("tag", ""),
               "durasi_s": durasi, "kode": p.returncode,
               "gpu_sebelum": sebelum, "gpu_sesudah": sesudah,
               "selesai_pada": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if p.returncode != 0:
        rekaman["stderr"] = p.stderr[-4000:]
        catat(f"GAGAL  {j['id']}  kode {p.returncode}")
        for baris in p.stderr.strip().splitlines()[-8:]:
            catat(f"       | {baris}")
    else:
        ekor = [b for b in p.stdout.strip().splitlines() if b.strip()][-5:]
        catat(f"SELESAI {j['id']}  {durasi:.1f}s  suhu={sesudah.get('suhu')}C")
        for baris in ekor:
            catat(f"       | {baris.strip()}")
    if cooldown > 0:
        time.sleep(cooldown)
    return rekaman


def jalankan_tahap(tahap: str, args) -> int:
    jobs = daftar_tahap(tahap, args.ulang, args.varian, args.epochs)
    s = muat_state()
    sisa = [j for j in jobs if not sudah_selesai(s, j)]
    catat(f"TAHAP {tahap}: {len(jobs)} run, {len(jobs) - len(sisa)} sudah selesai, "
          f"{len(sisa)} akan dijalankan")
    if args.dry_run:
        for j in sisa:
            print("   ", j["id"])
        return 0

    gagal = 0
    for i, j in enumerate(sisa, 1):
        catat(f"[{i}/{len(sisa)}] tahap {tahap}")
        try:
            r = jalankan(j, args.cooldown, args.timeout)
        except subprocess.TimeoutExpired:
            catat(f"GAGAL  {j['id']}  melewati batas waktu {args.timeout}s")
            s = muat_state()
            s["gagal"][j["id"]] = {"alasan": "timeout"}
            simpan_state(s)
            gagal += 1
            continue
        s = muat_state()
        if r["kode"] == 0:
            s["selesai"][j["id"]] = r
            s["gagal"].pop(j["id"], None)
        else:
            s["gagal"][j["id"]] = r
            gagal += 1
        simpan_state(s)
    catat(f"TAHAP {tahap} selesai. Gagal: {gagal}")
    return gagal


# --------------------------------------------------------------------------
# Pemilihan varian CNN Custom (Tahap 0)
# --------------------------------------------------------------------------
# t kritis dua sisi pada alpha 0,05. Ditulis eksplisit karena run.py hanya
# boleh memakai stdlib, dan stdlib tidak menyediakan distribusi t.
T_KRITIS_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
               7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
               13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
               19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
               25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def t_kritis(df: int) -> float:
    return T_KRITIS_95.get(df, 1.960 if df > 30 else float("inf"))


def ci95_selisih(d: List[float]) -> Tuple[float, float, float, float]:
    """Selang kepercayaan 95% selisih rata-rata berpasangan (uji-t).

    Dipakai sebagai ATURAN KEPUTUSAN pemilihan varian, jadi sengaja memakai
    rumus tertutup: hasilnya sama persis setiap kali dijalankan, tanpa
    bergantung aliran acak bootstrap. analyze.py melaporkan CI bootstrap di
    sebelahnya sebagai pemeriksaan silang.
    """
    n = len(d)
    if n < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    m = statistics.fmean(d)
    sem = statistics.stdev(d) / (n ** 0.5)
    lebar = t_kritis(n - 1) * sem
    return m, sem, m - lebar, m + lebar


def pilih_varian(cetak: bool = True) -> Dict[str, Any]:
    """Aturan mempertahankan konfigurasi dasar, memakai akurasi VALIDASI.

    V0 adalah konfigurasi dasar dan V1-V7 adalah perubahan satu faktor
    terhadapnya. V0 dipertahankan kecuali ada varian yang **selang kepercayaan
    95% selisih akurasi validasinya mengecualikan nol**.

    Ambang ini lebih ketat daripada rumusan awal "melampaui galat baku
    selisih". Ambang lama setara selang kepercayaan sekitar 68%: dengan delapan
    varian diuji, sekitar satu varian diharapkan melampauinya murni karena
    kebetulan. Kolom aturan lama tetap dilaporkan supaya keduanya terlihat.

    Aturan "struktur paling sederhana" sengaja TIDAK dipakai: aturan itu akan
    memilih V1 dengan 153.674 parameter, bukan V0 dengan 315.146.
    """
    per_varian: Dict[str, Dict[str, float]] = {}
    for berkas in sorted(os.listdir(HASIL_DIR)) if os.path.isdir(HASIL_DIR) else []:
        if not berkas.endswith(".json") or berkas.startswith("_"):
            continue
        with open(os.path.join(HASIL_DIR, berkas)) as f:
            r = json.load(f)
        if r.get("tahap") != "0" or r["arch"] != "custom":
            continue
        per_varian.setdefault(r["variant"], {})[f"{r['lengan']}|{r['seed']}"] = \
            r["final"]["val"]["accuracy"]

    if "V0" not in per_varian:
        return {"terpilih": VARIAN_TERPILIH_DEFAULT, "alasan": "Tahap 0 belum ada",
                "tabel": {}}

    dasar = per_varian["V0"]
    tabel: Dict[str, Any] = {}
    for v, nilai in sorted(per_varian.items()):
        kunci = sorted(set(nilai) & set(dasar))
        d = [nilai[k] - dasar[k] for k in kunci]
        rata = statistics.fmean(nilai.values())
        if v == "V0" or len(d) < 2:
            tabel[v] = {"akurasi_val_rata": rata, "n": len(nilai),
                        "selisih_vs_V0": 0.0 if v == "V0" else
                        (statistics.fmean(d) if d else float("nan")),
                        "sem_selisih": float("nan"), "ci_low": float("nan"),
                        "ci_high": float("nan"), "melampaui_ci95": False,
                        "melampaui_galat_baku": False}
            continue
        m, sem, lo, hi = ci95_selisih(d)
        tabel[v] = {"akurasi_val_rata": rata, "n": len(nilai), "selisih_vs_V0": m,
                    "sem_selisih": sem, "ci_low": lo, "ci_high": hi,
                    "melampaui_ci95": bool(lo > 0.0),
                    "melampaui_galat_baku": bool(m > sem)}

    kandidat = [v for v, t in tabel.items() if v != "V0" and t["melampaui_ci95"]]
    terpilih = (max(kandidat, key=lambda v: tabel[v]["selisih_vs_V0"])
                if kandidat else "V0")
    hasil = {"terpilih": terpilih, "kandidat": kandidat, "tabel": tabel,
             "aturan": "pertahankan V0 kecuali selang kepercayaan 95% selisih "
                       "akurasi validasi mengecualikan nol"}
    if cetak:
        print(f"{'varian':<8}{'akurasi val':>13}{'selisih vs V0':>15}{'galat baku':>12}"
              f"{'CI95 bawah':>12}{'CI95 atas':>11}{'CI95>0':>8}{'>1 GB':>7}{'n':>4}")
        print("-" * 90)
        for v, t in tabel.items():
            print(f"{v:<8}{t['akurasi_val_rata']:>13.6f}{t['selisih_vs_V0']:>15.6f}"
                  f"{t['sem_selisih']:>12.6f}{t['ci_low']:>12.6f}{t['ci_high']:>11.6f}"
                  f"{'ya' if t['melampaui_ci95'] else 'tidak':>8}"
                  f"{'ya' if t['melampaui_galat_baku'] else 'tidak':>7}{t['n']:>4}")
        print("-" * 90)
        print("Aturan keputusan: selang kepercayaan 95% selisih akurasi validasi "
              "harus mengecualikan nol.")
        print(f"Varian terpilih: {terpilih}"
              + ("" if terpilih == "V0" else
                 "  <-- BUKAN V0. Berhenti dan laporkan sebelum menjalankan Tahap A."))
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=None, help="0, A, B, C, atau all")
    ap.add_argument("--ulang", type=int, default=None, help="jumlah pengulangan (seed)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--cooldown", type=int, default=30, help="jeda pendinginan, detik")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--varian", default=None, help="varian CNN Custom untuk Tahap A/C")
    ap.add_argument("--hasil-dir", default=None,
                    help="direktori keluaran; bawaan results_v2/")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pilih-varian", action="store_true")
    ap.add_argument("--abaikan-pilihan", action="store_true",
                    help="lanjutkan Tahap A walau Tahap 0 memilih varian selain V0")
    a = ap.parse_args()

    if a.hasil_dir:
        set_hasil_dir(a.hasil_dir)

    if a.pilih_varian:
        pilih_varian()
        return
    if not a.stage:
        ap.error("--stage wajib diisi (0, A, B, C, atau all)")

    os.makedirs(HASIL_DIR, exist_ok=True)
    tahapan = ["0", "A", "B", "C"] if a.stage == "all" else [a.stage]

    if a.varian is None:
        keputusan = pilih_varian(cetak=False)
        a.varian = keputusan["terpilih"]
        if any(t in tahapan for t in ("A", "C")) and a.varian != "V0":
            catat(f"BERHENTI: Tahap 0 memilih {a.varian}, bukan V0. "
                  "Seluruh naskah menyebut V0, jadi keputusan ini harus dilaporkan "
                  "lebih dahulu. Jalankan `python run.py --pilih-varian` untuk "
                  "tabelnya, lalu ulangi dengan --abaikan-pilihan atau --varian.")
            if not a.abaikan_pilihan:
                raise SystemExit(2)

    total_gagal = 0
    for t in tahapan:
        total_gagal += jalankan_tahap(t, a)
    catat(f"SELURUH TAHAP SELESAI. Total gagal: {total_gagal}")
    raise SystemExit(1 if total_gagal else 0)


if __name__ == "__main__":
    main()
