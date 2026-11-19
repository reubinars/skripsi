"""common/schema.py — bentuk baku berkas hasil, ditegakkan lewat assert.

Satu run pelatihan menghasilkan satu berkas JSON. Bentuknya sama persis untuk
ketiga lengan supaya analyze.py tidak perlu tahu lengan mana yang menulisnya.
"""

import json
import os
from typing import Any, Dict

VERSI_SKEMA = "v2.0"

LENGAN = ("pt_loop", "tf_tape", "tf_fit")
ARSITEKTUR = ("lenet5", "custom", "resnet8")
KONDISI_BN = ("matched", "keras_default")

# Kunci wajib pada tingkat teratas.
WAJIB = (
    "versi_skema", "lengan", "framework", "arch", "variant", "seed", "batch_size",
    "bn", "dataset", "epochs", "learning_rate", "input_size",
    "topologi", "init", "epoch_history", "final", "robustness",
    "waktu", "memori", "latensi", "lingkungan", "termal",
)

WAJIB_WAKTU = ("train_total_s", "val_total_s", "total_s",
               "train_per_epoch_s", "val_per_epoch_s")
WAJIB_MEMORI = ("peak_mb", "current_mb", "metrik_peak", "metrik_current")
WAJIB_LATENSI = ("throughput_img_per_s", "batch_throughput", "latency_ms_per_image",
                 "latency_p50_ms", "latency_p95_ms", "n_latency")
WAJIB_FINAL = ("val", "test")
WAJIB_METRIK = ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                "loss", "confusion_matrix", "n")


def _cek(kondisi: bool, pesan: str) -> None:
    if not kondisi:
        raise AssertionError(f"skema hasil: {pesan}")


def validate(hasil: Dict[str, Any]) -> Dict[str, Any]:
    for k in WAJIB:
        _cek(k in hasil, f"kunci '{k}' tidak ada")
    _cek(hasil["versi_skema"] == VERSI_SKEMA, "versi skema tidak cocok")
    _cek(hasil["lengan"] in LENGAN, f"lengan tidak dikenal: {hasil['lengan']}")
    _cek(hasil["arch"] in ARSITEKTUR, f"arsitektur tidak dikenal: {hasil['arch']}")
    _cek(hasil["bn"] in KONDISI_BN, f"kondisi BN tidak dikenal: {hasil['bn']}")

    for k in WAJIB_WAKTU:
        _cek(k in hasil["waktu"], f"waktu.{k} tidak ada")
    for k in WAJIB_MEMORI:
        _cek(k in hasil["memori"], f"memori.{k} tidak ada")
    for k in WAJIB_LATENSI:
        _cek(k in hasil["latensi"], f"latensi.{k} tidak ada")
    for k in WAJIB_FINAL:
        _cek(k in hasil["final"], f"final.{k} tidak ada")
        for m in WAJIB_METRIK:
            _cek(m in hasil["final"][k], f"final.{k}.{m} tidak ada")

    n_ep = len(hasil["epoch_history"])
    _cek(n_ep == hasil["epochs"], f"riwayat epoch {n_ep} != epochs {hasil['epochs']}")
    for i, e in enumerate(hasil["epoch_history"]):
        for m in ("epoch", "train_loss", "val_loss", "val_accuracy",
                  "train_time_s", "val_time_s"):
            _cek(m in e, f"epoch_history[{i}].{m} tidak ada")

    _cek(len(hasil["waktu"]["train_per_epoch_s"]) == n_ep, "panjang train_per_epoch_s")
    _cek("init_checksum" in hasil["init"], "init.init_checksum tidak ada")
    _cek(hasil["init"]["dimuat"] is True, "bobot awal kanonik tidak dimuat")
    return hasil


def write(path: str, hasil: Dict[str, Any]) -> str:
    validate(hasil)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(hasil, f, indent=1, sort_keys=False, default=_jsonable)
    os.replace(tmp, path)
    return path


def _jsonable(o: Any):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
    except Exception:
        pass
    raise TypeError(f"tidak dapat diserialkan: {type(o)}")


def read(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def nama_berkas(dataset: str, lengan: str, arch: str, variant: str, batch: int,
                bn: str, seed: int, tag: str = "") -> str:
    v = variant if arch == "custom" else "base"
    ekor = f"_{tag}" if tag else ""
    return f"{dataset}_{lengan}_{arch}_{v}_{batch}_{bn}_{seed}{ekor}.json"
