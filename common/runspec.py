"""common/runspec.py — bagian pelatihan yang tidak menyentuh framework.

HANYA numpy + stdlib. Isinya antarmuka baris perintah yang IDENTIK untuk
ketiga lengan, penyiapan data, dan perakitan berkas hasil. Yang tersisa di
masing-masing lengan hanyalah kode yang memang khas frameworknya.
"""

import argparse
import os
from typing import Any, Dict, List, Tuple

import numpy as np

from common import corrupt as corrupt_mod
from common.arch import describe
from common.data import (DEFAULT_DATA_DIR, INPUT_SIZE, batch_bounds, checksum,
                         epoch_order, load_splits)
from common.metrics import evaluate_predictions
from common.schema import VERSI_SKEMA

# Konstanta yang ditetapkan eksplisit di ketiga lengan (Bagian 2 dokumen kerja).
ADAM_EPS = 1e-7
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
LEARNING_RATE = 1e-3
EPOCHS = 15
EVAL_BATCH = 500          # batch evaluasi tetap, sama di ketiga lengan
WARMUP_TRAIN = 10
WARMUP_INFER = 10
LATENCY_N = 200           # citra untuk latensi batch 1
THROUGHPUT_BATCH = 128
DETERMINISM_ATOL = 1e-8


def build_argparser(lengan: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=f"Satu run pelatihan, lengan {lengan}")
    ap.add_argument("--arch", required=True, choices=["lenet5", "custom", "resnet8"])
    ap.add_argument("--variant", default="V0")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--bn", default="matched", choices=["matched", "keras_default"])
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--input-size", type=int, default=INPUT_SIZE)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tahap", default="A")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-corrupt", action="store_true",
                    help="lewati evaluasi robustness (dipakai Tahap 0)")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--disable-dropout", action="store_true",
                    help="hanya untuk uji kesepadanan Langkah 3")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--print-corrupt-checksums", action="store_true")
    ap.add_argument("--save-model", default=None, metavar="PATH",
                    help="simpan bobot terlatih (tata letak Keras, format init_*.npz). "
                         "Disimpan SESUDAH seluruh pengukuran, jadi tidak memengaruhi "
                         "pelatihan maupun angka yang dilaporkan")
    return ap


class DataBundle:
    """Larik NumPy yang sama persis untuk ketiga lengan."""

    def __init__(self, args) -> None:
        d = load_splits(args.data_dir, seed=args.seed, input_size=args.input_size)
        self.x_train, self.y_train = d["x_train"], d["y_train"]
        self.x_val, self.y_val = d["x_val"], d["y_val"]
        self.x_test, self.y_test = d["x_test"], d["y_test"]
        self.batch = args.batch
        self.seed = args.seed
        self.checksums = {
            "x_train": checksum(self.x_train), "y_train": checksum(self.y_train),
            "x_val": checksum(self.x_val), "x_test": checksum(self.x_test),
        }

    def epoch_arrays(self, epoch: int) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        """Larik satu epoch yang sudah diacak, plus batas batchnya.

        Penyusunan larik dilakukan DI LUAR wilayah yang diukur, dan dengan cara
        yang sama di ketiga lengan, supaya biaya penyalinannya tidak jatuh ke
        satu lengan saja.
        """
        p = epoch_order(len(self.x_train), self.seed, epoch)
        xe = np.ascontiguousarray(self.x_train[p])
        ye = np.ascontiguousarray(self.y_train[p])
        return xe, ye, batch_bounds(len(xe), self.batch)

    def warmup_arrays(self, n_batch: int = WARMUP_TRAIN):
        n = min(n_batch * self.batch, len(self.x_train))
        return (np.ascontiguousarray(self.x_train[:n]),
                np.ascontiguousarray(self.y_train[:n]),
                batch_bounds(n, self.batch))


def corrupt_sets(args) -> List[Tuple[str, str, float, np.ndarray]]:
    """[(nama_kondisi, jenis, level, larik)] termasuk kondisi bersih."""
    keluar = [("clean", "clean", 0.0, None)]
    for jenis, level in corrupt_mod.daftar_kondisi():
        keluar.append((corrupt_mod.nama_kondisi(jenis, level), jenis, level,
                       corrupt_mod.load(jenis, level)))
    return keluar


def hasil_awal(args, lengan: str, framework: str) -> Dict[str, Any]:
    spec = describe(args.arch, args.variant, args.input_size)
    return {
        "versi_skema": VERSI_SKEMA,
        "lengan": lengan,
        "framework": framework,
        "arch": args.arch,
        "variant": args.variant if args.arch == "custom" else "base",
        "seed": int(args.seed),
        "batch_size": int(args.batch),
        "bn": args.bn,
        "dataset": args.dataset,
        "tahap": args.tahap,
        "tag": args.tag,
        "epochs": int(args.epochs),
        "learning_rate": float(args.lr),
        "input_size": int(args.input_size),
        "dropout_aktif": not args.disable_dropout,
        "konstanta": {
            "adam_epsilon": ADAM_EPS, "adam_beta1": ADAM_BETA1,
            "adam_beta2": ADAM_BETA2, "eval_batch": EVAL_BATCH,
            "warmup_train_batches": WARMUP_TRAIN,
            "warmup_inference_batches": WARMUP_INFER,
            "determinism_atol": DETERMINISM_ATOL,
        },
        "topologi": {
            "trainable_params": spec["trainable_params"],
            "weighted_layers": spec["weighted_layers"],
            "param_modules": spec["param_modules"],
            "macs_per_image": spec["macs_per_image"],
            "flops_per_image": spec["flops_per_image"],
            "elementwise_ops_per_image": spec["elementwise_ops_per_image"],
        },
    }


def eval_batches(n: int, batch: int = EVAL_BATCH) -> List[Tuple[int, int]]:
    return batch_bounds(n, batch)


def rakit_metrik(y_true: np.ndarray, y_pred: np.ndarray, loss: float) -> Dict[str, Any]:
    return evaluate_predictions(y_true, y_pred, loss)


def ringkas_robustness(per_kondisi: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Drop absolut DAN retensi relatif (kekurangan 26)."""
    bersih = per_kondisi["clean"]["accuracy"]
    keluar: Dict[str, Any] = {"clean_accuracy": bersih, "per_kondisi": {}}
    for nama, m in per_kondisi.items():
        if nama == "clean":
            continue
        keluar["per_kondisi"][nama] = {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "loss": m.get("loss"),
            "drop_absolut": bersih - m["accuracy"],
            "retensi_relatif": (m["accuracy"] / bersih) if bersih else float("nan"),
        }
    return keluar


def meta_simpan(hasil: Dict[str, Any], out: str) -> Dict[str, Any]:
    """Metadata yang ikut disimpan bersama bobot terlatih."""
    return {"lengan": hasil["lengan"], "framework": hasil["framework"],
            "seed": hasil["seed"], "batch_size": hasil["batch_size"], "bn": hasil["bn"],
            "epochs": hasil["epochs"],
            "akurasi_uji": hasil["final"]["test"]["accuracy"],
            "akurasi_val": hasil["final"]["val"]["accuracy"],
            "init_checksum": hasil["init"]["init_checksum"],
            "berkas_hasil": os.path.abspath(out)}


def cetak_ringkas(hasil: Dict[str, Any]) -> None:
    f = hasil["final"]
    w = hasil["waktu"]
    m = hasil["memori"]
    print(f"[{hasil['lengan']}] {hasil['arch']}/{hasil['variant']} seed={hasil['seed']} "
          f"batch={hasil['batch_size']} bn={hasil['bn']}")
    print(f"  val  acc {f['val']['accuracy']:.4f}  loss {f['val']['loss']:.4f}")
    print(f"  test acc {f['test']['accuracy']:.4f}  macro-F1 {f['test']['macro_f1']:.4f}")
    print(f"  waktu latih {w['train_total_s']:.1f}s  validasi {w['val_total_s']:.1f}s  "
          f"total {w['total_s']:.1f}s")
    print(f"  memori puncak {m['peak_mb']:.1f} MB ({m['metrik_peak']})  "
          f"latensi {hasil['latensi']['latency_ms_per_image']:.3f} ms/citra  "
          f"throughput {hasil['latensi']['throughput_img_per_s']:.0f} citra/s")
