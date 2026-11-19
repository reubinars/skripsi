"""torch_side/run_one.py — lengan pt_loop: satu run, satu proses, satu JSON.

    python -m torch_side.run_one --arch resnet8 --seed 0 --batch 128 \
        --bn matched --dataset mnist --out results_v2/....json

Satu run = satu proses yang mati setelah selesai, sehingga tidak ada state
allocator maupun cache cuDNN yang bocor ke run berikutnya (kekurangan 13).
"""

import os
import sys

# Wajib ada SEBELUM torch diimpor supaya algoritma deterministik pada cuBLAS
# dapat diaktifkan.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import runspec as rs
from common import schema
from common.corrupt import checksums as corrupt_checksums
from common.metrics import cross_entropy_from_logits
from common.probe import Stopwatch, ThermalLog, base_environment
from common.weights import save_trained
from torch_side.models import build_model, ekspor_bobot, load_canonical

LENGAN = "pt_loop"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def make_optimizer(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    return torch.optim.Adam(model.parameters(), lr=lr,
                            betas=(rs.ADAM_BETA1, rs.ADAM_BETA2), eps=rs.ADAM_EPS)


def _to_dev(x: np.ndarray, device) -> torch.Tensor:
    # NHWC (NumPy, sama untuk ketiga lengan) -> NCHW (tata letak PyTorch)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device, non_blocking=False)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, y: np.ndarray, device) -> Tuple[np.ndarray, float]:
    model.eval()
    preds: List[np.ndarray] = []
    logits_all: List[np.ndarray] = []
    for a, b in rs.eval_batches(len(x)):
        out = model(_to_dev(np.array(x[a:b], dtype=np.float32), device))
        logits_all.append(out.detach().cpu().numpy())
        preds.append(out.argmax(1).detach().cpu().numpy())
    logits = np.concatenate(logits_all)
    return np.concatenate(preds), cross_entropy_from_logits(logits, y)


def train_epoch(model, opt, xe, ye, bounds, device) -> Tuple[float, float]:
    """Satu epoch. Mengembalikan (loss terbobot contoh, akurasi latih)."""
    model.train()
    total_loss, benar, n = 0.0, 0, 0
    for a, b in bounds:
        xb = _to_dev(np.ascontiguousarray(xe[a:b]), device)
        yb = torch.from_numpy(np.ascontiguousarray(ye[a:b])).to(device)
        opt.zero_grad(set_to_none=True)
        out = model(xb)
        loss = F.cross_entropy(out, yb)
        loss.backward()
        opt.step()
        m = b - a
        total_loss += float(loss.detach()) * m
        benar += int((out.detach().argmax(1) == yb).sum())
        n += m
    return total_loss / n, benar / n


def main() -> None:
    args = rs.build_argparser(LENGAN).parse_args()
    if args.print_corrupt_checksums:
        for k, v in corrupt_checksums().items():
            print(f"  {k:<22} {v}")
        return

    set_seed(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    termal = ThermalLog()
    termal.sample("mulai")
    t_proses = time.perf_counter()

    data = rs.DataBundle(args)
    hasil = rs.hasil_awal(args, LENGAN, "pytorch")
    hasil["data_checksums"] = data.checksums

    model = build_model(args.arch, args.variant, args.input_size, bn=args.bn,
                        dropout=not args.disable_dropout).to(device)
    hasil["init"] = load_canonical(model, args.arch, args.variant, args.seed, args.input_size)
    model.to(device)

    # -- warmup: 10 batch latih + 10 batch inferensi -------------------------
    xw, yw, bw = data.warmup_arrays(rs.WARMUP_TRAIN)
    opt = make_optimizer(model, args.lr)
    train_epoch(model, opt, xw, yw, bw, device)
    with torch.no_grad():
        model.eval()
        for a, b in bw[:rs.WARMUP_INFER]:
            model(_to_dev(np.ascontiguousarray(xw[a:b]), device))
    sync()
    # Kembalikan ke keadaan awal yang persis: bobot kanonik dan Adam yang kosong.
    load_canonical(model, args.arch, args.variant, args.seed, args.input_size)
    model.to(device)
    set_seed(args.seed)
    opt = make_optimizer(model, args.lr)
    termal.sample("sesudah_warmup")

    # -- pelatihan ------------------------------------------------------------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    riwayat: List[Dict[str, Any]] = []
    t_latih, t_val = [], []
    for ep in range(args.epochs):
        xe, ye, bounds = data.epoch_arrays(ep)          # di luar wilayah terukur
        with Stopwatch(sync) as sw_t:
            tr_loss, tr_acc = train_epoch(model, opt, xe, ye, bounds, device)
        with Stopwatch(sync) as sw_v:
            vp, vloss = predict(model, data.x_val, data.y_val, device)
        vm = rs.rakit_metrik(data.y_val, vp, vloss)
        riwayat.append({
            "epoch": ep + 1, "train_loss": tr_loss, "train_accuracy": tr_acc,
            "val_loss": vloss, "val_accuracy": vm["accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "train_time_s": sw_t.elapsed, "val_time_s": sw_v.elapsed,
        })
        t_latih.append(sw_t.elapsed)
        t_val.append(sw_v.elapsed)
        termal.sample(f"epoch{ep + 1}")
        print(f"  epoch {ep + 1:>2}/{args.epochs}  loss {tr_loss:.4f}  "
              f"val_acc {vm['accuracy']:.4f}  {sw_t.elapsed:.1f}s", flush=True)

    if device.type == "cuda":
        memori = {
            "peak_mb": torch.cuda.max_memory_reserved() / 1e6,
            "current_mb": torch.cuda.memory_reserved() / 1e6,
            "metrik_peak": "torch.cuda.max_memory_reserved",
            "metrik_current": "torch.cuda.memory_reserved",
            "alloc_peak_mb": torch.cuda.max_memory_allocated() / 1e6,
            "alloc_current_mb": torch.cuda.memory_allocated() / 1e6,
        }
        # Kekurangan 18: satu rumus yang sama dari besaran yang sepadan di kedua
        # sisi (in-use puncak lawan in-use akhir), plus satu rumus khas PyTorch
        # yang diberi nama berbeda karena TensorFlow tidak melaporkan kolamnya.
        pa, ca = memori["alloc_peak_mb"], memori["alloc_current_mb"]
        memori["frag_inuse"] = (pa - ca) / pa if pa else float("nan")
        pr = memori["peak_mb"]
        memori["frag_pool_pytorch"] = (pr - pa) / pr if pr else float("nan")
    else:
        memori = {"peak_mb": float("nan"), "current_mb": float("nan"),
                  "metrik_peak": "cpu", "metrik_current": "cpu",
                  "alloc_peak_mb": float("nan"), "alloc_current_mb": float("nan"),
                  "frag_inuse": float("nan"), "frag_pool_pytorch": float("nan")}

    hasil["memori"] = memori

    # -- evaluasi akhir dan robustness ---------------------------------------
    vp, vloss = predict(model, data.x_val, data.y_val, device)
    tp, tloss = predict(model, data.x_test, data.y_test, device)
    hasil["final"] = {"val": rs.rakit_metrik(data.y_val, vp, vloss),
                      "test": rs.rakit_metrik(data.y_test, tp, tloss)}

    per_kondisi: Dict[str, Dict[str, Any]] = {"clean": hasil["final"]["test"]}
    if not args.no_corrupt:
        for nama, jenis, level, xc in rs.corrupt_sets(args):
            if nama == "clean":
                continue
            cp, closs = predict(model, np.asarray(xc), data.y_test, device)
            per_kondisi[nama] = rs.rakit_metrik(data.y_test, cp, closs)
            per_kondisi[nama].pop("confusion_matrix", None)
    hasil["robustness"] = rs.ringkas_robustness(per_kondisi)
    hasil["robustness"]["checksums"] = corrupt_checksums() if not args.no_corrupt else {}
    termal.sample("sesudah_evaluasi")

    # -- latensi dan throughput ----------------------------------------------
    hasil["latensi"] = ukur_latensi(model, data.x_test, device, sync, args)

    hasil["waktu"] = {
        "train_total_s": float(sum(t_latih)), "val_total_s": float(sum(t_val)),
        "total_s": time.perf_counter() - t_proses,
        "train_per_epoch_s": t_latih, "val_per_epoch_s": t_val,
        "train_mean_epoch_s": float(np.mean(t_latih)),
        "train_median_epoch_s": float(np.median(t_latih)),
    }
    hasil["epoch_history"] = riwayat
    hasil["termal"] = {"ringkas": termal.summary(), "cuplikan": termal.samples}
    hasil["lingkungan"] = lingkungan(device)
    hasil["train_loss_convention"] = "rata-rata terbobot contoh"

    schema.write(args.out, hasil)
    if args.save_model:
        ck = save_trained(args.save_model,
                          ekspor_bobot(model, args.arch, args.variant, args.input_size),
                          args.arch, args.variant, rs.meta_simpan(hasil, args.out),
                          args.input_size)
        print(f"  bobot terlatih: {args.save_model}  ({ck})")
    rs.cetak_ringkas(hasil)
    print(f"  ditulis: {args.out}")


@torch.no_grad()
def ukur_latensi(model, x_test, device, sync, args) -> Dict[str, Any]:
    """Throughput batch 128 dan latensi sebenarnya batch 1 (kekurangan 16 dan 19)."""
    model.eval()
    if args.no_latency:
        n = float("nan")
        return {"throughput_img_per_s": n, "batch_throughput": rs.THROUGHPUT_BATCH,
                "latency_ms_per_image": n, "latency_p50_ms": n, "latency_p95_ms": n,
                "n_latency": 0, "throughput_n": 0,
                "latency_percentile_method": "dilewat"}

    # Throughput: sinkronisasi hanya SEKALI sebelum dan SEKALI sesudah.
    xb = [np.ascontiguousarray(x_test[a:b])
          for a, b in rs.eval_batches(min(len(x_test), 20 * rs.THROUGHPUT_BATCH),
                                      rs.THROUGHPUT_BATCH)]
    tensors = [_to_dev(v, device) for v in xb]
    for t in tensors[:2]:
        model(t)
    sync()
    with Stopwatch(sync) as sw:
        for t in tensors:
            model(t)
    n_img = sum(int(t.shape[0]) for t in tensors)
    throughput = n_img / sw.elapsed

    # Latensi sebenarnya: batch 1, sinkronisasi sekali di luar perulangan.
    satuan = [_to_dev(np.ascontiguousarray(x_test[i:i + 1]), device)
              for i in range(rs.LATENCY_N)]
    for t in satuan[:5]:
        model(t)
    sync()
    with Stopwatch(sync) as sw1:
        for t in satuan:
            model(t)
    rata_ms = sw1.elapsed * 1000.0 / len(satuan)

    # Persentil memerlukan waktu per iterasi, jadi pass ini memang memakai
    # sinkronisasi per iterasi dan dicatat namanya secara terpisah.
    per = []
    for t in satuan:
        t0 = time.perf_counter()
        model(t)
        sync()
        per.append((time.perf_counter() - t0) * 1000.0)
    return {
        "throughput_img_per_s": throughput, "batch_throughput": rs.THROUGHPUT_BATCH,
        "throughput_n": n_img,
        "latency_ms_per_image": rata_ms,
        "latency_p50_ms": float(np.percentile(per, 50)),
        "latency_p95_ms": float(np.percentile(per, 95)),
        "n_latency": len(satuan),
        "latency_percentile_method": "sinkronisasi per iterasi",
    }


def lingkungan(device) -> Dict[str, Any]:
    info = base_environment()
    info.update({
        "framework": "pytorch", "framework_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    })
    return info


if __name__ == "__main__":
    main()
