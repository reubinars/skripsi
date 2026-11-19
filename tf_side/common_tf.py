"""tf_side/common_tf.py — bagian yang dipakai kedua lengan TensorFlow.

Yang membedakan run_one_tape.py dan run_one_fit.py hanyalah LANGKAH
PELATIHANNYA. Penyiapan runtime, prediksi, latensi, memori, dan catatan
lingkungan dibuat identik di sini supaya selisih yang terukur benar-benar
selisih antarmuka, bukan selisih cara mengukur.
"""

import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import tensorflow as tf

from common import runspec as rs
from common.metrics import cross_entropy_from_probs
from common.probe import Stopwatch, base_environment


def setup(seed: int, cpu: bool = False) -> str:
    if cpu:
        tf.config.set_visible_devices([], "GPU")
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass
    return "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"


def sync_fn(device: str):
    """Padanan torch.cuda.synchronize(): tunggu antrean GPU benar-benar kosong.

    tf.test.experimental.sync_devices() menunggu seluruh operasi selesai; kalau
    tidak tersedia, satu penyalinan kecil ke host memaksa hal yang sama.
    """
    if not device.startswith("/GPU"):
        return lambda: None

    def _sync():
        try:
            tf.test.experimental.sync_devices()
        except Exception:
            with tf.device(device):
                _ = tf.reduce_sum(tf.constant([1.0])).numpy()
    return _sync


def reset_optimizer(opt) -> None:
    """Kembalikan Adam ke keadaan langkah nol tanpa compile ulang.

    Membuat optimizer baru akan memaksa penjejakan ulang tf.function dan
    membuat epoch pertama membawa biaya kompilasi; menolkan variabelnya
    memberi keadaan awal yang sama tanpa efek samping itu.
    """
    lr_var = getattr(opt, "_learning_rate", None)
    for v in opt.variables:
        # opt.variables ikut memuat learning_rate; menolkannya membuat
        # pelatihan berhenti total, jadi variabel itu dilewati.
        if lr_var is not None and v is lr_var:
            continue
        v.assign(tf.zeros_like(v))


def make_predict_fn(model):
    @tf.function(reduce_retracing=True)
    def _f(x):
        return model(x, training=False)
    return _f


def predict(predict_fn, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Prediksi berbatch. Sama persis di kedua lengan TensorFlow."""
    probs: List[np.ndarray] = []
    for a, b in rs.eval_batches(len(x)):
        probs.append(np.asarray(predict_fn(tf.convert_to_tensor(
            np.array(x[a:b], dtype=np.float32)))))
    p = np.concatenate(probs)
    return p.argmax(1), cross_entropy_from_probs(p, y)


def memory_stats(device: str) -> Dict[str, Any]:
    if not device.startswith("/GPU"):
        n = float("nan")
        return {"peak_mb": n, "current_mb": n, "metrik_peak": "cpu",
                "metrik_current": "cpu", "alloc_peak_mb": n, "alloc_current_mb": n,
                "frag_inuse": n, "frag_pool_pytorch": n}
    info = tf.config.experimental.get_memory_info("GPU:0")
    peak = info["peak"] / 1e6
    cur = info["current"] / 1e6
    return {
        "peak_mb": peak, "current_mb": cur,
        "metrik_peak": "tf.config.experimental.get_memory_info.peak",
        "metrik_current": "tf.config.experimental.get_memory_info.current",
        "alloc_peak_mb": peak, "alloc_current_mb": cur,
        # Rumus yang sama dengan sisi PyTorch atas besaran in-use yang sepadan.
        "frag_inuse": (peak - cur) / peak if peak else float("nan"),
        # TensorFlow tidak melaporkan ukuran kolam allocatornya, jadi padanan
        # frag_pool_pytorch memang tidak ada di sisi ini.
        "frag_pool_pytorch": float("nan"),
    }


def reset_memory_stats(device: str) -> None:
    if device.startswith("/GPU"):
        try:
            tf.config.experimental.reset_memory_stats("GPU:0")
        except Exception:
            pass


def ukur_latensi(predict_fn, x_test: np.ndarray, sync, args) -> Dict[str, Any]:
    if args.no_latency:
        n = float("nan")
        return {"throughput_img_per_s": n, "batch_throughput": rs.THROUGHPUT_BATCH,
                "latency_ms_per_image": n, "latency_p50_ms": n, "latency_p95_ms": n,
                "n_latency": 0, "throughput_n": 0,
                "latency_percentile_method": "dilewat"}

    batches = [tf.convert_to_tensor(np.array(x_test[a:b], dtype=np.float32))
               for a, b in rs.eval_batches(min(len(x_test), 20 * rs.THROUGHPUT_BATCH),
                                           rs.THROUGHPUT_BATCH)]
    for t in batches[:2]:
        predict_fn(t)
    sync()
    with Stopwatch(sync) as sw:
        for t in batches:
            predict_fn(t)
    n_img = sum(int(t.shape[0]) for t in batches)
    throughput = n_img / sw.elapsed

    satuan = [tf.convert_to_tensor(np.array(x_test[i:i + 1], dtype=np.float32))
              for i in range(rs.LATENCY_N)]
    for t in satuan[:5]:
        predict_fn(t)
    sync()
    with Stopwatch(sync) as sw1:
        for t in satuan:
            predict_fn(t)
    rata_ms = sw1.elapsed * 1000.0 / len(satuan)

    per = []
    for t in satuan:
        t0 = time.perf_counter()
        predict_fn(t)
        sync()
        per.append((time.perf_counter() - t0) * 1000.0)
    return {
        "throughput_img_per_s": throughput, "batch_throughput": rs.THROUGHPUT_BATCH,
        "throughput_n": n_img, "latency_ms_per_image": rata_ms,
        "latency_p50_ms": float(np.percentile(per, 50)),
        "latency_p95_ms": float(np.percentile(per, 95)),
        "n_latency": len(satuan),
        "latency_percentile_method": "sinkronisasi per iterasi",
    }


def lingkungan(device: str) -> Dict[str, Any]:
    info = base_environment()
    build = {}
    try:
        build = dict(tf.sysconfig.get_build_info())
    except Exception:
        pass
    gpus = tf.config.list_physical_devices("GPU")
    nama = "cpu"
    if gpus:
        try:
            nama = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "gpu")
        except Exception:
            nama = "gpu"
    info.update({
        "framework": "tensorflow", "framework_version": tf.__version__,
        "keras_version": getattr(tf.keras, "__version__", None),
        "cuda_version": str(build.get("cuda_version")),
        "cudnn_version": str(build.get("cudnn_version")),
        "device": device, "device_name": nama,
        "op_determinism": True,
        "memory_growth": True,
    })
    return info
