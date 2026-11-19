"""tf_side/run_one_fit.py — lengan tf_fit: pelatihan dengan model.fit().

Antarmuka baris perintahnya identik dengan kedua lengan lain. Yang khas lengan
ini hanya langkah pelatihannya: seluruh perulangan batch diserahkan kepada
Keras.

Urutan data tetap datang dari common.data.epoch_order: larik satu epoch disusun
lebih dahulu di luar wilayah terukur, lalu fit() dipanggil dengan shuffle=False
sehingga ia menyusuri larik itu apa adanya. Tidak ada tf.data.shuffle().
"""

import os
import time
from typing import Any, Dict, List

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from common import runspec as rs
from common import schema
from common.corrupt import checksums as corrupt_checksums
from common.probe import Stopwatch, ThermalLog
from tf_side import common_tf as ctf
from common.weights import save_trained
from tf_side.models import build_model, ekspor_bobot, load_canonical, make_optimizer

LENGAN = "tf_fit"


def main() -> None:
    args = rs.build_argparser(LENGAN).parse_args()
    if args.print_corrupt_checksums:
        for k, v in corrupt_checksums().items():
            print(f"  {k:<22} {v}")
        return

    device = ctf.setup(args.seed, args.cpu)
    sync = ctf.sync_fn(device)
    termal = ThermalLog()
    termal.sample("mulai")
    t_proses = time.perf_counter()

    data = rs.DataBundle(args)
    hasil = rs.hasil_awal(args, LENGAN, "tensorflow")
    hasil["data_checksums"] = data.checksums

    with tf.device(device):
        model = build_model(args.arch, args.variant, args.input_size, bn=args.bn,
                            dropout=not args.disable_dropout)
        hasil["init"] = load_canonical(model, args.arch, args.variant, args.seed,
                                       args.input_size)
        opt = make_optimizer(args.lr)
        model.compile(
            optimizer=opt,
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )
        predict_fn = ctf.make_predict_fn(model)

        # -- warmup: 10 batch latih + 10 batch inferensi ---------------------
        xw, yw, bw = data.warmup_arrays(rs.WARMUP_TRAIN)
        model.fit(xw, yw, batch_size=args.batch, epochs=1, shuffle=False, verbose=0)
        for a, b in bw[:rs.WARMUP_INFER]:
            predict_fn(tf.convert_to_tensor(np.ascontiguousarray(xw[a:b])))
        sync()
        load_canonical(model, args.arch, args.variant, args.seed, args.input_size)
        ctf.reset_optimizer(model.optimizer)
        for m in model.metrics:
            m.reset_state()
        tf.random.set_seed(args.seed)
        termal.sample("sesudah_warmup")

        # -- pelatihan --------------------------------------------------------
        ctf.reset_memory_stats(device)
        riwayat: List[Dict[str, Any]] = []
        t_latih, t_val = [], []
        for ep in range(args.epochs):
            xe, ye, _ = data.epoch_arrays(ep)          # di luar wilayah terukur
            with Stopwatch(sync) as sw_t:
                h = model.fit(xe, ye, batch_size=args.batch, epochs=1,
                              shuffle=False, verbose=0)
            tr_loss = float(h.history["loss"][0])
            tr_acc = float(h.history.get("accuracy", [float("nan")])[0])
            with Stopwatch(sync) as sw_v:
                vp, vloss = ctf.predict(predict_fn, data.x_val, data.y_val)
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

        hasil["memori"] = ctf.memory_stats(device)

        vp, vloss = ctf.predict(predict_fn, data.x_val, data.y_val)
        tp, tloss = ctf.predict(predict_fn, data.x_test, data.y_test)
        hasil["final"] = {"val": rs.rakit_metrik(data.y_val, vp, vloss),
                          "test": rs.rakit_metrik(data.y_test, tp, tloss)}

        per_kondisi: Dict[str, Dict[str, Any]] = {"clean": hasil["final"]["test"]}
        if not args.no_corrupt:
            for nama, jenis, level, xc in rs.corrupt_sets(args):
                if nama == "clean":
                    continue
                cp, closs = ctf.predict(predict_fn, np.asarray(xc), data.y_test)
                per_kondisi[nama] = rs.rakit_metrik(data.y_test, cp, closs)
                per_kondisi[nama].pop("confusion_matrix", None)
        hasil["robustness"] = rs.ringkas_robustness(per_kondisi)
        hasil["robustness"]["checksums"] = corrupt_checksums() if not args.no_corrupt else {}
        termal.sample("sesudah_evaluasi")

        hasil["latensi"] = ctf.ukur_latensi(predict_fn, data.x_test, sync, args)

    hasil["waktu"] = {
        "train_total_s": float(sum(t_latih)), "val_total_s": float(sum(t_val)),
        "total_s": time.perf_counter() - t_proses,
        "train_per_epoch_s": t_latih, "val_per_epoch_s": t_val,
        "train_mean_epoch_s": float(np.mean(t_latih)),
        "train_median_epoch_s": float(np.median(t_latih)),
    }
    hasil["epoch_history"] = riwayat
    hasil["termal"] = {"ringkas": termal.summary(), "cuplikan": termal.samples}
    hasil["lingkungan"] = ctf.lingkungan(device)
    # Keras merata-ratakan loss per batch, bukan per contoh. Selisihnya hanya
    # menyangkut batch terakhir yang tidak penuh dan tercatat di sini supaya
    # kurva belajar antar-lengan dibaca dengan konvensi yang benar. Seluruh
    # metrik validasi dan uji tetap dihitung dari confusion matrix.
    hasil["train_loss_convention"] = "rata-rata per batch (Keras)"

    schema.write(args.out, hasil)
    if args.save_model:
        ck = save_trained(args.save_model,
                          ekspor_bobot(model, args.arch, args.variant, args.input_size),
                          args.arch, args.variant, rs.meta_simpan(hasil, args.out),
                          args.input_size)
        print(f"  bobot terlatih: {args.save_model}  ({ck})")
    rs.cetak_ringkas(hasil)
    print(f"  ditulis: {args.out}")


if __name__ == "__main__":
    main()
