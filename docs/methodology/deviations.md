# Catatan penyimpangan terhadap BRIEF-UNTUK-CLAUDE-CODE.md

Daftar setiap keputusan yang berbeda dari dokumen kerja, atau yang tidak
disebutkan di sana tetapi harus diambil, beserta alasannya. Dibawa kembali ke
sesi penulisan naskah bersama isi `results_v2/` dan `analysis_v2/`.

---

## 1. Gaussian blur memakai padding latar (-1), bukan padding nol

**Dokumen kerja** hanya meminta gangguan dibangkitkan sekali oleh NumPy.

**Yang dikerjakan.** `common/corrupt.py` melakukan konvolusi Gaussian dengan
padding konstan **-1**, yaitu warna latar MNIST pada skala [-1, 1]. Pipeline
lama memakai `F.conv2d(padding=...)` dan `tf.nn.conv2d(padding="SAME")` yang
keduanya memberi padding **nol**, dan nol pada skala [-1, 1] adalah abu-abu.
Akibatnya citra hasil blur mendapat cincin terang di sekeliling bingkai.

**Alasan.** Ini kekeliruan yang sejenis persis dengan kekurangan nomor 10
(padding diterapkan sesudah normalisasi). Memperbaikinya sejalan dengan maksud
dokumen kerja. Konsekuensinya: angka robustness Gaussian blur pada `results_v2/`
tidak sebanding satu-satu dengan angka Gaussian blur pada `results/`. Angka dua
jenis gangguan yang lain tidak terpengaruh keputusan ini.

## 2. Masker dropout tetap dari RNG masing-masing framework

**Yang tersisa.** CNN Custom memakai Dropout. Maskernya dibangkitkan
`torch.nn.Dropout` dan `tf.keras.layers.Dropout`, yang tidak dapat disamakan
tanpa membuat kedua lengan berhenti idiomatik: menyuntikkan masker NumPy per
langkah mustahil di dalam `model.fit()` yang berjalan sebagai graf.

**Akibatnya.** Untuk arsitektur CNN Custom, lintasan pelatihan ketiga lengan
memang berbeda sejak batch pertama, walaupun bobot awal, urutan data, dan
seluruh konstanta numerik sudah identik. Ini sumber keragaman yang tersisa dan
harus tertulis di BAB III sebagai keterbatasan.

**Bukti bahwa sisanya sudah sepadan.** Gerbang Langkah 3 dijalankan dengan
`--disable-dropout` khusus untuk CNN Custom, dan lossnya berselisih 7,5x10⁻⁴ —
di bawah ambang 10⁻³. Jadi divergensi pada kondisi sebenarnya berasal dari
dropout, bukan dari perbedaan implementasi lain.

## 3. Konvensi loss pelatihan pada lengan `tf_fit`

`pt_loop` dan `tf_tape` mengakumulasi loss pelatihan sebagai rata-rata terbobot
contoh. Keras merata-ratakan loss per batch. Selisihnya hanya menyangkut batch
terakhir yang tidak penuh dan besarnya di orde 10⁻⁴.

Setiap berkas hasil membawa kunci `train_loss_convention` yang menyebutkan
konvensi mana yang dipakai. **Seluruh metrik validasi dan uji** — yang menjadi
dasar semua tabel BAB IV — tetap dihitung dari confusion matrix di
`common/metrics.py`, jadi kekurangan nomor 14 tetap terbereskan.

## 4. Loss evaluasi sisi TensorFlow dihitung dari probabilitas

Model Keras mengeluarkan probabilitas (Softmax) sesuai deskripsi BAB III,
sedangkan model PyTorch mengeluarkan logit. Cross-entropy sisi TensorFlow
karenanya dihitung dari probabilitas float32 dengan pemotongan pada 10⁻¹².
Untuk prediksi yang sangat yakin tetapi salah, nilai lossnya terpotong.
**Akurasi, presisi, recall, dan F1 tidak terpengaruh sama sekali.**

## 5. Nama berkas hasil Tahap 0 memakai akhiran `_tahap0`

Pola nama pada dokumen kerja
(`{dataset}_{lengan}_{arch}_{batch}_{bn}_{seed}.json`) membuat run Tahap 0
untuk (custom, V0, batch 128, BN disamakan) bertabrakan persis dengan run Tahap
A yang sama. Yang belakangan akan menimpa yang duluan, atau dilewati penjadwal
karena dianggap sudah selesai. Akhiran `_tahap0` menutup tabrakan itu; run
determinisme memakai akhiran `_det` dengan alasan yang sama.

## 6. Global average pooling PyTorch memakai `mean`, bukan `AdaptiveAvgPool2d`

`torch.use_deterministic_algorithms(True)` menolak backward
`adaptive_avg_pool2d` di CUDA. `x.mean(dim=(2,3))` menghitung hal yang sama,
deterministik, dan persis sepadan dengan `GlobalAveragePooling2D` Keras.

## 7. Determinisme diaktifkan di kedua sisi, seperti pipeline lama

`torch.backends.cudnn.deterministic=True`, `benchmark=False`,
`use_deterministic_algorithms(True)` dengan `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
dan `tf.config.experimental.enable_op_determinism()`. Ini menurunkan kinerja
kedua sisi, tetapi menurunkannya secara simetris, dan tanpa itu uji determinisme
Langkah 4 tidak dapat lulus. Pipeline lama juga sudah memakai setelan ini, jadi
angka waktu tetap sebanding dengan hasil lama.

## 8. Batch evaluasi dipatok 500 di ketiga lengan

Dokumen kerja menetapkan batch pelatihan tetapi tidak menyebut batch evaluasi.
Nilai 500 dipakai di ketiga lengan (6000 dan 10000 keduanya habis dibagi 500,
jadi tidak ada batch sisa yang menyulitkan pembacaan waktu).

## 9. Prediksi validasi lengan `tf_fit` tidak memakai `validation_data`

Validasi ketiga lengan dijalankan lewat rutin prediksi yang sama persis, di luar
`model.fit()`. Dengan begitu selisih yang terukur antara `tf_tape` dan `tf_fit`
adalah selisih **langkah pelatihan**, bukan selisih cara memvalidasi — yang
memang menjadi pertanyaan tabel `t_lengan_tf.csv`. Waktu validasi dan waktu
pelatihan dicatat terpisah sesuai kekurangan nomor 15.

## 10. Skema inisialisasi kanonik

Bobot awal dibangkitkan NumPy sekali per (arsitektur, varian, seed) dan
mengikuti konvensi PyTorch, karena itulah yang dideskripsikan BAB III:

| Lapisan | Skema |
|---|---|
| Konvolusi ber-ReLU (CNN Custom, ResNet-8) | He normal **fan_out**, bias nol |
| Dense ber-ReLU (fc1 CNN Custom) | He normal **fan_in**, bias nol |
| Seluruh lapisan LeNet-5, dan lapisan keluaran setiap arsitektur | bawaan `torch.nn`, yaitu U(±1/√fan_in) untuk bobot dan bias |
| BatchNorm | gamma 1, beta 0, mean 0, var 1 |

He normal memakai normal biasa, bukan normal terpotong seperti
`tf.keras.initializers.HeNormal`. Karena kedua sisi memuat larik yang sama,
perbedaan bawaan itu tidak lagi berperan.

## 11. Pembagian 90:10 mengikuti seed run

Setiap seed menghasilkan pembagian latih/validasi yang berbeda, sama seperti
pipeline lama, sehingga keragaman antar-pengulangan ikut menangkap keragaman
pembagian data. Yang penting dan sudah dijamin: untuk seed yang sama, ketiga
lengan memakai pembagian, urutan, dan batch yang identik — dibuktikan checksum
yang dicetak `python -m common.data --selftest` di kedua environment.

## 12. FLOPs dilaporkan sebagai 2 x MAC

`t_topologi.csv` memuat `macs_per_citra` dan `flops_per_citra = 2 x MAC`,
ditambah `operasi_elemen_per_citra` (ReLU, BatchNorm, pooling, penjumlahan
residual). Kolom terakhir itu penting untuk kerangka pikir: ResNet-8 punya
parameter paling sedikit di antara CNN Custom, tetapi operasi paling banyak.

## 13. Suhu, clock, dan utilisasi adalah cuplikan, bukan rata-rata sepanjang epoch

`common/probe.py` mengambil satu cuplikan `nvidia-smi` pada titik yang sama
persis di ketiga lengan: sesudah warmup, sesudah setiap epoch (yaitu setelah
pelatihan dan validasi epoch itu), dan sesudah evaluasi akhir. Penjadwal
menambahkan cuplikan sebelum dan sesudah tiap run.

Karena titik cuplikannya identik secara struktural, angkanya **sepadan
antar-lengan**. Tetapi angka itu tetap cuplikan sesaat, bukan rata-rata
terbobot waktu sepanjang epoch. Jadi ia boleh dipakai untuk menyatakan bahwa
satu lengan berjalan pada clock atau utilisasi yang lebih rendah daripada
lengan lain, dan **tidak** boleh dibaca sebagai "utilisasi GPU rata-rata selama
pelatihan".

Utilisasi ikut dicatat sejak Tahap 0 berjalan sebagian, karena tanpa angka itu
clock SM yang rendah pada satu lengan tidak dapat dibedakan antara dua sebab
yang sangat berbeda: GPU tercekik termal, atau antrean kerjanya sering kosong.
Beberapa run pertama Tahap 0 (`mnist_*_custom_V0..V5_*_tahap0.json` sisi
`pt_loop`) tidak memuat kunci `utilisasi_rata`; `analyze.py` menanganinya
sebagai nilai yang hilang, bukan galat.

## 14. Aturan pemilihan varian CNN Custom diperketat menjadi selang kepercayaan 95%

**Apa yang terjadi.** Tahap 0 dijalankan penuh (80 run, nol kegagalan; 5 seed x
2 lengan = 10 pengulangan per varian). Dengan aturan yang tertulis di dokumen
kerja — "pertahankan V0 kecuali ada varian yang selisih akurasi validasinya
melampaui galat baku selisih tersebut" — yang terpilih adalah **V2**, bukan V0.
Penjadwal berhenti dan melaporkannya lebih dahulu, sesuai perintah dokumen.

**Keputusan penulis:** V0 dipertahankan, dan ambang di BAB III diperketat
menjadi **selang kepercayaan 95% selisih harus mengecualikan nol**.

**Dasarnya.**

| Varian | Selisih vs V0 (validasi) | Galat baku | t | CI95 | Parameter |
|---|---|---|---|---|---|
| V2 | +0,075 pp | 0,050 pp | 1,49 | [-0,039, +0,189] pp | 665.738 |
| V7 | +0,060 pp | 0,054 pp | 1,11 | [-0,063, +0,183] pp | 356.234 |
| V3 | -0,110 pp | 0,035 pp | -3,11 | [-0,190, -0,030] pp | 315.146 |

1. Ambang "melampaui satu galat baku" setara selang kepercayaan sekitar 68%,
   yaitu p sekitar 0,17 untuk V2. Dengan delapan varian diuji, sekitar 1,3
   varian diharapkan melampauinya murni karena kebetulan — dan yang melampaui
   memang dua, V2 dan V7.
2. Keunggulan V2 menyusut menjadi +0,024 pp di data uji (t = 0,57), sekitar
   seperempat selisih validasinya. Ini pola khas selisih yang sebagian besar
   derau.
3. Rancangan ini terbukti punya daya untuk mendeteksi efek nyata: V3 terdeteksi
   jelas lebih buruk dan hanya selang kepercayaan V3 yang mengecualikan nol.
   Efek V2 lebih kecil daripada efek V3 dan tidak terdeteksi.

**Yang diperiksa sebelum memutuskan.** Sepuluh pengulangan per varian berasal
dari 5 seed x 2 lengan, dan kedua lengan pada seed yang sama berbagi bobot awal
serta urutan data — sehingga sempat diduga keduanya bukan pengulangan yang
saling bebas. Korelasi akurasi validasi antar-lengan pada seed yang sama
ternyata **-0,10**, jadi memperlakukannya sebagai sepuluh pengamatan memang
sah. Dengan seed sebagai unit analisis (n = 5), V2 justru makin lemah
(t = 1,15).

**Yang harus ditulis di naskah.** BAB III menyebutkan ambang CI 95%, dan BAB IV
melaporkan tabel kedelapan varian apa adanya — **termasuk** bahwa V2 dan V7
melampaui ambang lama yang lebih longgar. `t_pendahuluan.csv` memuat kedua
kolom keputusan (`melampaui_ci95` dan `melampaui_galat_baku`) supaya pembaca
dapat menilai sendiri.

**Catatan teknis.** Aturan keputusan memakai selang kepercayaan uji-t
berpasangan, yaitu rumus tertutup, bukan bootstrap. Alasannya agar keputusan
sama persis setiap kali dijalankan dan tidak bergantung aliran acak. Tabel
`t_pendahuluan.csv` tetap memuat CI bootstrap di sebelahnya sebagai pemeriksaan
silang. Nilai t kritis tercatat eksplisit di `run.py` dan `analyze.py` dengan
angka yang sama.
