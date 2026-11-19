# Rilis analisis terkoreksi 2026-11-17

Rilis turunan dari `results_v2/` yang memperbaiki temuan analisis pada
[review 2026-11-15](../../docs/reviews/2026-11-15-astra-review.md). Tidak ada
pelatihan ulang. `analysis_v2/` tetap rilis asli dan tidak disentuh.

## Asal

| Item | Nilai |
|---|---|
| Masukan | `results_v2/mnist_*.json`, 244 berkas (sha256 gabungan `cat` terurut: `76081e1e…fcfd3`) |
| Kode | `analyze.py` sha256 `431349ef…107e6` (versi sebelum koreksi disalin ke `analyze_asli_v2.py`, sha256 `f0c891ed…f41a2`) |
| Lingkungan | ml-env: Python 3.11.15, numpy 2.4.4, matplotlib 3.10.9 |
| Perintah | `ml-env/bin/python analyze.py --hasil results_v2 --hasil-lama legacy/results/results --keluar analysis_revisions/2026-11-17-koreksi/hasil` |
| Keluaran | `hasil/` |

## Perubahan

| # Review | Perubahan | Berkas terdampak |
|---|---|---|
| 1 | Memori antar-framework dibandingkan dengan `mem_allocator_mb` (PyTorch `max_memory_allocated` vs TensorFlow `get_memory_info` peak, keduanya memori in-use). Ditambah `mem_perangkat_mb`: puncak `memory.used` nvidia-smi selama epoch dikurangi cuplikan `mulai`; cuplikan itu diambil sebelum konteks CUDA dibuat di ketiga lengan, jadi angkanya mencakup konteks CUDA, pustaka, dan kolam allocator. `peak_mb` asli diberi label `memori_peak_asli_per_lengan_mb` dan dikeluarkan dari perbandingan antar-lengan. Kolom "fragmentasi" dihapus. `g_interaksi_memori.png` diganti `g_interaksi_memori_allocator.png` dan `g_interaksi_memori_perangkat.png`. | `t_komputasi`, `t_interaksi`, `t_konsistensi`, `t_ablasi_bn`, `t_batchsize`, `t_lengan_tf`, `summary.json`, gambar memori |
| 5 | Tahap 0 memakai seed sebagai unit analisis: selisih varian−V0 dirata-ratakan antar-lengan dalam tiap seed, n = 5, t kritis df = 4. Angka gabungan lama (n = 10) disimpan di kolom `*_gabungan`. Kolom baru `mengecualikan_nol`. Keputusan tetap V0. | `t_pendahuluan` |
| 7 | Penurunan akurasi validasi tidak lagi disebut "pulih"; ditambah `n_kolaps_ada_lanjutan` dan `n_kolaps_tak_pulih`. Mekanisme BatchNorm ditulis sebagai hipotesis. | `t_stabilitas_bn`, `temuan.md` |
| 12 | Ditambah `n_capai_98`, `n_capai_99`; epoch capai diberi label `_bersyarat` (hanya run yang mencapai ambang). | `t_komputasi`, `summary.json` |
| 13 | Teks "mengecualikan/memuat nol" Tahap 0 memakai `mengecualikan_nol`, bukan bendera keunggulan positif. | `temuan.md` |
| 6, 8, 9, 10, 11 | Narasi `temuan.md`: ambang galat baku disebut aturan pelaporan deskriptif, bukan uji kesetaraan; jumlah kontras dan ketiadaan koreksi multiplisitas disebut; klaim CUDA "hanya menggeser efek utama" dihapus; ongkos per langkah dan jumlah modul ditulis sebagai pola deskriptif, bukan sebab; latensi rata-rata diberi label biaya antre teramortisasi, p50/p95 sebagai latensi; keterbatasan Adam ε, varians BN, TF32, parity forward-only, dan protokol `fit(epochs=1)` ditambahkan. | `temuan.md` |
| — | `analyze.py` menolak `--keluar analysis_v2`. | — |

Gambar naskah: `naskah/g17_memori_allocator.png` menggantikan Gambar 17 ("Memori Reserved Menurut Arsitektur dan Jalur Pelaksanaan") di `docs/SKRIPSI_BAB_I-V_30_revisi.docx`. Nilainya `mem_allocator_mb` Tahap A batch 128, digambar dengan gaya monokrom gambar naskah asli.

Latensi: kolom `latensi_batch1_ms` diganti nama menjadi `latensi_batch1_antre_ms`; nilainya tidak berubah.

## Verifikasi

- Tabel yang tidak terdampak identik byte demi byte dengan `analysis_v2/`: `t_klasifikasi`, `t_robustness`, `t_topologi`, `t_lingkungan`, `t_lampiran_lr`.
- Pada `t_ablasi_bn`, `t_batchsize`, `t_lengan_tf`, `t_interaksi`, `t_konsistensi`, `t_stabilitas_bn`, dan `long.csv`, semua baris/kolom lama yang tetap ada bernilai sama; perubahan hanya berupa metrik memori/latensi yang ditambah atau dihapus.
- Angka baru cocok dengan perhitungan independen dari JSON mentah dan dengan review: CI Tahap 0 per seed V2 [−0,105; +0,255], V3 [−0,193; −0,027], V7 [−0,089; +0,209] pp; 41 run, 125 penurunan, 65 dari 116 belum pulih pada epoch berikutnya; capai 99% Tahap A LeNet-5 0/10 di semua lengan, ResNet-8 6/5/5 dari 10; memori allocator Tahap A sama dengan tabel review.

## Belum dicakup

- `run.py` (fungsi pemilihan varian) masih memakai pengumpulan n = 10; tidak memengaruhi hasil tersimpan.
- `demo_export/hasil_skripsi.json` masih membawa label memori lama (bukti dipertahankan; koreksinya di naskah).
- `temuan.md` tetap narasi hasil generator dan perlu ditinjau manusia sebelum dikutip.
