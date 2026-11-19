#!/usr/bin/env bash
# Menjalankan seluruh tahap berurutan. Aman dijalankan ulang: run yang sudah
# selesai dilewati berdasarkan results_v2/_state.json.
#
#   ./scripts/jalankan_semua.sh            # Tahap 0 -> A -> B -> C
#   ./scripts/jalankan_semua.sh A B        # tahap tertentu saja
set -u
cd "$(dirname "$0")/.."
mkdir -p logs/experiments/v2
TAHAP=("$@")
if [ ${#TAHAP[@]} -eq 0 ]; then TAHAP=(0 A B C); fi

for t in "${TAHAP[@]}"; do
  echo "=== Tahap $t dimulai $(date) ==="
  python3 run.py --stage "$t" 2>&1 | tee -a "logs/experiments/v2/tahap_${t}.log"
  kode=${PIPESTATUS[0]}
  if [ "$t" = "0" ]; then
    python3 run.py --pilih-varian 2>&1 | tee -a logs/experiments/v2/pilih_varian.log
  fi
  if [ "$kode" -ne 0 ]; then
    echo "Tahap $t berhenti dengan kode $kode. Periksa lognya sebelum lanjut."
    exit "$kode"
  fi
done

echo "=== Seluruh tahap selesai. Menjalankan analisis. ==="
/home/reubinars/miniconda3/envs/ml-env/bin/python analyze.py 2>&1 | tee -a logs/experiments/v2/analyze.log
