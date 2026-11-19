# Inspect, verify, analyze, and train

All commands assume the project root as the working directory. Configure `envs.json` using [the environment guide](../../environments/README.md). The paths below refer to this machine.

## Inspect existing results

Read `results_v2/`, `analysis_v2/`, and `demo_export/`. Use [PROJECT-MAP.md](../../PROJECT-MAP.md) for authority and provenance. Original documentation inside these releases uses historical paths; the [relocation map](relocation-map.json) resolves them.

## Verify existing inputs without training

```bash
/home/reubinars/miniconda3/envs/torch-env/bin/python -m common.data --selftest
/home/reubinars/miniconda3/envs/tensor-env/bin/python -m verify.verify_parity_tf --in-dir verify/evidence/v2/parity
```

The second command consumes existing saved parity files; it does not train. The [verification guide](../../verify/README.md) lists its current limitations.

## Generate analysis into a separate directory

This reproduces the current analyzer, including unresolved findings; it is not a corrected research release.

```bash
/home/reubinars/miniconda3/envs/ml-env/bin/python analyze.py \
  --hasil results_v2 \
  --hasil-lama legacy/results/results \
  --keluar analysis_revisions/local-check
```

For a temporary check, use an output under `/tmp/`. Do not use `analysis_v2/` when preserving the original release.

## Synthetic fixtures

Synthetic data is only for exercising the analyzer, never thesis evidence.

```bash
/home/reubinars/miniconda3/envs/ml-env/bin/python -m verify.fixtures.synthetic.generate --out /tmp/skripsi-synthetic
/home/reubinars/miniconda3/envs/ml-env/bin/python analyze.py --hasil /tmp/skripsi-synthetic --keluar /tmp/skripsi-synthetic-analysis
```

## Training and input generation — intentional writes

The following commands create or overwrite experimental inputs, parity evidence, or run outputs. The originals already exist. Review the [open findings](../reviews/README.md) before running new experiments.

```bash
# Use a new location for parity generation rather than replacing retained evidence.
/home/reubinars/miniconda3/envs/torch-env/bin/python -m verify.export_parity_torch --out-dir /tmp/skripsi-parity
/home/reubinars/miniconda3/envs/tensor-env/bin/python -m verify.verify_parity_tf --in-dir /tmp/skripsi-parity

# These gates run training subprocesses.
python3 verify/gates.py --step all

# New experiment outputs; invoke stages separately to inspect selection after Stage 0.
python3 run.py --stage 0 --hasil-dir /tmp/skripsi-new-runs
python3 run.py --pilih-varian --hasil-dir /tmp/skripsi-new-runs
python3 run.py --stage A --hasil-dir /tmp/skripsi-new-runs
python3 run.py --stage B --hasil-dir /tmp/skripsi-new-runs
python3 run.py --stage C --hasil-dir /tmp/skripsi-new-runs
```

The existing `scripts/jalankan_semua.sh` remains a historical convenience workflow: it writes into the default result and analysis directories. Its log location is now `logs/experiments/v2/`. Prefer explicit commands with separate output paths for new work.

Demo retraining/export is documented in [demo/README.md](../../demo/README.md).
