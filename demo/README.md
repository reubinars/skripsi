# Demo model preparation tools

This directory prepares a portable model bundle for the separate demo application. It does not contain a Gradio UI. The existing release remains at [demo_export/](../demo_export/), unchanged.

Run tools as Python modules from the project root:

```bash
python3 -m demo.tools.retrain --help
/home/reubinars/miniconda3/envs/torch-env/bin/python -m demo.tools.export_custom --help
/home/reubinars/miniconda3/envs/torch-env/bin/python -m demo.tools.export_architectures --help
```

Actual preparation retrains and writes files. Use a new output directory to preserve the released bundle:

```bash
python3 -m demo.tools.retrain --seed 2 --keluar /tmp/skripsi-demo-new
/home/reubinars/miniconda3/envs/torch-env/bin/python -m demo.tools.export_custom --seed 2 --keluar /tmp/skripsi-demo-new

python3 -m demo.tools.retrain --arch lenet5 --seed 4 --keluar /tmp/skripsi-demo-new/banding_arsitektur
python3 -m demo.tools.retrain --arch resnet8 --seed 5 --keluar /tmp/skripsi-demo-new/banding_arsitektur
/home/reubinars/miniconda3/envs/torch-env/bin/python -m demo.tools.export_architectures --keluar /tmp/skripsi-demo-new/banding_arsitektur
```

The tools find `envs.json`, raw results, and data relative to the project root. The architecture exporter imports shared helpers from `demo.tools.export_custom`.

[BRIEF-DEMO.md](../docs/demo/BRIEF-DEMO.md) is the source specification copied by future exports. The brief inside the existing `demo_export/` remains its original release copy. See the [presentation guide](../docs/demo/presentation-guide.md) for qualifications and the [review](../docs/reviews/2026-11-15-astra-review.md) before making new scientific claims.
