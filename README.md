# Controlled CNN Comparison — Thesis Project

This project compares LeNet-5, Custom CNN, and ResNet-8 on MNIST using a PyTorch loop, a TensorFlow GradientTape loop, and Keras model.fit. **Pipeline v2 is the current experiment.** Older implementations and results are archived under `legacy/`.

Start with [PROJECT-MAP.md](PROJECT-MAP.md) for the file map, [reproduction guide](docs/operations/reproduce.md) for commands, and [environment guide](environments/README.md) for dependencies.

## Existing evidence

- [results_v2/](results_v2/): 244 original run records, scheduler state, and execution log.
- [analysis_v2/](analysis_v2/): original tables, figures, summary, and generated narrative.
- [demo_export/](demo_export/): six ONNX models, prediction fixtures, manifests, trained weights, and export reports. This is the portable package for a separate demo application.
- [Verification evidence](verify/evidence/v2/): current parity arrays and retained gate logs.
- [Astra review](docs/reviews/2026-11-15-astra-review.md): verified issues, limitations, and proposed corrections.

The original results, analysis, model bundle, dataset, and canonical initialization/corruption inputs were preserved during organization. The review identifies unresolved numerical, measurement, and interpretation issues; file organization does not correct those findings. Generated narrative requires review before use in thesis chapters.

## Code and documentation

| Location | Responsibility |
|---|---|
| `common/` | Framework-independent data, weights, corruption, metrics, schema, and probes |
| `torch_side/` | PyTorch model implementations and training |
| `tf_side/` | TensorFlow/Keras models and training |
| `run.py` | Experiment scheduler; run from the project root |
| `analyze.py` | Tables, figures, and narrative; direct new outputs to a separate directory |
| `verify/` | Parity checks, training gates, and synthetic analysis fixtures |
| `demo/tools/` | Demo retraining and ONNX export commands |
| `docs/` | Methodology, operations, demo specification, review, and history |
| `environments/` | Separate framework requirements and installed-version inventories |
| `legacy/` | Preserved older code, outputs, parity checks, and historical figures |

## Inspect without training

Run commands from this directory. The interpreter paths below match the current `envs.json`; adapt them when moving to another machine.

```bash
python3 run.py --help
python3 -m demo.tools.retrain --help
/home/reubinars/miniconda3/envs/ml-env/bin/python analyze.py --help
/home/reubinars/miniconda3/envs/torch-env/bin/python -m common.data --selftest
```

See [verify/README.md](verify/README.md) for existing-artifact checks. Training gates, retraining, and export commands are listed separately in the [reproduction guide](docs/operations/reproduce.md).

## File organization

Original-path references inside released evidence are historical provenance. Use the [relocation map](docs/operations/relocation-map.json) to resolve moved files. See the [organization verification](docs/operations/organization-verification.md) for preservation and command checks.

## Demo

The interactive demo that runs the six exported ONNX models lives in a separate repository: [reubinars/skripsi-demo](https://github.com/reubinars/skripsi-demo). Its `demo_export/` is a byte-identical copy of the bundle produced by [`demo/tools/`](demo/tools/) at tag `demo-export-v1`.
