# MNIST data

The shared loader reads original IDX files from `MNIST/raw/`. It pads raw 28×28 images to 32×32 before normalization to [-1, 1], splits training/validation by seed, and shares epoch ordering across the three arms.

From the project root: `python -m common.data --selftest` in an environment with NumPy. The original dataset contents were preserved. `SKRIPSI_DATA_DIR` can select a different dataset directory; run metadata and canonical corruptions must still agree with the chosen data.

Refer to `common/data.py`, the [protocol guide](../docs/methodology/protocol-v2.md), and the original run records for checksum evidence. Files under `cache/init/` and `cache/corrupt/` are preserved experimental inputs too.
