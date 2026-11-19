# Pipeline v2 protocol map

Run from the project root. `common/` supplies framework-independent NumPy inputs and evaluation metrics. Each run uses a separate process. The arms are `pt_loop`, `tf_tape`, and `tf_fit`.

| Stage | Purpose | Original records |
|---|---|---:|
| 0 | Eight Custom variants, two arms, five seeds | 80 |
| A | Three architectures, three arms, ten seeds | 90 |
| A determinism | One additional seed-0 run per cell | 9 |
| B | Two TensorFlow arms, alternative BN configuration, ten seeds | 20 |
| C | Three architectures, three arms, batch 32, five seeds | 45 |

The original records use MNIST, 15 epochs, learning rate 0.001, and batch 128 except Stage C. Custom V0 is the reference used in the main experiment. Read [deviations.md](deviations.md) for the observed-result selection-rule revision.

The scheduler and shared run specification are the executable configuration sources. See [the original v2 guide](../history/README-v2-original.md) and [implementation brief](../history/BRIEF-UNTUK-CLAUDE-CODE.md) for historical instructions. Their file locations predate organization; current commands are in [reproduce.md](../operations/reproduce.md).

This organization change preserves the protocol and original artifacts. Numerical parity, precision, statistical, and measurement qualifications remain open in [the review](../reviews/2026-11-15-astra-review.md).
