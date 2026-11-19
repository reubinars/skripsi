# Measurement definitions and evidence

The code records classification metrics from shared confusion-matrix utilities, per-epoch training and validation time, memory counters, batch-128 throughput, batch-one execution time, synchronized per-request percentiles, and GPU snapshots.

Before citing them, consult the [Astra review](../reviews/2026-11-15-astra-review.md):

- Original headline memory compares PyTorch reserved bytes with TensorFlow in-use bytes. Both allocated/in-use counters are available for revised analysis; they still have framework-specific accounting limits.
- The batch-one mean is measured over a sequence; p50/p95 use a separate synchronized protocol. These are not application end-to-end latency measurements.
- TF Fit timings include repeated one-epoch `fit` setup. The setup contribution has not been isolated.
- Thermal readings are snapshots, not time-weighted training utilization.
- Matching Adam and BN exposed arguments does not make update semantics identical; TF32 precision was not fully aligned.

Original `analysis_v2/` files and demo research summaries retain their original labels. No measurement correction was implemented as part of organization.
