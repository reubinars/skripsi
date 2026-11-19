# Statistical analysis guide

The current analyzer summarizes classification, robustness, computational cost, determinism, BatchNorm configuration, batch size, and cross-architecture interactions. Original derived outputs remain in `analysis_v2/`.

The [Astra review](../reviews/2026-11-15-astra-review.md) documents open corrections:

- Main framework comparisons preserve pairing by seed; Stage 0 pooling needs seed-block analysis.
- A one-standard-error flag is not a conventional significance test or evidence of equivalence.
- Multiple comparisons and primary endpoints need explicit interpretation.
- Convergence summaries need achievement counts and treatment of runs not reaching the target.
- The V3 confidence-interval narrative contains a logic error.
- BatchNorm-collapse and kernel-overhead explanations need qualification as hypotheses.

Version corrected outputs separately under `analysis_revisions/`; keep raw observations and the original derived release unchanged. This guide records review status, not a corrected statistical implementation.
