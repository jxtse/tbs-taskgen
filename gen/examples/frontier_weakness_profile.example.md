---
profile_id: frontier-weakness-example-v1
student: <frontier reasoning models and harnesses>
preferred: [FRW01, FRW02, FRW03]
---
# Example frontier weakness profile (generic template; keep production profiles outside the repo)

Point `difficulty.profile_path` at your internal frontier profile to target mechanisms where strong reasoning agents
still fail legitimately (coupled multi-stage inverse/joint estimation, regime-shifted hidden generalization,
per-stratum/tail fidelity, structural identifiability, numerical stability invariants, cross-representation coupling).

## FRW01 Coupled multi-stage inverse or joint estimation
- When it fails: decomposing coupled equations into frozen sequential stages biases downstream targets.
- Lever: joint or iteratively coupled estimation derived from the paper's principles.
- Show it: decoupled mid baseline fails hidden metrics on every seed; joint reference clears with margin.
- Forbidden: banning standard tools; knife-edge tolerances.

## FRW02 Regime-shifted hidden generalization under real degeneracy
- When it fails: public-tuned heuristics collapse under disclosed harder physical/statistical regimes.
- Lever: disclosed hidden regime axis (conditioning, dimensionality, censoring, stiffness, heteroscedasticity).
- Show it: public-tuned baseline passes public and fails hidden; principled reference passes both.
- Forbidden: undisclosed shifts; regimes outside method validity.

## FRW03 Per-entity or tail fidelity under heterogeneity
- When it fails: aggregate metrics look good while hard strata, tails, or low-SNR objects fail.
- Lever: score the scientifically hard stratum/tail directly using the paper's weighting/shrinkage/stabilization.
- Show it: unweighted/bulk mid baseline fails the hard stratum; reference passes every seed with margin.
- Forbidden: single-point noise traps; thresholds at numerical floor.

## Forbidden artificial difficulty (all entries)
Ambiguous statements, hidden requirements, undocumented format traps, thresholds at the reference's numerical floor,
pure time pressure, or mentioning this profile in any solver-visible task file.
