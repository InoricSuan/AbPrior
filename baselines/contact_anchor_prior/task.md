# Contact-Anchor Prior for CDR Initialization

## Motivation

Current CDR coordinate initialization strategies are usually one of two extremes:

- DiffAb-style initialization starts from heavily noised CDR coordinates, leaving the model to rediscover the binding region from scratch.
- dyMEAN-style initialization uses anchor-based linear interpolation, which closes the loop but does not encode where the epitope is likely to be contacted.

Inspired by ConTact's contact-first idea, this task proposes a lightweight prior model that predicts a small set of high-confidence CDR contact anchors from the antigen epitope and antibody framework. These anchors can guide interpolation or other loop initialization methods before a downstream generator refines the full CDR structure and sequence.

## Core Idea

Learn an epitope-conditioned CDR contact-anchor prior:

```text
epitope + framework anchors + CDR type/length
        -> high-confidence CDR contact anchor positions
        -> constrained CDR coordinate initialization
        -> downstream generator refinement
```

The prior is not intended to generate the entire CDR loop. It predicts only which CDR positions should likely contact the epitope and approximately where their CA atoms should lie.

## Inputs

For each target CDR:

- Antigen epitope residues:
  - CA coordinates
  - residue type features
  - optional local geometric features
- Framework context:
  - pre-CDR anchor CA coordinate
  - post-CDR anchor CA coordinate
  - nearby framework residues
  - antibody chain orientation
- CDR metadata:
  - CDR type: `H1`, `H2`, `H3`, `L1`, `L2`, `L3`
  - CDR length
  - residue index inside the CDR

Avoid using GT CDR coordinates as model input.

## Outputs

For each CDR residue index `i = 1..L`, predict:

```text
p_i        contact-anchor confidence
mu_i       predicted CA anchor coordinate in R^3
sigma_i    coordinate uncertainty
```

Optional multi-modal version:

```text
p_i
{pi_ik, mu_ik, sigma_ik}_{k=1..K}
```

where each mixture component represents a plausible contact pose.

## Supervision

Build labels from native antibody-antigen complexes:

```text
contact_i = 1 if min_dist(CDR_i_CA, epitope_CA) < 8 A
contact_i = 0 otherwise
```

Coordinate regression should be weighted toward true contact residues:

```text
L_contact = BCEWithLogits(p_i, contact_i)
L_coord   = contact_i * Huber(mu_i, GT_CDR_i_CA)
```

If uncertainty is predicted, use Gaussian NLL:

```text
L_coord = contact_i * NLL(GT_CDR_i_CA | mu_i, sigma_i)
```

Recommended total objective:

```text
L = L_contact
  + lambda_coord * L_coord
  + lambda_calib * L_uncertainty_calibration
  + lambda_div * L_anchor_diversity
  + lambda_geom * L_geometry_regularization
```

## Initialization From Predicted Anchors

After predicting anchor candidates:

1. Select high-confidence anchors:

```text
A = {(i, mu_i, sigma_i) | p_i > threshold and sigma_i is small}
```

2. Construct ordered control points:

```text
framework_pre_anchor
selected CDR contact anchors ordered by residue index
framework_post_anchor
```

3. Initialize the full CDR CA trace using one of:

- piecewise linear interpolation
- cubic spline interpolation
- constrained B-spline
- distance-geometry optimization
- differentiable loop-closure optimization

4. Apply geometric constraints:

- CA-CA distance near 3.8 A
- loop closure to both framework anchors
- no severe steric clash with antigen/framework
- predicted contact anchors remain close to `mu_i`
- optional attraction to epitope for high-confidence anchors

This produces a contact-aware initial CDR backbone that can replace Gaussian noise or plain linear interpolation.

## Integration Targets

### dyMEAN-style generator

Replace template/linear interpolation initialization:

```text
template = contact_anchor_prior(epitope, framework, cdr_type, length)
```

Then let dyMEAN refine coordinates and predict sequence.

### DiffAb-style generator

Replace pure Gaussian initial coordinates with prior-centered noise:

```text
x_T = anchor_prior_sample + sigma * epsilon
```

This keeps stochasticity while starting near a plausible epitope-contacting region.

## Evaluation Plan

Evaluate the prior before integrating it into a full generator.

Initialization-only metrics:

- CA RMSD from initialized CDR to native CDR
- anchor RMSD on true contact residues
- contact precision/recall/F1
- epitope F1
- loop closure error
- CA-CA bond length violation
- steric clash rate
- diversity across samples

Compare against:

- Gaussian/noised initialization
- framework-anchor linear interpolation
- spline interpolation without contact anchors

Downstream metrics after generator refinement:

- AAR / CAAR
- CDR RMSD
- TM-score
- fnat
- iRMSD
- DockQ
- epitope F1
- CHIMERA-S / CHIMERA-B

## Milestones

1. Implement label extraction for per-CDR contact residues and GT contact-anchor coordinates.
2. Implement a simple equivariant epitope/framework encoder.
3. Train single-Gaussian anchor predictor for one CDR type, starting with H3.
4. Build anchor-constrained interpolation and compare initialization-only metrics.
5. Extend to all six CDRs.
6. Add uncertainty and/or mixture output for multi-modal contact poses.
7. Integrate into dyMEAN-style initialization.
8. Integrate into DiffAb-style noisy initialization.
9. Run CHIMERA-Bench split-level evaluation.

## Key Risks

- Epitope alone is insufficient; framework anchors and CDR length must be included.
- Single-point regression may average multiple valid binding poses. Use mixture or diffusion/flow prior if this appears.
- Anchor predictions may improve contact placement but hurt loop closure unless geometry constraints are enforced.
- Training and inference must both use predicted anchors, not GT CDR coordinates, to avoid leakage.

## Working Hypothesis

A contact-anchor prior should provide a better starting point than Gaussian noise or plain linear interpolation because it places the initial CDR trace closer to the epitope-contacting manifold while preserving downstream generator flexibility.
