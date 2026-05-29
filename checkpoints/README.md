# Checkpoints

This directory stores the checkpoints used by the lightweight test/demo package.

Included files:

- `contact_anchor_prior_deepsets_geom_all_best.pt`: DeepSets contact-anchor prior, all CDRs, geometry regularization.
- `contact_anchor_prior_egnn_geom_all_best.pt`: EGNN contact-anchor prior, all CDRs, geometry regularization.
- `dymean_linear_init_epitope_group_best.pt`: vanilla dyMEAN trained with linear interpolation initialization on `epitope_group`.
- `dymean_egnn_prior_init_epitope_group_best.pt`: dyMEAN trained with EGNN-prior initialization on `epitope_group`.

Default behavior:

- `baselines/contact_anchor_prior/chimera_trainer.py --test_only` uses this directory when `--checkpoint` is omitted.
- `baselines/contact_anchor_prior/evaluate_prior.py` uses this directory when `--checkpoint` is omitted.
- `baselines/dymean/chimera_trainer.py --test_only` uses this directory when `--checkpoint` is omitted.

Passing `--checkpoint /path/to/file.pt` still overrides these defaults.
