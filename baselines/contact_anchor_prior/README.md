# Contact-Anchor Prior

This baseline trains an epitope-conditioned prior for CDR CA initialization. For each complex and target CDR it predicts per-residue contact probability, an approximate CA anchor coordinate in a local pre/post-anchor frame, and coordinate uncertainty. Inference selects high-confidence anchors and builds a closed CDR CA trace by piecewise linear interpolation through the selected predicted anchors.

The model input excludes native target CDR coordinates. Native target coordinates are kept only in label tensors for contact and coordinate supervision.

## Train

```bash
export CHIMERA_DATA_ROOT=/path/to/chimera-bench
python baselines/contact_anchor_prior/chimera_trainer.py --split epitope_group --cdr H3 --gpu 0
```

EGNN variant:

```bash
python baselines/contact_anchor_prior/chimera_trainer.py \
  --split epitope_group --cdr H3 --architecture egnn --gpu 5 --no-wandb
```

Useful smoke-test command:

```bash
python baselines/contact_anchor_prior/chimera_trainer.py \
  --data-root /data/wch/data/chimera-bench \
  --split epitope_group --cdr H3 --architecture egnn --gpu 5 \
  --max_epoch 1 --batch_size 4 --num_workers 0 \
  --train-limit 8 --val-limit 4 --test-limit 4 --no-wandb
```

## Evaluate

```bash
python baselines/contact_anchor_prior/evaluate_prior.py \
  --split epitope_group --cdr H3 \
  --checkpoint "$CHIMERA_DATA_ROOT/results/contact_anchor_prior/epitope_group/H3/checkpoints/best.pt"
```

Outputs are written under:

```text
$CHIMERA_DATA_ROOT/results/contact_anchor_prior/<split>/<cdr>/
$CHIMERA_DATA_ROOT/results/contact_anchor_prior_egnn/<split>/<cdr>/
```

The evaluator writes per-complex `.pt` predictions, `metrics.csv`, `metrics.json`, and `summary.json`. Metrics include contact precision/recall/F1, anchor RMSD on true contact residues, initialized CDR CA RMSD, linear-interpolation and Gaussian baselines, loop closure error, CA bond violation, steric clash rate, and epitope precision/recall/F1.

## Sample Cache

Dataset startup uses a split manifest cache by default:

```text
$CHIMERA_DATA_ROOT/cache/contact_anchor_prior/samples_v1_<split>_<split_part>_<scheme>.json
```

The manifest stores valid `(complex_id, cdr)` pairs for all six CDRs, so a full `H1 H2 H3 L1 L2 L3` run scans feature files once per split part and then reuses the cache. Limited smoke runs keep scanning only the limited IDs and do not build a full manifest.

Useful flags:

```bash
--refresh-sample-cache   # rebuild manifest
--no-sample-cache        # disable manifest use
--sample-cache-dir PATH  # override cache directory
```

## EGNN six-CDR run

```bash
cd baselines/contact_anchor_prior
ARCHITECTURE=egnn GPU=5 SPLITS="epitope_group" CDRS="H1 H2 H3 L1 L2 L3" \
  MAX_EPOCH=30 BATCH_SIZE=32 NUM_WORKERS=4 bash chimera_train.sh

python summarize_egnn_vs_baseline.py \
  --data-root /data/wch/data/chimera-bench \
  --split epitope_group
```

The summary CSV is written to `baselines/contact_anchor_prior/egnn_vs_baseline_epitope_group.csv`.
