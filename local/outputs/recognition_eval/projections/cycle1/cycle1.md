# Projection cycle 1

Manifest `fbe934091c1d20e1`. Seed 27. Frozen SigLIP `google/siglip-base-patch16-224`.
Reserved validation 238 and holdout 264. After Girls exclusion, 237 validation models and 263 holdout models remain eligible for both projections.
Training used 2072 models. Validation and holdout models were not used as anchors, positives, or negatives.

Configuration: linear 768 to 128 with bias, L2 normalization, cosine triplet margin 0.2, Adam learning rate 0.001, batch 128, negative mixture 60/30/10, max 40 epochs, early stopping patience 6 after epoch 8. Checkpoint selection used validation model-balanced balanced Top-1.

## Validation

Category: SigLIP balanced Top-1 0.864, projected 0.917. Separation 0.075 to 0.451. Best epoch 9 of 15. Runtime 27.5s.
Toe: SigLIP balanced Top-1 0.770, projected 0.971. Separation 0.028 to 0.680. Best epoch 14 of 20. Runtime 39.3s.

Validation targets were met: category balanced Top-1 at least 0.90, toe at least 0.85, both above SigLIP, and both separations improved.

Category validation recall after projection: Ballerinas 0.954, Boots 1.000, Heels 0.591, Loafers 0.955, Sandals 1.000 from 1 model, Shoes 1.000.
Toe validation recall after projection: pointed 0.983, round 0.930, square 1.000.

## Holdout

Scored once after the validation targets were met. No holdout tuning.

Category: SigLIP balanced Top-1 0.791, projected 0.858. Top-1 0.804 to 0.882.
Toe: SigLIP balanced Top-1 0.749, projected 0.845. Top-1 0.816 to 0.918.

Holdout category recall after projection: Ballerinas 0.950, Boots 0.990, Heels 0.671, Loafers 0.873, Sandals 0.688, Shoes 0.976.
Holdout toe recall after projection: pointed 0.989, round 0.924, square 0.623.

Holdout balanced Top-1 is below the validation targets. Those targets were validation checks, and the holdout was not used to change the configuration.

## Files

`cycle1.json`, `config.json`, `sub_category_cycle1.pt`, `toe_shape_cycle1.pt`.
