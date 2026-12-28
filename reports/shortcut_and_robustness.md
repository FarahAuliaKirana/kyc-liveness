# Shortcut finding and robustness (MobileNetV3-Small)

All numbers on test subjects never seen in training. Thresholds are fixed on the
validation split (APCER <= 1%) and then frozen. Robustness rows use the first
150 test subjects (sorted ids) and degrade the *original* image before cropping.

"Debiased" is the served model: `configs/debiased_20ep.yaml`, 20 epochs, seed 1.

## 1. The model was reading the file, not the face

A gradient-boosted classifier on file metadata only (no pixels) separates live from
spoof on test subjects with ROC AUC **1.000**; the JPEG quantisation table alone also
gives 1.000. In CelebA-Spoof, live images are web photos (small, heavily compressed);
spoof images come from the capture cameras (large, near-lossless).

Counterfactual: re-encode every test image with the same settings.

| Condition | Baseline APCER_max | Baseline BPCER | Debiased APCER_max | Debiased BPCER |
|---|---|---|---|---|
| clean | 0.6% | 0.3% | 1.7% | 0.9% |
| JPEG q90 (all) | 1.7% | 0.5% | 1.7% | 0.8% |
| JPEG q70 (all) | **32.9%** | 0.2% | 2.6% | 0.7% |
| JPEG q50 (all) | **69.2%** | 0.1% | 2.8% | 0.7% |
| downscale 0.5 | 1.6% | 2.3% | 1.7% | 3.0% |
| blur r=1.5 | 2.0% | 10.7% | 1.7% | **11.8%** |
| low light + noise | 11.5% | 9.8% | 7.0% | 5.7% |
| cheap phone (0.5x + JPEG q60) | **89.4%** | 0.03% | 2.5% | 1.4% |

Baseline: as soon as an attack image is compressed like a live one, most attacks pass.
An attacker only has to save the spoof photo as a lower-quality JPEG.

Fix (`configs/debiased.yaml`): class-blind capture-pipeline augmentation (random
downscale + JPEG q30-90 for both classes), so compression level carries no label
information. Cost: clean errors rise (test EER 0.30% -> 0.53%); the clean baseline
number was inflated by the shortcut, so this is the honest number.

Full test set, debiased, threshold from val: APCER_max 1.04% [0.50, 2.16],
BPCER 1.02% [0.72, 1.34], EER 0.53% [0.40, 0.70] (95% subject-bootstrap CIs).

## 2. Longer training made it more robust, not just more accurate

The previous served model used the same recipe but stopped early (best epoch 6). The new one was
picked by validation EER among three 20-epoch seeds, and the comparison rule was written down
before any robustness result. Same images, paired subject bootstrap:

| Condition | EER, previous | EER, new | Difference, pp (95% CI) |
|---|---|---|---|
| clean | 0.73% | 0.51% | -0.22 (-0.49 to 0.00) |
| JPEG q90 | 0.73% | 0.56% | -0.17 (-0.48 to 0.00) |
| JPEG q70 | 1.06% | 0.70% | **-0.37 (-0.64 to -0.10)** |
| JPEG q50 | 1.03% | 0.86% | -0.17 (-0.50 to 0.00) |
| downscale 0.5 | 1.57% | 1.16% | **-0.41 (-0.74 to -0.04)** |
| blur r=1.5 | 2.63% | 2.07% | **-0.56 (-1.11 to -0.04)** |
| low light + noise | 4.80% | 3.43% | **-1.37 (-2.10 to -0.80)** |
| cheap phone | 1.93% | 1.16% | **-0.76 (-1.04 to -0.36)** |

No condition got worse. The other two seeds were also better than the previous model in every
condition except one (seed 0 at JPEG q90: 0.76% vs 0.73%), but errors at the frozen threshold vary
by seed: in low light the worst attack type is accepted 5.2%, 7.0% and 15.7% of the time for
seeds 0, 1 and 2. The intervals above cover test subjects, not that seed-to-seed variation.

## 3. What is still weak

* **Blur** rejects 11.8% of genuine users (motion blur, out-of-focus front cameras).
  Not fixed by training on it, on purpose: blur also erases spoof texture. Handled
  at the product level by an image-quality gate that asks for a retake.
* **Low light** still lets 7% of the worst attack type through and rejects 6% of genuine users.
* Breakdowns by sensor quality have overlapping CIs; no sensor difference is claimed.
