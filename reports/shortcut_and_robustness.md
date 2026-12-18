# Shortcut finding and robustness (MobileNetV3-Small)

All numbers on test subjects never seen in training. Thresholds are fixed on the
validation split (APCER <= 1%) and then frozen. Robustness rows use the first
150 test subjects (sorted ids) and degrade the *original* image before cropping.

## 1. The model was reading the file, not the face

A gradient-boosted classifier on file metadata only (no pixels) separates live from
spoof on test subjects with ROC AUC **1.000**; the JPEG quantisation table alone also
gives 1.000. In CelebA-Spoof, live images are web photos (small, heavily compressed);
spoof images come from the capture cameras (large, near-lossless).

Counterfactual: re-encode every test image with the same settings.

| Condition | Baseline APCER_max | Baseline BPCER | Debiased APCER_max | Debiased BPCER |
|---|---|---|---|---|
| clean | 0.6% | 0.3% | 2.9% | 1.1% |
| JPEG q90 (all) | 1.7% | 0.5% | 2.9% | 1.0% |
| JPEG q70 (all) | **32.9%** | 0.2% | 3.2% | 0.9% |
| JPEG q50 (all) | **69.2%** | 0.1% | 4.4% | 0.7% |
| downscale 0.5 | 1.6% | 2.3% | 2.9% | 3.7% |
| blur r=1.5 | 2.0% | 10.7% | 2.9% | **13.8%** |
| low light + noise | 11.5% | 9.8% | 8.1% | 5.9% |
| cheap phone (0.5x + JPEG q60) | **89.4%** | 0.03% | 5.0% | 2.0% |

Baseline: as soon as an attack image is compressed like a live one, most attacks pass.
An attacker only has to save the spoof photo as a lower-quality JPEG.

Fix (`configs/debiased.yaml`): class-blind capture-pipeline augmentation (random
downscale + JPEG q30-90 for both classes), so compression level carries no label
information. Cost: clean errors rise (test EER 0.30% -> 0.77%); the clean baseline
number was inflated by the shortcut, so this is the honest number.

Full test set, debiased, threshold from val: APCER_max 1.35% [0.70, 3.40],
BPCER 1.35% [1.00, 1.72], EER 0.77% [0.59, 0.98] (95% subject-bootstrap CIs).

## 2. What is still weak

* **Blur** rejects 13.8% of genuine users (motion blur, out-of-focus front cameras).
  Not fixed by training on it, on purpose: blur also erases spoof texture. Handled
  at the product level by an image-quality gate that asks for a retake.
* **Low light** still lets 8% of attacks through and rejects 6% of genuine users.
* Breakdowns by sensor quality have overlapping CIs; no sensor difference is claimed.
