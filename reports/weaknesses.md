# Remaining weaknesses: what was tried, what worked, what is left

Every number here is from validation images unless marked "test". Fixes were
measured before being kept; two that looked good on one metric were rejected.

## 1. Face detection was the largest source of friction

Haar alone found the right face in 91.2% of genuine val images (attacks: 72%);
end to end, 9% of genuine test selfies were sent back with `no_face`, far more
than the model's own false rejects (BPCER 1.35%). Missed faces are not smaller
(median face/image ratio 0.51 vs 0.52 for found faces): they are tilted or turned.

| Detector | Genuine: right face | Genuine: wrong face | Attacks: right face |
|---|---|---|---|
| Haar `default` | 91.2% | 1.6% | 72.0% |
| + histogram equalisation | 90.4% | 2.4% | 69.2% (worse) |
| + `alt2` fallback | 92.4% | 1.6% | 76.8% |
| **+ `alt2` + rotations +/-20 deg (stricter vote)** | **94.8%** | **2.0%** | **82.0%** |
| everything, looser votes | 95.2% | 2.4% | 85.6% (wrong faces on attacks 4.0%) |

The Haar chain was then compared with YuNet, OpenCV's CNN face detector (OpenCV
Zoo, MIT licence, 232 KB ONNX), on a fresh sample of 1,000 val images:

| Detector | Genuine: right | Genuine: wrong | Genuine: 2nd big face | Attacks: right | Time / image |
|---|---|---|---|---|---|
| Haar chain | 93.8% | 2.8% | 4.8% | 83.6% | 36 ms |
| YuNet, full resolution | 97.8% | 0.2% | 1.0% | 93.7% | 64 ms |
| **YuNet on a 480 px copy** | **99.2%** | **0.0%** | **0.6%** | **96.6%** | **23 ms** |
| YuNet on a 320 px copy | 98.8% | 0.2% | 0.2% | 97.0% | 14 ms |

Detecting on a downscaled copy is both faster and more accurate (the detector's
anchors suit faces that fill a moderate share of the input). **Kept: YuNet at
480 px**; Haar stays available as a no-download fallback. The ONNX file is not
committed; `build_serving.py` copies it into the serving folder that is mounted
into the container.

YuNet's boxes are also closer to the training (RetinaFace) boxes: side ratio
1.06 vs 1.17 for Haar, and after alignment the serving crop's scores correlate
0.998 with the training crop's (Haar: 0.993). Thresholds are re-chosen on val
scores taken through the real serving path (detector crop + quality gate).

**End to end, test images through the HTTP API** (`scripts/e2e_serving.py`,
300 genuine + 300 attack images, FP32 model, CPU):

| | Haar (200 images) | YuNet (600 images) |
|---|---|---|
| Genuine accepted | 78% | **89.0%** |
| Genuine rejected | 0% | **0%** |
| Attacks rejected | 53% | **84.3%** |
| Attacks accepted | 0% | **0%** |
| Median latency per request | 49 ms | **41 ms** |

The remaining 11% of genuine retries are mostly the quality gate working as
designed (~4% false-retry budget) and `face_too_small` (2.7%): CelebA live images
are web photos with small faces, which a KYC selfie flow rarely produces.

## 2. Low light: a test-time fix that helps attackers

Darkened val crops (gamma 2.2 + noise), threshold from val at APCER 1%:

| | BPCER | APCER |
|---|---|---|
| clean | 2.0% | 1.0% |
| dark | 6.0% | 3.3% |
| dark + auto-gamma before scoring | 2.7% | **6.0%** |

Brightening dark crops halves false rejects but nearly doubles accepted attacks,
and an accepted attack costs ~33x a rejected genuine user in the cost model.
**Rejected.** Instead: class-blind `RandomLowLight` training augmentation
(`configs/debiased_lowlight.yaml`, p = 0.25, gamma 1.4–2.6 plus noise).

Result, full test split and the same 150-subject degradation suite:

| | Debiased | + low-light augmentation |
|---|---|---|
| Clean: genuine rejected (BPCER) | **1.35%** [1.00, 1.72] | 2.48% [1.96, 3.06] |
| Clean: worst attack accepted (APCER_max) | 1.35% | 0.98% |
| Dark: EER | 4.80% | **2.04%** |
| Dark: APCER_max / BPCER at the frozen threshold | 8.1% / 5.9% | 8.1% / 8.1% |
| Cheap phone: APCER_max / BPCER | 5.0% / 2.0% | 2.9% / 4.3% |
| Three-way policy cost per 1,000 attempts | **Rp 0.64 M** | Rp 0.81 M |

The augmentation teaches the model to *rank* dark faces better (EER halved), but the
val-chosen threshold moves (0.065 → 0.026) and more genuine users are rejected, clean
and dark. Best epoch was 3, so the gain may also come from less training rather than
the augmentation. **Not adopted**; dark captures stay with the quality gate's
`too_dark` retry. A threshold or calibration per capture condition is the next thing
to try, since the ranking improved.

## 3. Unseen attack types (leave-one-attack-out)

Each model never saw the held-out group in training, early stopping or threshold
choice (test, full split):

| Held out | APCER unseen (95% CI, by subject) | APCER seen | EER live vs unseen |
|---|---|---|---|
| print | **10.0%** (7.1 – 13.2) | 0.5% | 2.6% |
| replay | **3.4%** (2.2 – 5.0) | 0.1% | 2.0% |
| paper cut | **4.0%** (1.8 – 6.3) | 0.2% | 3.0% |
| 3D mask | **15.6%** (8.6 – 23.1), 33 subjects | 0.1% | 6.7% |

The EER on unseen attacks stays low, so the model still *ranks* most new attacks
above genuine faces; what fails is the threshold, tuned on known attacks. The
three-way policy (chosen on val, which also lacks the group) helps for some groups only:

| Held out | Policy | Unseen accepted | Unseen to retry | Genuine rejected |
|---|---|---|---|---|
| print | binary APCER 1% | 10.0% | - | 0.45% |
| print | accept/retry/reject | **6.1%** | 20.4% | 0.03% |
| replay | binary APCER 1% | 3.4% | - | 1.00% |
| replay | accept/retry/reject | **2.7%** | 14.8% | 0.12% |
| paper cut | binary APCER 1% | 4.0% | - | 1.73% |
| paper cut | accept/retry/reject | 5.9% | 19.0% | 0.05% |
| 3D mask | binary APCER 1% | 15.5% | - | 1.65% |
| 3D mask | accept/retry/reject | 17.7% | 29.4% | 0.07% |

For paper cuts and 3D masks the three-way policy lets *more* unseen attacks through:
its cost-optimal accept threshold is looser than the strict APCER-1% one. It always
rejects far fewer genuine users, but it is not a defence against unseen attacks.
3D masks are also harder to rank (EER 6.7%): a mask has a face's shape and shading.

Mitigated, not solved: the remaining accepted unseen attacks score low and need a
model that generalises across attack types (see next steps).
