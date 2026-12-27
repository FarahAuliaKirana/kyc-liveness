# Model card: kyc-liveness `debiased_mnv3s`

Format after Mitchell et al., *Model Cards for Model Reporting* (2019). Numbers come from
`runs/debiased_mnv3s/` and the reports in [`reports/`](../reports); the weights are not published.

## Model details

| | |
|---|---|
| Task | Passive, single-frame face presentation attack detection (PAD) for selfie-based eKYC |
| Output | Probability that the image is a presentation attack (0 = genuine, 1 = attack) |
| Architecture | MobileNetV3-Small (torchvision, ImageNet-pretrained), classifier replaced by one logit; 1.52 M parameters |
| Input | 224 × 224 RGB face crop, 1.5 × the detector box, aligned to the training box geometry |
| Training | Binary cross-entropy, AdamW (lr 3e-4, wd 1e-4), 1-epoch warm-up + cosine, AMP, gradient clipping, early stopping on val (patience 4, best epoch 6), seed 0, deterministic; config `configs/debiased.yaml` |
| Key training choice | Class-blind capture-pipeline augmentation (random down-scaling + JPEG q30–90 on both classes) to remove a compression shortcut |
| Serving | FastAPI service: YuNet detector → aligned crop → quality gate → model (ONNX Runtime, no PyTorch) → accept / retry / reject |
| Versions | `model_version` = run, variant and SHA-256 prefix of the model file (e.g. `debiased_mnv3s-fp32-633c6fafe39a`) |
| Author | Student portfolio project, 2026. Not a product. |
| Licence | Code MIT. Weights and scores fall under the CelebA-Spoof non-commercial research licence and are not distributed. |

## Intended use

- **Intended:** research and demonstration of how a liveness model for selfie onboarding should
  be trained, measured and wrapped. A starting point for a team that would retrain and
  revalidate on its own capture data.
- **Intended users:** ML engineers and reviewers reading the code and the evaluation.

### Uses that are out of scope

- **Any production identity decision**, including onboarding real customers, without
  retraining and validating on data from the target app, devices and population.
- **As the only control.** It is one signal: face matching against the ID, document checks,
  device integrity and fraud monitoring are still needed.
- **Injection attacks** (virtual cameras, emulators, manipulated video streams) and
  **deepfakes**: the model only judges what the camera *appears* to see.
- **Video or active liveness** (blink, head turn): the model scores one frame.
- **Face recognition, age, emotion or any attribute inference.**
- **Surveillance**, or scoring people who have not chosen to verify themselves.
- Commercial use of the weights: blocked by the dataset licence.

## Factors

| Factor | Covered | How |
|---|---|---|
| Attack type | Yes | 10 types in 4 groups (print, paper cut, replay, 3D mask); APCER per type, plus leave-one-attack-out |
| Capture sensor quality | Yes | CelebA-Spoof label (low / middle / high); APCER and BPCER per level with CIs |
| Illumination, environment | Attacks only | CelebA-Spoof labels these for spoof images only, so genuine-user error by lighting cannot be measured here |
| Image degradations | Synthetic | JPEG, down-scaling, blur, low light + noise applied to originals |
| **Skin tone, age, gender** | **No** | CelebA-Spoof has no such labels; see *Ethical considerations* |
| Real phones, real users | No | Live images are celebrity web photos |

## Metrics

ISO/IEC 30107-3 terms, with attack = positive class:

- **APCER**, the share of attacks accepted as genuine, reported per attack type. **APCER_max** is the
  worst type, which is what an attacker would pick.
- **BPCER**, the share of genuine users rejected.
- **EER**, the point where APCER = BPCER (threshold-free ranking quality).
- **BPCER @ APCER = 1%**, the cost in genuine users of a fixed security level.
- ACER only for comparison with older work; ISO/IEC 30107-3:2023 advises against it.

Thresholds are **always chosen on validation and frozen** before test. 95% confidence intervals
come from a bootstrap over **subjects** (1,000 resamples), because images of one person are not
independent.

For deployment, error rates are turned into **expected cost per attempt** (see
[reports/decision.md](../reports/decision.md)), and the threshold becomes a pair: accept,
retry / escalate, or reject.

## Evaluation data

- CelebA-Spoof, **2,000 subjects** sampled from the official train portion, stratified by
  dominant attack type: 121,699 images.
- **Subject-disjoint** split (a test checks no subject crosses splits). Test: 300 subjects, 18,250
  images, 6,002 genuine and 12,248 attacks across 10 attack types.
- Validation (302 subjects) is used for early stopping, thresholds, policy search, quality-gate
  thresholds and serving calibration. It is never used for reporting.

## Training data

The same 2,000-subject sample: train split of 1,398 subjects, 85,220 images, 66% attacks. Face
crops come from the dataset's bounding boxes (RetinaFace-style), square at 1.5 × box side,
packed at 256 px; training uses a random resized crop to 224 (scale 0.8–1.0) plus colour, flip and the class-blind capture-pipeline augmentation.

## Quantitative analysis

### Test split, threshold for APCER ≤ 1% on val (t = 0.065)

| Metric | Debiased (this model) | Baseline (no shortcut fix) |
|---|---|---|
| APCER_max | 1.35% [0.70, 3.40] | 0.63% [0.18, 1.91] |
| BPCER | 1.35% [1.00, 1.72] | 0.47% [0.28, 0.69] |
| EER | 0.77% [0.59, 0.98] | 0.30% [0.20, 0.42] |
| ECE (calibration) | 0.0084 | 0.0016 |

The baseline looks better on clean data because it exploits a compression shortcut, which the
next table exposes.

### Per attack type, APCER (test)

| print: photo / poster / A4 | paper cut: face / upper body / region | replay: PC / pad / phone | 3D mask |
|---|---|---|---|
| 0.59% / 1.35% / 0.33% | 0.00% / 0.16% / 0.00% | 1.25% / 0.00% / 0.00% | 0.00% |

The weakest types are posters and PC-screen replays; their CIs reach 3.3% and 2.6%.

### Per sensor quality (test)

| Sensor | Subjects | APCER | BPCER |
|---|---|---|---|
| low | 45 | 0.00% | 2.48% [1.13, 4.12] |
| middle | 224 | 0.29% [0.07, 0.57] | 1.25% [0.83, 1.72] |
| high | 12 | 0.41% [0.00, 1.92] | 2.55% [0.52, 5.39] |

Genuine users on low-quality sensors appear to be rejected about twice as often, but the
intervals overlap, so this is a **watch item, not a finding**. The "high" group has only 12
subjects, so its estimates are not reliable.

### Robustness (150 test subjects, same degradation for every image)

| Condition | APCER_max | BPCER |
|---|---|---|
| clean | 2.9% | 1.1% |
| JPEG q50 | 4.4% (baseline: 69.2%) | 0.7% |
| cheap phone (0.5× + JPEG q60) | 5.0% (baseline: 89.4%) | 2.0% |
| low light + noise | 8.1% | 5.9% |
| blur r = 1.5 | 2.9% | 13.8%; the quality gate sends these to retry instead (val: 0% rejected after the gate) |

### Unseen attack types (leave-one-attack-out)

A separate model is trained without one attack group, which is also removed from validation.

| Held out | Unseen attacks accepted (95% CI, by subject) | Seen attacks accepted | EER, live vs unseen |
|---|---|---|---|
| print (photo, poster, A4) | **10.0%** (7.1 – 13.2) | 0.5% | 2.6% |
| replay (PC, tablet, phone) | **3.4%** (2.2 – 5.0) | 0.1% | 2.0% |
| paper cut masks | **4.0%** (1.8 – 6.3) | 0.2% | 3.0% |
| 3D mask (33 test subjects) | **15.6%** (8.6 – 23.1) | 0.1% | 6.7% |

3D masks have only 33 test subjects, hence the wide interval. The accept / retry / reject policy
lowers unseen-attack acceptance for prints and replays but raises it for paper cuts and 3D
masks; see the README.

An auxiliary loss meant to improve this (genuine embeddings pulled together, attacks pushed a
margin away) was tested with the same protocol and **not adopted**: unseen paper cuts rose from
4.0% to 6.4% accepted and 3D masks from 15.6% to 22.2% at the val threshold, with no measurable
gain in any group at an equal genuine rejection rate. It does not measurably help on known
attacks either (three seeds, equal training length). See `reports/weaknesses.md`.

### Explainability and framing

Mean Grad-CAM puts print and replay evidence partly on the crop's edges (bezels, paper edges)
and mask evidence on the face. Cropping to the face alone raises attacks accepted only from
1.2% to 2.7%, but genuine users rejected from 1.3% to 7.0%: the model depends on the trained
framing (1.5 × the face box), which the service restores by aligning its crop. See
[reports/explainability.md](../reports/explainability.md).

### End to end through the API (600 test images, CPU)

89.0% of genuine users accepted, 84.3% of attacks rejected. Attacks accepted: 0 of 300.
Genuine users rejected: 0 of 300 (95% upper bound ≈ 1% each). The rest were asked to retry,
mostly for image quality. Median latency: 36 ms on ONNX Runtime.

## Ethical considerations

- **Demographic bias is unmeasured.** PAD models have shown different error rates across skin
  tones, partly because texture and colour cues depend on skin reflectance and on camera
  exposure. CelebA-Spoof subjects are celebrities and have no skin-tone, age or gender labels,
  so **no fairness claim can be made**. Before any use, BPCER and the retry rate should be
  measured per skin-tone group, for example with the Monk scale or the Individual Typology
  Angle (ITA) estimated from the face crop, with subject-level CIs.
- **The harm is asymmetric and falls on genuine users.** A false reject or repeated retries can
  block someone from a financial service. Low-light and low-end-device captures are worse
  (BPCER 5.9% in low light), and these correlate with income. A retry path and a human review
  fallback are needed; a hard reject should never be the only outcome.
- **Privacy.** The service decodes the image in memory and does not store or log it. Training
  data are faces of real people, used under a research licence; no images or crops are
  redistributed.
- **Dual use.** The evaluation tells an attacker which attacks work best (posters, screen
  replays, unseen attack types). It is published at a level of detail common in the PAD
  literature and contains no attack tooling.

## Caveats and recommendations

1. **Domain gap.** Web photos are not phone selfies. Collect consented selfies from target
   devices, including low-end Android phones, and revalidate before trusting any number here.
2. **Unseen attacks.** Expect much worse performance on attack types missing from training
   (3.4% to 15.6% accepted; 3D masks worst). Track the retry / reject rate in production as an attack-pressure
   signal, and retrain when new attack types appear.
3. **Threshold depends on prevalence and costs.** The cost assumptions (1% attack prevalence,
   Rp 5 M per accepted attack, Rp 150 k per rejected genuine user) are illustrative; re-run
   `scripts/decide.py` with real figures. Underestimating prevalence is the expensive error.
4. **Pair it with an injection-attack defence** (device attestation, camera-stream integrity);
   passive PAD does not see injected frames.
5. **INT8 variant:** keep the first four blocks in FP32; quantizing them collapses the model
   (val AUC 0.9997 → 0.61). The mixed-precision variant is 3× smaller (2.1 MB) with errors inside
   FP32's confidence intervals, but not faster on CPU; the served model is FP32 on ONNX Runtime
   (3.5 ms per image, 1 thread).
