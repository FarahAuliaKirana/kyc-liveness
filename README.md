# kyc-liveness

![CI](https://github.com/FarahAuliaKirana/kyc-liveness/actions/workflows/ci.yml/badge.svg)

Passive face liveness (presentation attack detection, PAD) for eKYC selfie checks, in plain
PyTorch. The model is small (MobileNetV3-Small, 1.5 M parameters), but the work is mostly about
**not fooling ourselves**: ISO/IEC 30107-3 metrics with subject-level confidence intervals, a
shortcut probe, unseen-attack evaluation, low-end-phone degradations, a serving path tested end
to end, and a decision policy priced in rupiah instead of ACER.

**The headline finding is a negative one.** The first model scored 0.30% EER on the test split,
yet a classifier that never sees a pixel, only file metadata, separates live from spoof with
ROC AUC 1.000. Re-encoding every test image at JPEG quality 50 let **69%** of attacks through
that model. Fixing it cost clean accuracy (EER 0.30% → 0.77%) and bought robustness
(JPEG q50: 69% → 4.4% of attacks accepted). The rest of this README is that story with numbers.

> Data: [CelebA-Spoof](https://github.com/Davidzhangyuanhan/CelebA-Spoof), non-commercial research
> licence. This repository contains **no images, no face crops and no trained weights**.

## Results at a glance

Debiased model, **test split** (300 subjects never seen in training), threshold frozen on
validation. 95% CIs come from a bootstrap that resamples *subjects*, not images.

| | Value | 95% CI |
|---|---|---|
| APCER, worst attack type (threshold: APCER ≤ 1% on val) | 1.35% | 0.70 – 3.40% |
| BPCER (genuine users rejected) | 1.35% | 1.00 – 1.72% |
| EER | 0.77% | 0.59 – 0.98% |
| Worst attack under cheap-phone capture (0.5× + JPEG q60) | 5.0% | 150-subject subset |
| **End to end through the API**, 600 test images: genuine accepted / attacks rejected | **89.0% / 84.3%** | rest → retry |
| End to end: attacks accepted / genuine rejected | **0 / 300 and 0 / 300** | each ≤ 1% (rule of three) |
| Cost per 1,000 onboarding attempts, accept / retry / reject vs. APCER-1% threshold | Rp 0.64 M vs Rp 2.19 M | assumptions below |
| Unseen attack types (leave-one-attack-out), attacks accepted | 3.4% (replay) to 15.6% (3D mask) | vs ≤ 0.5% for known types |
| Model size / CPU latency, batch 1, 1 thread: FP32 on ONNX Runtime (served) vs INT8 mixed | 6.1 MB, 3.5 ms vs 2.1 MB, 8.6 ms | INT8: 3× smaller, not faster |

## How it works

```mermaid
flowchart LR
    A[Selfie upload] --> B[EXIF upright<br/>max side 1024]
    B --> C[YuNet face detector<br/>on a 480 px copy]
    C -->|no face / 2nd large face| R1[retry + reason]
    C --> D[Crop aligned to the<br/>training box geometry]
    D --> E[Quality gate<br/>blur, brightness, face size]
    E -->|fails| R1
    E --> F[MobileNetV3-Small, ONNX Runtime<br/>attack probability]
    F --> G{Cost-optimal policy}
    G -->|score < t_accept| OK[accept]
    G -->|between| R2[retry / stronger check]
    G -->|score ≥ t_reject| NO[reject]
```

Everything that is not scored ends in **retry with a machine-readable reason**, never in a guess.

## What was found, and what was done about it

### 1. The model was reading the file, not the face

`scripts/probe_metadata.py` trains a gradient-boosted classifier on file metadata only (size,
aspect ratio, bytes per pixel, JPEG quantisation table). On test subjects it reaches **ROC AUC
1.000**; the JPEG quantisation table alone also gives 1.000. CelebA-Spoof live images are web
photos (small, heavily compressed); spoof images come from capture cameras (large,
near-lossless). In a real app every selfie goes through the same camera pipeline, so this cue
disappears, and an attacker can remove it on purpose.

Counterfactual test (`scripts/eval_robustness.py`): degrade the **original** image the same way
for every test sample, then crop and score. Attacks accepted (APCER, worst type) at the frozen
val threshold, 150 test subjects:

| Condition | Baseline | Debiased |
|---|---|---|
| clean | 0.6% | 2.9% |
| JPEG q70, all images | **32.9%** | 3.2% |
| JPEG q50, all images | **69.2%** | 4.4% |
| cheap phone (0.5× + JPEG q60) | **89.4%** | 5.0% |
| low light (gamma 2.2 + noise) | 11.5% | 8.1% |
| blur (Gaussian r = 1.5): *genuine* rejected | 10.7% | 13.8% (quality gate on val: 13.8% → **0%**) |

![Attacks accepted under each degradation, baseline vs debiased](reports/figures/robustness_apcer.png)

Fix: a **class-blind capture-pipeline augmentation** (random down-scaling + JPEG q30–90 for both
classes), so compression level carries no label information (`configs/debiased.yaml`). The clean
numbers got worse; the baseline's were inflated by the shortcut. Details:
[reports/shortcut_and_robustness.md](reports/shortcut_and_robustness.md).

### 2. New attack types are the real weakness

Leave-one-attack-out (`scripts/run_loao.ps1`): each model never sees one attack group in
training, early stopping **or** threshold selection (it is removed from val too), then is tested
on it.

| Held out | Unseen attacks accepted (95% CI, by subject) | Seen attacks accepted | EER, live vs unseen |
|---|---|---|---|
| print (photo, poster, A4) | **10.0%** (7.1 – 13.2) | 0.5% | 2.6% |
| replay (PC, tablet, phone) | **3.4%** (2.2 – 5.0) | 0.1% | 2.0% |
| paper cut masks | **4.0%** (1.8 – 6.3) | 0.2% | 3.0% |
| 3D mask (33 test subjects) | **15.6%** (8.6 – 23.1) | 0.1% | 6.7% |

New attack types get through 19 to 170 times more often than known ones. For prints, replays and
paper cuts the model still *ranks* most new attacks above genuine faces (EER 2–3%); what fails
is a threshold tuned on known attacks. 3D masks are harder on both counts (EER 6.7%): a mask
has a face's shape and shading, so the cues learnt from flat media do not carry over.

Does the accept / retry / reject policy help? Only sometimes, and this is worth stating
plainly. Policies chosen on val (which lacks the held-out group), unseen attacks accepted:

| Held out | Binary (APCER 1% on val) | Accept / retry / reject | Sent to retry | Genuine rejected (binary → 3-way) |
|---|---|---|---|---|
| print | 10.0% | **6.1%** | 20% | 0.45% → 0.03% |
| replay | 3.4% | **2.7%** | 15% | 1.00% → 0.12% |
| paper cut | 4.0% | 5.9% | 19% | 1.73% → 0.05% |
| 3D mask | 15.5% | 17.7% | 29% | 1.65% → 0.07% |

The cost-optimal policy always rejects far fewer genuine users, but its accept threshold is
looser than the strict APCER-1% one, so for paper cuts and 3D masks more unseen attacks get
through. The policy cannot fix what the model cannot see; making the model itself generalise
across attack types is the next modelling milestone.

### 3. The detector caused more friction than the model

With OpenCV's Haar cascade, 9% of genuine test selfies came back as `no_face`, against a model
BPCER of 1.35%. YuNet (OpenCV Zoo, 232 KB ONNX) run on a 480 px copy finds the right face in
**99.2%** of genuine val images with no wrong faces, in 23 ms. Detecting on the downscaled copy
was both faster and more accurate than full resolution. Its boxes are also close to the
RetinaFace boxes used for training crops; after a calibrated alignment the serving crop's
scores correlate 0.998 with the training crop's (train/serve skew).

| End to end, test images via HTTP | Haar | YuNet |
|---|---|---|
| Genuine accepted | 78% | **89.0%** |
| Attacks rejected | 53% | **84.3%** |
| Attacks accepted / genuine rejected | 0 / 0 | 0 / 0 |
| Median latency per request (CPU) | 49 ms | 41 ms (36 ms on ONNX Runtime) |

### 4. A quality gate that catches what the model gets wrong

The plain variance of the Laplacian could not tell blurred from clean crops (AUC 0.90–0.95).
A **re-blur ratio**, i.e. edge energy divided by edge energy after blurring once more, separates them
with AUC 0.999. At a 2% false-retry budget on clean genuine images it turns **all** of the
model's blur-induced false rejects (13.8%) into "please retake" instead of "rejected".

One idea was rejected on evidence: brightening dark crops before scoring halved dark false
rejects (6.0% → 2.7%) but **doubled accepted attacks** (3.3% → 6.0%).

Training-time low-light augmentation (`configs/debiased_lowlight.yaml`) was tried next and **not
adopted** either. It halved the EER on dark images (4.8% → 2.0%), so the model ranks dark faces
better, but at the val-chosen threshold it rejected more genuine users, clean (1.35% → 2.48%,
non-overlapping CIs) and dark (5.9% → 8.1%), and raised the three-way policy's cost (Rp 0.64 M →
0.81 M per 1,000 attempts). Dark captures stay with the quality gate's `too_dark` retry.
More in [reports/weaknesses.md](reports/weaknesses.md).

### 5. A decision priced in money, not ACER

`src/kyc_liveness/decision/cost_model.py` turns error *rates* into expected cost per attempt at
an assumed attack prevalence (the test split is 66% attacks; production is not). Thresholds are
searched on val (vectorised over all threshold pairs, checked against brute force).

**Assumptions (illustrative, not any company's figures):** 1% of attempts are attacks; an
accepted attack costs Rp 5,000,000; a rejected genuine user Rp 150,000; asking a genuine user
to retry Rp 10,000; sending an attack to a stronger check Rp 25,000, which stops 90% of them.

| Policy (chosen on val, test split) | Attacks accepted | Genuine rejected | Genuine asked to retry | Cost / 1,000 attempts |
|---|---|---|---|---|
| Binary, APCER ≤ 1% | 0.38% | 1.35% | – | Rp 2.19 M |
| Binary, cost-optimal | 1.56% | 0.48% | – | Rp 1.50 M |
| **Accept / retry / reject** | **0.32%** | **0.08%** | 1.5% | **Rp 0.64 M** |

Underestimating attack prevalence is the expensive mistake (tuned for 0.1%, facing 5%: +Rp 3.4 M
per 1,000 attempts), so the retry/reject share should be monitored as a signal of attack pressure.
See [reports/decision.md](reports/decision.md).

### 6. INT8: quantizing everything broke the model, and the runtime mattered more

Static post-training quantization (FX, onednn) of the whole network dropped val AUC from 0.9997
to **0.61**; on test it rejects 99% of genuine users. Quantizing one block at a time
(`scripts/quant_sensitivity.py`) put the damage in the earliest blocks (AUC 0.66 and 0.69 for
blocks 0 and 1, 0.98 for block 3; every later block ≥ 0.9995). They carry the fine,
low-amplitude texture that spoof evidence lives in (moiré, print dots). Keeping blocks 0–3 in
FP32 fixes it, and they hold only 0.7% of the parameters.

Full test split (CPU scores for both, each with its own val threshold; latency is batch 1,
median of 300 runs after 30 warm-up runs, laptop CPU):

| Model | Size | Latency, 1 thread | Latency, 4 threads | APCER_max | BPCER | EER |
|---|---|---|---|---|---|---|
| FP32, PyTorch (TorchScript) | 6.5 MB | 9.8 ms | 10.8 ms | 1.26% | 1.27% | 0.77% |
| INT8 mixed, PyTorch | **2.1 MB** | 8.6 ms | 8.2 ms | 1.62% | 1.60% | 0.82% |
| INT8 full, PyTorch | 2.1 MB | 10.6 ms | 8.3 ms | 0.91% | **99.0%** | 41.1% |
| **FP32, ONNX Runtime** (served) | 6.1 MB | **3.5 ms** | **2.0 ms** | same as FP32 | | |

INT8 mixed agrees with FP32 closely (score correlation 0.998, 0.2% of decisions flip) and its
errors stay inside FP32's confidence intervals, so the drop is not significant. But it buys
**size, not speed**: on this 1.5 M-parameter model the CPU time likely goes into memory traffic and
the float blocks, and switching the runtime to ONNX Runtime was 2.8× faster than INT8 in
PyTorch. Served model: FP32 on ONNX Runtime. INT8 mixed is the choice where download size
matters (on-device).

### 7. Explainability: a Grad-CAM hypothesis, tested

Mean Grad-CAM per attack type (averages over 96 crops, so no face is shown) put the strongest
print and replay evidence in the **corners** of the crop: bezels and paper edges, not the face.
Masks are judged from the face. If detection rested on the corners, an attacker could hold the
screen closer. A counterfactual tested it by cropping to the face only: attacks accepted
rose only from 1.2% to 2.7%, so the face texture still carries most of the evidence. Genuine
users paid instead (BPCER 1.3% → 7.0%), because the model knows one framing. That framing is
why the serving crop is aligned to the training box. Details and maps:
[reports/explainability.md](reports/explainability.md).

## Evaluation protocol

| | |
|---|---|
| Data | CelebA-Spoof, 2,000 subjects from the official train portion (stratified by dominant attack type), 121,699 images |
| Split | subject-disjoint 70 / 15 / 15: 1,398 / 302 / 300 subjects; a test asserts no subject crosses splits |
| Attack types | 10 (print: photo, poster, A4; paper cut: face, upper body, region mask; replay: PC, pad, phone; 3D mask) |
| Thresholds | always chosen on val, frozen, then applied to test |
| Metrics | ISO/IEC 30107-3: APCER per attack type and APCER_max (worst type), BPCER, EER, BPCER @ APCER 1%; ACER only for comparison (the 2023 edition advises against it) |
| Uncertainty | bootstrap over subjects (1,000 resamples); per-group CIs in every breakdown |
| Calibration | ECE 0.0084 (debiased, test) |

Per-group differences are only claimed when CIs do not overlap. For example, genuine users from
low-quality sensors look worse (BPCER 2.48% vs 1.25% for middle), but the intervals overlap
(1.13–4.12% vs 0.83–1.72%), so no difference is claimed.

## Reproduce

Windows, Python 3.12, CUDA GPU (an RTX 3050 6 GB was used). The virtual environment and the
dataset live **outside** the repo.

```powershell
py -3.12 -m venv $HOME\.venvs\kyc-liveness
& $HOME\.venvs\kyc-liveness\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[train,dev,serve]"   # serving alone: pip install ".[serve]"
copy .env.example .env      # then set KYC_DATA_DIR to your licensed CelebA-Spoof copy
pytest
```

Data (one-off; the archive is 74 split zip parts, ~72 GB):

```powershell
$D = $env:KYC_DATA_DIR
# index the split archive, then pick 2,000 subjects that sit inside few parts
python scripts/list_archive.py <CelebA_Spoof.zip.001> $D/archive_listing.csv
python scripts/select_subset.py <train_label.json> configs/subsets/train_2000_seed0.txt `
    --n 2000 --seed 0 --listing $D/archive_listing.csv
# resumable; copies each needed ~1 GB part locally before reading it
python scripts/extract_subset.py <CelebA_Spoof.zip.001> $D/archive_listing.csv `
    configs/subsets/train_2000_seed0.txt $D
python scripts/build_manifest.py $D/CelebA_Spoof configs/subsets/train_2000_seed0.txt $D/manifest.csv
python scripts/pack_crops.py $D $D/manifest.csv $D/packed/crop256_s1.5
```

The subject list used here is committed (`configs/subsets/train_2000_seed0.txt`), so the same
2,000 subjects and the same split can be rebuilt from a licensed copy.

Train and evaluate:

```powershell
python scripts/train.py configs/debiased.yaml
python scripts/evaluate.py runs/debiased_mnv3s          # test metrics, CIs, breakdowns
python scripts/probe_metadata.py $D $D/manifest.csv   # the shortcut probe
python scripts/eval_robustness.py runs/debiased_mnv3s   # degradations + counterfactual
python scripts/gradcam.py runs/debiased_mnv3s --compare runs/baseline_mnv3s
python scripts/eval_framing.py runs/debiased_mnv3s      # context-removal test
python scripts/plot_figures.py runs/debiased_mnv3s runs/baseline_mnv3s
python scripts/decide.py runs/debiased_mnv3s            # cost-based policies
powershell -File scripts/run_loao.ps1                   # leave-one-attack-out, 4 models
python scripts/quantize.py runs/debiased_mnv3s --variant mixed --with-fp32
python scripts/benchmark_latency.py runs/debiased_mnv3s
```

Serving:

```powershell
# YuNet: face_detection_yunet_2023mar.onnx from github.com/opencv/opencv_zoo (MIT)
python scripts/calibrate_serving.py runs/debiased_mnv3s --detector-path <yunet.onnx>
python scripts/build_serving.py runs/debiased_mnv3s --model fp32 --detector-path <yunet.onnx>
python scripts/e2e_serving.py serving/models/debiased_mnv3s_fp32

$env:KYC_SERVING_CONFIG = "serving/models/debiased_mnv3s_fp32/config.json"
uvicorn kyc_liveness.serve.app:app --port 8000
```

Docker (weights are mounted, never baked into the image). The image has **no PyTorch**: the
FP32 model is served as ONNX through ONNX Runtime, with preprocessing in PIL/numpy that matches
the training transform (tested; on 600 test images every decision was identical to the PyTorch
path). This also took serving off TorchScript, which torch 2.16 removed:

```powershell
docker build -t kyc-liveness .
docker run --rm -p 8000:8000 -v "${PWD}/serving/models/debiased_mnv3s_fp32:/models:ro" kyc-liveness
```

## API

`POST /liveness` with a multipart image (≤ 8 MB):

```json
{
  "decision": "retry",
  "score": null,
  "reasons": ["blurry"],
  "model_version": "debiased_mnv3s-fp32-633c6fafe39a",
  "request_id": "5f0c…",
  "latency_ms": 38.2
}
```

`decision` is `accept`, `retry` or `reject`; `score` is the attack probability (`null` when the
image never reached the model); `reasons` can be `no_face`, `multiple_faces`, `face_too_small`,
`blurry`, `too_dark`, `too_bright` or `uncertain`. `model_version` contains the SHA-256 prefix of
the model file, so every response traces back to one artefact. Images are decoded in memory and
never stored or logged. `GET /health` returns the model version.

## Repository layout

```
configs/                 YAML experiment configs (baseline, debiased, debiased_lowlight)
src/kyc_liveness/
  data/                  archive reader, subset, subject-disjoint split, manifest, crops,
                         packed dataset, transforms (incl. class-blind augmentations), LOAO
  models/                torchvision backbone with a single-logit head
  train/                 hand-written loop: AMP, warm-up + cosine, early stopping,
                         atomic checkpoints, full seeding, typed YAML config
  eval/                  ISO 30107-3 metrics, subject bootstrap, report, robustness suite,
                         Grad-CAM
  decision/              cost model and accept / retry / reject policy search
  quant/                 static PTQ with mixed precision, TorchScript and ONNX export
  serve/                 detectors + alignment, quality gate, ONNX Runtime scoring, service,
                         FastAPI app (no torch import)
scripts/                 CLI entry points (one per step above)
tests/                   unit tests on synthetic data: no faces, no weights needed
reports/                 write-ups behind the numbers in this README
docs/model_card.md       intended use, data, metrics, limitations, risks
```

Tests include metrics against hand-computed values, an overfit-one-batch training check, the
split-leakage test, a CSV round-trip regression and the HTTP contract. CI runs ruff, pytest on CPU
and a Docker build.

## Limitations

The short version (full list in the [model card](docs/model_card.md)):

- **Live images are celebrity web photos, not phone selfies.** The shortcut fix and the
  degradation suite narrow that gap but do not close it. No result here is evidence of
  performance on a real KYC flow.
- **Skin tone and other demographic factors were not measured.** CelebA-Spoof has no such labels.
- **Unseen attack types are the weak point**: 3.4% to 15.6% accepted when a type was never seen
  in training (3D masks worst), against ≤ 0.5% for known types.
- Illumination / environment labels exist only for attacks, so genuine-user error by lighting
  cannot be measured on this dataset.
- Passive single-frame liveness only: no defence against injection attacks (virtual cameras,
  deepfake streams) or deepfake replays, which need device and channel checks.

## License

Code: MIT. CelebA-Spoof and anything trained on it (weights, scores, crops) fall under the
dataset's non-commercial research licence and are not distributed here. YuNet: MIT (OpenCV Zoo).
