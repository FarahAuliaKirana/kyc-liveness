# Where the evidence sits: Grad-CAM, then a test of what it suggested

Grad-CAM shows where a model looks; it does not show what the model *needs*. So
each Grad-CAM observation here is treated as a hypothesis and checked with a
counterfactual on the scores.

## Grad-CAM, averaged per attack type

`scripts/gradcam.py`: Grad-CAM on the last feature block (7 × 7) of
MobileNetV3-Small, 96 random test crops per attack type. Attacks are explained
by their evidence *for attack*, genuine images by their evidence *for genuine*.
Only **mean** maps are saved: an average over 96 people shows no face, so the
figure can be published without the dataset.

Training crops are 1.5 × the face box, so the face fills the central box and
the outer ring is context: hair and background, and for attacks the edges of
the medium (paper border, screen bezel, fingers). *Face share* is the part of
the CAM mass inside the face box. A map with no preference puts 44% there.

![Mean Grad-CAM per attack type, served model](figures/gradcam_debiased_20ep_mnv3s.png)

| Attack type | Served (20 epochs): face share | Previous (early stop): face share | Baseline: face share |
|---|---|---|---|
| genuine (evidence for genuine) | 60% | 53% | 50% |
| replay, tablet (pad) | 42% | **36%** | 46% |
| print, photo | 44% | **40%** | 47% |
| replay, phone | 46% | **41%** | 58% |
| print, poster | 44% | 42% | 47% |
| replay, PC screen | 51% | 45% | 52% |
| paper cut, region mask | 59% | 62% | 70% |
| 3D mask | 65% | 65% | 72% |

95% CIs are about ±2 to 3 points (bootstrap over images). Full table:
[gradcam.json](gradcam.json); the previous model's maps:
[figure](figures/gradcam_debiased_mnv3s.png).

What the maps say:

- **Prints and replays draw on both the face and the edges.** In the previous model tablet,
  phone and photo attacks put *less* than the no-preference 44% on the face, with the strongest
  evidence at the crop's edges, where a bezel, a paper edge or a hand shows. That raised the
  question tested below. In the served model they sit at 42-46%, about no preference, and the
  mean maps show evidence on the face as well as along the edges.
- **Masks are judged from the face.** 3D masks and region masks (59-65%) have
  the evidence on the face itself, where the material differs from skin.
- **The debiased models look at the context more than the baseline** for every
  attack type. The baseline could rely on compression, which is spread over the
  whole image; once that cue was removed, the model also learned medium edges.
- **Errors are few and mixed.** Genuine users rejected have a diffuse map (50%); attacks
  accepted lean to the lower face (57%), but that is an average of only 32 images.

## The test: remove the context

If print and replay detection rested on the corners, an attacker could hold
the medium closer so no bezel or edge shows. `scripts/eval_framing.py` crops
the 1.5 × test crops tighter around the face (down to the face box alone),
scores them at the frozen val threshold, and does the same for genuine images.
Test subjects: 150, about 9,000 images.

![Error rates as context is removed](figures/framing.png)

| Crop / face box | Attacks accepted (APCER_max) | Genuine rejected (BPCER) | EER |
|---|---|---|---|
| 1.5 × (as trained) | 1.1% | 0.9% | 0.51% |
| 1.3 × | 1.5% | 1.3% | 0.64% |
| 1.15 × | 1.8% | 2.2% | 0.92% |
| 1.0 × (face only) | 0.5% | **6.6%** | 1.56% |

- **The hypothesis fails, which is good news.** With no context at all, no attack type is
  accepted more than 0.5% of the time. That is not a gain in itself: every score shifts towards
  "attack", genuine ones included. The EER, which ignores the threshold, rises from 0.51% to
  1.56%, so the edges help, but the face texture alone carries most of the evidence. (Previous
  model: attacks accepted 1.2% to 2.7%, EER 0.72% to 1.83%.)
- **The real cost of framing falls on genuine users.** BPCER rises to 6.6%
  when the crop is cut to the face. The model was trained on one framing, and a
  different one makes genuine faces look suspicious.
- **The baseline barely notices the framing** (face only: attacks accepted
  0.7%, genuine rejected 1.1%). That fits the shortcut: its cue, compression,
  is spread over the whole image, so cropping does not remove it. The debiased
  model's sensitivity to framing comes from looking at the image content.
- **This is why the serving crop is calibrated.** The service aligns its
  detector box to the training box geometry (`serving/calibration.json`), so a
  served crop has the framing the model was trained on.

Two next steps follow from this. Train with random framing (crop scale
1.0–1.6), so a different framing changes neither error rate, then rerun this
test. And add a gate reason for a face so close to the camera that the 1.5 ×
crop runs out of the frame: that is the one case where serving cannot restore
the trained framing.
