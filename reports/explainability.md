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

![Mean Grad-CAM per attack type, debiased model](figures/gradcam_debiased_mnv3s.png)

| Attack type | Debiased: face share | Baseline: face share |
|---|---|---|
| genuine (evidence for genuine) | 53% | 50% |
| replay, tablet (pad) | **36%** | 46% |
| print, photo | **40%** | 47% |
| replay, phone | **41%** | 58% |
| print, poster | 42% | 47% |
| replay, PC screen | 45% | 52% |
| paper cut, region mask | 62% | 70% |
| 3D mask | 65% | 72% |

95% CIs are about ±3 points (bootstrap over images). Full table:
[gradcam.json](gradcam.json).

What the maps say:

- **Prints and replays are judged partly from the corners.** Tablet, phone and
  photo attacks put *less* than the no-preference 44% on the face: the strongest
  evidence is at the crop's edges, where a bezel, a paper edge or a hand shows.
- **Masks are judged from the face.** 3D masks and region masks (62–65%) have
  the evidence on the face itself, where the material differs from skin.
- **The debiased model looks at the context more than the baseline** for every
  attack type. The baseline could rely on compression, which is spread over the
  whole image; once that cue was removed, the model learned medium edges.
- **Errors look like neither class.** The maps for genuine users rejected and
  attacks accepted are diffuse, with no clear region (46–50%). The model is not
  confidently wrong about one region; it lacks evidence either way.

## The test: remove the context

If print and replay detection rested on the corners, an attacker could hold
the medium closer so no bezel or edge shows. `scripts/eval_framing.py` crops
the 1.5 × test crops tighter around the face (down to the face box alone),
scores them at the frozen val threshold, and does the same for genuine images.
Test subjects: 150, about 9,000 images.

![Error rates as context is removed](figures/framing.png)

| Crop / face box | Attacks accepted (APCER_max) | Genuine rejected (BPCER) | EER |
|---|---|---|---|
| 1.5 × (as trained) | 1.2% | 1.3% | 0.72% |
| 1.3 × | 1.8% | 1.9% | 0.82% |
| 1.15 × | 2.1% | 2.8% | 1.29% |
| 1.0 × (face only) | 2.7% | **7.0%** | 1.83% |

- **The hypothesis mostly fails, which is good news.** With no context at all,
  attacks accepted only go from 1.2% to 2.7%. The worst type becomes printed
  photos (2.7%); tablet and phone replays stay at 1.0% and 1.4%. The face
  texture alone still carries most of the evidence; the corners add to it.
- **The real cost of framing falls on genuine users.** BPCER rises to 7.0%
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
