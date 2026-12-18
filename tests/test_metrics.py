"""ISO/IEC 30107-3 metrics checked against values worked out by hand.

Toy set used throughout (score = attack score, attack if score >= t):

    bona fide : 0.1  0.2  0.3  0.8
    print     : 0.4  0.7  0.9
    replay    : 0.6  0.95
"""

import numpy as np
import pandas as pd
import pytest

from kyc_liveness.eval.bootstrap import subject_bootstrap_ci
from kyc_liveness.eval.metrics import bpcer_at_apcer, eer, pad_metrics, threshold_at_apcer

SCORES = [0.1, 0.2, 0.3, 0.8, 0.4, 0.7, 0.9, 0.6, 0.95]
IS_ATTACK = [0, 0, 0, 0, 1, 1, 1, 1, 1]
TYPES = ["live"] * 4 + ["print"] * 3 + ["replay"] * 2


def test_pad_metrics_at_0_5():
    # print: 0.4 < 0.5 accepted -> 1/3 ; replay: none accepted -> 0
    # bona : 0.8 >= 0.5 rejected -> 1/4 ; ACER = (1/3 + 1/4) / 2 = 7/24
    m = pad_metrics(SCORES, IS_ATTACK, TYPES, threshold=0.5)
    assert m.apcer == pytest.approx({"print": 1 / 3, "replay": 0.0})
    assert m.apcer_max == pytest.approx(1 / 3)
    assert m.bpcer == pytest.approx(1 / 4)
    assert m.acer == pytest.approx(7 / 24)


def test_pad_metrics_at_0_8():
    # print: 0.4, 0.7 accepted -> 2/3 ; replay: 0.6 accepted -> 1/2 ; max = 2/3
    # bona : 0.8 >= 0.8 rejected -> 1/4 (the boundary counts as attack)
    m = pad_metrics(SCORES, IS_ATTACK, TYPES, threshold=0.8)
    assert m.apcer == pytest.approx({"print": 2 / 3, "replay": 1 / 2})
    assert m.bpcer == pytest.approx(1 / 4)
    assert m.acer == pytest.approx((2 / 3 + 1 / 4) / 2)


def test_eer_by_hand():
    # pooled attacks 0.4 0.6 0.7 0.9 0.95 vs bona 0.1 0.2 0.3 0.8
    # t=0.6: APCER 1/5, BPCER 1/4 -> smallest gap -> EER = (0.2 + 0.25)/2
    value, t = eer(SCORES, IS_ATTACK)
    assert value == pytest.approx(0.225)
    assert t == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("bona", "attack", "expected"),
    [([0.1, 0.2], [0.8, 0.9], 0.0),   # perfectly separated
     ([0.8, 0.9], [0.1, 0.2], 1.0)],  # perfectly inverted
)
def test_eer_extremes(bona, attack, expected):
    value, _ = eer(bona + attack, [0] * len(bona) + [1] * len(attack))
    assert value == pytest.approx(expected)


def test_eer_ignores_monotonic_rescaling():
    rng = np.random.default_rng(0)
    s = rng.random(500)
    y = rng.random(500) < s  # attacks tend to score higher
    assert eer(s, y)[0] == pytest.approx(eer(s**3, y)[0])


def test_threshold_at_apcer_by_hand():
    # target 0.34: print may accept floor(0.34*3)=1 -> t <= 0.7 ;
    # replay may accept floor(0.68)=0 -> t <= 0.6 ; so t = 0.6
    t = threshold_at_apcer(SCORES, IS_ATTACK, TYPES, target=0.34)
    assert t == pytest.approx(0.6)
    m = pad_metrics(SCORES, IS_ATTACK, TYPES, t)
    assert m.apcer_max <= 0.34
    # one step higher would break the replay budget
    assert pad_metrics(SCORES, IS_ATTACK, TYPES, 0.6 + 1e-9).apcer["replay"] > 0.34


def test_threshold_at_zero_apcer_accepts_no_attack():
    t = threshold_at_apcer(SCORES, IS_ATTACK, TYPES, target=0.0)
    assert t == pytest.approx(0.4)
    assert pad_metrics(SCORES, IS_ATTACK, TYPES, t).apcer_max == 0.0


def test_bpcer_at_one_percent_apcer_with_100_attacks():
    attacks = np.arange(100) / 100  # 0.00 ... 0.99
    bona = np.array([0.0, 0.005, 0.5, 0.9])
    s = np.concatenate([bona, attacks])
    y = np.r_[np.zeros(4), np.ones(100)]
    types = ["live"] * 4 + ["print"] * 100
    bpcer, t = bpcer_at_apcer(s, y, types, target=0.01)
    assert t == pytest.approx(0.01)  # exactly one attack (0.00) accepted -> APCER 1%
    assert bpcer == pytest.approx(2 / 4)  # bona 0.5 and 0.9 rejected


@pytest.mark.parametrize(
    "bad",
    [dict(scores=[0.1, 0.2], is_attack=[0, 0]),             # no attacks
     dict(scores=[0.1, np.nan], is_attack=[0, 1]),          # NaN score
     dict(scores=[0.1, 0.2, 0.3], is_attack=[0, 1])],       # length mismatch
)
def test_invalid_input_raises(bad):
    with pytest.raises(ValueError):
        eer(**bad)


# --- subject-level bootstrap ----------------------------------------------

def _clustered(n_subjects=40, per_subject=30, seed=0) -> pd.DataFrame:
    """Every image of a subject has the same score: maximal within-subject correlation."""
    rng = np.random.default_rng(seed)
    subj_score = rng.random(n_subjects)
    return pd.DataFrame({
        "subject": np.repeat(np.arange(n_subjects), per_subject),
        "image": np.arange(n_subjects * per_subject),
        "score": np.repeat(subj_score, per_subject),
    })


def test_bootstrap_is_reproducible_and_brackets_point():
    df = _clustered()
    a = subject_bootstrap_ci(df, lambda d: d.score.mean(), n_boot=300, seed=1)
    b = subject_bootstrap_ci(df, lambda d: d.score.mean(), n_boot=300, seed=1)
    assert a == b
    point, low, high = a
    assert low <= point <= high


def test_subject_bootstrap_is_wider_than_image_bootstrap():
    # Resampling images pretends 30 copies are independent evidence -> CI too narrow.
    df = _clustered()
    _, lo_s, hi_s = subject_bootstrap_ci(df, lambda d: d.score.mean(), n_boot=500)
    _, lo_i, hi_i = subject_bootstrap_ci(df, lambda d: d.score.mean(), "image", n_boot=500)
    assert (hi_s - lo_s) > 3 * (hi_i - lo_i)


def test_bootstrap_fails_if_metric_mostly_undefined():
    df = _clustered(n_subjects=5)

    def picky(d):
        # Defined on the full data, undefined on ~96% of resamples (some subject missing).
        if d.subject.nunique() < 5:
            raise ValueError("cannot compute")
        return 0.0

    with pytest.raises(ValueError):
        subject_bootstrap_ci(df, picky, n_boot=50)


def test_gradcam_finds_the_evidence_region():
    import torch
    from torch import nn

    from kyc_liveness.eval.gradcam import GradCAM

    class Net(nn.Module):
        # logit = mean activation; Grad-CAM weights are pooled gradients, so the map
        # follows the activations: it must light up only where the input has signal
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 2, 1)

        def forward(self, x):
            return torch.relu(self.conv(x)).mean(dim=(1, 2, 3))

    net = Net()
    with torch.no_grad():
        net.conv.weight.fill_(1.0)
        net.conv.bias.zero_()
    x = torch.zeros(3, 1, 8, 8)
    x[:, :, :4, :4] = torch.rand(3, 1, 4, 4) + 0.1
    cams, logits = GradCAM(net, net.conv)(x)
    assert cams.shape == (3, 8, 8) and logits.shape == (3,)
    assert cams[:, :4, :4].min() > 0 and cams[:, 4:, :].max() == 0
    assert torch.allclose(cams.flatten(1).amax(1), torch.ones(3))


def test_face_share_of_uniform_map_is_box_area():
    import torch

    from kyc_liveness.eval.gradcam import face_mask, face_share

    m = face_mask(224)
    assert abs(face_share(torch.ones(2, 224, 224), m)[0].item() - m.float().mean().item()) < 1e-6
    assert abs(m.float().mean().item() - 1 / 1.5**2) < 0.01
    centre = torch.zeros(1, 224, 224)
    centre[0, 100:120, 100:120] = 1
    assert face_share(centre, m).item() == 1.0
