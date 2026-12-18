"""Leave-one-attack-out must hide the attack from train and val, never from test."""

import pandas as pd
import pytest

from kyc_liveness.data.protocols import hold_out_attacks

M = pd.DataFrame({
    "split": ["train", "train", "val", "val", "test", "test", "train"],
    "attack_group": ["print", "replay", "print", "live", "print", "replay", "live"],
})


def test_held_out_group_only_left_in_test():
    out = hold_out_attacks(M, ["print"])
    assert set(out[out.attack_group == "print"].split) == {"test"}
    assert len(out[out.attack_group == "replay"]) == 2  # untouched
    assert (out.attack_group == "live").sum() == 2      # live always kept


@pytest.mark.parametrize("bad", [["nope"], ["live"]])
def test_rejects_unknown_or_live(bad):
    with pytest.raises(ValueError):
        hold_out_attacks(M, bad)
