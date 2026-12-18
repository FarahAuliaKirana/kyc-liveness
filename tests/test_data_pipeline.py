"""Face crop, transforms and Dataset on synthetic images (no real faces)."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from kyc_liveness.data.dataset import LivenessDataset, available, bbox_coverage
from kyc_liveness.data.face_crop import (
    Box,
    crop_face,
    read_bbox,
    square_crop_box,
    to_image_coords,
)
from kyc_liveness.data.transforms import eval_transform, train_transform

# --- bbox parsing and geometry ----------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [("61 45 61 112 0.997", Box(61, 45, 61, 112)),
     ("61 45 61 112 0.1", None),      # low confidence
     ("0 0 0 0 0", None),             # empty box (no face found)
     ("61 45", None),                 # malformed
     ("a b c d e", None)],
)
def test_read_bbox(tmp_path, text, expected):
    p = tmp_path / "x_BB.txt"
    p.write_text(text)
    assert read_bbox(p) == expected


def test_read_bbox_missing_file(tmp_path):
    assert read_bbox(tmp_path / "nope_BB.txt") is None


def test_to_image_coords_rescales_from_224():
    # README example: box in the 224 frame, image 448 wide x 672 high
    b = to_image_coords(Box(56, 56, 112, 112), image_w=448, image_h=672)
    assert b == Box(112, 168, 224, 336)


def test_square_crop_is_square_and_centred():
    left, top, right, bottom = square_crop_box(Box(100, 100, 50, 100), 1.5, 600, 600)
    assert right - left == bottom - top == 150  # 1.5 * max(50, 100)
    assert (left + right) / 2 == 125 and (top + bottom) / 2 == 150


def test_square_crop_shifts_inside_image_instead_of_shrinking():
    # face hugging the top-left corner: square keeps its size and moves inward
    left, top, right, bottom = square_crop_box(Box(0, 0, 40, 40), 2.0, 300, 400)
    assert (left, top, right, bottom) == (0, 0, 80, 80)


def test_square_crop_clips_when_larger_than_image():
    left, top, right, bottom = square_crop_box(Box(10, 10, 200, 200), 3.0, 300, 200)
    assert right - left == bottom - top == 200
    assert left >= 0 and top >= 0 and right <= 300 and bottom <= 200


def test_crop_face_falls_back_to_centre_square():
    img = Image.new("RGB", (300, 200))
    assert crop_face(img, None).size == (200, 200)


# --- dataset ------------------------------------------------------------------

def _fake_data(root, n=6):
    rows = []
    rng = np.random.default_rng(0)
    for i in range(n):
        rel = f"Data/train/{i}/{'spoof' if i % 2 else 'live'}/{i:06d}.jpg"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        arr = rng.integers(0, 255, size=(600, 450, 3), dtype=np.uint8)
        Image.fromarray(arr).save(root / rel)
        bb = rel.replace(".jpg", "_BB.txt")
        (root / bb).write_text("61 45 61 112 0.99" if i != 0 else "0 0 0 0 0")
        rows.append({"path": rel, "bbox_path": bb, "subject": str(i),
                     "split": "train" if i < 4 else "val", "is_spoof": i % 2})
    return pd.DataFrame(rows)


def test_dataset_item_shape_label_and_index(tmp_path):
    m = _fake_data(tmp_path)
    ds = LivenessDataset(m, tmp_path, "train", eval_transform(224))
    assert len(ds) == 4
    x, y, i = ds[1]
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    assert y == 1 and i == 1
    assert ds.labels().tolist() == [0, 1, 0, 1]


def test_train_transform_output_shape(tmp_path):
    m = _fake_data(tmp_path)
    ds = LivenessDataset(m, tmp_path, "train", train_transform(224))
    assert ds[0][0].shape == (3, 224, 224)  # row 0 uses the fallback crop


def test_capture_pipeline_aug_keeps_size_and_changes_pixels():
    import random

    from kyc_liveness.data.transforms import RandomCapturePipeline

    random.seed(0)
    arr = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    im = Image.fromarray(arr)
    out = RandomCapturePipeline(p=1.0)(im)
    assert out.size == im.size
    assert not np.array_equal(np.asarray(out), arr)
    assert RandomCapturePipeline(p=0.0)(im) is im
    assert train_transform(224, pipeline_aug=True)(im).shape == (3, 224, 224)


def test_lowlight_aug_darkens_and_is_seedable():
    import random

    from kyc_liveness.data.transforms import RandomLowLight

    im = Image.fromarray(np.full((64, 64, 3), 140, dtype=np.uint8))
    random.seed(1)
    a = np.asarray(RandomLowLight(p=1.0)(im))
    random.seed(1)
    b = np.asarray(RandomLowLight(p=1.0)(im))
    assert a.mean() < 100                  # gamma > 1 darkens mid-grey
    assert np.array_equal(a, b)            # same seed, same output (determinism)
    assert RandomLowLight(p=0.0)(im) is im
    out = train_transform(224, pipeline_aug=True, lowlight_aug=True)(im)
    assert out.shape == (3, 224, 224)


def test_dataloader_batches(tmp_path):
    m = _fake_data(tmp_path)
    loader = DataLoader(LivenessDataset(m, tmp_path, None, eval_transform(128)), batch_size=4)
    x, y, idx = next(iter(loader))
    assert x.shape == (4, 3, 128, 128) and y.shape == (4,) and idx.tolist() == [0, 1, 2, 3]


def test_empty_split_raises(tmp_path):
    m = _fake_data(tmp_path)
    with pytest.raises(ValueError):
        LivenessDataset(m, tmp_path, "test", eval_transform())


def test_pack_roundtrip_is_lossless_and_dataset_reads_it(tmp_path):
    import pickle

    from kyc_liveness.data.packed import (
        PackedLivenessDataset,
        PackReader,
        PackWriter,
        encode_png,
    )

    m = _fake_data(tmp_path)
    rng = np.random.default_rng(1)
    arrays = {p: rng.integers(0, 255, (64, 64, 3), dtype=np.uint8) for p in m.path[:4]}
    with PackWriter(tmp_path / "packs" / "train") as w:
        for p, a in arrays.items():
            w.add(p, encode_png(Image.fromarray(a)))

    reader = PackReader(tmp_path / "packs" / "train")
    import io
    back = np.asarray(Image.open(io.BytesIO(reader.read(2))))
    assert np.array_equal(back, arrays[m.path[2]])  # PNG: bit-exact
    reader.read(0)
    assert pickle.loads(pickle.dumps(reader))._fh is None  # safe for spawned workers

    ds = PackedLivenessDataset(m, tmp_path / "packs" / "train", "train", eval_transform(64))
    assert len(ds) == 4 and ds.missing == 0
    x, y, i = ds[3]
    assert x.shape == (3, 64, 64) and y == ds.frame.is_spoof[3]


def test_available_and_bbox_coverage(tmp_path):
    m = _fake_data(tmp_path)
    (tmp_path / m.path[5]).unlink()
    assert len(available(m, tmp_path)) == 5
    assert bbox_coverage(m, tmp_path) == pytest.approx(5 / 6)  # row 0 has an empty box
