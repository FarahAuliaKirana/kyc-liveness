"""MultiPartFile must behave exactly like the concatenated file."""

import io
import zipfile

import pytest

from kyc_liveness.data.multipart import MultiPartFile, find_parts


def _split(data: bytes, tmp_path, part_size: int):
    paths = []
    for i in range(0, len(data), part_size):
        p = tmp_path / f"a.zip.{i // part_size + 1:03d}"
        p.write_bytes(data[i : i + part_size])
        paths.append(p)
    return paths


def test_reads_across_part_boundaries(tmp_path):
    data = bytes(range(256)) * 10  # 2560 bytes
    paths = _split(data, tmp_path, part_size=300)
    with MultiPartFile(paths) as f:
        assert f.size == len(data)
        assert f.read() == data
        f.seek(290)
        assert f.read(20) == data[290:310]  # spans parts 1 and 2
        f.seek(-5, io.SEEK_END)
        assert f.read() == data[-5:]
        assert f.read(10) == b""  # EOF


def test_zipfile_opens_split_archive(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for i in range(20):
            zf.writestr(f"Data/train/{i:05d}/live/{i}.txt", f"payload-{i}" * 50)
    paths = _split(buf.getvalue(), tmp_path, part_size=1000)
    assert len(paths) > 5

    with MultiPartFile(find_parts(paths[0])) as f, zipfile.ZipFile(f) as zf:
        assert len(zf.namelist()) == 20
        assert zf.read("Data/train/00007/live/7.txt") == b"payload-7" * 50


def test_replace_part_keeps_stream_identical(tmp_path):
    data = bytes(range(256)) * 4
    paths = _split(data, tmp_path, part_size=300)
    local = tmp_path / "local_copy"
    local.write_bytes(paths[1].read_bytes())
    with MultiPartFile(paths) as f:
        f.read(10)  # open a handle on part 1 before swapping
        f.replace_part(1, local)
        f.seek(0)
        assert f.read() == data
        wrong_size = tmp_path / "wrong_size"
        wrong_size.write_bytes(b"x")
        with pytest.raises(ValueError):
            f.replace_part(2, wrong_size)


def test_find_parts_rejects_unnumbered(tmp_path):
    p = tmp_path / "a.zip"
    p.write_bytes(b"x")
    with pytest.raises(ValueError):
        find_parts(p)
