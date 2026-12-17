"""Read a byte-split archive (``x.zip.001``, ``x.zip.002``, ...) as one file.

CelebA-Spoof ships as a single ~72 GB zip cut into 1 GB pieces. The pieces are
a plain byte split (not a "spanned" zip), so concatenating them gives the
original zip. Instead of concatenating on disk, :class:`MultiPartFile`
presents the parts as one seekable stream that :mod:`zipfile` can open.
Only the byte ranges that are actually read get touched, which matters when
the parts live on a streamed network drive.
"""

from __future__ import annotations

import bisect
import io
import os
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO


class MultiPartFile(io.RawIOBase):
    """A read-only, seekable view over consecutive file parts."""

    MAX_READ = 8 * 1024 * 1024

    def __init__(self, paths: Iterable[str | os.PathLike[str]]):
        self._paths = [Path(p) for p in paths]
        if not self._paths:
            raise ValueError("need at least one part")
        sizes = [p.stat().st_size for p in self._paths]
        # _starts[i] is the global offset where part i begins.
        self._starts = [0]
        for size in sizes[:-1]:
            self._starts.append(self._starts[-1] + size)
        self._size = self._starts[-1] + sizes[-1]
        self._pos = 0
        self._handles: dict[int, BinaryIO] = {}

    # --- io.RawIOBase protocol -------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new = offset
        elif whence == io.SEEK_CUR:
            new = self._pos + offset
        elif whence == io.SEEK_END:
            new = self._size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if new < 0:
            raise ValueError("negative seek position")
        self._pos = new
        return new

    def readinto(self, buffer) -> int:
        """Fill ``buffer`` completely unless EOF is reached, crossing parts as needed."""
        view = memoryview(buffer).cast("B")
        filled = 0
        while filled < len(view) and self._pos < self._size:
            idx = self.part_index(self._pos)
            fh = self._handle(idx)
            fh.seek(self._pos - self._starts[idx])
            part_end = self._starts[idx + 1] if idx + 1 < len(self._starts) else self._size
            # Cap each OS read: the Google Drive virtual drive rejects very large
            # single reads with EINVAL (seen when zipfile reads a ~100 MB central dir).
            want = min(len(view) - filled, part_end - self._pos, self.MAX_READ)
            n = fh.readinto(view[filled : filled + want])
            if not n:  # part shorter than its stat() said: stop instead of looping forever
                break
            filled += n
            self._pos += n
        return filled

    def close(self) -> None:
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()
        super().close()

    # --- helpers ---------------------------------------------------------
    @property
    def size(self) -> int:
        return self._size

    def part_index(self, offset: int) -> int:
        """Index of the part that holds global byte ``offset``."""
        return bisect.bisect_right(self._starts, offset) - 1

    def replace_part(self, idx: int, path: str | os.PathLike[str]) -> None:
        """Serve part ``idx`` from ``path`` from now on (e.g. a local copy of a network file).

        The replacement must have exactly the same size, otherwise every offset
        after it would be wrong.
        """
        path = Path(path)
        if path.stat().st_size != self._paths[idx].stat().st_size:
            raise ValueError(f"{path} differs in size from part {idx + 1}")
        if idx in self._handles:
            self._handles.pop(idx).close()
        self._paths[idx] = path

    def _handle(self, idx: int) -> BinaryIO:
        if idx not in self._handles:
            self._handles[idx] = open(self._paths[idx], "rb")  # noqa: SIM115 (closed in close())
        return self._handles[idx]


def find_parts(first_part: str | os.PathLike[str]) -> list[Path]:
    """Given ``x.zip.001``, return ``[x.zip.001, x.zip.002, ...]`` in order."""
    first = Path(first_part)
    stem, _, suffix = first.name.rpartition(".")
    if not suffix.isdigit():
        raise ValueError(f"expected a numbered part like x.zip.001, got {first.name}")
    parts = sorted(first.parent.glob(f"{stem}.{'[0-9]' * len(suffix)}"))
    if not parts or parts[0] != first:
        raise FileNotFoundError(f"no parts found next to {first}")
    return parts
