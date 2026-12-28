"""Read the pinned, byte-split March ZIPs as seekable files, including ZIP64."""
from bisect import bisect_right
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import io
import os
from pathlib import Path
import zipfile

from depth_parts import existing, inventory, read_parts, require


@dataclass(frozen=True)
class Pieces:
    folder: Path
    row: dict

    @property
    def name(self):
        return self.row["name"]

    @property
    def stem(self):
        return Path(self.name).stem


def verified(folder, sid, expected):
    """Match both inventories, then verify every part and the original ZIP digest."""
    row = inventory()[sid]
    require(all(row[k] == expected[k] for k in ("bytes", "sha256")), "Wrong March ZIP")
    read_parts(row, folder)
    return Pieces(folder, row)


class PieceStream(io.BufferedIOBase):
    """One read-only cursor over validated offsets. The caller owns the handles."""
    def __init__(self, row, handles):
        super().__init__()
        self.size = row["bytes"]
        self.offsets = [p["offset"] for p in row["parts"]] + [self.size]
        self.handles = handles
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        if self.closed:
            raise ValueError("Closed stream")
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence not in (os.SEEK_SET, os.SEEK_CUR, os.SEEK_END):
            raise ValueError("Unexpected seek origin")
        pos = (0, self.tell(), self.size)[whence] + offset
        if pos < 0:
            raise OSError("Seek before start of ZIP")
        self.position = pos
        return pos

    def read(self, size=-1):
        start = self.tell()
        end = self.size if size is None or size < 0 else min(start + size, self.size)
        data = []
        while self.position < end:
            i = bisect_right(self.offsets, self.position) - 1
            handle = self.handles[i]
            handle.seek(self.position - self.offsets[i])
            count = min(self.offsets[i+1], end) - self.position
            chunk = handle.read(count)
            require(count > 0 and len(chunk) == count, "Truncated piece during ZIP read")
            data.append(chunk)
            self.position += count
        return b"".join(data)


@contextmanager
def archive(source):
    """Use a fresh cursor for each ZIP, closing every handle even on parse errors."""
    with ExitStack() as stack:
        if isinstance(source, Pieces):
            handles = [stack.enter_context(existing(source.folder, p).open("rb"))
                       for p in source.row["parts"]]
            source = stack.enter_context(PieceStream(source.row, handles))
        with zipfile.ZipFile(source) as z:
            yield z
