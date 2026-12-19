"""Minimal raw safetensors reader/writer for float8 tensors.

numpy has no float8 dtype, so `safe_open(framework="numpy")` raises
`AttributeError: module 'numpy' has no attribute 'float8_e4m3fn'` on this checkpoint.
The alternative is dragging torch in purely as a byte courier.

Since every tensor this project edits is manipulated through an explicit float64 codec
in fp8_blockwise, all we actually need from the container format is raw bytes. This
module reads and writes them directly, which keeps the tooling image torch-free and
gives explicit control over the dtype strings written back ("F8_E4M3" / "F8_E8M0"),
rather than trusting a framework round-trip to preserve them.

Format: [8-byte little-endian u64 header length][JSON header][data blob]
Header maps name -> {"dtype": str, "shape": [...], "data_offsets": [start, end]}
where offsets are relative to the start of the data blob.
"""

from __future__ import annotations

import json
import mmap
from pathlib import Path

import numpy as np

# Bytes per element for the dtypes this checkpoint uses.
DTYPE_ITEMSIZE = {
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "U8": 1,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I32": 4,
    "I64": 8,
    "BOOL": 1,
}


class SafeTensorsRaw:
    """Read-only mmap view over a safetensors file, returning raw uint8 buffers."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = self.path.open("rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        n = int.from_bytes(self._mm[:8], "little")
        self.header: dict = json.loads(self._mm[8 : 8 + n].decode("utf-8"))
        self.metadata = self.header.pop("__metadata__", None)
        self._data_start = 8 + n

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self._mm.close()
        self._f.close()

    def keys(self):
        return self.header.keys()

    def dtype(self, name: str) -> str:
        return self.header[name]["dtype"]

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.header[name]["shape"])

    def get_raw(self, name: str) -> np.ndarray:
        """Return the tensor's bytes as a uint8 array of its logical shape.

        Only valid for 1-byte dtypes, which is all this project edits. Raises for
        anything wider rather than silently returning a mis-shaped view.
        """
        info = self.header[name]
        dt = info["dtype"]
        if DTYPE_ITEMSIZE.get(dt) != 1:
            raise ValueError(
                f"{name}: get_raw only supports 1-byte dtypes, got {dt}. "
                "Widen deliberately -- a wrong itemsize silently mis-shapes the view."
            )
        s, e = info["data_offsets"]
        buf = self._mm[self._data_start + s : self._data_start + e]
        arr = np.frombuffer(buf, dtype=np.uint8)
        return arr.reshape(tuple(info["shape"]))


def save_raw(
    path: str | Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a safetensors file from {name: (uint8_array, dtype_string)}.

    Tensors are written in sorted-name order for reproducible output: the same inputs
    always produce a byte-identical file, so the overlay's sha256 is a stable identity.
    """
    header: dict = {}
    blobs: list[bytes] = []
    offset = 0

    for name in sorted(tensors):
        arr, dt = tensors[name]
        if arr.dtype != np.uint8:
            raise ValueError(f"{name}: expected uint8 buffer, got {arr.dtype}")
        if DTYPE_ITEMSIZE.get(dt) != 1:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        b = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(b)],
        }
        blobs.append(b)
        offset += len(b)

    if metadata:
        header["__metadata__"] = metadata

    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # safetensors requires the data blob to start 8-byte aligned.
    pad = (-len(hb)) % 8
    hb += b" " * pad

    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("wb") as f:
        f.write(len(hb).to_bytes(8, "little"))
        f.write(hb)
        for b in blobs:
            f.write(b)
    tmp.replace(path)
