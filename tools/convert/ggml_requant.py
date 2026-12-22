"""ggml's own Q6_K quantizer (llama.cpp's ggml-quants.c quantize_q6_K, with an importance matrix), called through libggml-base.

The rebalanced pack of gguf_museglimmer.py rounds a Q8_0 matrix of the Unsloth mix to Q6_K from Meta's BF16 values with the
quantizer llama-quantize uses for the mix's own Q6_K matrices. Needs libggml-base.so (a build of llama.cpp's ggml: the path
in $GGML_BASE_LIB, default the one built beside work/p7/phase2) and the `gguf` package for the importance matrix.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

Q6_K_ID = 14
Q6_K_VALUES, Q6_K_BYTES = 256, 210
DEFAULT_LIB = "/home/tanju/glimmer-swarm/work/p7/phase2/src/build/bin/libggml-base.so"


class Quantizer:
    def __init__(self, lib: str | None = None):
        self.path = pathlib.Path(lib or os.environ.get("GGML_BASE_LIB") or DEFAULT_LIB)
        if not self.path.is_file():
            raise FileNotFoundError(f"{self.path}: libggml-base.so (set GGML_BASE_LIB)")
        self.lib = ctypes.CDLL(str(self.path))
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                                 ctypes.c_int64, ctypes.c_void_p]
        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        self.lib.ggml_quantize_init(Q6_K_ID)

    def sha256(self) -> str:
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            while b := f.read(1 << 20):
                h.update(b)
        return h.hexdigest()

    def q6_k(self, x: np.ndarray, imatrix: np.ndarray, threads: int = 4) -> np.ndarray:
        x = np.ascontiguousarray(x, np.float32)
        n, k = x.shape
        if k % Q6_K_VALUES:
            raise ValueError(f"{k} values per row: not whole Q6_K blocks")
        im = np.ascontiguousarray(imatrix, np.float32)
        if im.shape != (k,):
            raise ValueError(f"importance matrix of {im.shape}, rows of {k}")
        rb = k // Q6_K_VALUES * Q6_K_BYTES
        out = np.empty((n, rb), np.uint8)

        def part(r0: int, r1: int) -> None:
            got = self.lib.ggml_quantize_chunk(Q6_K_ID, x[r0:r1].ctypes.data, out[r0:r1].ctypes.data, 0, r1 - r0, k, im.ctypes.data)
            if got != (r1 - r0) * rb:
                raise RuntimeError(f"ggml_quantize_chunk wrote {got} bytes, expected {(r1 - r0) * rb}")

        if threads <= 1 or n < 2 * threads:
            part(0, n)
        else:
            step = -(-n // threads)
            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(lambda r: part(r, min(n, r + step)), range(0, n, step)))
        return out


def load_imatrix(path: str | os.PathLike) -> dict[str, np.ndarray]:
    """name -> mean squared input activation per column (llama.cpp's imatrix: in_sum2 / counts)."""
    import gguf
    sums, counts = {}, {}
    for t in gguf.GGUFReader(str(path)).tensors:
        if t.name.endswith(".in_sum2"):
            sums[t.name[:-len(".in_sum2")]] = np.array(t.data, np.float32).reshape(-1)
        elif t.name.endswith(".counts"):
            counts[t.name[:-len(".counts")]] = float(np.array(t.data).reshape(-1)[0])
    return {k: v / max(counts[k], 1.0) for k, v in sums.items()}


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()
