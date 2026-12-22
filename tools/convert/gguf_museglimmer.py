"""A Q8_0 / Q6_K museglimmer pack: Muse Glimmer 1.5's text matrices from a GGUF of the model (llama.cpp's `muse-glimmer`
architecture, e.g. unsloth/Muse-Glimmer-1.5-30B-GGUF: Muse-Glimmer-1.5-30B-Q8_0.gguf or the dynamic mix
Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf), everything else from Meta's NVFP4 release, for tools/convert/convert.py
--checkpoint RELEASE --gguf FILE [--drafter DIR] [--head q8_0 --bf16-dir DIR].

  gguf                every text tensor in GGUF names, the pack's usual layout minus what is NVFP4's:
                        token_embd, output, a layer's attention matrices, attn_output, ffn_gate, ffn_up, ffn_down: ggml's blocks
                          copied from the GGUF verbatim, in the GGUF's own type: Q8_0 (type 8: 32 values, an fp16 scale and 32
                          int8) or Q6_K (type 14: 256 values, 210 bytes); no `.scale`, no `.input_scale`; the embedding and the
                          head keep their 202,048 rows (no padding to 128-row tiles)
                        Q5_K matrices (type 13; the dynamic mix has four attn_gate in layers 28-31) are the one thing that is not
                          copied: the pack holds {Q8_0, Q6_K} only, so each Q5_K row is dequantized to float32 and rounded to
                          Q8_0 with ggml's reference rounding (quant_codecs.q8_0), how = gguf_q5k_to_q8_0; a tolerance, not a
                          byte, relation to the GGUF (verify checks it)
                        attention, two layouts, chosen by what the GGUF holds:
                          stacked (every q, gate, k, v is Q8_0 after the Q5_K rule, the Q8_0 GGUF): one `attn_qgkv` per layer, the
                            four matrices stacked by rows (q, gate, k, v) as in the NVFP4 pack
                          split (the types differ per layer, the UD mix): FOUR tensors per layer `attn_q`, `attn_gate`, `attn_k`,
                            `attn_v`, each with its own type_id; a single-format stack is impossible. The engine loads four
                            products (or groups same-type neighbours), not one
                        llama.cpp stores q and k with its rotary permutation (GGUF row h*128 + 2i + j is the release's row
                          h*128 + j*64 + i of head h); the rows are put back in the release's order, whole rows moved, no
                          block opened (blocks run along K)
                        the head, with --head q8_0 --bf16-dir DIR (default --head gguf = verbatim): `output.weight` as Q8_0
                          rounded from Meta's BF16 release's lm_head (the head carries the largest error term of a Q6_K mix:
                          rel-RMS ~0.02 vs 0.0055), how = bf16_to_q8_0; for a GGUF whose head is not Q8_0 only
                        norms BF16 `w` recovered from the GGUF (it holds a layer's norms as fp32 1 + w, the final norm as w):
                          w = bf16(g - 1), every value checked `fp32(1 + w) == g` bit for bit, so the engine's 1 + w gives the
                          GGUF's norm exactly. Meta's NVFP4 release is NOT the source: its norms are quantization-aware-trained
                          and differ from the BF16 weights the GGUF was made from (measured on the real files: 493,363 of the 1,384,448 layer-norm values, 35.6 %, and 503 of the final norm's 6,656 differ);
                          the count is recorded in the meta, not asserted
                        the vision tower (v.*) and, with --drafter, the drafter (dflash.*): as in checkpoint_museglimmer.py,
                          from Meta's release, unchanged
  tokenizer/*, meta   as checkpoint_museglimmer.py (Meta's files); the GGUF's `muse-glimmer.*` hyper-parameters, its token
                      list and merges are the pack's, checked equal to the release's; the pack's `meta.weights` names the GGUF,
                      its type mix, the attention layout, the head and the requantized tensors

Every text value of a copied matrix is the GGUF's bytes; the only things that move are whole rows of q and k. A GGUF with a
text matrix of any other type (Q4_K, F16, ...), a row that is not whole blocks, or any tensor with no place in the pack (vision,
a drafter) is refused. The q and k norms of the GGUF (constants 3.87 and 1.0) are checked and dropped: the pack keeps `q_scale`
in its metadata. verify_gguf_museglimmer.py reads the pack back against the GGUF and the release. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import struct
import sys
import tempfile
import time
from collections import Counter

import numpy as np

import checkpoint as C
import checkpoint_museglimmer as M
import checkpoint_museglimmer_drafter as D
import checkpoint_museglimmer_vision as V
import model_sections as S
import quant_codecs as QC

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ggufq  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = M.ARCH
GGUF_ARCH = "muse-glimmer"
Q8_0 = "Q8_0"
TYPE_ID = M.TYPE_ID                      # Q8_0 8, Q5_K 13, Q6_K 14 (ggml's ids) beside F32, BF16, NVFP4_PLANES, MXFP8
BLOCKS = M.BLOCKS                        # type -> (values per block, bytes per block)
TEXT_TYPES = tuple(BLOCKS)               # the GGUF types a text matrix may have
REQUANT = {"Q5_K": Q8_0}                 # a GGUF type the pack does not hold -> the one it is rounded to
QK, QBYTES = BLOCKS[Q8_0]                # a Q8_0 block: 32 values, fp16 scale + 32 int8
HEADS = ("gguf", "q8_0")                 # --head: the GGUF's own head, or Q8_0 rounded from the BF16 release
Q6_K = "Q6_K"
REBALANCE_HOW = "bf16_to_q6_k"           # a Q8_0 / Q5_K matrix of the GGUF rounded to Q6_K from Meta's BF16 values (--rebalance)
REBALANCE_FROM = ("Q8_0", "Q5_K")        # the GGUF types a rebalanced matrix may have had
MATRIX_NAME = re.compile(r"^blk\.\d+\.(attn_q|attn_gate|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight$")
HEAD = 128
ATTN = ("q", "gate", "k", "v")           # the order of a layer's attention matrices in attn_qgkv
ROW_CHUNK_BYTES = 64 << 20               # bytes of rows read at once
REQUANT_VALUES = 8 << 20                 # values dequantized at once (float32) when a matrix is rounded to Q8_0
HEAD_BF16 = "lm_head.weight"             # the BF16 release's head
# a layer's norms: the pack's (and the GGUF's) name -> Meta's, all centered (the GGUF holds fp32 1 + w)
NORMS = {"attn_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
         "ffn_norm.weight": "pre_feedforward_layernorm.weight", "post_ffw_norm.weight": "post_feedforward_layernorm.weight"}
# the GGUF's hyper-parameters: (key under muse-glimmer., key under museglimmer., kind)
HPARAMS = (("block_count", "block_count", int), ("context_length", "context_length", int),
           ("embedding_length", "embedding_length", int), ("feed_forward_length", "feed_forward_length", int),
           ("attention.head_count", "attention.head_count", int), ("attention.head_count_kv", "attention.head_count_kv", int),
           ("attention.key_length", "attention.key_length", int), ("attention.value_length", "attention.value_length", int),
           ("attention.sliding_window", "attention.sliding_window", int),
           ("attention.sliding_window_pattern", "attention.sliding_window_pattern", list),
           ("attention.layer_norm_rms_epsilon", "attention.layer_norm_rms_epsilon", float),
           ("rope.freq_base", "rope.freq_base", float), ("final_logit_softcapping", "final_logit_softcapping", float),
           ("logit_scale", "output_multiplier", float))


def row_bytes(K: int, type_name: str = Q8_0) -> int:
    """Bytes of a row of K values of a block type (default Q8_0)."""
    vals, size = BLOCKS[type_name]
    return K // vals * size


def ne_of(t) -> list[int]:
    """A GGUF tensor's dimensions without the trailing 1s this file's writer adds (a 2-D tensor is stored as 4-D)."""
    ne = list(t.shape)
    while len(ne) > 1 and ne[-1] == 1:
        ne.pop()
    return ne


def qk_perm() -> np.ndarray:
    """llama.cpp's rope permutation of a 128-row head, undone: the release's row p of a head is the GGUF's row
    perm[p] (GGUF row 2i + j = release row j*64 + i)."""
    p = np.arange(HEAD)
    return 2 * (p % 64) + p // 64


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    buf = bytearray(16 << 20)
    with open(path, "rb") as f:
        while n := f.readinto(buf):
            h.update(memoryview(buf)[:n])
    return h.hexdigest()


def bf16_values(raw: bytes) -> np.ndarray:
    """BF16 bytes -> float32."""
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << np.uint32(16)).view("<f4")


def bf16_bytes(x: np.ndarray) -> bytes:
    """float32 -> BF16 bytes, round to nearest even (finite values)."""
    u = np.ascontiguousarray(x, "<f4").view("<u4").astype(np.uint64)
    return (((u + np.uint64(0x7FFF) + ((u >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)).astype("<u2")).tobytes()


def dequant(rows: np.ndarray, type_name: str) -> np.ndarray:
    """Rows of a block type as bytes [n][row bytes] -> float32 [n][K] (ggufq: llama.cpp's gguf-py dequantizers)."""
    return ggufq.dequantize(np.ascontiguousarray(rows, np.uint8), ggufq.GGMLQuantizationType[type_name])


def q8_0_rows(x: np.ndarray) -> np.ndarray:
    """float32 [n][K] -> Q8_0 rows as bytes [n][K/32*34], ggml's reference rounding (quant_codecs.q8_0)."""
    x = np.ascontiguousarray(x, np.float32)
    return np.frombuffer(QC.q8_0(x), np.uint8).reshape(x.shape[0], -1)


def to_q8_0(rows: np.ndarray, type_name: str) -> np.ndarray:
    """Rows of a block type -> Q8_0 rows: dequantized in float32, then rounded (the Q5_K matrices of the dynamic mix)."""
    return q8_0_rows(dequant(rows, type_name))


def bf16_rows_to_q8_0(raw: np.ndarray) -> np.ndarray:
    """BF16 rows as bytes [n][2K] -> Q8_0 rows (the head, rounded straight from Meta's BF16 release)."""
    x = (np.ascontiguousarray(raw, np.uint8).view("<u2").astype(np.uint32) << np.uint32(16)).view("<f4")
    return q8_0_rows(x)


class Gguf:
    """The GGUF's header and, memory mapped, its tensors: name -> (info, absolute offset, bytes)."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        try:
            f = GGUFFile(self.path)
        except (OSError, ValueError, KeyError, struct.error) as e:
            raise S.ConvertError(f"{self.path.name}: not a readable GGUF v3 file ({e})")
        self.kv, self.t, self.size = f.metadata, {}, self.path.stat().st_size
        if self.kv.get("general.architecture") != GGUF_ARCH:
            raise S.ConvertError(f"{self.path.name}: architecture {self.kv.get('general.architecture')!r}, expected {GGUF_ARCH!r}")
        for t in f.tensors:
            if t.name in self.t:
                raise S.ConvertError(f"{self.path.name}: duplicate tensor {t.name}")
            n = t.expected_bytes()
            if n is None:
                raise S.ConvertError(f"{t.name}: {t.type_name} {t.shape} is not a whole number of blocks (or a type this "
                                     "converter does not know)")
            off = f.data_start + t.offset
            if off + n > self.size:
                raise S.ConvertError(f"{self.path.name}: {t.name} ends at {off + n}, past the end of the file ({self.size})")
            self.t[t.name] = (t, off, n)
        self._mm = None

    @property
    def mm(self) -> np.ndarray:
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._mm

    def need(self, name: str, types, ne: list[int]) -> str:
        """The tensor must exist, be one of `types` (a name or several) with whole blocks per row, and have shape `ne`;
        returns its type."""
        types = (types,) if isinstance(types, str) else tuple(types)
        if name not in self.t:
            raise S.ConvertError(f"{self.path.name}: no tensor {name}")
        t = self.t[name][0]
        if t.type_name not in types:
            if len(types) == 1:
                raise S.ConvertError(f"{name} is {t.type_name}; this converter makes a {types[0]}-only pack")
            raise S.ConvertError(f"{name} is {t.type_name}; this converter takes {', '.join(types)} text matrices only "
                                 "(Q8_0 and Q6_K are copied, Q5_K is rounded to Q8_0)")
        if t.type_name in BLOCKS and t.shape and t.shape[0] % BLOCKS[t.type_name][0]:
            raise S.ConvertError(f"{name}: rows of {t.shape[0]} values, not a multiple of {BLOCKS[t.type_name][0]} "
                                 f"(a {t.type_name} block)")
        if ne_of(t) != list(ne):
            raise S.ConvertError(f"{name} is {t.shape}, expected {list(ne)}")
        return t.type_name

    def rows(self, name: str, r0: int, n: int, rb: int) -> np.ndarray:
        """Rows r0 .. r0 + n of a matrix as bytes [n][rb] (a view of the mapped file)."""
        off = self.t[name][1]
        return self.mm[off + r0 * rb:off + (r0 + n) * rb].reshape(n, rb)

    def raw(self, name: str) -> bytes:
        off, n = self.t[name][1:]
        return self.mm[off:off + n].tobytes()

    def f32(self, name: str) -> np.ndarray:
        return np.frombuffer(self.raw(name), "<f4")


def file_type(gg: Gguf) -> int:
    ft = gg.kv.get("general.file_type")
    if not isinstance(ft, int) or isinstance(ft, bool):
        raise S.ConvertError(f"{gg.path.name}: no integer general.file_type")
    return ft


def gguf_kv(gg: Gguf) -> dict:
    """The pack's metadata keys the GGUF carries, from its `muse-glimmer.*` keys."""
    out = {}
    for src, dst, kind in HPARAMS:
        v = gg.kv.get(f"{GGUF_ARCH}.{src}")
        if v is None:
            raise S.ConvertError(f"{gg.path.name}: no {GGUF_ARCH}.{src}")
        if kind is list:
            v = [bool(x) for x in v]
        elif kind is float:
            v = C.f32(v)
        else:
            v = int(v)
        out[f"{ARCH}.{dst}"] = v
    return out


def pack_kv(gg: Gguf, ck: M.Checkpoint, g: M.Geometry, name: str, dg=None) -> dict:
    """The pack's metadata: Meta's config.json gives every key (M.model_kv), the GGUF's hyper-parameters are the pack's
    wherever it carries them and must equal the release's; its token list and merges must be the release's;
    general.file_type is the GGUF's (llama.cpp's LLAMA_FTYPE: 7 Q8_0, 18 MOSTLY_Q6_K; the engine does not read it)."""
    kv = M.model_kv(ck, g, name, dg)
    for k, v in gguf_kv(gg).items():
        if kv.get(k) != v:
            raise S.ConvertError(f"{k}: the GGUF has {v!r}, Meta's config.json {kv.get(k)!r}")
        kv[k] = v
    for key in ("tokens", "merges"):
        k = f"tokenizer.ggml.{key}"
        have = gg.kv.get(k)
        if have != kv[k]:
            raise S.ConvertError(f"{k}: the GGUF's {len(have or [])} entries differ from the release's {len(kv[k])}")
    kv["general.file_type"] = file_type(gg)
    return kv


def bf16_rows_f32(raw: np.ndarray) -> np.ndarray:
    """BF16 rows as bytes [n][2K] -> float32 [n][K]."""
    return (np.ascontiguousarray(raw, np.uint8).view("<u2").astype(np.uint32) << np.uint32(16)).view("<f4")


class Rebalance:
    """The text matrices of the GGUF that the pack holds as Q6_K instead of the GGUF's Q8_0 (or Q5_K): `tensors` maps a GGUF
    tensor name to "Q6_K". Each is rounded from Meta's BF16 release with ggml's Q6_K quantizer and the importance matrix `imatrix`
    (llama.cpp's imatrix of the mix, per matrix: mean squared input activation per column); `cache` (optional) is a directory of
    `NAME.q6k` files of the same rows, written beforehand by the same quantizer, read instead of rounding again."""

    def __init__(self, tensors: dict, imatrix: str, cache: str | None = None, lib: str | None = None, origin: str | None = None):
        import ggml_requant as RQ
        bad = {n: t for n, t in tensors.items() if t != Q6_K}
        if bad:
            raise S.ConvertError(f"rebalance: only Q6_K is a target type, not {sorted(set(bad.values()))}")
        if not tensors:
            raise S.ConvertError("rebalance: no tensors")
        stray = sorted(n for n in tensors if not MATRIX_NAME.match(n))
        if stray:
            raise S.ConvertError(f"rebalance: not a layer's attention or FFN matrix (the embedding and the head are excluded): {', '.join(stray[:4])}")
        self.tensors, self.imatrix_path, self.origin = dict(tensors), pathlib.Path(imatrix), origin
        self.cache = pathlib.Path(cache) if cache else None
        try:
            self.q = RQ.Quantizer(lib)
            self.im = RQ.load_imatrix(imatrix)
        except (OSError, ValueError) as e:
            raise S.ConvertError(f"rebalance: {e}")
        self.RQ = RQ
        missing = sorted(n for n in tensors if n not in self.im)
        if missing:
            raise S.ConvertError(f"rebalance: no importance matrix entry for {', '.join(missing[:4])}")

    def chunks(self, bf16: M.Checkpoint, gname: str, base: str, rows: int, K: int):
        rb = K // BLOCKS[Q6_K][0] * BLOCKS[Q6_K][1]
        step = max(HEAD, REQUANT_VALUES // K // HEAD * HEAD)
        mm = None
        cached = self.cache / f"{gname}.q6k" if self.cache is not None else None
        if cached is not None and cached.is_file() and cached.stat().st_size == rows * rb:
            mm = np.memmap(cached, dtype=np.uint8, mode="r")
        for r0 in range(0, rows, step):
            n = min(step, rows - r0)
            if mm is not None:
                yield mm[r0 * rb:(r0 + n) * rb].tobytes()
            else:
                yield self.q.q6_k(bf16_rows_f32(bf16.raw_rows(base + ".weight", r0, n, K * 2)), self.im[gname]).tobytes()

    def record(self, bf16: M.Checkpoint, fingerprint) -> dict:
        return {"tensors": dict(sorted(self.tensors.items())), "count": len(self.tensors), "target": Q6_K, "from": list(REBALANCE_FROM),
                "how": REBALANCE_HOW, "source": "Meta's BF16 release values rounded to Q6_K by ggml's quantize_q6_K with the importance matrix",
                "imatrix": {"path": self.imatrix_path.name, "size": self.imatrix_path.stat().st_size, "sha256": self.RQ.sha256_file(self.imatrix_path)},
                "quantizer": {"lib": self.q.path.name, "sha256": self.q.sha256(), "origin": self.origin},
                "bf16_release": {"dir": bf16.dir.name, "config_sha256": hashlib.sha256((bf16.dir / "config.json").read_bytes()).hexdigest(),
                                 "shards": [{"path": p.name, "size": p.stat().st_size, "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                                            for p in bf16.shards]}}


def how_of(requant: bool, qk: bool, stacked: bool) -> str:
    """The `how` of a text matrix: gguf_block_copy (verbatim), _qk_unpermuted (q or k: rows put back in the release's
    order), _qgkv (the stacked attn_qgkv), gguf_q5k_to_q8_0 (a Q5_K matrix rounded to Q8_0)."""
    if stacked:
        return "gguf_qgkv_q5k_to_q8_0" if requant else "gguf_block_copy_qgkv"
    return ("gguf_q5k_to_q8_0" if requant else "gguf_block_copy") + ("_qk_unpermuted" if qk else "")


class Plan(M.Plan):
    """The pack's `gguf` tensors in order: (name, type, ne [K, rows] or [n], bytes function or chunk generator, how,
    sources). The text tensors come from the GGUF (sources `gguf:NAME`) and its norms; the drafter's and the vision tower's
    are checkpoint_museglimmer's. `head` is "gguf" (the GGUF's) or "q8_0" (Q8_0 rounded from `bf16`, Meta's BF16 release)."""

    def __init__(self, gg: Gguf, ck: M.Checkpoint, g: M.Geometry, dck: M.Checkpoint | None = None, head: str = "gguf",
                 bf16: M.Checkpoint | None = None, rebalance: Rebalance | None = None):
        self.gg, self.ck, self.g = gg, ck, g
        self.rebalance = rebalance
        self.rebalanced: set[str] = set()
        if rebalance is not None and bf16 is None:
            raise S.ConvertError("--rebalance rounds Q8_0 matrices to Q6_K from Meta's BF16 release: give --bf16-dir DIR")
        self.items: list[tuple] = []
        self.dg = None
        self.used: set[str] = set()
        self.norm_stats = [0, 0]        # values of the GGUF's norms compared with the release's, and how many differ
        if head not in HEADS:
            raise S.ConvertError(f"head {head!r}: one of {', '.join(HEADS)}")
        self.head, self.bf16 = head, bf16
        h, T = g.h, M.TEXT
        qd, kd = g.n_head * g.hd, g.n_kv * g.hd
        if g.n_layers != int(gg.kv.get(f"{GGUF_ARCH}.block_count", -1)):
            raise S.ConvertError(f"{gg.path.name}: {gg.kv.get(f'{GGUF_ARCH}.block_count')} layers, config.json {g.n_layers}")
        # one stacked attn_qgkv per layer when every attention matrix is (or is rounded to) Q8_0, else four tensors
        rows = {"q": qd, "gate": qd, "k": kd, "v": kd}
        types = {self.ptype(f"blk.{l}.attn_{n}.weight", t) for l in range(g.n_layers) for n in ATTN
                 for t in [gg.need(f"blk.{l}.attn_{n}.weight", TEXT_TYPES, [h, rows[n]])]}
        self.layout = "stacked" if types == {Q8_0} else "split"
        self.mat("token_embd.weight", [("token_embd.weight", g.n_vocab, False, T + "embed_tokens")], h)
        if head == "gguf":
            self.mat("output.weight", [("output.weight", g.n_vocab, False, "lm_head")], h)
        else:
            self.head_from_bf16()
        self.norm_of("output_norm.weight", T + "norm.weight", False)
        for l in range(g.n_layers):
            L, b = f"{T}layers.{l}.", f"blk.{l}."
            self.norm_of(b + "attn_norm.weight", L + NORMS["attn_norm.weight"], True)
            parts = [(b + "attn_q.weight", qd, True, L + "self_attn.q_proj"), (b + "attn_gate.weight", qd, False, L + "self_attn.gate_proj"),
                     (b + "attn_k.weight", kd, True, L + "self_attn.k_proj"), (b + "attn_v.weight", kd, False, L + "self_attn.v_proj")]
            if self.layout == "stacked":
                self.mat(b + "attn_qgkv.weight", parts, h)
            else:
                for part in parts:
                    self.mat(part[0], [part], h)
            self.mat(b + "attn_output.weight", [(b + "attn_output.weight", h, False, L + "self_attn.o_proj")], qd)
            self.norm_of(b + "post_attention_norm.weight", L + NORMS["post_attention_norm.weight"], True)
            self.norm_of(b + "ffn_norm.weight", L + NORMS["ffn_norm.weight"], True)
            for n, src, K, r in (("ffn_gate", "gate_proj", h, g.ff), ("ffn_up", "up_proj", h, g.ff), ("ffn_down", "down_proj", g.ff, h)):
                self.mat(f"{b}{n}.weight", [(f"{b}{n}.weight", r, False, L + "mlp." + src)], K)
            self.norm_of(b + "post_ffw_norm.weight", L + NORMS["post_ffw_norm.weight"], True)
            self.constant(b + "attn_q_norm.weight", g.hd, np.float32(g.q_scale))     # q_scale is in the metadata
            self.constant(b + "attn_k_norm.weight", g.hd, np.float32(1.0))
        left = [k for k in gg.t if k not in self.used]
        if left:
            raise S.ConvertError(f"{gg.path.name}: tensors with no place in the pack: " + ", ".join(left[:8]))
        if rebalance is not None and set(rebalance.tensors) != self.rebalanced:
            raise S.ConvertError("rebalance: not text matrices of this pack: " + ", ".join(sorted(set(rebalance.tensors) - self.rebalanced)[:8]))
        if dck is not None:
            D.add(self, dck)
        if V.present(ck):
            V.add(self)

    def ptype(self, gname: str, gt: str) -> str:
        """The pack type of a GGUF matrix of type `gt`: the rebalance's Q6_K, else the GGUF's (a Q5_K one rounded to Q8_0)."""
        if self.rebalance is not None and gname in self.rebalance.tensors:
            if gt not in REBALANCE_FROM:
                raise S.ConvertError(f"{gname} is {gt} in the GGUF: a rebalanced matrix is Q8_0 or Q5_K there")
            return Q6_K
        return REQUANT.get(gt, gt)

    def mat(self, name, parts, K):
        """Matrices `parts` ((GGUF name, rows, q/k rows reordered, release base)) stacked by rows into the pack matrix `name`
        of K values per row, all of one pack type: a GGUF type of the pack is copied, a Q5_K matrix is rounded to Q8_0; the
        release's matrix of each part must have the same shape."""
        ptypes, gtypes = set(), []
        for gname, rows, perm, base in parts:
            gt = self.gg.need(gname, TEXT_TYPES, [K, rows])
            if perm and rows % HEAD:
                raise S.ConvertError(f"{gname}: {rows} rows, not whole heads of {HEAD}")
            try:
                self.ck.need(base + ".weight", "U8", [rows, K // 2])
            except S.ConvertError as e:
                raise S.ConvertError(f"{gname}: {e} (the GGUF and the release differ in shape)")
            self.used.add(gname)
            gtypes.append(gt)
            ptypes.add(self.ptype(gname, gt))
        if len(ptypes) != 1:
            raise S.ConvertError(f"{name}: its parts are {', '.join(sorted(ptypes))}; one matrix has one type")
        ptype = ptypes.pop()
        rebal = self.rebalance is not None and parts[0][0] in self.rebalance.tensors
        if rebal and len(parts) != 1:
            raise S.ConvertError(f"{name}: a rebalanced matrix is one GGUF tensor, not a stack")
        requant = any(gt != ptype for gt in gtypes)
        how = REBALANCE_HOW if rebal else how_of(requant, any(p[2] for p in parts), len(parts) > 1)
        if rebal:
            self.rebalanced.add(parts[0][0])

        def chunks():
            perm = qk_perm()
            for (gname, rows, reorder, base), gt in zip(parts, gtypes):
                if rebal:
                    yield from self.rebalance.chunks(self.bf16, gname, base, rows, K)
                    continue
                rb = row_bytes(K, gt)
                step = max(HEAD, (ROW_CHUNK_BYTES // rb if gt == ptype else REQUANT_VALUES // K) // HEAD * HEAD)
                for r0 in range(0, rows, step):
                    n = min(step, rows - r0)
                    a = self.gg.rows(gname, r0, n, rb)
                    if gt != ptype:
                        a = to_q8_0(a, gt)
                    if reorder:
                        a = a.reshape(n // HEAD, HEAD, -1)[:, perm, :].reshape(n, -1)
                    yield np.ascontiguousarray(a).tobytes()
        self.add(name, ptype, [K, sum(p[1] for p in parts)], chunks, how,
                 [f"bf16:{parts[0][3]}.weight"] if rebal else ["gguf:" + p[0] for p in parts])

    def head_from_bf16(self):
        """`output.weight` as Q8_0 rounded from the BF16 release's lm_head; the GGUF's head is checked (shape, supported type)
        and left out."""
        g, h, bf = self.g, self.g.h, self.bf16
        if bf is None:
            raise S.ConvertError("--head q8_0 rounds the head from Meta's BF16 release: give --bf16-dir DIR")
        gt = self.gg.need("output.weight", TEXT_TYPES, [h, g.n_vocab])
        if gt == Q8_0:
            raise S.ConvertError(f"output.weight is already Q8_0 in {self.gg.path.name}: --head q8_0 would replace the GGUF's "
                                 "blocks by a rounding from BF16 (leave --head out to copy them)")
        bf.need(HEAD_BF16, "BF16", [g.n_vocab, h])
        if int(bf.text["hidden_size"]) != h or int(bf.text["vocab_size"]) != g.n_vocab:
            raise S.ConvertError(f"{bf.dir.name}: not the release's geometry (hidden {bf.text['hidden_size']}, vocab {bf.text['vocab_size']})")
        self.used.add("output.weight")
        rb = h * 2

        def chunks():
            step = 1024
            for r0 in range(0, g.n_vocab, step):
                n = min(step, g.n_vocab - r0)
                yield bf16_rows_to_q8_0(bf.raw_rows(HEAD_BF16, r0, n, rb)).tobytes()
        self.add("output.weight", Q8_0, [h, g.n_vocab], chunks, "bf16_to_q8_0", ["bf16:" + HEAD_BF16])

    def norm_of(self, name, src, centered):
        """A norm's BF16 `w` from the GGUF's fp32 tensor g (1 + w for a layer's norms, w for the final one): w = bf16(g - 1),
        refused unless fp32(1 + w) == g for every value, bit for bit. Meta's NVFP4 release's tensor `src` is read for
        comparison only (its differing values are counted in `norm_stats`)."""
        h = self.g.h
        self.gg.need(name, "F32", [h])
        self.ck.need(src, "BF16", [h])
        g = self.gg.f32(name)
        if not np.isfinite(g).all():
            raise S.ConvertError(f"{name}: not finite")
        raw = bf16_bytes(g - np.float32(1.0) if centered else g)
        w = bf16_values(raw)
        back = np.float32(1.0) + w if centered else w
        bad = back.view(np.uint32) != g.view(np.uint32)
        if bad.any():
            raise S.ConvertError(f"{name}: {int(bad.sum())} of {h} values are not {'1 + w' if centered else 'w'} of any BF16 w")
        rel = bf16_values(self.ck.raw(src))
        self.norm_stats[0] += h
        self.norm_stats[1] += int((rel.view(np.uint32) != w.view(np.uint32)).sum())
        self.used.add(name)
        self.add(name, "BF16", [h], lambda r=raw: r, "gguf_norm_w" if centered else "gguf_norm_as_stored", ["gguf:" + name])

    def constant(self, name, n, value):
        """A GGUF tensor the pack does not keep: n copies of `value` (the q and k norms), checked."""
        self.gg.need(name, "F32", [n])
        if not np.array_equal(self.gg.f32(name), np.full(n, value, np.float32)):
            raise S.ConvertError(f"{name}: not {n} copies of {float(value)}")
        self.used.add(name)


def gguf_origin(path: pathlib.Path) -> dict:
    """The Hugging Face commit and etag the GGUF was downloaded at, from huggingface_hub's metadata file beside it (if any)."""
    f = path.parent / ".cache" / "huggingface" / "download" / (path.name + ".metadata")
    if not f.is_file():
        return {}
    lines = f.read_text().split()
    return {"hf_commit": lines[0], "hf_etag": lines[1]} if len(lines) >= 2 else {}


def default_name(gg: Gguf, head: str, layout: str) -> str:
    """"Muse Glimmer 1.5 30B Q8_0", "... UD-Q6_K_XL (Q8_0 head)": the GGUF's file name after `30B-`."""
    stem = gg.path.stem
    tag = stem.split("30B-", 1)[1] if "30B-" in stem else ("Q8_0" if layout == "stacked" else "GGUF mix")
    return f"Muse Glimmer 1.5 30B {tag}" + (" (Q8_0 head)" if head == "q8_0" else "")


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    head = getattr(a, "head", None) or "gguf"
    bf16_dir = getattr(a, "bf16_dir", None)
    try:
        if len(a.gguf) != 1:
            raise S.ConvertError("one --gguf file (a GGUF of Muse Glimmer 1.5, in one piece)")
        ck = M.Checkpoint(a.checkpoint)
        g = M.Geometry(ck)
        gg = Gguf(a.gguf[0])
        dck = M.Checkpoint(a.drafter, single=True) if D.present(a) else None
        rebalance = None
        if getattr(a, "rebalance", None):
            spec = json.loads(pathlib.Path(a.rebalance).read_text())
            rebalance = Rebalance(spec["tensors"], a.imatrix, getattr(a, "q6_cache", None), getattr(a, "ggml_lib", None), spec.get("origin"))
        bck = M.Checkpoint(bf16_dir) if bf16_dir and (head == "q8_0" or rebalance is not None) else None
        if bf16_dir and head != "q8_0" and rebalance is None:
            print(f"note: --bf16-dir is read for --head q8_0 and by --verify only; this head is the GGUF's", flush=True)
        plan = Plan(gg, ck, g, dck, head, bck, rebalance)
        name = a.name or default_name(gg, head, plan.layout)
        kv = pack_kv(gg, ck, g, name, plan.dg)
        print(f"hashing {gg.path.name} ({gg.size / (1 << 30):.2f} GiB)", flush=True)
        sha = sha256_file(gg.path)
        head_src = None
        if bck is not None:
            hp = bck.t[HEAD_BF16][0]
            print(f"hashing {hp.name} (the BF16 release's shard of {HEAD_BF16})", flush=True)
            head_src = {"path": hp.name, "size": hp.stat().st_size, "fingerprint_sha256_first_last_64mib_and_size": fingerprint(hp),
                        "sha256": sha256_file(hp), "role": "head source (BF16 release)", "tensor": HEAD_BF16}
        print("pack: " + ", ".join(f"{n} x {t}" for t, n in sorted(Counter(it[1] for it in plan.items if it[1] in BLOCKS).items()))
              + f" text matrices, attention {plan.layout}, head {head}", flush=True)
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            offs = w.add_parts("gguf", [plan.tensor_bytes(it) for it in plan.items], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            for (name_, type_name, ne, _, how, _), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": TYPE_ID[type_name], "shape": [int(x) for x in ne],
                               "bytes": Plan.type_bytes(type_name, ne), "offset": off, "how": how}
            meta = meta_json(a, ck, gg, sha, kv, tens, name, fingerprint, dck, plan.norm_stats, plan.layout, head, head_src)
            if rebalance is not None:
                meta["weights"]["rebalance"] = rebalance.record(bck, fingerprint)
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def gguf_record(gg: Gguf, sha: str, fingerprint, origin: str | None = None) -> dict:
    """The meta's account of the GGUF (verify_gguf_museglimmer checks it)."""
    general = {k: v for k, v in gg.kv.items() if k.startswith("general.") and isinstance(v, (str, int, float))}
    rec = {"path": gg.path.name, "size": gg.size, "fingerprint_sha256_first_last_64mib_and_size": fingerprint(gg.path),
           "sha256": sha, "role": "text weights (GGUF)", "general": general, **gguf_origin(gg.path)}
    if origin:
        rec["origin"] = origin
    return rec


def weights_format(types: Counter) -> str:
    """"Q8_0" for a pack of Q8_0 matrices alone, else "ggml_mixed" (Q8_0 and Q6_K)."""
    return Q8_0 if set(types) == {Q8_0} else "ggml_mixed"


def meta_json(a, ck: M.Checkpoint, gg: Gguf, sha: str, kv: dict, tens: dict, name: str, fingerprint, dck=None,
              norm_stats=(0, 0), layout: str = "stacked", head: str = "gguf", head_src: dict | None = None) -> dict:
    types = Counter(t["type"] for t in tens.values() if t["type"] in BLOCKS)
    requant = [n for n, t in tens.items() if "q5k_to_q8_0" in t.get("how", "")]
    gtypes = Counter(t[0].type_name for t in gg.t.values() if t[0].type_name in BLOCKS)
    meta = {
        "format": "basalt",
        "version": 2,
        "name": name,
        "arch": ARCH,
        "converter": {"tool": "tools/convert/convert.py", "module": "gguf_museglimmer"},
        "sources": [{"path": p.name, "size": p.stat().st_size,
                     "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p), "role": "release"} for p in ck.shards]
                   + [gguf_record(gg, sha, fingerprint, getattr(a, "gguf_origin", None))] + ([head_src] if head_src else []),
        "gguf_kv": kv,
        "tensors": tens,
        "license": {"name": "Apache-2.0"},
        "checkpoint": {
            "dir": pathlib.Path(a.checkpoint).name,
            "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
            "vision": "v.*: from the release, as checkpoint_museglimmer.py writes it",
        },
        "weights": {
            "format": weights_format(types),
            "source": gg.path.name,
            "text": "every text matrix is the GGUF's ggml blocks copied verbatim in the GGUF's type (Q8_0 type 8, Q6_K type "
                    "14) [K][rows], no .scale, no .input_scale, the embedding and the head unpadded; q's and k's rows put "
                    "back in the release's order (llama.cpp's rope permutation undone, whole rows moved); a Q5_K matrix "
                    "(type 13) is dequantized and rounded to Q8_0 (ggml reference rounding), how = gguf_q5k_to_q8_0; the "
                    "head is the GGUF's unless head.source says bf16",
            "attn_layout": layout,
            "attention": "attn_qgkv = q, gate, k, v stacked by rows, all Q8_0" if layout == "stacked" else
                         "four tensors per layer attn_q, attn_gate, attn_k, attn_v, each with its own type_id (the types "
                         "differ per layer: no single-format stack)",
            "types": dict(sorted(types.items())),
            "gguf_types": dict(sorted(gtypes.items())),
            "gguf_file_type": file_type(gg),
            "requantized": requant,
            "head": {"source": "bf16" if head == "q8_0" else "gguf", "type": tens["output.weight"]["type"],
                     **({"tensor": HEAD_BF16, "rounding": "ggml reference Q8_0 (quant_codecs.q8_0) of the BF16 values",
                         "gguf_head_type": gg.t["output.weight"][0].type_name} if head == "q8_0" else {})},
            "norms": "BF16 w = bf16(g - 1) of the GGUF's fp32 layer norms g (the final norm: g), fp32(1 + w) == g checked bit "
                     "for bit for every value; the engine applies 1 + w for a layer's centered norms",
            "norms_vs_release": {"values_compared": norm_stats[0], "values_differing": norm_stats[1],
                                 "note": "Meta's NVFP4 release's norms are quantization-aware-trained and are not the source"},
            "dropped": "attn_q_norm (constant q_scale, in the metadata) and attn_k_norm (constant 1.0)",
        },
    }
    if dck is not None:
        meta["drafter"] = D.record(dck, fingerprint)
    return meta
