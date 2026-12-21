"""End-to-end tests for tools/convert/gguf_museglimmer.py and verify_gguf_museglimmer.py: the mini release of
test_checkpoint_museglimmer.py (two layers, vocabulary 300) with a mini vision tower and a mini drafter, and a mini GGUF of
the same model (llama.cpp's `muse-glimmer`: q and k rows in its rotary order, norms as fp32 1 + w, constant q and k norms, the
trailing 1 dimensions its files carry), converted with convert.py --checkpoint --gguf --drafter, read back by
verify_gguf_museglimmer.py, and checked: every text matrix's blocks in the pack byte for byte (the q/k rows put back in
the release's order, whole rows moved, no block opened), the [q; gate; k; v] stack, the unpadded embedding and head, the norms
(the GGUF's, not the release's), the metadata, and the refusals.

Two GGUF families: MuseGlimmerGgufConvertTest, the Q8_0 GGUF (stacked attn_qgkv); and MuseGlimmerGgufMixedTest, a UD-Q6_K_XL-like
mix (Q8_0, Q6_K and Q5_K blocks, a Q6_K head) converted twice, once with the GGUF's head and once with --head q8_0 from a mini
BF16 release: four attention tensors per layer, Q6_K blocks verbatim, the Q5_K matrix rounded to Q8_0 within tolerance, the head
unpadded (and as Q8_0 from BF16), the BF16 cross-check (and its control: q/k rows in the GGUF's order must fail it), and the
refusals (another architecture, Q4_K, rows that are not whole blocks of Q6_K, a changed token list, a vision tensor, a head
that is already Q8_0 with --head q8_0, --head q8_0 without --bf16-dir).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint as C  # noqa: E402
import quant_codecs as QC  # noqa: E402
import checkpoint_museglimmer as M  # noqa: E402
import gguf_museglimmer as G  # noqa: E402
import test_checkpoint_museglimmer as T  # noqa: E402
import verify_gguf_museglimmer as VG  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint_museglimmer_drafter import Drafter  # noqa: E402
from test_checkpoint_museglimmer_vision import vision_release  # noqa: E402

H, FF, NH, NKV, HD, V, L = T.H, T.FF, T.NH, T.NKV, T.HD, T.V, T.L
QD, KD = NH * HD, NKV * HD
RB = G.row_bytes(H)


def bf16_w(rng, n, scale=0.5) -> np.ndarray:
    """n random BF16 values as float32."""
    return G.bf16_values(G.bf16_bytes((rng.standard_normal(n) * scale).astype(np.float32)))


def q8_rows(rng, rows: int, K: int) -> bytes:
    """Random Q8_0 rows (fp16 scale, 32 int8 per block): every row's bytes differ."""
    nb = K // 32
    b = np.empty((rows, nb, 34), np.uint8)
    b[:, :, :2] = rng.uniform(0.001, 0.05, (rows, nb)).astype("<f2").view(np.uint8).reshape(rows, nb, 2)
    b[:, :, 2:] = rng.integers(-127, 128, (rows, nb, 32), np.int8).view(np.uint8)
    return b.tobytes()


def kq_rows(rng, rows: int, K: int, ty: str) -> bytes:
    """Random Q6_K (ql 128, qh 64, scales int8 x16, fp16 d) or Q5_K (fp16 d, dmin, scales 12, qh 32, qs 128) rows, K // 256
    blocks of a row: finite and small, every row's bytes differ. Q4_K and any other type: zeros of the right size."""
    nb = K // 256
    if ty == "Q6_K":
        b = rng.integers(0, 256, (rows, nb, 210), np.uint8)
        b[:, :, 192:208] = rng.integers(-20, 21, (rows, nb, 16), np.int8).view(np.uint8)
        b[:, :, 208:] = rng.uniform(0.0005, 0.004, (rows, nb)).astype("<f2").view(np.uint8).reshape(rows, nb, 2)
    elif ty == "Q5_K":
        b = rng.integers(0, 256, (rows, nb, 176), np.uint8)
        b[:, :, :2] = rng.uniform(0.0005, 0.004, (rows, nb)).astype("<f2").view(np.uint8).reshape(rows, nb, 2)
        b[:, :, 2:4] = rng.uniform(0.0, 0.002, (rows, nb)).astype("<f2").view(np.uint8).reshape(rows, nb, 2)
    else:
        return bytes(rows * nb * {"Q4_K": 144}.get(ty, 100))
    return b.tobytes()


def make_gguf(path: pathlib.Path, rel: pathlib.Path, seed: int = 3, arch: str = "muse-glimmer", types=None, shapes=None,
              norm_bump=None, extra=None, kv=None, tokens=None, q_norm=3.87, layers=None, file_type=7) -> dict:
    """A mini GGUF of the mini release's model (every matrix Q8_0 unless `types` names another: Q6_K, Q5_K, Q4_K); returns
    every tensor as (type, shape, bytes). The keyword arguments make the broken ones the refusal tests need."""
    ck = M.Checkpoint(rel)
    g = M.Geometry(ck)
    rkv = M.model_kv(ck, g, "toy")
    rng = np.random.default_rng(seed)
    w = GGUFWriter()
    tens = {}
    types, shapes = types or {}, shapes or {}

    def add(name, K, rows):
        ty = types.get(name, "Q8_0")
        K, rows = shapes.get(name, (K, rows))
        if ty == "Q8_0" and K % 32 == 0:
            data = q8_rows(rng, rows, K)
        elif ty == "Q8_0":                        # rows that are not whole blocks: only the total is
            data = bytes(rows * K // 32 * 34)
        elif K % 256 == 0:                        # Q6_K, Q5_K, Q4_K: blocks of 256 values
            data = kq_rows(rng, rows, K, ty)
        else:                                     # rows that are not whole blocks: only the total is
            data = bytes(rows * K // 256 * {"Q6_K": 210, "Q5_K": 176, "Q4_K": 144}[ty])
        tens[name] = (ty, [K, rows, 1, 1], data)

    def f32(name, a):
        tens[name] = ("F32", [len(a), 1, 1, 1], np.ascontiguousarray(a, "<f4").tobytes())

    add("token_embd.weight", H, V)
    f32("output_norm.weight", bf16_w(rng, H))
    add("output.weight", H, V)
    for l in range(layers or L):
        b = f"blk.{l}."
        for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            gv = np.float32(1.0) + bf16_w(rng, H)
            if norm_bump == (l, n):
                gv = gv.view(np.uint32).copy()
                gv[5] += 1                       # one step of fp32: no BF16 w gives it
                gv = gv.view(np.float32)
            f32(b + n + ".weight", gv)
        add(b + "attn_q.weight", H, QD)
        add(b + "attn_gate.weight", H, QD)
        add(b + "attn_k.weight", H, KD)
        add(b + "attn_v.weight", H, KD)
        add(b + "attn_output.weight", QD, H)
        add(b + "ffn_gate.weight", H, FF)
        add(b + "ffn_up.weight", H, FF)
        add(b + "ffn_down.weight", FF, H)
        f32(b + "attn_q_norm.weight", np.full(HD, q_norm, np.float32))
        f32(b + "attn_k_norm.weight", np.ones(HD, np.float32))
    for name, (K, rows) in (extra or {}).items():
        add(name, K, rows)
    w.add("general.architecture", arch, "string")
    w.add("general.type", "model", "string")
    w.add("general.name", "Toy-Glimmer", "string")
    w.add("general.file_type", file_type, "u32")
    for src, dst, kind in G.HPARAMS:
        v = rkv[f"{M.ARCH}.{dst}"]
        key = f"muse-glimmer.{src}"
        if kind is list:
            w.add(key, [bool(x) for x in v], "array:bool")
        elif kind is float:
            w.add(key, float(v), "f32")
        else:
            w.add(key, int(v), "u32")
    for k, (ty, v) in (kv or {}).items():
        w.add(k, v, ty)
    w.add("tokenizer.ggml.model", "gpt2", "string")
    w.add("tokenizer.ggml.tokens", tokens or rkv["tokenizer.ggml.tokens"], "array:string")
    w.add("tokenizer.ggml.merges", rkv["tokenizer.ggml.merges"], "array:string")
    for name, (ty, shape, data) in tens.items():
        w.add_raw(name, shape, ty, data)
    w.write(path)
    return tens


def convert(rel, gguf, out, drafter=None, head=None, bf16=None):
    cmd = [sys.executable, str(HERE / "convert.py"), "--checkpoint", str(rel), "--gguf", str(gguf), "--out", str(out)]
    if drafter:
        cmd += ["--drafter", str(drafter)]
    if head:
        cmd += ["--head", head]
    if bf16:
        cmd += ["--bf16-dir", str(bf16)]
    return subprocess.run(cmd, capture_output=True, text=True)


class MuseGlimmerGgufConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        for n in ("rel", "draft"):
            (cls.d / n).mkdir()
        cls.rel = T.Release(cls.d / "rel")
        vision_release(cls.d / "rel")
        Drafter(cls.d / "draft")
        cls.gguf = cls.d / "toy-Q8_0.gguf"
        cls.tens = make_gguf(cls.gguf, cls.d / "rel")
        cls.pack = cls.d / "mini.basalt"
        r = convert(cls.d / "rel", cls.gguf, cls.pack, cls.d / "draft")
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.m = ModelFile(str(cls.pack))
        cls.meta = json.loads(cls.m.read("meta"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name):
        t = self.meta["tensors"][name]
        path, off, _ = self.m.at("gguf")
        with open(path, "rb") as f:
            f.seek(off + t["offset"])
            return np.frombuffer(f.read(t["bytes"]), np.uint8), t

    def rows(self, name, K=H):
        b, t = self.tensor(name)
        return b.reshape(t["shape"][1], G.row_bytes(K))

    def src(self, name, K=H):
        ty, shape, data = self.tens[name]
        return np.frombuffer(data, np.uint8).reshape(shape[1], G.row_bytes(K))

    def verify(self, pack, gguf=None, drafter=True):
        return VG.verify(str(pack), str(self.d / "rel"), str(gguf or self.gguf), str(self.d / "draft") if drafter else None)

    def test_verify_passes(self):
        self.assertTrue(self.verify(self.pack))

    def test_verify_needs_the_drafter_it_was_built_from(self):
        self.assertFalse(self.verify(self.pack, drafter=False))

    def test_verify_through_convert_py(self):
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--verify", str(self.pack), "--checkpoint", str(self.d / "rel"),
                            "--gguf", str(self.gguf), "--drafter", str(self.d / "draft")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("OK", r.stdout)

    def test_blocks_are_copied_verbatim(self):
        for name in ("token_embd.weight", "output.weight", "blk.0.attn_output.weight", "blk.1.ffn_gate.weight",
                     "blk.1.ffn_up.weight", "blk.0.ffn_down.weight"):
            b, t = self.tensor(name)
            self.assertEqual(t["type"], "Q8_0")
            self.assertEqual(t["type_id"], 8)
            self.assertEqual(t["shape"], self.tens[name][1][:2])
            self.assertEqual(b.tobytes(), self.tens[name][2], name)

    def test_the_stack_is_q_gate_k_v_and_gate_and_v_are_verbatim(self):
        for l in range(L):
            b, t = self.tensor(f"blk.{l}.attn_qgkv.weight")
            self.assertEqual(t["shape"], [H, 2 * QD + 2 * KD])
            rows = b.reshape(-1, RB)
            self.assertEqual(rows[QD:2 * QD].tobytes(), self.tens[f"blk.{l}.attn_gate.weight"][2])
            self.assertEqual(rows[2 * QD + KD:].tobytes(), self.tens[f"blk.{l}.attn_v.weight"][2])

    def test_qk_rows_are_put_back_in_the_releases_order(self):
        # llama.cpp: GGUF row h*128 + 2i + j is the release's row h*128 + j*64 + i of head h (every block's bytes untouched)
        for l in range(L):
            rows = self.rows(f"blk.{l}.attn_qgkv.weight")
            q, k = rows[:QD], rows[2 * QD:2 * QD + KD]
            gq, gk = self.src(f"blk.{l}.attn_q.weight"), self.src(f"blk.{l}.attn_k.weight")
            for mine, theirs, heads in ((q, gq, NH), (k, gk, NKV)):
                for h in range(heads):
                    for i in range(64):
                        for j in range(2):
                            self.assertTrue(np.array_equal(mine[h * 128 + j * 64 + i], theirs[h * 128 + 2 * i + j]))
                self.assertFalse(np.array_equal(mine, theirs))          # and the order did change
                self.assertEqual(sorted(bytes(r) for r in mine), sorted(bytes(r) for r in theirs))   # the same rows, whole

    def test_the_embedding_and_the_head_are_not_padded(self):
        for name in ("token_embd.weight", "output.weight"):
            b, t = self.tensor(name)
            self.assertEqual(t["shape"], [H, V])
            self.assertEqual(t["bytes"], V * RB)
        self.assertEqual(self.meta["tensors"]["output.weight"]["how"], "gguf_block_copy")

    def test_no_nvfp4_scales_or_qk_norms_in_the_text_model(self):
        names = [n for n in self.meta["tensors"] if not n.startswith(("v.", "dflash."))]
        self.assertFalse([n for n in names if n.endswith((".scale", ".input_scale"))])
        self.assertFalse([n for n in names if self.meta["tensors"][n]["type"] == "NVFP4_PLANES"])
        self.assertFalse([n for n in names if "q_norm" in n or "k_norm" in n])

    def test_norms_are_the_ggufs_not_the_releases(self):
        rel_names = {"attn_norm": "input_layernorm", "post_ffw_norm": "post_feedforward_layernorm", "ffn_norm": "pre_feedforward_layernorm"}
        for name in ("output_norm.weight", "blk.0.attn_norm.weight", "blk.1.post_ffw_norm.weight", "blk.1.ffn_norm.weight"):
            b, t = self.tensor(name)
            self.assertEqual(t["type"], "BF16")
            wv = G.bf16_values(b.tobytes())
            gv = np.frombuffer(self.tens[name][2], "<f4")
            want = wv if name == "output_norm.weight" else np.float32(1.0) + wv
            self.assertTrue(np.array_equal(want.view(np.uint32), gv.view(np.uint32)), name)     # 1 + w == g, bit for bit
            src = M.TEXT + ("norm.weight" if name == "output_norm.weight" else
                            f"layers.{name[4]}.{rel_names[name[6:-7]]}.weight")
            self.assertNotEqual(b.tobytes(), self.rel.tens[src][2])    # Meta's NVFP4 norms are not the source
        stats = self.meta["weights"]["norms_vs_release"]
        self.assertEqual(stats["values_compared"], H * (1 + 4 * L))
        self.assertGreater(stats["values_differing"], 0)

    def test_metadata(self):
        kv = self.meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "museglimmer")
        self.assertEqual(kv["general.file_type"], 7)
        self.assertEqual(kv["museglimmer.attention.sliding_window_pattern"], [True, False])
        self.assertEqual(kv["museglimmer.output_multiplier"], C.f32(0.25))
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), V)
        self.assertEqual(self.meta["weights"]["format"], "Q8_0")
        by_name = {s["path"]: s for s in self.meta["sources"]}
        g = by_name[self.gguf.name]
        self.assertEqual(g["sha256"], hashlib.sha256(self.gguf.read_bytes()).hexdigest())
        self.assertEqual(g["size"], self.gguf.stat().st_size)
        how = {n: t["how"] for n, t in self.meta["tensors"].items()}
        self.assertEqual(how["blk.0.attn_qgkv.weight"], "gguf_block_copy_qgkv")
        self.assertEqual(how["blk.0.attn_norm.weight"], "gguf_norm_w")
        self.assertEqual(how["output_norm.weight"], "gguf_norm_as_stored")
        self.assertTrue(any(n.startswith("v.") for n in how) and any(n.startswith("dflash.") for n in how))

    def test_a_changed_pack_byte_fails_verify(self):
        for name in ("blk.1.ffn_up.weight", "blk.0.attn_norm.weight"):
            bad = self.d / "bad.basalt"
            bad.write_bytes(self.pack.read_bytes())
            t = self.meta["tensors"][name]
            _, off, _ = ModelFile(str(bad)).at("gguf")
            with open(bad, "r+b") as f:
                f.seek(off + t["offset"] + t["bytes"] - 7)
                v = f.read(1)[0]
                f.seek(-1, 1)
                f.write(bytes([v ^ 1]))
            self.assertFalse(self.verify(bad), name)

    def test_a_changed_gguf_byte_fails_verify(self):
        other = self.d / "other.gguf"
        data = bytearray(self.gguf.read_bytes())
        _, off, _ = G.Gguf(self.gguf).t["blk.1.ffn_up.weight"]
        data[off + 5] ^= 1
        other.write_bytes(bytes(data))
        self.assertFalse(self.verify(self.pack, gguf=other))

    # ---- refusals
    def refuse(self, text, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            g = d / "x.gguf"
            make_gguf(g, self.d / "rel", **kw)
            r = convert(self.d / "rel", g, d / "x.basalt")
            self.assertNotEqual(r.returncode, 0, "converted")
            self.assertIn(text, r.stdout + r.stderr)
            self.assertFalse((d / "x.basalt").exists())

    def test_a_matrix_of_a_type_the_pack_lacks_is_refused(self):
        self.refuse("takes Q8_0, Q6_K, Q5_K text matrices only", types={"blk.1.attn_v.weight": "Q4_K"})

    def test_a_norm_that_is_not_1_plus_w_is_refused(self):
        self.refuse("of any BF16 w", norm_bump=(1, "ffn_norm"))

    def test_a_vision_tensor_in_the_gguf_is_refused(self):
        self.refuse("tensors with no place in the pack", extra={"v.blk.0.attn_q.weight": (H, H)})

    def test_another_architecture_is_refused(self):
        self.refuse("expected 'muse-glimmer'", arch="llama")

    def test_a_wrong_shape_is_refused(self):
        self.refuse("expected", shapes={"blk.0.attn_v.weight": (H, 2 * KD)})

    def test_rows_that_are_not_whole_blocks_are_refused(self):
        self.refuse("not a multiple of 32", shapes={"blk.0.attn_v.weight": (48, 2)})

    def test_q6_k_rows_that_are_not_whole_blocks_are_refused(self):
        self.refuse("not a multiple of 256", types={"blk.0.attn_v.weight": "Q6_K"}, shapes={"blk.0.attn_v.weight": (128, 2)})

    def test_a_changed_hyper_parameter_is_refused(self):
        self.refuse("the GGUF has", kv={"muse-glimmer.attention.head_count": ("u32", 3)})

    def test_a_changed_token_list_is_refused(self):
        ck = M.Checkpoint(self.d / "rel")
        toks = list(M.model_kv(ck, M.Geometry(ck), "t")["tokenizer.ggml.tokens"])
        toks[7] = "changed"
        self.refuse("tokenizer.ggml.tokens", tokens=toks)

    def test_a_q_norm_that_is_not_the_constant_is_refused(self):
        self.refuse("attn_q_norm", q_norm=3.5)

    def test_a_tensor_of_an_extra_layer_is_refused(self):
        self.refuse("no place in the pack", layers=L + 1)

    def test_two_ggufs_are_refused(self):
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(self.d / "rel"), "--gguf", str(self.gguf),
                            "--gguf", str(self.gguf), "--out", str(self.d / "y.basalt")], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("one --gguf", r.stdout + r.stderr)


# ---------------------------------------------------------------------------------------------- the dynamic mix
# a UD-Q6_K_XL-like mix of the mini model: per layer and matrix a type of its own (attention matrices of both layers differ),
# one Q5_K attn_gate, the head Q6_K, the embedding Q8_0
MIX = {"output.weight": "Q6_K",
       "blk.0.attn_q.weight": "Q6_K", "blk.0.attn_v.weight": "Q6_K", "blk.0.attn_output.weight": "Q6_K",
       "blk.0.ffn_up.weight": "Q6_K", "blk.0.ffn_down.weight": "Q6_K",
       "blk.1.attn_gate.weight": "Q5_K", "blk.1.attn_k.weight": "Q6_K", "blk.1.ffn_gate.weight": "Q6_K"}


def release_order(rows: np.ndarray, heads: int) -> np.ndarray:
    """Float rows [heads*128][K] in the GGUF's rotary order -> the release's: release row h*128 + j*64 + i is GGUF row
    h*128 + 2i + j."""
    return rows.reshape(heads, G.HEAD, -1)[:, G.qk_perm(), :].reshape(rows.shape)


def bf16_release(d: pathlib.Path, rel: pathlib.Path, tens: dict, wrong_q_order: bool = False) -> dict:
    """A mini BF16 release of the mixed GGUF's model: every matrix is the GGUF's dequantized values rounded to BF16 (in the
    release's row order; `wrong_q_order` leaves layer 0's q in the GGUF's), the norms w with fp32(1 + w) = the GGUF's norm, a
    lm_head that is the GGUF head's dequantized values. Returns its tensors as the checkpoint has them (name -> (dtype, shape, bytes))."""
    d.mkdir(exist_ok=True)
    out = {}

    def deq(name):
        ty, shape, data = tens[name]
        K, rows = shape[:2]
        rb = G.row_bytes(K, ty)
        return G.dequant(np.frombuffer(data, np.uint8).reshape(rows, rb), ty)

    def put(name, x):
        x = np.ascontiguousarray(x, np.float32)
        out[name] = ("BF16", tuple(x.shape), G.bf16_bytes(x.reshape(-1)))

    put(M.TEXT + "embed_tokens.weight", deq("token_embd.weight"))
    put("lm_head.weight", deq("output.weight"))
    put(M.TEXT + "norm.weight", np.frombuffer(tens["output_norm.weight"][2], "<f4"))
    for l in range(L):
        P, b = f"{M.TEXT}layers.{l}.", f"blk.{l}."
        for n, src in G.NORMS.items():
            put(P + src, np.frombuffer(tens[b + n][2], "<f4") - np.float32(1.0))
        for n, hf, heads in (("attn_q", "self_attn.q_proj", NH), ("attn_k", "self_attn.k_proj", NKV)):
            x = deq(b + n + ".weight")
            put(P + hf + ".weight", x if (wrong_q_order and l == 0 and n == "attn_q") else release_order(x, heads))
        for n, hf in (("attn_gate", "self_attn.gate_proj"), ("attn_v", "self_attn.v_proj"), ("attn_output", "self_attn.o_proj"),
                      ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"), ("ffn_down", "mlp.down_proj")):
            put(P + hf + ".weight", deq(b + n + ".weight"))
    T.write_safetensors(d / "model-00001-of-00001.safetensors", out)
    cfg = json.loads((rel / "config.json").read_text())
    cfg.pop("quantization_config", None)
    (d / "config.json").write_text(json.dumps(cfg))
    return out


class MuseGlimmerGgufMixedTest(unittest.TestCase):
    """The UD-Q6_K_XL-like mix: Q8_0 + Q6_K + one Q5_K matrix, a Q6_K head, converted with the GGUF's head and with --head q8_0."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        for n in ("rel", "draft"):
            (cls.d / n).mkdir()
        cls.rel = T.Release(cls.d / "rel")
        vision_release(cls.d / "rel")
        Drafter(cls.d / "draft")
        cls.gguf = cls.d / "Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf"
        cls.tens = make_gguf(cls.gguf, cls.d / "rel", types=MIX, file_type=18)
        cls.bf = cls.d / "bf16"
        cls.bf_tens = bf16_release(cls.bf, cls.d / "rel", cls.tens)
        cls.packs, cls.metas, cls.models = {}, {}, {}
        for head in ("gguf", "q8_0"):
            out = cls.d / f"mix-{head}.basalt"
            r = convert(cls.d / "rel", cls.gguf, out, cls.d / "draft", head=head, bf16=cls.bf if head == "q8_0" else None)
            if r.returncode:
                raise AssertionError(r.stdout + r.stderr)
            cls.packs[head], cls.models[head] = out, ModelFile(str(out))
            cls.metas[head] = json.loads(cls.models[head].read("meta"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name, head="q8_0"):
        t = self.metas[head]["tensors"][name]
        path, off, _ = self.models[head].at("gguf")
        with open(path, "rb") as f:
            f.seek(off + t["offset"])
            return np.frombuffer(f.read(t["bytes"]), np.uint8), t

    def src(self, name):
        ty, shape, data = self.tens[name]
        return np.frombuffer(data, np.uint8).reshape(shape[1], G.row_bytes(shape[0], ty))

    def verify(self, pack, bf16=True, drafter=True, rel=None, gguf=None):
        return VG.verify(str(pack), str(rel or self.d / "rel"), str(gguf or self.gguf), str(self.d / "draft") if drafter else None,
                         str(self.bf) if bf16 is True else (str(bf16) if bf16 else None))

    # ---- verify
    def test_both_packs_verify_with_the_bf16_cross_check(self):
        self.assertTrue(self.verify(self.packs["q8_0"]))
        self.assertTrue(self.verify(self.packs["gguf"]))
        self.assertTrue(self.verify(self.packs["gguf"], bf16=False))        # the GGUF's head needs no BF16 release

    def test_a_head_from_bf16_needs_the_bf16_release_to_verify(self):
        with self.assertRaises(G.S.ConvertError):
            self.verify(self.packs["q8_0"], bf16=False)

    def test_verify_through_convert_py_with_bf16(self):
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--verify", str(self.packs["q8_0"]), "--checkpoint",
                            str(self.d / "rel"), "--gguf", str(self.gguf), "--drafter", str(self.d / "draft"), "--bf16-dir", str(self.bf)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("OK", r.stdout)
        self.assertIn("Q5_K->Q8_0", r.stdout)
        self.assertIn("control", r.stdout)

    def test_the_bf16_cross_check_reports_every_type_and_the_control_fails(self):
        meta = self.metas["q8_0"]
        m = self.models["q8_0"]
        path, off, _ = m.at("gguf")
        gmap = np.memmap(path, dtype=np.uint8, mode="r")
        bad = []
        res = VG.bf16_check(meta, gmap, off, G.Gguf(self.gguf), M.Checkpoint(self.bf), bad.append)
        self.assertEqual(bad, [])
        self.assertEqual(set(res["rels"]), {"Q8_0", "Q6_K", "Q5_K->Q8_0", "head Q8_0 (from BF16)"})
        for label, bound in (("Q8_0", 0.012), ("Q6_K", 0.03), ("Q5_K->Q8_0", 0.06), ("head Q8_0 (from BF16)", 0.012)):
            self.assertLess(max(res["rels"][label]), bound, label)
        self.assertGreater(len(res["control"]), 0)
        self.assertGreater(min(res["control"]), 0.5)            # the GGUF's q/k rows in their own order are far from BF16's
        self.assertEqual(res["norms_bad"], 0)

    def test_q_rows_left_in_the_ggufs_order_fail_the_bf16_cross_check(self):
        wrong = bf16_release(self.d / "bf16_wrong", self.d / "rel", self.tens, wrong_q_order=True)   # a release with q in the GGUF's order
        self.assertNotEqual(wrong[M.TEXT + "layers.0.self_attn.q_proj.weight"][2], self.bf_tens[M.TEXT + "layers.0.self_attn.q_proj.weight"][2])
        self.assertFalse(self.verify(self.packs["q8_0"], bf16=self.d / "bf16_wrong"))

    def test_a_changed_pack_byte_fails_verify(self):
        for name in ("blk.0.ffn_up.weight", "blk.1.attn_k.weight", "blk.1.attn_gate.weight", "output.weight"):    # Q6_K x3, Q8_0 (rounded)
            bad = self.d / "bad.basalt"
            bad.write_bytes(self.packs["q8_0"].read_bytes())
            t = self.metas["q8_0"]["tensors"][name]
            _, off, _ = ModelFile(str(bad)).at("gguf")
            with open(bad, "r+b") as f:
                f.seek(off + t["offset"] + t["bytes"] // 2 + 1)
                v = f.read(1)[0]
                f.seek(-1, 1)
                f.write(bytes([v ^ 1]))
            self.assertFalse(self.verify(bad), name)

    def test_a_changed_gguf_byte_fails_verify(self):
        other = self.d / "other.gguf"
        data = bytearray(self.gguf.read_bytes())
        _, off, _ = G.Gguf(self.gguf).t["blk.0.ffn_up.weight"]
        data[off + 5] ^= 1
        other.write_bytes(bytes(data))
        self.assertFalse(self.verify(self.packs["gguf"], bf16=False, gguf=other))

    # ---- layout, types, block copy
    def test_attention_is_four_tensors_with_a_type_each(self):
        for head in ("gguf", "q8_0"):
            tens = self.metas[head]["tensors"]
            self.assertFalse([n for n in tens if "attn_qgkv" in n])
            self.assertEqual(self.metas[head]["weights"]["attn_layout"], "split")
        for l, want in ((0, ("Q6_K", "Q8_0", "Q8_0", "Q6_K")), (1, ("Q8_0", "Q8_0", "Q6_K", "Q8_0"))):   # q, gate (Q5_K -> Q8_0), k, v
            for n, ty in zip(("attn_q", "attn_gate", "attn_k", "attn_v"), want):
                t = self.metas["q8_0"]["tensors"][f"blk.{l}.{n}.weight"]
                self.assertEqual(t["type"], ty, (l, n))
                self.assertEqual(t["type_id"], {"Q8_0": 8, "Q6_K": 14}[ty])
        self.assertEqual(self.metas["q8_0"]["tensors"]["blk.0.attn_q.weight"]["shape"], [H, QD])
        self.assertEqual(self.metas["q8_0"]["tensors"]["blk.0.attn_k.weight"]["shape"], [H, KD])

    def test_no_q5_k_in_the_pack_and_the_type_mix_is_recorded(self):
        for head in ("gguf", "q8_0"):
            meta = self.metas[head]
            types = {t["type"] for t in meta["tensors"].values()}
            self.assertNotIn("Q5_K", types)
            self.assertEqual(meta["weights"]["format"], "ggml_mixed")
            self.assertEqual(meta["weights"]["requantized"], ["blk.1.attn_gate.weight"])
            self.assertEqual(meta["weights"]["gguf_types"], dict(Counter(t[0] for n, t in self.tens.items() if t[0] in G.BLOCKS)))
            self.assertEqual(meta["gguf_kv"]["general.file_type"], 18)
        # the GGUF-head pack: every MIX matrix that is Q6_K stays Q6_K (the head too), the rest (and the rounded Q5_K) is Q8_0
        n_q6 = len([n for n, t in MIX.items() if t == "Q6_K"])
        got = self.metas["gguf"]["weights"]["types"]
        self.assertEqual(got["Q6_K"], n_q6)
        self.assertEqual(got["Q6_K"] + got["Q8_0"], 2 + L * 8)                          # embedding, head, 8 matrices a layer

    def test_q6_k_and_q8_0_blocks_are_copied_verbatim(self):
        for name in ("token_embd.weight", "blk.0.attn_gate.weight", "blk.1.attn_q.weight", "blk.0.attn_output.weight", "blk.1.attn_v.weight",
                     "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.1.ffn_gate.weight", "blk.1.ffn_up.weight"):
            b, t = self.tensor(name)
            ty, shape, data = self.tens[name]
            self.assertEqual(t["type"], ty, name)
            self.assertEqual(t["type_id"], {"Q8_0": 8, "Q6_K": 14}[ty])
            self.assertEqual(t["shape"], shape[:2])
            self.assertEqual(t["bytes"], shape[1] * G.row_bytes(shape[0], ty))
            if name.endswith(("attn_q.weight", "attn_k.weight")):
                continue
            self.assertEqual(b.tobytes(), data, name)
            self.assertEqual(t["how"], "gguf_block_copy")
        self.assertEqual(self.tensor("blk.0.ffn_up.weight")[1]["bytes"], FF * (H // 256) * 210)        # Q6_K: 210 bytes per 256 values

    def test_qk_rows_are_put_back_for_q6_k_and_q8_0(self):
        for name, heads in (("blk.0.attn_q.weight", NH), ("blk.1.attn_q.weight", NH), ("blk.0.attn_k.weight", NKV), ("blk.1.attn_k.weight", NKV)):
            b, t = self.tensor(name)
            ty = self.tens[name][0]
            self.assertEqual(t["type"], ty)
            self.assertEqual(t["how"], "gguf_block_copy_qk_unpermuted")
            mine, theirs = b.reshape(t["shape"][1], -1), self.src(name)
            for h in range(heads):
                for i in range(64):
                    for j in range(2):
                        self.assertTrue(np.array_equal(mine[h * 128 + j * 64 + i], theirs[h * 128 + 2 * i + j]), (name, h, i, j))
            self.assertFalse(np.array_equal(mine, theirs))
            self.assertEqual(sorted(bytes(r) for r in mine), sorted(bytes(r) for r in theirs))       # whole rows, no block opened

    def test_the_q5_k_matrix_is_rounded_to_q8_0_within_tolerance(self):
        name = "blk.1.attn_gate.weight"
        b, t = self.tensor(name)
        self.assertEqual((t["type"], t["type_id"], t["how"]), ("Q8_0", 8, "gguf_q5k_to_q8_0"))
        self.assertEqual(t["bytes"], QD * G.row_bytes(H))
        got = G.dequant(b.reshape(QD, -1), "Q8_0")
        want = G.dequant(self.src(name), "Q5_K")
        rel = float(np.linalg.norm(got - want) / np.linalg.norm(want))
        self.assertLess(rel, 0.01)
        self.assertGreater(rel, 0.0)                                                   # it is a rounding, not a copy
        self.assertEqual(b.tobytes(), QC.q8_0(np.ascontiguousarray(want, np.float32)))      # ggml's reference rounding of the dequantized rows

    def test_the_gguf_head_is_q6_k_verbatim_and_unpadded(self):
        b, t = self.tensor("output.weight", "gguf")
        self.assertEqual((t["type"], t["type_id"], t["how"], t["shape"]), ("Q6_K", 14, "gguf_block_copy", [H, V]))
        self.assertEqual(t["bytes"], V * (H // 256) * 210)                              # 300 rows: no padding to 128-row tiles
        self.assertEqual(b.tobytes(), self.tens["output.weight"][2])
        self.assertEqual(self.metas["gguf"]["weights"]["head"], {"source": "gguf", "type": "Q6_K"})

    def test_the_q8_0_head_is_rounded_from_the_bf16_release(self):
        b, t = self.tensor("output.weight", "q8_0")
        self.assertEqual((t["type"], t["type_id"], t["how"], t["shape"]), ("Q8_0", 8, "bf16_to_q8_0", [H, V]))
        self.assertEqual(t["bytes"], V * G.row_bytes(H))
        lm = G.bf16_values(self.bf_tens["lm_head.weight"][2]).reshape(V, H)
        self.assertEqual(b.tobytes(), QC.q8_0(np.ascontiguousarray(lm, np.float32)))
        self.assertNotEqual(b.tobytes()[:G.row_bytes(H)], self.src("output.weight")[0].tobytes()[:G.row_bytes(H)])
        w = self.metas["q8_0"]["weights"]["head"]
        self.assertEqual((w["source"], w["type"], w["tensor"], w["gguf_head_type"]), ("bf16", "Q8_0", "lm_head.weight", "Q6_K"))
        src = [s for s in self.metas["q8_0"]["sources"] if s.get("role", "").startswith("head source")]
        self.assertEqual(len(src), 1)
        self.assertEqual(src[0]["sha256"], hashlib.sha256((self.bf / "model-00001-of-00001.safetensors").read_bytes()).hexdigest())

    def test_the_head_variants_differ_only_in_the_head(self):
        a, b = self.metas["gguf"]["tensors"], self.metas["q8_0"]["tensors"]
        self.assertEqual(list(a), list(b))
        self.assertEqual([n for n in a if (a[n]["type"], a[n]["how"]) != (b[n]["type"], b[n]["how"])], ["output.weight"])
        for n in a:
            if n != "output.weight":
                self.assertEqual(self.tensor(n, "gguf")[0].tobytes(), self.tensor(n, "q8_0")[0].tobytes(), n)

    def test_norms_are_the_ggufs_and_check_bitwise(self):
        for name in ("output_norm.weight", "blk.0.attn_norm.weight", "blk.1.post_ffw_norm.weight"):
            b, t = self.tensor(name)
            wv = G.bf16_values(b.tobytes())
            gv = np.frombuffer(self.tens[name][2], "<f4")
            want = wv if name == "output_norm.weight" else np.float32(1.0) + wv
            self.assertTrue(np.array_equal(want.view(np.uint32), gv.view(np.uint32)), name)
        self.assertFalse([n for n in self.metas["q8_0"]["tensors"] if ("q_norm" in n or "k_norm" in n) and not n.startswith("dflash.")])

    def test_the_sources_name_the_gguf_and_the_release(self):
        meta = self.metas["gguf"]
        by = {s["path"]: s for s in meta["sources"]}
        g = by[self.gguf.name]
        self.assertEqual(g["sha256"], hashlib.sha256(self.gguf.read_bytes()).hexdigest())
        self.assertEqual(g["size"], self.gguf.stat().st_size)
        self.assertEqual(g["general"]["general.file_type"], 18)
        self.assertIn("model-00001-of-00001.safetensors", by)                           # the NVFP4 release's shard
        self.assertEqual(meta["name"], "Muse Glimmer 1.5 30B UD-Q6_K_XL")
        self.assertEqual(self.metas["q8_0"]["name"], "Muse Glimmer 1.5 30B UD-Q6_K_XL (Q8_0 head)")
        self.assertIn("weights", meta)
        self.assertNotIn("every value the release's bytes", json.dumps(meta))

    # ---- a Q8_0 GGUF with a Q5_K matrix keeps the stacked layout
    def test_q8_0_and_q5_k_only_stays_stacked_with_the_q5_k_part_rounded(self):
        g = self.d / "q8q5.gguf"
        tens = make_gguf(g, self.d / "rel", types={"blk.1.attn_gate.weight": "Q5_K"})
        out = self.d / "q8q5.basalt"
        r = convert(self.d / "rel", g, out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        meta = json.loads(ModelFile(str(out)).read("meta"))
        self.assertEqual(meta["weights"]["attn_layout"], "stacked")
        self.assertEqual(meta["weights"]["format"], "Q8_0")
        self.assertEqual(meta["tensors"]["blk.1.attn_qgkv.weight"]["how"], "gguf_qgkv_q5k_to_q8_0")
        self.assertEqual(meta["tensors"]["blk.0.attn_qgkv.weight"]["how"], "gguf_block_copy_qgkv")
        self.assertTrue(VG.verify(str(out), str(self.d / "rel"), str(g), None, None))
        self.assertEqual(tens["blk.1.attn_gate.weight"][0], "Q5_K")

    # ---- refusals
    def refuse(self, text, args=(), **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            g = d / "x.gguf"
            make_gguf(g, self.d / "rel", **kw)
            cmd = [sys.executable, str(HERE / "convert.py"), "--checkpoint", str(self.d / "rel"), "--gguf", str(g), "--out", str(d / "x.basalt"), *args]
            r = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, "converted")
            self.assertIn(text, r.stdout + r.stderr)
            self.assertFalse((d / "x.basalt").exists())

    def test_q4_k_is_refused(self):
        self.refuse("takes Q8_0, Q6_K, Q5_K text matrices only", types={**MIX, "blk.0.ffn_down.weight": "Q4_K"})

    def test_q6_k_rows_that_are_not_whole_blocks_are_refused(self):
        self.refuse("not a multiple of 256", types={**MIX, "blk.1.ffn_up.weight": "Q6_K"}, shapes={"blk.1.ffn_up.weight": (128, 2)})

    def test_another_architecture_is_refused(self):
        self.refuse("expected 'muse-glimmer'", arch="llama", types=MIX)

    def test_a_changed_token_list_is_refused(self):
        ck = M.Checkpoint(self.d / "rel")
        toks = list(M.model_kv(ck, M.Geometry(ck), "t")["tokenizer.ggml.tokens"])
        toks[7] = "changed"
        self.refuse("tokenizer.ggml.tokens", tokens=toks, types=MIX)

    def test_a_vision_tensor_in_the_gguf_is_refused(self):
        self.refuse("tensors with no place in the pack", types=MIX, extra={"v.blk.0.attn_q.weight": (H, H)})

    def test_head_q8_0_without_the_bf16_release_is_refused(self):
        self.refuse("--bf16-dir", args=("--head", "q8_0"), types=MIX)

    def test_head_q8_0_for_a_gguf_whose_head_is_q8_0_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            g = d / "x.gguf"
            make_gguf(g, self.d / "rel")
            r = convert(self.d / "rel", g, d / "x.basalt", head="q8_0", bf16=self.bf)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("already Q8_0", r.stdout + r.stderr)

    def test_a_head_option_without_a_gguf_is_refused(self):
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(self.d / "rel"), "--head", "q8_0", "--out",
                            str(self.d / "z.basalt")], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
