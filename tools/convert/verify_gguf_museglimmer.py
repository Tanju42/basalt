"""Read a Q8_0 / Q6_K museglimmer pack back against the GGUF and Meta's NVFP4 release it was built from (tools/convert/
gguf_museglimmer.py): this file as a command, or tools/convert/convert.py --verify PACK --checkpoint DIR --gguf FILE.

  * every section's SHA-256 (the header's) against its bytes, and the section alignments;
  * the release's shards and the GGUF (size, fingerprint, and the full SHA-256 the meta records) and config.json against what
    the meta records (and, for a head rounded from BF16, the BF16 release's lm_head shard);
  * the tensor table against the plan the converter makes of the sources (names, types, shapes, sizes, offsets), every
    tensor of `gguf` against the conversion repeated, the metadata and the tokenizer sections against theirs;
  * the GGUF's bits, independently of the converter: every Q8_0 / Q6_K tensor of the pack taken apart (a stacked [q; gate; k; v]
    split, q's and k's rows put back in llama.cpp's rotary order by the inverse move) and compared byte for byte with the GGUF's
    tensors (type and type_id equal); a Q5_K tensor the pack holds as Q8_0 (how gguf_q5k_to_q8_0) against its own dequantized
    values (relative RMS <= 0.01 over the whole matrix, besides the exact repeat); every GGUF tensor found in the pack (the
    norms as `fp32(1 + w) == g` bit for bit, the q and k norms as their constants), nothing in the pack the GGUF lacks;
  * the `muse-glimmer.*` hyper-parameters of the GGUF against the pack's metadata;
  * the vision tower's (and with --drafter DIR, the drafter's) bits against Meta's release, as verify_museglimmer.py does;
  * with --bf16-dir DIR (Meta's BF16 release; slow over NFS; REQUIRED when the pack's head is rounded from BF16): sampled rows
    of every matrix dequantized and compared with the BF16 rows, per type (Q8_0 <= 0.012, Q6_K <= 0.03, Q5_K source rounded to
    Q8_0 <= 0.06, the head by its type), the control that the GGUF's own q and k rows (not put back in order) fail it, and the
    BF16 norms w with `fp32(1 + w) == g`.
Writes nothing; returns True when everything agrees. Needs numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
import time
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_museglimmer as M  # noqa: E402
import checkpoint_museglimmer_drafter as D  # noqa: E402
import checkpoint_museglimmer_vision as V  # noqa: E402
import convert_job  # noqa: E402
import gguf_museglimmer as G  # noqa: E402
import model_sections as S  # noqa: E402
import verify_museglimmer as VM  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, Stream  # noqa: E402

Q8_REL_RMS = 0.012           # Q8_0 of a BF16 matrix: 0.0053 .. 0.0096 measured over the model's 418 tensors (P1)
REL_RMS = {"Q8_0": Q8_REL_RMS, "Q6_K": 0.03, "Q5_K": 0.06}     # P1 2.3: Q6_K 0.0186-0.0235, Q5_K (source of a Q8_0 matrix) 0.0383-0.0389
REQUANT_REL_RMS = 0.01       # a Q5_K matrix rounded to Q8_0 vs its own Q5_K values (Q8_0's own error ~0.0055)
CONTROL_REL_RMS = 0.5        # rows not put back in order are another row's: far above
SAMPLE_ROWS = 8              # per part of a matrix
SAMPLE_ROWS_VOCAB = 64       # the embedding and the head
HF_NAME = {"attn_q": "self_attn.q_proj", "attn_gate": "self_attn.gate_proj", "attn_k": "self_attn.k_proj",
           "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj",
           "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}


def sources(name: str) -> list[tuple[str, bool]]:
    """The GGUF tensors a pack matrix is made of, in order: (GGUF name, q's or k's rows reordered)."""
    if name.endswith(".attn_qgkv.weight"):
        b = name[:-len("attn_qgkv.weight")]
        return [(b + "attn_q.weight", True), (b + "attn_gate.weight", False), (b + "attn_k.weight", True), (b + "attn_v.weight", False)]
    return [(name, name.endswith((".attn_q.weight", ".attn_k.weight")))]


def hf_bases(name: str) -> list[str]:
    """The release's matrices (base names, no `.weight`) a pack matrix is made of, in the order of `sources`."""
    T = M.TEXT
    if name == "token_embd.weight":
        return [T + "embed_tokens"]
    if name == "output.weight":
        return ["lm_head"]
    l, rest = name[4:].split(".", 1)
    L, kind = f"{T}layers.{l}.", rest[:-len(".weight")]
    return [L + "self_attn." + n for n in M.QGKV] if kind == "attn_qgkv" else [L + HF_NAME[kind]]


def label_of(name: str, t: dict) -> tuple[str, float]:
    """(type label, bound of the relative RMS against BF16) of a pack matrix."""
    how, ty = t.get("how", ""), t["type"]
    if how == "bf16_to_q8_0":
        return "head Q8_0 (from BF16)", REL_RMS[ty]
    if name == "output.weight":
        return f"head {ty}", REL_RMS[ty]
    if "q5k_to_q8_0" in how:
        return "Q5_K->Q8_0", REL_RMS["Q5_K"]
    return ty, REL_RMS[ty]


def undo_order() -> np.ndarray:
    """For a head's 128 rows in the pack's order (the release's: row j*64 + i), the GGUF's row 2i + j put in place:
    gguf_row[q] = pack_row[inv[q]]."""
    inv = np.empty(G.HEAD, np.int64)
    for i in range(G.HEAD // 2):
        for j in range(2):
            inv[2 * i + j] = j * (G.HEAD // 2) + i
    return inv


def G_sha(path: str) -> str:
    return G.sha256_file(pathlib.Path(path))


def q8_0_rows(rows: np.ndarray) -> np.ndarray:
    """Q8_0 rows as bytes [n][K/32 * 34] -> float32 [n][K]."""
    return G.dequant(rows, "Q8_0")


def verify(pack: str, checkpoint: str, gguf: str, drafter: str | None = None, bf16_dir: str | None = None,
           full_hash: bool = True, imatrix: str | None = None, ggml_lib: str | None = None) -> bool:
    import tokenizer
    t0 = time.time()
    problems: list[str] = []

    def bad(msg):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != M.ARCH:
        raise S.ConvertError(f"{pack}: arch {meta.get('arch')!r}, not {M.ARCH}")
    if meta.get("converter", {}).get("module") != "gguf_museglimmer":
        raise S.ConvertError(f"{pack}: not a pack of gguf_museglimmer.py (use verify_museglimmer.py for a release pack)")
    w = meta.get("weights", {})
    head = "q8_0" if w.get("head", {}).get("source") == "bf16" else "gguf"      # a pack of the Q8_0 converter has no `head`: the GGUF's
    if head == "q8_0" and not bf16_dir:
        raise S.ConvertError(f"{pack}: its head is rounded from Meta's BF16 release; give --bf16-dir DIR (the repeat needs it)")
    ck = M.Checkpoint(checkpoint)
    gg = G.Gguf(gguf)
    bck = M.Checkpoint(bf16_dir) if bf16_dir else None
    print(f"{pack}: {len(m.names())} sections, {m.total_bytes} bytes; release {len(ck.shards)} shards, {len(ck.t)} tensors; "
          f"GGUF {gg.path.name} {gg.size} bytes, {len(gg.t)} tensors; head {head}", flush=True)
    for n in m.names():
        off, size = m.section(n)
        ok = m.verify(n)
        print(f"  {n:<24} {off:>16} {size:>16}  {'sha256 ok' if ok else 'sha256 MISMATCH'}")
        if not ok or off % SECTION_ALIGN:
            bad(f"section {n}: " + ("checksum differs" if not ok else "not 2 MiB aligned"))

    srcs = meta.get("sources", [])
    have = {s["path"]: s for s in srcs if s.get("role") == "release"}
    ggufs = [s for s in srcs if s.get("role", "").startswith("text weights")]
    heads = [s for s in srcs if s.get("role", "").startswith("head source")]
    for s in srcs:
        if s not in ggufs and s not in heads and s.get("role") != "release":
            bad(f"{s.get('path')}: a source of the pack with the role {s.get('role')!r}")
    for p in ck.shards:
        s = have.pop(p.name, None)
        if s is None:
            bad(f"{p.name}: not a source of the pack")
        elif s["size"] != p.stat().st_size or s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
            bad(f"{p.name}: differs from the source the pack records")
    for name in have:
        bad(f"{name}: a source of the pack that was not given")
    s = ggufs[0] if len(ggufs) == 1 and ggufs[0]["path"] == gg.path.name else None
    if s is None:
        bad(f"{gg.path.name}: not (the only) GGUF source of the pack")
    else:
        if s["size"] != gg.size or s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(gg.path):
            bad(f"{gg.path.name}: differs from the GGUF the pack records")
        elif full_hash:
            print(f"  hashing {gg.path.name} ...", flush=True)
            if G.sha256_file(gg.path) != s.get("sha256"):
                bad(f"{gg.path.name}: SHA-256 differs from the one the pack records")
    if (head == "q8_0") != bool(heads) or len(heads) > 1:
        bad("the pack records a head source (BF16) if and only if its head is rounded from BF16")
    elif heads:
        hp = bck.t[G.HEAD_BF16][0]
        hs = heads[0]
        if hs["path"] != hp.name or hs["size"] != hp.stat().st_size or \
                hs["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(hp) or hs.get("tensor") != G.HEAD_BF16:
            bad(f"{hp.name}: differs from the BF16 head source the pack records")
        elif full_hash:
            print(f"  hashing {hp.name} ...", flush=True)
            if G.sha256_file(hp) != hs.get("sha256"):
                bad(f"{hp.name}: SHA-256 differs from the one the pack records")
    if meta["checkpoint"]["config_sha256"] != hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest():
        bad("config.json: differs from the one the pack was built from")

    dck = None
    if ("drafter" in meta) != bool(drafter):
        bad("the pack carries a drafter: give --drafter DIR" if drafter is None else "the pack carries no drafter")
    elif drafter:
        dck = M.Checkpoint(drafter, single=True)
        rec = meta["drafter"]
        if rec["config_sha256"] != hashlib.sha256((dck.dir / "config.json").read_bytes()).hexdigest():
            bad("drafter config.json: differs from the one the pack was built from")
        dh = {s["path"]: s for s in rec.get("sources", [])}
        for p in dck.shards:
            s = dh.pop(p.name, None)
            if s is None or s["size"] != p.stat().st_size or \
                    s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
                bad(f"drafter {p.name}: differs from the source the pack records")
        for name in dh:
            bad(f"drafter {name}: a source of the pack the drafter release lacks")

    g = M.Geometry(ck)
    rebalance = None
    rrec = w.get("rebalance")
    if rrec is not None:
        if bck is None or not imatrix:
            raise S.ConvertError(f"{pack}: a rebalanced pack (meta.weights.rebalance): give --bf16-dir DIR and --imatrix FILE (the repeat needs them)")
        if rrec["imatrix"]["sha256"] != G_sha(imatrix) or rrec["imatrix"]["size"] != pathlib.Path(imatrix).stat().st_size:
            bad(f"{imatrix}: differs from the importance matrix the pack records")
        rebalance = G.Rebalance(rrec["tensors"], imatrix, None, ggml_lib, rrec.get("quantizer", {}).get("origin"))
        if rebalance.q.sha256() != rrec["quantizer"]["sha256"]:
            bad(f"{rebalance.q.path}: not the quantizer library the pack records")
        rb = rrec["bf16_release"]
        if rb["config_sha256"] != hashlib.sha256((bck.dir / "config.json").read_bytes()).hexdigest() or \
                {s_["path"]: (s_["size"], s_["fingerprint_sha256_first_last_64mib_and_size"]) for s_ in rb["shards"]} != \
                {p_.name: (p_.stat().st_size, convert_job.fingerprint(p_)) for p_ in bck.shards}:
            bad("--bf16-dir: not the BF16 release the pack's rebalance was rounded from")
    plan = G.Plan(gg, ck, g, dck, head, bck, rebalance)
    if [it[0] for it in plan.items] != list(meta["tensors"]):
        bad("the tensor table's names or order differ from the plan of the release and the GGUF")
    types = Counter(t["type"] for t in meta["tensors"].values() if t["type"] in G.BLOCKS)
    if w.get("format") != G.weights_format(types) or w.get("source") != gg.path.name:
        bad("meta.weights does not name this GGUF (format / source)")
    if w.get("attn_layout", "stacked") != plan.layout:          # the Q8_0 converter's packs have no attn_layout: stacked
        bad(f"meta.weights.attn_layout {w.get('attn_layout')!r}, the plan of this GGUF is {plan.layout!r}")
    if "types" in w and w["types"] != dict(sorted(types.items())):
        bad("meta.weights.types differs from the tensor table")
    if "requantized" in w and w["requantized"] != [n for n, t in meta["tensors"].items() if "q5k_to_q8_0" in t.get("how", "")]:
        bad("meta.weights.requantized differs from the tensor table")
    if w.get("norms_vs_release", {}).get("values_compared") != plan.norm_stats[0] or \
            w.get("norms_vs_release", {}).get("values_differing") != plan.norm_stats[1]:
        bad("meta.weights.norms_vs_release differs from the comparison repeated now")
    kv = G.pack_kv(gg, ck, g, meta["name"], plan.dg)
    gpath, goff, _ = m.at("gguf")
    gmap = np.memmap(gpath, dtype=np.uint8, mode="r")
    with tempfile.TemporaryDirectory() as tmp:
        tokenizer.extract_metadata(kv, pathlib.Path(tmp))   # as the converter does: it adds the tokenizer's keys to kv
        if kv != meta["gguf_kv"]:
            bad("meta.gguf_kv differs from the one the release and the GGUF give")
        for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
            if m.read(f"tokenizer/{p.name}") != p.read_bytes():
                bad(f"tokenizer/{p.name}: differs from the release's")
    for it in plan.items:
        name, type_name, ne = it[0], it[1], it[2]
        t = meta["tensors"].get(name)
        nbytes = G.Plan.type_bytes(type_name, ne)
        if t is None or t["type"] != type_name or t["shape"] != list(ne) or t["bytes"] != nbytes or t.get("how") != it[4] \
                or t.get("type_id") != G.TYPE_ID[type_name]:
            bad(f"{name}: type, type_id, shape, size or how differs from the plan")
            continue
        if t["offset"] % TENSOR_ALIGN:
            bad(f"{name}: not aligned")
        got = plan.tensor_bytes(it)
        at = goff + t["offset"]
        for blob in (got.chunks if isinstance(got, Stream) else [got]):
            if not np.array_equal(np.frombuffer(blob, np.uint8), gmap[at:at + len(blob)]):
                bad(f"{name}: bytes differ from the conversion repeated from the sources")
                break
            at += len(blob)
        else:
            if at - goff - t["offset"] != nbytes:
                bad(f"{name}: {at - goff - t['offset']} bytes repeated, the table has {nbytes}")
    print(f"  gguf: {len(plan.items)} tensors repeated from the sources", flush=True)

    st = gguf_bits(meta, gmap, goff, gg, g, bad)
    print(f"  bits: {sum(st['copied'].values())} matrices block-copied from the GGUF ({', '.join(f'{n} {t}' for t, n in sorted(st['copied'].items()))}; "
          f"q/k rows put back), {st['requant']} Q5_K matrices rounded to Q8_0 (rel-RMS vs their Q5_K values, worst "
          f"{st['requant_worst']:.4f}, bound {REQUANT_REL_RMS}), {st['bf16_head']} head rounded from BF16, {st['rebalanced']} matrices rounded to Q6_K from BF16 (the rebalance), {st['norms']} norms/constants "
          "compared bit for bit (FAIL lines above name any that differ)", flush=True)
    gguf_metadata(meta, gg, bad)
    n_rel = release_bits(meta, gmap, goff, ck, dck, bad)
    print(f"  bits: {n_rel} release tensors (vision, drafter) compared byte for byte with the pack's", flush=True)
    if bck is not None:
        bf16_check(meta, gmap, goff, gg, bck, bad)
    print(f"{'OK' if not problems else 'FAILED: %d problems' % len(problems)} ({time.time() - t0:.0f} s)")
    return not problems


def gguf_bits(meta: dict, gmap, goff: int, gg: G.Gguf, g: M.Geometry, bad) -> dict:
    """Every GGUF tensor against the pack's bytes, rebuilt from the pack alone; the pack holds nothing else of the text."""
    inv, covered = undo_order(), set()
    st = {"copied": Counter(), "requant": 0, "requant_worst": 0.0, "bf16_head": 0, "norms": 0, "rebalanced": 0}

    def raw(name):
        t = meta["tensors"][name]
        return gmap[goff + t["offset"]:goff + t["offset"] + t["bytes"]], t

    for name, t in meta["tensors"].items():
        if name.startswith(("v.", "dflash.")):
            continue                                  # the release's, below
        ty, how = t["type"], t.get("how", "")
        if ty in G.BLOCKS:
            K, R = t["shape"]
            rb = G.row_bytes(K, ty)
            if t["bytes"] != R * rb or t.get("type_id") != M.TYPE_ID[ty]:
                bad(f"{name}: a {ty} table entry of {t['bytes']} bytes / type_id {t.get('type_id')}, [{K}, {R}]")
                continue
            if ty == "Q5_K":
                bad(f"{name}: a Q5_K matrix in the pack (the pack holds Q8_0 and Q6_K)")
                continue
            pk, at, same = raw(name)[0].reshape(R, rb), 0, True
            if how == "bf16_to_q8_0":                 # the head from Meta's BF16 release: the repeat and bf16_check cover it
                if name != "output.weight" or ty != "Q8_0" or "output.weight" not in gg.t:
                    bad(f"{name}: how {how} only for a Q8_0 output.weight (the GGUF's head is left out)")
                covered.add("output.weight")
                st["bf16_head"] += 1
                continue
            if how == G.REBALANCE_HOW:
                gname = name
                if ty != "Q6_K" or gname not in gg.t or gg.t[gname][0].type_name not in G.REBALANCE_FROM or gname not in meta["weights"].get("rebalance", {}).get("tensors", {}):
                    bad(f"{name}: how {how} only for a Q6_K matrix the pack's rebalance names, whose GGUF tensor is Q8_0 or Q5_K")
                if G.ne_of(gg.t[gname][0]) != [K, R]:
                    bad(f"{name}: [{K}, {R}] is not the GGUF's {G.ne_of(gg.t[gname][0])}")
                covered.add(gname)
                st["rebalanced"] += 1
                continue
            requant = "q5k_to_q8_0" in how
            if not (how.startswith("gguf_block_copy") or requant):
                bad(f"{name}: a text matrix with how {how!r} this verifier does not know")
                continue
            num = den = 0.0
            for gname, reorder in sources(name):
                if gname not in gg.t:
                    bad(f"{name}: the GGUF has no tensor {gname}")
                    same = False
                    break
                gt = gg.t[gname][0].type_name
                ne = G.ne_of(gg.t[gname][0])
                part_rq = gt != ty                         # this part was rounded (Q5_K -> Q8_0); the others are copied
                if (part_rq and not (requant and gt == "Q5_K" and ty == "Q8_0")) or (not requant and part_rq):
                    bad(f"{name}: how {how} for a {gt} GGUF tensor and a {ty} pack matrix")
                    same = False
                    break
                if ne[0] != K or at + ne[1] > R:
                    bad(f"{name}: {gname} {ne} does not fit [{K}, {R}] at row {at}")
                    same = False
                    break
                grb = G.row_bytes(K, gt)
                src, step = gg.rows(gname, 0, ne[1], grb), max(G.HEAD, (64 << 20) // rb // G.HEAD * G.HEAD)
                for r0 in range(0, ne[1], step):
                    n = min(step, ne[1] - r0)
                    blk = pk[at + r0:at + r0 + n]
                    if reorder:
                        blk = blk.reshape(n // G.HEAD, G.HEAD, rb)[:, inv, :].reshape(n, rb)
                    if part_rq:
                        a, b = G.dequant(blk, ty), G.dequant(src[r0:r0 + n], gt)
                        num += float(((a.astype(np.float64) - b) ** 2).sum())
                        den += float((b.astype(np.float64) ** 2).sum())
                    elif not np.array_equal(blk, src[r0:r0 + n]):
                        bad(f"{name}: rows {r0}.. of {gname} differ from the GGUF's (taken back out of the pack)")
                        same = False
                        break
                covered.add(gname)
                at += ne[1]
                if not same:
                    break
            if same and at != R:
                bad(f"{name}: {R} rows, the GGUF's tensors give {at}")
            if same and requant:
                rel = (num / den) ** 0.5 if den else float("inf")
                st["requant"] += 1
                st["requant_worst"] = max(st["requant_worst"], rel)
                if rel > REQUANT_REL_RMS:
                    bad(f"{name}: rounded to Q8_0, its values are {rel:.4f} of the Q5_K matrix's RMS away, above {REQUANT_REL_RMS}")
            elif same:
                st["copied"][ty] += 1
        elif ty == "BF16" and how in ("gguf_norm_w", "gguf_norm_as_stored"):
            if name not in gg.t:
                bad(f"{name}: the GGUF has no such norm")
                continue
            wv = G.bf16_values(raw(name)[0].tobytes())
            gv = gg.f32(name)
            centered = how == "gguf_norm_w"
            if wv.size != gv.size or not np.array_equal((np.float32(1.0) + wv if centered else wv).view(np.uint32), gv.view(np.uint32)):
                bad(f"{name}: the pack's BF16 w does not give the GGUF's norm ({'1 + w' if centered else 'w'}) bit for bit")
            if centered != (name != "output_norm.weight"):
                bad(f"{name}: wrong norm kind {how}")
            covered.add(name)
            st["norms"] += 1
        else:
            bad(f"{name}: a text tensor of type {ty} / how {how!r} this verifier does not know")
    # the constants the pack does not keep
    for l in range(g.n_layers):
        for nm, want in ((f"blk.{l}.attn_q_norm.weight", np.float32(g.q_scale)), (f"blk.{l}.attn_k_norm.weight", np.float32(1.0))):
            if nm not in gg.t or not np.array_equal(gg.f32(nm), np.full(g.hd, want, np.float32)):
                bad(f"{nm}: not {g.hd} copies of {float(want)} (q_scale / 1.0 of the metadata)")
            covered.add(nm)
            st["norms"] += 1
    left = sorted(set(gg.t) - covered)
    if left:
        bad("GGUF tensors the pack does not hold: " + ", ".join(left[:8]))
    return st


def gguf_metadata(meta: dict, gg: G.Gguf, bad) -> None:
    """The `muse-glimmer.*` keys of the GGUF against the pack's `museglimmer.*`."""
    kv = meta["gguf_kv"]
    if kv.get("general.architecture") != M.ARCH or gg.kv.get("general.architecture") != G.GGUF_ARCH:
        bad("general.architecture: the pack must be museglimmer and the GGUF muse-glimmer")
    for src, dst, _ in G.HPARAMS:
        want = gg.kv.get(f"{G.GGUF_ARCH}.{src}")
        have = kv.get(f"{M.ARCH}.{dst}")
        if src == "attention.sliding_window_pattern":
            want = [bool(x) for x in want]
        if have != want:
            bad(f"{M.ARCH}.{dst}: the pack has {have!r}, the GGUF's {G.GGUF_ARCH}.{src} is {want!r}")
    if len(kv.get("tokenizer.ggml.tokens", [])) != len(gg.kv.get("tokenizer.ggml.tokens", [])):
        bad("tokenizer.ggml.tokens: the pack and the GGUF differ in size")
    if kv.get("tokenizer.ggml.merges") != gg.kv.get("tokenizer.ggml.merges"):
        bad("tokenizer.ggml.merges: the pack and the GGUF differ")
    if kv.get("general.file_type") != G.file_type(gg):
        bad(f"general.file_type: {kv.get('general.file_type')}, the GGUF's is {G.file_type(gg)}")


def release_bits(meta: dict, gmap, goff: int, ck, dck, bad) -> int:
    """The vision tower's and the drafter's tensors against Meta's releases, as verify_museglimmer.release_bits does."""
    covered = set()

    def tensor(name):
        t = meta["tensors"][name]
        return gmap[goff + t["offset"]:goff + t["offset"] + t["bytes"]], t

    def same(src, got: np.ndarray):
        covered.add(src)
        want = np.frombuffer(ck.raw(src), np.uint8)
        if want.size != got.size or not np.array_equal(want, got.reshape(-1)):
            bad(f"{src}: the pack's bytes differ from the release's")

    V.release_bits(meta, tensor, ck, same, bad, VM.untile)
    for k in sorted(V.release_names(ck) - covered)[:8]:
        bad(f"{k}: a release vision tower tensor the pack lacks")
    n = len(covered)
    if dck is not None:
        n += len(D.release_bits(meta, tensor, dck, bad, VM.untile))
    elif any(k.startswith("dflash.") for k in meta["tensors"]):
        bad("dflash.* tensors without a drafter release to compare them with")
    return n


def bf16_check(meta: dict, gmap, goff: int, gg: G.Gguf, bck: M.Checkpoint, bad) -> dict:
    """Sampled rows of every matrix against Meta's BF16 release, per type; the control; and the norms. Returns
    {"rels": label -> relative RMS of every matrix of that label (the pack's rows dequantized vs the BF16 rows),
    "control": the relative RMS of every control sample, "norms_bad": norms whose fp32(1 + w) is not the GGUF's}."""
    rng = np.random.default_rng(20261221)
    inv = undo_order()
    rels: dict[str, list[tuple[float, str]]] = {}
    ctrl, norm_bad, n_mat = [], 0, 0

    for name, t in meta["tensors"].items():
        if t["type"] not in G.BLOCKS:
            continue
        K, R = t["shape"]
        ty = t["type"]
        rb = G.row_bytes(K, ty)
        label, bound = label_of(name, t)
        pk = gmap[goff + t["offset"]:goff + t["offset"] + t["bytes"]].reshape(R, rb)
        at = 0
        num = den = 0.0
        for base, (gname, reorder) in zip(hf_bases(name), sources(name)):
            hn = base + ".weight"
            bck.need(hn, "BF16")
            rows = bck.t[hn][3][0]
            pick = np.sort(rng.choice(rows, size=min(SAMPLE_ROWS_VOCAB if R > 100000 else SAMPLE_ROWS, rows), replace=False))
            ref = np.stack([G.bf16_values(bck.raw_rows(hn, int(r), 1, K * 2)[0].tobytes()) for r in pick])
            got = G.dequant(np.stack([np.asarray(pk[at + int(r)]) for r in pick]), ty)
            num += float(((got.astype(np.float64) - ref) ** 2).sum())
            den += float((ref.astype(np.float64) ** 2).sum())
            if reorder:       # the GGUF's rows as they lie (not put back in order) must not be the BF16 rows
                moved = [int(r) for r in pick if inv[int(r) % G.HEAD] != int(r) % G.HEAD]
                if moved:
                    gt = gg.t[gname][0].type_name
                    src = gg.rows(gname, 0, rows, G.row_bytes(K, gt))
                    cg = G.dequant(np.stack([np.asarray(src[r]) for r in moved]), gt)
                    cr = np.stack([G.bf16_values(bck.raw_rows(hn, r, 1, K * 2)[0].tobytes()) for r in moved])
                    c = float(np.linalg.norm(cg - cr) / np.linalg.norm(cr))
                    ctrl.append(c)
                    if c < CONTROL_REL_RMS:
                        bad(f"{name}: the GGUF's rows in their own order are {c:.3f} from the BF16's: the control did not fail")
            at += rows
        rel = (num / den) ** 0.5
        rels.setdefault(label, []).append((rel, name))
        if rel > bound:
            bad(f"{name} ({label}): sampled rows are {rel:.4f} of the BF16 rows' RMS away, above {bound}")
        n_mat += 1
    # norms: fp32(1 + w) of the BF16 release is the GGUF's, bit for bit
    n_vals = n_diff_w = 0
    for l in range(-1, len(meta["gguf_kv"][f"{M.ARCH}.attention.sliding_window_pattern"])):
        pairs = [("output_norm.weight", M.TEXT + "norm.weight", False)] if l < 0 else \
            [(f"blk.{l}.{a}", f"{M.TEXT}layers.{l}.{b}", True) for a, b in G.NORMS.items()]
        for gn, hn, centered in pairs:
            wb = G.bf16_values(bck.raw(hn))
            gv = gg.f32(gn)
            n_vals += gv.size
            if not np.array_equal((np.float32(1.0) + wb if centered else wb).view(np.uint32), gv.view(np.uint32)):
                norm_bad += 1
                bad(f"{gn}: fp32(1 + w) of the BF16 release is not the GGUF's norm")
            pw = G.bf16_values(gmap[goff + meta["tensors"][gn]["offset"]:goff + meta["tensors"][gn]["offset"] + gv.size * 2].tobytes())
            n_diff_w += int((pw.view(np.uint32) != wb.view(np.uint32)).sum())
    print(f"  bf16: {n_mat} matrices, {SAMPLE_ROWS} sampled rows per part ({SAMPLE_ROWS_VOCAB} for embedding/head); relative RMS of the pack's dequantized rows vs BF16, per type:", flush=True)
    for label in sorted(rels):
        v = [r for r, _ in rels[label]]
        bound = REL_RMS["Q5_K"] if label.startswith("Q5_K") else REL_RMS["Q6_K"] if label.endswith("Q6_K") else Q8_REL_RMS
        print(f"    {label:<24} n={len(v):>3}  min {min(v):.4f}  mean {sum(v) / len(v):.4f}  max {max(v):.4f}  (bound {bound})", flush=True)
    print(f"  bf16: control (q/k rows not put back in order): {len(ctrl)} samples, rel-RMS min {min(ctrl) if ctrl else float('nan'):.3f} "
          f"(must fail: >= {CONTROL_REL_RMS}); norms: {n_vals} values, {norm_bad} norms with fp32(1+w) != GGUF, pack w differs from "
          f"BF16 w in {n_diff_w} values (equal after 1 + w)", flush=True)
    return {"rels": {k: [r for r, _ in v] for k, v in rels.items()}, "control": ctrl, "norms_bad": norm_bad}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--checkpoint", required=True, help="Meta's NVFP4 release directory the pack was built from")
    ap.add_argument("--gguf", required=True, help="the GGUF the pack was built from")
    ap.add_argument("--drafter", help="the drafter release directory the pack's dflash.* tensors were built from")
    ap.add_argument("--imatrix", help="the importance matrix of a rebalanced pack (meta.weights.rebalance)")
    ap.add_argument("--ggml-lib", help="libggml-base.so of a rebalanced pack's quantizer")
    ap.add_argument("--bf16-dir", help="Meta's BF16 release: also compare sampled dequantized rows and the norms with it (required for a head rounded from BF16)")
    ap.add_argument("--no-hash", action="store_true", help="skip the GGUF's full SHA-256 (the fingerprint is still checked)")
    a = ap.parse_args()
    try:
        sys.exit(0 if verify(a.pack, a.checkpoint, a.gguf, a.drafter, a.bf16_dir, not a.no_hash, a.imatrix, a.ggml_lib) else 1)
    except S.ConvertError as e:
        print("error:", e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
