"""tools/gen_flint_quant_vectors.py - builds engine/src/flint/tests/vectors/ for Flint's decoder tests.

    python tools/gen_flint_quant_vectors.py            (writes the vectors)
    python tools/gen_flint_quant_vectors.py --check    (exit 1 when any vector differs)

Most formats use the cleanroom block vectors already in engine/tests/data/clean_p2/ (format-vectors
and hy4-vectors), copied verbatim with their expected float32 values. Q2_K, IQ1_S and IQ1_M have no
cleanroom vector there; their blocks are generated here with a fixed seed from the same cleanroom
format data (tools/format_tables/) and the scalar definitions of the format, with finite fp16 scale
fields. F16 and F32 blocks are generated directly from fixed float values.

The test engine/src/flint/tests/flint_unit_tests.cpp reads every vector and compares Flint's shared
scalar decoder (flint_quant_decode.hpp) against expected.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import gen_strata_quant_tables as GQT  # noqa: E402

ENGINE = ROOT.parent / "engine"
OUT = ENGINE / "src" / "flint" / "tests" / "vectors"
CP2 = ENGINE / "tests" / "data" / "clean_p2"

#: (stem, gguf type id, block elements, block bytes, cleanroom source file or None)
VECTORS = (
    ("f32", 0, 1, 4, None),
    ("f16", 1, 1, 2, None),
    ("q4_0", 2, 32, 18, CP2 / "format-vectors" / "q4_0.bin"),
    ("q4_1", 3, 32, 20, CP2 / "format-vectors" / "q4_1.bin"),
    ("q5_0", 6, 32, 22, CP2 / "format-vectors" / "q5_0.bin"),
    ("q5_1", 7, 32, 24, CP2 / "format-vectors" / "q5_1.bin"),
    ("q8_0", 8, 32, 34, CP2 / "hy4-vectors" / "q8_0_ffn.bin"),
    ("q2_k", 10, 256, 84, None),
    ("q3_k", 11, 256, 110, CP2 / "hy4-vectors" / "q3k_gate.bin"),
    ("q4_k", 12, 256, 144, CP2 / "hy4-vectors" / "q4k_gate.bin"),
    ("q5_k", 13, 256, 176, CP2 / "format-vectors" / "q5_k.bin"),
    ("q6_k", 14, 256, 210, CP2 / "hy4-vectors" / "q6k_down.bin"),
    ("q8_k", 15, 256, 292, None),
    ("iq2_xxs", 16, 256, 66, CP2 / "hy4-vectors" / "iq2xxs_gate.bin"),
    ("iq2_xs", 17, 256, 74, CP2 / "format-vectors" / "iq2_xs.bin"),
    ("iq3_xxs", 18, 256, 98, CP2 / "format-vectors" / "iq3_xxs.bin"),
    ("iq1_s", 19, 256, 50, None),
    ("iq4_nl", 20, 32, 18, CP2 / "format-vectors" / "iq4_nl.bin"),
    ("iq3_s", 21, 256, 110, CP2 / "format-vectors" / "iq3_s.bin"),
    ("iq2_s", 22, 256, 82, CP2 / "format-vectors" / "iq2_s.bin"),
    ("iq4_xs", 23, 256, 136, CP2 / "format-vectors" / "iq4_xs.bin"),
    ("iq1_m", 29, 256, 56, None),
    ("bf16", 30, 1, 2, CP2 / "hy4-vectors" / "bf16_out.bin"),
)


def _f16(b: np.ndarray, off: int) -> np.ndarray:
    return np.ascontiguousarray(b[:, off:off + 2]).view("<f2").astype(np.float32)


def _u16(b: np.ndarray, off: int, n: int) -> np.ndarray:
    return np.ascontiguousarray(b[:, off:off + 2 * n]).view("<u2")


def _u32(b: np.ndarray, off: int, n: int) -> np.ndarray:
    return np.ascontiguousarray(b[:, off:off + 4 * n]).view("<u4")


def _iq1s_grid() -> np.ndarray:
    return np.asarray(GQT.load("iq1s_grid"), dtype=np.int8).astype(np.float32)


def make_q2_k(b: np.ndarray) -> np.ndarray:
    n = b.shape[0]
    d, dmin = _f16(b, 80).reshape(n, 1), _f16(b, 82).reshape(n, 1)
    scales, qs = b[:, :16], b[:, 16:80]
    dl = d * (scales & 0xF).astype(np.float32)
    ml = dmin * (scales >> 4).astype(np.float32)
    q = ((qs.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], np.uint8).reshape(1, 1, 4, 1)) & 3).reshape(n, 16, 16)
    return (dl.reshape(n, 16, 1) * q.astype(np.float32) - ml.reshape(n, 16, 1)).reshape(n, 256)


def make_iq1_s(b: np.ndarray) -> np.ndarray:
    n = b.shape[0]
    d = _f16(b, 0).reshape(n, 1)
    qs, qh = b[:, 2:34], _u16(b, 34, 8)
    dl = d * (2 * ((qh >> 12) & 7) + 1).astype(np.float32)
    delta = np.where((qh & 0x8000) == 0, np.float32(0.125), np.float32(-0.125))
    hi = ((qh.reshape(n, 8, 1) >> np.array([0, 3, 6, 9], np.uint16).reshape(1, 1, 4)) & 7).reshape(n, 32) << np.uint16(8)
    gi = (qs.astype(np.uint16) | hi).astype(np.intp)
    return (dl.reshape(n, 8, 1, 1) * (_iq1s_grid()[gi].reshape(n, 8, 4, 8) + delta.reshape(n, 8, 1, 1))).reshape(n, 256)


def make_iq1_m(b: np.ndarray) -> np.ndarray:
    n = b.shape[0]
    qs, qh, sc = b[:, :32], b[:, 32:48], _u16(b, 48, 4)
    dbits = np.zeros(n, dtype=np.uint16)
    shifts = np.array([12, 8, 4, 0], dtype=np.uint16)
    for i in range(4):
        dbits |= ((sc[:, i] & np.uint16(0xF000)) >> shifts[i])
    d = dbits.view("<f2").astype(np.float32).reshape(n, 1)
    s = ((sc.reshape(n, 4, 1) >> np.array([0, 3, 6, 9], np.uint16).reshape(1, 1, 4)) & 7).reshape(n, 16)
    dl = (d * (2 * s.astype(np.float32) + 1)).reshape(n, 8, 2, 1, 1)
    nib = (qh.reshape(n, 16, 1) >> np.array([0, 4], np.uint8).reshape(1, 1, 2)).reshape(n, 32)
    gi = (qs.astype(np.uint16) | ((nib & 7).astype(np.uint16) << np.uint16(8))).astype(np.intp)
    delta = np.where((nib & 8) == 0, np.float32(0.125), np.float32(-0.125)).reshape(n, 8, 2, 2, 1)
    return (dl * (_iq1s_grid()[gi].reshape(n, 8, 2, 2, 8) + delta)).reshape(n, 256)


def generated(stem: str, bs: int, els: int) -> tuple[bytes, np.ndarray]:
    rng = np.random.default_rng(20261224 + sum(ord(c) for c in stem))
    raw = rng.integers(0, 256, size=(4, bs), dtype=np.uint8)
    if stem == "f32":
        vals = np.round(rng.uniform(-2.0, 2.0, size=(4, els)).astype(np.float32), 3)
        return vals.astype("<f4").tobytes(), vals.ravel()
    if stem == "f16":
        vals = np.round(rng.uniform(-2.0, 2.0, size=(4, els)).astype(np.float16), 3)
        raw = np.ascontiguousarray(vals).view(np.uint8).reshape(4, bs)
        return raw.tobytes(), vals.astype(np.float32).ravel()
    # Fixed finite fp16 scale fields so every generated value stays in a readable range.
    if stem == "q2_k":
        raw[:, 80:82] = np.array([0x00, 0x38], np.uint8)  # d = 0.5
        raw[:, 82:84] = np.array([0x00, 0x3C], np.uint8)  # dmin = 1.0
        expected = make_q2_k(raw)
    elif stem == "iq1_s":
        raw[:, 0:2] = np.array([0x00, 0x38], np.uint8)
        expected = make_iq1_s(raw)
    elif stem == "iq1_m":
        # The fp16 d is spread over the top nibble of the four u16 words at bytes 48..55.
        raw[:, 48:56] = 0
        raw[:, 48:50] = np.array([0x00, 0x38], np.uint8)
        expected = make_iq1_m(raw)
    elif stem == "q8_k":
        # fp32 d, 256 int8 values, 16 uint16 block sums (sums of 16 consecutive qs).
        qs = raw[:, 4:260].view(np.int8)
        raw[:, 0:4] = np.array([0x00, 0x00, 0x00, 0x3f], dtype=np.uint8)
        bsums = qs.reshape(4, 16, 16).sum(axis=2).astype("<u2")
        raw[:, 260:292] = bsums.view(np.uint8).reshape(4, 32)
        expected = np.float32(0.5) * qs.astype(np.float32)
    else:
        raise ValueError(stem)
    return raw.tobytes(), expected.ravel()


def render() -> dict[str, bytes]:
    if GQT.check_properties():
        raise ValueError("cleanroom format table properties failed")
    files: dict[str, bytes] = {}
    lines = [
        "# Flint decoder test vectors (engine/src/flint/tests/vectors/).",
        "# Generated by terminal/tools/gen_flint_quant_vectors.py --check.",
        "# Cleanroom: copied from engine/tests/data/clean_p2/, or generated from tools/format_tables/.",
        "",
    ]
    for stem, tid, els, bs, src in VECTORS:
        if src is not None:
            raw = src.read_bytes()
            expected = src.with_suffix(".expected.txt").read_text(encoding="utf-8")
            note = "copied from " + str(src.relative_to(ENGINE))
        else:
            block, vals = generated(stem, bs, els)
            raw = block
            expected = "".join("%.9g\n" % float(v) for v in vals)
            note = "generated from tools/format_tables (seed 20261224)"
        assert len(raw) % bs == 0 and len(raw) > 0, (stem, len(raw))
        blocks = len(raw) // bs
        assert len(expected.split()) == blocks * els, stem
        files[stem + ".bin"] = raw
        files[stem + ".expected.txt"] = expected.encode("utf-8")
        lines.append("%-10s type=%-2d blocks=%d bs=%d els=%d sha256=%s  %s" %
                     (stem, tid, blocks, bs, els, hashlib.sha256(raw).hexdigest(), note))
    files["INDEX.txt"] = ("\n".join(lines) + "\n").encode("utf-8")
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    want = render()
    if a.check:
        bad = [name for name, data in want.items() if not (OUT / name).exists() or (OUT / name).read_bytes() != data]
        extra = [p.name for p in OUT.glob("*") if p.name not in want] if OUT.exists() else []
        if bad or extra:
            print("flint test vectors out of date: missing/different %s, extra %s" % (bad, extra))
            return 1
        print("flint quant vectors: ok (%d files)" % len(want))
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in want.items():
        (OUT / name).write_bytes(data)
    print("wrote %d files in %s" % (len(want), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
