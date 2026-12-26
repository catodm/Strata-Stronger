"""Flint (v1.1) pre-tokenizer: the GGUF `tokenizer.ggml.pre = "flint"` rule against the real tokenizer.json
of RecursiveSI/flint-v1.1 and the Hugging Face `tokenizers` library (ids must be identical).

The HF tokenizer.json is not shipped in this repo; set FLINT_TOKENIZER_JSON to a local copy to run the
oracle comparison.  The rule and piece-splitting tests run on every machine.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import regex  # noqa: E402
import strata_tokenizer as ST  # noqa: E402

REAL = Path(os.environ.get("FLINT_TOKENIZER_JSON") or "")
needs_real = pytest.mark.skipif(not REAL.is_file(), reason="set FLINT_TOKENIZER_JSON to RecursiveSI/flint-v1.1/tokenizer.json")


def test_pre_tokenizer_kind_and_pieces():
    assert ST.pre_tokenizer_kind("flint") == "flint"
    seq = [regex.compile(x) for x in ST.FLINT_PATTERNS]
    assert ST._sequence_findall(seq, "1234567890") == ["123", "456", "789", "0"]
    assert ST._sequence_findall(seq, "Hello, 世界!") == ["Hello", ",", " ", "世界", "!"]
    assert ST._sequence_findall(seq, "don't") == ["don't"]


def test_seq_patterns_match_tokenizer_json():
    """FLINT_PATTERNS is transcribed from tokenizer.json's Sequence of three Split rules."""
    import json
    p = REAL if REAL.is_file() else None
    if p is None:
        pytest.skip("set FLINT_TOKENIZER_JSON")
    pre = json.loads(p.read_text(encoding="utf-8"))["pre_tokenizer"]
    assert pre["type"] == "Sequence"
    splits = [x["pattern"]["Regex"] for x in pre["pretokenizers"] if x["type"] == "Split"]
    assert splits == list(ST.FLINT_PATTERNS)


@needs_real
def test_ids_match_hf_tokenizers():
    from tokenizers import Tokenizer as HFTok
    hf = HFTok.from_file(str(REAL))
    # Build a small vocabulary from the real one's base + merges so encode() exercises exactly the same BPE.
    base = {ST.BYTE_TO_UNICODE[b]: i for i, b in enumerate(range(256))}
    vocab = dict(hf.get_vocab())
    merges = [mg if isinstance(mg, str) else " ".join(mg)
              for mg in json.loads(hf.to_str())["model"]["merges"]]
    tokens = [None] * (max(vocab.values()) + 1)
    for tok, i in vocab.items():
        tokens[i] = tok
    token_types = [0] * len(tokens)
    for i, a in hf.get_added_tokens_decoder().items():
        token_types[i] = 3 if a.special else 4
    tk = ST.Tokenizer(tokens, merges, token_types, "flint", {"eos": 150001})
    corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "def f(x):\n\treturn x  # comment\n",
              "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
              "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
              "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
              "x" * 500, "café naïve résumé", "3.14159 1e10", "don't", "one-two-three",
              "<|begin_of_text|>hi<|end_of_text|>"]
    for s in corpus:
        assert tk.encode(s, parse_special=True) == hf.encode(s, add_special_tokens=False).ids, repr(s[:60])
        if "<|" not in s:
            assert tk.decode(tk.encode(s)) == s, repr(s[:60])
