"""Unit tests for Recursive Flint / Flint v1.1's serve kind and output parser."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import flint_dialect, flint_kind  # noqa: E402
from serve.frontend import FlintOutputParser  # noqa: E402
from strata_control import flint_family as fam  # noqa: E402


def test_flint_kind_detection():
    cfg = {"arch": "flint", "exe": "component:strata-flint", "args": ["--model", "/tmp/flint-v1.1-UD-Q4_K_XL.gguf"]}
    assert flint_kind.is_flint(cfg)
    assert flint_kind.is_flint_exe("strata-flint")
    assert flint_kind.is_flint_exe("C:\\Models\\strata-flint.exe")
    assert not flint_kind.is_flint_exe("strata")
    assert flint_kind.is_flint_model_path("/x/flint-v1.1-UD-IQ1_M.gguf")
    assert flint_kind.is_flint_model_path("D:\\Strata-Stronger\\Flint-v1.1-APEX-Compact.gguf")
    assert not flint_kind.is_flint_model_path("/x/Qwen3.8-Flash-Next-Q4_K_M.gguf")
    assert flint_kind.model_path(cfg) == Path("/tmp/flint-v1.1-UD-Q4_K_XL.gguf")
    assert flint_kind.engine_args(cfg) == cfg["args"]
    assert flint_kind.end_ids(SimpleNamespace(encode=lambda text, parse_special=False: [fam.EOS_ID])) == {fam.EOS_ID}


def test_flint_refuses_logprobs_and_bias():
    class Engine:
        flint_engine = True
    from serve.server_parts.core import top_logprobs
    assert top_logprobs({"logprobs": True}) is not None
    for req in ({"logprobs": 1}, {"logit_bias": {"1": 1}}):
        try:
            flint_kind.refuse(Engine(), req)
        except ValueError as e:
            assert "Flint" in str(e)
        else:
            raise AssertionError("expected refusal for " + repr(req))


def test_flint_dialect_translates_tool_call():
    text = "<think>thinking</think><tool_call>bash<arg_key>cmd</arg_key><arg_value>ls -la</arg_value></tool_call>done"
    out = flint_dialect.translate(text)
    assert "<think>thinking</think>" in out
    assert "<tool_call>\n<function=bash>\n" in out
    assert "<parameter=cmd>\nls -la\n</parameter>" in out
    assert "</function>\n</tool_call>" in out
    assert out.endswith("done")


def test_flint_output_parser_reasoning_and_tool_call():
    tools = [{"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]
    p = FlintOutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
    evs = p.feed("<think>plan</think><tool_call>bash<arg_key>cmd</arg_key><arg_value>echo hi</arg_value></tool_call>") + p.finish(None)
    kinds = [e.kind for e in evs]
    assert "reasoning" in kinds
    calls = [e for e in evs if e.kind == "tool_call"]
    assert len(calls) == 1 and calls[0].call.name == "bash"
    assert '"cmd"' in calls[0].call.arguments or "cmd" in calls[0].call.arguments


def test_flint_output_parser_plain_answer_without_think():
    p = FlintOutputParser(thinking=True, tools=None)
    evs = p.feed("Hello there") + p.finish(None)
    assert "".join(e.text for e in evs if e.kind == "content") == "Hello there"
