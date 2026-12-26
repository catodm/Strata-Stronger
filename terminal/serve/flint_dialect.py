"""Flint's tool-call spelling translated to the Qwen form serve's OutputParser reads.

Flint's chat template writes a call as plain-text tags (they are ordinary added tokens, so a tag
may arrive split across two deltas):

    <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>

(a string value as it is, any other value as JSON) and its reasoning as `<think> ... </think>`.
This is the same shape as Ling-3.2-Air's dialect (which adds newlines between the parts); the
translation reuses `Ling32Dialect`, which turns the stream into
`<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>` as it
arrives.  Unlike Ling, Flint's template puts no `<think>` in the generation prompt: the model may
open its reply with `<think>` itself, so the parser starts in the content state and the leading
`<think>` moves it to reasoning (`FlintOutputParser` in serve/frontend.py).
"""
from __future__ import annotations

from serve.ling32_dialect import Ling32Dialect


class FlintDialect(Ling32Dialect):
    """One per reply: same state machine as Ling-3.2-Air (tags without the extra newlines)."""

    def __init__(self, *, thinking: bool = False):
        super().__init__(thinking=False)


def force_text(force):
    """`forced_call`'s opening of the call the reply must make (Qwen's spelling) in Flint's:
    `<tool_call>\\n<function=NAME>\\n` -> `<tool_call>NAME`.  It is written into the prompt and fed to the parser,
    which reads it through the dialect."""
    if not isinstance(force, str):
        return force
    import re
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return "<tool_call>" + (m.group(1) or "")


def translate(text: str) -> str:
    """Translate a whole Flint reply at once (tests, Monitor views)."""
    return FlintDialect().feed(text, final=True)
