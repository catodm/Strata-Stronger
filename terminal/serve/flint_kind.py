"""Recursive Flint / Flint v1.1 (`strata-flint`) engine kind adapter for `terminal/serve/`.

The engine speaks Strata's line protocol (`strata-flint --serve --model FILE --ctx N`): token ids in,
token ids out; the tokenizer, chat template, reasoning split and tool-call parsing stay on this
(Python) side.  The GPU lane streams the weights from the GGUF and keeps one KV cache of the chosen
context (fp32 or fp16 pages, with RAM paging when the card is too small).
"""
from __future__ import annotations

import re
from pathlib import Path

from strata_control import flint_family as fam

ARCH = fam.ARCH
EXE_PREFIX = "strata-flint"
REFERENCE = f"component:{fam.COMPONENT}"
END_TEXTS = fam.END_TEXTS
MODEL_IDS = (
    "flint",
    "flint-v1.1",
    "recursive-flint",
    "flint-1.1",
    *(f"flint-{b.lower()}" for b in fam.BUILDS),
    *(f"flint-v1.1-{b.lower()}" for b in fam.BUILDS),
)
REFUSED = {
    "logprobs": "logprobs: not supported by the Recursive Flint engine",
    "logit_bias": "logit_bias: not supported by the Recursive Flint engine",
}
NO_IMAGES_REPLY = "this Recursive Flint server cannot read images"

_FLINT_MODEL_RE = re.compile(r"(?:flint(?:[-_.]v?1[._]1)?.*)\.gguf$", re.I)


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_flint(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("arch") or "").strip().lower() == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_flint_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_flint_model_path(path) -> bool:
    name = _base(path)
    if not name.endswith(".gguf"):
        return False
    for fn in list(fam.MODEL_FILES.values()) + list(fam.BF16_FILES):
        if fn.rsplit("/", 1)[-1].lower() == name:
            return True
    return bool(_FLINT_MODEL_RE.fullmatch(name)) and any(tok in str(path or "").lower() for tok in ("flint",))


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for i, key in enumerate(args[:-1]):
        if key in ("--model", "--native", "--pack"):
            return Path(str(args[i + 1]))
    return None


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a Flint start: the config's own and the options the person set by hand."""
    from strata_control import user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    return args


def refuse(engine, req: dict) -> None:
    if getattr(engine, "flint_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def end_ids(tokenizer) -> set[int]:
    ids = {fam.EOS_ID}
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids
