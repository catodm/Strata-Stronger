"""Whole-PC auto-placement & build recommendation for Recursive Flint / Flint v1.1 (`strata-flint`).

The GPU lane streams weights from the GGUF into a staging buffer per token, so the card has to hold
the KV cache, the activation buffers and the staging buffer - not the weights. The cache is stored
in 64-token pages as float32 (`KV_BYTES_PER_TOKEN["fp32"]`, 200,704 bytes a token) or IEEE half
(`KV_BYTES_PER_TOKEN["fp16"]`, 100,352 bytes a token). `--kv auto` keeps float32 while the whole
cache fits the device budget, otherwise stores IEEE half; when even the half cache does not fit,
resident pages stay on the card and the rest is paged to RAM (float32 is never paged). `--kv fp16`
always stores IEEE half. Apple Silicon's unified memory lane is resident only: there is no second
memory pool, so no paged swap. The build recommendation follows the usual "smaller quant for
smaller cards" rule of the other families.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from strata_control import flint_family as fam

MIN_RAM_GIB = 16
#: KV cache bytes per token by concrete storage format (49 layers x 4 KV heads x 128 head dim x (K + V)).
KV_BYTES_PER_TOKEN = {
    "fp32": fam.LAYERS * fam.KV_HEADS * fam.HEAD_DIM * 4 * 2,   # 200,704 bytes (float32)
    "fp16": fam.LAYERS * fam.KV_HEADS * fam.HEAD_DIM * 2 * 2,   # 100,352 bytes (IEEE half)
}
ENGINE_FLAGS = {
    "model": "--model",
    "ctx": "--ctx",
    "parallel": "--parallel",
    "kv": "--kv",
}
#: the KV cache plus the other per-context buffers of the GPU lane (scores, staging, device margin) that a card must hold
KV_RESERVE_GIB = 1.0
#: system RAM kept free when part of the KV cache is paged to host memory
RAM_RESERVE_GIB = 6.0
_GIB = float(1024 ** 3)


@dataclass(frozen=True)
class FlintPlan:
    build: str
    context: int
    parallel: int
    kv: str
    gpus: int
    note: str
    kv_format: str = "fp16"
    kv_paged: bool = False
    kv_gib: float = 0.0
    kv_spill_gib: float = 0.0


def _kv_word(kv: str | None) -> str:
    word = str(kv or fam.DEFAULT_KV).lower()
    return word if word in fam.KV_FORMATS else fam.DEFAULT_KV


def kv_bytes_per_token(kv: str | None = None) -> int:
    """Bytes per token of a concrete KV storage format; a missing or unknown word counts as the lighter fp16."""
    return KV_BYTES_PER_TOKEN.get(str(kv or "fp16").lower(), KV_BYTES_PER_TOKEN["fp16"])


def resolve_kv(
    kv: str | None,
    context: int,
    vram_gb: float,
    *,
    gpus: int = 1,
    reserve_gib: float = KV_RESERVE_GIB,
    allow_paging: bool = True,
) -> tuple[str, str, bool, float, float]:
    """Resolve the requested `--kv` word for a context and card.

    Returns `(word, format, paged, cache_gib, spill_gib)`: the validated CLI word (`auto` or `fp16`),
    the concrete storage format (`fp32` or `fp16`), whether host paging is needed, the whole cache
    size and the part paged to RAM. `auto` keeps fp32 only when the whole cache fits; otherwise it
    uses fp16, and fp16 (never fp32) is what spills to RAM.
    """
    word = _kv_word(kv)
    total_vram = max(0.0, float(vram_gb)) * max(1, int(gpus))
    budget = max(0.0, total_vram - float(reserve_gib)) * _GIB
    ctx = max(0, int(context))
    fp32_bytes = ctx * KV_BYTES_PER_TOKEN["fp32"]
    fp16_bytes = ctx * KV_BYTES_PER_TOKEN["fp16"]
    if word == "fp16":
        fmt = "fp16"
    elif fp32_bytes <= budget:
        fmt = "fp32"
    else:
        fmt = "fp16"
    chosen = fp32_bytes if fmt == "fp32" else fp16_bytes
    paged = bool(allow_paging and chosen > budget)
    cache_gib = chosen / _GIB
    spill_gib = max(0.0, chosen - budget) / _GIB if paged else 0.0
    return word, fmt, paged, cache_gib, spill_gib


def max_context_for(vram_gb: float, *, gpus: int = 1, reserve_gib: float = KV_RESERVE_GIB, kv: str | None = None) -> int:
    """The largest context choice whose KV cache fits on the card (auto falls back to the half-size fp16 cache)."""
    room = max(0.0, float(vram_gb) * max(1, int(gpus)) - reserve_gib) * _GIB
    per_token = kv_bytes_per_token("fp16")      # auto uses fp32 only when that fits, so fp16 bounds the resident fit
    fit = [c for c in fam.CONTEXTS if c * per_token <= room]
    return max(fit) if fit else fam.CONTEXTS[0]


def recommend(vram_gb: float, ram_gb: float = 32.0, *, is_uma: bool = False, sm_major: int = 86, gpus: int = 1) -> str:
    """Pick the default recommended build for a PC's VRAM (weights stream, so these are the usual size tiers)."""
    total_vram = max(0.0, float(vram_gb)) * max(1, int(gpus))
    if total_vram >= 80.0:
        return "BF16"
    if total_vram >= 44.0:
        return "Q8_0"
    if total_vram >= 37.0:
        return "UD-Q6_K_XL"
    if total_vram >= 30.0:
        return "UD-Q5_K_XL"
    if total_vram >= 25.0:
        return "UD-Q4_K_XL"
    if total_vram >= 19.0:
        return "UD-Q3_K_XL"
    if total_vram >= 15.0:
        return "UD-IQ3_XXS"
    if total_vram >= 14.0:
        return "UD-Q2_K_XL"
    if total_vram >= 12.0:
        return "UD-IQ2_XXS"
    return "UD-IQ1_M"


def plan(
    vram_gb: float,
    ram_gb: float = 32.0,
    *,
    build: str | None = None,
    context: int = fam.DEFAULT_CONTEXT,
    parallel: int = fam.DEFAULT_PARALLEL,
    is_uma: bool = False,
    sm_major: int = 86,
    gpus: int = 1,
    kv: str | None = None,
) -> FlintPlan:
    chosen = fam.resolve_build(build) if build else recommend(vram_gb, ram_gb, is_uma=is_uma, sm_major=sm_major, gpus=gpus)
    if not chosen:
        chosen = fam.DEFAULT_BUILD
    want = max(fam.CONTEXTS[0], min(int(context), fam.MAX_CONTEXT))
    allowed = [c for c in fam.CONTEXTS if c <= want]
    ctx = max(allowed) if allowed else fam.CONTEXTS[0]
    word, fmt, paged, cache_gib, spill_gib = resolve_kv(
        kv, ctx, vram_gb, gpus=1, allow_paging=not is_uma)
    fmt_label = f"auto -> {fmt}" if word == "auto" else fmt
    if is_uma:
        note = (f"weights stream from the GGUF; KV cache {ctx} tokens = {cache_gib:.2f} GiB ({fmt_label}), "
                f"resident in unified memory, 1 request at a time")
    elif paged:
        device_gib = cache_gib - spill_gib
        note = (f"weights stream from the GGUF; KV cache {ctx} tokens = {cache_gib:.2f} GiB ({fmt_label}); "
                f"{device_gib:.2f} GiB on the card and {spill_gib:.2f} GiB paged to RAM; 1 request at a time")
    else:
        note = (f"weights stream from the GGUF; KV cache {ctx} tokens = {cache_gib:.2f} GiB ({fmt_label}) "
                f"on the card, 1 request at a time")
    return FlintPlan(build=chosen, context=ctx, parallel=1, kv=word, gpus=1, note=note,
                     kv_format=fmt, kv_paged=paged, kv_gib=cache_gib, kv_spill_gib=spill_gib)


def launch_plan(
    model_path: str | Path,
    vram_gb: float,
    ram_gb: float = 32.0,
    *,
    build: str | None = None,
    context: int = fam.DEFAULT_CONTEXT,
    parallel: int = fam.DEFAULT_PARALLEL,
    is_uma: bool = False,
    sm_major: int = 86,
    gpus: int = 1,
    kv: str | None = None,
    data_dir: str | Path | None = None,
) -> list[str]:
    """Build the clean CLI argv for `strata-flint --serve` (zero user env vars)."""
    p = plan(vram_gb, ram_gb, build=build, context=context, parallel=parallel, is_uma=is_uma, sm_major=sm_major, gpus=gpus, kv=kv)
    return ["--model", str(model_path), "--ctx", str(p.context), "--parallel", "1", "--kv", p.kv]


def memory_gb(build: str) -> float:
    b = fam.resolve_build(build) or fam.DEFAULT_BUILD
    return round(sum(fam.FILE_BYTES.get(f, 0) for f in fam.files_of(b)) / 1e9, 1)


def fit_row(
    build: str,
    vram_gb: float,
    ram_gb: float,
    *,
    context: int = fam.DEFAULT_CONTEXT,
    parallel: int = fam.DEFAULT_PARALLEL,
    is_uma: bool = False,
    sm_major: int = 86,
    gpus: int = 1,
    backend: str = "cuda",
    feed=None,
    kv: str | None = None,
    **kwargs,
) -> dict:
    """Catalog fit row for `strata_mcp.py` & `app/host/` (same keys as the other custom families)."""
    b = fam.resolve_build(build) or fam.DEFAULT_BUILD
    p = plan(vram_gb, ram_gb, build=b, context=context, parallel=parallel, is_uma=is_uma, sm_major=sm_major, gpus=gpus, kv=kv)
    rec = recommend(vram_gb, ram_gb, is_uma=is_uma, sm_major=sm_major, gpus=gpus)
    weight_gib = sum(fam.FILE_BYTES.get(f, 0) for f in fam.files_of(b)) / (1024 ** 3)
    cache_gib = p.kv_gib
    spill_gib = p.kv_spill_gib
    total_vram = max(0.0, float(vram_gb))      # the lane runs on one card
    if is_uma:
        mode = "unified"
        paged = False
        vram_use = round(min(total_vram, KV_RESERVE_GIB + cache_gib), 1)
        ram_use = round(weight_gib * 0.25, 1) if total_vram >= 64.0 else round(weight_gib, 1)
        feasible = weight_gib <= max(float(ram_gb) - 4.0, 0.0) and KV_RESERVE_GIB + cache_gib <= total_vram + 1e-9
    elif spill_gib > 0.0:
        mode = "hybrid_kv"
        paged = True
        device_gib = cache_gib - spill_gib
        vram_use = round(min(total_vram, KV_RESERVE_GIB + device_gib), 1)
        ram_use = round(spill_gib, 1)
        feasible = spill_gib <= max(0.0, float(ram_gb) - RAM_RESERVE_GIB) + 1e-9
    else:
        mode = "streamed"
        paged = False
        vram_use = round(min(total_vram, KV_RESERVE_GIB + cache_gib), 1)
        ram_use = 0.0
        feasible = True
    return {
        "build": b,
        "recommended": b == rec,
        "recommended_build": rec,
        "mode": mode,
        "words": p.note,
        "preview_words": fam.preview_words(backend),
        "placement": {"vram_gb": vram_use, "ram_gb": ram_use, "ssd_gb": round(weight_gib, 1)},
        "unified": bool(is_uma),
        "context": p.context,
        "contexts": list(fam.CONTEXTS),
        "parallel": p.parallel,
        "parallel_choices": list(fam.PARALLEL_CHOICES),
        "parallel_max": fam.PARALLEL_MAX,
        "kv": p.kv,
        "kv_format": p.kv_format,
        "kv_paged": paged,
        "kv_choices": list(fam.KV_FORMATS),
        "feasible": feasible,
        "backend": backend,
        "shipped": fam.engine_offered(backend, feed),
        "backend_words": fam.not_offered_words(backend, feed),
        "cards": p.gpus,
        "weight_gb": round(weight_gib, 1),
    }
