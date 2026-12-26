"""Whole-PC auto-placement & build recommendation for Recursive Flint / Flint v1.1 (`strata-flint`).

The GPU lane streams weights from the GGUF into a staging buffer per token, so the card has to hold
the KV cache (allocated for the whole chosen context), the activation buffers and the staging
buffer - not the weights. `KV_BYTES_PER_TOKEN` is what `flint_gpu_engine.cpp` allocates:
layers * kv_width * sizeof(float) * 2 (K and V). The build recommendation follows the usual
"smaller quant for smaller cards" rule of the other families.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from strata_control import flint_family as fam

MIN_RAM_GIB = 16
KV_BYTES_PER_TOKEN = fam.LAYERS * fam.KV_HEADS * fam.HEAD_DIM * 4 * 2   # 200,704 bytes (K + V, fp16 storage of f32)
ENGINE_FLAGS = {
    "model": "--model",
    "ctx": "--ctx",
    "parallel": "--parallel",
    "kv": "--kv",
}
#: the KV cache plus the other per-context buffers of the GPU lane (scores, staging) that a card must hold
KV_RESERVE_GIB = 1.0


@dataclass(frozen=True)
class FlintPlan:
    build: str
    context: int
    parallel: int
    kv: str
    gpus: int
    note: str


def max_context_for(vram_gb: float, *, gpus: int = 1, reserve_gib: float = KV_RESERVE_GIB) -> int:
    """The largest context choice whose KV cache fits in the card's memory (the lane allocates it whole)."""
    room = max(0.0, float(vram_gb) * max(1, int(gpus)) - reserve_gib) * (1024 ** 3)
    fit = [c for c in fam.CONTEXTS if c * KV_BYTES_PER_TOKEN <= room]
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
    cap = max_context_for(vram_gb, gpus=1)
    want = max(fam.CONTEXTS[0], min(int(context), fam.MAX_CONTEXT))
    allowed = [c for c in fam.CONTEXTS if c <= min(want, cap)]
    ctx = max(allowed) if allowed else fam.CONTEXTS[0]
    kv_word = (kv or fam.DEFAULT_KV).lower()
    if kv_word not in fam.KV_FORMATS:
        kv_word = fam.DEFAULT_KV
    note = (f"weights stream from the GGUF; KV cache {ctx} tokens = "
            f"{ctx * KV_BYTES_PER_TOKEN / (1024 ** 3):.2f} GiB, {parallel} request at a time")
    return FlintPlan(build=chosen, context=ctx, parallel=1, kv=kv_word, gpus=1, note=note)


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
    **kwargs,
) -> dict:
    """Catalog fit row for `strata_mcp.py` & `app/host/` (same keys as the other custom families)."""
    b = fam.resolve_build(build) or fam.DEFAULT_BUILD
    p = plan(vram_gb, ram_gb, build=b, context=context, parallel=parallel, is_uma=is_uma, sm_major=sm_major, gpus=gpus)
    rec = recommend(vram_gb, ram_gb, is_uma=is_uma, sm_major=sm_major, gpus=gpus)
    weight_gib = sum(fam.FILE_BYTES.get(f, 0) for f in fam.files_of(b)) / (1024 ** 3)
    kv_gib = p.context * KV_BYTES_PER_TOKEN / (1024 ** 3)
    total_vram = max(0.0, float(vram_gb)) * max(1, int(gpus))
    need_vram = kv_gib + 0.5          # KV cache + staging and scratch buffers
    if is_uma:
        vram_use = round(min(total_vram, need_vram), 1)
        ram_use = round(weight_gib * 0.25, 1) if total_vram >= 64.0 else round(weight_gib, 1)
        hybrid = False
        feasible = weight_gib <= max(float(ram_gb) - 4.0, 0.0)
        mode = "unified"
    elif need_vram <= total_vram:
        vram_use, ram_use, hybrid, feasible, mode = round(need_vram, 1), 0.0, False, True, "streamed"
    else:
        vram_use = round(total_vram, 1)
        ram_use = round(max(0.0, need_vram - total_vram), 1)
        hybrid = True
        feasible = total_vram + max(0.0, float(ram_gb) - 6.0) >= need_vram
        mode = "hybrid_kv"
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
        "kv_choices": list(fam.KV_FORMATS),
        "feasible": feasible,
        "backend": backend,
        "shipped": fam.engine_offered(backend, feed),
        "backend_words": fam.not_offered_words(backend, feed),
        "cards": p.gpus,
        "weight_gb": round(weight_gib, 1),
    }
