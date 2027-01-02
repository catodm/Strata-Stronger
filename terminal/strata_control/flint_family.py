"""Recursive Flint / Flint v1.1 (`strata-flint`) family metadata, Unsloth UD catalog, and APEX entries.

The eight Unsloth dynamic (UD) GGUF builds below are all published in one Hugging Face repo at one
revision. Every file has 779 tensors and the same role layout; the engine supports every GGUF tensor
type that appears in them (see UD_TYPES). Sizes come from the HF `x-linked-size` response header and
the digests from HF `x-linked-etag`; they are NOT independently verified SHA-256 hashes of local
files, so do not use them as integrity pins. The header slices and metadata were read at
revision UNSLOTH_REVISION on 2026-12-23.

`APEX_GROUPS` lists third-party APEX quantizations (LocalAI/mudler and Myric). They are not official
Flint builds: APEX is a role/layer precision strategy over ordinary GGUF tensor types, so the engine
needs no extra kernels. Their GGUF headers were read on 2026-12-24: all 26 files say architecture
`flint`, 779 tensors, every role resolved, no unclaimed tensor, and only decoder-supported types.
The `files` digests are the Git LFS `lfs.oid` SHA-256 values published by the HF tree API at the
pinned revision. `mudler/Flint-v1.1-APEX-GGUF` is quantized from Flint v1.1; `mudler/flint-APEX-GGUF`
and `Myric/Flint-APEX-GGUF` from Flint 1.0; the abliterated repo is based on Flint v1.1 with
third-party abliterated weights (orcarouter).
"""
from __future__ import annotations

import os

FAMILY = "flint"
TAG = "flint-"
MODEL_NAME = "Flint v1.1"
ARCH = "flint"
SHAPE = "flint"
COMPONENT = "strata-flint"
EXE = "strata-flint.exe" if os.name == "nt" else "strata-flint"
TITLE = "Recursive Flint v1.1"
BY = "RecursiveSI (weights) and Unsloth (dynamic GGUF packs)"
ORIGINAL_REPO = "RecursiveSI/flint-v1.1"

UNSLOTH_REPO = "unsloth/flint-v1.1-GGUF"
UNSLOTH_REVISION = "3a53d35c54c9cc25c24d535df4d262e10ab04b33"
UNSLOTH_LAST_MODIFIED = "2026-12-02T17:15:23.000Z"
TENSOR_COUNT = 779

# The eight UD builds, smallest first. The repo also carries a non-UD Q8_0 and three BF16 shards.
UD_BUILDS = (
    "UD-IQ1_M",
    "UD-IQ2_XXS",
    "UD-Q2_K_XL",
    "UD-IQ3_XXS",
    "UD-Q3_K_XL",
    "UD-Q4_K_XL",
    "UD-Q5_K_XL",
    "UD-Q6_K_XL",
)
UD_FILENAMES = {b: "flint-v1.1-%s.gguf" % b for b in UD_BUILDS}

#: Exact byte sizes reported by HF `x-linked-size` at UNSLOTH_REVISION.
UD_BYTES = {
    "flint-v1.1-UD-IQ1_M.gguf": 11_401_524_992,
    "flint-v1.1-UD-IQ2_XXS.gguf": 11_904_873_240,
    "flint-v1.1-UD-Q2_K_XL.gguf": 13_611_491_072,
    "flint-v1.1-UD-IQ3_XXS.gguf": 14_584_710_912,
    "flint-v1.1-UD-Q3_K_XL.gguf": 18_544_260_864,
    "flint-v1.1-UD-Q4_K_XL.gguf": 25_105_479_424,
    "flint-v1.1-UD-Q5_K_XL.gguf": 29_968_774_912,
    "flint-v1.1-UD-Q6_K_XL.gguf": 36_369_282_816,
}
#: HF `x-linked-etag` values (not verified SHA-256 digests of downloaded files).
UD_ETAGS = {
    "flint-v1.1-UD-IQ1_M.gguf": "68f290270683830d4b6aeaa458fa148b448c887c4703db88a091403c04d2d5e5",
    "flint-v1.1-UD-IQ2_XXS.gguf": "0c978b0e0bf711c5224cb3b25fa5c6acbc5ebd87f1a037359c2e3dd122aa00bd",
    "flint-v1.1-UD-Q2_K_XL.gguf": "fc6c6d8f852b73fd56d5c602e1928ac943cb9862d4ca9466489fdbfe367f6f33",
    "flint-v1.1-UD-IQ3_XXS.gguf": "ed3bd0d02b69dcb4a9bef0b5dc523ce29287c3ecf3797b2186761e576c34915d",
    "flint-v1.1-UD-Q3_K_XL.gguf": "33a03fc567d6eacfa94445c7f2b6cdd6f08c982e5a653b494b9f72b0647381a3",
    "flint-v1.1-UD-Q4_K_XL.gguf": "22053cd4ac82aeb5b2cef4254e0d729635e0e9741796633788fbb9a06e577d59",
    "flint-v1.1-UD-Q5_K_XL.gguf": "bb56dc27cb763d5ba388c1bedce7f2b4e42bf29fa0eb9573a5aa789e2d233507",
    "flint-v1.1-UD-Q6_K_XL.gguf": "6e7702cf230a0c2c79bd66f311bafc4e5ef04fd11ba597e433d1655189b85d0f",
}

#: GGUF tensor type ids actually present in the header of at least one of the eight UD builds.
#: F32, Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS.
UD_TYPES = (0, 2, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23)
#: All GGUF tensor types the Flint CPU reference and GPU lane can decode (flint_quant_decode.hpp).
DECODER_TYPES = (0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30)

#: Per-build tensor type ids, as read from the 12,582,912-byte header slices of each UD file.
UD_BUILD_TYPES = {
    "UD-IQ1_M": (0, 8, 11, 13, 14, 16, 18, 19, 22, 23),
    "UD-IQ2_XXS": (0, 12, 13, 14, 16, 22),
    "UD-IQ3_XXS": (0, 14, 18, 22),
    "UD-Q2_K_XL": (0, 2, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23),
    "UD-Q3_K_XL": (0, 8, 12, 13, 14, 18, 21, 23, 22),
    "UD-Q4_K_XL": (0, 8, 12, 13, 14),
    "UD-Q5_K_XL": (0, 8, 13, 14),
    "UD-Q6_K_XL": (0, 8, 14),
}

# ---- third-party APEX quantizations (not official Flint builds) ------------------------------------
#
# APEX ("Adaptive Precision for EXpert Models") picks a precision tier per tensor role and layer; the
# result is an ordinary GGUF whose tensor types are in DECODER_TYPES. Each group has one HF repo and
# revision, its own credit/license note, build id -> filename, and filename -> (bytes, LFS SHA-256).
APEX_HEADER_CHECKED_ON = "2026-12-24"
APEX_GROUPS = {
    "apex": {
        "repo": "mudler/flint-APEX-GGUF",
        "revision": "8c0f0b4b42a341717dcaa2e3106f259b2e5bc182",
        "title": "Flint APEX (LocalAI / mudler)",
        "base_model": "unsloth/flint-GGUF",
        "base_version": "Flint 1.0",
        "license": "Apache-2.0",
        "credit": "APEX quantization by the LocalAI team (mudler); base weights by RecursiveSI; base GGUF unsloth/flint-GGUF.",
        "note": "Third-party APEX quantization of Flint 1.0 weights, not an official Flint v1.1 build.",
        "builds": {
            "APEX-Quality": "Flint-APEX-Quality.gguf",
            "APEX-I-Quality": "Flint-APEX-I-Quality.gguf",
            "APEX-Balanced": "Flint-APEX-Balanced.gguf",
            "APEX-I-Balanced": "Flint-APEX-I-Balanced.gguf",
            "APEX-Compact": "Flint-APEX-Compact.gguf",
            "APEX-I-Compact": "Flint-APEX-I-Compact.gguf",
            "APEX-I-Mini": "Flint-APEX-I-Mini.gguf",
        },
        "files": {
            "Flint-APEX-Balanced.gguf": (28_549_422_272, "ee01507f12bdd00bc241838802ab71b26baec3c1b1483ec8c2d5f3b3d632de00"),
            "Flint-APEX-Compact.gguf": (18_424_601_792, "de778d1484eb5e2f39ba2eaf3fcdb93c4ebcb9fb8129dbf09c5c14e4116deaba"),
            "Flint-APEX-I-Balanced.gguf": (28_549_422_496, "199785387045c943d2fc7a13ab43e733591bfd6514a51711a6fe9acc11feaff5"),
            "Flint-APEX-I-Compact.gguf": (18_424_602_016, "aefbd602a840ec8ccc169043590693d72c7a58abbfe687941fd7ed8537f35e88"),
            "Flint-APEX-I-Mini.gguf": (14_786_033_056, "dcf001a0b909f993763cd41c82498d1c9692e72093bdc542cd4e9d45984efec3"),
            "Flint-APEX-I-Quality.gguf": (24_941_217_184, "652f6e4de40a1e11762f0ddb051d45adc9ba7ce8decfeb9a0a61e5b47a9cd701"),
            "Flint-APEX-Quality.gguf": (24_941_216_960, "76d8a1e6133f6f97fe8b21976de3dd2e585929cd3b605922836cc9c1f8195215"),
        },
    },
    "apex11": {
        "repo": "mudler/Flint-v1.1-APEX-GGUF",
        "revision": "5519b23ead6ac60148e12be0f1c3ecbfbd8885b2",
        "title": "Flint v1.1 APEX (LocalAI / mudler)",
        "base_model": "RecursiveSI/flint-v1.1",
        "base_version": "Flint v1.1",
        "license": "Apache-2.0",
        "credit": "APEX quantization by the LocalAI team (mudler); base weights by RecursiveSI.",
        "note": "Third-party APEX quantization of the official Flint v1.1 weights, not an official build.",
        "builds": {
            "APEX11-Quality": "Flint-v1.1-APEX-Quality.gguf",
            "APEX11-I-Quality": "Flint-v1.1-APEX-I-Quality.gguf",
            "APEX11-Balanced": "Flint-v1.1-APEX-Balanced.gguf",
            "APEX11-I-Balanced": "Flint-v1.1-APEX-I-Balanced.gguf",
            "APEX11-Compact": "Flint-v1.1-APEX-Compact.gguf",
            "APEX11-I-Compact": "Flint-v1.1-APEX-I-Compact.gguf",
            "APEX11-I-Mini": "Flint-v1.1-APEX-I-Mini.gguf",
            "APEX11-I-Nano": "Flint-v1.1-APEX-I-Nano.gguf",
        },
        "files": {
            "Flint-v1.1-APEX-Balanced.gguf": (28_598_705_120, "f9ddd89086b5cf77ab7da9803c94be9dc0dbf79de649cdcc575f014819a81ff2"),
            "Flint-v1.1-APEX-Compact.gguf": (18_473_884_640, "5f596fd12d21cdc7490fe68cded017bcf849e548acf534cf382b366af4e482ff"),
            "Flint-v1.1-APEX-I-Balanced.gguf": (28_598_705_312, "412730dcd62983a3a1d822c25f5a04413bc1e0a2885464cf65539834d96c2862"),
            "Flint-v1.1-APEX-I-Compact.gguf": (18_473_884_832, "30ec6920a8b701b16b353c53f8ae79c098cd1b152a07331a8c02ed10f2bf352f"),
            "Flint-v1.1-APEX-I-Mini.gguf": (14_835_315_872, "cd0fa3d86f3623b645cf1ce47284c31bb7fcc4d6064dc6bdc241aa690421a6ba"),
            "Flint-v1.1-APEX-I-Nano.gguf": (12_422_825_120, "ae7bcbc54587695d777bb81dbc9db4752b9875bb97dd810ba4653173b2441296"),
            "Flint-v1.1-APEX-I-Quality.gguf": (24_990_500_000, "19636fc7dd784b6dfc264a5e8e891e6ba4da115265c89f6ba4e971585ef14540"),
            "Flint-v1.1-APEX-Quality.gguf": (24_990_499_808, "1bd0d21de79162f325d4e200487273a62da99959b60189196801fc8e63bd1eec"),
        },
    },
    "abliterated": {
        "repo": "mudler/Flint-v1.1-abliterated-APEX-GGUF",
        "revision": "125d652d1f359357d7289f99b9d58ab00f7b9354",
        "title": "Flint v1.1 abliterated APEX (LocalAI / mudler)",
        "base_model": "orcarouter/Flint-v1.1-abliterated",
        "base_version": "Flint v1.1, third-party abliterated weights",
        "license": "Apache-2.0",
        "credit": "Base weights by RecursiveSI and orcarouter (abliterated variant); APEX quantization by the LocalAI team (mudler).",
        "note": "Third-party abliterated weights and third-party APEX quantization; not an official Flint v1.1 build.",
        "builds": {
            "ABLIT-APEX-Quality": "Flint-v1.1-abliterated-APEX-Quality.gguf",
            "ABLIT-APEX-I-Quality": "Flint-v1.1-abliterated-APEX-I-Quality.gguf",
            "ABLIT-APEX-Balanced": "Flint-v1.1-abliterated-APEX-Balanced.gguf",
            "ABLIT-APEX-I-Balanced": "Flint-v1.1-abliterated-APEX-I-Balanced.gguf",
            "ABLIT-APEX-Compact": "Flint-v1.1-abliterated-APEX-Compact.gguf",
            "ABLIT-APEX-I-Compact": "Flint-v1.1-abliterated-APEX-I-Compact.gguf",
            "ABLIT-APEX-I-Mini": "Flint-v1.1-abliterated-APEX-I-Mini.gguf",
            "ABLIT-APEX-I-Nano": "Flint-v1.1-abliterated-APEX-I-Nano.gguf",
        },
        "files": {
            "Flint-v1.1-abliterated-APEX-Balanced.gguf": (28_598_705_024, "edef60891acb4211c9d053cd95d481a924488e26a0ac8347480d44f6e5691cbd"),
            "Flint-v1.1-abliterated-APEX-Compact.gguf": (18_473_884_544, "b950b6462be27a95c40fd580fe6f81102da27535e6a6afcd2e256f4d54759d5e"),
            "Flint-v1.1-abliterated-APEX-I-Balanced.gguf": (28_598_705_888, "2e009173def958a7a8f6b1c240276d279d427e233736c02ee70335fee131079e"),
            "Flint-v1.1-abliterated-APEX-I-Compact.gguf": (18_473_885_408, "37f5aab15b6092ada6c4aed8acb27eda21a53f8f085d37b0a4ab42ca654251f4"),
            "Flint-v1.1-abliterated-APEX-I-Mini.gguf": (14_835_316_448, "a3cd76995e6a3bee8b9cfe285c7dbc910e44ead12fcd58787bcfa9ef388c03b7"),
            "Flint-v1.1-abliterated-APEX-I-Nano.gguf": (12_422_825_696, "62062be32e399ee2464990fc2155e432666cc044855d9c0cf4c35e27c4bc1baf"),
            "Flint-v1.1-abliterated-APEX-I-Quality.gguf": (24_990_500_576, "87368955dd0f8a34d081e37231e4b0fefdeb98f7d3ec7b0c1fea4da6dfc0277a"),
            "Flint-v1.1-abliterated-APEX-Quality.gguf": (24_990_499_712, "8e4d556108439777f1c0045e0277b8faf39e4de274a959d2d598f955f6d16762"),
        },
    },
    "myric": {
        "repo": "Myric/Flint-APEX-GGUF",
        "revision": "8336d607a733d6a919e615a59a269d9794ceccc6",
        "title": "Flint APEX 3/4/5 bpw (Myric)",
        "base_model": "RecursiveSI/flint",
        "base_version": "Flint 1.0",
        "license": "Apache-2.0",
        "credit": "APEX quantization and recipes by Myric; base weights by RecursiveSI.",
        "note": "Third-party APEX quantization of Flint 1.0 weights, not an official Flint v1.1 build. The README names Flint-v1.1-APEX-3/4/5bpw files and a 1.1 imatrix, but the repository only carries the Recursive-Flint-APEX-3/4/5bpw GGUFs (checked 2026-12-24).",
        "builds": {
            "MYRIC-APEX-3bpw": "Recursive-Flint-APEX-3bpw.gguf",
            "MYRIC-APEX-4bpw": "Recursive-Flint-APEX-4bpw.gguf",
            "MYRIC-APEX-5bpw": "Recursive-Flint-APEX-5bpw.gguf",
        },
        "files": {
            "Recursive-Flint-APEX-3bpw.gguf": (14_867_547_392, "a27e429251f2e142ca9b4e08514d48cfc2d686c2170430822df638a2912264e1"),
            "Recursive-Flint-APEX-4bpw.gguf": (19_661_636_864, "22102deb588b7d5dc25ad71378cc0d99337be50c570c3700fbfe9360d725dfb1"),
            "Recursive-Flint-APEX-5bpw.gguf": (23_688_168_416, "3b4adbafdb7a9e42d9eb4d01e27218e6128febd365f01aa00cff25624a502dfe"),
        },
    },
}
APEX_BUILD_GROUP = {b: g for g, info in APEX_GROUPS.items() for b in info["builds"]}
APEX_FILENAMES = {b: info["builds"][b] for g, info in APEX_GROUPS.items() for b in info["builds"]}
APEX_FILES = {fn: v for info in APEX_GROUPS.values() for fn, v in info["files"].items()}
APEX_BUILDS = tuple(APEX_FILENAMES)
APEX_BYTES = {fn: v[0] for fn, v in APEX_FILES.items()}
APEX_SHA256 = {fn: v[1] for fn, v in APEX_FILES.items()}

#: Per-build tensor type ids, as read from the 12,582,912-byte header slice of each APEX file.
APEX_BUILD_TYPES = {
    "APEX-Quality": (0, 8, 13, 14, 23, 30),
    "APEX-I-Quality": (0, 8, 13, 14, 23, 30),
    "APEX-Balanced": (0, 8, 13, 14, 30),
    "APEX-I-Balanced": (0, 8, 13, 14, 30),
    "APEX-Compact": (0, 11, 12, 14, 30),
    "APEX-I-Compact": (0, 11, 12, 14, 30),
    "APEX-I-Mini": (0, 11, 12, 13, 14, 22, 30),
    "ABLIT-APEX-Quality": (0, 8, 13, 14, 23),
    "ABLIT-APEX-I-Quality": (0, 8, 13, 14, 23),
    "ABLIT-APEX-Balanced": (0, 8, 13, 14),
    "ABLIT-APEX-I-Balanced": (0, 8, 13, 14),
    "ABLIT-APEX-Compact": (0, 11, 12, 14),
    "ABLIT-APEX-I-Compact": (0, 11, 12, 14),
    "ABLIT-APEX-I-Mini": (0, 11, 12, 13, 14, 22),
    "ABLIT-APEX-I-Nano": (0, 10, 11, 12, 13, 16, 22),
    "APEX11-Quality": (0, 8, 13, 14, 23),
    "APEX11-I-Quality": (0, 8, 13, 14, 23),
    "APEX11-Balanced": (0, 8, 13, 14),
    "APEX11-I-Balanced": (0, 8, 13, 14),
    "APEX11-Compact": (0, 11, 12, 14),
    "APEX11-I-Compact": (0, 11, 12, 14),
    "APEX11-I-Mini": (0, 11, 12, 13, 14, 22),
    "APEX11-I-Nano": (0, 10, 11, 12, 13, 16, 22),
    "MYRIC-APEX-3bpw": (0, 8, 11, 12, 14, 16),
    "MYRIC-APEX-4bpw": (0, 8, 12, 13, 14, 18),
    "MYRIC-APEX-5bpw": (0, 8, 11, 14),
}
#: Union of tensor type ids present in the 26 APEX headers: F32, Q8_0, Q2_K..Q6_K, IQ2_XXS, IQ3_XXS, IQ2_S, IQ4_XS, BF16.
APEX_TYPES = tuple(sorted({t for ts in APEX_BUILD_TYPES.values() for t in ts}))


def hf_base(repo: str = UNSLOTH_REPO, revision: str = UNSLOTH_REVISION) -> str:
    return "https://huggingface.co/%s/resolve/%s" % (repo, revision)


def hf_url(filename: str) -> str:
    return hf_base() + "/" + filename


def build_file(build: str) -> str:
    if build not in UD_FILENAMES:
        raise KeyError("unknown Flint UD build: " + build)
    return UD_FILENAMES[build]


def build_of_file(filename: str) -> str | None:
    for build, name in UD_FILENAMES.items():
        if name == filename:
            return build
    return None


def resolve_build(name: str) -> str:
    """Accepts a build id ('UD-Q4_K_XL'), a filename, or a lowercase/underscore variant."""
    if name in UD_FILENAMES:
        return name
    if name in UD_BYTES:
        return build_of_file(name) or name
    norm = name.replace("_", "-").upper()
    for build in UD_BUILDS:
        if build.replace("_", "-") == norm:
            return build
    raise KeyError("unknown Flint UD build: " + name)


def apex_file(build: str) -> str:
    if build not in APEX_FILENAMES:
        raise KeyError("unknown Flint APEX build: " + build)
    return APEX_FILENAMES[build]


def apex_group(build: str) -> str:
    try:
        return APEX_BUILD_GROUP[build]
    except KeyError:
        raise KeyError("unknown Flint APEX build: " + build) from None


def apex_repo(build: str) -> str:
    return APEX_GROUPS[apex_group(build)]["repo"]


def apex_revision(build: str) -> str:
    return APEX_GROUPS[apex_group(build)]["revision"]


def apex_url(build: str) -> str:
    return hf_base(apex_repo(build), apex_revision(build)) + "/" + apex_file(build)


def apex_build_of_file(filename: str) -> str | None:
    name = str(filename).replace("\\", "/").rsplit("/", 1)[-1].lower()
    for build, fname in APEX_FILENAMES.items():
        if fname.lower() == name:
            return build
    return None


def resolve_apex(name: str) -> str:
    """Accepts an APEX build id ('ABLIT-APEX-I-Nano'), a filename or path, or a lowercase variant."""
    if name in APEX_FILENAMES:
        return name
    hit = apex_build_of_file(name)
    if hit is not None:
        return hit
    norm = str(name).replace("_", "-").upper()
    for build in APEX_BUILDS:
        if build.replace("_", "-").upper() == norm:
            return build
    raise KeyError("unknown Flint APEX build: " + str(name))


def sources_doc() -> dict:
    return {
        "family": FAMILY,
        "original_repo": ORIGINAL_REPO,
        "unsloth_repo": UNSLOTH_REPO,
        "unsloth_revision": UNSLOTH_REVISION,
        "builds": list(UD_BUILDS),
        "tensor_count": TENSOR_COUNT,
        "etag_note": "HF x-linked-etag / LFS oid values, not verified SHA-256 digests",
        "apex_header_checked_on": APEX_HEADER_CHECKED_ON,
        "apex_repos": [
            {
                "repo": info["repo"],
                "revision": info["revision"],
                "base_model": info["base_model"],
                "base_version": info["base_version"],
                "license": info["license"],
                "credit": info["credit"],
                "note": info["note"],
                "builds": list(info["builds"]),
            }
            for info in APEX_GROUPS.values()
        ],
    }


# ---- catalog, architecture and runtime contract ---------------------------------------------------

#: Architecture constants (flint-v1.1 config.json / GGUF metadata; the engine reads them from the file).
LAYERS = 49
HIDDEN = 2048
DENSE_FFN = 6144
EXPERT_FFN = 512
SHARED_EXPERT_FFN = 1024
SHARED_EXPERT_COUNT = 2
EXPERTS = 256
EXPERTS_PER_TOK = 6
HEADS = 32
KV_HEADS = 4
HEAD_DIM = 128
SLIDING_WINDOW = 513
VOCAB = 150_144
MAX_CONTEXT = 262_144
RMS_EPS = 1e-6

#: Context choices. The GPU lane keeps the KV cache in 64-token pages and stores it as float32
#: (200,704 bytes per token) or IEEE half (100,352 bytes per token); `auto` falls back to fp16 and
#: pages part of the cache to RAM when the card does not hold the whole fp16 cache.
CONTEXTS = (4096, 8192, 16384, 32768, 65536)
DEFAULT_CONTEXT = 4096
PARALLEL_CHOICES = (1,)
PARALLEL_MAX = 1
DEFAULT_PARALLEL = 1
KV_FORMATS = ("auto", "fp16")       # auto: fp32 if the whole cache fits, else fp16 (paged to RAM if needed); fp16: IEEE half
DEFAULT_KV = "auto"

#: general.sampling.* of the Flint v1.1 GGUF (temperature 1.0, top_k 20, top_p 0.95).
SAMPLING_DEFAULTS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
}

#: Control token ids (tokenizer.json / GGUF tokenizer.ggml.*).
BOS_ID = 150_000
EOS_ID = 150_001
EOS_USER_ID = 150_003
EOS_OBSERVATION_ID = 150_005
EOS_DEVELOPER_ID = 150_018
ASSISTANT_ID = 150_004
END_TEXTS = ("<|end_of_text|>", "<|user|>", "<|observation|>", "<|developer|>")

#: All five GPU lanes are implemented. CUDA is hardware-validated (RTX 3080); HIP is a preview
#: validated by the engine test suite on a Radeon 780M (Linux); Vulkan is a preview validated by the
#: engine test suite on RADV (Radeon 780M) and llvmpipe (software Vulkan) on Linux; SYCL and Metal
#: are written from scratch but have not been hardware-tested in this build.
BACKENDS = ("cuda", "hip", "sycl", "metal", "vulkan")
UNTESTED_BACKENDS = ("sycl", "metal")   # HIP has passed the engine test suite on Radeon 780M (gfx1100, ROCm 7.17, Linux)
PREVIEW_BACKENDS = ("hip", "sycl", "metal", "vulkan")
SHIPPED_BACKENDS = {
    "windows-x86_64": {"cuda": True, "hip": True, "sycl": True, "metal": False, "vulkan": True},
    "linux-x86_64": {"cuda": True, "hip": True, "sycl": True, "metal": False, "vulkan": True},
    "linux-aarch64": {"cuda": True, "hip": False, "sycl": False, "metal": False, "vulkan": False},
    "macos-arm64": {"cuda": False, "hip": False, "sycl": False, "metal": True, "vulkan": False},
}
_BACKEND_LABELS = {
    "cuda": "NVIDIA CUDA",
    "hip": "AMD ROCm / HIP",
    "sycl": "Intel Arc (SYCL)",
    "metal": "Apple Silicon (Metal)",
    "vulkan": "Vulkan",
}
SOURCE_ENV = "STRATA_FLINT_SOURCE"
SHOW_ENV = "STRATA_FLINT_SHOW"

Q8_0_FILE = "flint-v1.1-Q8_0.gguf"
Q8_0_FILES = {Q8_0_FILE: (42_350_360_320, "32f914d5bc3c8762f4fa4b4c3565042350365db79d51e9e523b6fb509ae6684b")}
BF16_FILES = {
    "BF16/flint-v1.1-BF16-00001-of-00003.gguf": (5_421_536, "a02c23de03ac28ab058f556e2fb56ab81278b6117bfbc020a55e70b0e33ca75d"),
    "BF16/flint-v1.1-BF16-00002-of-00003.gguf": (49_607_140_512, "3037b74fc5dca5213ffb5e8d97ae4b9ac1602271ef154a45d2bbf485c17f27f1"),
    "BF16/flint-v1.1-BF16-00003-of-00003.gguf": (30_013_200_576, "08ac388031fee4a80320115bec0f69bde4b0d67d11d9806aa6bf8b7b2d685cf6"),
}
BF16_FIRST = "BF16/flint-v1.1-BF16-00001-of-00003.gguf"

BUILDS = tuple(UD_BUILDS) + ("Q8_0", "BF16")
ALL_BUILDS = BUILDS
DEFAULT_BUILD = "UD-Q4_K_XL"
MODEL_FILES = {**UD_FILENAMES, "Q8_0": Q8_0_FILE, "BF16": BF16_FIRST}
FILES = {
    **{name: (UD_BYTES[name], UD_ETAGS[name]) for name in UD_BYTES},
    **Q8_0_FILES,
    **BF16_FILES,
}
FILE_BYTES = {name: v[0] for name, v in FILES.items()}
FILE_PINS = dict(FILES)
BUILD_ABOUT = {}
for _b in UD_BUILDS:
    _gib = UD_BYTES[UD_FILENAMES[_b]] / (1024 ** 3)
    BUILD_ABOUT[_b] = f"Unsloth Dynamic {_b} ({_gib:.2f} GiB): Unsloth UD GGUF pack of Flint v1.1"
BUILD_ABOUT["Q8_0"] = "Unsloth Q8_0 (%.2f GiB): 8-bit reference-tier quant" % (42_350_360_320 / (1024 ** 3))
BUILD_ABOUT["BF16"] = "Unsloth BF16 (%.2f GiB): full bfloat16 weights, 3 shards" % (
    sum(v[0] for v in BF16_FILES.values()) / (1024 ** 3))
BUILD_CREDIT = {**{b: "Unsloth Dynamic quantization, Apache-2.0" for b in UD_BUILDS},
                "Q8_0": "Unsloth Q8_0 quantization, Apache-2.0",
                "BF16": "Unsloth BF16 conversion, Apache-2.0"}
LICENSE_NOTE = "Apache-2.0"
BUILD_ALIASES = {"UD-Q4_K_M": "UD-Q4_K_XL", "Q8": "Q8_0", "Q8_0": "Q8_0"}


def host_platform() -> str:
    import sys as _sys
    machine = os.uname().machine.lower() if hasattr(os, "uname") else os.environ.get("PROCESSOR_ARCHITECTURE", "").lower()
    arm = machine in ("arm64", "aarch64")
    if _sys.platform == "win32":
        return "windows-x86_64"
    if _sys.platform == "darwin":
        return "macos-arm64"
    return "linux-aarch64" if arm else "linux-x86_64"


def backend_of(*, hip: bool = False, darwin: bool = False, sycl: bool = False, vulkan: bool = False) -> str:
    if darwin:
        return "metal"
    if vulkan:
        return "vulkan"
    if sycl:
        return "sycl"
    if hip:
        return "hip"
    return "cuda"


def backend_shipped(backend: str | None, platform: str | None = None) -> bool:
    be = str(backend or "cuda").lower()
    plat = "macos-arm64" if (platform is None and be == "metal") else (platform or host_platform())
    return bool(SHIPPED_BACKENDS.get(plat, {}).get(be, False))


def engine_offered(backend: str | None, feed=None, platform: str | None = None) -> bool:
    return backend_shipped(backend, platform)


def not_shipped_words(backend: str | None) -> str:
    be = str(backend or "cuda").lower()
    label = _BACKEND_LABELS.get(be, be)
    return f"Recursive Flint v1.1 has no {label} engine for this computer in this release yet (Coming in a later version)."


def backend_untested(backend: str | None) -> bool:
    """True for a lane that has not been run on real hardware yet (Intel SYCL, Apple Metal).
    The AMD HIP lane has passed its engine test suite on a Radeon 780M (gfx1100, ROCm 7.17, Linux); other AMD cards remain untested."""
    return str(backend or "cuda").lower() in UNTESTED_BACKENDS


def preview_words(backend: str | None) -> str | None:
    """One plain preview line for a lane that is not fully hardware-qualified, or None for the validated CUDA lane."""
    be = str(backend or "cuda").lower()
    if be == "hip":
        return ("Recursive Flint v1.1 on AMD ROCm / HIP is a preview: validated on Radeon 780M (gfx1100) with ROCm 7.17 on Linux; "
                "other AMD cards are untested preview.")
    if be == "vulkan":
        return ("Recursive Flint v1.1 on Vulkan is a preview: validated on Linux with RADV (Radeon 780M) and llvmpipe (software "
                "Vulkan); other Vulkan devices, including Windows, are untested preview. It needs a device with 64-bit float "
                "shader support (shaderFloat64).")
    if be not in PREVIEW_BACKENDS:
        return None
    label = _BACKEND_LABELS.get(be, be)
    return f"Recursive Flint v1.1 on {label} is an untested preview: the lane is implemented but has not been run on this hardware by the build team."


def not_offered_words(backend: str | None, feed=None) -> str | None:
    return None if engine_offered(backend, feed) else not_shipped_words(backend)


def build_file(build: str) -> str:
    b = resolve_build(build) or build
    if b not in MODEL_FILES:
        raise KeyError(f"unknown Flint build: {build!r}")
    return MODEL_FILES[b]


def build_of_file(path) -> str | None:
    if not path:
        return None
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].lower()
    low_path = str(path).replace("\\", "/").lower()
    for b, fname in {**MODEL_FILES, **APEX_FILENAMES}.items():
        if fname.lower().rsplit("/", 1)[-1] == name:
            return b
    for b, fname in {**MODEL_FILES, **APEX_FILENAMES}.items():
        if fname.lower() == low_path:
            return b
    return None


def resolve_build(name: str | None) -> str | None:
    if not name:
        return None
    s = str(name).strip()
    if s in ALL_BUILDS:
        return s
    up = s.upper().replace("_", "-")
    for b in ALL_BUILDS:
        if b.upper().replace("_", "-") == up:
            return b
    if up in BUILD_ALIASES:
        return BUILD_ALIASES[up]
    for b in ALL_BUILDS:
        if MODEL_FILES[b].lower().rsplit("/", 1)[-1] == s.lower() or MODEL_FILES[b].lower() == s.lower().replace("\\", "/"):
            return b
    try:
        return resolve_apex(s)
    except KeyError:
        return None


def build_repo(build: str) -> tuple[str, str, str]:
    b = resolve_build(build) or build
    if b not in MODEL_FILES:
        raise KeyError(f"unknown Flint build: {build!r}")
    return UNSLOTH_REPO, UNSLOTH_REVISION, MODEL_FILES[b]


def urls_for(filename: str, src: str | None = None) -> list[str]:
    if src:
        return [f"{src.rstrip('/')}/{filename}"]
    override = source_override()
    if override:
        return [f"{override.rstrip('/')}/{filename}"]
    return [f"{hf_base(UNSLOTH_REPO, UNSLOTH_REVISION)}/{filename}"]


def sources(build: str) -> list[str]:
    override = source_override()
    repo, rev, fname = build_repo(build)
    if override:
        return [f"{override.rstrip('/')}/{fname}"]
    return [f"{hf_base(repo, rev)}/{fname}"]


def size_of(name: str) -> int | None:
    if name in APEX_BYTES:
        return APEX_BYTES[name]
    return FILE_BYTES.get(name)


def pin_of(name: str) -> tuple[int, str] | None:
    return FILE_PINS.get(name)


def files_of(build: str) -> list[str]:
    b = resolve_build(build) or build
    if b in APEX_FILENAMES:
        return [APEX_FILENAMES[b]]
    if b == "BF16":
        return list(BF16_FILES)
    return [build_file(b)]


def local_files(folder) -> set[str]:
    if not folder:
        return set()
    p = __import__("pathlib").Path(str(folder))
    if not p.is_dir():
        return set()
    known = set(FILE_BYTES) | set(APEX_FILES)
    by_name = {k.rsplit("/", 1)[-1]: k for k in known}
    out = set()
    for f in p.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(p).as_posix()
        if rel in known:
            out.add(rel)
        elif f.name in known:
            out.add(f.name)
        elif f.name in by_name:
            out.add(by_name[f.name])
    return out


def is_companion_path(name: str) -> bool:
    return False


def local_model_in(folder, build: str | None = None):
    import pathlib
    if not folder:
        return None
    p = pathlib.Path(str(folder))
    if p.is_file():
        return p if p.suffix.lower() == ".gguf" else None
    if not p.is_dir():
        return None

    def find_names(names):
        for fname in names:
            cand = p / fname
            if cand.is_file():
                return cand
        bases = {fname.rsplit("/", 1)[-1] for fname in names}
        found = sorted(f for f in p.rglob("*.gguf") if f.is_file() and f.name in bases)
        return found[0] if found else None

    if build:
        b = resolve_build(build)
        if b:
            hit = find_names(files_of(b))
            if hit is not None:
                return hit
        try:
            ab = resolve_apex(build)
        except KeyError:
            ab = None
        if ab:
            hit = find_names([APEX_FILENAMES[ab]])
            if hit is not None:
                return hit
    for b in ALL_BUILDS + APEX_BUILDS:
        hit = find_names(files_of(b))
        if hit is not None:
            return hit
    ggufs = sorted(f for f in p.rglob("*.gguf") if f.is_file())
    return ggufs[0] if len(ggufs) == 1 else None


def source_override() -> str | None:
    env = (os.environ.get(SOURCE_ENV) or "").strip()
    return env or None


def _release_doc() -> dict:
    import json as _json
    from pathlib import Path as _Path
    path = _Path(__file__).resolve().parent.parent / "data" / "flint-sources.json"
    try:
        return _json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {"released": False, "unsloth_repo": UNSLOTH_REPO, "unsloth_revision": UNSLOTH_REVISION}


def released() -> bool:
    return bool(_release_doc().get("released", False))


def shown(folder=None) -> bool:
    if released() or source_override():
        return True
    if (os.environ.get(SHOW_ENV) or "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if folder:
        return bool(local_files(folder))
    return False


def offered(folder=None) -> bool:
    return shown(folder=folder)
