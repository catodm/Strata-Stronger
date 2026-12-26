"""Unit tests for the Recursive Flint v1.1 UD catalog (`strata_control.flint_family`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import flint_family as fam  # noqa: E402


def test_ud_catalog_completeness():
    assert fam.FAMILY == "flint"
    assert fam.COMPONENT == "strata-flint"
    assert fam.UNSLOTH_REPO == "unsloth/flint-v1.1-GGUF"
    assert fam.UNSLOTH_REVISION == "3a53d35c54c9cc25c24d535df4d262e10ab04b33"
    assert len(fam.UD_BUILDS) == 8
    assert set(fam.UD_BUILDS) == set(fam.UD_FILENAMES) == set(fam.UD_BUILD_TYPES)
    assert set(fam.UD_FILENAMES.values()) == set(fam.UD_BYTES) == set(fam.UD_ETAGS)
    assert sorted(fam.UD_BYTES.values()) == list(fam.UD_BYTES.values())  # smallest first
    for name, etag in fam.UD_ETAGS.items():
        assert len(etag) == 64 and all(c in "0123456789abcdef" for c in etag)
        assert fam.UD_BYTES[name] > 10_000_000_000
        assert fam.hf_url(name).startswith("https://huggingface.co/unsloth/flint-v1.1-GGUF/resolve/" + fam.UNSLOTH_REVISION)


def test_ud_types_are_all_decodable():
    union = set()
    for types in fam.UD_BUILD_TYPES.values():
        assert set(types) <= set(fam.DECODER_TYPES)
        union.update(types)
    assert union == set(fam.UD_TYPES)
    # The union of the eight UD headers, as read from the real GGUF tensor directories.
    assert set(fam.UD_TYPES) == {0, 2, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23}


def test_build_resolution():
    for build in fam.UD_BUILDS:
        assert fam.build_file(build) == "flint-v1.1-%s.gguf" % build
        assert fam.build_of_file(fam.build_file(build)) == build
        assert fam.resolve_build(build) == build
        assert fam.resolve_build(fam.build_file(build)) == build
        assert fam.resolve_build(build.lower().replace("_", "-")) == build
    assert fam.sources_doc()["tensor_count"] == fam.TENSOR_COUNT
    assert "not verified SHA-256" in fam.sources_doc()["etag_note"]


def test_apex_catalog_completeness():
    # Four third-party repos (1.0, 1.1, abliterated, Myric), 26 GGUFs; every file is described once.
    assert len(fam.APEX_GROUPS) == 4
    assert len(fam.APEX_BUILDS) == 26
    assert sum(len(info["files"]) for info in fam.APEX_GROUPS.values()) == 26
    assert set(fam.APEX_FILENAMES) == set(fam.APEX_BUILD_TYPES) == set(fam.APEX_BUILD_GROUP)
    assert set(fam.APEX_FILENAMES.values()) == set(fam.APEX_FILES) == set(fam.APEX_BYTES) == set(fam.APEX_SHA256)
    for group, info in fam.APEX_GROUPS.items():
        assert len(info["revision"]) == 40
        assert info["license"] == "Apache-2.0"
        assert "third-party" in info["note"].lower() or "Third-party" in info["note"]
        assert info["credit"]
        assert set(info["builds"].values()) == set(info["files"])
        for build in info["builds"]:
            assert fam.apex_group(build) == group
            assert fam.apex_repo(build) == info["repo"]
            assert fam.apex_revision(build) == info["revision"]
            assert fam.apex_url(build).startswith("https://huggingface.co/%s/resolve/%s/" % (info["repo"], info["revision"]))
    for name, (size, sha) in fam.APEX_FILES.items():
        assert len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
        assert size > 10_000_000_000
    # Myric only carries Flint 1.0 files at this revision; its README's 1.1 names are not in the tree.
    assert fam.APEX_GROUPS["myric"]["base_version"] == "Flint 1.0"
    assert fam.APEX_GROUPS["apex"]["base_version"] == "Flint 1.0"
    assert fam.APEX_GROUPS["apex11"]["base_version"] == "Flint v1.1"
    assert fam.APEX_GROUPS["apex11"]["base_model"] == "RecursiveSI/flint-v1.1"
    assert "Flint v1.1" in fam.APEX_GROUPS["abliterated"]["base_version"]
    assert fam.APEX_GROUPS["apex11"]["repo"] == "mudler/Flint-v1.1-APEX-GGUF"


def test_apex_types_are_all_decodable():
    union = set()
    for build, types in fam.APEX_BUILD_TYPES.items():
        assert set(types) <= set(fam.DECODER_TYPES), build
        union.update(types)
    assert union == set(fam.APEX_TYPES)
    # Union of the 26 real APEX GGUF headers, as read 2026-12-24.
    assert set(fam.APEX_TYPES) == {0, 8, 10, 11, 12, 13, 14, 16, 18, 22, 23, 30}


def test_apex_resolution():
    for build in fam.APEX_BUILDS:
        assert fam.apex_file(build) == fam.APEX_FILENAMES[build]
        assert fam.apex_build_of_file(fam.apex_file(build)) == build
        assert fam.resolve_apex(build) == build
        assert fam.resolve_apex(fam.apex_file(build)) == build
        assert fam.resolve_apex(build.lower().replace("_", "-")) == build
    assert fam.resolve_apex("ablit-apex-i-nano") == "ABLIT-APEX-I-Nano"
    doc = fam.sources_doc()
    assert doc["apex_header_checked_on"] == "2026-12-24"
    assert len(doc["apex_repos"]) == 4
    assert {x["repo"] for x in doc["apex_repos"]} == {
        "mudler/flint-APEX-GGUF",
        "mudler/Flint-v1.1-APEX-GGUF",
        "mudler/Flint-v1.1-abliterated-APEX-GGUF",
        "Myric/Flint-APEX-GGUF",
    }
    assert fam.resolve_apex("APEX11-I-NANO") == "APEX11-I-Nano"


def test_flint_fit_and_shape():
    from strata_control import flint_fit, shape_engine
    assert shape_engine.FLINT_SHAPE in shape_engine.CUSTOM_SHAPES
    assert shape_engine.exe_name(shape_engine.FLINT_SHAPE) == fam.EXE
    assert shape_engine.component_id(shape_engine.FLINT_SHAPE) == "strata-flint"
    assert flint_fit.max_context_for(20) == fam.CONTEXTS[-1] or flint_fit.max_context_for(20) in fam.CONTEXTS
    assert flint_fit.recommend(20) in fam.BUILDS
    p = flint_fit.plan(20, 32, build="UD-Q4_K_XL", context=4096)
    assert p.build == "UD-Q4_K_XL" and p.parallel == 1 and p.context in fam.CONTEXTS
    argv = flint_fit.launch_plan("/tmp/model.gguf", 20, 32, build="UD-Q4_K_XL", context=4096)
    assert argv[:4] == ["--model", "/tmp/model.gguf", "--ctx", "4096"]
    row = flint_fit.fit_row("UD-Q4_K_XL", 20, 32)
    assert row["build"] == "UD-Q4_K_XL" and row["parallel_max"] == 1
    assert row["contexts"] == list(fam.CONTEXTS)
    assert row["feasible"] is True and row["shipped"] is True
    assert sum(fam.FILE_BYTES[f] for f in fam.files_of("BF16")) > 79_000_000_000


def test_setup_and_mcp_catalog():
    import setup
    assert "flint" in setup.FLINT_FAMILIES
    assert setup.FLINT_FAMILIES["flint"]["arch"] == "flint"
    assert set(setup.FLINT_FAMILIES["flint"]["models"]) == set(fam.BUILDS)
    assert setup.FLINT_FAMILIES["flint"]["models"]["UD-Q4_K_XL"]["credit"]
    assert setup.REPO_PINS[fam.UNSLOTH_REPO] == fam.FILES
    from tools import strata_mcp
    app = strata_mcp.Strata()
    assert app.flint_visible() is True
    assert app.flint_size("flint", "UD-Q4_K_XL") is not None
    assert app.flint_size("flint", "UD-Q4_K_XL")["vision"] is False
    row = app.flint_fit_row("UD-Q4_K_XL", 32, [{"usable": True, "vram_gb": 20.0, "vendor": "nvidia", "arch": "sm_86"}])
    assert row is not None and row["build"] == "UD-Q4_K_XL"


def test_backends_and_preview_flags():
    assert fam.BACKENDS == ("cuda", "hip", "sycl", "metal")
    assert fam.backend_shipped("cuda", "windows-x86_64") and fam.backend_shipped("hip", "windows-x86_64") and fam.backend_shipped("sycl", "windows-x86_64")
    assert fam.backend_shipped("cuda", "linux-x86_64") and fam.backend_shipped("hip", "linux-x86_64") and fam.backend_shipped("sycl", "linux-x86_64")
    assert fam.backend_shipped("metal", "macos-arm64")
    assert not fam.backend_shipped("metal", "linux-x86_64")
    assert not fam.backend_shipped("hip", "linux-aarch64")
    for backend in ("hip", "sycl", "metal"):
        assert "preview" in (fam.preview_words(backend) or "")
        row = __import__("strata_control.flint_fit", fromlist=["fit_row"]).fit_row("UD-Q4_K_XL", 20, 32, backend=backend)
        assert row["shipped"] is True and row["backend_words"] is None
        assert row["preview_words"] == fam.preview_words(backend)
    assert "Radeon 780M (gfx1100) with ROCm 7.17" in fam.preview_words("hip")
    assert "untested preview" in fam.preview_words("hip")
    for backend in ("sycl", "metal"):
        assert fam.backend_untested(backend)
        assert "untested preview" in (fam.preview_words(backend) or "")
    assert not fam.backend_untested("cuda") and fam.preview_words("cuda") is None
    assert not fam.backend_untested("hip")
    assert __import__("strata_control.flint_fit", fromlist=["fit_row"]).fit_row("UD-Q4_K_XL", 20, 32, backend="cuda")["preview_words"] is None
