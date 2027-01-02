"""Flint setup with the Vulkan engine and own APEX GGUFs: the config keeps the APEX label/tokenizer,
starts unless --no-start, and starting a Vulkan config does not run CUDA/HIP card checks.

    python -m unittest tools.test_setup_flint_vulkan -v
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup


def flint_args(**kw):
    base = dict(backend="vulkan", gguf_dir=None, model=None, yes=True, context=32768, kv="auto",
                port=8080, host=None, api_key=None, browser=None, no_start=False, gpu=None,
                custom_label=None, custom_source=None, vram_reserve_mib=None, models_dir=None)
    base.update(kw)
    return argparse.Namespace(**base)


class InstallFlintApex(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gguf_dir = self.root / "gguf"
        self.gguf_dir.mkdir()
        self.gguf = self.gguf_dir / "Flint-v1.1-APEX-Compact.gguf"
        self.gguf.write_bytes(b"GGUF")
        self.data = self.root / "data"
        self.tok = self.data / "packs" / "flint-apex11-compact" / "tokenizer"
        self.tok.mkdir(parents=True)
        (self.tok / "vocab.json").write_text("{}", encoding="utf-8")
        self.home = self.root / "home"
        self.home.mkdir()
        self.engine = self.root / "engine"
        self.engine.mkdir()
        (self.engine / "strata-flint").write_bytes(b"exe")
        self.gpu = {"index": 0, "name": "Radeon 780M", "vram_gb": 31.1, "count": 1}

    def run_install(self, a, start):
        out = io.StringIO()
        patches = [
            mock.patch.object(setup, "home", return_value=self.home),
            mock.patch.object(setup, "data_folder_for", return_value=(self.data, None)),
            mock.patch.object(setup, "pip_install"),
            mock.patch.object(setup, "engine_step", return_value=(None, str(self.engine), {}, [], self.gpu, "none")),
            mock.patch.object(setup, "engine_exe", return_value=str(self.engine / "strata-flint")),
            mock.patch.object(setup, "start", start),
            mock.patch.object(setup, "SHAPE_ENGINE", {}),
        ]
        with contextlib.ExitStack() as st:
            st.enter_context(contextlib.redirect_stdout(out))
            for p in patches:
                st.enter_context(p)
            rc = setup.install_flint(a, "flint", self.gpu, False, [], None, [], 8080, 32.0, None)
        return rc, out.getvalue()

    def test_own_apex_gguf_is_labelled_apex_and_starts(self):
        start = mock.Mock(return_value=0)
        a = flint_args(gguf_dir=str(self.gguf))
        rc, said = self.run_install(a, start)
        self.assertEqual(rc, 0)
        self.assertIn("size: APEX11-Compact   (third-party APEX quantization)", said)
        cfg_path = self.home / "strata-flint-apex11-compact.json"
        script = self.home / "run-flint-apex11-compact.sh"
        self.assertTrue(cfg_path.is_file())
        self.assertTrue(script.is_file())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["model_name"], "flint-apex11-compact")
        self.assertEqual(cfg["family"], "flint")
        self.assertEqual(cfg["arch"], "flint")
        self.assertEqual(cfg["backend"], "vulkan")
        self.assertEqual(cfg["own_gguf_dir"], str(self.gguf_dir))
        self.assertEqual(cfg["tokenizer"], str(self.tok))
        self.assertEqual(cfg["args"][:2], ["--model", str(self.gguf)])
        self.assertNotIn("--gpu", cfg["args"])
        start.assert_called_once_with(cfg_path, 8080)

    def test_no_start_writes_the_files_and_does_not_start(self):
        start = mock.Mock(return_value=0)
        a = flint_args(gguf_dir=str(self.gguf), no_start=True)
        rc, _ = self.run_install(a, start)
        self.assertEqual(rc, 0)
        self.assertTrue((self.home / "strata-flint-apex11-compact.json").is_file())
        start.assert_not_called()

    def test_apex_build_is_refused_without_a_local_file(self):
        start = mock.Mock(return_value=0)
        a = flint_args(model="APEX11-Compact")
        out = io.StringIO()
        with contextlib.ExitStack() as st, contextlib.redirect_stdout(out):
            st.enter_context(mock.patch.object(setup, "home", return_value=self.home))
            with self.assertRaises(SystemExit) as ctx:
                setup.install_flint(a, "flint", self.gpu, False, [], None, [], 8080, 32.0, None)
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("third-party APEX build, which Strata does not download", out.getvalue())
        start.assert_not_called()


class StartVulkan(unittest.TestCase):
    def test_start_vulkan_skips_vendor_card_checks(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        exe = root / "strata-flint"
        exe.write_bytes(b"exe")
        gguf = root / "Flint-v1.1-APEX-Compact.gguf"
        gguf.write_bytes(b"GGUF")
        cfg_path = root / "strata-flint-apex11-compact.json"
        cfg = {"exe": str(exe), "backend": "vulkan", "args": ["--model", str(gguf), "--ctx", "32768"],
               "model_name": "flint-apex11-compact", "family": "flint", "arch": "flint", "tokenizer": str(root / "tok")}
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        server = mock.Mock(return_value=0)
        out = io.StringIO()
        with contextlib.ExitStack() as st:
            st.enter_context(contextlib.redirect_stdout(out))
            st.enter_context(mock.patch.dict(os.environ, {"STRATA_EXECV": ""}))
            st.enter_context(mock.patch.object(setup, "WIN", False))
            st.enter_context(mock.patch.object(setup.subprocess, "call", server))
            for name in ("gpus", "amd_gpus", "check_gpus", "offer_together", "ensure_engine_for",
                         "old_gpus_opt_in", "engine_runs_on", "split_budget", "split_mmap"):
                st.enter_context(mock.patch.object(setup, name, side_effect=AssertionError("vendor GPU path: " + name)))
            rc = setup.start(cfg_path, None, open_browser=False, yes=True)
        self.assertEqual(rc, 0)
        server.assert_called_once()
        argv = server.call_args.args[0]
        self.assertNotIn("--gpu", argv)
        self.assertEqual(argv[argv.index("--config") + 1], str(cfg_path))
        self.assertEqual(json.loads(cfg_path.read_text(encoding="utf-8"))["exe"], str(exe))


if __name__ == "__main__":
    unittest.main()
