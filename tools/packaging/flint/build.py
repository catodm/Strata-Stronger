#!/usr/bin/env python3
"""Build and package the Recursive Flint / Flint v1.1 engine (`strata-flint`, shape `flint`) for release feeds.

CUDA only in this release: Windows/Linux x86_64 CUDA 12 and 13, and linux-aarch64 (DGX Spark) CUDA 13.
Local only: nothing is uploaded or signed here.

    python tools/packaging/flint/build.py --backend cuda --variant cuda13 --dry-run
    python tools/packaging/flint/build.py --backend cuda --variant cuda12 --platform windows-x86_64 --dry-run
    python tools/packaging/flint/build.py --backend cuda --variant cuda13 --platform linux-aarch64 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PACK = REPO / "tools" / "packaging"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "terminal"))

import engine_version  # noqa: E402

SHAPE = "flint"
PROGRAM = "strata-flint"
MODEL_FAMILY = "flint-v1.1"
BACKENDS = ("cuda",)
PLATFORMS = ("linux-x86_64", "linux-aarch64", "windows-x86_64")

# CUDA architectures: the same NVIDIA fleet lists as the other shape engines. The Flint CUDA lane has
# no tensor-core or architecture-specific kernel; sm_86 (RTX 3080) is the validation card.
CUDA_ARCHS = {
    "cuda13": "75;80;86;89;90;120a",
    "cuda12": "70;75;80;86;89;90",
    "spark": "121a",
}
MIN_DRIVER = {"cuda13": "580.65", "cuda12": "575.51"}
TOOLKIT_MAJOR = {"cuda13": "13", "cuda12": "12"}

BUILD_ID_RE = re.compile(r"^[0-9a-f]{12}(-dirty)?\+[a-z0-9.]+-[a-z0-9_-]+$")
ARCH_WORDS = {
    "linux-x86_64": "x86_64",
    "linux-aarch64": "aarch64",
    "windows-x86_64": "win-x86_64",
}


def host_platform() -> str:
    machine = os.uname().machine.lower() if hasattr(os, "uname") else os.environ.get("PROCESSOR_ARCHITECTURE", "").lower()
    arm = machine in ("arm64", "aarch64")
    if sys.platform == "win32":
        return "windows-x86_64"
    if sys.platform == "darwin":
        raise SystemExit("strata-flint has no macOS Metal engine in this release")
    return "linux-aarch64" if arm else "linux-x86_64"


def manifest_cuda_archs(cmake_archs: str) -> list[str]:
    nums: list[str] = []
    for item in cmake_archs.replace(",", ";").split(";"):
        digits = ""
        for ch in item.strip():
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits and digits not in nums:
            nums.append(digits)
    if not nums:
        raise SystemExit(f"no CUDA architecture in {cmake_archs!r}")
    return [f"sm_{n}" for n in nums] + [f"compute_{max(nums, key=int)}"]


def archive_commit(repo: Path) -> str:
    vals = [os.environ.get("STRATA_COMMIT", "")]
    if (Path(repo) / "BUILD_ID").is_file():
        vals.append((Path(repo) / "BUILD_ID").read_text(encoding="utf-8", errors="replace"))
    for v in vals:
        v = v.strip()[:12]
        if re.fullmatch(r"[0-9a-f]{12}", v):
            return v
    return "0" * 12


def source_commit(repo: Path) -> str:
    try:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=30).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{12}", sha):
            return archive_commit(repo)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "engine/src/flint", "tools/packaging/flint", "terminal/strata_control"],
                               capture_output=True, text=True, timeout=60).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return archive_commit(repo)


def toolchain_word(backend: str, variant: str, toolkit_version: str = "") -> str:
    return "cuda" + (toolkit_version or TOOLKIT_MAJOR[variant])


def make_build_id(commit: str, platform: str, backend: str, variant: str, toolkit_version: str = "") -> str:
    return f"{commit}+{toolchain_word(backend, variant, toolkit_version)}-{ARCH_WORDS[platform]}"


def release_flags(platform: str) -> list[str]:
    flags = ["-DCMAKE_BUILD_TYPE=Release"]
    if platform.startswith("linux"):
        flags += [
            "-DCMAKE_BUILD_RPATH=$ORIGIN",
            "-DCMAKE_INSTALL_RPATH=$ORIGIN",
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_SKIP_BUILD_RPATH=OFF",
        ]
    return flags


class Plan(dict):
    """Pure build plan data: nothing here starts a process."""


def finalize_build_id(plan: "Plan", toolkit_version: str) -> None:
    bid = make_build_id(plan["commit"], plan["platform"], plan["backend"], plan["variant"], toolkit_version)
    plan["build_id"] = bid
    plan["build_json"]["build_id"] = bid
    pk = plan["package"]
    pk[pk.index("--build-id") + 1] = bid


def make_plan(
    *,
    backend: str,
    platform: str | None = None,
    variant: str | None = None,
    cuda_archs: str = "",
    extra_cmake: list[str] | None = None,
    build_dir: Path | None = None,
    out: Path | None = None,
    repo: Path | None = None,
    version: str | None = None,
    commit: str | None = None,
    toolkit_version: str = "",
    target: str | None = None,
    jobs: int | None = None,
) -> Plan:
    repo = Path(repo or REPO)
    platform = platform or host_platform()
    if platform not in PLATFORMS:
        raise SystemExit(f"unknown platform {platform!r} (one of {', '.join(PLATFORMS)})")
    if backend not in BACKENDS:
        raise SystemExit(f"unknown backend {backend!r} (one of {', '.join(BACKENDS)}); Recursive Flint v1.1 ships a CUDA engine only in this release")
    from strata_control import targets
    ok, why = targets.backend_supported(backend, platform)
    if not ok:
        raise SystemExit(why)
    ver = engine_version.engine_version(repo)
    if version and version != ver:
        raise SystemExit(f"--version {version} does not match engine/CMakeLists.txt version {ver}")
    src = repo / "engine" / "src" / "flint"
    exe = PROGRAM + (".exe" if platform.startswith("windows") else "")
    spark = platform == "linux-aarch64"
    variant = variant or "cuda13"
    if variant not in MIN_DRIVER:
        raise SystemExit("--variant must be cuda13 or cuda12")
    if spark and variant != "cuda13":
        raise SystemExit("linux-aarch64 is NVIDIA DGX Spark: CUDA 13 only")

    tag = "-".join(x for x in (platform.split("-")[0], backend, variant) if x)
    build = Path(build_dir) if build_dir else repo / f"build-flint-{tag}"
    outdir = Path(out) if out else repo / f"out-flint-{tag}"
    cmake_archs = cuda_archs or CUDA_ARCHS["spark" if spark else variant]
    manifest_archs = manifest_cuda_archs(cmake_archs)
    toolkit = "cuda" + TOOLKIT_MAJOR[variant]
    notes: list[str] = []
    if variant == "cuda12":
        notes.append("CUDA 12 Volta/Turing/Ampere/Ada/Hopper package")

    cfg = [
        "cmake", "-G", "Ninja", "-S", str(src), "-B", str(build),
        *release_flags(platform),
        f"-DFLINT_VERSION={ver}",
        "-DSTRATA_BUILD_FLINT_TESTS=OFF",
        "-DSTRATA_ENABLE_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={cmake_archs}",
        *list(extra_cmake or []),
    ]
    tgt = target or PROGRAM
    build_cmd = ["cmake", "--build", str(build), "--target", tgt, "-j", str(jobs or os.cpu_count() or 4)]
    commit = commit or source_commit(repo)
    build_id = make_build_id(commit, platform, backend, variant, toolkit_version)

    package_cmd = [sys.executable, str(PACK / "package_engine.py"), "--src", "<stage>", "--backend", backend, "--version", ver, "--out", str(outdir)]
    for a in manifest_archs:
        package_cmd += ["--arch", a]
    package_cmd += ["--min-driver", f"nvidia={MIN_DRIVER[variant]}"]
    package_cmd += ["--variant", variant, "--platform", platform, "--build-id", build_id, "--shape", SHAPE, "--entrypoint", exe, "--include", "licenses/*"]

    build_json = {
        "version": ver,
        "source": "tools/packaging/flint/build.py",
        "backend": backend,
        "variant": variant,
        "shape": SHAPE,
        "platform": platform,
        "archs": cmake_archs,
        "manifest_archs": manifest_archs,
        "build_id": build_id,
        "model_family": MODEL_FAMILY,
        "toolkit": toolkit,
        "commit": commit,
    }
    return Plan(
        version=ver,
        platform=platform,
        backend=backend,
        variant=variant,
        program=exe,
        build_dir=str(build),
        out=str(outdir),
        configure=cfg,
        build=build_cmd,
        package=package_cmd,
        manifest_archs=manifest_archs,
        cmake_archs=cmake_archs,
        min_driver={"nvidia": MIN_DRIVER[variant]},
        build_id=build_id,
        commit=commit,
        target=tgt,
        source_dir=str(src),
        build_json=build_json,
        notes=notes,
        spark=spark,
        version_line_prefix=f"{PROGRAM} {ver}",
    )


def sh(cmd: list[str], *, vcvars: str | None = None, env: dict | None = None, cwd: Path | None = None) -> None:
    if vcvars:
        line = 'call "{}" >nul && '.format(str(vcvars).replace("/", "\\")) + subprocess.list2cmdline(cmd)
        print("+", line, flush=True)
        subprocess.run('cmd /d /s /c "' + line + '"', check=True, cwd=cwd, env=env)
    else:
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=cwd, env=env)


def check_toolkit(plan: Plan, args) -> None:
    version = ""
    if plan["platform"].startswith("windows"):
        root = args.cuda_root or os.environ.get("CUDA_PATH_V" + ("13_0" if plan["variant"] == "cuda13" else "12_9")) or ""
        tail = Path(root).name.lstrip("vV") if root else ""
        version = tail if tail[:1].isdigit() else ""
    else:
        got = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout
        version = next((w for w in got.replace(",", " ").split() if w[:1].isdigit() and "." in w), "")
        want = TOOLKIT_MAJOR[plan["variant"]]
        if not version.startswith(want + "."):
            raise SystemExit(f"build.py: {plan['variant']} needs CUDA {want}; nvcc reported {version or 'nothing'}")
    finalize_build_id(plan, version)


def find_exe(build: Path, name: str) -> Path | None:
    for p in (build / name, *build.rglob(name)):
        if p.is_file():
            return p
    return None


def stage_files(plan: Plan, stage: Path, exe: Path) -> None:
    shutil.copy2(exe, stage / plan["program"])
    (stage / "BUILD.json").write_text(json.dumps(plan["build_json"]) + "\n", encoding="utf-8")
    (stage / "licenses").mkdir(exist_ok=True)
    for src, name in ((REPO / "LICENSE", "LICENSE-strata.txt"), (HERE / "NOTICE-flint.txt", "NOTICE-flint.txt")):
        if src.is_file():
            shutil.copy2(src, stage / "licenses" / name)


def version_line(stage: Path, plan: Plan) -> str:
    env = dict(os.environ)
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = str(stage) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    out = subprocess.run([str(stage / plan["program"]), "--version"], capture_output=True, text=True, timeout=60, env=env, cwd=stage)
    return (out.stdout.strip().splitlines() or [""])[0]


def execute(plan: Plan, args) -> int:
    check_toolkit(plan, args)
    plat, backend = plan["platform"], plan["backend"]
    vcvars = args.vcvars or None
    if plat.startswith("windows"):
        want = "13_0" if plan["variant"] == "cuda13" else "12_9"
        root = args.cuda_root or os.environ.get(f"CUDA_PATH_V{want}") or f"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v{want.replace('_', '.')}"
        if not (Path(root) / "bin" / "nvcc.exe").is_file():
            raise SystemExit(f"no nvcc.exe in {root}: install CUDA {plan['variant']} or pass --cuda-root")
        os.environ["CUDA_PATH"] = root
        os.environ["PATH"] = str(Path(root) / "bin") + os.pathsep + os.environ.get("PATH", "")
        plan["configure"] += [f"-DCMAKE_CUDA_COMPILER={Path(root).as_posix()}/bin/nvcc.exe", f"-DCUDAToolkit_ROOT={Path(root).as_posix()}"]

    build = Path(plan["build_dir"])
    out = Path(plan["out"])
    sh(plan["configure"], vcvars=vcvars)
    sh(plan["build"], vcvars=vcvars)
    exe = find_exe(build, plan["program"]) or find_exe(build, plan["target"] + (".exe" if plat.startswith("windows") else ""))
    if exe is None or not exe.is_file():
        print(f"build.py: {plan['program']} was not built in {build}", file=sys.stderr)
        return 1

    stage = Path(tempfile.mkdtemp(prefix="strata-flint-stage-"))
    try:
        stage_files(plan, stage, exe)
        if plat.startswith("linux"):
            libsearch = [os.environ.get("CUDA_HOME", "/usr/local/cuda") + "/lib64"]
            cmd = [sys.executable, str(PACK / "collect_libs.py"), "--binary", str(exe), "--out", str(stage)] + [x for d in libsearch for x in ("--search", d)]
            cmd += ["--also", "libcublasLt.so*"]
            sh(cmd)
        first = version_line(stage, plan)
        words = first.split()
        if len(words) < 2 or words[0] != PROGRAM or words[1] != plan["version"]:
            print(f"build.py: `{plan['program']} --version` said {first!r}, expected '{plan['version_line_prefix']} ...'", file=sys.stderr)
            return 1
        print("build.py:", first)
        out.mkdir(parents=True, exist_ok=True)
        cmd = [str(stage) if x == "<stage>" else str(x) for x in plan["package"]]
        search: list[str] = []
        if plat.startswith("windows"):
            root = os.environ["CUDA_PATH"]
            search += ["--search", str(Path(root) / "bin"), "--search", str(Path(root) / "bin" / "x64")]
            if vcvars:
                vc = Path(vcvars).resolve().parents[2]
                found = sorted((vc / "Redist" / "MSVC").glob("*/x64/Microsoft.VC*.CRT"))
                if found:
                    search += ["--search", str(found[-1])]
        sh(cmd + search)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    for folder in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith(".")):
        sh([sys.executable, str(HERE / "verify_pkg.py"), str(folder)])
    print("built:", out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=BACKENDS, required=True)
    ap.add_argument("--platform", default=None)
    ap.add_argument("--variant", default=None, choices=tuple(MIN_DRIVER))
    ap.add_argument("--version", default="")
    ap.add_argument("--cuda-archs", default="")
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--vcvars", default="")
    ap.add_argument("--cuda-root", default="")
    ap.add_argument("--extra-cmake", default="")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--toolkit-version", default="")
    ap.add_argument("--cmake-target", default=None)
    ap.add_argument("--repo", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    plan = make_plan(
        backend=a.backend,
        platform=a.platform,
        variant=a.variant,
        cuda_archs=a.cuda_archs,
        extra_cmake=a.extra_cmake.split(),
        build_dir=a.build_dir,
        out=a.out,
        version=a.version or None,
        repo=a.repo,
        commit=a.commit,
        toolkit_version=a.toolkit_version,
        target=a.cmake_target,
        jobs=a.jobs,
    )
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return 0
    return execute(plan, a)


if __name__ == "__main__":
    raise SystemExit(main())
