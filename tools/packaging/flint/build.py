#!/usr/bin/env python3
"""Build and package the Recursive Flint / Flint v1.1 engine (`strata-flint`, shape `flint`) for release feeds.

Supports Windows/Linux NVIDIA CUDA 12 & 13 (plus DGX Spark linux-aarch64 CUDA 13), Windows/Linux
AMD ROCm/HIP, Windows/Linux Intel oneAPI SYCL, Windows/Linux Vulkan (any device with 64-bit float
shaders; needs glslc), and macOS Apple Metal (macos-arm64). Local only: nothing is uploaded or
signed here. The HIP lane has passed the engine test suite on a Radeon 780M (Linux); the Vulkan
lane has passed it on RADV (Radeon 780M) and llvmpipe (software Vulkan) on Linux, and is a preview
that needs shaderFloat64; other AMD cards and the SYCL, Metal and Windows Vulkan lanes have not
been hardware-tested.

    python tools/packaging/flint/build.py --backend cuda --variant cuda13 --dry-run
    python tools/packaging/flint/build.py --backend cuda --variant cuda12 --platform windows-x86_64 --dry-run
    python tools/packaging/flint/build.py --backend cuda --variant cuda13 --platform linux-aarch64 --dry-run
    python tools/packaging/flint/build.py --backend hip --variant rx9070 --platform linux-x86_64 --dry-run
    python tools/packaging/flint/build.py --backend hip --platform windows-x86_64 --dry-run
    python tools/packaging/flint/build.py --backend sycl --platform linux-x86_64 --dry-run
    python tools/packaging/flint/build.py --backend sycl --platform windows-x86_64 --dry-run
    python tools/packaging/flint/build.py --backend vulkan --platform linux-x86_64 --dry-run
    python tools/packaging/flint/build.py --backend vulkan --platform windows-x86_64 --dry-run
    python tools/packaging/flint/build.py --backend metal --platform macos-arm64 --dry-run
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
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "terminal"))

import binary_deps  # noqa: E402
import engine_version  # noqa: E402

SHAPE = "flint"
PROGRAM = "strata-flint"
MODEL_FAMILY = "flint-v1.1"
BACKENDS = ("cuda", "hip", "sycl", "vulkan", "metal")
PLATFORMS = ("linux-x86_64", "linux-aarch64", "windows-x86_64", "macos-arm64")

# CUDA architectures: the same NVIDIA fleet lists as the other shape engines. The Flint CUDA lane has
# no tensor-core or architecture-specific kernel; sm_86 (RTX 3080) is the validation card.
CUDA_ARCHS = {
    "cuda13": "75;80;86;89;90;120a",
    "cuda12": "70;75;80;86;89;90",
    "spark": "121a",
}
MIN_DRIVER = {"cuda13": "580.65", "cuda12": "575.51"}
TOOLKIT_MAJOR = {"cuda13": "13", "cuda12": "12"}

HIP_ARCHS = "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201"
HIP_VARIANTS = {
    "rx9070": "gfx1200;gfx1201",
    "rx7900": "gfx1100;gfx1101;gfx1102",
    "rx6000": "gfx1030;gfx1031;gfx1032",
    "halo": "gfx1151",
    "gfx1151": "gfx1151",
}
SYCL_TARGETS = "spir64,bmg-g31,bmg-g21"

BUILD_ID_RE = re.compile(r"^[0-9a-f]{12}(-dirty)?\+[a-z0-9.]+-[a-z0-9_-]+$")
ARCH_WORDS = {
    "linux-x86_64": "x86_64",
    "linux-aarch64": "aarch64",
    "windows-x86_64": "win-x86_64",
    "macos-arm64": "macos-arm64",
}


def host_platform() -> str:
    machine = os.uname().machine.lower() if hasattr(os, "uname") else os.environ.get("PROCESSOR_ARCHITECTURE", "").lower()
    arm = machine in ("arm64", "aarch64")
    if sys.platform == "win32":
        return "windows-x86_64"
    if sys.platform == "darwin":
        return "macos-arm64"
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


def manifest_hip_archs(hip_archs: str) -> list[str]:
    return [x.strip() for x in hip_archs.replace(",", ";").split(";") if x.strip()]


def sycl_arch_words(targets: str) -> list[str]:
    out: list[str] = []
    for t in targets.replace(";", ",").split(","):
        t = t.strip()
        if not t:
            continue
        word = "intel-arc" if t == "spir64" else t.replace("intel_gpu_", "").replace("_", "-")
        if word not in out:
            out.append(word)
    return out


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
    if backend == "cuda":
        return "cuda" + (toolkit_version or TOOLKIT_MAJOR[variant])
    if backend == "hip":
        return "rocm" + toolkit_version if toolkit_version else "rocm"
    if backend == "sycl":
        return "oneapi" + toolkit_version if toolkit_version else "oneapi"
    return backend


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
    hip_archs: str = "",
    sycl_targets: str = "",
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
        raise SystemExit(f"unknown backend {backend!r} (one of {', '.join(BACKENDS)})")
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
    if backend == "hip" and variant and not (variant in HIP_VARIANTS and platform.startswith("linux")):
        raise SystemExit("--variant for --backend hip is " + " | ".join(HIP_VARIANTS) + ", on Linux only")
    if backend not in ("cuda", "hip"):
        variant = ""
    elif backend == "cuda" and not variant:
        variant = "cuda13"
    variant = variant or ""
    if backend == "cuda" and variant not in MIN_DRIVER:
        raise SystemExit("--variant must be cuda13 or cuda12")
    if spark and (backend != "cuda" or variant != "cuda13"):
        raise SystemExit("linux-aarch64 is NVIDIA DGX Spark: CUDA 13 only")

    tag = "-".join(x for x in (platform.split("-")[0], backend, variant) if x)
    build = Path(build_dir) if build_dir else repo / f"build-flint-{tag}"
    outdir = Path(out) if out else repo / f"out-flint-{tag}"
    notes: list[str] = []
    manifest_archs: list[str]
    cmake_archs = ""
    toolkit = ""
    build_json: dict

    if backend == "cuda":
        cmake_archs = cuda_archs or CUDA_ARCHS["spark" if spark else variant]
        manifest_archs = manifest_cuda_archs(cmake_archs)
        toolkit = "cuda" + TOOLKIT_MAJOR[variant]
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
    elif backend == "hip":
        cmake_archs = hip_archs or HIP_VARIANTS.get(variant, HIP_ARCHS)
        manifest_archs = manifest_hip_archs(cmake_archs)
        toolkit = "rocm"
        if platform.startswith("linux"):
            notes.append("AMD ROCm/HIP package (engine test suite passed on Radeon 780M; other AMD cards not hardware-validated)")
        else:
            notes.append("AMD ROCm/HIP package (implemented, not hardware-validated on Windows)")
        cfg = [
            "cmake", "-G", "Ninja", "-S", str(src), "-B", str(build),
            *release_flags(platform),
            f"-DFLINT_VERSION={ver}",
            "-DSTRATA_BUILD_FLINT_TESTS=OFF",
            "-DSTRATA_ENABLE_HIP=ON",
            f"-DCMAKE_HIP_ARCHITECTURES={cmake_archs}",
            *list(extra_cmake or []),
        ]
    elif backend == "sycl":
        cmake_archs = sycl_targets or SYCL_TARGETS
        manifest_archs = sycl_arch_words(cmake_archs)
        toolkit = "oneapi"
        notes.append("Intel oneAPI SYCL package (implemented, not hardware-validated)")
        cxx = "icx" if platform.startswith("windows") else "icpx"
        cfg = [
            "cmake", "-G", "Ninja", "-S", str(src), "-B", str(build),
            *release_flags(platform),
            f"-DFLINT_VERSION={ver}",
            "-DSTRATA_BUILD_FLINT_TESTS=OFF",
            "-DCMAKE_C_COMPILER=icx",
            f"-DCMAKE_CXX_COMPILER={cxx}",
            "-DSTRATA_ENABLE_SYCL=ON",
            f"-DSTRATA_SYCL_AOT={cmake_archs}",
            *list(extra_cmake or []),
        ]
    elif backend == "vulkan":
        manifest_archs = ["vulkan"]                    # any Vulkan device with shaderFloat64; no vendor- or arch-specific code
        toolkit = "vulkan-sdk"
        notes.append("Vulkan package (engine test suite passed on RADV Radeon 780M and llvmpipe on Linux; other devices, "
                     "and Windows, not hardware-validated; needs shaderFloat64)")
        cfg = [
            "cmake", "-G", "Ninja", "-S", str(src), "-B", str(build),
            *release_flags(platform),
            f"-DFLINT_VERSION={ver}",
            "-DSTRATA_BUILD_FLINT_TESTS=OFF",
            "-DSTRATA_ENABLE_VULKAN=ON",
            *list(extra_cmake or []),
        ]
    else:  # metal
        manifest_archs = ["apple-gpu"]
        toolkit = "xcode-clt"
        notes.append("Apple Metal package (implemented, not compiled or hardware-validated)")
        cfg = [
            "cmake", "-G", "Ninja", "-S", str(src), "-B", str(build),
            *release_flags(platform),
            f"-DFLINT_VERSION={ver}",
            "-DSTRATA_BUILD_FLINT_TESTS=OFF",
            "-DSTRATA_ENABLE_METAL=ON",
            *list(extra_cmake or []),
        ]

    tgt = target or PROGRAM
    build_cmd = ["cmake", "--build", str(build), "--target", tgt, "-j", str(jobs or os.cpu_count() or 4)]
    commit = commit or source_commit(repo)
    build_id = make_build_id(commit, platform, backend, variant, toolkit_version)

    package_cmd = [sys.executable, str(PACK / "package_engine.py"), "--src", "<stage>", "--backend", backend, "--version", ver, "--out", str(outdir)]
    for a in manifest_archs:
        package_cmd += ["--arch", a]
    if backend == "cuda":
        package_cmd += ["--min-driver", f"nvidia={MIN_DRIVER[variant]}"]
    if variant:
        package_cmd += ["--variant", variant]
    package_cmd += ["--platform", platform, "--build-id", build_id, "--shape", SHAPE, "--entrypoint", exe, "--include", "licenses/*"]
    if backend == "metal":
        package_cmd += ["--include", "*.metal", "--no-picture-reader"]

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
        min_driver=({"nvidia": MIN_DRIVER[variant]} if backend == "cuda" else {}),
        build_id=build_id,
        commit=commit,
        target=tgt,
        source_dir=str(src),
        build_json=build_json,
        notes=notes,
        spark=spark,
        version_line_prefix=f"{PROGRAM} {ver}",
    )


ENV_SCRIPTS: list[str] = []


def sh(cmd: list[str], *, vcvars: str | None = None, env: dict | None = None, cwd: Path | None = None) -> None:
    if vcvars:
        line = 'call "{}" >nul && '.format(str(vcvars).replace("/", "\\")) + "".join('call "{}" --force >nul && '.format(s.replace("/", "\\")) for s in ENV_SCRIPTS) + subprocess.list2cmdline(cmd)
        print("+", line, flush=True)
        subprocess.run('cmd /d /s /c "' + line + '"', check=True, cwd=cwd, env=env)
    else:
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=cwd, env=env)


def check_toolkit(plan: Plan, args) -> None:
    backend, version = plan["backend"], ""
    if backend == "cuda":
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
    elif backend == "hip":
        info = Path(args.rocm or os.environ.get("ROCM_PATH") or "/opt/rocm") / ".info" / "version"
        version = info.read_text(encoding="utf-8").strip().split("-")[0] if info.is_file() else ""
    elif backend == "sycl":
        exe = shutil.which("icpx") or shutil.which("icx")
        if not exe and plan["platform"].startswith("windows"):
            root = Path(args.oneapi or os.environ.get("ONEAPI_ROOT") or "")
            candidate = root / "compiler" / "latest" / "bin" / "icx.exe"
            if candidate.is_file():
                exe = str(candidate)
        if exe:
            got = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout
            version = next((w for w in got.replace(",", " ").split() if w[:1].isdigit() and "." in w), "")
        if not version:
            version = getattr(args, "toolkit_version", "") or ""
    elif backend == "vulkan":
        exe = shutil.which("glslc")
        if not exe and plan["platform"].startswith("windows"):
            sdk = Path(os.environ.get("VULKAN_SDK") or "")
            if str(sdk) not in ("", ".") and (sdk / "Bin" / "glslc.exe").is_file():
                exe = str(sdk / "Bin" / "glslc.exe")
        if not exe:
            raise SystemExit("build.py: a Vulkan build needs glslc (the Vulkan SDK's shader compiler) on PATH"
                             + ("; install the Vulkan SDK or set VULKAN_SDK" if plan["platform"].startswith("windows") else ""))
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
    if plan["backend"] == "metal":
        metal = REPO / "engine" / "src" / "flint" / "metal" / "flint_kernels.metal"
        if metal.is_file():
            shutil.copy2(metal, stage / "flint_kernels.metal")
        if os.name != "nt":
            os.chmod(stage / plan["program"], 0o755)


def stage_windows_hip_runtime(rocm_bin: Path, stage: Path) -> None:
    """Put the HIP runtime (amdhip64_*.dll) and the compiler library it loads by name (amd_comgr*.dll) beside
    the program, with every DLL they import from the same ROCm folder. Windows searches the program's folder
    before System32, where an AMD driver may keep another amdhip64_7.dll, and a clean PC has no ROCm folder
    on PATH."""
    roots = sorted({p.name for pat in ("amdhip64_*.dll", "amd_comgr*.dll") for p in rocm_bin.glob(pat) if p.is_file()})
    if not roots:
        raise SystemExit(f"build.py: no amdhip64_*.dll / amd_comgr*.dll in {rocm_bin}")
    on_disk = {p.name.lower(): p for p in rocm_bin.glob("*.dll") if p.is_file()}
    todo, seen = list(roots), set()
    while todo:
        name = todo.pop(0)
        low = name.lower()
        if low in seen or low not in on_disk:
            continue
        seen.add(low)
        shutil.copy2(on_disk[low], stage / on_disk[low].name)
        for dep in binary_deps.pe_imports(on_disk[low]):
            if dep.lower() not in seen:
                todo.append(dep)


def version_line(stage: Path, plan: Plan, extra_path: list[Path] | None = None) -> str:
    env = dict(os.environ)
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = str(stage) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    elif plan["platform"].startswith("windows"):
        dirs = [stage] + [d for d in (extra_path or []) if d.is_dir()]
        env["PATH"] = os.pathsep.join(str(d) for d in dirs) + os.pathsep + env.get("PATH", "")
    out = subprocess.run([str(stage / plan["program"]), "--version"], capture_output=True, text=True, timeout=60, env=env, cwd=stage)
    return (out.stdout.strip().splitlines() or [""])[0]


def execute(plan: Plan, args) -> int:
    check_toolkit(plan, args)
    plat, backend = plan["platform"], plan["backend"]
    vcvars = args.vcvars or None
    if plat.startswith("windows") and backend == "sycl":
        setvars = Path(args.oneapi or os.environ.get("ONEAPI_ROOT") or "") / "setvars.bat"
        if not vcvars or not setvars.is_file():
            raise SystemExit("a Windows SYCL build needs --vcvars and --oneapi <folder with setvars.bat>")
        ENV_SCRIPTS.append(str(setvars))
    if plat.startswith("windows") and backend == "cuda":
        want = "13_0" if plan["variant"] == "cuda13" else "12_9"
        root = args.cuda_root or os.environ.get(f"CUDA_PATH_V{want}") or f"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v{want.replace('_', '.')}"
        if not (Path(root) / "bin" / "nvcc.exe").is_file():
            raise SystemExit(f"no nvcc.exe in {root}: install CUDA {plan['variant']} or pass --cuda-root")
        os.environ["CUDA_PATH"] = root
        os.environ["PATH"] = str(Path(root) / "bin") + os.pathsep + os.environ.get("PATH", "")
        plan["configure"] += [f"-DCMAKE_CUDA_COMPILER={Path(root).as_posix()}/bin/nvcc.exe", f"-DCUDAToolkit_ROOT={Path(root).as_posix()}"]
    runtime_path: list[Path] = []
    if backend == "hip":
        rocm = Path(args.rocm or os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or "/opt/rocm")
        for key in ("HIP_PATH", "ROCM_PATH"):
            os.environ[key] = str(rocm)
        plan["configure"] += [f"-DCMAKE_PREFIX_PATH={rocm.as_posix()}"]
        runtime_path.append(rocm / "bin")
        if plat.startswith("windows"):
            os.environ.setdefault("HIP_PLATFORM", "amd")
            clang = rocm / "lib" / "llvm" / "bin" / "clang++.exe"
            device_libs = rocm / "lib" / "llvm" / "amdgcn" / "bitcode"
            plan["configure"] += [
                f"-DCMAKE_CXX_COMPILER={clang.as_posix()}",
                f"-DCMAKE_HIP_COMPILER={clang.as_posix()}",
                f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm.as_posix()}",
                f"-DCMAKE_HIP_FLAGS=--rocm-device-lib-path={device_libs.as_posix()}",
            ]
            os.environ["PATH"] = str(rocm / "bin") + os.pathsep + os.environ.get("PATH", "")
    elif backend == "sycl" and plat.startswith("windows"):
        oneapi = Path(args.oneapi or os.environ.get("ONEAPI_ROOT") or "")
        runtime_path += [oneapi / sub / "latest" / "bin" for sub in ("compiler", "tcm", "umf", "ocloc")]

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
            if backend == "cuda":
                libsearch = [os.environ.get("CUDA_HOME", "/usr/local/cuda") + "/lib64"]
                extra = ["--also", "libcublasLt.so*"]
            elif backend == "hip":
                rocm = os.environ.get("ROCM_PATH") or "/opt/rocm"
                libsearch = [os.path.join(rocm, d) for d in ("lib", "lib64", "lib/rocm_sysdeps/lib") if os.path.isdir(os.path.join(rocm, d))]
                extra = []
            elif backend == "vulkan":
                libsearch, extra = [], []      # libvulkan.so.1 is the driver's loader (recorded in SYSTEM-LIBS), nothing is bundled
            else:
                oneapi_root = Path(args.oneapi or os.environ.get("ONEAPI_ROOT") or "/opt/intel/oneapi")
                libsearch = [str(oneapi_root / sub) for sub in ("compiler/latest/lib", "tcm/latest/lib", "umf/latest/lib", "mkl/latest/lib") if (oneapi_root / sub).is_dir()]
                extra = ["--also", "libur_adapter_level_zero*.so*", "--also", "libur_adapter_opencl*.so*", "--bundle-system", "libz.so.1"]
            cmd = [sys.executable, str(PACK / "collect_libs.py"), "--binary", str(exe), "--out", str(stage)] + [x for d in libsearch for x in ("--search", d)]
            cmd += extra
            sh(cmd)
            if backend in ("hip", "sycl"):
                patchelf = shutil.which("patchelf")
                if not patchelf:
                    raise SystemExit("build.py: patchelf is not on PATH (a Linux HIP/SYCL package needs $ORIGIN RUNPATH on the program and its bundled libraries)")
                for f in sorted(stage.iterdir()):
                    if f.is_file() and not f.is_symlink() and (f.name == plan["program"] or ".so" in f.name):
                        sh([patchelf, "--set-rpath", "$ORIGIN", str(f)])
        elif plat.startswith("windows") and backend == "sycl":
            sbin = Path(args.oneapi or os.environ.get("ONEAPI_ROOT") or "") / "compiler" / "latest" / "bin"
            for pattern in ("ur_*.dll", "umf*.dll"):
                for dll in sorted(sbin.glob(pattern)):
                    if dll.stem.lower().endswith("d"):
                        continue
                    shutil.copy2(dll, stage / dll.name)
        elif plat.startswith("windows") and backend == "hip":
            stage_windows_hip_runtime(Path(os.environ["ROCM_PATH"]) / "bin", stage)
        first = version_line(stage, plan, runtime_path)
        words = first.split()
        if len(words) < 2 or words[0] != PROGRAM or words[1] != plan["version"]:
            print(f"build.py: `{plan['program']} --version` said {first!r}, expected '{plan['version_line_prefix']} ...'", file=sys.stderr)
            return 1
        print("build.py:", first)
        out.mkdir(parents=True, exist_ok=True)
        cmd = [str(stage) if x == "<stage>" else x for x in plan["package"]]
        search: list[str] = []
        if plat.startswith("windows"):
            if backend == "cuda":
                root = os.environ["CUDA_PATH"]
                search += ["--search", str(Path(root) / "bin"), "--search", str(Path(root) / "bin" / "x64")]
            elif backend == "hip":
                search += ["--search", str(Path(os.environ["ROCM_PATH"]) / "bin")]
            elif backend == "sycl":
                oneapi = Path(args.oneapi or os.environ.get("ONEAPI_ROOT") or "")
                sbin = oneapi / "compiler" / "latest" / "bin"
                search += ["--search", str(sbin), "--search", str(oneapi / "tcm" / "latest" / "bin"),
                           "--search", str(oneapi / "umf" / "latest" / "bin")]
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
    ap.add_argument("--variant", default=None, choices=tuple(MIN_DRIVER) + tuple(HIP_VARIANTS))
    ap.add_argument("--version", default="")
    ap.add_argument("--cuda-archs", default="")
    ap.add_argument("--hip-archs", default="")
    ap.add_argument("--sycl-targets", default="")
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--vcvars", default="")
    ap.add_argument("--cuda-root", default="")
    ap.add_argument("--rocm", default="")
    ap.add_argument("--oneapi", default=os.environ.get("ONEAPI_ROOT") or "")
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
        hip_archs=a.hip_archs,
        sycl_targets=a.sycl_targets,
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
