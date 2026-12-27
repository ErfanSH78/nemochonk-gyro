"""Builds the three engine programs from this one source tree into one folder:

    strata-flash-next   Qwen3.8-Flash-Next
    strata-q4-lite      Qwen4 35B
    strata-nemochonk    NemoChonk Nano

    python tools/build_engines.py OUT_DIR --arch 75 [--cuda CUDA_FOLDER] [-j 8] [--only strata-nemochonk]

--arch: 75 = RTX 20, 86 = RTX 30, 89 = RTX 40, 120 = RTX 50. On Windows, run it in the "x64 Native Tools Command Prompt for VS".
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QWEN = ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=ON", "-DSTRATA_Q6K_EXPERTS=ON", "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_OWN_CPU_QUANT=ON"]
# program: (source folder, build folder, options, cmake targets, name of the built program)
PROGRAMS = {
    "strata-nemochonk": ("engine/src/nemochonk", "build-nemochonk", [], ["strata-nemochonk", "nc_unit_test", "nc_seats_test"], "strata-nemochonk"),
    "strata-flash-next": ("engine", "build-flash_next", [*QWEN, "-DSTRATA_GEOMETRY=flash_next"], ["strata"], "strata"),
    "strata-q4-lite": ("engine", "build-q4_lite", [*QWEN, "-DSTRATA_GEOMETRY=q4_lite"], ["strata"], "strata"),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--arch", default="native")
    p.add_argument("--cuda", help="the CUDA toolkit folder (default: the one nvcc in PATH belongs to)")
    p.add_argument("-j", "--jobs", default=str(os.cpu_count()))
    p.add_argument("--only", choices=PROGRAMS)
    a = p.parse_args()
    dot = ".exe" if os.name == "nt" else ""
    cuda = Path(a.cuda) if a.cuda else Path(shutil.which("nvcc") or p.error("nvcc is not in PATH: pass --cuda")).resolve().parents[1]
    a.out.mkdir(parents=True, exist_ok=True)
    for name, (src, build, options, targets, built) in PROGRAMS.items():
        if a.only and name != a.only:
            continue
        subprocess.run(["cmake", "-S", str(ROOT / src), "-B", str(ROOT / build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                        f"-DCMAKE_CUDA_ARCHITECTURES={a.arch}", f"-DCMAKE_CUDA_COMPILER={(cuda / 'bin' / ('nvcc' + dot)).as_posix()}",
                        f"-DCUDAToolkit_ROOT={cuda.as_posix()}", *options], check=True)
        subprocess.run(["cmake", "--build", str(ROOT / build), "-j", a.jobs, "--target", *targets], check=True)
        shutil.copy2(ROOT / build / (built + dot), a.out / (name + dot))
        print("built", a.out / (name + dot), flush=True)


if __name__ == "__main__":
    main()
