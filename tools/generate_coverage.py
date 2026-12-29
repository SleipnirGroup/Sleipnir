#!/usr/bin/env python

"""
Generates merged coverage of CMake target executables with llvm-cov (Clang) or
gcovr (GCC).
"""

import argparse
import os
import re
import subprocess
from pathlib import Path

BUILD_DIR = Path("build-coverage")
IGNORE_REGEX = "_deps/|test/"

CXX_COMPILERS = {"clang": "clang++", "gcc": "g++"}


def parse_compiler(compiler: str) -> tuple[str, str]:
    """
    Splits a compiler name like "clang-23" into its family ("clang") and version
    suffix ("-23", or empty if there isn't one).
    """
    match = re.fullmatch(r"(clang|gcc)(-\d+)?", compiler)
    if not match:
        raise argparse.ArgumentTypeError(
            f"expected clang or gcc with an optional version suffix, got '{compiler}'"
        )
    return match[1], match[2] or ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="CMake target executables to run",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="name used for merged coverage output files",
    )
    parser.add_argument(
        "--compiler",
        type=parse_compiler,
        default="clang",
        help="compiler to build with, optionally versioned (e.g., clang-23 or "
        "gcc-14); coverage tools with the same version are used; gcc requires "
        "gcovr (default: %(default)s)",
    )
    args = parser.parse_args()
    family, suffix = args.compiler

    # Build executables. Configure from scratch so switching compilers doesn't
    # discard the cache entries below.
    subprocess.run(
        [
            "cmake",
            "--fresh",
            "-B",
            BUILD_DIR,
            "-S",
            ".",
            "-DCMAKE_BUILD_TYPE=Coverage",
            f"-DCMAKE_C_COMPILER={family}{suffix}",
            f"-DCMAKE_CXX_COMPILER={CXX_COMPILERS[family]}{suffix}",
            "-DCMAKE_C_COMPILER_LAUNCHER=sccache",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=sccache",
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            BUILD_DIR,
            "--target",
            *args.inputs,
            "--parallel",
            str(os.cpu_count()),
        ],
        check=True,
    )

    if family == "clang":
        generate_llvm_cov_reports(args.inputs, args.output, suffix)
    else:
        generate_gcovr_reports(args.inputs, args.output, suffix)


def generate_llvm_cov_reports(inputs: list[str], output: str, suffix: str) -> None:
    # Run executables, each writing its own raw profile
    profraws = []
    for target in inputs:
        profraw = f"{target}.profraw"
        subprocess.run(
            [f"./{target}"],
            cwd=BUILD_DIR,
            env=os.environ | {"LLVM_PROFILE_FILE": profraw},
            stdout=subprocess.DEVNULL,
            check=True,
        )
        profraws.append(profraw)

    # Merge raw profiles
    profdata = f"{output}.profdata"
    subprocess.run(
        [f"llvm-profdata{suffix}", "merge", "-sparse", *profraws, "-o", profdata],
        cwd=BUILD_DIR,
        check=True,
    )

    # Prepare arguments for llvm-cov. llvm-cov takes the first executable
    # positionally and the rest via -object.
    objects = [f"./{inputs[0]}"]
    for target in inputs[1:]:
        objects += ["-object", f"./{target}"]
    cov_args = [
        f"-ignore-filename-regex={IGNORE_REGEX}",
        *objects,
        f"-instr-profile={profdata}",
    ]

    # Generate reports
    with open(BUILD_DIR / f"coverage-line-by-line-{output}.html", "w") as f:
        subprocess.run(
            [f"llvm-cov{suffix}", "show", *cov_args, "-format=html"],
            cwd=BUILD_DIR,
            stdout=f,
            check=True,
        )
    with open(BUILD_DIR / f"coverage-report-{output}.txt", "w") as f:
        subprocess.run(
            [f"llvm-cov{suffix}", "report", *cov_args],
            cwd=BUILD_DIR,
            stdout=f,
            check=True,
        )


def generate_gcovr_reports(inputs: list[str], output: str, suffix: str) -> None:
    # gcov counters accumulate across runs, so remove those from previous runs
    for gcda in BUILD_DIR.rglob("*.gcda"):
        gcda.unlink()

    # Run executables, each adding to the shared gcov counters
    for target in inputs:
        subprocess.run(
            [f"./{target}"], cwd=BUILD_DIR, stdout=subprocess.DEVNULL, check=True
        )

    # Generate reports
    subprocess.run(
        [
            "gcovr",
            "--gcov-executable",
            f"gcov{suffix}",
            "--root",
            ".",
            f"--exclude=.*({IGNORE_REGEX})",
            # Catch2's -ffile-prefix-map makes its sources look like they're
            # in the build directory
            f"--exclude={BUILD_DIR}/",
            "--html-details",
            BUILD_DIR / f"coverage-line-by-line-{output}.html",
            "--html-single-page",
            "--txt",
            BUILD_DIR / f"coverage-report-{output}.txt",
            "-j",
            str(os.cpu_count()),
            BUILD_DIR,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
