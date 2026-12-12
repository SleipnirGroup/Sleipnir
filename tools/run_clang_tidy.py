#!/usr/bin/env python

"""
Runs clang-tidy via ctcache on the C++ sources and headers in the repository.
ctcache skips files whose preprocessed source, clang-tidy config, and arguments
match a previous clean run.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Generated files clang-tidy doesn't check
EXCLUDED_FILES = {Path("python/cpp/docstrings.hpp")}


def write_compile_commands(
    compile_commands_filename: Path, filenames: list[Path], output_dir: Path
) -> list[Path]:
    """
    Writes a compile_commands.json with entries for headers too, and returns the
    files that have a compile command.

    Each header gets the command of the closest source file whose directory or
    include paths contain the header.
    """
    with open(compile_commands_filename) as f:
        compile_commands = json.load(f)

    # Source file of each compile command
    sources: list[Path] = []

    # Maps a directory to the indices of compile commands whose include paths
    # contain it
    dir_to_commands: dict[Path, list[int]] = {}

    for index, entry in enumerate(compile_commands):
        directory = Path(entry["directory"])
        source = (directory / entry["file"]).resolve()
        if "arguments" not in entry:
            entry["arguments"] = shlex.split(entry.pop("command"))
        sources.append(source)

        dirs = {source.parent}
        args = iter(entry["arguments"])
        for arg in args:
            for flag in ("-I", "-isystem"):
                if arg == flag:
                    dirs.add((directory / next(args)).resolve())
                elif arg.startswith(flag):
                    dirs.add((directory / arg[len(flag) :]).resolve())
        for d in dirs:
            dir_to_commands.setdefault(d, []).append(index)

    analyzable_files = []
    header_commands = []
    for filename in filenames:
        header = filename.resolve()
        if header in sources:
            analyzable_files.append(filename)
            continue
        if header.suffix != ".hpp":
            continue

        candidates = [
            index
            for parent in header.parents
            for index in dir_to_commands.get(parent, [])
        ]
        if not candidates:
            continue
        index = min(
            candidates,
            key=lambda i: (-len(os.path.commonpath([header, sources[i]])), i),
        )
        entry = compile_commands[index]
        source = sources[index]

        # Compile the header in place of the source file
        arguments = [entry["arguments"][0], "-x", "c++-header"]
        args = iter(entry["arguments"][1:])
        for arg in args:
            if arg in ("-x", "-o"):
                next(args)
            elif (Path(entry["directory"]) / arg).resolve() == source:
                arguments.append(str(header))
            else:
                arguments.append(arg)

        header_commands.append(
            {
                "directory": entry["directory"],
                "file": str(header),
                "arguments": arguments,
            }
        )
        analyzable_files.append(filename)

    with open(output_dir / "compile_commands.json", "w") as f:
        json.dump(compile_commands + header_commands, f)

    return analyzable_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-p",
        dest="build_dir",
        type=Path,
        default=Path("build"),
        help="directory containing compile_commands.json",
    )
    parser.add_argument(
        "-j",
        dest="jobs",
        type=int,
        default=os.cpu_count(),
        help="number of clang-tidy processes to run in parallel",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="extra compiler argument for clang-tidy (repeatable)",
    )
    args = parser.parse_args()

    filenames = [
        Path(f)
        for f in subprocess.check_output(
            ["git", "ls-files", "*.cpp", "*.hpp"], encoding="utf-8"
        ).split()
        if Path(f) not in EXCLUDED_FILES
    ]

    # ctcache hashes the clang-tidy arguments, so the compile commands go in a
    # fixed directory
    compile_commands_dir = args.build_dir / "clang-tidy"
    compile_commands_dir.mkdir(exist_ok=True)

    # Headers get the compile command of a nearby source file
    filenames = write_compile_commands(
        args.build_dir / "compile_commands.json", filenames, compile_commands_dir
    )

    command = [
        "clang-tidy-cache",
        "clang-tidy",
        "--quiet",
        "-p",
        compile_commands_dir,
        *(f"--extra-arg={arg}" for arg in args.extra_arg),
    ]

    def run(filename: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*command, filename],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
        )

    with ThreadPoolExecutor(args.jobs) as executor:
        results = list(executor.map(run, filenames))

    success = True
    for filename, result in zip(filenames, results):
        if result.returncode != 0 or result.stdout:
            print(f"== clang-tidy {filename} ==\n{result.stdout}", end="")
            success = False

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
