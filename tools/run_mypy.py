#!/usr/bin/env python

"""
Runs mypy on the Python sources, each example, and the binding stubs.

Each example is checked separately with its directory as the module search
path, so their main.py files don't collide as one top-level module named main.
"""

import os
import subprocess
import sys
from pathlib import Path

# Options for checking the binding stubs
STUB_ARGS = [
    "--warn-unused-ignores",
    # Comparison operators deliberately return constraints instead of bool
    "--disable-error-code",
    "override",
    # Indexing returns a Real for int indices and a RealSubmatrix otherwise
    "--disable-error-code",
    "overload-overlap",
    # bounds() has an overload for each combination of argument types, which is
    # too many for the overlap check
    "--disable-error-code",
    "performance-limit",
    # The bindings have int overloads alongside float ones so ints dispatch
    # without a conversion pass, but type checkers promote int to float
    "--disable-error-code",
    "overload-cannot-match",
    "-p",
    "sleipnir._sleipnir",
]


def run_mypy(name: str, *args: str, mypypath: str | None = None) -> bool:
    """Runs mypy with the given arguments and returns whether it passed."""
    print(f"== mypy {name} ==", flush=True)
    env = dict(os.environ)
    if mypypath is not None:
        env["MYPYPATH"] = mypypath
    result = subprocess.run([sys.executable, "-m", "mypy", *args], check=False, env=env)
    return result.returncode == 0


def main() -> None:
    os.chdir(Path(__file__).resolve().parent.parent)

    success = run_mypy("sources")

    for example in sorted(Path("examples").iterdir()):
        if example.is_dir() and any(example.glob("*.py")):
            success &= run_mypy(example.name, str(example), mypypath=str(example))

    success &= run_mypy("stubs", *STUB_ARGS)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
