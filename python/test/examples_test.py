import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "main",
    sorted((Path(__file__).parents[2] / "examples").glob("*/main.py")),
    ids=lambda main: main.parent.name,
)
def test_example(main: Path) -> None:
    # The Agg backend makes plt.show() return instead of opening windows
    subprocess.run(
        [sys.executable, main],
        check=True,
        env=os.environ | {"MPLBACKEND": "Agg", "PYTHONUTF8": "1"},
    )
