from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JS_TEST = ROOT / "tests" / "test_gui_app.test.mjs"


def test_gui_js_logic_passes_under_node_test() -> None:
    node = shutil.which("node")
    assert node is not None, "node is required to run GUI JS unit tests"
    proc = subprocess.run(  # noqa: S603 - fixed local script under test
        [node, "--test", str(JS_TEST)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
