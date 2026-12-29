"""What `sweep_target.py` keeps of a target dir, on made-up units in each layout Cargo has had."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("sweep_target.py")
LIVE, SCRIPT_RUN, STALE = ("0123456789abcdef", "123456789abcdef0", "23456789abcdef01")


def swept(units, messages):
    """The `units` (paths under the target dir, each a file in its unit) that a sweep after `messages` leaves."""
    with tempfile.TemporaryDirectory() as root:
        for unit in units:
            path = Path(root, unit)
            path.parent.mkdir(parents=True)
            path.write_text("x")
        lines = "\n".join(json.dumps(message(root)) for message in messages)
        subprocess.run(
            [sys.executable, SCRIPT, root],
            input=lines,
            text=True,
            check=True,
            capture_output=True,
        )
        return [unit for unit in units if Path(root, unit).exists()]


def artifact(file):
    return lambda root: {
        "reason": "compiler-artifact",
        "package_id": "registry+x#a@1.0.0",
        "target": {"name": "a"},
        "filenames": [f"{root}/{file}"],
        "executable": None,
    }


def script_run(out_dir):
    return lambda root: {
        "reason": "build-script-executed",
        "out_dir": f"{root}/{out_dir}",
        "linked_paths": [],
    }


class Sweep(unittest.TestCase):
    def check(self, lib, out, stale):
        out_dir = str(Path(out).parent)
        kept = swept([lib, out, stale], [artifact(lib), script_run(out_dir)])
        self.assertEqual(kept, [lib, out])

    def test_artifacts_in_a_units_out_dir_are_live(self):
        self.check(
            f"build/a/{LIVE}/out/liba-{LIVE}.rlib",
            f"build/a/{SCRIPT_RUN}/out/made.rs",
            f"build/a/{STALE}/out/liba-{STALE}.rlib",
        )

    def test_artifacts_beside_the_units_are_live(self):
        self.check(
            f"deps/liba-{LIVE}.rlib",
            f"build/a-{SCRIPT_RUN}/out/made.rs",
            f"build/a-{STALE}/out/made.rs",
        )


if __name__ == "__main__":
    unittest.main()
