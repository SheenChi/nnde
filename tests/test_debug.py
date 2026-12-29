"""Regression cases for trusted eager entry points and failure boundaries."""

import math
import json
import subprocess
import tempfile
import sys
import unittest
from pathlib import Path
import torch
import numpy as np
from nnde import validate
from nnde.trace import snapshot, capture_script


class DebugTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "entry.py"

    def test_run_module(self):
        pkg = self.root / "tiny_pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "helper.py").write_text(
            "import torch\ndef extract(n):return torch.ones(n,3).relu()"
        )
        (pkg / "main.py").write_text(
            "from .helper import extract\nimport sys\nx=extract(int(sys.argv[1]))\ny=x@x\n"
        )
        trace = self.root / "trace.json"
        viewer = self.root / "out.html"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "nnde",
                "run",
                "--source",
                "--root",
                str(self.root),
                "-m",
                "--json",
                str(trace),
                "-o",
                str(viewer),
                "tiny_pkg.main",
                "2",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("Partial trace saved", proc.stderr)
        self.assertTrue(viewer.is_file())
        record = json.loads(trace.read_text())
        validate(record)
        self.assertEqual(record["results"], [])
        failure = record["events"][record["blocked"]["event"]]
        self.assertEqual(failure["projectSite"], ["tiny_pkg/main.py", 4])
        self.assertEqual(failure["outputs"], [])
        self.assertEqual(record["lines"]["tiny_pkg/main.py:4"], "y=x@x")
        self.assertEqual(len(failure["inputs"]), 2)

    def test_caught_error_and_metadata(self):
        self.script.write_text(
            'import torch\na=torch.ones(2,3)\ntry:a@a\nexcept RuntimeError:b=a.relu()\nraise ValueError("outside dispatch")'
        )
        rec = capture_script(self.script, side=0, retain_failure=True)
        validate(rec)
        self.assertIn("outside dispatch", rec["failure"])
        self.assertNotIn("blocked", rec)
        self.assertFalse(rec["lines"])
        self.assertFalse(
            any(
                {"stat", "zeros", "sample", "values"} & out.keys()
                for e in rec["events"]
                for out in e["outputs"]
            )
        )
        with self.assertRaisesRegex(ValueError, "outside dispatch"):
            capture_script(self.script)

    def test_limit(self):
        self.script.write_text("import torch\na=torch.ones(2,3)\na=a.relu().sin()")
        rec = capture_script(self.script, limit=1, retain_failure=True)
        validate(rec)
        self.assertEqual(len(rec["events"]), 1)
        self.assertIn("event limit", rec["failure"])

    def test_numeric_summary(self):
        for arr in (np.array, lambda v: torch.tensor(v, dtype=torch.float64)):
            d = snapshot(arr([0.0, 1.0e-12, 1.0e100, math.inf, math.nan]))
            self.assertEqual(d["zeros"], 1)
            self.assertEqual(d["stat"][3:], [2, 1])
            self.assertEqual(d["values"][0][1], 1.0e-12)
            self.assertTrue(math.isclose(d["stat"][2], 1.0e100 / 3, rel_tol=1e-12))
            json.dumps(d, allow_nan=False)

    def test_first_mutation(self):
        self.script.write_text(
            "import torch\nclass Foo:\n def __init__(self):self.x=torch.ones(2)\nf=Foo()\nf.x.add_(2)"
        )
        rec = capture_script(self.script)
        validate(rec)
        e = rec["events"][-1]
        self.assertEqual(e["outputs"][0]["stat"][2], 3.0)
        self.assertEqual(
            rec["events"][int(e["inputs"][0].split(":")[0])]["outputs"][0]["stat"][2],
            1.0,
        )
