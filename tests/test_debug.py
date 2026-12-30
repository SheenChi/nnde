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


class SpaceMetadataTests(unittest.TestCase):
    def test_read_only_routes(self):
        from deploy.space_server import application
        from unittest.mock import patch

        with patch("deploy.space_server.metadata") as fetch:
            for method, path, query in [
                ("POST", "/api/model/org/name/main", ""),
                ("GET", "/api/model/org/name/main", "url=other"),
                ("GET", "/api/model/org/../main", ""),
                ("GET", "/api/model/org/name/main/config.json", ""),
                ("GET", "/forward", ""),
            ]:
                status = []
                env = dict(REQUEST_METHOD=method, PATH_INFO=path, QUERY_STRING=query)
                application(env, lambda code, headers: status.append(code))
                self.assertTrue(status[0].startswith("4"))
            fetch.assert_not_called()

    def test_public_header_requests(self):
        from deploy.space_server import metadata, Problem
        from unittest.mock import patch

        revision = "a" * 40
        header = b'{"p.weight":{"dtype":"F32","shape":[5],"data_offsets":[0,20]}}'
        checkpoint = "model.safetensors"
        ranges = []

        class Reply:
            def __init__(self, data, span):
                self.data = data
                self.status = 206 if span else 200
                self.headers = {"Content-Range": span}

            def read(self, limit):
                return self.data[:limit]

            def close(self):
                pass

        def request(req, timeout):
            url = req.full_url
            if "/api/models/" in url:
                info = dict(sha=revision, siblings=[
                    dict(rfilename=name) for name in ("config.json", checkpoint)
                ])
                return Reply(json.dumps(info).encode(), "")
            self.assertIn("/" + revision + "/", url)
            if url.endswith("config.json"):
                return Reply(b"{}", "")
            if url.endswith(".index.json"):
                return Reply(b'{"weight_map":{"p.weight":"shard"}}', "")
            span = req.get_header("Range")
            ranges.append(span)
            data = len(header).to_bytes(8, "little") if len(ranges) == 1 else header
            return Reply(data, span.replace("=", " ") + "/1024" if valid else "")

        with patch("deploy.space_server.urllib.request.build_opener") as build:
            build.return_value.open.side_effect = request
            valid = True
            data = metadata("org/name", "main")
            self.assertEqual(data["weights"]["p.weight"]["shape"], [5])
            self.assertEqual(ranges, ["bytes=0-7", f"bytes=8-{len(header) + 7}"])
            valid = False
            ranges.clear()
            with self.assertRaises(Problem):
                metadata("org/name", "main")
            self.assertEqual(ranges, ["bytes=0-7"])
            checkpoint = "model.safetensors.index.json"
            ranges.clear()
            data = metadata("other/unknown", "v1")
            self.assertEqual(data["weights"]["p.weight"], "shard")
            self.assertEqual(ranges, [])
