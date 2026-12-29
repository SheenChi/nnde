import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from nnde import build

WEB = Path(__file__).resolve().parents[1] / "nnde" / "web"


class GraphTest(unittest.TestCase):
    def test_offline_viewer(self):
        with tempfile.TemporaryDirectory() as folder:
            html = build(None, Path(folder) / "viewer.html").read_text()
        self.assertIn("decodeOnnx", html)
        self.assertIn('accept=".json,.onnx"', html)
        self.assertNotIn("@@data@@", html)
        self.assertIn("connect-src blob: https://huggingface.co", html)
        self.assertIn(";worker-src blob:", html)

    def test_bundle(self):
        ports = Path(__file__).parent / "ports.onnx"
        inputs = ports.with_suffix(".npz")
        with tempfile.TemporaryDirectory() as folder:
            viewer = Path(folder) / "viewer.html"
            with self.assertRaises(ValueError):
                build(None, viewer, embed=ports)
            with self.assertRaises(ValueError):
                build(None, inputs, embed=ports, inputs=inputs)
            page = build(
                None, viewer, embed=ports, inputs=inputs, title='a"</script>'
            ).read_text()
            self.assertIn('data-title="a&quot;&lt;/script&gt;"', page)
            self.assertNotIn(str(ports.resolve()), page)
            self.assertNotIn("@@inputBytes@@", page)

    @unittest.skipUnless(
        shutil.which("node") and importlib.util.find_spec("onnx"),
        "needs Node.js and ONNX",
    )
    def test_reader_and_patterns(self):
        import onnx
        from onnx import helper as h

        from nnde.onnx_io import read

        def make(name):
            return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, ["N", 4, 4])

        nodes = []
        source = "signal"
        for i in range(3):
            stage = f"/stack/part{i}/"
            out = f"value{i}"
            nodes.extend(
                [
                    h.make_node(
                        "MatMul",
                        [source, "context"],
                        [f"dot{i}"],
                        name=stage + "MatMul",
                    ),
                    h.make_node(
                        "Softmax", [f"dot{i}"], [f"prob{i}"], name=stage + "Softmax"
                    ),
                    h.make_node(
                        "MatMul",
                        [f"prob{i}", "context"],
                        [f"mix{i}"],
                        name=stage + "MatMul_1",
                    ),
                    h.make_node("Add", [source, f"mix{i}"], [out], name=stage + "Add"),
                ]
            )
            source = out
        model = h.make_model(
            h.make_graph(
                nodes, "probe", [make("signal"), make("context")], [make(source)]
            )
        )
        onnx.checker.check_model(model)
        js = (
            (WEB / "onnx.js").read_text()
            + "\n"
            + (WEB / "infer.js").read_text()
            + """
const assert=require('node:assert/strict');
const first=k=>Number(k.split(':')[0]);
class FileReaderSync{readAsArrayBuffer(b){return b.buffer.slice(b.byteOffset,b.byteOffset+b.length)}}
const bytes=require('fs').readFileSync(process.argv[1]);
const d=decodeOnnx({name:'probe.onnx',size:bytes.length,slice:(a,b)=>bytes.subarray(a,b)});
assert.throws(()=>decodeOnnx({size:7,slice:(a,b)=>bytes.subarray(a,b)}));
const {hits}=inference.detect(d.events);
assert.equal(hits.residual.length,3);
assert.equal(hits.attention.length,3);
assert.ok(hits.split.length>=3 && hits.merge.length>=3);
inference.restore(d,hits);
assert.ok(d.modules.some(m=>m.path==='stack.part2'));
assert.ok(d.calls.every((c,i)=>c.parent<i));
assert.deepEqual(d.events[0].outputs[0].shape,['N',4,4]);
console.log(JSON.stringify(d.events.map(e=>[e.op,e.inputs,e.outputs.map(t=>t.name)])));
"""
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "probe.onnx"
            onnx.save(model, path)
            actual = json.loads(subprocess.check_output(["node", "-e", js, str(path)]))
            expected = [
                [e["op"], e["inputs"], [v["name"] for v in e["outputs"]]]
                for e in read(path)["events"]
            ]
            self.assertEqual(actual, expected)
