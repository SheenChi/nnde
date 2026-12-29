const { compile } = require("../nnde/web/ir.js"),
  assert = require("node:assert/strict");
const input = {
  kind: "input",
  op: "x",
  call: -1,
  src: ["", 0],
  inputs: [],
  outputs: [{ name: "v", shape: [2] }],
};
const add = {
  kind: "op",
  op: "Add",
  call: 0,
  src: ["", 12],
  inputs: ["0:0", "0:0"],
  outputs: [{ name: "z", shape: [2] }],
};
const record = {
  engine: "PyTorch 2",
  calls: [{ parent: -1, module: 1 }],
  modules: [
    { parent: 1, path: "a" },
    { parent: -1, path: "" },
  ],
  events: [input, add],
  results: ["1:0"],
  structureFlow: {
    edges: [
      [0, 1, 2],
      [1, 1, 2],
      [1, 5, 1],
      [0, 1, 2],
    ],
    conditional: [[0, 1, 2]],
  },
};
const ir = compile(record);
assert.deepEqual(ir.roots, [1]);
assert.equal(ir.warnings.length, 2);
assert.equal(ir.exportGraph().staticRelations[0].basis, "conditional");
assert.equal(ir.inferred.length, 1);
assert.equal(ir.project([3, 3]).size, 0);
assert.equal(ir.project([3, 4]).get("3_4").reads.length, 2);
assert.equal(ir.project([3, 4]).get("3_4").set.size, 1);
assert.deepEqual(ir.uses.get("0:0"), [1, 1]);
assert.equal(
  compile({ ...record, forward: { rows: [{ path: "a" }] } }).exportGraph()
    .modules[0].evidence,
  "returned",
);
const doc = compile({
  ...record,
  engine: "ONNX · Static",
  events: [input, { ...add, inputNames: ["", "v", "param", "v"] }],
});
assert.deepEqual(
  doc.reads.map((r) => r.port),
  [1, 3],
);
assert.equal(doc.valueBasis("1:0"), "onnx");
doc.tensors.set("1:0", { device: "Web CPU" });
assert.equal(doc.valueBasis("1:0"), "runtime");
assert.equal(doc.reads[0].basis, "onnx");
assert.equal(doc.inferred.length, 0);
const hf = compile({ ...record, hf: {} });
assert(!hf.canStep);
assert.equal(hf.reads[0].basis, "sourceHint");
assert.equal(hf.valueBasis("0:0"), "hypothesis");
assert.equal(compile({ ...record, sourceKind: "meta" }).reads[0].basis, "meta");
assert.equal(compile({ ...record, engine: "?" }).source, "unknown");
assert.throws(
  () => compile({ ...record, modules: [{ parent: 1 }, { parent: 0 }] }),
  /cycle/,
);
assert.throws(() => compile({ ...record, results: ["7:0"] }), /result/);
assert.throws(
  () => compile({ ...record, events: [input, { ...add, inputs: ["1:0"] }] }),
  /tensor/,
);
assert.throws(() => compile({ ...record, failure: "stop" }), /result/);
const stop = compile({
  ...record,
  results: [],
  events: [input, { ...add, outputs: [] }],
  blocked: { event: 1 },
});
assert(stop.partial && stop.reads.every((r) => r.attempt));
const alias = compile({
  ...record,
  events: [
    input,
    { ...add, storageInputs: [1], inputs: ["0:0", "0:0", "0:0"] },
  ],
});
assert.deepEqual(
  alias.reads.map((r) => r.port),
  [0, null, 1],
);
assert.equal(alias.reads[1].basis, "storage");
console.log(
  "IR evidence, recovery, ports, provenance, aliasing and failure boundaries passed",
);
const scoped = compile({
  ...record,
  structureFlow: {
    edges: [],
    callEdges: [
      {
        sites: [
          [0, 1],
          [1, 1],
        ],
        lines: [11],
      },
    ],
    routes: [
      {
        sites: [
          [0, 1],
          [1, 1],
          [0, 2],
        ],
        lines: [11, 12],
        conditional: true,
      },
      {
        sites: [
          [0, 1],
          [5, 1],
          [0, 2],
        ],
        lines: [3, 4],
      },
    ],
  },
});
assert.equal(scoped.inferred.length, 0);
assert.equal(scoped.warnings.length, 1);
assert.equal(scoped.exportGraph().staticPaths[1].basis, "conditional");
assert.equal(scoped.exportGraph().staticPaths[1].sites[2][1], 2);
assert.equal(scoped.project([3, 4]).get("3_4").reads.length, 2);
