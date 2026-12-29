// Real weight paths and configs, optional local source text (never executed).
const assert = require("node:assert/strict"),
  fs = require("node:fs"),
  path = require("node:path"),
  vm = require("node:vm"),
  zlib = require("node:zlib");
const parse = vm.runInNewContext(
  fs.readFileSync(path.join(__dirname, "../nnde/web/hfgraph.js"), "utf8") +
    ";hfGraph",
);
const sig = (d) =>
  JSON.stringify(
    d.events.map((e) => [
      d.calls[e.call].attr,
      e.op,
      e.inputs,
      e.outputs[0].shape,
    ]),
  );
function graph(name, src) {
  const {
    config,
    revision,
    weights: info,
  } = JSON.parse(
    zlib.gunzipSync(
      fs.readFileSync(path.join(__dirname, "baselines", name + ".json.gz")),
    ),
  );
  const weights = Object.fromEntries(
    Object.entries(info).map(([key, shape]) => [
      key,
      shape ? { shape } : "index",
    ]),
  );
  const opts = {
    config,
    revision,
    weights,
    file: "header",
    id: "anonymous/unseen",
    src,
  };
  const d = parse(opts);
  const expected = new Set([""]);
  for (const key of Object.keys(info)) {
    const path = key.split(".");
    while (path.length > 1) {
      path.pop();
      expected.add(path.join("."));
    }
  }
  assert.deepEqual(new Set(d.modules.map((m) => m.path)), expected);
  for (const m of d.modules.slice(1)) {
    assert.equal(
      d.modules[m.parent].path,
      m.path.split(".").slice(0, -1).join("."),
    );
  }
  assert.equal(
    sig(d),
    sig(
      parse({
        ...opts,
        id: "renamed/other",
        weights: Object.fromEntries(Object.entries(weights).reverse()),
      }),
    ),
  );
  assert(d.events.every((e, i) => e.inputs.every((k) => parseInt(k) < i)));
  return d;
}
const ops = (d, n) => d.events.filter((e) => e.op === n);
function check(n, d, source) {
  const pathOf = (e) => d.calls[e.call].attr;
  const shape = (e) => Array.from(e.outputs[0].shape);
  const last = d.events[parseInt(d.results[0])];
  const add = ops(d, "Add");
  if (n === "moss") {
    assert.equal(d.hf.sections.map((s) => s.count).join(","), "24,28");
    assert.equal(add.length, 104);
    assert.equal(shape(last).at(-1), 151936);
    assert.deepEqual(shape(ops(d, "k_proj")[0]), ["B", "T′", 16, 64]);
    assert.equal(shape(ops(d, "fc1")[0]).at(-1), 4096);
    assert.equal(shape(ops(d, "时间合并 × 4")[0]).at(-1), 4096);
    assert(
      d.events.findIndex((e) => e.op === "embed_positions") <
        d.events.findIndex((e) => e.op === "q_proj"),
    );
    if (source) {
      const join = ops(d, "Masked Scatter")[0];
      assert.equal(
        join.inputs.map((k) => d.events[parseInt(k)].op).join(","),
        "embed_tokens,构造掩码,LayerNorm",
      );
      assert.equal(
        d.events
          .slice(d.events.indexOf(join) - 5, d.events.indexOf(join) - 1)
          .map((e) => e.op)
          .join(","),
        "Linear,SiLU,Linear,LayerNorm",
      );
    } else assert(d.hf.uncertain.includes("模态汇合方式"));
  } else if (n === "bart") {
    assert.equal(d.results.length, 2);
    assert.equal(d.hf.sections.map((s) => s.count).join(","), "6,6");
    assert.deepEqual(shape(last), ["B", "D", 768]);
    for (const op of ["q_proj", "k_proj", "v_proj"]) {
      const ports = ops(d, op).filter((e) =>
        pathOf(e).includes("encoder_attn."),
      );
      assert.equal(ports.length, 6);
      for (const e of ports)
        assert.equal(e.inputs[0] === d.results[1], op !== "q_proj");
    }
    if (source) assert.equal(add.length, 32);
  } else if (n === "mobile") {
    assert.deepEqual(shape(last), ["B", 1001]);
    assert.equal(
      add
        .map(pathOf)
        .map((p) => p.split(".").at(-1))
        .join(","),
      source ? "1,3,4,6,7,8,10,11,13,14" : "",
    );
  } else {
    assert.deepEqual(shape(last), ["B", "T′", 32]);
    assert.equal(add.length, source ? 25 : 24);
  }
}
const sources = process.argv.slice(2);
for (const [i, key] of ["moss", "bart", "mobile", "wav"].entries()) {
  check(key, graph(key), false);
  if (sources.length)
    check(
      key,
      graph(key, {
        body: fs.readFileSync(sources[i], "utf8"),
        url: "source.py",
      }),
      true,
    );
  console.log(key, "OK");
}
const isolated = parse({
  config: {},
  weights: { "something.beta.weight": {}, "something.alpha.weight": {} },
  id: "random/model",
  file: "header",
});
assert(
  isolated.hf.structureOnly &&
    !isolated.results.length &&
    isolated.events.every((e) => !e.inputs.length),
);
