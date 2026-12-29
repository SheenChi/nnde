const fs = require("node:fs"),
  path = require("node:path"),
  vm = require("node:vm"),
  z = require("node:zlib"),
  assert = require("node:assert/strict");
const graph = vm.runInNewContext(
  fs.readFileSync(path.join(__dirname, "../nnde/web/hfgraph.js"), "utf8") +
    ";hfGraph",
);
function parse(key, mutate = () => {}) {
  const data = JSON.parse(
    z.gunzipSync(
      fs.readFileSync(path.join(__dirname, "baselines", key + ".json.gz")),
    ),
  );
  mutate(data);
  const weights = Object.fromEntries(
    Object.entries(data.weights).map(([k, shape]) => [
      k,
      shape ? { shape } : "index",
    ]),
  );
  const raw = { ...data, weights, id: "unseen/model", file: "metadata" };
  const d = graph(raw);
  const sig = (d) =>
    JSON.stringify(
      d.events.map((e) => [
        e.op,
        e.inputs,
        e.outputs[0]?.shape,
        d.calls[e.call].attr,
      ]),
    );
  assert.equal(
    sig(d),
    sig(
      graph({
        ...raw,
        id: "stranger/other",
        weights: Object.fromEntries(Object.entries(weights).reverse()),
      }),
    ),
  );
  const byPath = (p) => d.events.filter((e) => d.calls[e.call]?.attr === p);
  const from = (e) => Array.from(e.inputs, (k) => d.events[parseInt(k)]);
  const upstream = (e) => {
    const seen = new Set([e]);
    for (const a of seen) from(a).forEach((x) => seen.add(x));
    return seen;
  };
  assert(d.events.every((e, i) => e.inputs.every((k) => parseInt(k) < i)));
  return { d, byPath, from, upstream };
}
{
  const { d, byPath, from, upstream } = parse("mix");
  const merges = d.events.filter((e) => e.op === "Expert Merge");
  assert.equal(merges.length, 32);
  assert.equal(d.events.filter((e) => e.op === "Add").length, 64);
  for (let i = 0; i < 32; i++) {
    const prefix = "model.layers." + i + ".block_sparse_moe";
    const candidates = from(merges[i]).filter((e) => e.op === "w2");
    assert.equal(candidates.length, 8);
    const gate = byPath(prefix + ".gate")[0];
    for (let j = 0; j < 8; j++) {
      const w = byPath(prefix + ".experts." + j + ".w1")[0];
      assert.equal(from(w)[0].op, "Dispatch");
      assert(upstream(w).has(gate));
      assert(!candidates.some((e) => upstream(w).has(e)));
    }
    assert.equal(from(from(merges[i]).find((e) => e.op === "TopK"))[0], gate);
  }
  assert(d.hf.uncertain.length > 0);
}
{
  const { d, upstream, from } = parse("sig");
  const [a, b] = d.events.filter((e) => e.kind === "input");
  assert(a && b);
  const result = d.events[parseInt(d.results[0])];
  assert.equal(result.op, "Similarity");
  const sources = from(result).map((x) => upstream(x));
  assert.equal(sources.length, 2);
  assert(
    sources.some((s) => s.has(a) && !s.has(b)) &&
      sources.some((s) => s.has(b) && !s.has(a)),
  );
  assert.equal(d.results.length, 2);
}
{
  const { d, from, byPath, upstream } = parse("llava");
  const head = byPath("language_model.lm_head")[0],
    proj = byPath("multi_modal_projector.linear_2")[0];
  assert.equal(d.results[0], d.events.indexOf(head) + ":0");
  assert(!upstream(proj).has(head));
  const join = d.events.find((e) => e.op === "Feature Injection");
  assert.equal(from(join).length, 3);
  assert(upstream(join).has(proj) && upstream(head).has(join));
  assert.equal(d.events.filter((e) => e.kind === "input").length, 2);
  assert.equal(head.outputs[0].shape.at(-1), 32064);
  assert(
    !d.events.some((e) => e.op === "Masked Scatter" && e.inputs.length === 1),
  );
}
for (const key of ["super", "zoe", "swin"]) {
  const { d } = parse(key);
  assert(d.hf.structureOnly && d.results.length === 0);
  assert(d.events.every((e) => !e.inputs.length));
}
console.log(
  "Branch isolation, routing, dual towers, projection order and structural fallback OK",
);

// Contradictory projection channels and ambiguous extra streams must not
// be turned into a serial path just to create a complete looking graph.
for (const modify of [
  (data) =>
    (data.weights["multi_modal_projector.linear_1.weight"] = [1024, 13]),
  (data) => (data.weights["other.patch_embedding.weight"] = [512, 3, 16, 16]),
  (data) => delete data.config.image_token_index,
]) {
  const { d } = parse("llava", modify);
  assert(
    d.hf.structureOnly &&
      !d.results.length &&
      d.events.every((e) => !e.inputs.length),
  );
}
{
  const { d } = parse("mix", (data) => (data.config.num_experts_per_tok = 999));
  assert(!opsFor(d, "Expert Merge").length);
  assert.equal(opsFor(d, "Unresolved Routing").length, 32);
}
function opsFor(d, op) {
  return d.events.filter((e) => e.op === op);
}
