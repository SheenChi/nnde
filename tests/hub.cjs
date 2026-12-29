// Run with Node. No network access is required for the synthetic fixture.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const js = ["hub.js", "hfgraph.js"]
  .map((f) =>
    fs.readFileSync(path.resolve(__dirname, "../nnde/web", f), "utf8"),
  )
  .join("\n");
const { hub, hfGraph } = vm.runInNewContext(js + "\n;({hub,hfGraph})");
assert.equal(
  hub.repo("https://huggingface.co/acme/sound/tree/abc").revision,
  "abc",
);
assert.equal(hub.repo("acme/sound").id, "acme/sound");
for (const input of [
  "https://example.org/a/b",
  "https://huggingface.co/../a",
  "a//b",
  "a/b/../../c",
])
  assert.throws(() => hub.repo(input));
const weights = {};
for (const stream of ["audio", "language"]) {
  const prefix = "backbone." + stream;
  const count = stream === "audio" ? 3 : 5;
  for (let i = count - 1; i >= 0; i--)
    for (const key of [
      "self_attn.q_proj",
      "self_attn.v_proj",
      "self_attn.k_proj",
      "self_attn.o_proj",
      "input_layernorm",
      "post_attention_layernorm",
      "mlp.gate_proj",
      "mlp.up_proj",
      "mlp.down_proj",
    ]) {
      weights[prefix + ".blocks." + i + "." + key + ".weight"] = "part";
    }
}
weights["backbone.language.embed_tokens.weight"] = "part";
weights["backbone.lm_head.weight"] = "part";
const config = {
  model_type: "arbitrary",
  audio_config: { num_hidden_layers: 3, d_model: 70, num_mel_bins: 41 },
  text_config: {
    num_hidden_layers: 5,
    hidden_size: 110,
    num_attention_heads: 11,
    num_key_value_heads: 1,
    vocab_size: 299,
  },
};
const data = { config, weights, file: "inventory", audit: [] };
const a = hfGraph({ ...data, id: "foo/bar" });
const b = hfGraph({ ...data, id: "unknown/abc" });
assert.deepEqual(a.events, b.events);
assert.deepEqual(
  Array.from(a.hf.sections, (s) => s.count),
  [3, 5],
);
assert.equal(a.events.filter((e) => e.op === "Softmax").length, 8);
assert.equal(a.events.filter((e) => e.op === "Mul").length, 8);
assert.equal(a.events.filter((e) => e.op === "Add").length, 16);
assert.equal(a.events.at(-1).outputs[0].shape.at(-1), 299);
assert.equal(a.hf.linked, 0);
assert.equal(
  a.modules.flatMap((m) => m.tensors).length,
  Object.keys(weights).length,
);
assert.ok(a.events.every((e, i) => e.inputs.every((k) => parseInt(k) < i)));
assert.equal(a.events.find((e) => e.op === "特征汇合").inputs.length, 2);
console.log(
  "Independent names, nested config, residuals, attention, gates, dependency order OK",
);
