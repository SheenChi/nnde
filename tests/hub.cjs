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

// A repository ID and its URL must resolve to the same revision. Network
// failures can use a reviewed recording, never a different branch or repo.
async function checkImports() {
  const id = "acme/sound";
  const revision = "a".repeat(40);
  const other = "b".repeat(40);
  const entries = [{ id, revision }];
  let requests = [];
  let respond;
  const context = {
    TextDecoder,
    AbortController,
    setTimeout,
    clearTimeout,
    document: {
      getElementById: () => ({ textContent: JSON.stringify(entries) }),
    },
    fetch: async (url, options) => {
      requests.push(url);
      assert.equal(options.credentials, "omit");
      return respond(url, options);
    },
  };
  const importer = vm.runInNewContext(js + "\n;hub", context);
  const run = (input, signal = new AbortController().signal) =>
    importer.fetchModel(input, signal);
  const homepage = "https://huggingface.co/" + id;
  for (const input of [id, homepage, homepage + "/tree/" + revision]) {
    respond = () => Response.json({ sha: revision });
    const current = await run(input);
    assert.equal(current.snapshot.revision, revision);
    assert.equal(current.offline, false);
    respond = () => {
      throw new TypeError("unreachable");
    };
    const archived = await run(input);
    assert.equal(archived.snapshot.id, id);
    assert.equal(archived.offline, true);
  }
  assert.equal(requests.length, 6);
  for (const input of [
    "another/sound",
    homepage + "/tree/dev",
    homepage + "/tree/" + other,
  ])
    await assert.rejects(run(input), /config.json.*Browser/);
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(run(id, controller.signal), { name: "AbortError" });
  respond = () => new Response(null, { status: 403 });
  await assert.rejects(run(id), /config.json.*403/);
  // A newer main must take the live metadata path even with an archive.
  const index = "model.safetensors.index.json";
  respond = (url) => {
    if (url.includes("/api/models/"))
      return Response.json({ sha: other, siblings: [{ rfilename: index }] });
    assert.ok(url.includes("/raw/" + other + "/"));
    return Response.json(
      url.endsWith(index) ? { weight_map: { "x.weight": "shard" } } : {},
    );
  };
  assert.equal((await run(id)).weights["x.weight"], "shard");
  await assert.rejects(
    run(homepage + "/tree/" + revision),
    /Revision mismatch/,
  );
  for (const status of [200, 206]) {
    respond = (url) => {
      if (url.includes("/api/models/"))
        return Response.json({
          sha: other,
          siblings: [{ rfilename: "model.safetensors" }],
        });
      if (url.endsWith("config.json")) return Response.json({});
      return new Response(null, {
        status,
        headers: { "Content-Range": "bytes 9-16/99" },
      });
    };
    await assert.rejects(run(id), /文件头/);
  }
  // The same archive must never satisfy a live service or mirror request.
  context.document.body = { dataset: { hubService: "1" } };
  requests.length = 0;
  respond = () =>
    Response.json({
      id,
      revision,
      config: {},
      weights: { "p.weight": "s" },
      audit: [],
    });
  const hosted = await run(homepage);
  assert.equal(hosted.weights["p.weight"], "s");
  assert.deepEqual(requests, ["/api/model/acme/sound/main"]);
  respond = () => Response.json({ error: "public only" }, { status: 403 });
  await assert.rejects(run(id), /Space HTTP 403.*public only/);
  context.document.body.dataset = { hubMirror: "1" };
  requests.length = 0;
  respond = (url) => {
    if (url.endsWith("config.json"))
      return Response.json({}, { headers: { "X-Repo-Commit": other } });
    return Response.json({ weight_map: { "p.weight": "shard" } });
  };
  const mirrored = await importer.fetchModel(
    homepage,
    new AbortController().signal,
    undefined,
    true,
  );
  assert.equal(mirrored.revision, other);
  assert.deepEqual(requests, [
    "https://hf-mirror.com/acme/sound/raw/main/config.json",
    "https://hf-mirror.com/acme/sound/raw/" +
      other +
      "/model.safetensors.index.json",
  ]);
  requests.length = 0;
  respond = () => {
    throw new TypeError("blocked");
  };
  await assert.rejects(run("another/model"), /Browser/);
  assert.ok(requests.every((url) => url.startsWith("https://huggingface.co/")));
  console.log(
    "Live service, pinned mirror and no automatic third-party fallback OK",
  );
  console.log(
    "Hub identity, offline trace, permissions, cancellation, revision and byte ranges OK",
  );
}
checkImports().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
