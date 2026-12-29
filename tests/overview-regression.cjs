const { chromium } = require("playwright-core"),
  fs = require("fs"),
  path = require("path"),
  { pathToFileURL } = require("url");
const assert = require("node:assert/strict");
// Normalize raw operation indices separately from UI group identities.
// The independent observer follows tensor objects. Trace-specific scalar
// sources and in-place alias writes are checked separately.
const refs = {
  audioCPU1: ["moss", 0],
  audioCPU2: ["moss", 1],
  pairedCPU: ["bart", 0],
  pairedShort: ["bart", 1],
  imageCPU: ["mobile", 0],
  speechCPU: ["wav", 0],
};
async function checkReads(p, [base, index]) {
  const file = path.join(__dirname, "baselines", base + ".json.gz");
  const ref = JSON.parse(require("node:zlib").gunzipSync(fs.readFileSync(file)))
    .observer[index];
  const ops = await p.evaluate(() => {
    const ids = new Map(),
      ops = [];
    for (const [i, e] of E.entries()) {
      if (e.kind === "input") ids.set(i, "input:" + e.op);
      if (e.kind !== "op") continue;
      ids.set(i, String(ops.length));
      ops.push([
        e.op,
        e.inputs.map((k) => {
          const id = ids.get(first(k));
          return id.startsWith("input:") ? id : id + ":" + k.split(":")[1];
        }),
        e.outputs.map((t) => t.shape),
      ]);
    }
    return ops;
  });
  assert.equal(ops.length, ref.ops.length);
  const extra = [];
  let direct = 0;
  for (const [i, [op, actual, dims]] of ops.entries()) {
    const [name, reads, shapes] = ref.ops[i];
    assert.equal(op, name);
    assert.deepEqual(dims, shapes);
    const expected = new Set(reads);
    direct += expected.size;
    for (const k of expected)
      assert(actual.includes(k), base + " missing " + i + " ← " + k);
    const more = [...new Set(actual)].filter((k) => !expected.has(k)).sort();
    if (more.length) extra.push([i, more]);
  }
  assert.deepEqual(extra, ref.extra);
  return direct;
}
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  try {
    const keys = [
        "audio100",
        "audio200",
        "audioStatic",
        "audioCPU1",
        "audioCPU2",
        "paired",
        "pairedStatic",
        "pairedCPU",
        "pairedShort",
        "image",
        "imageStatic",
        "imageCPU",
        "speech",
        "speechStatic",
        "speechCPU",
      ],
      p = await b.newPage({ viewport: { width: 1440, height: 900 } }),
      errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    await p.context().setOffline(true);
    await p.addInitScript(() => localStorage.setItem("nnde.lang", "zh"));
    await p.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    let direct = 0;
    assert.equal(await p.locator("#file option").count(), keys.length);
    for (const [i, name] of keys.entries()) {
      await p.selectOption("#file", { index: i });
      if (refs[name]) direct += await checkReads(p, refs[name]);
      const state = () =>
        p.evaluate(() => {
          const actual = new Map();
          let n = 0;
          for (const v of visible) {
            if (v.start !== n) throw Error("coverage " + v.id);
            n = v.end + 1;
          }
          if (n !== E.length) throw Error("incomplete");
          for (const [i, e] of E.entries())
            for (const k of e.inputs) {
              const a = ownerAt[first(k)],
                b = ownerAt[i];
              if (a === b) continue;
              const id = a + "_" + b;
              if (!actual.has(id)) actual.set(id, new Set());
              actual.get(id).add(k);
            }
          if (
            links.size !== actual.size ||
            [...links.values()].some(
              (l) =>
                l.keys.length !== actual.get(l.id)?.size ||
                l.keys.some((k) => !actual.get(l.id).has(k)),
            )
          )
            throw Error("edge set");
          return {
            visible: visible.map((n) => [n.id, story.text(n), n.len]),
            zoom: z,
          };
        });
      const v = { overview: await state(), expanded: [] };
      const names = v.overview.visible.map((row) => row[1]);
      assert.equal(await p.isDisabled("#play"), name.endsWith("Static"));
      assert(
        v.overview.zoom >= 0.58 && names.length <= 16,
        name + " initial fit",
      );
      if (name.startsWith("audio")) {
        assert(names.includes("按掩码融合"));
        if (!name.endsWith("Static"))
          for (const part of [
            "词元嵌入",
            "音频编码",
            "特征投影",
            "文本解码",
            "词表投影",
          ])
            assert(names.includes(part), name + part);
        if (i < 2)
          for (const title of ["有效长度", "分块归属"]) {
            await p.evaluate(
              (title) => select(visible.find((n) => story.text(n) === title)),
              title,
            );
            assert.match(await p.innerText("#inspect"), /控制流/);
          }
      }
      if (name.startsWith("image") && !name.endsWith("Static"))
        assert(names.filter((s) => s.startsWith("阶段 ")).length >= 4);
      if (name.startsWith("speech"))
        assert(names.includes("卷积前端") && names.includes("特征投影"));
      if (name.startsWith("paired") && !name.endsWith("Static"))
        assert.equal(
          await p.evaluate(
            () => visible.find((v) => story.text(v) === "序列解码").in.length,
          ),
          2,
        );
      console.log(
        name,
        v.overview.zoom.toFixed(2),
        v.overview.visible.map((n) => n[1] + "(" + n[2] + ")").join(" / "),
      );
      for (const step of [0, 1, 2]) {
        const pick = await p.evaluate(() => {
          const n = visible
            .filter((n) => n.children.length)
            .sort((a, b) => b.len - a.len)[0];
          if (!n) return;
          toggleNode(n);
          return n.id;
        });
        if (pick == null) break;
        v.expanded.push(await state());
      }
      assert.equal(v.expanded.length, 3);
      await p.click("#reset");
      if (
        JSON.stringify((await state()).visible) !==
        JSON.stringify(v.overview.visible)
      )
        throw Error("reset");
    }
    assert.equal(direct, 12987);
    assert.deepEqual(errors, []);
    console.log(
      "Verified overview, 3 nested expansions and reset for",
      keys.length,
      "records",
    );
  } finally {
    await b.close();
  }
})();
