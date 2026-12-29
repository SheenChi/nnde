const { chromium } = require("playwright-core"),
  path = require("path"),
  { pathToFileURL } = require("url");
const assert = require("node:assert/strict");
const keys = [
  "sig/meta",
  "sig/static",
  "sig/1-16-cpu",
  "llava/meta",
  "llava/static",
  "mix/meta",
  "mix/static",
  "switch/meta",
  "switch/1-16-cpu",
  "switch/1-2-cpu",
  "switch/2-16-cpu",
  "vilt/meta",
  "vilt/1-16-cpu",
  "super/meta",
  "super/static",
  "super/1-16-cpu",
  "super/0-16-cpu",
  "zoe/meta",
  "zoe/static",
  "zoe/1-16-cpu",
  "zoe/0-16-cpu",
  "swin/meta",
  "swin/static",
  "swin/1-16-cpu",
  "swin/1-16-256-cpu",
];
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  try {
    const p = await b.newPage({ viewport: { width: 1440, height: 900 } }),
      errors = [],
      all = {};
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("console", (e) => {
      if (e.type() === "error") errors.push(e.text().slice(0, 116));
    });
    await p.context().setOffline(true);
    await p.addInitScript(() => localStorage.setItem("nnde.lang", "zh"));
    await p.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    for (const [i, key] of keys.entries()) {
      await p.selectOption("#file", { index: i });
      const state = () =>
        p.evaluate(() => {
          const projected = new Map(),
            problems = [];
          let n = 0;
          for (const v of visible) {
            if (v.start !== n) problems.push("coverage " + v.id);
            n = v.end + 1;
          }
          if (n !== E.length) problems.push("end gap");
          for (const [i, e] of E.entries())
            for (const k of e.inputs) {
              const a = ownerAt[first(k)],
                b = ownerAt[i];
              if (a === b) continue;
              const id = a + "_" + b;
              if (!projected.has(id)) projected.set(id, new Set());
              projected.get(id).add(k);
            }
          if (
            links.size !== projected.size ||
            [...links.values()].some(
              (l) =>
                l.keys.length !== projected.get(l.id)?.size ||
                l.keys.some((k) => !projected.get(l.id).has(k)),
            )
          )
            problems.push("links");
          const axes = visible.map((n) => [
            story.text(n),
            n.len,
            n.start,
            n.end,
            n.id,
            n.children.length,
            story.original(n),
          ]);
          return {
            name: D.name,
            length: E.length,
            nodes: axes,
            edges: links.size,
            zoom: +z.toFixed(3),
            problems,
            partial: !!D.blocked,
            results: D.results.length,
            static: !!D.hf,
            hierarchy: !!D.hf?.structureOnly,
            complete: D.forward?.complete,
            playDisabled: $("play").disabled,
            dominant:
              Math.round(
                (Math.max(...visible.map((n) => n.len)) * 1000) / E.length,
              ) / 10,
          };
        });
      const v = (all[key] = [await state()]);
      const a = v[0],
        labels = a.nodes.map((n) => n[0]).join("/");
      assert.equal(a.static, key.endsWith("/static"), key);
      if (a.static) assert(a.playDisabled, key);
      if (a.hierarchy) assert.equal(a.edges, 0, key);
      if (key.endsWith("/meta")) {
        const complete = ["sig", "llava", "swin", "vilt"].includes(
          key.split("/")[0],
        );
        assert.equal(a.complete, complete, key);
        assert.equal(a.results > 0, complete, key);
        assert.equal(a.partial, !complete, key);
      }
      if (key === "llava/meta")
        assert.match(
          labels,
          /视觉编码.*特征投影.*按掩码融合.*文本解码.*词表投影/,
        );
      if (key === "sig/meta")
        assert.match(labels, /视觉编码.*文本编码.*配对相似度/);
      if (key === "vilt/meta")
        assert.match(labels, /文本嵌入.*图像分块嵌入.*序列拼接/);
      if (key.startsWith("swin/") && !a.static)
        assert.equal(labels.match(/阶段 \d/g)?.length, 4);
      if (key.startsWith("switch/") && key.endsWith("cpu")) {
        assert.match(labels, /特征编码.*序列解码.*词表投影.*路由统计/);
        assert(a.dominant < 65, key);
        const calls = await p.evaluate(
          () =>
            C.filter(
              (c) =>
                /experts\.expert_\d+$/.test(c.attr) && c.method === "forward",
            ).length,
        );
        assert.equal(
          calls,
          {
            "switch/1-16-cpu": 69,
            "switch/1-2-cpu": 19,
            "switch/2-16-cpu": 50,
          }[key],
        );
      }
      for (let j = 0; j < 3; j++) {
        const id = await p.evaluate(() => {
          const n = visible
            .filter((n) => n.children.length)
            .sort((a, b) => b.len - a.len)[0];
          if (!n) return;
          toggleNode(n);
          return n.id;
        });
        if (!id) break;
        v.push(await state());
      }
      await p.click("#reset");
      if (JSON.stringify((await state()).nodes) !== JSON.stringify(v[0].nodes))
        errors.push("reset " + key);

      if (a.partial) {
        await p.click(".cutoff button");
        assert(
          await p.evaluate(
            () =>
              selected.start === D.blocked.event &&
              selected.end === D.blocked.event,
          ),
          key,
        );
        assert.deepEqual((await state()).problems, [], key);
      }
      if (key === "mix/static") {
        await p.evaluate(() => {
          reveal(leaves[E.findIndex((e) => e.op === "Expert Merge")]);
          toggleNode(visible.find((n) => C[n.call]?.bank));
        });
        const bank = await state();
        assert.deepEqual(bank.problems, []);
        const experts = bank.nodes.filter((n) => n[0].startsWith("候选专家"));
        assert.equal(experts.length, 8);
        const serial = await p.evaluate(
          (ids) => ids.some((a) => ids.some((b) => links.has(a + "_" + b))),
          experts.map((n) => n[4]),
        );
        assert(!serial);
        assert(bank.nodes.some((n) => n[0] === "加权汇合"));
      }
      for (const st of v) assert.deepEqual(st.problems, [], key);
    }
    assert.deepEqual(errors, []);
    console.log(
      "Verified",
      keys.length,
      "records and",
      Object.values(all).flat().length,
      "views, stop navigation and candidate isolation",
    );
  } finally {
    await b.close();
  }
})();
