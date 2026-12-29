// Viewer regression checks. Fixtures are used only here, never in story.js.
const { chromium } = require("playwright-core");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  try {
    const p = await b.newPage({ viewport: { width: 1440, height: 1060 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    await p.context().setOffline(true);
    p.setDefaultTimeout(6000);
    await p.addInitScript(() => localStorage.setItem("nnde.lang", "zh"));
    const open = (file) => p.goto(pathToFileURL(path.resolve(file)).href);
    await open(process.argv[2]);
    const snapshot = () =>
      p.evaluate(() =>
        visible.map((n) => [n.start, n.end, n.in.map((l) => l.keys)]),
      );
    const coarse = await snapshot();
    assert.match(await p.innerText(".readRoute"), /解码层 × 80/);
    await p.click("#names");
    assert.match(await p.innerText(".readRoute"), /DecoderLayer/);
    assert.deepEqual(await snapshot(), coarse);
    await p.click("#names");
    await p
      .locator(".stageChip")
      .filter({ hasText: "自注意力" })
      .first()
      .click();
    assert.equal(
      await p.evaluate(() => moduleOf(selected).path),
      "model.layers.0.self_attn",
    );
    // Long repeats use a bounded window plus direct navigation to every layer.
    const pages = await p.locator("#inspect .steps button").allTextContents();
    assert.deepEqual(pages, ["1", "2", "3", "80"]);
    const layer = p.locator(".depthNav input");
    assert.equal(await layer.getAttribute("max"), "80");
    await layer.fill("41");
    await layer.press("Enter");
    assert.equal(await layer.inputValue(), "41");
    assert.equal(
      await p.locator("#inspect .steps .current").textContent(),
      "41",
    );
    await layer.fill("80");
    await layer.press("Enter");
    assert.equal(
      await p.locator("#inspect .steps .current").textContent(),
      "80",
    );
    await p.click("#traceKey");
    assert.ok(await p.evaluate(() => traced.related.size > 1));
    await p.click("#reset");
    assert.deepEqual(await snapshot(), coarse);
    await p.evaluate(() => reveal(leaves[8283]));
    assert.match(await p.innerText(".purpose"), /64 个注意力头，每头 128 维/);
    await p.click("#reset");
    await p.selectOption("#file", { index: 2 });
    assert.match(await p.innerText(".readRoute"), /按掩码融合/);
    await p.click("#play");
    await p.click("#play");
    assert.deepEqual(await p.evaluate(() => [beat, wave.size, timer]), [
      1,
      3,
      null,
    ]);
    await p.click("#next");
    await p.locator(".branches button").filter({ hasText: "音频编码" }).click();
    assert.match(await p.innerText(".caption"), /26×2048/);
    assert.ok(await p.evaluate(() => wave.has(selected.id) && !timer));
    await p.keyboard.press("ArrowRight");
    assert.match(await p.innerText(".caption"), /26×2048/);
    await p.click("#prev");
    assert.equal(await p.evaluate(() => beat), 2);
    await p.click("#play");
    assert.equal(await p.evaluate(() => beat), 3);
    await p.keyboard.press("Escape");
    assert.ok(await p.isHidden("#narration"));
    await p.selectOption("#file", { index: 6 });
    assert.match(await p.innerText(".readRoute"), /8 个张量/);
    assert.match(await p.textContent("#graph"), /传出 1×768/);
    for (let i = 0; i < 8; i++) {
      await p.selectOption("#file", { index: i });
      const valid = await p.evaluate(() => {
        play(false);
        const rank = new Map(
          waves.flatMap((ns, i) => ns.map((n) => [n.id, i])),
        );
        const ok =
          rank.size === visible.length &&
          [...links.values()].every((l) => rank.get(l.a) < rank.get(l.b));
        step(-1);
        for (let i = 1; i < waves.length; i++) step(1);
        const last = timer === null && beat === waves.length;
        home();
        return ok && last && !wave;
      });
      assert.ok(valid, "Dependency order and replay " + i);
    }
    // Rename every numbered block and vary one parameter width. A generic
    // grouping rule must split this stack, even for a previously unseen type.
    const lengths = await p.evaluate(() => {
      const d = structuredClone(records[0]);
      d.name = "test/unknown";
      const blocks = d.modules.filter((m) =>
        /^model\.layers\.\d+$/.test(m.path),
      );
      for (const m of blocks) m.type = "NewUnit";
      for (const c of d.calls)
        if (blocks.includes(d.modules[c.module])) c.name = "NewUnit";
      const t = d.modules.find(
        (m) => m.path === "model.layers.10.self_attn.q_proj",
      ).tensors[0];
      t.shape[0]++;
      load(d);
      return patterns.hits.repeat.map((h) => h.node.children.length);
    });
    assert.deepEqual(lengths, [10, 69]);
    if (process.argv[3]) {
      await open(process.argv[3]);
      await p.waitForFunction(() => runtime.live(), null, { timeout: 30000 });
      const report = await p.evaluate(() => {
        const groups = patterns.hits.repeat.map((h) => h.node.children.length);
        const shape = T.get(D.results[0]).shape;
        const chips = visible.flatMap((n) => n.design.foot.map((v) => v.s));
        reveal(leaves[E.findIndex((e) => e.op === "Conv")]);
        return { groups, shape, chips };
      });
      assert.deepEqual(report.shape, [1, 192]);
      for (const count of [12, 24, 16]) {
        assert.ok(report.groups.includes(count));
        assert.ok(report.chips.some((s) => s.endsWith("× " + count)));
      }
      assert.ok(await p.locator("#inspect .live [data-live]").count());
    }
    assert.deepEqual(errors, []);
    console.log(
      "Semantic and raw titles, jump, tensor path, dependency levels, variable-width groups and shape explanations OK",
    );
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
