// Live acceptance test. All model-specific expectations live in the tests.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const [file, save] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1450, height: 930 },
    });
    const issues = [],
      requests = [];
    page.on("pageerror", (e) => issues.push(e.message));
    page.on("request", (r) => {
      if (/^https?:/.test(r.url())) requests.push(r.url());
    });
    await page.goto(pathToFileURL(path.resolve(file)).href);
    assert.equal(requests.length, 0);
    await page.click("#hubChoose");
    await page.fill("#hubURL", "https://huggingface.co/Qwen/Qwen3-ASR-1.7B");
    await page.click("#hubLoad");
    await page.waitForFunction(
      () => !document.querySelector("#hubLoad").disabled,
      null,
      { timeout: 100000 },
    );
    assert.equal(
      await page.isVisible("#hubDialog"),
      false,
      await page.textContent("#hubStatus"),
    );
    assert.ok(!requests.some((s) => /\.(safetensors|bin)($|\?)/.test(s)));
    const status = await page.evaluate(() => ({
      meta: D.hf,
      initial: selected === root && !isDetailed(),
      count: E.length,
      totals: E.reduce((a, e) => {
        a[e.op] = (a[e.op] || 0) + 1;
        return a;
      }, {}),
      results: D.results.map((k) => T.get(k).shape),
      merge: E.find((e) => e.op === "Masked Scatter").inputs.map(
        (k) => E[first(k)],
      ),
    }));
    assert.ok(status.initial);
    assert.equal(status.meta.weights, 708);
    assert.deepEqual(
      status.meta.sections.map((s) => s.count),
      [24, 28],
    );
    assert.equal(status.totals.Add, 104);
    assert.equal(status.totals.Softmax, 52);
    assert.equal(await page.evaluate(() => patterns.hits.attention.length), 52);
    // The forward trace has three ports: embedding, expanded mask, features.
    assert.equal(status.merge.length, 3);
    assert.match(status.merge[0].op, /embed_tokens/);
    assert.equal(status.merge[1].op, "构造掩码");
    assert.deepEqual(status.merge[1].inputs, status.merge[0].inputs);
    assert.deepEqual(
      status.merge[1].outputs[0].shape,
      status.merge[0].outputs[0].shape,
    );
    assert.equal(status.merge[2].outputs[0].shape.at(-1), 2048);
    assert.deepEqual(status.results, [["B", "S", 151936]]);
    assert.ok(status.meta.source);
    console.log(
      "Read",
      status.meta.audit.reduce((s, r) => s + r.bytes, 0),
      "metadata bytes with",
      requests.length,
      "requests",
    );
    if (save) {
      const dl = page.waitForEvent("download");
      await page.click("#saveHF");
      await (await dl).saveAs(save);
    }
    await page
      .locator("#inspect .steps")
      .last()
      .getByRole("button", { name: "17", exact: true })
      .click();
    const go = async (name) => {
      const id = await page.evaluate(
        (name) => visible.find((n) => label(n) === name)?.id,
        name,
      );
      assert.ok(Number.isInteger(id), name);
      await page
        .locator('#graph .node[data-node="' + id + '"] [data-toggle]')
        .click({ timeout: 4000 });
    };
    await go("Self Attention");
    assert.ok(
      await page.evaluate(() => visible.some((n) => n.name === "q_norm")),
    );
    await go("Attention 计算");
    assert.ok(
      await page.evaluate(() => visible.some((n) => n.name === "Softmax")),
    );
    assert.equal(
      await page.evaluate(() =>
        path(selected).some((n) => n.name === "解码层 17"),
      ),
      true,
    );
    await page.click("#reset");
    for (let i = 0; i < 52; i++) {
      await page.locator("#inspect .steps button").nth(i).click();
      const valid = await page.evaluate(
        (i) =>
          selected.name.endsWith(" " + (i < 24 ? i + 1 : i - 23)) &&
          isDetailed() &&
          visible.every((n) => Number.isFinite(n.x + n.y + n.w + n.h)),
        i,
      );
      assert.ok(valid, "layer " + i);
      await page.click("#reset");
    }
    assert.deepEqual(issues, []);
    console.log(
      "All 52 layers, nested attention, overview and offline JSON export OK",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
