// Run against the six-model offline acceptance report.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1440, height: 910 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    await p.context().setOffline(true);
    await p.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    assert.equal(await p.locator("#file option").count(), 8);
    for (const [i, query, current, other] of [
      [0, "model.layers.79.self_attn.q_proj", "1×16×8192", "1×128×8192"],
      [2, "audio_tower.layers.23", "26×1024", "13×1024"],
    ]) {
      await p.selectOption("#file", { index: i });
      const result = await p.evaluate(() => [
        patterns.hits.attention.length,
        patterns.hits.residual.length,
        patterns.hits.repeat.map((h) => h.node.children.length),
        visible.map((n) => label(n)),
      ]);
      assert.deepEqual(
        result.slice(0, 3),
        i ? [52, 104, [24, 28]] : [80, 160, [80]],
      );
      if (!i) assert.ok(result[3].includes("DecoderLayer × 80"));
      await p.click("#shapes");
      await p.fill("#shapeSearch", query);
      await p
        .locator("#shapeBody button")
        .getByText(query, { exact: true })
        .click({ timeout: 2500 });
      assert.ok(
        (await p.locator("#inspect .hooked").first().innerText()).includes(
          current,
        ),
      );
      assert.ok(
        (
          await p.locator("#inspect .compare").innerText({ timeout: 2500 })
        ).includes(other),
      );
      assert.equal(await p.evaluate(() => moduleOf(selected)?.path), query);
      await p.click("#reset");
    }
    await p.click("#hubOpen");
    assert.equal(await p.isVisible("#traceMode"), false);
    assert.deepEqual(errors, []);
    console.log(
      "Forward shapes, module jumps, comparison and offline boundaries OK",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
