const { chromium } = require("playwright-core"),
  { pathToFileURL } = require("url"),
  assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  try {
    const p = await b.newPage({ viewport: { width: 1280, height: 720 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(String(e)));
    p.setDefaultTimeout(4500);
    await p.context().setOffline(true);
    await p.goto(pathToFileURL(process.argv[2]).href);
    let paired = 0,
      steps = 0,
      diffs = 0;
    for (let i = 0; i < (await p.locator("#file option").count()); i++) {
      await p.selectOption("#file", { index: i });
      const metrics = await p.evaluate(() => IR.exportGraph().comparison);
      if (!metrics) {
        assert.equal(await p.locator(".cmpRates").count(), 0);
        continue;
      }
      paired++;
      assert.equal(
        await p.locator(".cmpRates b").first().innerText(),
        String(metrics.tp),
      );
      if (metrics.fp) {
        await p.locator(".cmpDiff summary").first().click();
        const button = p.locator(".cmpDiff button").first();
        const target = await button.getAttribute("data-reveal");
        await button.click();
        assert.equal(await p.evaluate(() => String(selected.id)), target);
        assert.match(
          await p.locator("#inspect .cmp").innerText(),
          /本次输入未经过|Not observed/,
        );
        diffs++;
        await p.evaluate(() => home());
      }
      const loop = await p.evaluate(
        () => visible.find((n) => C[n.call]?.containers?.length > 1)?.id,
      );
      if (loop != null) {
        await p.evaluate((id) => select(allNodes[id]), loop);
        const go = p.locator(".cmpSteps button").last();
        const target = await go.getAttribute("data-reveal");
        await go.click();
        assert.equal(await p.evaluate(() => String(selected.id)), target);
        assert.match(await p.locator("#inspect").innerText(), /CPU/);
        steps++;
      }
    }
    assert.deepEqual(errors, []);
    assert.equal(paired, 7);
    assert.ok(steps && diffs);
    console.log({ paired, steps, diffs });
  } finally {
    await b.close();
  }
})();
