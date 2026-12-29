const { chromium } = require("playwright-core");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const errors = [];
    p.setDefaultTimeout(6000);
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("request", (r) => {
      if (/^https?:/.test(r.url())) errors.push(r.url());
    });
    await p.context().setOffline(true);
    const base = process.argv[2];
    const open = (f) =>
      p.goto(pathToFileURL(path.resolve(base, f + ".html")).href);
    const loc = (s) => p.locator("#debugDock " + s);
    const index = () => p.evaluate(() => [selected.start, selected.end]);
    await open("demo");
    await p.click("#tryTorch");
    await loc(".dbStart").click();
    assert.deepEqual(await index(), [1, 1]);
    const count = await p.evaluate(() => E.length);
    for (let i = 2; i < count; i++) {
      await p.keyboard.press("]");
      assert.deepEqual(await index(), [i, i]);
    }
    await p.keyboard.press("[");
    assert.deepEqual(await index(), [count - 2, count - 2]);
    await loc("[data-debug-back]").click();
    assert.deepEqual(await index(), [count - 1, count - 1]);
    await p.evaluate(() =>
      reveal(leaves[E.findIndex((e) => e.inputs.length > 1)]),
    );
    await loc('[data-debug-port="0"]').selectOption("1");
    await loc("[data-debug-pin]").first().click();
    assert.equal(
      await p.evaluate(() => traced.k),
      await p.evaluate(() => E[selected.start].inputs[1]),
    );
    const sink = await p.evaluate(() => selected.start);
    const via = await p.evaluate(() => traced.k);
    await loc(".dbDeps button").first().click();
    assert.equal(await p.evaluate(() => tkey), via);
    await loc("[data-debug-back]").click();
    assert.equal(await loc('[data-debug-port="0"]').inputValue(), "1");
    await loc(".dbDeps button").first().click();
    await loc('.dbDeps button[data-debug-event="' + sink + '"]')
      .first()
      .click();
    assert.equal(await loc('[data-debug-port="0"]').inputValue(), "1");
    assert.equal(await p.evaluate(() => tkey), via);
    await open("bad");
    await loc("button.dbAlert").first().click();
    assert.match(
      await loc(".dbWarn").first().textContent(),
      /shapes|size mismatch|mat1/,
    );
    assert.match(
      await loc(".dbSource").first().textContent(),
      /fault.py:.*self.b/,
    );
    assert.equal(await loc(".dbSide").count(), 1);
    await open("nan");
    await loc("button.dbAlert").first().click();
    assert.match(
      await loc(".dbWarn").first().textContent(),
      /NaN × 1 · Inf × 3/,
    );
    await open("demo");
    await p.click("#explore");
    await loc(".dbStart").click();
    await loc("[data-debug-value]").last().click();
    await p.click("#closeValues");
    await p.click("#run");
    await p.click("#zero");
    await p.click("#execute");
    await p.waitForFunction(
      () =>
        !document.getElementById("execute").disabled &&
        !document.getElementById("runner").open,
    );
    const delta = await p.evaluate(() => T.get("0:0").delta);
    assert.ok(
      delta.changed > 0 && delta.max > 0 && delta.run === 1,
      JSON.stringify(delta),
    );
    assert.ok((await loc(".dbDelta").count()) > 0);
    await p.click("#run");
    await p.click("#discard");
    assert.equal(await p.evaluate(() => T.get("0:0").delta), undefined);
    assert.equal(await p.isVisible("#debugDock"), false);
    assert.deepEqual(errors, []);
    console.log(
      "Offline viewer passed",
      count,
      "events, history, branches, error, NaN, ONNX values + rerun + discard",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
