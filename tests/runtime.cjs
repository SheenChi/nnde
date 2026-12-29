// Run the self-contained viewer from file:// in a network-disabled browser.
// ports.onnx is Add(src,bias) → Where(mask,biased,src) → TopK(result,k).
const { chromium } = require("playwright-core");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
    headless: true,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1440, height: 900 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (r) => {
      if (/^https?:/.test(r.url())) errors.push(r.url());
    });
    await page.context().setOffline(true);
    await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    const run = async (ok = true) => {
      await page.click("#execute");
      await page.waitForFunction(
        () => !document.getElementById("execute").disabled,
      );
      assert.equal(
        await page.isVisible("#runner"),
        !ok,
        await page.textContent("#runStatus"),
      );
    };
    await page.click("#example");
    await run();
    assert.deepEqual(
      await page.evaluate(() => [
        IR.source,
        IR.valueBasis("3:0"),
        IR.reads.every((r) => r.basis === "onnx"),
      ]),
      ["onnx", "runtime", true],
    );
    const selected = async () =>
      page.evaluate(() => [selected.id, [...openGroups]]);
    const ports = () =>
      page
        .locator("[data-live]")
        .evaluateAll((els) => els.map((b) => b.dataset.live));
    assert.deepEqual(await ports(), ["x", "scores"]);
    await page.evaluate(() =>
      reveal(leaves[E.findIndex((e) => e.op === "Mul")]),
    );
    assert.deepEqual(await ports(), ["positive", "gate", "mixed"]);
    const current = await selected();
    const value = () => page.evaluate(() => T.get("3:0").values[0][1]);
    assert.ok(Math.abs((await value()) - 1 / (1 + Math.exp(-1))) < 1e-6);
    await page.click('[data-live="mixed"]');
    const downloading = page.waitForEvent("download");
    await page.click("#saveTensor");
    const file = await (await downloading).path();
    await page.click("#closeValues");
    await page.click("#run");
    await page.fill("textarea", "[1,2]");
    await run(false);
    assert.match(await page.textContent("#runStatus"), /requires 8/i);
    assert.ok((await value()) > 0.7);
    await page.setInputFiles('[data-input="0"]', {
      name: "input.npy",
      mimeType: "application/octet-stream",
      buffer: require("node:fs").readFileSync(file),
    });
    await run();
    assert.deepEqual(await selected(), current);
    assert.ok((await value()) > 0.49 && (await value()) < 0.5);
    await page.click("#run");
    await page.click("#zero");
    await run();
    assert.equal(await value(), 0);
    await page
      .locator("#graph [data-edge]")
      .first()
      .evaluate((el) =>
        el.dispatchEvent(new MouseEvent("click", { bubbles: true })),
      );
    assert.ok((await ports()).length);
    await page.click("#run");
    await page.click("#discard");
    assert.equal(await page.locator("[data-live]").count(), 0);
    assert.equal(await page.evaluate(() => T.get("3:0").values), undefined);
    assert.notEqual(await page.evaluate(() => IR.valueBasis("3:0")), "runtime");
    await page.setInputFiles("#upload", path.join(__dirname, "ports.onnx"));
    await page.waitForFunction(() => D.name === "ports.onnx");
    await page.click("#run");
    await page.setInputFiles("#npz", path.join(__dirname, "ports.npz"));
    await run();
    assert.deepEqual(await ports(), ["src", "mask", "values", "indices"]);
    assert.deepEqual(
      await page.evaluate(() => D.results.map((k) => T.get(k).values)),
      [
        [
          [1, 1],
          [5, 2],
          [7, 5],
        ],
        [
          [0, 1],
          [1, 0],
          [1, 0],
        ],
      ],
    );
    await page.evaluate(() =>
      reveal(leaves[E.findIndex((e) => e.op === "TopK")]),
    );
    assert.deepEqual(await ports(), ["result", "k", "values", "indices"]);
    await page.click('[data-live="k"]');
    assert.equal((await page.textContent("#numbers")).trim(), "[0]2");
    await page.click("#closeValues");
    await page.click("#run");
    await page.click("#random");
    await page.fill('[data-i="0"]', "3");
    await page.fill('[data-i="1"]', "2");
    await run(false);
    assert.match(await page.textContent("#runStatus"), /dynamic dimension/i);
    await page.click("#cancelRun");
    await page.selectOption("#file", "0");
    assert.equal(await page.locator("[data-live]").count(), 0);
    await page.selectOption("#file", "1");
    assert.deepEqual(await ports(), ["src", "mask", "values", "indices"]);
    if (process.argv[3]) {
      // Self-contained viewer built from tests/ports.onnx and tests/ports.npz.
      await page.goto(pathToFileURL(path.resolve(process.argv[3])).href);
      await page.waitForSelector('[data-live="indices"]');
      assert.deepEqual(await ports(), ["src", "mask", "values", "indices"]);
      await page.locator(".journey button").first().click();
      assert.deepEqual(await ports(), ["src", "bias", "biased"]);
      await page.getByRole("button", { name: /→ Where #/ }).click();
      assert.deepEqual(await ports(), ["mask", "biased", "src", "result"]);
      await page.getByRole("button", { name: /→ TopK #/ }).click();
      const initial = await selected();
      await page.click("#run");
      await page.click("#zero");
      await run();
      assert.deepEqual(await page.evaluate(() => T.get(D.results[0]).values), [
        [0, 0],
        [0, 0],
        [0, 0],
      ]);
      await page.click("#run");
      await page.click("#restoreInput");
      await run();
      assert.deepEqual(await page.evaluate(() => T.get(D.results[0]).values), [
        [1, 1],
        [5, 2],
        [7, 5],
      ]);
      assert.deepEqual(await selected(), initial);
      console.log(
        "Embedded model and NPZ, auto-run, dependency navigation and input reset OK",
      );
    }
    assert.deepEqual(errors, []);
    console.log(
      "Offline ONNX inference, intermediate values, NPY roundtrip, NPZ, ordered ports, dynamic dimensions and rerun state OK",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
