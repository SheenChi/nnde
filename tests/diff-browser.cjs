// Exercise the pre-recorded regression pair through the shipped, offline viewer.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1440, height: 940 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("request", (r) => {
      if (/^https?:/.test(r.url())) errors.push(r.url());
    });
    await p.context().setOffline(true);
    p.setDefaultTimeout(7000);
    await p.goto(pathToFileURL(process.argv[2]).href);
    assert.equal(await p.getAttribute("html", "lang"), "en");
    assert.match(await p.innerText("#landing h1"), /data flows/i);
    await p.click("#language");
    assert.equal(await p.getAttribute("html", "lang"), "zh-CN");
    await p.reload();
    assert.equal(await p.getAttribute("html", "lang"), "zh-CN");
    await p.click('[data-gx="0"]');
    await p.waitForSelector(".dxJump");
    assert.equal(await p.locator('[data-diff="first"]').count(), 1);
    assert.deepEqual(
      await p.evaluate(() => [
        D.diff.rows.length,
        D.diff.first,
        D.diff.rows.find((r) => r.key === D.diff.first).bad,
      ]),
      [983, "52:0", 80],
    );
    await p.click(".dxJump");
    assert.equal(await p.evaluate(() => selected.start), 52);
    assert.equal(await p.locator(".dxMatrix").count(), 1);
    await p.click(".dxParents button");
    assert.equal(await p.evaluate(() => selected.start), 49);
    await p.click(".dxJump");
    await p.click('[data-action="swap"]');
    await p.waitForSelector(".dxOk");
    assert.deepEqual(
      await p.evaluate(() => [
        selected.start,
        D.diff.first,
        D.diff.rows.length,
      ]),
      [52, null, 983],
    );
    await p.click("#language");
    assert.match(await p.innerText("#diffDock"), /paired ports passed/);
    await p.click('[data-action="swap"]');
    await p.waitForSelector(".dxJump");
    await p.click(".dxJump");
    assert.doesNotMatch(await p.innerText("body"), /[\u3400-\u9fff]/);
    await p.click('[data-action="toggle"]');
    assert.equal(await p.locator('[data-diff="first"]').count(), 0);
    for (const i of [2, 3, 4]) {
      await p.click("#startPage");
      await p.click('[data-gx="' + i + '"]');
      await p.waitForSelector("#landing", { state: "hidden" });
      assert.ok(
        await p.evaluate(() => !D.diff && links.size > 0 && E.length > 10),
      );
      assert.equal(await p.isVisible("#diffDock"), false);
      assert.doesNotMatch(await p.innerText("body"), /[\u3400-\u9fff]/);
    }
    assert.deepEqual(errors, []);
    console.log(
      "Offline Tensor Diff, 983 paired ports, branch navigation, control, locale and gallery passed",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
