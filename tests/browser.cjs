// Run against the packaged offline HTML. No data server is required.
const { chromium } = require("playwright-core");
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const [pageFile, ...models] = process.argv.slice(2);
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
    page.on("pageerror", (err) => errors.push(err.message));
    page.on("request", (r) => {
      if (/^https?:/.test(r.url())) errors.push("Network: " + r.url());
    });
    await page.setContent(fs.readFileSync(pageFile, "utf-8"), {
      timeout: 60000,
    });
    const verify = () =>
      page.evaluate(() => {
        let end = 0;
        for (const n of visible) {
          if (n.start !== end || !Number.isFinite(n.x + n.y + n.w + n.h))
            throw Error("Invalid interval or geometry");
          end = n.end + 1;
        }
        if (end !== E.length) throw Error("Missing events");
        const ids = new Set();
        E.forEach((e, i) => {
          for (const k of e.inputs) {
            const from = ownerAt[first(k)],
              to = ownerAt[i];
            if (from === to) continue;
            const id = from + "_" + to;
            ids.add(id);
            if (!links.get(id)?.set.has(k)) throw Error("Missing edge " + k);
          }
        });
        if (ids.size !== links.size) throw Error("Spurious edge");
        return [
          D.name,
          E.length,
          architecture.mods.length,
          visible.map((n) => n.id),
          [...ids],
        ];
      });
    const count = await page.locator("#file option").count();
    for (let i = 0; i < count + models.length; i++) {
      if (i < count) await page.selectOption("#file", String(i));
      else {
        await page.locator("#upload").setInputFiles(models[i - count]);
        await page.waitForFunction(
          (i) => document.getElementById("file").value === String(i),
          i,
          { timeout: 30000 },
        );
      }
      const initial = await verify();
      assert.ok(
        await page.evaluate(
          () => selected === root && !isDetailed() && !annotations,
        ),
      );
      if (await page.isVisible("#annotate")) {
        await page.click("#annotate");
        assert.deepEqual(await verify(), initial);
        await page.click("#annotate");
      }
      console.log(
        ...initial.slice(0, 3),
        await page.evaluate(() =>
          Object.fromEntries(
            Object.entries(patterns.hits).map(([k, v]) => [k, v.length]),
          ),
        ),
      );
      for (const type of [
        "residual",
        "attention",
        "repeat",
        "split",
        "merge",
      ]) {
        const row = page.locator('[data-pattern="' + type + '"]');
        if (!(await row.count())) continue;
        await row.locator("summary").click();
        await row.locator(".matches button").first().click();
        await verify();
        await page.click("#reset");
      }
      for (let k = 0; k < 4; k++) {
        const expanded = await page.evaluate(() => {
          const n = visible
            .filter((x) => x.children.length)
            .sort((a, b) => b.len - a.len)[0];
          if (!n) return false;
          toggleNode(n);
          return true;
        });
        if (!expanded) break;
        await verify();
      }
      await page.click("#reset");
      assert.deepEqual(await verify(), initial);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
