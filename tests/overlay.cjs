// Run offline against the eight exported Forward records.
const { chromium } = require("playwright-core");
const { pathToFileURL } = require("node:url");
const { resolve } = require("node:path");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1440, height: 900 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.setDefaultTimeout(6000);
    await page.context().setOffline(true);
    await page.addInitScript(() => localStorage.setItem("nnde.lang", "zh"));
    await page.goto(pathToFileURL(resolve(process.argv[2])).href);
    const select = async (i) => page.selectOption("#file", { index: i });
    const verify = async () =>
      page.evaluate(() => {
        const bad = [];
        if (
          document.querySelectorAll("[data-evidence][data-structure]")
            .length !== coverage.boxes.length
        )
          bad.push("card count");
        const all = new Set(visible);
        for (const g of coverage.boxes) {
          if (g.members.some((m) => m.instances.length))
            bad.push(g.id + " observed");
          if (
            all.has(g) ||
            nodes.has(g.id) ||
            g.start !== undefined ||
            g.keys !== undefined
          )
            bad.push(g.id + " fake event");
          if (![g.x, g.y, g.w, g.h].every(Number.isFinite)) bad.push("layout");
        }
        for (const r of coverage.paths) {
          if (
            !r.to.ghost ||
            links.has(r.from.id + "_" + r.to.id) ||
            r.keys.length
          )
            bad.push("inferred tensor");
          if (
            !D.structureFlow.edges.some(
              ([a, b, l]) => a === r.a && b === r.b && l === r.line,
            )
          )
            bad.push("missing provenance");
        }
        for (const l of links.values()) {
          for (const k of l.keys)
            if (
              !U.get(k)?.some(
                (i) => ownerAt[i] === l.b && ownerAt[first(k)] === l.a,
              )
            )
              bad.push("unobserved link");
        }
        return bad;
      });
    for (let i = 0; i < 8; i++) {
      await select(i);
      assert.deepEqual(await verify(), []);
      const initial = await page.evaluate(() => [
        E.length,
        T.size,
        D.results.length,
        !!D.blocked,
        coverage.boxes.length,
        coverage.paths.length,
      ]);
      assert.equal(initial[3], i < 4);
      if (i >= 4) continue;
      assert.equal(initial[2], 0);
      assert(initial[4] > 0);
      if (i !== 3) assert(initial[5] > 0);
      assert(
        await page.evaluate(() => {
          play(false);
          const good = waves
            .flat()
            .every((n) => !n.ghost && n.end <= D.blocked.event);
          stop();
          return good;
        }),
      );
      await page.click("[data-context]");
      assert.equal(await page.locator("#graph [data-structure]").count(), 0);
      await page.click("[data-context]");
      assert.deepEqual(
        await page.evaluate(() => [
          E.length,
          T.size,
          D.results.length,
          !!D.blocked,
          coverage.boxes.length,
          coverage.paths.length,
        ]),
        initial,
      );
      await page.click("[data-cut]");
      assert(
        await page.evaluate(
          () =>
            selected.start === D.blocked.event &&
            selected.end === D.blocked.event,
        ),
      );
      assert.deepEqual(await verify(), []);
    }
    await select(0);
    const range = await page.evaluate(
      () => coverage.boxes.find((g) => g.members.length === 31).id,
    );
    const boundary = () =>
      page.evaluate(
        (key) =>
          coverage.paths
            .filter((r) => [r.from.id, r.to.id].includes(key))
            .map((r) => [r.a, r.b]),
        range,
      );
    const before = await boundary();
    assert(before.length >= 2);
    await page.click('[data-expand-static="' + range + '"]');
    assert.deepEqual(await boundary(), before);
    assert.deepEqual(await verify(), []);
    const path = "model.layers.27.block_sparse_moe.experts.6.w2";
    await page.fill("#search", path);
    await page.click("#moduleList [data-mid]");
    await page.waitForFunction(() => coverage.highlighted && z >= 0.67);
    assert.equal(await page.evaluate(() => coverage.highlighted.m.path), path);
    assert(
      await page.evaluate(
        () =>
          tkey === null && !edge && $("inspect").innerText.includes("forward"),
      ),
    );
    assert.deepEqual(await verify(), []);
    await page.click("#language");
    assert.match(await page.locator("#coverage").innerText(), /Unverified/);
    await page.click("#axis");
    assert.deepEqual(await verify(), []);
    await page.click("#reset");
    // Legacy metadata can recover structural branches, never an invented arrow.
    assert(
      await page.evaluate(() => {
        const { structureFlow, ...raw } = records[0];
        load({ ...raw, name: "blind/run" });
        return (
          coverage.boxes.length > 0 &&
          coverage.paths.length === 0 &&
          coverage.boxes.every((c) => c.status === "unknown")
        );
      }),
    );
    assert.deepEqual(errors, []);
    console.log(
      "Eight overlays, trace isolation, navigation, playback, legacy metadata and range boundaries OK",
    );
  } finally {
    await browser.close();
  }
})();
