const { chromium } = require("playwright-core");
const assert = require("node:assert/strict"),
  { pathToFileURL } = require("node:url");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1280, height: 720 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    await p.context().setOffline(true);
    await p.goto(pathToFileURL(process.argv[2]).href);
    const count = await p.evaluate(() => {
      const rep = visible.find(
        (n) => n.kind === "repeat" && n.children.length >= 5,
      );
      if (!IR.simulated || !rep || z < 0.6) return 0;
      toggleNode(rep);
      return rep.children.length;
    });
    assert(count >= 5);
    const step = p.locator(".depthNav input");
    const mid = Math.ceil(count / 2);
    await step.fill(String(mid));
    await step.press("Enter");
    assert.equal(await step.inputValue(), String(mid));
    await p.locator(".depthNav button").last().click();
    assert.equal(await step.inputValue(), String(mid + 1));
    const index = await p
      .locator("#scenarioPanel select")
      .evaluate((el) => el.selectedIndex);
    assert(index > 0);
    await p.locator("#goAssumption").click();
    const r = await p.evaluate(() => {
      const a = IR.assumptions[E[selected.start].assumption],
        g = IR.exportGraph(),
        bar = $("trail");
      return {
        name: selected.name,
        event: selected.start,
        index: E[selected.start].assumption,
        visible: visible.length,
        z,
        binding:
          g.operators[a.event].conditional &&
          g.assumptions[E[selected.start].assumption].event ===
            selected.start &&
          g.tensors.some((t) => t.basis === "scenario") &&
          g.reads.some((r) => r.basis === "scenario"),
        inView:
          selected.x * z + x0 > 0 &&
          selected.x * z + x0 < dims()[0] &&
          selected.y * z + y0 > 0 &&
          selected.y * z + y0 < dims()[1],
        fits: bar.scrollWidth <= bar.clientWidth + 1 && bar.clientHeight < 55,
        buttons: document.querySelectorAll("#inspect .steps button").length,
      };
    });
    console.log({ count, mid, ...r });
    assert(
      r.binding &&
        r.index === index &&
        r.inView &&
        r.fits &&
        r.z >= 0.7 &&
        r.buttons <= 12,
    );
    await p.click("#reset");
    assert(await p.locator(".depthNav").isHidden());
    await p.selectOption("#file", { index: 1 });
    assert(
      await p.evaluate(
        () =>
          IR.simulated &&
          IR.assumptions.some((a) => a.counts.includes(0)) &&
          z >= 0.6,
      ),
    );
    await p.selectOption("#file", { index: 2 });
    assert(
      await p.evaluate(
        () =>
          !IR.simulated &&
          IR.partial &&
          $("scenarioPanel").hidden &&
          IR.modules.length > 0,
      ),
    );
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
