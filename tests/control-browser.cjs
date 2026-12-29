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
    await p.addInitScript(() => localStorage.setItem("nnde.lang", "zh"));
    await p.goto(pathToFileURL(process.argv[2]).href);
    for (const [i, kept] of [
      [0, 64],
      [1, 80],
    ]) {
      await p.selectOption("#file", { index: i });
      const snapshot = await p.evaluate(() => [
        z,
        IR.controls[0],
        IR.assumptions[0].kind,
        IR.controls.length,
      ]);
      console.log(snapshot);
      assert(
        snapshot[0] >= 0.6 &&
          snapshot[1].selected === kept &&
          snapshot[2] === "argmax" &&
          snapshot[3] === 12,
      );
      await p.locator("#controlPanel select").selectOption({ index: 5 });
      await p.click("#goControl");
      assert(
        await p.evaluate(
          () =>
            selected.start === IR.controls[5].event &&
            IR.exportGraph().operators[selected.start].control.limit === 64,
        ),
      );
      await p.click("#goAssumption");
      assert(await p.evaluate(() => E[selected.start].assumption != null));
      await p.click("#reset");
    }
    await p.selectOption("#file", { index: 2 });
    assert(
      await p.evaluate(
        () =>
          IR.partial &&
          !IR.simulated &&
          $("controlPanel").hidden &&
          $("scenarioPanel").hidden &&
          !D.results.length,
      ),
    );
    await p.selectOption("#file", { index: 3 });
    assert(
      await p.evaluate(
        () =>
          IR.assumptions[0].kind === "max.dim" &&
          IR.assumptions[1].excluded > 0 &&
          IR.controls[0].value === 16,
      ),
    );
    await p.click("#goControl");
    assert(
      await p.evaluate(
        () =>
          selected.start < IR.conditionalFrom &&
          E[selected.start].control.kind === "scalar",
      ),
    );
    await p.click("#language");
    assert(
      (await p.locator("#controlPanel").innerText()).includes(
        "Evaluated expression",
      ),
    );
    await p.selectOption("#file", { index: 5 });
    assert(
      await p.evaluate(
        () => !IR.simulated && IR.partial && IR.controls.length > 0,
      ),
    );
    assert.deepEqual(errors, []);
    console.log("control navigation, provenance, language and reset OK");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
