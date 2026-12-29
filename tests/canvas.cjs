// Run with a forward demo and the static Space directory.
const { chromium } = require("playwright-core");
const { pathToFileURL } = require("node:url");
const path = require("node:path"),
  fs = require("node:fs"),
  http = require("node:http"),
  assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  const server = http.createServer((req, res) => {
    if (req.url !== "/") {
      res.writeHead(404);
      res.end();
      return;
    }
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    fs.createReadStream(path.join(process.argv[3], "index.html")).pipe(res);
  });
  try {
    const p = await b.newPage({ viewport: { width: 1440, height: 900 } });
    const issues = [];
    p.on("pageerror", (e) => issues.push(e.message));
    p.on("request", (r) => {
      if (r.url().startsWith("https:") || r.method() !== "GET")
        issues.push(r.url());
    });
    p.setDefaultTimeout(5000);
    await p.addInitScript(() => localStorage.setItem("nnde.lang", "zh"));
    await p.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    const zoom = () => p.evaluate(() => z);
    const initial = await zoom();
    const burst = await p.evaluate(() => {
      const r = $("graph").getBoundingClientRect(),
        x = 340,
        y = 290;
      const wheel = (dy) =>
        $("graph").dispatchEvent(
          new WheelEvent("wheel", {
            deltaY: dy,
            clientX: x + r.left,
            clientY: y + r.top,
            cancelable: true,
          }),
        );
      const anchor = (x - x0) / z,
        base = z;
      wheel(-1);
      const tiny = z / base;
      for (let i = 0; i < 120; i++) wheel(-130);
      return { tiny, ratio: z / base, drift: Math.abs(anchor - (x - x0) / z) };
    });
    assert.ok(burst.tiny > 1 && burst.tiny < 1.003);
    assert.ok(burst.ratio < 1.2 && burst.drift < 0.001, JSON.stringify(burst));
    await p.keyboard.press("0");
    assert.equal(await zoom(), initial);
    await p.keyboard.press("1");
    assert.equal(await zoom(), 1);
    await p.evaluate(() => {
      for (let i = 0; i < 120; i++) $("minus").click();
    });
    assert.ok((await zoom()) >= initial * 0.68);
    await p.evaluate(() => {
      for (let i = 0; i < 120; i++) $("plus").click();
    });
    assert.ok((await zoom()) <= 2.401);
    await p.click("#fit");
    assert.equal(await zoom(), initial);
    const pinch = await p.evaluate(() => {
      const send = (type, id, x) =>
        $("graph").dispatchEvent(
          new PointerEvent(type, {
            pointerId: id,
            pointerType: "touch",
            clientX: x,
            clientY: 300,
            bubbles: true,
          }),
        );
      const prev = z;
      send("pointerdown", 51, 400);
      send("pointerdown", 52, 600);
      send("pointermove", 52, 620);
      send("pointerup", 52, 620);
      send("pointerup", 51, 400);
      return z / prev;
    });
    assert.ok(Math.abs(pinch - 1.1) < 0.001);
    await p.click("#reset");
    await p.selectOption("#file", { index: 2 });
    await p.click("#next");
    await p.click("#next");
    await p.click("#next");
    const active = () =>
      p.evaluate(() => [beat, selected.id, visible.map((n) => n.id)]);
    const current = await active();
    assert.equal(await p.locator(".node.receiving").count(), 1);
    assert.ok((await p.locator(".frame.flowParent").count()) > 0);
    await p.click("#language");
    assert.match(await p.innerText(".caption"), /26×2048/);
    assert.match(await p.innerText("#narration"), /Masked fusion/);
    assert.deepEqual(await active(), current);
    await p.click("#appearance");
    for (const theme of ["paper", "sand", "mist", "night"]) {
      await p.click('[data-theme="' + theme + '"]');
      assert.equal(
        await p.evaluate(() => document.documentElement.dataset.theme),
        theme,
      );
    }
    await p.click("#dots");
    await p.click("#panWheel");
    await p.keyboard.press("Escape");
    assert.deepEqual(await active(), current);
    const pan = await p.evaluate(() => {
      const prev = z,
        x = x0,
        y = y0;
      $("graph").dispatchEvent(
        new WheelEvent("wheel", { deltaY: 30, deltaX: 8, cancelable: true }),
      );
      return [prev === z, x !== x0 || y !== y0];
    });
    assert.deepEqual(pan, [true, true]);
    await p.click("#language");
    assert.match(await p.innerText("#narration"), /按掩码融合/);
    await p.click("#language");
    await p.reload();
    assert.deepEqual(
      await p.evaluate(() => [
        document.documentElement.lang,
        document.documentElement.dataset.theme,
        $("view").classList.contains("plain"),
        $("panWheel").checked,
      ]),
      ["en", "night", true, true],
    );
    await p.click("#shapes");
    assert.match(await p.innerText("#shapeTitle"), /Forward shapes/);
    await p.click("#shapeClose");
    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    await p.goto("http://127.0.0.1:" + server.address().port + "/");
    await p.click("#language");
    await p.click("#hubOpen");
    assert.ok(await p.isHidden("#traceMode"));
    await p.click("#hubClose");
    await p.click("#example");
    await p.click("#execute");
    await p.waitForFunction(() => runtime.live());
    assert.ok(await p.locator("#inspect .live").count());
    const leftover = await p.evaluate(() =>
      document.body.innerText
        .split("\n")
        .filter((v) => v !== "中文" && /[一-龥]/.test(v)),
    );
    assert.deepEqual(leftover, []);
    assert.deepEqual(issues, []);
    console.log(
      "Wheel burst, anchor, pinch, limits, themes, languages, in-place highlight and static HTTP inference OK",
      burst,
    );
  } finally {
    server.close();
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
