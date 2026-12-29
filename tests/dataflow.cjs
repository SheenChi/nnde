// Offline acceptance. The viewer alone runs the portable demo checks.
// Optionally pass the Projects and Forward reports for recorded regressions.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const [viewer, projects, forward] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    p.setDefaultTimeout(8000);
    await p.context().setOffline(true);
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("request", (r) => {
      if (/^https?:/.test(r.url())) errors.push(r.url());
    });
    await p.addInitScript(() => localStorage.setItem("nnde.lang", "zh"));
    const open = (name) => p.goto(pathToFileURL(path.resolve(name)).href);
    const toggle = (text) =>
      p
        .locator(".node")
        .filter({ hasText: text })
        .locator("[data-toggle]")
        .first()
        .click();
    const choose = (index) => p.selectOption("#file", { index });
    const exact = () =>
      p.evaluate(() => {
        const expected = new Map();
        for (const [i, e] of E.entries())
          for (const k of e.inputs) {
            const a = ownerAt[first(k)],
              b = ownerAt[i];
            if (a === b) continue;
            const id = a + "_" + b;
            if (!expected.has(id)) expected.set(id, new Set());
            expected.get(id).add(k);
          }
        return (
          expected.size === links.size &&
          [...links.values()].every((l) => {
            const keys = expected.get(l.id);
            return (
              keys?.size === l.keys.length &&
              l.keys.every((k) => keys.has(k)) &&
              l.text === edgeName(l)
            );
          })
        );
      });
    await open(viewer);
    assert.equal(await p.locator("#file option").count(), 0);
    await p.click("#explore");
    await p.waitForFunction(() => runtime.live());
    // Values independently obtained with onnx.reference.ReferenceEvaluator.
    const values = await p.evaluate(() => T.get(D.results[0]).values.flat());
    assert.equal(values.length, 4);
    for (const [i, x] of [
      0.01058671, 0.23973863, 0.01794845, 0.7317262,
    ].entries())
      assert.ok(Math.abs(x - values[i]) < 1e-6);
    assert.deepEqual(
      await p.evaluate(() => [
        E.length,
        patterns.hits.residual.length,
        visible.find((n) => n.kind === "repeat").children.length,
      ]),
      [25, 3, 3],
    );
    await toggle("重复块");
    assert.ok(await exact());
    assert.ok(!(await p.textContent("#graph")).includes("值投影 V"));
    const id = await p.evaluate(
      () =>
        [...links.values()].find((l) => l.section.edges.length === 3).section
          .edges[0].id,
    );
    await p.locator('#graph [data-bundle="' + id + '"] .label').click();
    assert.equal(await p.locator(".branchLink").count(), 3);
    await p.locator(".branchLink").first().click();
    assert.deepEqual(
      await p.evaluate(() =>
        [...document.querySelectorAll("[data-live]")].map(
          (b) => b.dataset.live,
        ),
      ),
      ["embedding"],
    );
    assert.ok(
      await p.evaluate(() =>
        [...document.querySelectorAll("[data-op-jump]")].every((b) =>
          [edge.a, edge.b].includes(ownerAt[+b.dataset.opJump]),
        ),
      ),
    );
    await toggle("ReLU");
    assert.ok(await exact());
    assert.ok(
      await p.evaluate(() =>
        visible.some((n) => n.kind === "op" && E[n.start].op === "Relu"),
      ),
    );
    await p.click("#startPage");
    await p.click("#resume");
    assert.ok(await exact());
    await p.click("#startPage");
    await p.click("#preview");
    await p.waitForFunction(() => runtime.live() && !$("runner").open);
    assert.equal(await p.locator("#file option").count(), 1);
    // The same graph must survive an unrelated file and graph name.
    await p.evaluate(async () => {
      const file = new File(
        [
          Uint8Array.from(atob($("layerBytes").textContent), (c) =>
            c.charCodeAt(0),
          ),
        ],
        "unrelated-843.onnx",
      );
      await read(file);
    });
    assert.ok(await exact());
    assert.equal(await p.evaluate(() => patterns.hits.repeat.length), 1);
    console.log(
      "Offline nested demo, reference values, shared ports, rerun and renamed file OK",
    );
    if (projects) {
      await open(projects);
      await toggle("准备输入张量");
      assert.ok(await exact());
      const branch = await p.evaluate(() => {
        const l = [...links.values()].find(
          (l) =>
            l.keys.length === 1 &&
            l.keys[0] === "6:0" &&
            l.section.keys.length === 2,
        );
        const group = document.querySelector(
            '#graph [data-edge="' + l.id + '"]',
          ),
          line = group.querySelector(".line");
        for (let s = 2; s < line.getTotalLength(); s += 2) {
          const { x, y } = line
            .getPointAtLength(s)
            .matrixTransform(line.getScreenCTM());
          if (document.elementFromPoint(x, y)?.closest("[data-edge]") === group)
            return { x, y, title: group.querySelector("title").textContent };
        }
      });
      assert.match(branch.title, /seq_len/);
      assert.doesNotMatch(branch.title, /input_signal/);
      await p.mouse.click(branch.x, branch.y);
      assert.deepEqual(await p.evaluate(() => edge.keys), ["6:0"]);
      assert.doesNotMatch(await p.innerText("#inspect"), /input_signal/);
      await choose(2);
      assert.ok(
        await p.evaluate(() => {
          for (const n of [...visible]) {
            if (!n.children.length) continue;
            toggleNode(n);
            const l = [...links.values()].find(
              (l) => l.section.keys.length > l.keys.length,
            );
            if (l) {
              select(nodes.get(l.a), l.keys[0], l);
              const displayed = [
                ...document.querySelectorAll("#inspect [data-key]"),
              ].map((b) => b.dataset.key);
              return (
                displayed.length === l.keys.length &&
                displayed.every((k) => l.set.has(k))
              );
            }
            home();
          }
          return false;
        }),
      );
      for (const i of [5, 6, 7]) {
        await choose(i);
        assert.ok(await exact());
        const stages = await p.evaluate(() =>
          visible.map((n) => story.text(n)).filter((x) => /^阶段 /.test(x)),
        );
        assert.equal(new Set(stages).size, 4);
        await p.click("#language");
        assert.equal(
          await p.evaluate(
            () => visible.filter((n) => /^Stage /.test(story.text(n))).length,
          ),
          4,
        );
        await p.click("#language");
      }
      console.log(
        "Independent hit target, exact branch inspector and distinct stages OK",
      );
    }
    if (forward) {
      await open(forward);
      await choose(2);
      assert.deepEqual(
        await p.evaluate(() =>
          ["audio_mask", "hidden_states"].map((name) => {
            const l = [...links.values()].find((l) =>
              l.keys.some((k) => tname(k) === name),
            );
            return document
              .querySelector('#graph [data-edge="' + l.id + '"] .line')
              .hasAttribute("stroke-dasharray");
          }),
        ),
        [true, false],
      );
      await p
        .locator(".node")
        .filter({ hasText: "按掩码融合" })
        .first()
        .click();
      await p.click("#traceKey");
      const pin = () => p.evaluate(() => traced?.k);
      assert.equal(await pin(), "1317:0");
      await toggle("文本解码");
      assert.ok(await exact());
      assert.equal(await pin(), "1317:0");
      assert.ok(
        await p.evaluate(
          () =>
            traced.related.size > 8 &&
            [...links.values()].some(
              (l) => l.keys.includes(traced.k) && l.mark === 1,
            ),
        ),
      );
      await p.click("#names");
      await p.click("#language");
      await p.click("#axis");
      await p.evaluate(() => {
        toggleNode(selected);
        reveal(leaves[1400]);
      });
      assert.equal(await pin(), "1317:0");
      await p.click("#reset");
      assert.equal(await pin(), "1317:0");
      await p.click("#play");
      await p.keyboard.press("Escape");
      assert.equal(await pin(), "1317:0");
      await p.keyboard.press("Escape");
      assert.equal(await pin(), undefined);
      await p.click("#language");
      await p.click("#names");
      await choose(6);
      await p.locator(".node").filter({ hasText: "视觉编码" }).first().click();
      await p.click("#traceKey");
      assert.equal(await p.evaluate(() => shape(traced.k)), "1×768");
      await choose(0);
      assert.equal(await pin(), undefined);
      console.log(
        "Mask semantics, pin across layout/selection/playback, default port and record reset OK",
      );
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
