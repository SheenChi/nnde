// Check the actual offline reader, including anonymized and original records.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path"),
  fs = require("node:fs"),
  { pathToFileURL } = require("node:url");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1280, height: 720 } });
    p.setDefaultTimeout(5500);
    const errors = [];
    p.on("pageerror", (e) => errors.push(String(e)));
    await p.context().setOffline(true);
    const summary = {
      records: 0,
      views: 0,
      checks: 0,
      minScale: 10,
      compared: 0,
    };
    for (const file of process.argv.slice(2)) {
      await p.goto(pathToFileURL(path.resolve(file)).href);
      const count = await p.locator("#file option").count(),
        blind = path.basename(file).toLowerCase() === "blind.html";
      const signatures = [];
      for (let i = 0; i < count; i++) {
        await p.selectOption("#file", { index: i });
        const snap = await p.evaluate(() => {
          const fail = (msg) => {
            throw Error(D.name + " · " + msg);
          };
          const doc = IR.exportGraph();
          if (doc.partial && (doc.results.length || !coverage.boxes.length))
            fail("cut");
          if (z < 0.6) fail("overview fit " + z);
          if (!doc.partial && visible.length < 3) fail("opaque overview");
          if (doc.modules.length !== architecture.mods.length)
            fail("lost registration");
          if (
            doc.staticRelations.some(
              (r) =>
                ["localOnly", "inactive"].includes(r.basis) &&
                coverage.paths.some((l) => l.a === r.from && l.b === r.to),
            )
          )
            fail("disabled relation");
          const nodesig = [
            doc.modules.map((m) => m.parent),
            doc.staticRelations.map((r) => [r.from, r.to, r.basis]),
            doc.reads.map((r) => [r.from, r.to, r.key, r.port, r.basis]),
            doc.staticPaths,
            doc.results,
          ];
          const scale = z;
          let views = 0,
            checks = 0;
          for (let depth = 0; depth < 4; depth++) {
            if (depth) {
              const next = visible
                .filter((v) => v.children.length)
                .sort((a, b) => b.len - a.len)[0];
              if (!next) break;
              toggleNode(next);
            }
            views++;
            const arr = visible.concat(coverage.boxes.filter((b) => !b.open));
            for (let j = 0; j < arr.length; j++)
              for (const a of arr.slice(0, j)) {
                const b = arr[j];
                if (
                  Math.abs(a.x - b.x) < (a.w + b.w) / 2 - 1 &&
                  Math.abs(a.y - b.y) < (a.h + b.h) / 2 - 1
                )
                  fail("overlap");
              }
            const owner = [],
              expected = new Map();
            for (const n of visible) {
              if (owner.length !== n.start) fail("gap");
              for (let j = n.start; j <= n.end; j++) owner.push(n.id);
            }
            if (owner.length !== E.length) fail("missing tail");
            for (let j = 0; j < E.length; j++)
              for (const key of E[j].inputs) {
                const a = owner[Number(key.split(":")[0])],
                  b = owner[j];
                if (a === b) continue;
                const id = a + "_" + b;
                if (!expected.has(id)) expected.set(id, []);
                expected.get(id).push(key);
              }
            if (links.size !== expected.size) fail("invented links");
            for (const [id, keys] of expected) {
              const l = links.get(id);
              if (!l || l.reads.map((r) => r.key).join() !== keys.join())
                fail("wrong projected ports");
            }
            for (const t of document.querySelectorAll(
              "#graph .node>text,#graph .structureCard>text",
            )) {
              const rect = t.parentElement.querySelector("rect");
              const box = t.getBBox();
              if (box.x + box.width > +rect.getAttribute("width") + 2)
                fail("label overflow " + t.textContent);
            }
            for (const n of visible) {
              select(n);
              const actual = new Set(
                [...document.querySelectorAll("#graph .node.downstream")].map(
                  (v) => +v.dataset.node,
                ),
              );
              const wanted = new Set(
                [...expected.keys()]
                  .filter((key) => key.startsWith(n.id + "_"))
                  .map((k) => +k.split("_")[1]),
              );
              if (
                actual.size !== wanted.size ||
                [...wanted].some((id) => !actual.has(id))
              )
                fail("highlights " + n.id);
              checks++;
            }
            nodesig.push(visible.map((n) => [n.start, n.end]));
            select(root);
          }
          home();
          return { nodesig, views, checks, scale, source: IR.source };
        });
        assert.equal(
          snap.source,
          blind
            ? "runtime"
            : process.env.NNDE_SOURCE_TEST === "1"
              ? "hypothesis"
              : "meta",
        );
        signatures.push(snap.nodesig);
        if (blind && i < count - 7 && i % 3 === 2) {
          assert.deepEqual(
            snap.nodesig,
            signatures[i - 2],
            "anonymizing must preserve structure, reads, display boundaries and inferred edges",
          );
          summary.compared++;
        }
        if (blind && i > count - 7) {
          assert.deepEqual(snap.nodesig, signatures[count - 7], "renaming");
          summary.compared++;
        }
        summary.records++;
        summary.views += snap.views;
        summary.checks += snap.checks;
        summary.minScale = Math.min(summary.minScale, snap.scale);
      }
      await p.locator("#evidence summary").click();
      const dl = p.waitForEvent("download");
      await p.locator("#evidenceBody button").click();
      const content = JSON.parse(
        fs.readFileSync(await (await dl).path(), "utf8"),
      );
      assert.equal(content.schema, "nnde.graph/1");
      assert.ok(content.reads.length);
      assert.equal(
        content.source,
        blind
          ? "runtime"
          : process.env.NNDE_SOURCE_TEST === "1"
            ? "hypothesis"
            : "meta",
      );
      assert.ok(!content.tensors.some((t) => "values" in t || "sample" in t));
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify(summary));
  } finally {
    await browser.close();
  }
})();
