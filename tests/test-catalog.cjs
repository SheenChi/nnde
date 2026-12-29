const { chromium } = require("playwright-core"),
  assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  try {
    const p = await b.newPage({ viewport: { width: 1280, height: 720 } }),
      errors = [];
    p.setDefaultTimeout(145000);
    const unexpected = [];
    p.on("request", (r) => {
      if (r.url().endsWith("/forward")) unexpected.push(r.url());
    });
    p.on("pageerror", (e) => {
      errors.push(String(e));
      console.error(e.message);
    });
    p.on("response", (r) => {
      if (r.url().endsWith("forward") || r.url().endsWith("catalog"))
        console.log(r.status(), r.url());
    });
    await p.goto(process.argv[2]);
    const raw = [];
    p.on("response", async (r) => {
      if (r.url().endsWith("/catalog") && r.ok()) {
        const doc = await r.json();
        if (doc.events) raw.push(doc);
      }
    });
    for (const [repo, expected] of [
      ["BUT-FIT/diarizen-wavlm-large-s80-md-v2", 599],
      ["TelegramMessenger/TinyASR", 795],
    ]) {
      await p.click("#hubOpen");
      await p.fill("#hubURL", "https://huggingface.co/" + repo);
      await p.click("#hubLoad");
      await p.waitForFunction(
        () =>
          !$("hubDialog").open ||
          !$("catalogPane").hidden ||
          $("hubStatus").classList.contains("failure"),
      );
      if (await p.locator("#catalogPane").isVisible()) {
        const paths = await p.locator("#catalogFile option").allTextContents();
        console.log(paths.length - 1, "available files");
        await p.selectOption("#catalogFile", {
          label: paths.find((v) => v.includes("/zh/")),
        });
        await p.click("#hubLoad");
        await p.waitForFunction(
          () =>
            !$("hubDialog").open ||
            $("hubStatus").classList.contains("failure"),
        );
      }
      console.log(await p.locator("#hubStatus").innerText());
      const s = await p.evaluate(() => [
        D.name,
        D.hf.weights,
        D.modules.length,
        IR.reads.length,
        D.results.length,
        z,
        visible.length,
        D.modules.reduce((a, m) => a + m.tensors.length, 0),
        $("hubDialog").open,
      ]);
      console.log(s);
      assert.equal(s[1], expected);
      assert.equal(s[7], expected);
      assert(!s[8] && s[3] > 100 && s[4] > 0);
      const stats = await p.evaluate((repo) => {
        const doc = IR.exportGraph(),
          a = doc.analysis;
        const fail = (msg) => {
          throw Error(repo + " · " + msg);
        };
        if (
          !a.entry ||
          doc.source !== "hypothesis" ||
          a.reads !== doc.reads.length
        )
          fail("missing evidence");
        if (
          !doc.reads.every(
            (r) =>
              ["sourceHint", "conditional"].includes(r.basis) ||
              (r.basis === "unresolved" &&
                E[r.from].gap &&
                !E[r.from].inputs.length),
          )
        )
          fail("wrong basis");
        if (!E.every((e) => e.src[1] && doc.sourceMap[e.src[0]]))
          fail("missing source");
        const at = (op) => E.findIndex((e) => e.op === op);
        function feeds(from, to) {
          const base = at(from),
            seen = new Set([base]);
          if (base < 0) fail(from);
          for (let i = base + 1; i < E.length; i++)
            if (E[i].inputs.some((k) => seen.has(parseInt(k)))) seen.add(i);
          if (!seen.has(at(to))) fail(from + " → " + to);
        }
        if (repo.startsWith("BUT-")) {
          if (!a.declared || E[at("stack")].inputs.length !== 25)
            fail("all layer outputs");
          for (const pair of [
            ["waveforms", "conv"],
            ["conv", "q_proj"],
            ["q_proj", "stack"],
            ["stack", "weight_sum"],
            ["weight_sum", "proj"],
            ["proj", "lnorm"],
            ["lnorm", "classifier"],
            ["classifier", "activation"],
          ])
            feeds(...pair);
          if (!D.calls.some((c) => c.attr === "conformer.conformer_layer.3"))
            fail("missing repeated blocks");
        } else {
          if (
            a.declared ||
            !a.entry.startsWith("train.") ||
            !D.hf.file.includes("/zh/")
          )
            fail("training entry");
          for (const pair of [
            ["x", "encoder_proj"],
            ["y", "decoder_proj"],
            ["encoder_proj", "do_rnnt_pruning"],
            ["decoder_proj", "do_rnnt_pruning"],
            ["do_rnnt_pruning", "output_linear"],
          ])
            feeds(...pair);
          if (!E[at("encoder_proj")].guards.length) fail("unmarked branch");
        }
        return {
          entry: a.entry,
          reads: a.reads,
          revision: D.hf.revision,
          source: D.hf.source,
        };
      }, repo);
      console.log(stats);
      if (process.env.V)
        await p.screenshot({
          path: process.env.V + "/cat" + expected + ".png",
        });
      await p.evaluate(() =>
        toggleNode(
          visible
            .filter((v) => v.children.length)
            .sort((a, b) => b.len - a.len)[0],
        ),
      );
      assert(await p.evaluate(() => IR.reads.length && visible.length > 1));
      if (process.env.V)
        await p.screenshot({
          path: process.env.V + "/deep" + expected + ".png",
        });
    }
    if (process.argv[3]) {
      assert.equal(raw.length, 2);
      require("fs").writeFileSync(process.argv[3], JSON.stringify(raw));
    }
    assert.deepEqual(errors, []);
    assert.deepEqual(unexpected, []);
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
