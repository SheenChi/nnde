const assert = require("node:assert/strict");
const { chromium } = require("playwright-core"),
  fs = require("fs"),
  { pathToFileURL } = require("node:url"),
  { resolve } = require("path");
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  try {
    const p = await b.newPage({ viewport: { width: 1440, height: 900 } }),
      errors = [];
    p.on("pageerror", (e) => errors.push(String(e)));
    await p.context().setOffline(true);
    await p.goto(pathToFileURL(resolve(process.argv[2])).href);
    const keys = [
      "led",
      "long",
      "re",
      "olm",
      "qmoe",
      "audio",
      "can",
      "mod",
      "de",
      "mask",
      "owl",
      "gran",
    ];
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i],
        states = [];
      await p.selectOption("#file", { index: i });
      const shot = async (name) => {
        await p.evaluate(
          () =>
            new Promise((res) =>
              requestAnimationFrame(() => requestAnimationFrame(() => res())),
            ),
        );
        const snap = await p.evaluate(() => {
          const a = architecture.mods,
            v = visible.concat(coverage.boxes.filter((g) => !g.open)),
            issues = [];
          const overlap = (n, m) =>
            Math.min(n.x + n.w / 2, m.x + m.w / 2) -
              Math.max(n.x - n.w / 2, m.x - m.w / 2) >
              1 &&
            Math.min(n.y + n.h / 2, m.y + m.h / 2) -
              Math.max(n.y - n.h / 2, m.y - m.h / 2) >
              1;
          for (let j = 0; j < v.length; j++)
            for (let o = 0; o < j; o++)
              if (overlap(v[j], v[o]))
                issues.push("overlap " + v[j].id + "," + v[o].id);
          let end = 0;
          const expected = new Map();
          for (const n of visible) {
            if (n.start !== end) issues.push("gap");
            end = n.end + 1;
          }
          if (end !== E.length) issues.push("end gap");
          for (let i = 0; i < E.length; i++)
            for (const key of E[i].inputs) {
              const src = ownerAt[first(key)],
                dst = ownerAt[i];
              if (src === dst) continue;
              const pair = src + "_" + dst;
              if (!expected.has(pair)) expected.set(pair, new Set());
              expected.get(pair).add(key);
            }
          if (
            links.size !== expected.size ||
            [...links.values()].some(
              (l) =>
                l.keys.length !== expected.get(l.id)?.size ||
                l.keys.some((key) => !expected.get(l.id)?.has(key)),
            )
          )
            issues.push("wrong tensor projection");
          const guessed = coverage.boxes.map((g) => [
            g.id,
            g.m.path,
            g.members.length,
            g.open,
            g.status,
          ]);
          const sources = new Set(
            D.structureFlow.edges.map((e) => e.join("_")),
          );
          if (
            !coverage.paths.every((r) =>
              sources.has([r.a, r.b, r.line].join("_")),
            )
          )
            issues.push("unfounded structural arc");
          if (architecture.mods.length !== D.modules.length)
            issues.push("lost registrations");
          const active = coverage.highlighted;
          const seen = new Set(
            a.filter(
              (m) =>
                m.instances.length ||
                D.forward.rows.some((r) => r.path === m.path),
            ),
          );
          for (const m of seen) if (m.up) seen.add(m.up);
          const missing = a.filter(
            (m) => !seen.has(m) && (!m.up || seen.has(m.up)),
          );
          const included = new Set(coverage.boxes.flatMap((g) => g.members));
          const lost = missing
            .filter((m) => !included.has(m))
            .map((m) => m.path);
          const off = [
            ...document.querySelectorAll(
              "#graph .structureCard > text, #graph .node > text",
            ),
          ]
            .filter((t) => {
              const b = t.getBBox(),
                width = +t.parentElement
                  .querySelector("rect")
                  .getAttribute("width");
              return b.x + b.width > width + 2;
            })
            .map((t) => t.textContent);
          const boxes = coverage.boxes.map((g) => g.m.id);
          const arcs = coverage.paths.map((r) => [r.a, r.b, r.line]);
          const ids = new Set(visible.map((n) => n.id));
          const bad = coverage.boxes.filter(
            (g) =>
              ids.has(g.id) ||
              g.start !== undefined ||
              g.members.some((m) => m.instances.length),
          );
          if (bad.length) issues.push("fake call");
          let selectedVisible = true;
          if (active) {
            const [w, h] = dims();
            selectedVisible =
              active.x * z + x0 >= 0 &&
              active.x * z + x0 < w &&
              active.y * z + y0 >= 0 &&
              active.y * z + y0 < h;
          }
          return {
            lost,
            off,
            issues,
            selectedVisible,
            zoom: +z.toFixed(3),
            width: W,
            height: H,
            title: active?.m.path,
            real: visible.map((n) => [story.text(n), n.id]),
            edgeCount: links.size,
            guessed,
            arcs,
            boxes,
            missing: missing.length,
          };
        });
        states.push({ name, ...snap });
        assert.deepEqual(
          snap.issues,
          [],
          k + "/" + name + " " + snap.issues[0],
        );
        assert.deepEqual(snap.off, []);
        assert(snap.selectedVisible);
      };
      await shot("overview");
      for (let j = 0; j < 3; j++) {
        const ok = await p.evaluate(() => {
          const n = visible
            .filter((n) => n.children.length)
            .sort((a, b) => b.len - a.len)[0];
          if (n) toggleNode(n);
          return !!n;
        });
        if (!ok) break;
        await shot("trace" + j);
      }
      await p.click("#reset");
      if (await p.evaluate(() => !!D.blocked)) {
        assert(states[0].arcs.length > 0);
        for (let j = 0; j < 5; j++) {
          const ok = await p.evaluate(() => {
            const g = coverage.boxes
              .filter((g) => !g.open && g.expandable)
              .sort(
                (a, b) =>
                  b.members.reduce((n, m) => n + m.total, 0) -
                  a.members.reduce((n, m) => n + m.total, 0),
              )[0];
            if (!g) return false;
            document
              .querySelector('[data-expand-static="' + g.id + '"]')
              .dispatchEvent(new MouseEvent("click", { bubbles: true }));
            return true;
          });
          if (!ok) break;
          await shot("static" + j);
        }
        await p.click("#reset");
        await p.click("[data-cut]");
        await shot("stop");
        await p.click("#reset");
        const targets = await p.evaluate(() => {
          const a = architecture.mods.filter(
            (m) =>
              !m.children.length &&
              !m.instances.length &&
              m.path &&
              !D.forward.rows.some((r) => r.path === m.path),
          );
          return [
            ...new Set(
              [a[0], a[Math.floor(a.length * 0.5)], a.at(-1)]
                .filter(Boolean)
                .map((m) => m.path),
            ),
          ];
        });
        let j = 0;
        for (const target of targets) {
          await p.fill("#search", target);
          const id = await p.evaluate(
            (path) => architecture.mods.find((m) => m.path === path).id,
            target,
          );
          await p.click('#moduleList [data-mid="' + id + '"]');
          await shot("jump" + j++);
          assert.equal(states.at(-1).title, target);
          await p.click("#reset");
        }
      }
      await shot("reset");
      console.log(k, states.length, "views passed");
    }
    await p.setViewportSize({ width: 1280, height: 720 });

    for (const [i, k, t] of [
      [0, "led", "led.decoder.layers.1"],
      [1, "long", "encoder.layer.6"],
      [2, "re", "reformer.encoder.layers.2"],
      [3, "olm", "model.layers.0.mlp.experts.37"],
      [4, "qmoe", "model.layers.0.mlp.experts.52"],
    ]) {
      await p.selectOption("#file", { index: i });
      await p.click("#reset");
      const state = async (name) => {
        await p.evaluate(
          () =>
            new Promise((res) =>
              requestAnimationFrame(() => requestAnimationFrame(res)),
            ),
        );
        const a = await p.evaluate(() => {
          const [w, h] = dims();
          const available = [
              ...visible,
              ...coverage.boxes.filter((g) => !g.open),
            ],
            box = coverage.highlighted;
          return {
            z: +z.toFixed(2),
            steps: visible.length,
            cards: available.length,
            fits: available.filter(
              (g) =>
                (g.x - g.w / 2) * z + x0 >= 0 &&
                (g.y - g.h / 2) * z + y0 >= 0 &&
                (g.x + g.w / 2) * z + x0 <= w &&
                (g.y + g.h / 2) * z + y0 <= h,
            ).length,
            highlighted: box?.m.path,
            selectedIsOpen: box?.open,
            parent: box?.container?.m?.path,
            arcs: coverage.paths.map((r) => [r.a, r.b]),
            overlap: available
              .filter((g) => {
                let t = document.querySelector("#mini");
                if (t.hasAttribute("hidden")) return false;
                let r = t.getBoundingClientRect(),
                  v = $("view").getBoundingClientRect();
                return (
                  (g.x + g.w / 2) * z + x0 > r.left - v.left &&
                  (g.y + g.h / 2) * z + y0 > r.top - v.top &&
                  (g.x - g.w / 2) * z + x0 < w &&
                  (g.y - g.h / 2) * z + y0 < h
                );
              })
              .map((g) => g.id),
          };
        });
        if (name !== "home") assert.equal(a.highlighted, t);
        if (name === "fit") {
          assert(a.z >= 0.65);
          assert(a.selectedIsOpen);
          assert(a.fits >= 3);
        }
      };
      await state("home");
      await p.fill("#search", t);
      const id = await p.evaluate(
        (t) => architecture.mods.find((m) => m.path === t).id,
        t,
      );
      await p.locator('#moduleList [data-mid="' + id + '"]').click();
      await state("focus");
      await p
        .locator('[data-expand-static="m' + id + '"]')
        .click({ timeout: 3500 });
      await state("inside");
      await p.click("#home");
      await state("fit");
      if (await p.isVisible("#fullExtent")) {
        await p.click("#fullExtent");
        assert(
          await p.evaluate(() => {
            const [w, h] = dims();
            return z * W <= w + 1 && z * H <= h + 1;
          }),
        );
      }
      const next = p.locator("#location .scopeNav button").last();
      const path = await next.getAttribute("title");
      await next.click();
      assert.equal(await p.evaluate(() => coverage.highlighted?.m.path), path);
    }

    await p.selectOption("#file", { index: 0 });
    const check = await p.evaluate(() => {
      const { blocked, ...raw } = D;
      load({
        ...raw,
        events: [],
        calls: [],
        forward: { ...raw.forward, complete: false, rows: [], inputs: {} },
        results: [],
        registrationOnly: true,
        failure: "Plan failed",
        names: {},
      });
      const m = architecture.mods.at(-1);
      return [
        coverage.boxes.length > 0,
        coverage.paths.length > 0,
        visible.length,
        $("play").disabled,
        coverage.jump(m),
        coverage.highlighted?.m === m,
      ];
    });
    assert.deepEqual(check, [true, true, 0, true, true, true]);
    await p.selectOption("#file", { index: 12 });
    const counts = await p.evaluate(() => {
      const all = [...callNodes.values()].filter((n) =>
        /\.experts\.\d+$/.test(C[n.call]?.attr),
      );
      const empty = all.filter((n) => coverage.empty(n));
      const sample = empty[0];
      reveal(sample);
      play(false);
      const idle = !wave?.has(sample.id) && !waves.flat().includes(sample);
      stop();
      const active = all.find((n) => !coverage.empty(n));
      reveal(active);
      play(false);
      const lit = wave?.has(active.id) === true;
      stop();
      return [all.length, empty.length, idle, lit];
    });
    assert.deepEqual(counts, [1024, 416, true, true]);
    assert.deepEqual(errors, []);
    console.log(
      "Deep navigation, registration-only graph and zero-element playback passed",
    );
  } finally {
    await b.close();
  }
})();
