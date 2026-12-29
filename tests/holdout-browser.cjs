const { chromium } = require("playwright-core"),
  assert = require("node:assert/strict"),
  { pathToFileURL } = require("node:url"),
  { resolve } = require("path");
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  try {
    const p = await b.newPage({ viewport: { width: 1280, height: 720 } }),
      errors = [];
    p.on("pageerror", (e) => errors.push(String(e)));
    await p.context().setOffline(true);
    await p.goto(pathToFileURL(resolve(process.argv[2])).href);
    const keys = [
      "jet",
      "mae",
      "wav",
      "seg",
      "mobile",
      "peg",
      "mamba",
      "speech",
      "dino",
      "q3",
      "smol",
      "mask2",
      "mae50",
      "wav50",
      "seg50",
      "mobile50",
      "peg50",
      "mamba50",
      "speech50",
      "dino50",
      "smol50",
      "mask250",
      "mae10",
      "wav10",
      "seg10",
      "mobile10",
      "peg10",
      "mamba10",
      "speech10",
      "dino10",
      "smol10",
      "mask210",
      "mae85",
      "wav85",
      "seg85",
      "mobile85",
      "peg85",
      "mamba85",
      "speech85",
      "dino85",
      "smol85",
      "mask285",
      "maeop",
      "wavop",
      "segop",
      "mobileop",
      "pegop",
      "mambaop",
      "speechop",
      "dinoop",
      "smolop",
      "mask2op",
    ];
    p.setDefaultTimeout(5000);
    assert.equal(await p.locator("#file option").count(), keys.length);
    const outlines = new Map();
    let views = 0,
      levels = 0,
      checks = 0;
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
          // A folded execution prefix and the missing suffix share a
          // wrapper. An external consumer must read from that wrapper.
          for (const n of visible.filter((v) => v.through)) {
            const outer = n.container;
            if (!outer || !frameById.has(outer.id))
              issues.push("lost enclosing submodel");
            const m = moduleOf(outer);
            for (const r of coverage.paths)
              if (r.a === m?.id && r.from !== outer)
                issues.push("output bypasses suffix");
          }
          const active = coverage.highlighted;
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
          if (D.modules.length !== a.length) issues.push("missing modules");
          const boundaries = new Set(
            D.structureFlow.edges.map((v) => v.join("_")),
          );
          if (arcs.some((v) => !boundaries.has(v.join("_"))))
            issues.push("invented projection");
          for (const rect of document.querySelectorAll(
            "#graph .structureCard>rect,#graph .frame>rect",
          )) {
            if (getComputedStyle(rect).strokeDasharray !== "none")
              issues.push("dashed container");
          }
          const stages = Array.from(
            document.querySelectorAll("#stages [data-stage]"),
            (n) => n.title.split(" · ")[0],
          );
          return {
            stages,
            off,
            issues,
            selectedVisible,
            zoom: z,
            title: active?.m.path,
            cards: coverage.boxes.length,
            complete: D.forward.complete,
          };
        });
        assert.deepEqual(snap.issues, [], k + name);
        assert.deepEqual(snap.off, [], k + name);
        assert.ok(snap.selectedVisible, k + name);
        const base = k.replace(/(10|50|85|op)$/, "");
        if (!outlines.has(base)) {
          assert.ok(snap.stages.length, k);
          outlines.set(base, snap.stages);
        }
        assert.deepEqual(snap.stages, outlines.get(base), k + name);
        if (name === "overview") {
          assert.ok(snap.zoom >= 0.6, k + " zoom " + snap.zoom);
          if (!snap.complete) assert.ok(snap.cards > 0, k);
        }
        views++;
        states.push(snap);
      };
      await shot("overview");
      if (i < 12) {
        const nested = await p.evaluate(() =>
          Array.from(document.querySelectorAll("#stages [data-stage]"))
            .filter((el) => {
              const m = architecture.mods.find(
                (v) => v.path === el.title.split(" · ")[0],
              );
              return (
                m &&
                !m.instances.length &&
                m.children.length &&
                m.children.every((c) => !c.instances.length) &&
                m.children.some((c) =>
                  c.children.some((v) => v.instances.length),
                )
              );
            })
            .map((el) => el.dataset.stage),
        );
        for (const id of nested) {
          const link = p.locator('#stages [data-stage="' + id + '"]');
          await link.click();
          assert.equal(
            await link.getAttribute("aria-pressed"),
            "true",
            k + " nested stage",
          );
          await p.click("#reset");
        }
      }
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
      if (await p.evaluate(() => !D.forward.complete)) {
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
        if (await p.isVisible("[data-cut]")) {
          await p.click("[data-cut]");
          await shot("stop");
        }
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
          assert.equal(states.at(-1).title, target, k);
          await p.click("#reset");
        }
      }
      await shot("reset");
      await p.selectOption("#file", { index: i });
      for (let depth = 0; depth < (i < 12 ? 4 : 2); depth++) {
        const res = await p.evaluate((depth) => {
          stop();
          if (depth) {
            const n = visible
              .filter((n) => n.children.length)
              .sort((a, b) => b.len - a.len)[0];
            if (!n) return null;
            toggleNode(n);
          }
          select(root);
          const owners = [],
            ranks = new Map(),
            out = new Map(),
            up = new Map(),
            problems = [],
            empty = [],
            parents = new Map(),
            miss = [];
          for (const n of visible) {
            const id = String(n.id);
            let anc = [];
            for (let c = n.container; c; c = c.container)
              if (frameById.has(c.id)) anc.push(String(c.id));
            parents.set(id, anc);
            for (let j = n.start; j <= n.end; j++) owners[j] = id;
            const e = E[n.start],
              ts = e.outputs;
            if (
              (n.call != null && C[n.call]?.emptyInput) ||
              (n.len === 1 &&
                ts.length &&
                ts.every((t) => t.shape.includes(0)) &&
                !C[n.call]?.firstInputShape)
            ) {
              empty.push(id);
              continue;
            }
            let rank = 0;
            for (let j = n.start; j <= n.end; j++)
              for (const key of E[j].inputs) {
                const [a, b] = key.split(":").map(Number),
                  src = owners[a];
                if (
                  src === id ||
                  !ranks.has(src) ||
                  E[a].outputs[b].shape.includes(0)
                )
                  continue;
                if (!out.has(src)) out.set(src, new Set());
                out.get(src).add(id);
                rank = Math.max(rank, ranks.get(src) + 1);
              }
            ranks.set(id, rank);
          }
          const nodesWith = (cls) =>
            [...document.querySelectorAll("#graph " + cls)]
              .map((n) => n.dataset.node)
              .sort();
          function cmp(label, expected, actual) {
            if (JSON.stringify([...expected].sort()) !== JSON.stringify(actual))
              problems.push([label, [...expected], actual]);
          }
          let tests = 0,
            arrivals = 0,
            ancestorHits = 0,
            spurious = 0,
            offscreen = 0,
            blockedHot = 0,
            clipped = 0;
          play(false);
          const levels = waves.length;
          const wanted = Math.max(...ranks.values()) + 1;
          if (wanted !== levels) problems.push(["levels", wanted, levels]);
          for (let t = 0; t < levels; t++) {
            if (t) tick(t, false);
            const expected = [...ranks.keys()].filter(
              (id) => ranks.get(id) === t,
            );
            const actual = nodesWith(".node.receiving,.node.attempted");
            cmp("tick" + t, expected, actual);
            arrivals += actual.length;
            cmp(
              "failed operator",
              waves[t]
                .filter(
                  (n) => n.start === D.blocked?.event && n.end === n.start,
                )
                .map((n) => String(n.id)),
              nodesWith(".node.attempted"),
            );
            const frames = nodesWith(".frame.flowParent");
            ancestorHits += frames.length;
            cmp(
              "parents" + t,
              new Set(expected.flatMap((id) => parents.get(id))),
              frames,
            );
            spurious += document.querySelectorAll(
              "#graph .structureCard.receiving,#graph .structureCard.downstream,#graph .possible.receiving",
            ).length;
            const [w, h] = dims();
            for (const n of waves[t]) {
              if (n.start === D.blocked?.event && n.end === n.start)
                blockedHot++;
              if (
                n.x * z + x0 < 0 ||
                n.x * z + x0 > w ||
                n.y * z + y0 < 0 ||
                n.y * z + y0 > h
              )
                offscreen++;
              if (
                (n.x - n.w / 2) * z + x0 < 0 ||
                (n.x + n.w / 2) * z + x0 > w ||
                (n.y - n.h / 2) * z + y0 < 0 ||
                (n.y + n.h / 2) * z + y0 > h
              )
                clipped++;
            }
          }
          stop();
          for (const n of visible) {
            if (!ranks.has(String(n.id))) continue;
            select(n);
            const next = out.get(String(n.id)) || [];
            cmp("choose" + n.id, next, nodesWith(".node.downstream"));
            tests++;
          }
          select(root);
          return {
            depth,
            levels,
            arrivals,
            tests,
            ancestorHits,
            spurious,
            empty,
            offscreen,
            clipped,
            blockedHot,
            problems,
          };
        }, depth);

        if (!res) break;
        assert.deepEqual(res.problems, [], k + " depth " + depth);
        assert.equal(
          res.spurious + res.offscreen + res.clipped,
          0,
          k + " depth " + depth,
        );
        levels += res.levels;
        checks += res.tests;
      }
    }
    assert.deepEqual(errors, []);
    console.log({ records: keys.length, views, levels, checks });
  } finally {
    await b.close();
  }
})();
