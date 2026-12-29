// Viewport state stays independent of the trace and layout.
const canvas = (() => {
  let userView = false,
    last = 0,
    credit = 0.09;
  const pointers = new Map(),
    parents = new Set(),
    receivers = new Set();
  const limit = (v, a, b) => Math.min(b, Math.max(a, v));
  const maxScale = 2.4;
  function minScale() {
    const [w, h] = dims();
    return Math.max(0.001, 0.88 * Math.min(0.9, (w - 36) / W, (h - 54) / H));
  }
  function clampScale(v) {
    return limit(v, minScale(), maxScale);
  }
  function contain() {
    const [w, h] = dims();
    // Keep a substantial part of the graph reachable, even at the edges.
    const padX = Math.min(w * 0.25, W * z * 0.65),
      padY = Math.min(h * 0.25, H * z * 0.65);
    x0 = limit(x0, padX - W * z, w - padX);
    y0 = limit(y0, padY - H * z, h - padY);
  }
  function sync() {
    const lo = minScale();
    const percent =
      (z < 0.1 ? +(z * 100).toFixed(1) : Math.round(z * 100)) + "%";
    $("fit").textContent = percent;
    $("scale").value = (1000 * Math.log(z / lo)) / Math.log(maxScale / lo);
    $("scale").setAttribute("aria-valuetext", percent);
    $("minus").disabled = z <= lo + 0.00001;
    $("plus").disabled = z >= maxScale - 0.00001;
  }
  function adjust(f, point = dims().map((v) => v / 2)) {
    if (!D) return;
    userView = true;
    zoom(f, ...point);
  }
  // A trackpad can emit many changes within one display frame.
  let scheduled = false;
  function paint() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      if (D) transform();
    });
  }
  function pan(dx, dy) {
    userView = true;
    x0 += dx;
    y0 += dy;
    contain();
    paint();
  }
  function follow(n) {
    const [w, h] = dims(),
      x = x0 + z * n.x,
      y = y0 + z * n.y;
    const mx = Math.max(48, (n.w * z) / 2 + 12),
      my = Math.max(42, (n.h * z) / 2 + 10);
    if (x < mx || x > w - mx || y < my || y > h - my - 32) {
      x0 = w / 2 - z * n.x;
      y0 = h / 2 - z * n.y;
      contain();
      transform();
    }
  }
  let priorView = null;
  function endGroup() {
    if (priorView && !userView) {
      [z, x0, y0] = priorView;
      transform();
    }
    priorView = null;
  }
  function followGroup(level, lead, choice) {
    endGroup();
    if (userView || choice || level.length < 2) {
      if (isDetailed() || userView || choice) follow(lead);
      return;
    }
    const [w, h] = dims(),
      xs = level.map((v) => v.x - v.w / 2),
      ys = level.map((v) => v.y - v.h / 2);
    const l = Math.min(...xs),
      r = Math.max(...level.map((v) => v.x + v.w / 2));
    const t = Math.min(...ys),
      b = Math.max(...level.map((v) => v.y + v.h / 2));
    const roomW = w - 36,
      roomH = h - 82;
    if (
      l * z + x0 >= 15 &&
      r * z + x0 <= w - 15 &&
      t * z + y0 >= 12 &&
      b * z + y0 <= h - 60
    )
      return;
    if (roomH < 90) return follow(lead);
    // Fit the whole dependency level once. Do not override manual zoom.
    const fit = Math.min(roomW / (r - l), roomH / (b - t));
    priorView = [z, x0, y0];
    z = Math.min(z, fit);
    x0 = w / 2 - ((l + r) * z) / 2;
    y0 = (h - 44) / 2 - ((t + b) * z) / 2;

    transform();
  }
  function key(e) {
    if (!["0", "1", "=", "+", "-", "_"].includes(e.key)) return false;
    e.preventDefault();
    if (e.key === "0") frame(null);
    else if (e.key === "1") adjust(1 / z);
    else adjust(["-", "_"].includes(e.key) ? 1 / 1.12 : 1.12);
    return true;
  }
  function wheel(e) {
    if (!D) return;
    e.preventDefault();
    const pinch = e.ctrlKey || e.metaKey;
    const unit = e.deltaMode === 1 ? 18 : e.deltaMode === 2 ? 240 : 1;
    if (
      !pinch &&
      ($("panWheel").checked ||
        e.shiftKey ||
        Math.abs(e.deltaX) > Math.abs(e.deltaY))
    ) {
      const swap = e.shiftKey && !e.deltaX;
      return pan(
        -unit * (swap ? e.deltaY : e.deltaX),
        -unit * (swap ? 0 : e.deltaY),
      );
    }
    if (!e.deltaY) return;
    const now = performance.now();
    // The rate budget absorbs trackpad bursts and inertial tails. A tiny
    // pixel delta must never be treated as a full mouse-wheel detent.
    credit = Math.min(
      0.095,
      credit + Math.max(0, now - last) * (pinch ? 0.0018 : 0.0008),
    );
    last = now;
    const step = limit(
      -e.deltaY * unit * (pinch ? 0.009 : 0.0008),
      -credit,
      credit,
    );
    if (Math.abs(step) < 0.00001) return;
    credit -= Math.abs(step);
    const r = $("graph").getBoundingClientRect();
    adjust(Math.exp(step), [e.clientX - r.left, e.clientY - r.top]);
  }
  function touch() {
    const [a, b] = pointers.values(),
      r = $("graph").getBoundingClientRect();
    return {
      mid: [(a.x + b.x) / 2 - r.left, (a.y + b.y) / 2 - r.top],
      span: Math.hypot(a.x - b.x, a.y - b.y),
    };
  }
  function gestures() {
    const g = $("graph");
    g.addEventListener("wheel", wheel, { passive: false });
    // WebKit on macOS can deliver native gesture events for trackpad pinches.
    let previousScale = 1;
    g.addEventListener(
      "gesturestart",
      (e) => {
        e.preventDefault();
        previousScale = e.scale || 1;
      },
      { passive: false },
    );
    g.addEventListener(
      "gesturechange",
      (e) => {
        e.preventDefault();
        if (pointers.size > 1 || !Number.isFinite(e.scale) || e.scale <= 0)
          return;
        const rect = g.getBoundingClientRect();
        const focus =
          e.clientX && e.clientY
            ? [e.clientX - rect.left, e.clientY - rect.top]
            : undefined;
        adjust(limit(e.scale / previousScale, 0.9, 1.11), focus);
        previousScale = e.scale;
      },
      { passive: false },
    );
    g.onpointerdown = (e) => {
      if (e.button !== 0 || pointers.size >= 2) return;
      if (timer) pause();
      moved = pointers.size > 0;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    };
    window.addEventListener("pointermove", (e) => {
      const old = pointers.get(e.pointerId);
      if (!old) return;
      const dx = e.clientX - old.x,
        dy = e.clientY - old.y;
      if (!moved && Math.hypot(dx, dy) < 4) return;
      moved = true;
      const before = pointers.size === 2 ? touch() : null;
      old.x = e.clientX;
      old.y = e.clientY;
      if (!before) return pan(dx, dy);
      const after = touch();
      if (before.span > 5 && after.span > 5)
        adjust(limit(after.span / before.span, 0.88, 1.14), before.mid);
      pan(after.mid[0] - before.mid[0], after.mid[1] - before.mid[1]);
    });
    for (const name of ["pointerup", "pointercancel"])
      window.addEventListener(name, (e) => pointers.delete(e.pointerId));
    window.addEventListener("blur", () => pointers.clear());
  }
  function beginFrame() {
    parents.clear();
    receivers.clear();
    for (const id of wave || []) {
      for (let v = nodes.get(id)?.container; v; v = v.container)
        parents.add(v.id);
    }
    if (
      !wave &&
      selected !== root &&
      (IR.source !== "hypothesis" || D.hf?.analysis?.entry)
    ) {
      for (const l of links.values())
        if (
          hot(l) === 1 &&
          !coverage.emptyLink(l) &&
          !coverage.empty(nodes.get(l.b))
        )
          receivers.add(l.b);
    }
  }
  function state(n, open) {
    if (open) return parents.has(n.id) ? "flowParent" : "";
    if (coverage.empty(n))
      return n === selected ? "emptyCall chosen" : "emptyCall";
    if (
      wave?.has(n.id) &&
      D.blocked &&
      n.start === n.end &&
      n.end === D.blocked.event
    )
      return "attempted chosen";
    if (wave?.has(n.id))
      return (
        "receiving" +
        (n.in.length ? " arrival" : "") +
        (n === selected ? " current" : "")
      );
    if (receivers.has(n.id)) return "downstream";
    if (n === selected) return "chosen";
    return wave ? "waiting" : "";
  }
  function exportStyle(svg) {
    const css = getComputedStyle($("view"));
    svg.setAttribute(
      "style",
      "font-family:Arial,sans-serif;background:" + css.backgroundColor,
    );
    // Inline the active palette so the exported SVG works without the page.
    const src = $("graph").querySelectorAll("rect,text,path,circle");
    svg.querySelectorAll("rect,text,path,circle").forEach((el, i) => {
      const style = getComputedStyle(src[i]);
      for (const k of ["fill", "stroke", "stroke-width"])
        el.setAttribute(k, style.getPropertyValue(k));
    });
  }
  function init() {
    const setTheme = (v) => {
      document.documentElement.dataset.theme = v;
      for (const b of $("themes").querySelectorAll("button"))
        b.setAttribute("aria-pressed", b.dataset.theme === v);
      locale.save("theme", v);
    };
    for (const b of $("themes").querySelectorAll("button"))
      b.onclick = () => setTheme(b.dataset.theme);
    setTheme(locale.get("theme") || "mist");
    for (const id of ["dots", "panWheel"]) {
      const control = $(id);
      control.checked = (locale.get(id) ?? (id === "dots" ? "1" : "0")) === "1";
      control.onchange = () => {
        locale.save(id, control.checked ? "1" : "0");
        if (id === "dots")
          $("view").classList.toggle("plain", !control.checked);
      };
      control.onchange();
    }
    $("plus").onclick = () => adjust(1.12);
    $("minus").onclick = () => adjust(1 / 1.12);
    $("one").onclick = () => adjust(1 / z);
    $("fit").onclick = () => frame(null);
    $("scale").oninput = (e) => {
      const lo = minScale();
      adjust((lo * (maxScale / lo) ** (+e.target.value / 1000)) / z);
    };
    gestures();
  }
  return {
    init,
    paint,
    key,
    sync,
    beginFrame,
    state,
    exportStyle,
    contain,
    clampScale,
    follow,
    followGroup,
    endGroup,
    manual: () => userView,
    auto: () => {
      userView = false;
    },
  };
})();
