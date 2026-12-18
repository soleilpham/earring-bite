/* Shared chart/card renderer for ML training-session report pages
 * (chew-sweep-results, iseating, ischewing, foodtexture). Pure vanilla-JS
 * DOM/SVG building, no charting library, no CDN dependency -- same
 * self-contained approach the original chew_sweep_results.html used.
 *
 * Each session page includes this file, then calls these functions with
 * its OWN data (there is no single "renderSessionReport(everything)"
 * entry point on purpose -- the four sessions have different numbers of
 * targets/models/metrics, and a one-function-fits-all API would just push
 * that variability into a pile of conditional branches here instead).
 */
const SR = (function () {
  "use strict";

  function el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "text") e.textContent = v;
      else e.setAttribute(k, v);
    }
    children.forEach((c) => c && e.appendChild(c));
    return e;
  }

  function svgEl(tag, attrs = {}, ...children) {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    children.forEach((c) => c && e.appendChild(c));
    return e;
  }

  const fmt = (v, d = 3) => (v == null ? "–" : Number(v).toFixed(d));
  const pct = (v) => (v == null ? "–" : (v * 100).toFixed(1) + "%");

  // Fixed categorical order, matches session_report.css --series-1..4.
  const SERIES_COLORS = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)", "var(--series-5)", "var(--series-6)"];
  function colorForIndex(i) {
    return SERIES_COLORS[i % SERIES_COLORS.length];
  }

  // 5-point star polygon path, centered at (cx,cy) -- used by lineChart's
  // per-series `marker: "star"` to visually call out a single distinguished
  // point (e.g. a finalized/tuned checkpoint's real test score) among a
  // field of plain circles.
  function starPath(cx, cy, outerR, innerR) {
    const pts = [];
    for (let i = 0; i < 10; i++) {
      const angle = (Math.PI / 5) * i - Math.PI / 2;
      const r = i % 2 === 0 ? outerR : innerR;
      pts.push(`${cx + r * Math.cos(angle)},${cy + r * Math.sin(angle)}`);
    }
    return `M${pts.join("L")}Z`;
  }

  function withTooltip(holder, svg) {
    const tooltip = el("div", { class: "tooltip" });
    holder.appendChild(svg);
    holder.appendChild(tooltip);
    return {
      show(ev, text) {
        const box = svg.getBoundingClientRect();
        tooltip.textContent = text;
        tooltip.style.left = ev.clientX - box.left + "px";
        tooltip.style.top = ev.clientY - box.top - 10 + "px";
        tooltip.classList.add("show");
      },
      hide() {
        tooltip.classList.remove("show");
      },
    };
  }

  // ---------- Hero stat card: one big headline number ----------
  function heroStat(container, { tagText, dotColor, label, value, suffix, combo, stats }) {
    const card = el("div", { class: "hero-card" });
    card.appendChild(
      el(
        "div",
        { class: "hero-tag" },
        el("span", { class: "hero-dot", style: `background:${dotColor}` }),
        el("span", { text: tagText })
      )
    );
    card.appendChild(el("p", { class: "hero-label", text: label }));
    const hv = el("p", { class: "hero-value" });
    hv.innerHTML = value + (suffix ? `<sup>${suffix}</sup>` : "");
    card.appendChild(hv);
    if (combo) card.appendChild(el("p", { class: "hero-combo", text: combo }));
    if (stats && stats.length) {
      const row = el("div", { class: "stat-row" });
      stats.forEach(([k, v]) =>
        row.appendChild(el("div", { class: "stat" }, el("div", { class: "k", text: k }), el("div", { class: "v", text: v })))
      );
      card.appendChild(row);
    }
    container.appendChild(card);
    return card;
  }

  // ---------- Multi-series line chart (e.g. metric vs. window size) ----------
  // series: [{label, color, points: [{x, y}]}]
  // `endLabels` direct-labels each line at its right end (identity without
  // relying on colour alone -- required as relief when a series colour is
  // below 3:1 on the surface). Labels are drawn in TEXT ink, not the series
  // colour; the line's own end marker sitting beside the label is what
  // carries identity. `xLabel` names the x axis under the ticks.
  // `refLine: {y, label}` draws a horizontal annotation (chance level, a
  // control baseline) in muted ink -- it is a reference, not a series, so it
  // never takes a categorical colour or a legend entry.
  // `yMin`/`yMax` pin the y domain. Without them the scale pads 25% past the
  // data, which on a bounded metric (F1, accuracy) draws axis space that
  // cannot exist -- a -0.11 tick under an F1 chart invites the reader to
  // believe the scale, so bounded metrics should pass yMin: 0.
  // `xTickFmt` is optional and defaults to the previous behaviour (the raw x
  // plus xSuffix). It exists so a caller can plot a CATEGORICAL x -- an ordered
  // list of parameter values -- as evenly spaced indices while the axis still
  // reads "db"/"power" or "600"/"1200" instead of "0"/"1". Even spacing is the
  // honest choice for a marginal: the grid samples those values, it does not
  // claim a continuous relationship between them.
  function lineChart(container, { series, yFmt = (v) => fmt(v), xSuffix = "s", showLegend = true,
                                  endLabels = false, xLabel = null, refLine = null,
                                  yMin = null, yMax = null, maxXTicks = 7,
                                  xTickFmt = null }) {
    // Drop points with a missing/non-numeric y (e.g. a metric key absent from
    // some results file) instead of letting undefined flow into the
    // Math.min/max scale below -- that poisons y0/y1/ticks/path with NaN for
    // the whole chart, not just the missing point.
    series = series
      .map((s) => ({ ...s, points: s.points.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y)) }))
      .filter((s) => s.points.length > 0);
    if (series.length === 0) {
      const wrap = el("div", {}, el("p", { class: "desc", text: "no data" }));
      container.appendChild(wrap);
      return wrap;
    }
    const W = 480,
      H = 240,
      padL = 40,
      padR = endLabels ? 76 : 14,
      padT = 14,
      padB = xLabel ? 52 : 40;
    const plotW = W - padL - padR,
      plotH = H - padT - padB;
    const allX = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
    const allY = series.flatMap((s) => s.points.map((p) => p.y));
    const yMin0 = Math.min(...allY),
      yMax0 = Math.max(...allY);
    const yPad = (yMax0 - yMin0) * 0.25 || 0.05;
    const y0 = Number.isFinite(yMin) ? yMin : yMin0 - yPad,
      y1 = Number.isFinite(yMax) ? yMax : yMax0 + yPad;
    const xScale = (x) => padL + ((x - allX[0]) / (allX[allX.length - 1] - allX[0] || 1)) * plotW;
    const yScale = (y) => padT + plotH - ((y - y0) / (y1 - y0 || 1)) * plotH;

    const wrap = el("div", {});
    if (showLegend && series.length > 1) {
      const legend = el("div", { class: "legend" });
      series.forEach((s) =>
        legend.appendChild(
          el("div", { class: "legend-item" }, el("span", { class: "legend-dot", style: `background:${s.color}` }), el("span", { text: s.label }))
        )
      );
      wrap.appendChild(legend);
    }

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", height: H });
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const y = y0 + (i / ticks) * (y1 - y0);
      const py = yScale(y);
      svg.appendChild(svgEl("line", { x1: padL, x2: W - padR, y1: py, y2: py, class: "gridline" }));
      svg.appendChild(svgEl("text", { x: padL - 6, y: py + 3, class: "axistext", "text-anchor": "end" })).textContent = yFmt(y);
    }
    // One tick per distinct x is fine for a handful of window sizes, but a
    // dense series (e.g. one raw sample per timestep, ~200+ points) would
    // draw that many overlapping labels, which visually merges into a
    // solid blur/bar rather than readable ticks -- cap at ~7 evenly-spaced
    // ticks regardless of how many distinct x values exist.
    const maxTicks = maxXTicks;
    const xTickValues =
      allX.length <= maxTicks
        ? allX
        : Array.from({ length: maxTicks }, (_, i) => allX[Math.round((i * (allX.length - 1)) / (maxTicks - 1))]);
    const xTickY = xLabel ? H - 24 : H - 10;
    [...new Set(xTickValues)].forEach((x) => {
      svg.appendChild(svgEl("text", { x: xScale(x), y: xTickY, class: "axistext", "text-anchor": "middle" })).textContent =
        xTickFmt ? xTickFmt(x) : x + xSuffix;
    });
    if (xLabel) {
      svg.appendChild(svgEl("text", { x: padL + plotW / 2, y: H - 6, class: "axistext", "text-anchor": "middle" })).textContent = xLabel;
    }
    if (refLine && Number.isFinite(refLine.y)) {
      const ry = yScale(refLine.y);
      svg.appendChild(
        svgEl("line", { x1: padL, x2: W - padR, y1: ry, y2: ry, stroke: "var(--text-muted)",
                        "stroke-width": 1.5, "stroke-dasharray": "5 4" })
      );
      if (refLine.label) {
        // Right-anchored at the plot edge: the left of a line chart is where
        // the series start and is usually the busiest part of the plot.
        svg.appendChild(
          svgEl("text", { x: W - padR - 4, y: ry - 4, "text-anchor": "end",
                          style: "font-size:10px; fill:var(--text-muted)" })
        ).textContent = refLine.label;
      }
    }

    const holder = el("div", { style: "position:relative" });
    const tt = withTooltip(holder, svg);
    series.forEach((s) => {
      const pts = [...s.points].sort((a, b) => a.x - b.x);
      // A lone-point series (e.g. a single finalized checkpoint's score) has
      // no line to draw -- a 1-command "M x,y" path is a no-op anyway, but
      // skip creating it so it's not a stray no-op element in the DOM.
      let path = null;
      if (pts.length > 1) {
        const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.x)},${yScale(p.y)}`).join(" ");
        path = svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": 2 });
        svg.appendChild(path);
      }
      // Per-point markers (+ hover) only for sparse series -- for a dense
      // raw signal (many samples) they'd overlap into a solid blob and
      // slow down rendering for no visual benefit; the line + a
      // whole-series hover is enough there.
      if (pts.length <= 40) {
        pts.forEach((p) => {
          const cx = xScale(p.x),
            cy = yScale(p.y);
          const marker =
            s.marker === "star"
              ? svgEl("path", { d: starPath(cx, cy, 7, 3), fill: s.color })
              : svgEl("circle", { cx, cy, r: 4, fill: s.color });
          marker.addEventListener("mousemove", (ev) => tt.show(ev, `${s.label} @ ${p.x}${xSuffix}: ${yFmt(p.y)}`));
          marker.addEventListener("mouseleave", tt.hide);
          svg.appendChild(marker);
        });
      } else if (path) {
        path.addEventListener("mousemove", (ev) => tt.show(ev, s.label));
        path.addEventListener("mouseleave", tt.hide);
        path.setAttribute("pointer-events", "stroke");
      }
    });
    if (endLabels) {
      // Place one label per series at its last point, then push overlapping
      // labels apart: six lines that converge at the right edge would
      // otherwise stack their labels on top of each other and be unreadable.
      const MIN_GAP = 12;
      const labels = series
        .map((s) => {
          const pts = [...s.points].sort((a, b) => a.x - b.x);
          const last = pts[pts.length - 1];
          return { label: s.label, x: xScale(last.x), y: yScale(last.y) };
        })
        .sort((a, b) => a.y - b.y);
      for (let i = 1; i < labels.length; i++) {
        if (labels[i].y - labels[i - 1].y < MIN_GAP) labels[i].y = labels[i - 1].y + MIN_GAP;
      }
      // If the pushdown ran past the plot floor, shift the whole stack back up.
      const overflow = labels.length ? labels[labels.length - 1].y - (padT + plotH) : 0;
      if (overflow > 0) labels.forEach((l) => (l.y -= overflow));
      labels.forEach((l) => {
        svg.appendChild(
          svgEl("text", {
            x: l.x + 8,
            y: l.y + 3,
            "text-anchor": "start",
            style: "font-size:10.5px; fill:var(--text-secondary)",
          })
        ).textContent = l.label;
      });
    }
    wrap.appendChild(holder);
    container.appendChild(wrap);
    return wrap;
  }

  // ---------- Small multiples ----------
  // panels: [{title, sub, points:[{x,y,n}], bestX}]
  //
  // One panel per entity, ALL SHARING ONE Y SCALE -- that shared scale is the
  // whole point of the form. Per-panel autoscaling would make ten differently-
  // stretched pictures that cannot be compared, which is the mistake this
  // form exists to avoid.
  //
  // A single series per panel needs no legend (the panel title names it), so
  // every panel uses the same hue: these are the same measurement repeated,
  // not ten categories. `lowN` draws points computed from very few test
  // samples as hollow markers, so an eye-catching peak that rests on 2 tiles
  // is visibly distinguishable from one that rests on 600.
  function smallMultiples(container, { panels, yMin, yMax, yFmt = (v) => fmt(v, 2),
                                       xLabel = null, refLine = null, lowN = 0,
                                       color = "var(--series-1)" }) {
    const allY = panels.flatMap((p) => p.points.map((q) => q.y)).filter(Number.isFinite);
    if (!allY.length) return;
    const y0 = Number.isFinite(yMin) ? yMin : Math.min(...allY);
    const y1 = Number.isFinite(yMax) ? yMax : Math.max(...allY);
    const allX = [...new Set(panels.flatMap((p) => p.points.map((q) => q.x)))].sort((a, b) => a - b);

    const grid = el("div", { class: "small-multiples" });
    const W = 176, H = 132, padL = 30, padR = 10, padT = 20, padB = 26;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const xScale = (x) => padL + ((x - allX[0]) / (allX[allX.length - 1] - allX[0] || 1)) * plotW;
    const yScale = (y) => padT + plotH - ((y - y0) / (y1 - y0 || 1)) * plotH;

    panels.forEach((p) => {
      const cell = el("div", { class: "sm-cell" });
      cell.appendChild(el("div", { class: "sm-title", text: p.title }));
      if (p.sub) cell.appendChild(el("div", { class: "sm-sub", text: p.sub }));
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" });

      [y0, y1].forEach((v) => {
        const py = yScale(v);
        svg.appendChild(svgEl("line", { x1: padL, x2: W - padR, y1: py, y2: py, class: "gridline" }));
        svg.appendChild(svgEl("text", { x: padL - 5, y: py + 3, class: "axistext", "text-anchor": "end" })).textContent = yFmt(v);
      });
      if (refLine && Number.isFinite(refLine.y)) {
        const ry = yScale(refLine.y);
        svg.appendChild(svgEl("line", { x1: padL, x2: W - padR, y1: ry, y2: ry,
          stroke: "var(--text-muted)", "stroke-width": 1.2, "stroke-dasharray": "4 3" }));
      }
      [allX[0], allX[allX.length - 1]].forEach((x) => {
        svg.appendChild(svgEl("text", { x: xScale(x), y: H - 8, class: "axistext", "text-anchor": "middle" })).textContent = x;
      });

      const pts = [...p.points].sort((a, b) => a.x - b.x).filter((q) => Number.isFinite(q.y));
      if (pts.length > 1) {
        svg.appendChild(svgEl("path", {
          d: pts.map((q, i) => `${i === 0 ? "M" : "L"}${xScale(q.x)},${yScale(q.y)}`).join(" "),
          fill: "none", stroke: color, "stroke-width": 2,
        }));
      }
      const holder = el("div", { style: "position:relative" });
      const tt = withTooltip(holder, svg);
      pts.forEach((q) => {
        const cx = xScale(q.x), cy = yScale(q.y);
        const isBest = q.x === p.bestX;
        const thin = lowN > 0 && Number.isFinite(q.n) && q.n < lowN;
        const mark = isBest
          ? svgEl("path", { d: starPath(cx, cy, 6, 2.6), fill: color })
          : svgEl("circle", { cx, cy, r: 3, fill: thin ? "var(--surface-1)" : color,
                              stroke: color, "stroke-width": thin ? 1.5 : 0 });
        svg.appendChild(mark);
        // Visible marks are small in a 176px-wide panel; give every point an
        // invisible, comfortably-sized hit target rather than a 3px one.
        const hit = svgEl("circle", { cx, cy, r: 9, fill: "transparent" });
        hit.addEventListener("mousemove", (ev) =>
          tt.show(ev, `${p.title} @ ${q.x} chews: ${yFmt(q.y)}` +
            (Number.isFinite(q.n) ? ` (n=${q.n} tiles)` : "")));
        hit.addEventListener("mouseleave", tt.hide);
        svg.appendChild(hit);
      });
      // Selective direct label: the best point only, never every point.
      const best = pts.find((q) => q.x === p.bestX);
      if (best) {
        const bx = xScale(best.x), by = yScale(best.y);
        svg.appendChild(svgEl("text", {
          x: Math.min(Math.max(bx, padL + 12), W - padR - 12), y: Math.max(by - 9, padT - 4),
          "text-anchor": "middle", style: "font-size:9.5px; fill:var(--text-secondary)",
        })).textContent = `${best.x}`;
      }
      holder.appendChild(svg);
      cell.appendChild(holder);
      grid.appendChild(cell);
    });
    container.appendChild(grid);
    if (xLabel) container.appendChild(el("div", { class: "sm-xlabel", text: xLabel }));
    return grid;
  }

  // ---------- Grouped/simple bar chart ----------
  // items: [{label, value, color}]
  function barChart(container, { items, yFmt = (v) => fmt(v), title, dotColor }) {
    // Long family names (e.g. "Random Forest", "Contrastive") collide when
    // horizontal under narrow bars once there are more than ~6 of them --
    // rotate the axis labels in that case instead of letting them overlap.
    const rotateLabels = items.length > 6;
    const W = 480,
      H = 240,
      padL = 40,
      padR = 14,
      padT = 14,
      padB = rotateLabels ? 62 : 30;
    const plotW = W - padL - padR,
      plotH = H - padT - padB;
    const values = items.map((it) => it.value);
    const yMax = Math.max(...values) * 1.15 || 1;
    const yMin = Math.min(0, Math.min(...values) * 1.15);
    const yScale = (y) => padT + plotH - ((y - yMin) / (yMax - yMin || 1)) * plotH;
    const barW = Math.min(70, plotW / items.length - 20);
    const gap = (plotW - items.length * barW) / Math.max(1, items.length - 1) || 0;
    const totalW = items.length * barW + Math.max(0, items.length - 1) * gap;
    const startX = padL + (plotW - totalW) / 2;

    const wrap = el("div", {});
    if (title) {
      wrap.appendChild(el("div", { class: "hero-tag" }, dotColor ? el("span", { class: "hero-dot", style: `background:${dotColor}` }) : null, el("span", { text: title })));
    }
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", height: H });
    const zeroY = yScale(0);
    svg.appendChild(svgEl("line", { x1: padL, x2: W - padR, y1: zeroY, y2: zeroY, class: "gridline" }));

    const holder = el("div", { style: "position:relative" });
    const tt = withTooltip(holder, svg);
    items.forEach((it, i) => {
      const x = startX + i * (barW + gap);
      const y = yScale(it.value);
      const h = Math.abs(zeroY - y);
      const color = it.color || colorForIndex(i);
      const rect = svgEl("rect", { x, y: Math.min(y, zeroY), width: barW, height: Math.max(h, 2), rx: 4, ry: 4, fill: color });
      rect.addEventListener("mousemove", (ev) => tt.show(ev, `${it.label}: ${yFmt(it.value)}`));
      rect.addEventListener("mouseleave", tt.hide);
      svg.appendChild(rect);
      svg.appendChild(svgEl("text", { x: x + barW / 2, y: y - 8, class: "barvalue", "text-anchor": "middle" })).textContent = yFmt(it.value);
      const labelY = rotateLabels ? H - padB + 14 : H - 10;
      const labelAttrs = rotateLabels
        ? { x: x + barW / 2, y: labelY, class: "axistext", "text-anchor": "end", transform: `rotate(-40 ${x + barW / 2} ${labelY})` }
        : { x: x + barW / 2, y: labelY, class: "axistext", "text-anchor": "middle" };
      svg.appendChild(svgEl("text", labelAttrs)).textContent = it.label;
    });
    wrap.appendChild(holder);
    container.appendChild(wrap);
    return wrap;
  }

  // ---------- Pie chart: simple distributions (label counts, split sizes) ----------
  // slices: [{label, value, color}]. Direct labels always shown (never
  // color-alone identity) since some palette slots WARN on contrast.
  function pieChart(container, { title, desc, slices, valueFmt = (v) => v.toLocaleString() }) {
    const total = slices.reduce((a, s) => a + s.value, 0) || 1;
    const size = 150,
      r = 62,
      cx = size / 2,
      cy = size / 2;

    const wrap = el("div", {});
    if (title) wrap.appendChild(el("div", { class: "cm-title", text: title }));
    if (desc) wrap.appendChild(el("p", { class: "desc", text: desc, style: "margin:0 0 8px" }));
    const svg = svgEl("svg", { viewBox: `0 0 ${size} ${size}`, width: size, height: size });
    const holder = el("div", { style: "position:relative;display:flex;gap:14px;align-items:center;flex-wrap:wrap" });
    const tt = withTooltip(holder, svg);

    let angle = -Math.PI / 2;
    slices.forEach((s, i) => {
      const frac = s.value / total;
      const next = angle + frac * 2 * Math.PI;
      const color = s.color || colorForIndex(i);
      if (frac >= 0.9999) {
        svg.appendChild(svgEl("circle", { cx, cy, r, fill: color }));
      } else if (frac > 0) {
        const x1 = cx + r * Math.cos(angle),
          y1 = cy + r * Math.sin(angle);
        const x2 = cx + r * Math.cos(next),
          y2 = cy + r * Math.sin(next);
        const large = frac > 0.5 ? 1 : 0;
        const path = svgEl("path", { d: `M${cx},${cy} L${x1},${y1} A${r},${r} 0 ${large} 1 ${x2},${y2} Z`, fill: color });
        svg.appendChild(path);
      }
      angle = next;
    });
    // hover targets: re-walk the same angles as invisible sectors so even
    // thin slices get a usable hit area via a wide stroke-free overlay.
    angle = -Math.PI / 2;
    slices.forEach((s) => {
      const frac = s.value / total;
      const next = angle + frac * 2 * Math.PI;
      const mid = (angle + next) / 2;
      const hitR = r + 8;
      const hit = svgEl("circle", { cx: cx + hitR * 0.35 * Math.cos(mid), cy: cy + hitR * 0.35 * Math.sin(mid), r: Math.max(6, r * frac), fill: "transparent" });
      hit.addEventListener("mousemove", (ev) => tt.show(ev, `${s.label}: ${valueFmt(s.value)} (${pct(frac)})`));
      hit.addEventListener("mouseleave", tt.hide);
      svg.appendChild(hit);
      angle = next;
    });

    const legend = el("div", { class: "legend", style: "flex-direction:column;gap:6px;margin:0" });
    slices.forEach((s, i) => {
      const color = s.color || colorForIndex(i);
      legend.appendChild(
        el(
          "div",
          { class: "legend-item" },
          el("span", { class: "legend-dot", style: `background:${color}` }),
          el("span", { text: `${s.label} — ${valueFmt(s.value)} (${pct(s.value / total)})` })
        )
      );
    });

    holder.appendChild(svg);
    holder.appendChild(legend);
    holder.appendChild(document.createElement("span")); // keep tooltip append order stable
    wrap.appendChild(holder);
    container.appendChild(wrap);
    return wrap;
  }

  // ---------- Confusion matrix heatmap (row-normalized %) ----------
  // matrix: NxN raw counts. labels: N short axis labels. fullLabels: N
  // human-readable names for the tooltip.
  function confusionMatrix(container, { title, matrix, labels, fullLabels }) {
    const n = matrix.length;
    fullLabels = fullLabels || labels;
    const rowSums = matrix.map((r) => r.reduce((a, b) => a + b, 0) || 1);
    const norm = matrix.map((r, i) => r.map((v) => v / rowSums[i]));

    const wrap = el("div", {});
    if (title) wrap.appendChild(el("div", { class: "cm-title", text: title }));
    const cell = Math.min(60, 300 / n),
      pad = 46;
    const W = pad + n * cell,
      H = pad + n * cell;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", height: H, style: `max-width:${W}px` });
    const seqBlue = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"];
    const colorFor = (v) => seqBlue[Math.min(seqBlue.length - 1, Math.floor(v * (seqBlue.length - 1)))];

    const holder = el("div", { style: "position:relative" });
    const tt = withTooltip(holder, svg);
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const x = pad + c * cell,
          y = pad + r * cell;
        const v = norm[r][c];
        const rect = svgEl("rect", { x, y, width: cell - 2, height: cell - 2, rx: 3, fill: colorFor(v) });
        rect.addEventListener("mousemove", (ev) =>
          tt.show(ev, `actual ${fullLabels[r]} → predicted ${fullLabels[c]}: ${(v * 100).toFixed(1)}% (${matrix[r][c].toLocaleString()} samples)`)
        );
        rect.addEventListener("mouseleave", tt.hide);
        svg.appendChild(rect);
        const textColor = v > 0.55 ? "#ffffff" : "var(--text-primary)";
        svg.appendChild(
          svgEl("text", { x: x + (cell - 2) / 2, y: y + (cell - 2) / 2 + 4, "text-anchor": "middle", fill: textColor, style: "font-size:12px;font-weight:600;font-variant-numeric:tabular-nums" })
        ).textContent = (v * 100).toFixed(0) + "%";
      }
    }
    for (let c = 0; c < n; c++) {
      svg.appendChild(svgEl("text", { x: pad + c * cell + (cell - 2) / 2, y: pad - 8, class: "cm-cell-label", "text-anchor": "middle" })).textContent = labels[c];
    }
    for (let r = 0; r < n; r++) {
      svg.appendChild(svgEl("text", { x: pad - 6, y: pad + r * cell + (cell - 2) / 2 + 3, class: "cm-cell-label", "text-anchor": "end" })).textContent = labels[r];
    }
    svg.appendChild(svgEl("text", { x: W / 2, y: 12, class: "axistext", "text-anchor": "middle" })).textContent = "predicted →";
    wrap.appendChild(holder);
    container.appendChild(wrap);
    return wrap;
  }

  // ---------- Generic data table ----------
  // columns: [{key, label, fmt}]. rows: plain objects. isBest(row) -> bool.
  function dataTable(container, { columns, rows, isBest }) {
    const t = el("table", { class: "datatable" });
    t.appendChild(el("thead", {}, el("tr", {}, ...columns.map((c) => el("th", { text: c.label })))));
    const tbody = el("tbody");
    rows.forEach((row) => {
      const best = isBest ? isBest(row) : false;
      tbody.appendChild(
        el(
          "tr",
          { class: best ? "best" : "" },
          ...columns.map((c, i) => {
            const raw = row[c.key];
            const text = (c.fmt ? c.fmt(raw, row) : raw) + (i === 0 && best ? " ★" : "");
            return el("td", { text });
          })
        )
      );
    });
    t.appendChild(tbody);
    if (container.tagName === "TABLE") container.replaceWith(t);
    else container.appendChild(t);
    return t;
  }

  // ---------- Collapsible per-model search detail (channel + hparam search) ----------
  function searchDetail(container, { title, metricName, nText, channels, hparams }) {
    const details = el("details", { class: "search-combo" });
    const summary = el("summary", {}, el("span", { text: title }), el("span", { class: "n", text: nText || "" }));
    details.appendChild(summary);
    const body = el("div", { class: "search-body" });

    if (channels) {
      const col = el("div", {});
      col.appendChild(el("h3", { text: "Channel-group search" }));
      const sorted = [...channels.trace].sort((a, b) => b.metric - a.metric);
      const winning = channels.winning_groups;
      const isWinner = (g) => g.length === winning.length && g.every((x) => winning.includes(x));
      const table = el("table", { class: "mini" });
      table.appendChild(el("thead", {}, el("tr", {}, el("th", { text: "Channel groups" }), el("th", { text: metricName }))));
      const tbody = el("tbody");
      sorted.forEach((tr) => {
        const win = isWinner(tr.groups);
        tbody.appendChild(el("tr", { class: win ? "winner" : "" }, el("td", { text: tr.groups.join(" + ") + (win ? " ★" : "") }), el("td", { text: fmt(tr.metric) })));
      });
      table.appendChild(tbody);
      col.appendChild(table);
      body.appendChild(col);
    }

    if (hparams) {
      const col = el("div", {});
      col.appendChild(el("h3", { text: "Hyperparameter search" }));
      const sorted = [...hparams.trace].sort((a, b) => b.metric - a.metric);
      const paramKeys = [...new Set(sorted.flatMap((t) => Object.keys(t.model_kwargs || {})))];
      const table = el("table", { class: "mini" });
      const headRow = el("tr", {}, el("th", { text: "Trial" }));
      paramKeys.forEach((k) => headRow.appendChild(el("th", { text: k })));
      headRow.appendChild(el("th", { text: "lr" }));
      headRow.appendChild(el("th", { text: "batch" }));
      headRow.appendChild(el("th", { text: metricName }));
      table.appendChild(el("thead", {}, headRow));
      const tbody = el("tbody");
      sorted.forEach((tr, i) => {
        const isWin = tr.metric === hparams.best.metric;
        const row = el("tr", { class: isWin ? "winner" : "" }, el("td", { text: (tr.trial ?? i) + (isWin ? " ★" : "") }));
        paramKeys.forEach((k) => row.appendChild(el("td", { text: (tr.model_kwargs || {})[k] ?? "–" })));
        row.appendChild(el("td", { text: tr.lr ?? "–" }));
        row.appendChild(el("td", { text: tr.batch_size ?? "–" }));
        row.appendChild(el("td", { text: fmt(tr.metric) }));
        tbody.appendChild(row);
      });
      table.appendChild(tbody);
      col.appendChild(table);
      body.appendChild(col);
    }

    details.appendChild(body);
    container.appendChild(details);
    return details;
  }


  // ---------------------------------------------------------------------------
  // Shared page helpers.
  //
  // These were previously re-declared inside individual report templates --
  // `esc` in three, `txt` in two, plus a `fmt` and a `pct` that shadowed the
  // ones already exported here. The copies had drifted: two `esc`
  // implementations escaped different character sets. They live here once.
  // ---------------------------------------------------------------------------

  /** HTML-escape. Escapes quotes as well as angle brackets, because these
   *  strings get interpolated into attributes, not only into text. */
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[c]));
  }

  /** Set an element's text by id, tolerating a missing element. Pages call this
   *  for placeholder spans that only some payloads fill in. */
  function setText(id, v) {
    const e = typeof id === "string" ? document.getElementById(id) : id;
    if (e) e.textContent = v;
  }

  /** Fetch baked JSON, cache-busted.
   *
   *  Every report reads a file a bake script rewrites, so a cached copy shows
   *  yesterday's numbers with nothing to indicate it. */
  function loadJSON(url) {
    const sep = url.indexOf("?") === -1 ? "?" : "&";
    return fetch(url + sep + "t=" + Date.now(), { cache: "no-store" })
      .then(r => (r.ok ? r.json() : Promise.reject(new Error("HTTP " + r.status))));
  }

  /** Set the status chip. `state` is "" (loading), "done" or "err". */
  function status(el, state, text) {
    const node = typeof el === "string" ? document.getElementById(el) : el;
    if (!node) return;
    node.className = "live-status" + (state ? " " + state : "");
    node.textContent = text;
  }

  return { el, fmt, pct, esc, setText, loadJSON, status,
           colorForIndex, heroStat, lineChart, smallMultiples,
           barChart, pieChart, confusionMatrix, dataTable, searchDetail };
})();
