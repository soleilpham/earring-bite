/* Shared plotting + helpers for the interactive analysis pages.
 *
 * Canvas rather than SVG or a charting library: these plots routinely draw a
 * few thousand decimated points per channel plus hundreds of chew ticks, and
 * they redraw on every scrub/zoom frame. DOM-per-point would stutter, and the
 * app must work offline with no CDN.
 */
(function (global) {
  'use strict';

  const FOOD_COLORS = {
    beef:      '#c0504d',
    broccoli:  '#3f8f3f',
    cabbage:   '#7a9e2f',
    chicken:   '#d99a2b',
    noodle:    '#4a7ebb',
    rice:      '#8064a2',
    idle:      '#cfcfc8'
  };

  const fmtClock = ms => {
    const d = new Date(ms);
    return String(d.getMinutes()).padStart(2, '0') + ':' +
           String(d.getSeconds()).padStart(2, '0');
  };

  /* `render` lets a caller draw the same figure at an arbitrary pixel density
     and logical size -- used by the PNG export, which renders offscreen at 4-8x
     instead of handing back the on-screen devicePixelRatio bitmap. Everything is
     drawn in LOGICAL units, so text, line widths and padding scale with the
     transform and stay proportionate rather than becoming hairlines. */
  function dpiFit(canvas, render) {
    const r = (render && render.ratio) || window.devicePixelRatio || 1;
    const w = (render && render.w) || canvas.clientWidth;
    const h = (render && render.h) || canvas.clientHeight;
    if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) {
      canvas.width = Math.round(w * r); canvas.height = Math.round(h * r);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(r, 0, 0, r, 0, 0);
    return { ctx, w, h };
  }

  /* Compose several panels into ONE lossless PNG at `scale` device pixels per
     logical pixel. Each panel is redrawn from its own draw callback rather than
     upscaled from the screen bitmap, so the output is genuinely resampled and
     not interpolated. */
  function exportPNG(panels, opt) {
    const scale = (opt && opt.scale) || 4;
    const pw = (opt && opt.width) || 1400;
    const gap = (opt && opt.gap) || 10;
    const head = (opt && opt.title) ? 34 : 0;
    const heights = panels.map(p => p.height || 240);
    const th = heights.reduce((a, b) => a + b + gap, 0) - gap + head;
    const out = document.createElement('canvas');
    out.width = Math.round(pw * scale); out.height = Math.round(th * scale);
    const octx = out.getContext('2d');
    octx.setTransform(scale, 0, 0, scale, 0, 0);
    octx.fillStyle = (opt && opt.background) || '#ffffff';
    octx.fillRect(0, 0, pw, th);
    if (head) {
      octx.fillStyle = '#111614';
      octx.font = '600 15px system-ui, sans-serif';
      octx.fillText(opt.title, 4, 21);
    }
    let y = head;
    panels.forEach((p, i) => {
      const c = document.createElement('canvas');
      p.draw(c, { ratio: scale, w: pw, h: heights[i] });
      octx.drawImage(c, 0, 0, c.width, c.height, 0, y, pw, heights[i]);
      y += heights[i] + gap;
    });
    const a = document.createElement('a');
    a.download = (opt && opt.filename) || 'plot.png';
    a.href = out.toDataURL('image/png');   // PNG is lossless; no quality argument
    document.body.appendChild(a); a.click(); a.remove();
  }

  /* One stacked trace panel: food bands, the signal, chew ticks, cursor. */
  function drawTrace(canvas, opt) {
    const { ctx, w, h } = dpiFit(canvas, opt.render);
    const pad = { l: 58, r: 8, t: 6, b: 16 };
    const iw = Math.max(1, w - pad.l - pad.r);
    const ih = Math.max(1, h - pad.t - pad.b);
    ctx.clearRect(0, 0, w, h);

    const t0 = opt.t0, t1 = opt.t1;
    const span = Math.max(1, t1 - t0);
    const X = t => pad.l + ((t - t0) / span) * iw;

    // food bands first, so everything else sits on top
    (opt.spans || []).forEach(s => {
      ctx.fillStyle = (FOOD_COLORS[s.food] || '#ddd') + (s.food === 'idle' ? '22' : '2e');
      const a = X(Math.max(s.t0, t0)), b = X(Math.min(s.t1, t1));
      ctx.fillRect(a, pad.t, Math.max(1, b - a), ih);
    });

    const ys = (opt.y || []).filter(v => v != null && isFinite(v));
    if (!ys.length) {
      ctx.fillStyle = '#999'; ctx.font = '11px system-ui';
      ctx.fillText('no data in range', pad.l + 6, pad.t + 14);
      return;
    }
    let lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys);
    if (lo === hi) { lo -= 1; hi += 1; }
    const m = (hi - lo) * 0.08; lo -= m; hi += m;
    const Y = v => pad.t + ih - ((v - lo) / (hi - lo)) * ih;

    // zero line where meaningful
    if (lo < 0 && hi > 0) {
      ctx.strokeStyle = '#00000018'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, Y(0)); ctx.lineTo(pad.l + iw, Y(0)); ctx.stroke();
    }

    ctx.strokeStyle = opt.color || '#2a78d6';
    ctx.lineWidth = 1;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < opt.t.length; i++) {
      const v = opt.y[i];
      if (v == null || !isFinite(v)) { started = false; continue; }
      const x = X(opt.t[i]), y = Y(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // chew ticks along the bottom
    if (opt.chews && opt.chews.length) {
      ctx.strokeStyle = '#0b0b0b'; ctx.globalAlpha = 0.55; ctx.lineWidth = 1;
      ctx.beginPath();
      for (const c of opt.chews) {
        if (c < t0 || c > t1) continue;
        const x = X(c);
        ctx.moveTo(x, pad.t + ih); ctx.lineTo(x, pad.t + ih - 9);
      }
      ctx.stroke(); ctx.globalAlpha = 1;
    }

    if (opt.cursor != null && opt.cursor >= t0 && opt.cursor <= t1) {
      ctx.strokeStyle = '#d13a3a'; ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(X(opt.cursor), pad.t); ctx.lineTo(X(opt.cursor), pad.t + ih);
      ctx.stroke();
    }

    ctx.fillStyle = '#6b6b66'; ctx.font = '10px ui-monospace,Menlo,monospace';
    ctx.textAlign = 'right';
    ctx.fillText(hi.toPrecision(4), pad.l - 5, pad.t + 9);
    ctx.fillText(lo.toPrecision(4), pad.l - 5, pad.t + ih);
    ctx.textAlign = 'left';
    ctx.fillStyle = '#0b0b0b'; ctx.font = '11px system-ui';
    ctx.fillText(opt.label || '', pad.l + 4, pad.t + 11);
    return { X, pad, iw, ih };
  }

  /* Heatmap for spectrograms: z is [nTime][nFreq] in dB. */
  function drawHeatmap(canvas, spec, opt) {
    const { ctx, w, h } = dpiFit(canvas);
    const pad = (opt && opt.bare) ? { l: 0, r: 0, t: 0, b: 0 }
                                  : { l: 46, r: 8, t: 6, b: 22 };
    ctx.clearRect(0, 0, w, h);
    const nt = spec.t.length, nf = spec.f.length;
    if (!nt || !nf) {
      ctx.fillStyle = '#999'; ctx.font = '11px system-ui';
      ctx.fillText('not enough samples for an STFT', pad.l, pad.t + 14); return;
    }
    let lo, hi;
    if (opt && opt.zmin != null && opt.zmax != null) {
      // shared scale across panels -- without this every panel auto-scales to
      // itself and visually different foods render identically
      lo = opt.zmin; hi = opt.zmax;
    } else {
      lo = Infinity; hi = -Infinity;
      for (const row of spec.z) for (const v of row) { if (v < lo) lo = v; if (v > hi) hi = v; }
      lo = Math.max(lo, hi - 60);   // silence is ~-180 dB and would flatten the range
    }
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
    const cw = iw / nt, chh = ih / nf;
    for (let i = 0; i < nt; i++) {
      for (let j = 0; j < nf; j++) {
        const v = Math.max(0, Math.min(1, (spec.z[i][j] - lo) / (hi - lo || 1)));
        // perceptually monotone blue -> yellow ramp
        const r = Math.round(255 * Math.min(1, Math.max(0, 1.6 * v - 0.3)));
        const g = Math.round(255 * Math.min(1, Math.max(0, 1.4 * v - 0.1)));
        const b = Math.round(255 * Math.min(1, Math.max(0, 1.1 - 1.5 * v)));
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(pad.l + i * cw, pad.t + ih - (j + 1) * chh, Math.ceil(cw), Math.ceil(chh));
      }
    }
    if (!(opt && opt.bare)) {
      ctx.fillStyle = '#6b6b66'; ctx.font = '10px ui-monospace,Menlo,monospace';
      ctx.textAlign = 'right';
      ctx.fillText(spec.f[nf - 1].toFixed(1) + ' Hz', pad.l - 4, pad.t + 9);
      ctx.fillText('0 Hz', pad.l - 4, pad.t + ih);
      ctx.textAlign = 'center';
      ctx.fillText(((opt && opt.label) || ''), pad.l + iw / 2, h - 6);
    }
  }

  /* Spectrogram drawn on the SAME time axis and padding as drawTrace, so a
     frequency-by-time panel can sit in the /signals stack directly under the
     line it was computed from and line up column for column. Chew ticks and the
     cursor are drawn over it; food bands are a thin strip along the top rather
     than a wash, because a translucent band over a heatmap changes the colours
     the panel exists to show. */
  function drawSpecTrace(canvas, spec, opt) {
    const { ctx, w, h } = dpiFit(canvas, opt.render);
    const pad = { l: 58, r: 8, t: 6, b: 16 };
    const iw = Math.max(1, w - pad.l - pad.r);
    const ih = Math.max(1, h - pad.t - pad.b);
    ctx.clearRect(0, 0, w, h);

    const t0 = opt.t0, t1 = opt.t1, span = Math.max(1, t1 - t0);
    const X = t => pad.l + ((t - t0) / span) * iw;
    const nt = spec.t.length, nf = spec.f.length;
    if (!nt || !nf) {
      ctx.fillStyle = '#999'; ctx.font = '11px system-ui';
      ctx.fillText('range too short for an STFT', pad.l + 6, pad.t + 14);
      return;
    }

    // A shared scale is what makes two participants comparable at all: with
    // per-panel auto-scaling every panel renders its own loudest cell yellow,
    // so a quiet recording and a loud one look identical.
    let lo, hi;
    if (opt.zmin != null && opt.zmax != null) {
      lo = opt.zmin; hi = opt.zmax;
    } else {
      lo = Infinity; hi = -Infinity;
      for (const row of spec.z) for (const v of row) { if (v < lo) lo = v; if (v > hi) hi = v; }
      lo = Math.max(lo, hi - (opt.dbrange || 60));   // silence is ~-180 dB and flattens the ramp
    }
    // Painted as a real image at the STFT's own resolution and then scaled,
    // instead of one fillRect per cell. A cell is often 2-6 px wide, and
    // rectangles at that size are what makes a spectrogram look like a mosaic;
    // an ImageData scaled with smoothing gives a continuous field and is far
    // cheaper at 3,000 columns than 300,000 rectangle calls.
    const off = drawSpecTrace._buf || (drawSpecTrace._buf = document.createElement('canvas'));
    off.width = nt; off.height = nf;
    const octx = off.getContext('2d');
    const img = octx.createImageData(nt, nf);
    const px = img.data;
    for (let i = 0; i < nt; i++) {
      const row = spec.z[i];
      for (let j = 0; j < nf; j++) {
        const v = Math.max(0, Math.min(1, (row[j] - lo) / (hi - lo || 1)));
        // row 0 of the image is the TOP, which is the highest frequency
        const o = ((nf - 1 - j) * nt + i) * 4;
        px[o]     = 255 * Math.min(1, Math.max(0, 1.6 * v - 0.3));
        px[o + 1] = 255 * Math.min(1, Math.max(0, 1.4 * v - 0.1));
        px[o + 2] = 255 * Math.min(1, Math.max(0, 1.1 - 1.5 * v));
        px[o + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    const xa = X(spec.t[0]);
    const xb = X(spec.t[nt - 1]) + (nt > 1 ? (X(spec.t[1]) - X(spec.t[0])) : iw / nt);
    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t, iw, ih); ctx.clip();
    ctx.imageSmoothingEnabled = opt.smooth !== false && !(opt.render && opt.render.crisp);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, 0, 0, nt, nf, xa, pad.t, Math.max(1, xb - xa), ih);
    ctx.restore();

    (opt.spans || []).forEach(s => {
      ctx.fillStyle = FOOD_COLORS[s.food] || '#ddd';
      if (s.food === 'idle') return;
      const a = X(Math.max(s.t0, t0)), b = X(Math.min(s.t1, t1));
      ctx.fillRect(a, pad.t, Math.max(1, b - a), 3);
    });

    ctx.strokeStyle = '#ffffffcc'; ctx.lineWidth = 1;
    ctx.beginPath();
    (opt.chews || []).forEach(c => {
      if (c < t0 || c > t1) return;
      const x = Math.round(X(c)) + 0.5;
      ctx.moveTo(x, pad.t + ih - 7); ctx.lineTo(x, pad.t + ih);
    });
    ctx.stroke();

    if (opt.cursor != null && opt.cursor >= t0 && opt.cursor <= t1) {
      ctx.strokeStyle = '#d62a2a'; ctx.lineWidth = 1.5;
      ctx.beginPath();
      const x = Math.round(X(opt.cursor)) + 0.5;
      ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ih); ctx.stroke();
    }

    ctx.fillStyle = '#6b6b66'; ctx.font = '10px ui-monospace,Menlo,monospace';
    ctx.textAlign = 'right';
    ctx.fillText(spec.f[nf - 1].toFixed(1) + ' Hz', pad.l - 4, pad.t + 9);
    ctx.fillText('0', pad.l - 4, pad.t + ih);
    // the chew band, marked because it is the reason the panel is here
    const fMax = spec.f[nf - 1] || 1;
    [1, 2].forEach(fq => {
      if (fq > fMax) return;
      const y = pad.t + ih - (fq / fMax) * ih;
      ctx.strokeStyle = '#ffffff55'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, y + .5); ctx.lineTo(pad.l + iw, y + .5); ctx.stroke();
      ctx.fillStyle = '#6b6b66';
      ctx.fillText(fq + ' Hz', pad.l - 4, y + 3);
    });
    ctx.textAlign = 'left';
    ctx.fillStyle = '#3a3a36'; ctx.font = '11px system-ui';
    ctx.fillText(opt.label || '', pad.l + 4, h - 4);
  }

  /* Simple multi-line XY plot (evolution curves, chew-triggered averages). */
  function drawLines(canvas, series, opt) {
    const { ctx, w, h } = dpiFit(canvas);
    const pad = { l: 52, r: 10, t: 10, b: 26 };
    ctx.clearRect(0, 0, w, h);
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
    const pts = series.flatMap(s => s.points.filter(p => p[1] != null));
    if (!pts.length) {
      ctx.fillStyle = '#999'; ctx.font = '11px system-ui';
      ctx.fillText('no data', pad.l, pad.t + 14); return;
    }
    const xs = pts.map(p => p[0]), yv = pts.map(p => p[1]);
    let x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
    let y0 = (opt && opt.y0 != null) ? opt.y0 : Math.min.apply(null, yv);
    let y1 = Math.max.apply(null, yv);
    if (x0 === x1) x1 = x0 + 1;
    if (y0 === y1) { y0 -= 1; y1 += 1; }
    const m = (y1 - y0) * 0.1; y0 -= m; y1 += m;
    const X = v => pad.l + ((v - x0) / (x1 - x0)) * iw;
    const Y = v => pad.t + ih - ((v - y0) / (y1 - y0)) * ih;

    ctx.strokeStyle = '#e1e0d9'; ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + (ih * g) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + iw, y); ctx.stroke();
    }
    if (y0 < 0 && y1 > 0) {
      ctx.strokeStyle = '#00000030';
      ctx.beginPath(); ctx.moveTo(pad.l, Y(0)); ctx.lineTo(pad.l + iw, Y(0)); ctx.stroke();
    }
    series.forEach(s => {
      ctx.strokeStyle = s.color || '#2a78d6'; ctx.lineWidth = s.width || 1.6;
      ctx.beginPath(); let started = false;
      s.points.forEach(p => {
        if (p[1] == null) { started = false; return; }
        const x = X(p[0]), y = Y(p[1]);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
    ctx.fillStyle = '#6b6b66'; ctx.font = '10px ui-monospace,Menlo,monospace';
    ctx.textAlign = 'right';
    ctx.fillText(y1.toPrecision(3), pad.l - 5, pad.t + 9);
    ctx.fillText(y0.toPrecision(3), pad.l - 5, pad.t + ih);
    ctx.textAlign = 'center';
    ctx.fillText((opt && opt.xlabel) || '', pad.l + iw / 2, h - 8);
  }

  async function getJSON(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
    return r.json();
  }

  /* Categorical multi-line plot: named x categories, one line per series,
   * points drawn so a series with gaps is still readable. The generic
   * drawLines() puts every category label in one string under the axis, which
   * is unreadable once there are more than two or three of them. */
  function drawCategoryLines(canvas, categories, series, opt) {
    const { ctx, w, h } = dpiFit(canvas);
    const pad = { l: 52, r: 10, t: 12, b: 34 };
    ctx.clearRect(0, 0, w, h);
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
    const vals = series.flatMap(s => s.values.filter(v => v != null));
    if (!vals.length) {
      ctx.fillStyle = '#999'; ctx.font = '11px system-ui';
      ctx.fillText('no data', pad.l, pad.t + 14); return;
    }
    let y0 = Math.min.apply(null, vals), y1 = Math.max.apply(null, vals);
    if (y0 === y1) { y0 -= 0.1; y1 += 0.1; }
    const m = (y1 - y0) * 0.15; y0 -= m; y1 += m;
    const n = categories.length;
    const X = i => pad.l + (n === 1 ? iw / 2 : (i / (n - 1)) * iw);
    const Y = v => pad.t + ih - ((v - y0) / (y1 - y0)) * ih;

    ctx.strokeStyle = '#e1e0d9'; ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + (ih * g) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + iw, y); ctx.stroke();
    }
    categories.forEach((c, i) => {          // vertical guide per category
      ctx.strokeStyle = '#eeede6';
      ctx.beginPath(); ctx.moveTo(X(i), pad.t); ctx.lineTo(X(i), pad.t + ih); ctx.stroke();
    });

    series.forEach(s => {
      ctx.strokeStyle = s.color || '#2a78d6';
      ctx.lineWidth = s.width || 1.4;
      ctx.globalAlpha = s.alpha == null ? 0.9 : s.alpha;
      ctx.beginPath(); let started = false;
      s.values.forEach((v, i) => {
        if (v == null) { started = false; return; }
        const x = X(i), y = Y(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = s.color || '#2a78d6';
      s.values.forEach((v, i) => {
        if (v == null) return;
        ctx.beginPath(); ctx.arc(X(i), Y(v), s.dot || 2.4, 0, 6.284); ctx.fill();
      });
      ctx.globalAlpha = 1;
    });

    ctx.fillStyle = '#6b6b66'; ctx.font = '10px ui-monospace,Menlo,monospace';
    ctx.textAlign = 'right';
    ctx.fillText(y1.toPrecision(3), pad.l - 5, pad.t + 8);
    ctx.fillText(y0.toPrecision(3), pad.l - 5, pad.t + ih);
    ctx.font = '10px system-ui'; ctx.textAlign = 'center';
    ctx.fillStyle = '#52514e';
    categories.forEach((c, i) => ctx.fillText(c, X(i), pad.t + ih + 14));
    if (opt && opt.ylabel) {
      ctx.textAlign = 'left'; ctx.fillStyle = '#6b6b66';
      ctx.fillText(opt.ylabel, pad.l, pad.t - 2);
    }
  }

  global.AN = { FOOD_COLORS, fmtClock, drawTrace, drawHeatmap, drawSpecTrace, exportPNG, drawLines,
                drawCategoryLines, getJSON };
})(window);
