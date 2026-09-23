/* /signal-viewer — the participant x device signal viewer.
 *
 * WHAT IS DRAWN WHERE. Every panel is one canvas holding four stacked lanes:
 *
 *     header   channel name, and what the transform actually resolved
 *     ribbon   the food block, as a colour strip
 *     plot     the data, and nothing but the data
 *     rail     chew ticks
 *
 * The rail is a lane of its own on purpose. Chew ticks drawn over the trace sit
 * exactly where the chew is, which is exactly where the evidence for it is, and
 * on a spectrogram a tick is an opaque vertical line through the colours the
 * panel exists to show. Below the plot they stay registered to the same time
 * axis and cover nothing.
 *
 * WHAT IS CACHED WHERE. Three costs, three lifetimes:
 *
 *   network   /api/viewer/series and /api/viewer/spectrogram, re-fetched only
 *             when the session, the channels, the time range or an STFT
 *             setting changes.
 *   image     the decoded spectrogram bitmap, rebuilt only when the colour
 *             mapping changes (map, gain, range, gamma), not when the view
 *             pans or the cursor moves.
 *   frame     everything else, redrawn per frame.
 *
 * So gain, dynamic range, gamma, colour map, overlays and the cursor are all
 * instant: none of them touches the network, and only the first four touch the
 * bitmap.
 *
 * WHY THE DRAW FUNCTIONS TAKE (ctx, rect). The PNG export re-runs the same
 * drawPanel calls into one offscreen canvas at whatever scale was asked for, so
 * the downloaded figure is the view, not a second rendering of it that can
 * disagree. Nothing a panel shows may live in CSS or in DOM overlays.
 */
(function () {
  'use strict';

  const $ = s => document.querySelector(s);
  const $$ = s => Array.from(document.querySelectorAll(s));
  const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
  const CFG = window.__SV__;              // fs, nyquist, defaults, from the template

  // Food palette: taken from analysis.js so /signals and this page cannot drift
  // apart on what colour "beef" is.
  const FOOD = (window.AN && window.AN.FOOD_COLORS) || {};

  const INK = '#0b0b0b', MUTED = '#898781', SEC = '#52514e',
        GRID = '#e1e0d9', AXIS = '#c3c2b7', PLOTBG = '#ffffff',
        NODATA = '#eceae3', CURSOR = '#d13a3a', SEL = 'rgba(42,120,214,.16)';
  const MONO = 'ui-monospace, Menlo, Consolas, monospace';
  const UI = 'system-ui, -apple-system, "Segoe UI", sans-serif';

  const PANEL_H = {
    compact: { trace: 116, spec: 208 },
    normal:  { trace: 150, spec: 284 },
    tall:    { trace: 208, spec: 392 }
  };
  // Lane heights, in logical px. Changing these changes the exported figure the
  // same way it changes the screen, because both go through panelBox().
  const HEAD = 18, RIB = 10, RAIL = 18, GUT_L = 70, GUT_R_TRACE = 16, GUT_R_SPEC = 72;

  // ── frequency scales ────────────────────────────────────────────────────
  // Mirrors viewer_data._scale_fwd/_scale_inv EXACTLY. The server lays the
  // spectrogram's rows out on equal steps of the forward scale; if this drifted
  // from that, every frequency label on the axis would point at the wrong row.
  const LOG_FLOOR = 0.02;
  function fwd(scale, f) {
    switch (scale) {
      case 'log':  return Math.log10(Math.max(f, LOG_FLOOR));
      case 'mel':  return 2595 * Math.log10(1 + f / 700);
      case 'bark': return 26.81 * f / (1960 + f) - 0.53;
      case 'erb':  return 21.4 * Math.log10(1 + 0.00437 * f);
      default:     return f;
    }
  }
  function inv(scale, s) {
    switch (scale) {
      case 'log':  return Math.pow(10, s);
      case 'mel':  return 700 * (Math.pow(10, s / 2595) - 1);
      case 'bark': { const a = s + 0.53; return 1960 * a / Math.max(26.81 - a, 1e-9); }
      case 'erb':  return (Math.pow(10, s / 21.4) - 1) / 0.00437;
      default:     return s;
    }
  }

  // ── formatting ──────────────────────────────────────────────────────────
  function fmtElapsed(ms, withMs) {
    const neg = ms < 0; ms = Math.abs(ms);
    const h = Math.floor(ms / 3600000), m = Math.floor(ms / 60000) % 60,
          s = Math.floor(ms / 1000) % 60, f = Math.floor(ms % 1000);
    const p2 = n => String(n).padStart(2, '0');
    let out = (h ? h + ':' + p2(m) : String(m)) + ':' + p2(s);
    if (withMs) out += '.' + String(f).padStart(3, '0');
    return (neg ? '-' : '') + out;
  }
  function fmtSpan(ms) {
    if (ms < 1000) return ms.toFixed(0) + ' ms';
    if (ms < 60000) return (ms / 1000).toFixed(ms < 10000 ? 2 : 1) + ' s';
    return fmtElapsed(ms) + ' min';
  }
  function fmtHz(f) {
    if (f === 0) return '0';
    const a = Math.abs(f);
    // The contact-mic axis runs to 24 kHz. Five digits on every tick is a wall
    // of numbers, so a kilohertz and up is written in kHz.
    if (a >= 1000) return (f / 1000).toFixed(a % 1000 ? 1 : 0).replace(/\.0$/, '') + 'k';
    if (a >= 10) return f.toFixed(a % 1 ? 1 : 0);
    if (a >= 1) return f.toFixed(a % 1 ? 2 : 0).replace(/\.?0+$/, '');
    if (a >= 0.01) return f.toFixed(2).replace(/0+$/, '').replace(/\.$/, '');
    return f.toPrecision(2);
  }
  function fmtVal(v) {
    if (v == null || !isFinite(v)) return '—';
    const a = Math.abs(v);
    if (a === 0) return '0';
    if (a >= 100000 || a < 0.001) return v.toExponential(3);
    if (a >= 1000) return v.toFixed(0);
    if (a >= 10) return v.toFixed(2);
    return v.toFixed(a >= 1 ? 3 : 4);
  }

  // ── ticks ───────────────────────────────────────────────────────────────
  function niceStep(raw) {
    const e = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / e;
    return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * e;
  }
  function linTicks(lo, hi, want) {
    if (!(hi > lo)) return [lo];
    const step = niceStep((hi - lo) / Math.max(1, want));
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) {
      out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    }
    return out;
  }
  /* Frequency ticks that work on a linear axis and a log one with the same
   * rule: propose every round number, keep the roundest that still clears its
   * neighbours by minSep pixels. A per-scale tick generator is what produces
   * "0.001 Hz" at the bottom of a linear 0-25 Hz axis. */
  function freqTicks(scale, fmin, fmax, yOf, minSep) {
    const cands = [];
    // to 1e4, not 1e2: the same generator serves the 0-25 Hz sensor axis and the
    // 0-24 kHz audio one, and without the top decades a kHz axis gets no round
    // numbers at all.
    for (let e = -3; e <= 4; e++) {
      for (const m of [1, 2, 5]) {
        const v = m * Math.pow(10, e);
        if (v >= fmin && v <= fmax) cands.push({ v: v, rank: (m === 1 ? 0 : m === 5 ? 1 : 2) - e * 0.01 });
      }
    }
    if (scale === 'linear' || scale === 'mel' || scale === 'bark' || scale === 'erb') {
      for (const v of linTicks(fmin, fmax, 8)) {
        if (v >= fmin && v <= fmax) cands.push({ v: v, rank: 3 });
      }
    }
    cands.sort((a, b) => a.rank - b.rank || b.v - a.v);
    const kept = [{ v: fmin, y: yOf(fmin) }, { v: fmax, y: yOf(fmax) }];
    for (const c of cands) {
      const y = yOf(c.v);
      if (kept.every(k => Math.abs(k.y - y) >= minSep)) kept.push({ v: c.v, y: y });
    }
    return kept.sort((a, b) => a.v - b.v);
  }
  const T_STEPS_MS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 15000,
                      30000, 60000, 120000, 300000, 600000, 900000, 1800000, 3600000];
  function timeStep(spanMs, px, minPx) {
    const want = spanMs * (minPx / Math.max(1, px));
    for (const s of T_STEPS_MS) if (s >= want) return s;
    return T_STEPS_MS[T_STEPS_MS.length - 1];
  }

  // ── colour mapping ──────────────────────────────────────────────────────
  /* Quantised level -> palette index, precomputed once per (map, gain, range,
   * gamma). The alternative -- doing the dB conversion, the clamp and the
   * pow() per pixel -- is half a million transcendental calls per panel per
   * frame, which is what makes a spectrogram viewer feel broken while panning.
   */
  function levelLUT(spec, o) {
    const q = spec.quant, lut = new Uint8Array(q + 1);
    const ref = (o.ref == null ? spec.zmax : o.ref) - o.gain;
    const flo = ref - o.range;
    const scl = 1 / Math.max(1e-9, ref - flo);
    const g = 1 / Math.max(0.05, o.gamma);
    const step = (spec.zmax - spec.zmin) / q;
    for (let i = 0; i <= q; i++) {
      let v = (spec.zmin + i * step - flo) * scl;
      v = v < 0 ? 0 : v > 1 ? 1 : v;
      lut[i] = Math.round(Math.pow(v, g) * 255);
    }
    return { lut: lut, ref: ref, floor: flo };
  }

  const LE = (function () {                 // typed-array byte order, checked once
    const b = new ArrayBuffer(2);
    new DataView(b).setUint16(0, 1, true);
    return new Uint16Array(b)[0] === 1;
  })();
  function decodeZ(b64) {
    const bin = atob(b64), n = bin.length, u8 = new Uint8Array(n);
    for (let i = 0; i < n; i++) u8[i] = bin.charCodeAt(i);
    const u16 = new Uint16Array(u8.buffer, 0, n >> 1);
    if (!LE) for (let i = 0; i < u16.length; i++) {   // big-endian host: swap
      u16[i] = ((u16[i] & 0xff) << 8) | (u16[i] >> 8);
    }
    return u16;
  }

  // ── canvas helpers ──────────────────────────────────────────────────────
  /* Backing store at devicePixelRatio x the render-quality factor. Above 1x DPR
     the browser downsamples on paint, which is what sharpens text, hairlines and
     the spectrogram edges; the drawing code is unchanged because everything is
     expressed in LOGICAL pixels and the transform absorbs the factor.
     Guarded on area: Chrome refuses canvases past ~256 MB, and a silent refusal
     is a blank panel. */
  const MAX_CANVAS_PX = 36e6;
  function fitCanvas(cv, hCss) {
    const w = cv.clientWidth || cv.parentNode.clientWidth || 800;
    let r = (window.devicePixelRatio || 1) * (S.quality || 1);
    if (w * hCss * r * r > MAX_CANVAS_PX) r = Math.sqrt(MAX_CANVAS_PX / (w * hCss));
    if (cv.style.height !== hCss + 'px') cv.style.height = hCss + 'px';
    const W = Math.max(1, Math.round(w * r)), H = Math.max(1, Math.round(hCss * r));
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const ctx = cv.getContext('2d');
    ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.clearRect(0, 0, w, hCss);
    return { ctx: ctx, w: w, h: hCss };
  }
  function panelBox(rect, kind) {
    const gr = kind === 'spec' ? GUT_R_SPEC : GUT_R_TRACE;
    const x = rect.x + GUT_L, w = Math.max(10, rect.w - GUT_L - gr);
    const py = rect.y + HEAD + RIB + 1;
    const ph = Math.max(20, rect.h - HEAD - RIB - 1 - RAIL - 4);
    return { x: x, w: w, y: py, h: ph, gl: GUT_L, gr: gr,
             head: rect.y, rib: rect.y + HEAD, rail: py + ph + 2,
             right: rect.x + rect.w };
  }
  function hatch(ctx, x, y, w, h, color) {
    ctx.save();
    ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip();
    ctx.fillStyle = NODATA; ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.globalAlpha = .55;
    ctx.beginPath();
    for (let i = -h; i < w; i += 6) { ctx.moveTo(x + i, y + h); ctx.lineTo(x + i + h, y); }
    ctx.stroke(); ctx.restore();
  }
  function label(ctx, text, x, y, font, color, align) {
    ctx.font = font; ctx.fillStyle = color; ctx.textAlign = align || 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(text, x, y);
  }

  // ── shared lanes ────────────────────────────────────────────────────────
  function xMap(box, t0, t1) {
    const span = Math.max(1, t1 - t0);
    return t => box.x + ((t - t0) / span) * box.w;
  }

  function drawRibbon(ctx, box, spans, t0, t1, O) {
    if (!O.foods) return;
    const X = xMap(box, t0, t1);
    ctx.save();
    ctx.beginPath(); ctx.rect(box.x, box.rib, box.w, RIB); ctx.clip();
    for (const s of spans) {
      if (s.t1 < t0 || s.t0 > t1) continue;
      const a = X(Math.max(s.t0, t0)), b = X(Math.min(s.t1, t1));
      ctx.fillStyle = FOOD[s.food] || '#d8d6cf';
      ctx.globalAlpha = s.food === 'idle' ? .28 : .92;
      ctx.fillRect(a, box.rib, Math.max(1, b - a), RIB);
      ctx.globalAlpha = 1;
      if (b - a > 46) {
        label(ctx, s.food, (a + b) / 2, box.rib + RIB - 2.5, '600 8px ' + UI,
              s.food === 'idle' ? '#6f6d66' : 'rgba(255,255,255,.96)', 'center');
      }
    }
    ctx.restore();
  }

  /* The chew rail. Binned rather than one tick per chew: at a five-minute span
   * several hundred chews land inside a thousand pixels and a tick per chew is
   * a solid black bar that says nothing. Binning keeps single chews looking
   * like single chews and turns a burst into a legible rate. */
  function drawRail(ctx, box, meta, t0, t1, O) {
    const y = box.rail, h = RAIL - 3;
    ctx.strokeStyle = AXIS; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(box.x, y - 1.5); ctx.lineTo(box.x + box.w, y - 1.5); ctx.stroke();
    if (!O.chews) return;
    const nb = Math.max(1, Math.round(box.w / 2));
    const bins = new Uint16Array(nb);
    const span = Math.max(1, t1 - t0);
    let n = 0;
    for (const c of (meta.chews || [])) {
      if (c < t0 || c > t1) continue;
      bins[Math.min(nb - 1, Math.floor(((c - t0) / span) * nb))]++;
      n++;
    }
    // The count is labelled even when it is zero: an unlabelled empty rail is
    // indistinguishable from a rail that failed to draw.
    label(ctx, 'chews ' + n, box.x - 6, y + h - 1, '9.5px ' + MONO, MUTED, 'right');
    if (!n) {
      // An empty rail because this stretch has no chews, and an empty rail
      // because the chew source is broken, look identical. Say which.
      if (!meta.n_chews) {
        label(ctx, 'no chew data for this session — ' + (meta.chew_source || 'source unknown'),
              box.x + 4, y + h - 1, '9.5px ' + MONO, '#8a5a00');
      }
      return;
    }
    let mx = 0; for (let i = 0; i < nb; i++) if (bins[i] > mx) mx = bins[i];
    const bw = box.w / nb;
    ctx.fillStyle = '#1b1b1b';
    for (let i = 0; i < nb; i++) {
      if (!bins[i]) continue;
      const bh = mx <= 1 ? h - 4 : Math.max(3, (bins[i] / mx) * (h - 4));
      ctx.fillRect(box.x + i * bw, y + h - bh, Math.max(1, bw - .4), bh);
    }
  }

  /* A vertical line through the data at every chew, as an opt-in overlay.
   *
   * The rail below the plot is still the default and still the honest one: it
   * covers nothing. This mode is for the opposite question -- "is THIS feature
   * a chew?" -- which needs the mark on top of the sample, not beside it.
   *
   * Alpha is tied to how far apart the lines land in PIXELS, not to how many
   * chews there are. At a 10 s span they are 60 px apart and can be solid; at a
   * whole session they would be sub-pixel and a flat 0.5 alpha paints an opaque
   * wash over the very data the overlay exists to point at. Below one pixel of
   * spacing they are dropped and the panel says so, because a wash that hides
   * the signal is worse than no overlay.
   */
  function drawChewLines(ctx, box, meta, t0, t1, O, color) {
    if (!O.chewLines) return;
    const X = xMap(box, t0, t1);
    const inView = [];
    for (const c of (meta.chews || [])) if (c >= t0 && c <= t1) inView.push(c);
    if (!inView.length) return;
    const spacing = box.w / inView.length;
    if (spacing < 1.0) {
      label(ctx, inView.length.toLocaleString() + ' chews — lines hidden, zoom in',
            box.x + box.w - 5, box.y + 11, '9.5px ' + MONO, color.replace(/[\d.]+\)$/, '0.75)'),
            'right');
      return;
    }
    ctx.save();
    ctx.strokeStyle = color;
    ctx.globalAlpha = clamp(spacing / 8, 0.12, 1);
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const c of inView) {
      const x = Math.round(X(c)) + .5;
      ctx.moveTo(x, box.y); ctx.lineTo(x, box.y + box.h);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawGaps(ctx, box, gaps, t0, t1, O) {
    if (!O.gaps) return;
    const X = xMap(box, t0, t1);
    for (const g of gaps) {
      if (g.t1 < t0 || g.t0 > t1) continue;
      const a = Math.max(X(g.t0), box.x), b = Math.min(X(g.t1), box.x + box.w);
      if (b - a < .5) continue;
      hatch(ctx, a, box.y, b - a, box.h, '#b9b6ab');
      if (b - a > 46) {
        label(ctx, 'no data ' + (g.ms / 1000).toFixed(1) + ' s',
              (a + b) / 2, box.y + 11, '9.5px ' + MONO, '#6f6d66', 'center');
      }
    }
  }

  function drawTimeGrid(ctx, box, t0, t1, tRef, O) {
    if (!O.grid) return;
    const step = timeStep(t1 - t0, box.w, 84);
    const X = xMap(box, t0, t1);
    ctx.strokeStyle = GRID; ctx.lineWidth = 1; ctx.beginPath();
    for (let k = Math.ceil((t0 - tRef) / step); (k * step + tRef) <= t1; k++) {
      const x = Math.round(X(k * step + tRef)) + .5;
      ctx.moveTo(x, box.y); ctx.lineTo(x, box.y + box.h);
    }
    ctx.stroke();
  }

  function drawCursorSel(ctx, box, env) {
    const X = xMap(box, env.t0, env.t1);
    if (env.sel) {
      const a = clamp(X(Math.min(env.sel[0], env.sel[1])), box.x, box.x + box.w);
      const b = clamp(X(Math.max(env.sel[0], env.sel[1])), box.x, box.x + box.w);
      ctx.fillStyle = SEL; ctx.fillRect(a, box.y, b - a, box.h);
      ctx.strokeStyle = '#2a78d6'; ctx.lineWidth = 1;
      ctx.strokeRect(Math.round(a) + .5, box.y + .5, Math.round(b - a), box.h - 1);
    }
    if (env.O.cursor && env.cursor != null && env.cursor >= env.t0 && env.cursor <= env.t1) {
      const x = Math.round(X(env.cursor)) + .5;
      ctx.strokeStyle = CURSOR; ctx.lineWidth = 1.25;
      ctx.beginPath(); ctx.moveTo(x, box.y); ctx.lineTo(x, box.y + box.h + RAIL - 2); ctx.stroke();
    }
  }

  function frameBox(ctx, box) {
    ctx.strokeStyle = AXIS; ctx.lineWidth = 1;
    ctx.strokeRect(Math.round(box.x) + .5, Math.round(box.y) + .5,
                   Math.round(box.w) - 1, Math.round(box.h) - 1);
  }

  // ── 1-D trace panel ─────────────────────────────────────────────────────
  function drawTrace(ctx, rect, p, env) {
    const box = panelBox(rect, 'trace');
    const d = p.data, O = env.O;
    ctx.fillStyle = PLOTBG; ctx.fillRect(box.x, box.y, box.w, box.h);

    let lo, hi;
    const lock = env.yLock && env.yLock[p.channel];
    if (lock) { lo = lock[0]; hi = lock[1]; }
    else if (d.stats) { lo = d.stats.min; hi = d.stats.max; }
    if (lo == null || !isFinite(lo)) { lo = -1; hi = 1; }
    if (hi === lo) { lo -= 1; hi += 1; }
    const pad = (hi - lo) * 0.07; lo -= pad; hi += pad;
    const Y = v => box.y + box.h - ((v - lo) / (hi - lo)) * box.h;
    const X = xMap(box, env.t0, env.t1);

    drawTimeGrid(ctx, box, env.t0, env.t1, env.tRef, O);
    if (O.grid) {
      ctx.strokeStyle = GRID; ctx.lineWidth = 1; ctx.beginPath();
      for (const v of linTicks(lo, hi, 4)) {
        const y = Math.round(Y(v)) + .5;
        ctx.moveTo(box.x, y); ctx.lineTo(box.x + box.w, y);
      }
      ctx.stroke();
    }
    // d.gaps, when the layer that drew this panel supplied them: the audio runs
    // only where a food block was aligned, and hatching the SENSOR's dropouts on
    // an audio panel would mark the wrong stretches as missing on both counts.
    drawGaps(ctx, box, d.gaps || env.meta.gaps, env.t0, env.t1, O);

    ctx.save();
    ctx.beginPath(); ctx.rect(box.x, box.y, box.w, box.h); ctx.clip();
    if (lo < 0 && hi > 0) {
      ctx.strokeStyle = '#00000026'; ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(box.x, Math.round(Y(0)) + .5); ctx.lineTo(box.x + box.w, Math.round(Y(0)) + .5);
      ctx.stroke();
    }
    if (!d.segments.length) {
      label(ctx, d.pending ? 'loading…' : 'no samples in this range',
            box.x + box.w / 2, box.y + box.h / 2, '11px ' + UI, MUTED, 'center');
    }
    let nPts = 0;
    ctx.strokeStyle = O.traceColor || '#2a78d6';
    ctx.lineWidth = 1;
    ctx.lineJoin = 'round';
    for (const seg of d.segments) {
      nPts += seg.t.length;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < seg.t.length; i++) {
        const v = seg.y[i];
        if (v == null) { started = false; continue; }
        const x = X(seg.t[i]), y = Y(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    // Real samples, once there is room for them to mean something. At a 1 s
    // span the difference between "the signal" and "50 measurements" is the
    // whole question, and a bare polyline hides it.
    if (O.dots && nPts <= 400 && nPts > 1) {
      ctx.fillStyle = O.traceColor || '#2a78d6';
      for (const seg of d.segments) {
        if (seg.decimated) continue;
        for (let i = 0; i < seg.t.length; i++) {
          if (seg.y[i] == null) continue;
          ctx.beginPath(); ctx.arc(X(seg.t[i]), Y(seg.y[i]), 1.9, 0, 6.2832); ctx.fill();
        }
      }
    }
    drawChewLines(ctx, box, env.meta, env.t0, env.t1, O, 'rgba(11,11,11,0.85)');
    drawCursorSel(ctx, box, env);
    ctx.restore();
    frameBox(ctx, box);

    for (const v of linTicks(lo, hi, 4)) {
      const y = Y(v);
      if (y < box.y - 1 || y > box.y + box.h + 1) continue;
      ctx.strokeStyle = AXIS; ctx.beginPath();
      ctx.moveTo(box.x - 4, Math.round(y) + .5); ctx.lineTo(box.x, Math.round(y) + .5); ctx.stroke();
      label(ctx, fmtVal(v), box.x - 7, y + 3.5, '9.5px ' + MONO, SEC, 'right');
    }

    drawRibbon(ctx, box, env.meta.spans, env.t0, env.t1, O);
    drawRail(ctx, box, env.meta, env.t0, env.t1, O);

    label(ctx, d.label, rect.x + 2, rect.y + 12, '600 11.5px ' + UI, INK);
    ctx.font = '600 11.5px ' + UI;
    label(ctx, d.unit || '', rect.x + 6 + ctx.measureText(d.label).width, rect.y + 12,
          '9.5px ' + MONO, MUTED);
    const s = d.stats;
    const info = s
      ? 'n ' + s.n.toLocaleString() + '   min ' + fmtVal(s.min) + '   max ' + fmtVal(s.max)
        + '   mean ' + fmtVal(s.mean) + '   rms ' + fmtVal(s.rms)
        + (d.segments.some(g => g.decimated) ? '   · min/max decimated' : '   · every sample')
      : 'no samples in view';
    label(ctx, info, rect.x + rect.w - 2, rect.y + 12, '9.5px ' + MONO, MUTED, 'right');
    return box;
  }

  // ── 2-D spectrogram panel ───────────────────────────────────────────────
  function specImage(spec, seg, o) {
    // Cached per (colour map, gain, range, gamma): panning and moving the
    // cursor must not rebuild a quarter-million pixels.
    const sig = o.cmap + '|' + o.gain + '|' + o.range + '|' + o.gamma + '|' + o.ref;
    if (seg._sig === sig && seg._cv) return seg._cv;
    const cols = seg.cols, bands = spec.bands;
    if (!seg._z) seg._z = decodeZ(seg.z);
    const L = levelLUT(spec, o), lut = L.lut, cm = window.CMAPS[o.cmap] || window.CMAPS.viridis;
    const cv = document.createElement('canvas');
    cv.width = cols; cv.height = bands;
    const cx = cv.getContext('2d');
    const img = cx.createImageData(cols, bands), px = img.data, z = seg._z;
    for (let i = 0; i < cols; i++) {
      const base = i * bands;
      for (let j = 0; j < bands; j++) {
        const c = lut[z[base + j]] * 3;
        // row 0 of the bitmap is the TOP of the panel, i.e. the highest band
        const o4 = ((bands - 1 - j) * cols + i) << 2;
        px[o4] = cm[c]; px[o4 + 1] = cm[c + 1]; px[o4 + 2] = cm[c + 2]; px[o4 + 3] = 255;
      }
    }
    cx.putImageData(img, 0, 0);
    seg._cv = cv; seg._sig = sig; seg._lut = L;
    return cv;
  }

  function drawSpec(ctx, rect, p, env) {
    const box = panelBox(rect, 'spec');
    const spec = p.data, O = env.O;
    // Grey, not white: anywhere a column could not be computed -- a dropout, or
    // the half-window at a segment's edge -- must not read as "measured, and
    // empty".
    ctx.fillStyle = NODATA; ctx.fillRect(box.x, box.y, box.w, box.h);
    label(ctx, spec.label, rect.x + 2, rect.y + 12, '600 11.5px ' + UI, INK);
    ctx.font = '600 11.5px ' + UI;
    label(ctx, 'Hz × time', rect.x + 6 + ctx.measureText(spec.label).width, rect.y + 12,
          '9.5px ' + MONO, MUTED);

    if (!spec.segments.length) {
      label(ctx, spec.pending ? 'computing…'
                : (spec.notes[0] || 'nothing to transform in this range'),
            box.x + box.w / 2, box.y + box.h / 2, '11px ' + UI, MUTED, 'center');
      frameBox(ctx, box);
      drawRibbon(ctx, box, env.meta.spans, env.t0, env.t1, O);
      drawRail(ctx, box, env.meta, env.t0, env.t1, O);
      return box;
    }

    const X = xMap(box, env.t0, env.t1);
    // fmin_eff, not fmin: a log axis cannot start at 0, so the server floors it
    // and reports where the axis really begins. Labelling the bottom row "0 Hz"
    // when it is 0.02 Hz is the kind of quiet lie this page exists to avoid.
    const f0 = spec.fmin_eff != null ? spec.fmin_eff : spec.fmin;
    const s0 = fwd(spec.scale, f0), s1 = fwd(spec.scale, spec.fmax);
    const yOf = f => box.y + box.h - ((fwd(spec.scale, f) - s0) / Math.max(1e-12, s1 - s0)) * box.h;

    ctx.save();
    ctx.beginPath(); ctx.rect(box.x, box.y, box.w, box.h); ctx.clip();
    ctx.imageSmoothingEnabled = !!O.smooth;
    ctx.imageSmoothingQuality = 'high';
    // Land the bitmap on whole DEVICE pixels. A destination rect at a fractional
    // device offset makes the browser resample even when source and destination
    // are the same size, which softens an otherwise exact 1:1 blit.
    const R = (ctx.getTransform && ctx.getTransform().a) || 1;
    const snap = v => Math.round(v * R) / R;
    const yTop = snap(box.y), yBot = snap(box.y + box.h);
    for (const seg of spec.segments) {
      const cv = specImage(spec, seg, O);
      const n = seg.cols;
      // Column TIMES are centres; the painted rectangle runs edge to edge, or
      // the picture sits half a hop to the left of the data it describes.
      const dt = n > 1 ? (seg.t[n - 1] - seg.t[0]) / (n - 1) : spec.hop_s * 1000;
      const a = snap(X(seg.t[0] - dt / 2)), b = snap(X(seg.t[n - 1] + dt / 2));
      if (b < box.x || a > box.x + box.w) continue;
      ctx.drawImage(cv, 0, 0, n, spec.bands, a, yTop, Math.max(1, b - a), yBot - yTop);
    }
    ctx.restore();

    drawGaps(ctx, box, spec.gaps || env.meta.gaps, env.t0, env.t1, O);

    ctx.save();
    ctx.beginPath(); ctx.rect(box.x, box.y, box.w, box.h); ctx.clip();
    if (O.freqGrid) {
      ctx.strokeStyle = 'rgba(255,255,255,.22)'; ctx.lineWidth = 1;
      ctx.beginPath();
      for (const t of freqTicks(spec.scale, f0, spec.fmax, yOf, 26)) {
        const y = Math.round(yOf(t.v)) + .5;
        ctx.moveTo(box.x, y); ctx.lineTo(box.x + box.w, y);
      }
      ctx.stroke();
    }
    // Not on the audio panel: 1 and 2 Hz on a 24 kHz axis are two lines welded
    // to the bottom edge, marking a band this transform cannot resolve anyway.
    if (O.chewBand && spec.fmax <= 60) {
      // 1 and 2 Hz: the chew fundamental and its first harmonic. Marked because
      // it is the band every question on this dataset is asked about.
      ctx.strokeStyle = 'rgba(255,255,255,.75)'; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
      for (const f of [1, 2]) {
        if (f < f0 || f > spec.fmax) continue;
        const y = Math.round(yOf(f)) + .5;
        ctx.beginPath(); ctx.moveTo(box.x, y); ctx.lineTo(box.x + box.w, y); ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    for (const [flag, key, color, width] of
         [[O.centroid, 'centroid', '#ffffff', 1.4], [O.peak, 'peak', '#ff3b30', 1.2]]) {
      if (!flag) continue;
      ctx.strokeStyle = color; ctx.lineWidth = width;
      ctx.globalAlpha = key === 'centroid' ? .85 : .9;
      for (const seg of spec.segments) {
        const arr = seg[key];
        if (!arr) continue;
        ctx.beginPath(); let started = false;
        for (let i = 0; i < arr.length; i++) {
          const v = arr[i];
          if (v == null || !isFinite(v)) { started = false; continue; }
          const x = X(seg.t[i]), y = yOf(clamp(v, f0, spec.fmax));
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
    // white on a spectrogram: a dark line vanishes into the low-level end of
    // every colour map
    drawChewLines(ctx, box, env.meta, env.t0, env.t1, O, 'rgba(255,255,255,0.9)');
    drawCursorSel(ctx, box, env);
    ctx.restore();
    frameBox(ctx, box);

    for (const t of freqTicks(spec.scale, f0, spec.fmax, yOf, 26)) {
      const y = yOf(t.v);
      ctx.strokeStyle = AXIS; ctx.beginPath();
      ctx.moveTo(box.x - 4, Math.round(y) + .5); ctx.lineTo(box.x, Math.round(y) + .5); ctx.stroke();
      label(ctx, fmtHz(t.v), box.x - 7, y + 3.5, '9.5px ' + MONO, SEC, 'right');
    }

    drawColorbar(ctx, box, spec, O);
    drawRibbon(ctx, box, env.meta.spans, env.t0, env.t1, O);
    drawRail(ctx, box, env.meta, env.t0, env.t1, O);

    const info = spec.scale + ' · ' + spec.window + ' ' + spec.nperseg
      + (spec.nfft !== spec.nperseg ? '→' + spec.nfft : '')
      + ' (' + spec.win_s.toFixed(2) + ' s, Δf ' + spec.res_hz.toFixed(3) + ' Hz)'
      + ' · hop ' + spec.hop + ' ('
      + (spec.overlap > 0.99 ? (spec.overlap * 100).toFixed(1) : Math.round(spec.overlap * 100))
      + '% ovl)'
      + ' · ' + spec.cols + ' col';
    label(ctx, info, rect.x + rect.w - 2, rect.y + 12, '9.5px ' + MONO, MUTED, 'right');
    return box;
  }

  /* The colour bar is not decoration: without a dB axis beside it the panel is
   * a picture of relative brightness and nothing more, and two panels under
   * different gains look the same. */
  function drawColorbar(ctx, box, spec, O) {
    const L = levelLUT(spec, O), cm = window.CMAPS[O.cmap] || window.CMAPS.viridis;
    const x = box.x + box.w + 13, w = 11, y = box.y, h = box.h;
    const img = ctx.createImageData(1, Math.max(1, Math.round(h)));
    const n = img.height, px = img.data;
    const g = 1 / Math.max(0.05, O.gamma);
    for (let i = 0; i < n; i++) {
      const v = 1 - i / Math.max(1, n - 1);
      const c = Math.round(Math.pow(v, g) * 255) * 3;
      px[i * 4] = cm[c]; px[i * 4 + 1] = cm[c + 1]; px[i * 4 + 2] = cm[c + 2]; px[i * 4 + 3] = 255;
    }
    const off = document.createElement('canvas');
    off.width = 1; off.height = n;
    off.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, 1, n, x, y, w, h);
    ctx.strokeStyle = AXIS; ctx.lineWidth = 1;
    ctx.strokeRect(Math.round(x) + .5, Math.round(y) + .5, w - 1, h - 1);
    const step = niceStep((L.ref - L.floor) / 4);
    for (let v = Math.ceil(L.floor / step) * step; v <= L.ref; v += step) {
      const yy = y + h - ((v - L.floor) / Math.max(1e-9, L.ref - L.floor)) * h;
      ctx.strokeStyle = AXIS; ctx.beginPath();
      ctx.moveTo(x + w, Math.round(yy) + .5); ctx.lineTo(x + w + 3, Math.round(yy) + .5); ctx.stroke();
      label(ctx, v.toFixed(0), x + w + 5, yy + 3.5, '9px ' + MONO, MUTED);
    }
    label(ctx, 'dB', x, y - 3, '9px ' + MONO, MUTED);
  }

  // ── overview strip ──────────────────────────────────────────────────────
  function drawOverview(ctx, rect, meta, env) {
    const box = { x: rect.x + GUT_L, y: rect.y + 12, w: rect.w - GUT_L - GUT_R_TRACE,
                  h: rect.h - 12 - 15 };
    ctx.fillStyle = PLOTBG; ctx.fillRect(box.x, box.y, box.w, box.h);
    const t0 = meta.t_start, t1 = meta.t_end;
    const X = xMap(box, t0, t1);

    for (const s of meta.spans) {
      ctx.fillStyle = FOOD[s.food] || '#d8d6cf';
      ctx.globalAlpha = s.food === 'idle' ? .16 : .34;
      const a = X(s.t0), b = X(s.t1);
      ctx.fillRect(a, box.y, Math.max(1, b - a), box.h);
      ctx.globalAlpha = 1;
      if (s.food !== 'idle' && b - a > 40) {
        label(ctx, s.food, (a + b) / 2, box.y + box.h - 4, '9px ' + UI, '#4a4843', 'center');
      }
    }
    for (const g of meta.gaps) {
      hatch(ctx, X(g.t0), box.y, Math.max(1.5, X(g.t1) - X(g.t0)), box.h, '#b9b6ab');
    }
    let lo = Infinity, hi = -Infinity;
    for (const seg of meta.overview.segments) {
      for (const v of seg.y) { if (v == null) continue; if (v < lo) lo = v; if (v > hi) hi = v; }
    }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (hi === lo) hi = lo + 1;
    const Y = v => box.y + box.h - ((v - lo) / (hi - lo)) * box.h;
    ctx.strokeStyle = '#7d8a99'; ctx.lineWidth = 1;
    for (const seg of meta.overview.segments) {
      ctx.beginPath(); let started = false;
      for (let i = 0; i < seg.t.length; i++) {
        if (seg.y[i] == null) { started = false; continue; }
        const x = X(seg.t[i]), y = Y(seg.y[i]);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    // the viewport, as a window cut out of a dimmed strip
    const a = clamp(X(env.t0), box.x, box.x + box.w), b = clamp(X(env.t1), box.x, box.x + box.w);
    ctx.fillStyle = 'rgba(11,11,11,.13)';
    ctx.fillRect(box.x, box.y, a - box.x, box.h);
    ctx.fillRect(b, box.y, box.x + box.w - b, box.h);
    ctx.strokeStyle = '#2a78d6'; ctx.lineWidth = 1.5;
    ctx.strokeRect(Math.round(a) + .5, Math.round(box.y) + .5,
                   Math.max(2, Math.round(b - a)), box.h - 1);
    if (env.cursor != null) {
      const x = Math.round(X(env.cursor)) + .5;
      ctx.strokeStyle = CURSOR; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, box.y); ctx.lineTo(x, box.y + box.h); ctx.stroke();
    }
    frameBox(ctx, box);
    label(ctx, 'whole session · ' + meta.overview.channel, rect.x + 2, rect.y + 9,
          '9.5px ' + MONO, MUTED);
    label(ctx, fmtElapsed(0), box.x, rect.y + rect.h - 3, '9.5px ' + MONO, MUTED);
    label(ctx, fmtElapsed(t1 - t0), box.x + box.w, rect.y + rect.h - 3,
          '9.5px ' + MONO, MUTED, 'right');
    return box;
  }

  // ── shared time axis ────────────────────────────────────────────────────
  function drawTimeAxis(ctx, rect, env) {
    const box = { x: rect.x + GUT_L, y: rect.y, w: rect.w - GUT_L - GUT_R_TRACE, h: 8 };
    const step = timeStep(env.t1 - env.t0, box.w, 84);
    const X = xMap(box, env.t0, env.t1);
    ctx.strokeStyle = AXIS; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(box.x, rect.y + .5); ctx.lineTo(box.x + box.w, rect.y + .5); ctx.stroke();
    const withMs = step < 1000;
    ctx.beginPath();
    for (let k = Math.ceil((env.t0 - env.tRef) / step); (k * step + env.tRef) <= env.t1; k++) {
      const t = k * step + env.tRef, x = Math.round(X(t)) + .5;
      ctx.moveTo(x, rect.y); ctx.lineTo(x, rect.y + 5);
      label(ctx, fmtElapsed(t - env.tRef, withMs), x, rect.y + 15, '9.5px ' + MONO, SEC, 'center');
    }
    ctx.stroke();
    label(ctx, 'm:ss', box.x - 7, rect.y + 15, '9.5px ' + MONO, MUTED, 'right');
  }

  // ── state ───────────────────────────────────────────────────────────────
  const S = {
    session: null, meta: null,
    t0: 0, t1: 0, tRef: 0, cursor: null, sel: null,
    chans: [],                 // [{key,label,unit,one,two}] in picker order
    panels: [],                // [{id,kind,channel,data}]
    series: null, specs: {},
    yLock: null, levelRef: null,
    height: 'normal', play: null, speed: 5, token: 0, busy: 0, quality: 1,
    spec: { scale: 'linear', fmin: 0, fmax: CFG.nyquist, bands: 0,
            nperseg: 0, nfft_mult: 1, window: 'hann', detrend: 'mean',
            overlap: null },
    // The contact mic gets its OWN frequency axis and window length. Everything
    // else about the transform -- shape, zero-padding, overlap, detrend, band
    // count -- is a general choice and stays shared, so there is one set of
    // knobs to learn and only the two that cannot mean the same thing at 50 Hz
    // and 48 kHz are duplicated.
    aspec: { scale: 'linear', fmin: 0, fmax: CFG.audioNyquist, nperseg: 0 },
    audio: null,               // /api/viewer/audio: the clip table for this session
    player: null,              // {el, t0, t1, raf} while audio is playing
    O: { cmap: 'viridis', gain: 0, range: 60, gamma: 1, smooth: true,
         chews: true, chewLines: false, foods: true, gaps: true, grid: true, freqGrid: true,
         chewBand: true, centroid: false, peak: false, cursor: true, dots: true,
         traceColor: '#2a78d6', ref: null }
  };

  const MIN_SPAN_MS = 200;                  // 10 samples; below this nothing is a signal

  function setView(a, b, refetch) {
    const lo = S.meta.t_start, hi = S.meta.t_end;
    let span = clamp(b - a, MIN_SPAN_MS, hi - lo);
    let t0 = clamp(a, lo, hi - span);
    S.t0 = Math.round(t0); S.t1 = Math.round(t0 + span);
    if (S.cursor == null || S.cursor < S.t0 || S.cursor > S.t1) {
      S.cursor = clamp(S.cursor == null ? S.t0 : S.cursor, S.t0, S.t1);
    }
    render();
    queueHash();
    if (refetch !== false) scheduleFetch();
  }

  // history.replaceState on every mousemove of a drag is expensive and pointless;
  // the address bar only has to be right once the view settles.
  let hashTimer = null;
  function queueHash() {
    clearTimeout(hashTimer);
    hashTimer = setTimeout(writeHash, 220);
  }
  function zoomAt(tAnchor, factor) {
    const span = S.t1 - S.t0;
    const f = clamp((tAnchor - S.t0) / Math.max(1, span), 0, 1);
    const ns = clamp(span * factor, MIN_SPAN_MS, S.meta.t_end - S.meta.t_start);
    setView(tAnchor - f * ns, tAnchor - f * ns + ns);
  }

  // ── fetching ────────────────────────────────────────────────────────────
  function plotPx(kind) {
    const el = $('#sv-panels');
    const w = (el && el.clientWidth) || 1000;
    return Math.max(200, Math.round(w - GUT_L - (kind === 'spec' ? GUT_R_SPEC : GUT_R_TRACE)));
  }
  /* Plot-box height of a spectrogram panel, in logical px -- the lanes above and
     below it are fixed, so this is what the bitmap has to fill. */
  function specPlotH() {
    return Math.max(20, panelHeight('spec') - HEAD - RIB - 1 - RAIL - 4);
  }
  /* Device pixels per logical pixel for the CURRENT render. Every resolution the
     page asks the server for is derived from this: one STFT cell per device
     pixel is the point at which the browser stops having to interpolate, and
     interpolation is what "blurry" means here. */
  function renderPx() { return (window.devicePixelRatio || 1) * (S.quality || 1); }
  function qs(o) {
    return Object.keys(o).filter(k => o[k] !== null && o[k] !== undefined && o[k] !== '')
      .map(k => k + '=' + encodeURIComponent(o[k])).join('&');
  }
  function specParams(ch) {
    const p = ch === 'audio' ? S.aspec : S.spec;
    return {
      session: S.session, channel: ch, t0: S.t0, t1: S.t1,
      scale: p.scale, fmin: p.fmin, fmax: p.fmax,
      // bands 0 = auto: one band per device pixel of panel height. Pinned at 256
      // this was the single biggest source of softness -- a tall panel on a 2x
      // display is ~680 device pixels, so 256 rows were being stretched 2.7x.
      bands: S.spec.bands || clamp(Math.round(specPlotH() * renderPx()), 128, 2048),
      nperseg: p.nperseg || null, nfft_mult: S.spec.nfft_mult, window: S.spec.window,
      detrend: S.spec.detrend, overlap: S.spec.overlap,
      max_cols: clamp(Math.round(plotPx('spec') * renderPx()), 400, 8000),
      // Always on: they cost a few numbers per column, and fetching them
      // unconditionally is what lets their checkboxes redraw with no round trip.
      overlays: 1
    };
  }

  let fetchTimer = null;
  function scheduleFetch(delay) {
    clearTimeout(fetchTimer);
    fetchTimer = setTimeout(fetchData, delay == null ? 130 : delay);
  }

  async function fetchData() {
    if (!S.session || !S.meta) return;
    const tok = ++S.token;
    const one = S.chans.filter(c => c.one).map(c => c.key);
    const two = S.chans.filter(c => c.two).map(c => c.key);
    if (!one.length && !two.length) { S.series = null; S.specs = {}; render(); return; }
    S.busy++; setStatus();
    const jobs = [];
    if (one.length) {
      jobs.push(AN.getJSON('/api/viewer/series?' + qs({
        session: S.session, channels: one.join(','), t0: S.t0, t1: S.t1,
        // two per device pixel: min/max decimation emits a pair per bucket, so
        // this is exactly one bucket per device column and no spike is dropped
        max_points: clamp(Math.round(plotPx('trace') * renderPx() * 2), 500, 20000)
      })).then(d => { if (tok === S.token) S.series = d; }));
    } else S.series = null;
    for (const ch of two) {
      jobs.push(AN.getJSON('/api/viewer/spectrogram?' + qs(specParams(ch)))
        .then(d => { if (tok === S.token) S.specs[ch] = d; }));
    }
    for (const k of Object.keys(S.specs)) if (two.indexOf(k) < 0) delete S.specs[k];
    try {
      await Promise.all(jobs);
    } catch (e) {
      if (tok === S.token) $('#sv-err').textContent = 'load failed: ' + e.message;
    } finally {
      S.busy--;
      if (tok === S.token) { $('#sv-err').textContent = ''; setStatus(); render(); }
    }
  }

  function setStatus() {
    $('#sv-busy').style.visibility = S.busy > 0 ? 'visible' : 'hidden';
  }

  // ── panel list & DOM ────────────────────────────────────────────────────
  function buildPanels() {
    const out = [];
    for (const c of S.chans) {
      if (c.one) {
        const d = S.series && S.series.series.find(x => x.channel === c.key);
        out.push({ id: c.key + '|1d', kind: 'trace', channel: c.key,
                   data: d || { channel: c.key, label: c.label, unit: c.unit,
                                segments: [], stats: null, pending: true } });
      }
      if (c.two) {
        const d = S.specs[c.key];
        out.push({ id: c.key + '|2d', kind: 'spec', channel: c.key,
                   data: d || { channel: c.key, label: c.label, unit: c.unit,
                                segments: [], notes: [], pending: true, scale: S.spec.scale,
                                fmin: S.spec.fmin, fmax: S.spec.fmax, bands: S.spec.bands,
                                zmin: 0, zmax: 1, quant: 65535, hop_s: 1, cols: 0 } });
      }
    }
    S.panels = out;
  }

  function syncPanelDOM() {
    const host = $('#sv-panels');
    const want = S.panels.map(p => p.id).join(',');
    if (host.dataset.sig !== want) {
      host.innerHTML = '';
      if (!S.panels.length) {
        host.innerHTML = '<div class="sv-empty">No view selected — turn on <b>1D</b> or '
          + '<b>2D</b> for at least one channel above.</div>';
      }
      for (const p of S.panels) {
        const d = document.createElement('div');
        d.className = 'sv-panel'; d.dataset.id = p.id;
        // The canvas gets its own positioned wrapper so the hover tools anchor to
        // the drawing, not to the panel: anchored to the panel they land on top
        // of a notes banner whenever one is present.
        d.innerHTML = '<div class="cvwrap"><canvas></canvas>'
          + '<div class="tools"><button data-act="png" title="Download this panel as PNG">PNG</button>'
          + '<button data-act="solo" title="Show only this channel">solo</button>'
          + '<button data-act="close" title="Hide this panel">✕</button></div></div>'
          + '<div class="notes"></div>';
        host.appendChild(d);
        wirePanel(d, p.id);
      }
      host.dataset.sig = want;
    }
  }

  // ── render ──────────────────────────────────────────────────────────────
  function env() {
    return { t0: S.t0, t1: S.t1, tRef: S.tRef, cursor: S.cursor, sel: S.sel,
             meta: S.meta, O: S.O, yLock: S.yLock };
  }
  function panelHeight(kind) { return PANEL_H[S.height][kind]; }

  function render() {
    if (!S.meta) return;
    buildPanels();
    syncPanelDOM();
    const e = env();
    for (const p of S.panels) {
      const host = $('#sv-panels .sv-panel[data-id="' + CSS.escape(p.id) + '"]');
      if (!host) continue;
      const cv = host.querySelector('canvas');
      const h = panelHeight(p.kind);
      const f = fitCanvas(cv, h);
      const rect = { x: 0, y: 0, w: f.w, h: h };
      (p.kind === 'spec' ? drawSpec : drawTrace)(f.ctx, rect, p, e);
      const notes = host.querySelector('.notes');
      const list = (p.kind === 'spec' && p.data.notes) ? p.data.notes : [];
      notes.innerHTML = list.map(n => '<div class="sv-note">' + esc(n) + '</div>').join('');
    }
    const ov = $('#sv-overview');
    const fo = fitCanvas(ov, 74);
    drawOverview(fo.ctx, { x: 0, y: 0, w: fo.w, h: 74 }, S.meta, e);
    const ax = $('#sv-axis');
    const fa = fitCanvas(ax, 22);
    drawTimeAxis(fa.ctx, { x: 0, y: 0, w: fa.w, h: 22 }, e);
    readout();
  }
  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

  function foodAt(t) {
    for (const s of S.meta.spans) if (t >= s.t0 && t <= s.t1) return s.food;
    return '—';
  }
  function rateLine() {
    let out = CFG.fs + ' Hz  ·  Nyquist ' + CFG.nyquist + ' Hz';
    const a = S.chans.find(c => c.key === 'audio' && (c.one || c.two));
    if (a && S.audio && S.audio.fs) {
      out += '   ·   mic ' + (S.audio.fs / 1000) + ' kHz  ·  Nyquist '
           + (S.audio.fs / 2000) + ' kHz';
    }
    return out;
  }
  let hoverInfo = '';
  function readout() {
    const span = S.t1 - S.t0;
    const rows = [
      ['session', S.session],
      ['view', fmtElapsed(S.t0 - S.tRef, span < 10000) + ' → '
             + fmtElapsed(S.t1 - S.tRef, span < 10000) + '  (' + fmtSpan(span) + ')'],
      ['cursor', S.cursor == null ? '—'
             : fmtElapsed(S.cursor - S.tRef, true) + '  ·  ' + foodAt(S.cursor)],
      ['rate', rateLine()],
    ];
    if (hoverInfo) rows.push(['at pointer', hoverInfo]);
    $('#sv-read').innerHTML = rows.map(r =>
      '<span><span class="k">' + r[0] + '</span> <b>' + esc(r[1]) + '</b></span>').join('');
  }

  // ── pointer interaction ─────────────────────────────────────────────────
  function boxFor(id, cv) {
    const p = S.panels.find(x => x.id === id);
    if (!p) return null;
    return { box: panelBox({ x: 0, y: 0, w: cv.clientWidth, h: panelHeight(p.kind) }, p.kind),
             panel: p };
  }
  const tAtX = (box, x) => S.t0 + ((x - box.x) / Math.max(1, box.w)) * (S.t1 - S.t0);

  function wirePanel(el, id) {
    const cv = el.querySelector('canvas');
    let drag = null;

    cv.addEventListener('wheel', ev => {
      const b = boxFor(id, cv); if (!b) return;
      ev.preventDefault();
      const x = ev.offsetX;
      if (ev.shiftKey) {                       // shift: pan instead of zoom
        const d = (ev.deltaY || ev.deltaX) / Math.max(1, b.box.w) * (S.t1 - S.t0);
        setView(S.t0 + d, S.t1 + d);
        return;
      }
      const f = ev.deltaY > 0 ? 1.3 : 1 / 1.3;
      zoomAt(tAtX(b.box, clamp(x, b.box.x, b.box.x + b.box.w)), f);
    }, { passive: false });

    cv.addEventListener('mousedown', ev => {
      const b = boxFor(id, cv); if (!b) return;
      if (ev.button !== 0) return;
      const t = tAtX(b.box, ev.offsetX);
      drag = { x0: ev.offsetX, t0: t, view: [S.t0, S.t1], box: b.box,
               mode: (ev.shiftKey || ev.altKey) ? 'select' : 'pan', moved: false };
      el.classList.add('dragging');
      ev.preventDefault();
    });

    cv.addEventListener('mousemove', ev => {
      const b = boxFor(id, cv); if (!b) return;
      if (!drag) { hover(b, ev); return; }
      if (Math.abs(ev.offsetX - drag.x0) > 2) drag.moved = true;
      if (drag.mode === 'select') {
        S.sel = [drag.t0, tAtX(drag.box, clamp(ev.offsetX, drag.box.x, drag.box.x + drag.box.w))];
        render();
      } else {
        const dt = ((ev.offsetX - drag.x0) / Math.max(1, drag.box.w)) * (drag.view[1] - drag.view[0]);
        setView(drag.view[0] - dt, drag.view[1] - dt, false);
        scheduleFetch(160);
      }
    });

    cv.addEventListener('mouseleave', () => { hoverInfo = ''; readout(); });

    window.addEventListener('mouseup', () => {
      if (!drag) return;
      el.classList.remove('dragging');
      if (drag.mode === 'select' && S.sel) {
        const a = Math.min(S.sel[0], S.sel[1]), b2 = Math.max(S.sel[0], S.sel[1]);
        S.sel = null;
        if (b2 - a >= MIN_SPAN_MS) setView(a, b2); else render();
      } else if (!drag.moved) {
        S.cursor = Math.round(clamp(drag.t0, S.t0, S.t1)); render();
      } else scheduleFetch(0);
      drag = null;
    });

    cv.addEventListener('dblclick', ev => {
      const b = boxFor(id, cv); if (!b) return;
      zoomAt(tAtX(b.box, ev.offsetX), 2.5);
    });

    el.querySelectorAll('.tools button').forEach(btn => {
      btn.addEventListener('click', () => {
        const p = S.panels.find(x => x.id === id); if (!p) return;
        const act = btn.dataset.act;
        if (act === 'png') return exportPanel(p);
        const c = S.chans.find(x => x.key === p.channel);
        if (act === 'close') { if (p.kind === 'spec') c.two = false; else c.one = false; }
        if (act === 'solo') {
          S.chans.forEach(x => { x.one = false; x.two = false; });
          if (p.kind === 'spec') c.two = true; else c.one = true;
        }
        syncChannelButtons(); render(); scheduleFetch(0);
      });
    });
  }

  /* Pointer readout. On a spectrogram this reports the actual dB of the cell
   * under the pointer, read back out of the quantised matrix -- a colour map
   * cannot be read to a number by eye, and the number is usually the question. */
  function hover(b, ev) {
    const box = b.box, p = b.panel;
    if (ev.offsetX < box.x || ev.offsetX > box.x + box.w
        || ev.offsetY < box.y || ev.offsetY > box.y + box.h) { hoverInfo = ''; readout(); return; }
    const t = tAtX(box, ev.offsetX);
    let txt = fmtElapsed(t - S.tRef, (S.t1 - S.t0) < 20000);
    if (p.kind === 'trace') {
      let best = null, bd = Infinity;
      for (const seg of p.data.segments || []) {
        for (let i = 0; i < seg.t.length; i++) {
          const d = Math.abs(seg.t[i] - t);
          if (d < bd && seg.y[i] != null) { bd = d; best = seg.y[i]; }
        }
      }
      txt += '   ' + p.data.label + ' = ' + (best == null ? '—' : fmtVal(best))
           + ' ' + (p.data.unit || '')
           + (bd > (S.t1 - S.t0) / 200 ? '  (nearest drawn point)' : '');
    } else {
      const sp = p.data;
      if (!sp.segments || !sp.segments.length) { hoverInfo = txt; readout(); return; }
      const f0 = sp.fmin_eff != null ? sp.fmin_eff : sp.fmin;
      const s0 = fwd(sp.scale, f0), s1 = fwd(sp.scale, sp.fmax);
      const frac = 1 - (ev.offsetY - box.y) / Math.max(1, box.h);
      const f = inv(sp.scale, s0 + frac * (s1 - s0));
      txt += '   ' + fmtHz(f) + ' Hz';
      let seg = null;
      for (const g of sp.segments) if (t >= g.t[0] && t <= g.t[g.cols - 1]) { seg = g; break; }
      if (seg) {
        if (!seg._z) seg._z = decodeZ(seg.z);
        const dt = seg.cols > 1 ? (seg.t[seg.cols - 1] - seg.t[0]) / (seg.cols - 1) : 1;
        const i = clamp(Math.round((t - seg.t[0]) / Math.max(1e-9, dt)), 0, seg.cols - 1);
        const j = clamp(Math.floor(frac * sp.bands), 0, sp.bands - 1);
        const db = sp.zmin + seg._z[i * sp.bands + j] * (sp.zmax - sp.zmin) / sp.quant;
        txt += ' = ' + db.toFixed(1) + ' dB';
        if (seg.peak) txt += '   peak ' + fmtHz(seg.peak[i]) + ' Hz';
        if (seg.centroid && seg.centroid[i] != null) {
          txt += '   centroid ' + fmtHz(seg.centroid[i]) + ' Hz';
        }
      } else txt += '   (no data)';
    }
    hoverInfo = txt; readout();
  }

  function wireOverview() {
    const cv = $('#sv-overview');
    let drag = null;
    const box = () => ({ x: GUT_L, w: cv.clientWidth - GUT_L - GUT_R_TRACE });
    const tAt = x => {
      const b = box();
      return S.meta.t_start + clamp((x - b.x) / b.w, 0, 1) * (S.meta.t_end - S.meta.t_start);
    };
    cv.addEventListener('mousedown', ev => {
      const t = tAt(ev.offsetX), span = S.t1 - S.t0;
      const inside = t >= S.t0 && t <= S.t1;
      drag = { mode: ev.shiftKey ? 'new' : (inside ? 'move' : 'jump'), t0: t, span: span,
               off: t - S.t0 };
      if (drag.mode === 'jump') setView(t - span / 2, t + span / 2);
      ev.preventDefault();
    });
    cv.addEventListener('mousemove', ev => {
      if (!drag) return;
      const t = tAt(ev.offsetX);
      if (drag.mode === 'new') { S.sel = [drag.t0, t]; render(); }
      else { setView(t - drag.off, t - drag.off + drag.span, false); scheduleFetch(160); }
    });
    window.addEventListener('mouseup', () => {
      if (!drag) return;
      if (drag.mode === 'new' && S.sel) {
        const a = Math.min(S.sel[0], S.sel[1]), b = Math.max(S.sel[0], S.sel[1]);
        S.sel = null;
        if (b - a >= MIN_SPAN_MS) setView(a, b); else render();
      } else scheduleFetch(0);
      drag = null;
    });
  }

  // ── export ──────────────────────────────────────────────────────────────
  function saveCanvas(cv, name) {
    cv.toBlob(b => {
      const u = URL.createObjectURL(b);
      const a = document.createElement('a');
      a.href = u; a.download = name;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(u), 4000);
    }, 'image/png');
  }
  const stamp = () => S.session + '_' + fmtElapsed(S.t0 - S.tRef).replace(':', 'm')
                    + '+' + fmtSpan(S.t1 - S.t0).replace(/[ .]/g, '');

  function renderInto(ctx, w, scale, opts) {
    // The exported figure is produced by the SAME draw calls as the screen, at
    // a different scale -- never by a second code path that can disagree with
    // what the user is looking at.
    const e = env();
    ctx.save();
    ctx.scale(scale, scale);
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, w, 100000);
    let y = 12;
    if (opts.title) {
      label(ctx, S.meta.id.replace(/_/g, ' ') + '   ·   ' + foodAt(S.cursor == null ? S.t0 : S.cursor),
            14, y + 12, '650 15px ' + UI, INK);
      label(ctx, fmtElapsed(S.t0 - S.tRef, true) + ' → ' + fmtElapsed(S.t1 - S.tRef, true)
            + '   (' + fmtSpan(S.t1 - S.t0) + ')   ·   ' + CFG.fs + ' Hz',
            w - 14, y + 12, '11px ' + MONO, SEC, 'right');
      y += 26;
      drawOverview(ctx, { x: 14, y: y, w: w - 28, h: 66 }, S.meta, e);
      y += 74;
    }
    for (const p of S.panels) {
      const h = panelHeight(p.kind);
      (p.kind === 'spec' ? drawSpec : drawTrace)(ctx, { x: 14, y: y, w: w - 28, h: h }, p, e);
      y += h + 10;
    }
    drawTimeAxis(ctx, { x: 14, y: y, w: w - 28, h: 22 }, e);
    y += 26;
    if (opts.title) {
      const sp = S.spec;
      const foot = 'STFT: ' + sp.scale + ' scale, ' + sp.fmin + '–' + sp.fmax + ' Hz, '
        + sp.bands + ' bands · window ' + (sp.nperseg || 'auto') + ' ' + sp.window
        + ' · zero-pad ×' + sp.nfft_mult + ' · detrend ' + sp.detrend
        + ' · overlap ' + (sp.overlap == null ? 'auto' : Math.round(sp.overlap * 100) + '%')
        + '   |   display: ' + S.O.cmap + ', gain ' + S.O.gain + ' dB, range '
        + S.O.range + ' dB, γ ' + S.O.gamma;
      label(ctx, foot, 14, y + 10, '9.5px ' + MONO, MUTED);
      y += 18;
      label(ctx, 'pipeline stage 1 · ' + location.host + '/signal-viewer', 14, y + 10,
            '9.5px ' + MONO, '#b3b1a9');
      y += 14;
    }
    ctx.restore();
    return y;
  }

  /* Re-fetch at the export's own resolution before drawing it.
     Redrawing the on-screen bitmap into a 3x canvas is a 3x UPSCALE -- the file
     is bigger and no sharper, which is the one thing an export must not be. So
     the quality factor is raised, the data is refetched at that resolution, and
     only then is the figure drawn. Restoring the factor afterwards deliberately
     does NOT refetch: the higher-resolution data renders correctly on screen
     too, and the next natural fetch returns to the display budget. */
  async function atExportQuality(scale, draw) {
    const btn = $('#sv-png');
    const label = btn.textContent;
    const prev = S.quality;
    btn.disabled = true; btn.textContent = 'rendering…';
    try {
      if (scale > 1) { S.quality = prev * scale; await fetchData(); }
      draw();
    } finally {
      S.quality = prev;
      btn.disabled = false; btn.textContent = label;
      render();
    }
  }

  function exportFigure() {
    const scale = Number($('#sv-pngscale').value) || 2;
    return atExportQuality(scale, () => {
      const w = Math.max(900, $('#sv-panels').clientWidth);
      const probe = document.createElement('canvas').getContext('2d');
      const h = renderInto(probe, w, 1, { title: true });   // measure pass
      const cv = document.createElement('canvas');
      cv.width = Math.round(w * scale); cv.height = Math.round(h * scale);
      renderInto(cv.getContext('2d'), w, scale, { title: true });
      saveCanvas(cv, 'signal_' + stamp() + '.png');
    });
  }

  function exportPanel(p) {
    const scale = Number($('#sv-pngscale').value) || 2;
    return atExportQuality(scale, () => {
      const cur = S.panels.find(x => x.id === p.id) || p;   // refetched instance
      const w = Math.max(700, $('#sv-panels').clientWidth);
      const h = panelHeight(cur.kind) + 30;
      const cv = document.createElement('canvas');
      cv.width = Math.round(w * scale); cv.height = Math.round(h * scale);
      const ctx = cv.getContext('2d');
      ctx.scale(scale, scale);
      ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h);
      (cur.kind === 'spec' ? drawSpec : drawTrace)(
        ctx, { x: 8, y: 4, w: w - 16, h: h - 30 }, cur, env());
      drawTimeAxis(ctx, { x: 8, y: h - 24, w: w - 16, h: 22 }, env());
      saveCanvas(cv, cur.channel + '_' + (cur.kind === 'spec' ? 'spectrogram' : 'trace')
                     + '_' + stamp() + '.png');
    });
  }

  // ── channel picker ──────────────────────────────────────────────────────
  function buildChannelPicker() {
    const host = $('#sv-chans');
    host.innerHTML = '';
    for (const g of CFG.groups) {
      const d = document.createElement('div');
      d.className = 'sv-chgrp';
      d.innerHTML = '<h4>' + esc(g.group) + '</h4>' + g.channels.map(c =>
        '<div class="sv-chrow" data-ch="' + c.key + '">'
        + '<span class="nm"><b>' + esc(c.key) + '</b> <span class="u">' + esc(c.unit) + '</span></span>'
        + '<button data-v="one" title="1-D trace">1D</button>'
        + '<button data-v="two" title="2-D spectrogram">2D</button></div>').join('');
      host.appendChild(d);
    }
    host.addEventListener('click', ev => {
      const btn = ev.target.closest('button'); if (!btn) return;
      const key = btn.closest('.sv-chrow').dataset.ch;
      const c = S.chans.find(x => x.key === key); if (!c) return;
      c[btn.dataset.v] = !c[btn.dataset.v];
      syncChannelButtons(); render(); scheduleFetch(0);
    });
  }
  function syncChannelButtons() {
    $$('#sv-chans .sv-chrow').forEach(row => {
      const c = S.chans.find(x => x.key === row.dataset.ch);
      row.querySelectorAll('button').forEach(b =>
        b.classList.toggle('on', !!(c && c[b.dataset.v])));
    });
  }

  // ── URL state ───────────────────────────────────────────────────────────
  // So a view can be pasted to someone else and come back the same view. Only
  // the settings that change what is SHOWN are encoded; caches and transient
  // drag state are not.
  function writeHash() {
    const on = S.chans.filter(c => c.one || c.two)
      .map(c => c.key + (c.one ? '1' : '') + (c.two ? '2' : '')).join('.');
    const h = qs({
      s: S.session, a: S.t0, b: S.t1, c: on,
      sc: S.spec.scale, f0: S.spec.fmin, f1: S.spec.fmax, bd: S.spec.bands,
      np: S.spec.nperseg || 0, zp: S.spec.nfft_mult, w: S.spec.window,
      dt: S.spec.detrend, ov: S.spec.overlap == null ? '' : S.spec.overlap,
      asc: S.aspec.scale, af0: S.aspec.fmin, af1: S.aspec.fmax,
      anp: S.aspec.nperseg || 0,
      cm: S.O.cmap, g: S.O.gain, r: S.O.range, gm: S.O.gamma, ht: S.height,
      q: S.quality
    });
    history.replaceState(null, '', '#' + h);
  }
  function readHash() {
    const out = {};
    for (const kv of location.hash.replace(/^#/, '').split('&')) {
      if (!kv) continue;
      const i = kv.indexOf('=');
      out[kv.slice(0, i)] = decodeURIComponent(kv.slice(i + 1));
    }
    return out;
  }

  // ── controls ────────────────────────────────────────────────────────────
  function bindSpec(id, key, cast) {
    const el = $(id);
    el.addEventListener('change', () => {
      S.spec[key] = cast ? cast(el.value) : el.value;
      if (key === 'scale' && S.spec.scale !== 'linear' && S.spec.fmin < 0.1) {
        // 0 Hz is not a point on a log axis, and the decade below 0.2 Hz is
        // under the resolution of any window short enough to be useful here.
        S.spec.fmin = 0.2; $('#sv-fmin').value = 0.2;
      }
      writeHash(); scheduleFetch(0);
    });
  }
  function bindDisp(id, key, cast, live) {
    const el = $(id);
    const fn = () => {
      S.O[key] = cast ? cast(el.value) : el.value;
      const v = $('#v-' + key);
      if (v) v.textContent = (key === 'gamma' ? S.O[key].toFixed(2) : S.O[key] + ' dB');
      render(); writeHash();
    };
    el.addEventListener(live ? 'input' : 'change', fn);
    fn();
  }

  function wireControls() {
    $('#sv-part').addEventListener('change', () => { fillDevices(); loadSession(); });
    $('#sv-dev').addEventListener('change', loadSession);

    $('#sv-span').addEventListener('change', e => {
      const v = e.target.value;
      if (!v) return;
      const anchor = S.cursor == null ? (S.t0 + S.t1) / 2 : S.cursor;
      if (v === 'all') setView(S.meta.t_start, S.meta.t_end);
      else { const n = Number(v); setView(anchor - n / 2, anchor + n / 2); }
    });
    $('#sv-jump').addEventListener('change', e => {
      if (!e.target.value) return;
      const [a, b] = e.target.value.split(':').map(Number);
      S.cursor = a; setView(a, Math.min(b, a + 60000));
    });
    $('#sv-zin').addEventListener('click', () => zoomAt(S.cursor == null ? (S.t0 + S.t1) / 2 : S.cursor, 1 / 2));
    $('#sv-zout').addEventListener('click', () => zoomAt(S.cursor == null ? (S.t0 + S.t1) / 2 : S.cursor, 2));
    $('#sv-all').addEventListener('click', () => setView(S.meta.t_start, S.meta.t_end));
    $('#sv-left').addEventListener('click', () => pan(-0.5));
    $('#sv-right').addEventListener('click', () => pan(0.5));
    $('#sv-play').addEventListener('click', togglePlay);
    $('#sv-speed').addEventListener('change', e => { S.speed = Number(e.target.value); });

    bindSpec('#sv-scale', 'scale');
    bindSpec('#sv-fmin', 'fmin', Number);
    bindSpec('#sv-fmax', 'fmax', Number);
    bindSpec('#sv-bands', 'bands', Number);
    bindSpec('#sv-nperseg', 'nperseg', Number);
    bindSpec('#sv-nfft', 'nfft_mult', Number);
    bindSpec('#sv-window', 'window');
    bindSpec('#sv-detrend', 'detrend');
    $('#sv-overlap').addEventListener('change', e => {
      S.spec.overlap = e.target.value === '' ? null : Number(e.target.value);
      writeHash(); scheduleFetch(0);
    });
    // The mic's axis is bound to S.aspec, not S.spec: same handlers, other object.
    const bindA = (id, key, cast) => {
      const el = $(id);
      el.addEventListener('change', () => {
        S.aspec[key] = cast ? cast(el.value) : el.value;
        if (key === 'scale' && S.aspec.scale !== 'linear' && S.aspec.fmin < 1) {
          // Same reason as the sensor axis: a log axis has no 0 Hz, and the
          // decade below 10 Hz is under the resolution of any usable window.
          S.aspec.fmin = 10; $('#sv-afmin').value = 10;
        }
        writeHash(); scheduleFetch(0);
      });
    };
    bindA('#sv-ascale', 'scale');
    bindA('#sv-afmin', 'fmin', Number);
    bindA('#sv-afmax', 'fmax', Number);
    bindA('#sv-anperseg', 'nperseg', Number);
    $$('.afpreset').forEach(b => b.addEventListener('click', () => {
      S.aspec.fmin = Number(b.dataset.lo); S.aspec.fmax = Number(b.dataset.hi);
      $('#sv-afmin').value = S.aspec.fmin; $('#sv-afmax').value = S.aspec.fmax;
      writeHash(); scheduleFetch(0);
    }));
    $('#sv-listen').addEventListener('click', listen);
    $('#sv-wav').addEventListener('click', () => {
      if (!S.audio || !S.audio.clips.length) {
        $('#sv-audio-msg').textContent = 'no contact-mic audio for this session'; return;
      }
      location.href = '/api/viewer/audio.wav?' + qs({
        session: S.session, t0: S.t0, t1: S.t1 });
    });

    $$('.fpreset').forEach(b => b.addEventListener('click', () => {
      S.spec.fmin = Number(b.dataset.lo); S.spec.fmax = Number(b.dataset.hi);
      $('#sv-fmin').value = S.spec.fmin; $('#sv-fmax').value = S.spec.fmax;
      writeHash(); scheduleFetch(0);
    }));

    bindDisp('#sv-cmap', 'cmap');
    bindDisp('#sv-gain', 'gain', Number, true);
    bindDisp('#sv-range', 'range', Number, true);
    bindDisp('#sv-gamma', 'gamma', Number, true);

    $('#sv-smooth').addEventListener('click', e => {
      S.O.smooth = !S.O.smooth; e.target.classList.toggle('on', S.O.smooth); render();
    });
    $('#sv-lock').addEventListener('click', e => {
      if (S.O.ref != null) S.O.ref = null;
      else {
        // Freeze the ceiling at what is on screen now, so panning stops
        // re-normalising and two moments become comparable.
        let m = -Infinity;
        for (const k in S.specs) if (S.specs[k].segments.length) m = Math.max(m, S.specs[k].zmax);
        S.O.ref = isFinite(m) ? m : null;
      }
      e.target.classList.toggle('on', S.O.ref != null);
      e.target.textContent = S.O.ref == null ? 'Lock levels' : 'Levels locked';
      render();
    });
    $('#sv-ylock').addEventListener('click', e => {
      if (S.yLock) S.yLock = null;
      else {
        S.yLock = {};
        for (const p of S.panels) {
          if (p.kind === 'trace' && p.data.stats) {
            S.yLock[p.channel] = [p.data.stats.min, p.data.stats.max];
          }
        }
      }
      e.target.classList.toggle('on', !!S.yLock);
      e.target.textContent = S.yLock ? 'Y locked' : 'Lock Y';
      render();
    });

    $$('.ov').forEach(cb => {
      cb.checked = !!S.O[cb.dataset.k];
      cb.addEventListener('change', () => {
        S.O[cb.dataset.k] = cb.checked;
        if (S.meta) fillLegend();      // the legend names what is currently drawn
        render();
      });
    });
    $('#sv-height').addEventListener('change', e => {
      S.height = e.target.value; render(); writeHash();
      scheduleFetch(0);          // panel height changed -> so did the band budget
    });
    $('#sv-quality').addEventListener('change', e => {
      S.quality = Number(e.target.value) || 1;
      render(); writeHash(); scheduleFetch(0);
    });

    $('#sv-png').addEventListener('click', exportFigure);
    $('#sv-csv').addEventListener('click', () => {
      // Audio is excluded: one second of it is 48,000 rows against the grid's
      // 50, and ⤓ WAV is its export.
      const on = S.chans.filter(c => (c.one || c.two) && c.key !== 'audio')
        .map(c => c.key);
      if (!on.length) return;
      location.href = '/api/viewer/export.csv?' + qs({
        session: S.session, channels: on.join(','), t0: S.t0, t1: S.t1 });
    });

    document.addEventListener('keydown', ev => {
      if (/^(INPUT|SELECT|TEXTAREA)$/.test((ev.target.tagName || '')) ) return;
      const k = ev.key;
      if (k === ' ') { ev.preventDefault(); togglePlay(); }
      else if (k === 'l' || k === 'L') { ev.preventDefault(); listen(); }
      else if (k === 'ArrowLeft') { ev.preventDefault(); pan(ev.shiftKey ? -0.5 : -0.1); }
      else if (k === 'ArrowRight') { ev.preventDefault(); pan(ev.shiftKey ? 0.5 : 0.1); }
      else if (k === '+' || k === '=') zoomAt(S.cursor == null ? (S.t0 + S.t1) / 2 : S.cursor, 1 / 1.6);
      else if (k === '-' || k === '_') zoomAt(S.cursor == null ? (S.t0 + S.t1) / 2 : S.cursor, 1.6);
      else if (k === 'Home') setView(S.meta.t_start, S.meta.t_end);
    });

    let rz = null;
    window.addEventListener('resize', () => {
      render();
      clearTimeout(rz); rz = setTimeout(fetchData, 320);   // re-fit column budget
    });
  }

  function pan(frac) {
    const d = (S.t1 - S.t0) * frac;
    if (S.cursor != null) S.cursor += d;
    setView(S.t0 + d, S.t1 + d);
  }
  function togglePlay() {
    const b = $('#sv-play');
    if (S.play) { clearInterval(S.play); S.play = null; b.textContent = '▶ Play'; return; }
    b.textContent = '⏸ Pause';
    S.play = setInterval(() => {
      const step = 60 * S.speed;
      S.cursor = (S.cursor == null ? S.t0 : S.cursor) + step;
      if (S.cursor >= S.meta.t_end) { S.cursor = S.meta.t_end; togglePlay(); render(); return; }
      if (S.cursor > S.t0 + (S.t1 - S.t0) * 0.82) {
        setView(S.t0 + step * 6, S.t1 + step * 6, false);
        scheduleFetch(200);
      } else render();
    }, 60);
  }

  // ── audio playback ──────────────────────────────────────────────────────
  /* Play the visible range and drive the cursor from the audio element's OWN
   * clock, not from a timer alongside it. A timer drifts against the sound card
   * within seconds, and a playhead that is 200 ms from what you are hearing is
   * worse than no playhead when the question is which transient is the chew.
   *
   * The server builds the wav on the TIMELINE -- silence wherever no clip covers
   * the range -- so `t0 + currentTime` is the true session time throughout, even
   * across a stretch with no recording.
   */
  function stopListen(msg) {
    const b = $('#sv-listen');
    if (S.player) {
      cancelAnimationFrame(S.player.raf);
      try { S.player.el.pause(); S.player.el.removeAttribute('src'); S.player.el.load(); }
      catch (e) { /* the element is going away regardless */ }
      S.player = null;
    }
    if (b) { b.textContent = '🔊 Listen'; b.classList.remove('on'); }
    if (msg !== undefined) $('#sv-audio-msg').textContent = msg;
    render();
  }

  function listen() {
    if (S.player) { stopListen(''); return; }
    if (!S.audio || !S.audio.clips || !S.audio.clips.length) {
      $('#sv-audio-msg').textContent = 'no contact-mic audio for this session';
      return;
    }
    if (S.play) togglePlay();     // one owner of the cursor at a time
    const cap = (CFG.audioMaxClipS || 60) * 1000;
    const from = clamp(S.cursor == null ? S.t0 : S.cursor, S.t0, S.t1);
    const want = S.t1 - from;
    const to = Math.min(S.t1, from + cap);
    const el = new Audio('/api/viewer/audio.wav?' + qs({
      session: S.session, t0: Math.round(from), t1: Math.round(to) }));
    S.player = { el: el, t0: from, t1: to, raf: 0, last: -1e9 };
    const b = $('#sv-listen');
    b.textContent = '⏹ Stop'; b.classList.add('on');
    $('#sv-audio-msg').textContent = 'playing ' + fmtSpan(to - from) + ' from '
      + fmtElapsed(from - S.tRef, true)
      + (want > cap ? '  · capped at ' + (cap / 1000) + ' s' : '');
    el.addEventListener('ended', () => stopListen(''));
    el.addEventListener('error', () => stopListen('audio failed to load'));
    el.play().catch(e => stopListen('playback blocked: ' + e.message));

    const tick = () => {
      if (!S.player) return;
      const t = S.player.t0 + S.player.el.currentTime * 1000;
      // Redraw only once the playhead has actually moved a pixel: at 60 Hz on a
      // whole-session view every frame would repaint every panel for a cursor
      // that has not visibly moved.
      const perPx = (S.t1 - S.t0) / Math.max(1, plotPx('trace'));
      if (Math.abs(t - S.player.last) >= perPx) {
        S.player.last = t; S.cursor = t; render();
      }
      S.player.raf = requestAnimationFrame(tick);
    };
    S.player.raf = requestAnimationFrame(tick);
  }

  /* What audio this session has, and how well it is placed. Printed rather than
     assumed: "no audio here" and "audio that is 150 ms out" are both things the
     panel above cannot show on its own. */
  function fillAudioInfo() {
    const host = $('#sv-audio-info');
    if (!host) return;
    const d = S.audio;
    if (!d) { host.innerHTML = ''; return; }
    const rows = (d.clips || []).map(c =>
      '<tr><td class="f">' + esc(c.food) + '</td>'
      + '<td>' + fmtElapsed(c.t0 - S.tRef) + ' → ' + fmtElapsed(c.t1 - S.tRef) + '</td>'
      + '<td>' + c.duration_s.toFixed(1) + ' s</td>'
      + '<td>offset ' + (c.offset_s >= 0 ? '+' : '') + c.offset_s.toFixed(3) + ' s</td>'
      + '<td class="' + (String(c.offset_source).indexOf('tap') === 0 ? '' : 'eye') + '">'
      + esc(c.offset_source) + '</td></tr>').join('');
    host.innerHTML =
      (rows ? '<table>' + rows + '</table>' : '')
      + (d.notes || []).map(n => '<div class="warn">' + esc(n) + '</div>').join('');
  }

  // ── boot ────────────────────────────────────────────────────────────────
  let ALL = [];
  function fillParticipants() {
    const parts = [];
    for (const s of ALL) if (parts.indexOf(s.participant) < 0) parts.push(s.participant);
    parts.sort((a, b) => Number(a.slice(1)) - Number(b.slice(1)));
    $('#sv-part').innerHTML = parts.map(p => '<option>' + p + '</option>').join('');
  }
  function fillDevices() {
    const p = $('#sv-part').value;
    const ds = ALL.filter(s => s.participant === p);
    $('#sv-dev').innerHTML = ds.map(s =>
      '<option value="' + s.id + '">' + s.device + '</option>').join('');
  }

  /* The ribbon and the rail are colour and marks; without this the exported
     figure and the page both need a caption written somewhere else. */
  function fillLegend() {
    const foods = [];
    for (const sp of S.meta.spans) if (foods.indexOf(sp.food) < 0) foods.push(sp.food);
    $('#sv-legend').innerHTML =
      foods.map(f => '<span><i style="background:' + (FOOD[f] || '#d8d6cf') + '"></i>'
                   + esc(f) + '</span>').join('')
      + '<span><i style="background:#1b1b1b"></i>chew (rail below each panel'
      + (S.O.chewLines ? ', and a line through the plot' : '') + ')</span>'
      + '<span><i style="background:' + CURSOR + '"></i>cursor</span>'
      + '<span><i style="background:' + NODATA + ';border:1px solid #b9b6ab"></i>gap — no data'
      + ' (on the mic panel: no recording, not silence)</span>'
      + '<span><i style="background:#ffffff;border:1px solid ' + AXIS + '"></i>spectral centroid</span>'
      + '<span><i style="background:#ff3b30"></i>peak-frequency track</span>';
  }

  async function loadSession(preset) {
    const id = $('#sv-dev').value;
    if (!id) return;
    stopListen('');
    S.session = id; S.specs = {}; S.series = null; S.meta = null; S.audio = null;
    $('#sv-panels').dataset.sig = '';
    S.busy++; setStatus();
    try {
      S.meta = await AN.getJSON('/api/viewer/session?session=' + encodeURIComponent(id));
    } catch (e) {
      $('#sv-err').textContent = 'could not load ' + id + ': ' + e.message;
      S.busy--; setStatus(); return;
    }
    S.busy--; setStatus();
    S.tRef = S.meta.t_start;
    $('#sv-jump').innerHTML = '<option value="">— jump to food block —</option>'
      + S.meta.spans.filter(s => s.food !== 'idle').map(s =>
        '<option value="' + s.t0 + ':' + s.t1 + '">' + s.food + ' · '
        + fmtElapsed(s.t0 - S.tRef) + ' (' + Math.round((s.t1 - s.t0) / 60000) + ' min)'
        + '</option>').join('');
    // Separate call, not part of the session summary: it reads six stage-2
    // records and six wav headers, and a session with no audio must still open.
    try {
      S.audio = await AN.getJSON('/api/viewer/audio?session=' + encodeURIComponent(id));
    } catch (e) {
      S.audio = null;
    }
    fillAudioInfo();
    $('#sv-listen').disabled = !(S.audio && S.audio.clips && S.audio.clips.length);
    $('#sv-audio-msg').textContent = S.audio && S.audio.clips.length
      ? S.audio.clips.length + ' mic clip' + (S.audio.clips.length === 1 ? '' : 's')
        + ' · ' + fmtElapsed(S.audio.coverage_ms) + ' of audio'
      : 'no contact-mic audio';
    const meta = S.meta.n_samples.toLocaleString() + ' samples · '
      + fmtElapsed(S.meta.duration_ms) + ' · ' + S.meta.n_chews.toLocaleString() + ' chews · '
      + S.meta.gaps.length + ' gap' + (S.meta.gaps.length === 1 ? '' : 's');
    $('#sv-meta').textContent = meta;
    $('#sv-meta').title = 'chew ticks: ' + (S.meta.chew_source || 'unknown source');
    $('#sv-meta').style.color = S.meta.n_chews ? '' : '#8a5a00';

    if (preset && preset.a && preset.b) {
      setView(Number(preset.a), Number(preset.b), false);
    } else {
      // Open on the first food block rather than on the whole session: a
      // 50-minute overview says nothing about a 1 Hz rhythm.
      const first = S.meta.spans.find(s => s.food !== 'idle');
      const a = first ? first.t0 : S.meta.t_start;
      S.cursor = a;
      setView(a, Math.min(a + 60000, S.meta.t_end), false);
    }
    writeHash();
    await fetchData();
  }

  async function init() {
    let d;
    try {
      d = await AN.getJSON('/api/viewer/sessions');
    } catch (e) {
      $('#sv-err').textContent = 'no sessions found: ' + e.message; return;
    }
    ALL = d.sessions;
    CFG.groups = d.channels;
    if (!ALL.length) { $('#sv-err').textContent = 'no stage-1 sessions on disk'; return; }
    S.chans = [];
    for (const g of d.channels) for (const c of g.channels) {
      S.chans.push({ key: c.key, label: c.label, unit: c.unit,
                     one: d.defaults.indexOf(c.key) >= 0, two: false });
    }
    buildChannelPicker();

    const h = readHash();
    if (h.c) {
      S.chans.forEach(c => { c.one = false; c.two = false; });
      for (const tok of h.c.split('.')) {
        const key = tok.replace(/[12]+$/, '');
        const c = S.chans.find(x => x.key === key);
        // OR rather than assign: a hand-written hash may spell the same channel
        // twice ("acc_x1.acc_x2") where the encoder would write "acc_x12".
        if (c) {
          c.one = c.one || /1/.test(tok.slice(key.length));
          c.two = c.two || /2/.test(tok.slice(key.length));
        }
      }
    }
    for (const [k, sk, cast] of [['sc', 'scale'], ['f0', 'fmin', Number], ['f1', 'fmax', Number],
                                 ['bd', 'bands', Number], ['np', 'nperseg', Number],
                                 ['zp', 'nfft_mult', Number], ['w', 'window'], ['dt', 'detrend']]) {
      if (h[k] != null) S.spec[sk] = cast ? cast(h[k]) : h[k];
    }
    if (h.ov != null) S.spec.overlap = h.ov === '' ? null : Number(h.ov);
    for (const [k, sk, cast] of [['asc', 'scale'], ['af0', 'fmin', Number],
                                 ['af1', 'fmax', Number], ['anp', 'nperseg', Number]]) {
      if (h[k] != null) S.aspec[sk] = cast ? cast(h[k]) : h[k];
    }
    for (const [k, sk, cast] of [['cm', 'cmap'], ['g', 'gain', Number],
                                 ['r', 'range', Number], ['gm', 'gamma', Number]]) {
      if (h[k] != null) S.O[sk] = cast ? cast(h[k]) : h[k];
    }
    if (h.ht && PANEL_H[h.ht]) S.height = h.ht;
    if (h.q) S.quality = clamp(Number(h.q) || 1, 1, 2);

    // Reflect the restored state into the controls before anything is wired.
    $('#sv-scale').value = S.spec.scale; $('#sv-fmin').value = S.spec.fmin;
    $('#sv-fmax').value = S.spec.fmax; $('#sv-bands').value = S.spec.bands;
    $('#sv-nperseg').value = S.spec.nperseg; $('#sv-nfft').value = S.spec.nfft_mult;
    $('#sv-window').value = S.spec.window; $('#sv-detrend').value = S.spec.detrend;
    $('#sv-overlap').value = S.spec.overlap == null ? '' : S.spec.overlap;
    $('#sv-ascale').value = S.aspec.scale; $('#sv-afmin').value = S.aspec.fmin;
    $('#sv-afmax').value = S.aspec.fmax; $('#sv-anperseg').value = S.aspec.nperseg;
    $('#sv-cmap').value = S.O.cmap; $('#sv-gain').value = S.O.gain;
    $('#sv-range').value = S.O.range; $('#sv-gamma').value = S.O.gamma;
    $('#sv-height').value = S.height;
    $('#sv-quality').value = String(S.quality);
    $('#sv-smooth').classList.toggle('on', S.O.smooth);

    syncChannelButtons();
    fillParticipants();
    const want = ALL.find(s => s.id === h.s);
    if (want) { $('#sv-part').value = want.participant; }
    fillDevices();
    if (want) $('#sv-dev').value = want.id;

    wireControls();
    wireOverview();
    await loadSession(h.s && want ? h : null);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
