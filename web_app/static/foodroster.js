/* Food roster: one food at a time, every participant x both ears, one pipeline.
 *
 * The comparison this page exists for is DOWN a column, not across a row: the
 * models are scored leave-one-participant-out, so "does this food look the same
 * in everyone" is the question, and a food that is distinctive in one person is
 * not evidence. Everything here follows from that:
 *
 *   - all 20 cells are painted against ONE display range unless you ask
 *     otherwise, because per-image auto-scaling lets every cell flatter itself;
 *   - the op pipeline is applied to every cell, and it persists when you step to
 *     another food, so the same manipulation is applied to every class;
 *   - two stages run BEFORE the spectrogram (bandpass, subject z-score) and
 *     therefore server-side -- see imagelab_data.bandpass_block for why a 1 Hz
 *     filter cannot run on a 1.2 s clip.
 *
 * The image math is imagelab_ops.js (window.ImageLabOps), shared with
 * /image-lab; only the layout and the food stepping are new here.
 */
(function () {
  'use strict';
  const OPS = window.ImageLabOps;
  const $ = s => document.querySelector(s);
  const el = (tag, cls, html) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  };
  const ORDER_KEY = 'foodroster.order';

  // The 8 validated categorical hues, in their fixed order. There are TEN
  // participants, and 8 hues cannot separate 10 categories in a tile grid: run
  // against all pairs (which is what a grid is -- any tile can end up beside any
  // other) the set fails, worst normal-vision dE 7.1 for red vs orange and 3.2
  // protan for green vs orange. So slots 9 and 10 reuse hues 1 and 2 with a
  // DASHED border (composite encoding), every tile carries its participant id as
  // text, and the colour is a grouping aid rather than the identity channel.
  // Tiles are ordered so a participant's two ears are adjacent, which is the
  // pairing the colour actually has to carry.
  const PART_HUES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100',
                     '#e87ba4', '#008300', '#4a3aa7', '#e34948'];
  function partStyle(i) {
    return { color: PART_HUES[i % PART_HUES.length], dashed: i >= PART_HUES.length };
  }

  const S = {
    catalog: null,
    food: null,
    order: null,
    channel: 'ppg_green',
    chews: 8,
    size: 110,
    reducer: 'mean',
    pipeline: [],
    seq: 1,
    colormap: 'viridis',
    invert: false,
    hue: 0, sat: 1, val: 1,
    selfOp: 'none',
    selfRef: 'composite4',
    selfParams: {},
    scaleMode: 'group',
    plo: 2, phi: 98,
    manualMin: 0, manualMax: 1,
    cache: new Map(),      // food -> { sig, frames, unit, warnings }
    imgCache: new Map(),   // pipeline-sig + frame id -> processed image
    sig: '0',
    loading: false,
  };

  // ---------------------------------------------------------------- request
  function settings() {
    return {
      skip_chews: +$('#in-skip').value,
      clip_ms: +$('#in-clip').value,
      nperseg: +$('#in-nperseg').value,
      overlap: +$('#in-overlap').value,
      nfft: +$('#in-nfft').value,
      fmax: +$('#in-fmax').value,
      height: +$('#in-grid').value,
      width: +$('#in-grid').value,
      scale: $('#in-scale').value,
      bandpass: $('#bp-on').checked,
      bp_lo: +$('#bp-lo').value,
      bp_hi: +$('#bp-hi').value,
      bp_order: +$('#bp-order').value,
      bp_channels: $('#bp-channels').value,
      subject_norm: $('#sn-mode').value,
    };
  }

  function participants() {
    return ((S.catalog && S.catalog.participants) || []).map(p => (p && p.id) || p);
  }

  function decodeFrame(f, w, h) {
    const bin = atob(f.data);
    const u16 = new Uint16Array(w * h);
    for (let i = 0, j = 0; i < bin.length; i += 2, j++) {
      u16[j] = bin.charCodeAt(i) | (bin.charCodeAt(i + 1) << 8);
    }
    const img = OPS.mk(w, h);
    const span = (f.vmax - f.vmin) || 1;
    for (let i = 0; i < img.data.length; i++) img.data[i] = f.vmin + (u16[i] / 65535) * span;
    return img;
  }

  async function loadFood(food, force) {
    food = food || S.food || order()[0];
    S.food = food;
    S.channel = $('#r-channel').value || S.channel;
    S.chews = Math.max(1, Math.min(45, +$('#r-chews').value || 8));
    S.size = Math.max(40, Math.min(260, +$('#r-size').value || 110));
    $('#r-chews').value = S.chews;
    const st = settings();
    const sig = JSON.stringify([S.channel, S.chews, st]);
    const hit = S.cache.get(food);
    if (hit && hit.sig === sig && !force) { render(); return true; }

    const body = Object.assign({}, st, {
      participants: participants(), sides: ['L', 'R'], foods: [food],
      features: [S.channel], n_chews: S.chews,
    });
    S.loading = true;
    $('#r-status').textContent = 'loading ' + food + '…';
    ['#r-load', '#r-loadall'].forEach(b => { $(b).disabled = true; });
    let out;
    try {
      const r = await fetch('/api/image-lab/frames', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      out = await r.json();
    } catch (e) {
      $('#r-status').innerHTML = '<b>request failed:</b> ' + e;
      S.loading = false;
      ['#r-load', '#r-loadall'].forEach(b => { $(b).disabled = false; });
      return false;
    }
    S.loading = false;
    ['#r-load', '#r-loadall'].forEach(b => { $(b).disabled = false; });
    if (out.error) {
      $('#r-status').innerHTML = '<b>' + out.error + '</b>';
      return false;
    }
    S.cache.set(food, {
      sig: sig, unit: out.unit, warnings: out.warnings || [],
      frames: out.frames.map(f => ({
        participant: f.participant, side: f.side, chew: f.chew_index,
        img: decodeFrame(f, out.grid.w, out.grid.h),
      })),
    });
    render();
    renderOrder();
    return true;
  }

  async function loadAllFoods() {
    // Prefetch every food so the pipeline is demonstrably applied across all
    // classes and stepping is instant. Sequential on purpose: six parallel
    // 160-frame requests would fight for the same block cache server-side.
    for (const f of order()) {
      const ok = await loadFood(f, false);
      renderOrder();
      if (!ok) return;
    }
    $('#r-status').textContent = `all ${order().length} foods loaded`;
  }

  // ------------------------------------------------------------- pipeline
  function sigOf() {
    return JSON.stringify(S.pipeline.map(s => [s.op, s.off ? 1 : 0, s.params]));
  }
  function invalidate() { S.sig = sigOf(); S.imgCache.clear(); }
  function processed(img, id) {
    const key = S.sig + '#' + id;
    if (S.imgCache.has(key)) return S.imgCache.get(key);
    const out = OPS.applyPipeline(img, S.pipeline);
    if (S.imgCache.size > 4000) S.imgCache.clear();
    S.imgCache.set(key, out);
    return out;
  }
  function opDef(id) { return OPS.UNARY.find(o => o.id === id); }
  function defaults(op) {
    const d = {};
    (opDef(op).params || []).forEach(p => { d[p.k] = p.def; });
    return d;
  }

  function fillOpPicker() {
    const sel = $('#sel-addop');
    sel.innerHTML = '';
    const ph = el('option', null, 'add an operation…');
    ph.value = '';
    sel.appendChild(ph);
    const cats = [];
    OPS.UNARY.forEach(o => { if (!cats.includes(o.cat)) cats.push(o.cat); });
    cats.forEach(c => {
      const g = el('optgroup');
      g.label = c;
      OPS.UNARY.filter(o => o.cat === c).forEach(o => {
        const opt = el('option', null, o.name);
        opt.value = o.id;
        g.appendChild(opt);
      });
      sel.appendChild(g);
    });
  }

  function paramControls(step, host) {
    (opDef(step.op).params || []).forEach(p => {
      const row = el('div', 'prow');
      row.appendChild(el('span', 'plab', p.label));
      if (p.type === 'select') {
        const s = el('select');
        p.options.forEach(o => {
          const opt = el('option', null, o);
          opt.value = o;
          s.appendChild(opt);
        });
        s.value = step.params[p.k];
        s.addEventListener('change', () => {
          step.params[p.k] = s.value;
          invalidate(); render();
        });
        row.appendChild(s);
      } else {
        const r = el('input');
        r.type = 'range'; r.min = p.min; r.max = p.max; r.step = p.step;
        r.value = step.params[p.k];
        const out = el('span', 'pnum', String(step.params[p.k]));
        r.addEventListener('input', () => {
          step.params[p.k] = +r.value;
          out.textContent = r.value;
          invalidate(); render();
        });
        row.appendChild(r);
        row.appendChild(out);
      }
      host.appendChild(row);
    });
  }

  function renderPipeline() {
    const host = $('#pipeline');
    host.innerHTML = '';
    S.pipeline.forEach((step, i) => {
      const def = opDef(step.op);
      const box = el('div', 'step' + (step.off ? ' off' : ''));
      const head = el('div', 'shead');
      head.appendChild(el('span', 'sn', String(i + 1)));
      head.appendChild(el('b', null, def.name));
      head.appendChild(el('span', 'scat', def.cat));
      const tools = el('div', 'stools');
      const mk = (label, title, fn) => {
        const b = el('button', 'mini', label);
        b.title = title;
        b.addEventListener('click', fn);
        return b;
      };
      tools.appendChild(mk('↑', 'move earlier', () => {
        if (i > 0) { [S.pipeline[i - 1], S.pipeline[i]] = [S.pipeline[i], S.pipeline[i - 1]]; }
        invalidate(); render();
      }));
      tools.appendChild(mk('↓', 'move later', () => {
        if (i < S.pipeline.length - 1) {
          [S.pipeline[i + 1], S.pipeline[i]] = [S.pipeline[i], S.pipeline[i + 1]];
        }
        invalidate(); render();
      }));
      tools.appendChild(mk(step.off ? 'on' : 'off', 'bypass this step', () => {
        step.off = !step.off; invalidate(); render();
      }));
      tools.appendChild(mk('×', 'remove', () => {
        S.pipeline.splice(i, 1); invalidate(); render();
      }));
      head.appendChild(tools);
      box.appendChild(head);
      box.appendChild(el('div', 'sdoc', def.doc || ''));
      const ps = el('div', 'params');
      paramControls(step, ps);
      box.appendChild(ps);
      host.appendChild(box);
    });
    const n = S.pipeline.filter(s => !s.off).length;
    $('#pipe-note').textContent = n
      ? `${n} operation${n === 1 ? '' : 's'} applied to every cell, of every food.`
      : 'No operations — cells show the raw spectrogram.';
  }

  // ------------------------------------------- combine a cell with itself
  // The reference is built from the cell's OWN chews only. That is the property
  // that made this stage usable as a dataset in build_dataset.py: an earlier
  // version there pooled per-food templates across participants, which selected
  // the transform by the label and was not a dataset at all.
  function buildRef(imgs) {
    if (S.selfRef === 'composite4') {
      // Exactly build_dataset.py's composite: min-max each of the four
      // statistics, sum them, min-max the sum. Summing un-normalised statistics
      // would let `range` (tens of dB) drown `std` (a few dB).
      let acc = null;
      ['max', 'min', 'std', 'range'].forEach(h => {
        const z = OPS.norm01(OPS.reduce(imgs, h));
        if (!acc) acc = z;
        else for (let i = 0; i < acc.data.length; i++) acc.data[i] += z.data[i];
      });
      return OPS.norm01(acc);
    }
    return OPS.reduce(imgs, S.selfRef);
  }
  function binDef(id) { return OPS.BINARY.find(o => o.id === id); }
  function selfCombine(im, imgs) {
    if (S.selfOp === 'none') return im;
    const def = binDef(S.selfOp);
    if (!def) return im;
    return def.fn(im, buildRef(imgs), S.selfParams);
  }

  function renderSelfParams() {
    const host = $('#sc-params');
    host.innerHTML = '';
    const def = binDef(S.selfOp);
    if (!def) return;
    (def.params || []).forEach(p => {
      if (!(p.k in S.selfParams)) S.selfParams[p.k] = p.def;
      const row = el('div', 'prow');
      row.appendChild(el('span', 'plab', p.label));
      if (p.type === 'select') {
        const sel = el('select');
        p.options.forEach(o => {
          const opt = el('option', null, o);
          opt.value = o;
          sel.appendChild(opt);
        });
        sel.value = S.selfParams[p.k];
        sel.addEventListener('change', () => { S.selfParams[p.k] = sel.value; render(); });
        row.appendChild(sel);
      } else {
        const r = el('input');
        r.type = 'range'; r.min = p.min; r.max = p.max; r.step = p.step;
        r.value = S.selfParams[p.k];
        const out = el('span', 'pnum', String(S.selfParams[p.k]));
        r.addEventListener('input', () => {
          S.selfParams[p.k] = +r.value; out.textContent = r.value; render();
        });
        row.appendChild(r); row.appendChild(out);
      }
      host.appendChild(row);
    });
  }

  // ----------------------------------------------------------- display range
  function pctRange(imgs, lo, hi) {
    // Pooled percentiles over every cell, subsampled: the exact quantile of
    // ~80k values per cell is not worth the sort when 1-in-7 sampling moves the
    // answer by less than the colour resolution.
    const vals = [];
    imgs.forEach(im => {
      for (let i = 0; i < im.data.length; i += 7) {
        const v = im.data[i];
        if (Number.isFinite(v)) vals.push(v);
      }
    });
    if (!vals.length) return [0, 1];
    vals.sort((a, b) => a - b);
    const at = q => vals[Math.max(0, Math.min(vals.length - 1,
      Math.round((q / 100) * (vals.length - 1))))];
    const a = at(lo), b = at(hi);
    return b > a ? [a, b] : [a, a + 1e-6];
  }

  function renderOpts(vmin, vmax) {
    return {
      colormap: S.colormap, vmin: vmin, vmax: vmax, invert: S.invert,
      space: 'rgb', channel: 'all', hue: S.hue, sat: S.sat, val: S.val,
    };
  }
  function paint(canvas, img, vmin, vmax, zoom) {
    const data = OPS.render(img, renderOpts(vmin, vmax));
    const off = document.createElement('canvas');
    off.width = img.w; off.height = img.h;
    off.getContext('2d').putImageData(data, 0, 0);
    canvas.width = Math.round(img.w * zoom);
    canvas.height = Math.round(img.h * zoom);
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }
  function drawColorbar(lo, hi) {
    const cv = $('#colorbar');
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(cv.width, cv.height);
    for (let x = 0; x < cv.width; x++) {
      const t = x / (cv.width - 1);
      const [r, g, b] = OPS.colormapRGB(S.colormap, S.invert ? 1 - t : t);
      for (let y = 0; y < cv.height; y++) {
        const o = (y * cv.width + x) * 4;
        img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    $('#cb-lo').textContent = lo.toFixed(1);
    $('#cb-hi').textContent = hi.toFixed(1);
  }

  // ------------------------------------------------------------------ grid
  function render() {
    const host = $('#roster');
    $('#r-food').textContent = S.food || '—';
    host.innerHTML = '';
    renderPipeline();
    const entry = S.food ? S.cache.get(S.food) : null;
    if (!entry) {
      $('#roster-note').textContent = S.loading ? '' : 'Nothing loaded — press Load / refresh.';
      return;
    }
    const cells = new Map();
    entry.frames.forEach((f, i) => {
      const k = f.participant + '|' + f.side;
      if (!cells.has(k)) cells.set(k, []);
      cells.get(k).push(i);
    });
    // Order of stages per cell: the op pipeline runs on EVERY chew, then the
    // chews are combined with the reducer, then the cell is combined with a
    // reference built from those same processed chews. Doing the self-combine
    // before the reducer would compare a chew against a reference that includes
    // it, once per chew, which is a different (and much weaker) statement.
    const imgs = new Map();
    for (const [k, idx] of cells) {
      const chewImgs = idx.map(i => processed(entry.frames[i].img, S.food + '#' + i));
      imgs.set(k, selfCombine(OPS.reduce(chewImgs, S.reducer), chewImgs));
    }
    let lo = Infinity, hi = -Infinity;
    for (const im of imgs.values()) {
      const r = OPS.range(im);
      lo = Math.min(lo, r[0]); hi = Math.max(hi, r[1]);
    }
    let shared = [lo, hi];
    if (S.scaleMode === 'pct') shared = pctRange([...imgs.values()], S.plo, S.phi);
    else if (S.scaleMode === 'manual') shared = [S.manualMin, S.manualMax];

    let missing = 0;
    const earring = {};
    ((S.catalog && S.catalog.participants) || []).forEach(p => {
      if (p && p.id) earring[p.id] = p.earring;
    });
    participants().forEach((p, pi) => {
      const st = partStyle(pi);
      ['L', 'R'].forEach(side => {
        const cell = el('div', 'rcell' + (st.dashed ? ' dash' : ''));
        cell.style.setProperty('--pc', st.color);
        const k = p + '|' + side;
        const im = imgs.get(k);
        if (!im) {
          missing++;
          cell.appendChild(el('div', 'miss', 'no block'));
        } else {
          const cv = el('canvas');
          const rr = S.scaleMode === 'image' ? OPS.range(im) : shared;
          paint(cv, im, rr[0], rr[1], Math.max(1, S.size / im.w));
          cell.appendChild(cv);
          attachTip(cell, p, side, earring[p] || '?', im, cells.get(k).length, rr);
        }
        // Identity in TEXT on every tile: with 10 participants the border colour
        // is not sufficient on its own, and three of the eight hues are also
        // below 3:1 against the surface, which obliges a visible label anyway.
        cell.appendChild(el('b', null, p + ' <span style="font-weight:400">'
                            + (side === 'L' ? 'left' : 'right') + '</span>'));
        if (im) cell.appendChild(el('em', null, cells.get(k).length + ' chews'));
        host.appendChild(cell);
      });
    });
    renderLegend();
    drawColorbar(shared[0], shared[1]);

    const st = settings();
    const stages = [];
    if (st.bandpass) stages.push(`bandpass ${st.bp_lo}–${st.bp_hi} Hz order ${st.bp_order} on ${st.bp_channels}`);
    if (st.subject_norm !== 'none') stages.push(`z-score per ${st.subject_norm}`);
    const nOps = S.pipeline.filter(x => !x.off).length;
    const sc = S.selfOp === 'none' ? 'no self-combine'
      : `${binDef(S.selfOp).name} against its own ${S.selfRef === 'composite4'
        ? 'composite (max+min+std+range)' : S.selfRef}`;
    $('#r-status').textContent = `${entry.frames.length} frames · ${cells.size} cells`;
    $('#roster-note').textContent =
      `${S.food} · ${S.channel} · ${cells.size} cells (${missing} missing) · chews combined with ` +
      `"${S.reducer}" · ${nOps} operation${nOps === 1 ? '' : 's'} on every cell · ` +
      (stages.length ? 'pre-STFT: ' + stages.join(', ') + ' · ' : 'no pre-STFT stage · ') + sc + ' · ' +
      (S.scaleMode === 'image' ? 'per-image scale (NOT comparable between cells)'
        : `scale ${shared[0].toFixed(1)}…${shared[1].toFixed(1)} ${entry.unit}` +
          (S.scaleMode === 'pct' ? ` (${S.plo}–${S.phi}th percentile)` : ' (shared)')) +
      (entry.warnings.length ? ' · ' + entry.warnings.join('; ') : '');
    $('#limit-note').textContent =
      `${participants().length} participants × 2 ears × ${S.chews} chews = ` +
      `${participants().length * 2 * S.chews} frames per food (server limit 900).`;
  }

  function renderLegend() {
    const host = $('#roster-legend');
    if (!host) return;
    host.innerHTML = '';
    participants().forEach((p, i) => {
      const st = partStyle(i);
      const w = el('span');
      const sw = el('i', st.dashed ? 'dash' : null);
      sw.style.color = st.color;
      w.appendChild(sw);
      w.appendChild(el('span', null, p));
      host.appendChild(w);
    });
    host.appendChild(el('span', null,
      '<span style="color:var(--text-muted)">— border groups a participant\'s two ears; '
      + 'the label on each tile is the identity. Hover a tile for its numbers.</span>'));
  }

  // ---------------------------------------------------------------- hover
  function attachTip(cell, p, side, earring, img, nChews, rr) {
    const tip = $('#tip');
    const st = OPS.stats(img);
    const rg = OPS.range(img);
    const s = settings();
    const stages = [];
    if (s.bandpass) stages.push(`bandpass ${s.bp_lo}–${s.bp_hi} Hz (${s.bp_channels})`);
    if (s.subject_norm !== 'none') stages.push(`z-score per ${s.subject_norm}`);
    const nOps = S.pipeline.filter(x => !x.off).length;
    const opNames = S.pipeline.filter(x => !x.off).map(x => opDef(x.op).name).join(' → ');
    const row = (k, v) => `<tr><td>${k}</td><td>${v}</td></tr>`;
    const html =
      `<b>${p} · ${side === 'L' ? 'left' : 'right'} ear</b><table>`
      + row('earring', earring)
      + row('food / channel', `${S.food} · ${S.channel}`)
      + row('chews combined', `${nChews} (${S.reducer})`)
      + row('cell min…max', `${rg[0].toFixed(2)} … ${rg[1].toFixed(2)}`)
      + row('mean ± sd', `${st.mean.toFixed(2)} ± ${st.std.toFixed(2)}`)
      + row('painted range', `${rr[0].toFixed(2)} … ${rr[1].toFixed(2)}`
            + (S.scaleMode === 'image' ? ' (own)' : ' (shared)'))
      + row('pre-STFT', stages.length ? stages.join(', ') : 'none')
      + row('operations', nOps ? `${nOps}: ${opNames}` : 'none')
      + row('self-combine', S.selfOp === 'none' ? 'none'
            : `${binDef(S.selfOp).name} vs own ${S.selfRef}`)
      + '</table>';
    cell.addEventListener('mousemove', ev => {
      tip.innerHTML = html;
      tip.style.display = 'block';
      // Flip the tooltip when it would run off the right or bottom edge.
      const w = tip.offsetWidth, h = tip.offsetHeight;
      const x = ev.clientX + 14, y = ev.clientY + 14;
      tip.style.left = (x + w > window.innerWidth ? ev.clientX - w - 14 : x) + 'px';
      tip.style.top = (y + h > window.innerHeight ? ev.clientY - h - 14 : y) + 'px';
    });
    cell.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
  }

  // ------------------------------------------------------------ food order
  function order() {
    const foods = (S.catalog && S.catalog.foods) || [];
    if (!S.order) {
      let saved = null;
      try { saved = JSON.parse(localStorage.getItem(ORDER_KEY) || 'null'); } catch (e) { }
      // Only reuse a saved order that still names exactly the catalog's foods --
      // otherwise an added or renamed food would silently drop out of the
      // arrows, which is worse than losing a custom order.
      const ok = Array.isArray(saved) && saved.length === foods.length
        && saved.every(f => foods.includes(f));
      S.order = ok ? saved.slice() : foods.slice();
    }
    return S.order;
  }
  function saveOrder() {
    try { localStorage.setItem(ORDER_KEY, JSON.stringify(S.order)); } catch (e) { }
  }
  function step(d) {
    const foods = order();
    if (!foods.length) return;
    const cur = foods.indexOf(S.food);
    loadFood(foods[((cur < 0 ? 0 : cur) + d + foods.length) % foods.length]);
    renderOrder();
  }

  function renderOrder() {
    const host = $('#roster-order');
    const foods = order();
    host.innerHTML = '';
    foods.forEach((f, i) => {
      const chip = el('div', 'chip' + (f === S.food ? ' on' : ''));
      chip.draggable = true;
      chip.appendChild(el('span', 'num', (i + 1) + '.'));
      const dot = el('span', 'dot' + (S.cache.has(f) ? ' ready' : ''));
      dot.title = S.cache.has(f) ? 'loaded' : 'not loaded yet';
      chip.appendChild(dot);
      const name = el('span', null, f);
      name.style.cursor = 'pointer';
      name.addEventListener('click', () => { loadFood(f); renderOrder(); });
      chip.appendChild(name);
      const mv = (label, delta) => {
        const b = el('button', null, label);
        b.title = 'move ' + (delta < 0 ? 'earlier' : 'later');
        b.addEventListener('click', ev => {
          ev.stopPropagation();
          const j = i + delta;
          if (j < 0 || j >= foods.length) return;
          [foods[i], foods[j]] = [foods[j], foods[i]];
          saveOrder(); renderOrder();
        });
        return b;
      };
      chip.appendChild(mv('◀', -1));
      chip.appendChild(mv('▶', +1));
      chip.addEventListener('dragstart', ev => {
        ev.dataTransfer.setData('text/plain', String(i));
        ev.dataTransfer.effectAllowed = 'move';
        chip.classList.add('drag');
      });
      chip.addEventListener('dragend', () => chip.classList.remove('drag'));
      chip.addEventListener('dragover', ev => { ev.preventDefault(); chip.classList.add('over'); });
      chip.addEventListener('dragleave', () => chip.classList.remove('over'));
      chip.addEventListener('drop', ev => {
        ev.preventDefault();
        chip.classList.remove('over');
        const from = parseInt(ev.dataTransfer.getData('text/plain'), 10);
        if (Number.isNaN(from) || from === i) return;
        const moved = foods.splice(from, 1)[0];
        foods.splice(i, 0, moved);
        saveOrder(); renderOrder();
      });
      host.appendChild(chip);
    });
  }

  // ---------------------------------------------------------------- startup
  function fillSelects(cat) {
    const rc = $('#r-channel');
    rc.innerHTML = '';
    cat.features.forEach(f => {
      const o = el('option', null, f);
      o.value = f;
      rc.appendChild(o);
    });
    rc.value = cat.features.includes('ppg_green') ? 'ppg_green' : cat.features[0];
    S.channel = rc.value;

    const rd = $('#sel-reducer');
    rd.innerHTML = '';
    OPS.REDUCERS.forEach(r => {
      const o = el('option', null, r.name);
      o.value = r.id; o.title = r.doc || '';
      rd.appendChild(o);
    });
    rd.value = S.reducer;

    const cm = $('#sel-colormap');
    cm.innerHTML = '';
    Object.keys(OPS.COLORMAPS).forEach(k => {
      const o = el('option', null, k);
      o.value = k;
      cm.appendChild(o);
    });
    cm.value = S.colormap;

    const so = $('#sc-op');
    so.innerHTML = '';
    const none = el('option', null, 'none (show the cell as is)');
    none.value = 'none';
    so.appendChild(none);
    OPS.BINARY.forEach(o => {
      const opt = el('option', null, o.name);
      opt.value = o.id; opt.title = o.doc || '';
      so.appendChild(opt);
    });
    so.value = S.selfOp;
    const sr = $('#sc-ref');
    sr.innerHTML = '';
    const c4 = el('option', null, 'composite: max+min+std+range (build_dataset)');
    c4.value = 'composite4';
    sr.appendChild(c4);
    OPS.REDUCERS.forEach(r => {
      const o = el('option', null, 'its chews: ' + r.name);
      o.value = r.id; o.title = r.doc || '';
      sr.appendChild(o);
    });
    sr.value = S.selfRef;
    fillOpPicker();
  }

  function wire() {
    $('#r-load').addEventListener('click', () => loadFood(S.food, true));
    $('#r-loadall').addEventListener('click', loadAllFoods);
    $('#r-prev').addEventListener('click', () => step(-1));
    $('#r-next').addEventListener('click', () => step(+1));
    document.addEventListener('keydown', ev => {
      if (ev.target && /^(INPUT|SELECT|TEXTAREA)$/.test(ev.target.tagName)) return;
      if (ev.key === 'ArrowLeft') { ev.preventDefault(); step(-1); }
      else if (ev.key === 'ArrowRight') { ev.preventDefault(); step(+1); }
    });

    // Anything that changes the SIGNAL invalidates every cached food: the images
    // themselves are different, not just their colours.
    ['#r-channel', '#in-skip', '#in-clip', '#in-nperseg', '#in-overlap', '#in-nfft',
      '#in-fmax', '#in-grid', '#in-scale', '#bp-on', '#bp-lo', '#bp-hi', '#bp-order',
      '#bp-channels', '#sn-mode', '#r-chews'].forEach(sel => {
        $(sel).addEventListener('change', () => {
          S.cache.clear();
          renderOrder();
          loadFood(S.food, true);
        });
      });
    $('#r-size').addEventListener('change', () => {
      S.size = Math.max(40, Math.min(260, +$('#r-size').value || 110));
      render();
    });
    $('#sel-reducer').addEventListener('change', e => { S.reducer = e.target.value; render(); });
    $('#sel-colormap').addEventListener('change', e => { S.colormap = e.target.value; render(); });
    $('#chk-invert').addEventListener('change', e => { S.invert = e.target.checked; render(); });
    ['hue', 'sat', 'val'].forEach(k => {
      $('#in-' + k).addEventListener('input', e => {
        S[k] = +e.target.value;
        $('#' + k + '-out').textContent = k === 'hue' ? S[k] + '°' : S[k].toFixed(2) + '×';
        render();
      });
    });
    $('#sel-scalemode').addEventListener('change', e => {
      S.scaleMode = e.target.value;
      $('#pctwrap').style.display = S.scaleMode === 'pct' ? '' : 'none';
      $('#manualwrap').style.display = S.scaleMode === 'manual' ? '' : 'none';
      render();
    });
    ['#in-plo', '#in-phi'].forEach(sel => $(sel).addEventListener('change', () => {
      S.plo = Math.max(0, Math.min(49, +$('#in-plo').value));
      S.phi = Math.max(51, Math.min(100, +$('#in-phi').value));
      render();
    }));
    ['#in-vmin', '#in-vmax'].forEach(sel => $(sel).addEventListener('change', () => {
      S.manualMin = +$('#in-vmin').value;
      S.manualMax = +$('#in-vmax').value;
      render();
    }));
    $('#sc-op').addEventListener('change', e => {
      S.selfOp = e.target.value;
      S.selfParams = {};
      renderSelfParams();
      render();
    });
    $('#sc-ref').addEventListener('change', e => { S.selfRef = e.target.value; render(); });
    $('#sel-addop').addEventListener('change', e => {
      const id = e.target.value;
      if (!id) return;
      S.pipeline.push({ op: id, params: defaults(id), off: false, uid: S.seq++ });
      e.target.value = '';
      invalidate(); render();
    });
    $('#btn-clearpipe').addEventListener('click', () => {
      S.pipeline = []; invalidate(); render();
    });
  }

  async function boot() {
    wire();
    let cat;
    try {
      cat = await (await fetch('/api/image-lab/catalog')).json();
    } catch (e) {
      $('#status').innerHTML = '<b>catalog failed:</b> ' + e;
      return;
    }
    if (cat.error) { $('#status').innerHTML = '<b>' + cat.error + '</b>'; return; }
    S.catalog = cat;
    fillSelects(cat);
    S.food = order()[0] || null;
    invalidate();
    renderSelfParams();
    renderOrder();
    render();
    $('#status').textContent =
      `${cat.n_blocks} blocks · ${cat.participants.length} participants × 2 ears × ` +
      `${cat.foods.length} foods · ${cat.features.length} channels. ` +
      `Showing ${S.food || '—'} — press Load / refresh, or Load all foods.`;
    loadFood(S.food, true);
  }

  boot();
})();
