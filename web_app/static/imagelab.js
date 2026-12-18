/* /image-lab -- selection, playback, pipeline and bench wiring.
 *
 * All the maths lives in imagelab_ops.js; this file is state and DOM. The
 * division matters: the ops file is a pure library that can be tested on any
 * image, and this file never touches a pixel except to hand it to the library.
 *
 * State, in one place (see `S` below):
 *   frames[]   one per (participant, ear, food, feature, chew) the server sent
 *   groups     frames bucketed by whatever "group by" is set to
 *   pipeline[] the ordered unary ops applied to every frame before display
 *   bench[]    images the user built with a binary op, reusable as operands
 *
 * The pipeline is applied lazily and cached per (frame, pipeline signature),
 * because playback re-renders the same frames many times and a bilateral
 * filter on a 64x64 grid is not free.
 */
(function () {
  'use strict';

  const OPS = window.ImageLabOps;
  const $ = sel => document.querySelector(sel);
  const el = (tag, cls, html) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  };

  const S = {
    catalog: null,
    meta: null,          // server response metadata (freqs, times, settings)
    frames: [],          // { ...meta, img }
    groupBy: 'none',
    activeGroup: null,
    reducer: 'mean',
    stageMode: 'video',  // video | reduced | tile
    pipeline: [],
    bench: [],
    benchSeq: 1,
    playing: false,
    frameIdx: 0,
    fps: 6,
    zoom: 5,
    smooth: false,
    colormap: 'viridis',
    space: 'rgb',
    channel: 'all',
    hue: 0, sat: 1, val: 1,
    invert: false,
    scaleMode: 'group',  // image | group | manual
    manualMin: 0, manualMax: 1,
    cache: new Map(),
    sig: '0',
  };

  // -----------------------------------------------------------------------
  // Decoding: base64 uint16 back to the dB (or linear/power) values the
  // server computed, using each frame's own quantisation range.
  // -----------------------------------------------------------------------

  function decodeFrame(f, w, h) {
    const bin = atob(f.data);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const u16 = new Uint16Array(bytes.buffer);
    const img = OPS.mk(w, h);
    const span = (f.vmax - f.vmin) || 1;
    for (let i = 0; i < img.data.length; i++) img.data[i] = f.vmin + (u16[i] / 65535) * span;
    return img;
  }

  // -----------------------------------------------------------------------
  // Selection panel
  // -----------------------------------------------------------------------

  function checkList(host, items, opts) {
    host.innerHTML = '';
    items.forEach(it => {
      const id = `${opts.name}-${it.value}`;
      const lab = el('label', 'chk' + (it.warn ? ' warn' : ''));
      lab.innerHTML = `<input type="checkbox" value="${it.value}" id="${id}"` +
                      `${it.checked ? ' checked' : ''}> <span>${it.label}</span>`;
      lab.title = it.title || '';
      host.appendChild(lab);
    });
  }
  function checked(host) {
    return Array.from(host.querySelectorAll('input:checked')).map(i => i.value);
  }
  function setAll(host, on) {
    host.querySelectorAll('input').forEach(i => { i.checked = on; });
    updateCount();
  }

  function updateCount() {
    const n = checked($('#sel-participants')).length * checked($('#sel-sides')).length *
              checked($('#sel-foods')).length * checked($('#sel-features')).length *
              (parseInt($('#in-nchews').value, 10) || 1);
    const max = S.catalog ? S.catalog.max_frames : 900;
    const node = $('#frame-count');
    node.textContent = `${n} frame${n === 1 ? '' : 's'}`;
    node.className = 'count' + (n > max ? ' over' : '');
    $('#btn-load').disabled = n === 0 || n > max;
    $('#count-note').textContent = n > max ? `over the ${max}-frame limit` : '';
  }

  async function loadCatalog() {
    const r = await fetch('/api/image-lab/catalog');
    const cat = await r.json();
    if (cat.error) {
      $('#status').innerHTML = `<b>No data.</b> ${cat.error}`;
      return;
    }
    S.catalog = cat;

    checkList($('#sel-participants'), cat.participants.map((p, i) => ({
      value: p.id, label: p.earring ? `${p.id} <i>${p.earring}</i>` : p.id, checked: i === 0,
      title: `${p.earring}, ears ${p.sides.join('+')}`,
    })), { name: 'p' });
    checkList($('#sel-sides'), cat.sides.map((s, i) => ({
      value: s, label: s === 'L' ? 'L (left earring)' : 'R (right earring)', checked: i === 0,
    })), { name: 's' });
    checkList($('#sel-foods'), cat.foods.map((f, i) => ({
      value: f, label: f, checked: i === 0,
    })), { name: 'f' });

    const fhost = $('#sel-features');
    fhost.innerHTML = '';
    cat.feature_groups.forEach(g => {
      const box = el('div', 'fgrp');
      box.appendChild(el('h5', null, g.group));
      const list = el('div', 'chklist');
      checkList(list, g.features.map(f => ({
        value: f, label: f, checked: f === 'acc_z',
        warn: cat.drift_suspect.indexOf(f) >= 0,
        title: cat.drift_suspect.indexOf(f) >= 0
          ? 'drift-prone: can encode "how far into the session is this" rather than the food' : f,
      })), { name: 'ch' });
      box.appendChild(list);
      fhost.appendChild(box);
    });

    const d = cat.defaults;
    $('#in-nchews').value = d.n_chews;
    $('#in-skip').value = d.skip_chews;
    $('#in-clip').value = d.clip_ms;
    $('#in-nperseg').value = d.nperseg;
    $('#in-overlap').value = d.overlap;
    $('#in-nfft').value = d.nfft;
    $('#in-fmax').value = d.fmax;
    $('#in-grid').value = d.height;
    $('#in-scale').value = d.scale;

    document.body.addEventListener('change', e => {
      if (e.target.matches('#sel-participants input, #sel-sides input, #sel-foods input, ' +
                           '#sel-features input, #in-nchews')) updateCount();
    });
    updateCount();
    $('#status').textContent = `${cat.n_blocks} blocks · ${cat.participants.length} participants · ` +
                              `${cat.features.length} feature channels. Pick a selection and load.`;
    // The heading used to hard-code "(30)" while this line rendered the real
    // count, so the page said 34 and 30 about the same list.
    const fc = $('#feat-count');
    if (fc) fc.textContent = `(${cat.features.length})`;
  }

  async function loadFrames() {
    const body = {
      participants: checked($('#sel-participants')),
      sides: checked($('#sel-sides')),
      foods: checked($('#sel-foods')),
      features: checked($('#sel-features')),
      n_chews: +$('#in-nchews').value,
      skip_chews: +$('#in-skip').value,
      clip_ms: +$('#in-clip').value,
      nperseg: +$('#in-nperseg').value,
      overlap: +$('#in-overlap').value,
      nfft: +$('#in-nfft').value,
      fmax: +$('#in-fmax').value,
      height: +$('#in-grid').value,
      width: +$('#in-grid').value,
      scale: $('#in-scale').value,
    };
    $('#status').textContent = 'loading…';
    $('#btn-load').disabled = true;
    let out;
    try {
      const r = await fetch('/api/image-lab/frames', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      out = await r.json();
    } catch (e) {
      $('#status').innerHTML = `<b>request failed:</b> ${e}`;
      $('#btn-load').disabled = false;
      return;
    }
    $('#btn-load').disabled = false;
    if (out.error) {
      $('#status').innerHTML = `<b>${out.error}</b>`;
      return;
    }
    S.meta = out;
    S.frames = out.frames.map(f => {
      const o = Object.assign({}, f);
      o.img = decodeFrame(f, out.grid.w, out.grid.h);
      delete o.data;
      return o;
    });
    S.cache.clear();
    S.frameIdx = 0;
    S.activeGroup = null;
    const warn = out.warnings && out.warnings.length
      ? ` <span class="warn">(${out.warnings.join('; ')})</span>` : '';
    $('#status').innerHTML =
      `<b>${out.count}</b> frames · ${out.grid.w}×${out.grid.h} px · ` +
      `${out.f_lo}–${out.f_hi} Hz × ${Math.round(out.t_hi - out.t_lo)} ms · ` +
      `${out.settings.nperseg}-sample window, hop ${out.settings.hop}, nfft ${out.settings.nfft} · ` +
      `range ${out.global_min}…${out.global_max} ${out.unit}${warn}`;
    rebuildGroups();
    renderAll();
  }

  // -----------------------------------------------------------------------
  // Grouping
  // -----------------------------------------------------------------------

  const GROUPERS = {
    none: { label: 'nothing (every frame separate)', key: () => 'all' },
    food: { label: 'food', key: f => f.food },
    participant: { label: 'participant', key: f => f.participant },
    side: { label: 'ear', key: f => f.side },
    earring: { label: 'earring hardware', key: f => f.earring },
    feature: { label: 'feature channel', key: f => f.feature },
    chew: { label: 'chew index', key: f => 'chew ' + (f.chew_index + 1) },
    pf: { label: 'participant × food', key: f => `${f.participant} ${f.food}` },
    pfs: { label: 'participant × ear × food', key: f => `${f.participant} ${f.side} ${f.food}` },
    ff: { label: 'food × feature', key: f => `${f.food} · ${f.feature}` },
  };

  function groups() {
    const g = new Map();
    const kf = GROUPERS[S.groupBy].key;
    S.frames.forEach((f, i) => {
      const k = kf(f);
      if (!g.has(k)) g.set(k, []);
      g.get(k).push(i);
    });
    return g;
  }

  function rebuildGroups() {
    const g = groups();
    const sel = $('#sel-group');
    sel.innerHTML = '';
    for (const [k, idx] of g) {
      const o = el('option');
      o.value = k;
      o.textContent = `${k} (${idx.length})`;
      sel.appendChild(o);
    }
    if (!g.has(S.activeGroup)) S.activeGroup = g.keys().next().value;
    sel.value = S.activeGroup;
    S.frameIdx = 0;
  }

  function activeIndices() {
    const g = groups();
    return g.get(S.activeGroup) || [];
  }

  // -----------------------------------------------------------------------
  // Pipeline application, with a cache keyed by the pipeline signature
  // -----------------------------------------------------------------------

  function pipelineSig() {
    return JSON.stringify(S.pipeline.map(s => [s.op, s.off ? 1 : 0, s.params]));
  }
  // Keyed by the pipeline signature AND a caller-supplied id, so the main frame
  // list and any other frame list can share one cache without colliding.
  function processedImg(img, id) {
    const key = S.sig + '#' + id;
    if (S.cache.has(key)) return S.cache.get(key);
    const out = OPS.applyPipeline(img, S.pipeline);
    if (S.cache.size > 4000) S.cache.clear();
    S.cache.set(key, out);
    return out;
  }
  function processed(i) {
    return processedImg(S.frames[i].img, 'f' + i);
  }
  function invalidate() {
    S.sig = pipelineSig();
    S.cache.clear();
  }

  // -----------------------------------------------------------------------
  // Rendering
  // -----------------------------------------------------------------------

  function renderOpts(vmin, vmax) {
    return {
      colormap: S.colormap, vmin: vmin, vmax: vmax, invert: S.invert,
      space: S.space, channel: S.channel, hue: S.hue, sat: S.sat, val: S.val,
    };
  }
  function scaleFor(img, groupImgs) {
    if (S.scaleMode === 'manual') return [S.manualMin, S.manualMax];
    if (S.scaleMode === 'image' || !groupImgs || !groupImgs.length) return OPS.range(img);
    let lo = Infinity, hi = -Infinity;
    groupImgs.forEach(g => {
      const r = OPS.range(g);
      lo = Math.min(lo, r[0]); hi = Math.max(hi, r[1]);
    });
    return isFinite(lo) ? [lo, hi] : OPS.range(img);
  }
  function paint(canvas, img, vmin, vmax, zoom) {
    const data = OPS.render(img, renderOpts(vmin, vmax));
    const off = document.createElement('canvas');
    off.width = img.w; off.height = img.h;
    off.getContext('2d').putImageData(data, 0, 0);
    canvas.width = Math.round(img.w * zoom);
    canvas.height = Math.round(img.h * zoom);
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = S.smooth;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  function stageImage() {
    const idx = activeIndices();
    if (!idx.length) return null;
    if (S.stageMode === 'reduced') {
      return { img: OPS.reduce(idx.map(processed), S.reducer), label: reducedLabel(idx.length), axes: true };
    }
    if (S.stageMode === 'tile') {
      // 0 (the default) means "choose for me" -- a roughly square montage.
      const req = Math.max(0, +$('#in-tilecols').value || 0);
      const cols = req > 0 ? req : Math.ceil(Math.sqrt(idx.length));
      return {
        img: OPS.tile(idx.map(processed), cols, +$('#in-tilegap').value || 0),
        label: `${idx.length} frames tiled ${cols} across`, axes: false,
      };
    }
    const i = idx[Math.min(S.frameIdx, idx.length - 1)];
    const f = S.frames[i];
    return {
      img: processed(i),
      label: `${f.participant} ${f.side} (${f.earring}) · ${f.food} · ${f.feature} · ` +
             `chew ${f.chew_index + 1} @ ${(f.chew_ms / 1000).toFixed(1)}s`,
      axes: true, frame: f,
    };
  }
  function reducedLabel(n) {
    const r = OPS.REDUCERS.find(x => x.id === S.reducer);
    return `${r ? r.name : S.reducer} of ${n} frame${n === 1 ? '' : 's'} — ${S.activeGroup}`;
  }

  function renderStage() {
    const st = stageImage();
    const canvas = $('#stage');
    if (!st) {
      canvas.width = canvas.height = 1;
      $('#stage-label').textContent = 'nothing loaded';
      return;
    }
    const idx = activeIndices();
    const groupImgs = S.scaleMode === 'group' ? idx.map(processed) : null;
    const [lo, hi] = scaleFor(st.img, S.stageMode === 'video' ? groupImgs : null);
    // A montage is already many tiles wide, so cap its zoom to fit ~900 px
    // rather than to an integer factor -- at 1x the individual tiles are
    // unreadably small, which is the opposite of what a montage is for.
    const zoom = S.stageMode === 'tile'
      ? Math.max(0.5, Math.min(S.zoom, 900 / st.img.w))
      : S.zoom;
    paint(canvas, st.img, lo, hi, zoom);
    $('#stage-label').textContent = st.label;
    $('#stage-range').textContent = `display ${lo.toFixed(2)} … ${hi.toFixed(2)}` +
      (S.pipeline.filter(s => !s.off).length ? ' (after pipeline)' : ` ${S.meta ? S.meta.unit : ''}`);
    drawAxes(st.axes);
    drawColorbar(lo, hi);
    $('#scrub').max = Math.max(0, idx.length - 1);
    $('#scrub').value = Math.min(S.frameIdx, idx.length - 1);
    $('#frame-pos').textContent = idx.length ? `${Math.min(S.frameIdx, idx.length - 1) + 1} / ${idx.length}` : '0 / 0';
  }

  function drawAxes(show) {
    const host = $('#stage-axes'), xax = document.querySelector('.xlab');
    // A montage has no single time or frequency axis, so both are hidden
    // rather than left labelling the wrong thing.
    if (!show || !S.meta) {
      host.style.visibility = 'hidden';
      xax.style.visibility = 'hidden';
      return;
    }
    host.style.visibility = 'visible';
    xax.style.visibility = 'visible';
    $('#ax-fhi').textContent = `${S.meta.f_hi.toFixed(1)} Hz`;
    $('#ax-flo').textContent = `${S.meta.f_lo.toFixed(1)} Hz`;
    // Clips are centred on the chew, so the useful time axis is signed offset
    // from the chew itself, not offset from the start of the clip.
    const half = S.meta.settings.clip_ms / 2;
    $('#ax-t0').textContent = `${Math.round(S.meta.t_lo - half)} ms`;
    $('#ax-t1').textContent = `+${Math.round(S.meta.t_hi - half)} ms (rel. chew)`;
  }

  function drawColorbar(lo, hi) {
    const c = $('#colorbar');
    const w = 220, h = 12;
    c.width = w; c.height = h;
    const ctx = c.getContext('2d');
    const d = ctx.createImageData(w, h);
    for (let x = 0; x < w; x++) {
      let t = x / (w - 1);
      if (S.invert) t = 1 - t;
      const [r, g, b] = OPS.colormapRGB(S.colormap, t);
      for (let y = 0; y < h; y++) {
        const o = (y * w + x) * 4;
        d.data[o] = r; d.data[o + 1] = g; d.data[o + 2] = b; d.data[o + 3] = 255;
      }
    }
    ctx.putImageData(d, 0, 0);
    $('#cb-lo').textContent = lo.toFixed(2);
    $('#cb-hi').textContent = hi.toFixed(2);
  }

  function renderStrip() {
    const host = $('#filmstrip');
    host.innerHTML = '';
    const idx = activeIndices();
    const groupImgs = S.scaleMode === 'group' ? idx.map(processed) : null;
    idx.forEach((i, k) => {
      const f = S.frames[i];
      const img = processed(i);
      const [lo, hi] = scaleFor(img, groupImgs);
      const cell = el('div', 'thumb' + (k === S.frameIdx && S.stageMode === 'video' ? ' on' : ''));
      const cv = el('canvas');
      paint(cv, img, lo, hi, Math.max(1, Math.round(72 / img.w * 10) / 10));
      cell.appendChild(cv);
      cell.appendChild(el('span', null, `${f.food.slice(0, 4)} ${f.participant}${f.side}·${f.chew_index + 1}`));
      cell.title = `${f.participant} ${f.side} ${f.food} ${f.feature} chew ${f.chew_index + 1}`;
      cell.addEventListener('click', () => {
        S.frameIdx = k; S.stageMode = 'video';
        $('#sel-stagemode').value = 'video';
        renderAll();
      });
      host.appendChild(cell);
    });
    $('#strip-note').textContent = idx.length
      ? `${idx.length} frames in "${S.activeGroup}" — click one to put it on the stage`
      : '';
  }

  function renderGroupGrid() {
    const host = $('#groupgrid');
    host.innerHTML = '';
    const g = groups();
    if (S.groupBy === 'none' || g.size < 2) {
      $('#groupgrid-wrap').style.display = 'none';
      return;
    }
    $('#groupgrid-wrap').style.display = '';
    const reduced = [];
    for (const [k, idx] of g) reduced.push([k, OPS.reduce(idx.map(processed), S.reducer), idx.length]);
    let lo = Infinity, hi = -Infinity;
    reduced.forEach(([, im]) => {
      const r = OPS.range(im);
      lo = Math.min(lo, r[0]); hi = Math.max(hi, r[1]);
    });
    reduced.forEach(([k, im, n]) => {
      const cell = el('div', 'gcell' + (k === S.activeGroup ? ' on' : ''));
      const cv = el('canvas');
      const rr = S.scaleMode === 'image' ? OPS.range(im) : [lo, hi];
      paint(cv, im, rr[0], rr[1], Math.max(1, Math.round(110 / im.w * 10) / 10));
      cell.appendChild(cv);
      cell.appendChild(el('span', null, `${k} <i>n=${n}</i>`));
      cell.addEventListener('click', () => {
        S.activeGroup = k;
        $('#sel-group').value = k;
        S.frameIdx = 0;
        renderAll();
      });
      host.appendChild(cell);
    });
    $('#groupgrid-note').textContent =
      `${reduced.length} groups, each reduced with "${S.reducer}", one shared display scale — ` +
      'this is the comparison the page is for.';
  }

  // -----------------------------------------------------------------------
  // Pipeline UI
  // -----------------------------------------------------------------------

  function opCats(list) {
    const cats = [];
    list.forEach(o => { if (cats.indexOf(o.cat) < 0) cats.push(o.cat); });
    return cats;
  }

  function fillOpPicker() {
    const sel = $('#sel-addop');
    sel.innerHTML = '<option value="">+ add operation…</option>';
    opCats(OPS.UNARY).forEach(cat => {
      const g = el('optgroup');
      g.label = cat;
      OPS.UNARY.filter(o => o.cat === cat).forEach(o => {
        const opt = el('option');
        opt.value = o.id;
        opt.textContent = o.name;
        g.appendChild(opt);
      });
      sel.appendChild(g);
    });

    const bsel = $('#sel-binop');
    bsel.innerHTML = '';
    opCats(OPS.BINARY).forEach(cat => {
      const g = el('optgroup');
      g.label = cat;
      OPS.BINARY.filter(o => o.cat === cat).forEach(o => {
        const opt = el('option');
        opt.value = o.id;
        opt.textContent = o.name;
        g.appendChild(opt);
      });
      bsel.appendChild(g);
    });

    const rsel = $('#sel-reducer');
    rsel.innerHTML = '';
    OPS.REDUCERS.forEach(r => {
      const o = el('option');
      o.value = r.id; o.textContent = r.name; o.title = r.doc;
      rsel.appendChild(o);
    });
    rsel.value = S.reducer;

    const gsel = $('#sel-groupby');
    gsel.innerHTML = '';
    Object.keys(GROUPERS).forEach(k => {
      const o = el('option');
      o.value = k; o.textContent = GROUPERS[k].label;
      gsel.appendChild(o);
    });
    gsel.value = S.groupBy;

    const cmsel = $('#sel-colormap');
    cmsel.innerHTML = '';
    Object.keys(OPS.COLORMAPS).forEach(k => {
      const o = el('option');
      o.value = k; o.textContent = k;
      cmsel.appendChild(o);
    });
    cmsel.value = S.colormap;
  }

  function paramControls(op, step, onChange) {
    const host = el('div', 'params');
    op.params.forEach(p => {
      const row = el('label', 'prow');
      row.appendChild(el('span', 'plab', p.label));
      let input;
      if (p.type === 'select') {
        input = el('select');
        p.options.forEach(o => {
          const opt = el('option');
          opt.value = o; opt.textContent = o;
          input.appendChild(opt);
        });
        input.value = step.params[p.k];
      } else if (p.type === 'text') {
        input = el('input');
        input.type = 'text';
        input.value = step.params[p.k];
      } else {
        input = el('input');
        input.type = 'range';
        input.min = p.min; input.max = p.max; input.step = p.step;
        input.value = step.params[p.k];
        const num = el('input', 'pnum');
        num.type = 'number';
        num.min = p.min; num.max = p.max; num.step = p.step;
        num.value = step.params[p.k];
        input.addEventListener('input', () => {
          num.value = input.value;
          step.params[p.k] = +input.value;
          onChange();
        });
        num.addEventListener('change', () => {
          input.value = num.value;
          step.params[p.k] = +num.value;
          onChange();
        });
        row.appendChild(input);
        row.appendChild(num);
        host.appendChild(row);
        return;
      }
      input.addEventListener('change', () => {
        step.params[p.k] = input.value;
        onChange();
      });
      row.appendChild(input);
      host.appendChild(row);
    });
    return host;
  }

  function renderPipeline() {
    const host = $('#pipeline');
    host.innerHTML = '';
    if (!S.pipeline.length) {
      host.appendChild(el('p', 'desc', 'No operations. The stage shows the raw spectrogram.'));
    }
    S.pipeline.forEach((step, i) => {
      const op = OPS.UNARY.find(o => o.id === step.op);
      if (!op) return;
      const card = el('div', 'step' + (step.off ? ' off' : ''));
      const head = el('div', 'shead');
      head.appendChild(el('span', 'sn', String(i + 1)));
      head.appendChild(el('b', null, op.name));
      head.appendChild(el('span', 'scat', op.cat));
      const tools = el('span', 'stools');
      const mk = (txt, title, fn) => {
        const b = el('button', 'mini', txt);
        b.title = title;
        b.addEventListener('click', fn);
        return b;
      };
      tools.appendChild(mk(step.off ? '○' : '●', 'enable / disable', () => {
        step.off = !step.off; invalidate(); renderAll();
      }));
      tools.appendChild(mk('↑', 'move earlier', () => {
        if (i > 0) {
          const t = S.pipeline[i - 1];
          S.pipeline[i - 1] = S.pipeline[i]; S.pipeline[i] = t;
          invalidate(); renderAll();
        }
      }));
      tools.appendChild(mk('↓', 'move later', () => {
        if (i < S.pipeline.length - 1) {
          const t = S.pipeline[i + 1];
          S.pipeline[i + 1] = S.pipeline[i]; S.pipeline[i] = t;
          invalidate(); renderAll();
        }
      }));
      tools.appendChild(mk('✕', 'remove', () => {
        S.pipeline.splice(i, 1); invalidate(); renderAll();
      }));
      head.appendChild(tools);
      card.appendChild(head);
      card.appendChild(el('p', 'sdoc', op.doc));
      card.appendChild(paramControls(op, step, () => { invalidate(); renderAll(); }));
      host.appendChild(card);
    });
  }

  function defaults(op) {
    const p = {};
    op.params.forEach(x => { p[x.k] = x.def; });
    return p;
  }

  // -----------------------------------------------------------------------
  // Binary bench
  // -----------------------------------------------------------------------

  function operandOptions() {
    const out = [];
    const idx = activeIndices();
    const st = stageImage();
    if (st) out.push({ id: 'stage', label: `▶ stage — ${st.label}`, get: () => st.img });
    if (idx.length) {
      out.push({
        id: 'reduced', label: `Σ ${S.reducer} of "${S.activeGroup}" (${idx.length})`,
        get: () => OPS.reduce(idx.map(processed), S.reducer),
      });
    }
    const g = groups();
    if (g.size > 1) {
      for (const [k, gi] of g) {
        out.push({
          id: 'group:' + k, label: `Σ ${S.reducer} of "${k}" (${gi.length})`,
          get: () => OPS.reduce(gi.map(processed), S.reducer),
        });
      }
    }
    idx.forEach((i, k) => {
      const f = S.frames[i];
      out.push({
        id: 'frame:' + i,
        label: `#${k + 1} ${f.participant}${f.side} ${f.food} ${f.feature} chew ${f.chew_index + 1}`,
        get: () => processed(i),
      });
    });
    S.bench.forEach(b => out.push({ id: 'bench:' + b.id, label: '⌸ ' + b.name, get: () => b.img }));
    return out;
  }

  function fillOperands() {
    const opts = operandOptions();
    ['#sel-a', '#sel-b'].forEach((sel, n) => {
      const node = $(sel), prev = node.value;
      node.innerHTML = '';
      opts.forEach(o => {
        const opt = el('option');
        opt.value = o.id; opt.textContent = o.label;
        node.appendChild(opt);
      });
      if (opts.some(o => o.id === prev)) node.value = prev;
      else if (opts.length > n) node.value = opts[Math.min(n, opts.length - 1)].id;
    });
  }

  function renderBinParams() {
    const op = OPS.BINARY.find(o => o.id === $('#sel-binop').value);
    const host = $('#binparams');
    host.innerHTML = '';
    if (!op) return;
    $('#bindoc').textContent = op.doc;
    if (!S.binParams || S.binParamsOp !== op.id) {
      S.binParams = defaults(op);
      S.binParamsOp = op.id;
    }
    host.appendChild(paramControls(op, { params: S.binParams }, () => renderBenchPreview()));
    renderBenchPreview();
  }

  function combineNow() {
    const op = OPS.BINARY.find(o => o.id === $('#sel-binop').value);
    if (!op) return null;
    const opts = operandOptions();
    const A = opts.find(o => o.id === $('#sel-a').value);
    const B = opts.find(o => o.id === $('#sel-b').value);
    if (!A || !B) return null;
    try {
      return { img: op.fn(A.get(), B.get(), S.binParams), op: op, a: A.label, b: B.label };
    } catch (e) {
      console.error(e);
      return null;
    }
  }

  function renderBenchPreview() {
    const res = combineNow();
    const cv = $('#binpreview');
    if (!res) { cv.width = cv.height = 1; return; }
    const [lo, hi] = OPS.range(res.img);
    paint(cv, res.img, lo, hi, Math.max(1, Math.min(4, Math.floor(260 / res.img.w))));
  }

  function renderBench() {
    const host = $('#bench');
    host.innerHTML = '';
    if (!S.bench.length) {
      host.appendChild(el('p', 'desc',
        'Empty. Combine two images above and press “keep” — anything kept here can itself become ' +
        'an operand, so results chain: (beef − rice) − (chicken − rice), and so on.'));
    }
    S.bench.forEach((b, i) => {
      const cell = el('div', 'gcell');
      const cv = el('canvas');
      const [lo, hi] = OPS.range(b.img);
      paint(cv, b.img, lo, hi, Math.max(1, Math.round(110 / b.img.w * 10) / 10));
      cell.appendChild(cv);
      cell.appendChild(el('span', null, b.name));
      const x = el('button', 'mini xbtn', '✕');
      x.title = 'discard';
      x.addEventListener('click', ev => {
        ev.stopPropagation();
        S.bench.splice(i, 1);
        fillOperands(); renderBench();
      });
      cell.appendChild(x);
      cell.title = b.name;
      host.appendChild(cell);
    });
  }

  // -----------------------------------------------------------------------
  // Playback
  // -----------------------------------------------------------------------

  let lastTick = 0;
  function tick(ts) {
    if (!S.playing) return;
    if (ts - lastTick >= 1000 / S.fps) {
      lastTick = ts;
      const n = activeIndices().length;
      if (n) {
        S.frameIdx = (S.frameIdx + 1) % n;
        renderStage();
        highlightStrip();
      }
    }
    requestAnimationFrame(tick);
  }
  function highlightStrip() {
    const cells = $('#filmstrip').children;
    for (let i = 0; i < cells.length; i++) {
      cells[i].classList.toggle('on', i === S.frameIdx && S.stageMode === 'video');
    }
  }
  function setPlaying(on) {
    S.playing = on;
    $('#btn-play').textContent = on ? '❚❚ Pause' : '▶ Play';
    if (on) { lastTick = 0; requestAnimationFrame(tick); }
  }

  // -----------------------------------------------------------------------


  function renderAll() {
    renderStage();
    renderStrip();
    renderGroupGrid();
    renderPipeline();
    fillOperands();
    renderBenchPreview();
    renderBench();
  }

  // -----------------------------------------------------------------------
  // Wiring
  // -----------------------------------------------------------------------

  function wire() {
    $('#btn-load').addEventListener('click', loadFrames);
    document.querySelectorAll('[data-all]').forEach(b => {
      b.addEventListener('click', () => setAll($('#' + b.dataset.all), b.dataset.on === '1'));
    });

    $('#sel-groupby').addEventListener('change', e => {
      S.groupBy = e.target.value;
      rebuildGroups();
      renderAll();
    });
    $('#sel-group').addEventListener('change', e => {
      S.activeGroup = e.target.value;
      S.frameIdx = 0;
      renderAll();
    });
    $('#sel-reducer').addEventListener('change', e => { S.reducer = e.target.value; renderAll(); });
    $('#sel-stagemode').addEventListener('change', e => {
      S.stageMode = e.target.value;
      $('#tileopts').style.display = S.stageMode === 'tile' ? '' : 'none';
      renderAll();
    });
    $('#sel-addop').addEventListener('change', e => {
      const op = OPS.UNARY.find(o => o.id === e.target.value);
      if (op) {
        S.pipeline.push({ op: op.id, params: defaults(op), off: false });
        invalidate();
        renderAll();
      }
      e.target.value = '';
    });
    $('#btn-clearpipe').addEventListener('click', () => {
      S.pipeline = []; invalidate(); renderAll();
    });

    $('#btn-play').addEventListener('click', () => setPlaying(!S.playing));
    $('#in-fps').addEventListener('input', e => {
      S.fps = +e.target.value;
      $('#fps-out').textContent = S.fps + ' fps';
    });
    $('#scrub').addEventListener('input', e => {
      S.frameIdx = +e.target.value;
      setPlaying(false);
      renderStage();
      highlightStrip();
    });
    $('#in-zoom').addEventListener('input', e => {
      S.zoom = +e.target.value;
      $('#zoom-out').textContent = S.zoom + '×';
      renderStage();
    });
    $('#chk-smooth').addEventListener('change', e => { S.smooth = e.target.checked; renderAll(); });
    $('#sel-colormap').addEventListener('change', e => { S.colormap = e.target.value; renderAll(); });
    $('#chk-invert').addEventListener('change', e => { S.invert = e.target.checked; renderAll(); });
    $('#sel-space').addEventListener('change', e => {
      S.space = e.target.value;
      $('#sel-channel').disabled = S.space === 'rgb';
      renderAll();
    });
    $('#sel-channel').addEventListener('change', e => { S.channel = e.target.value; renderAll(); });
    ['hue', 'sat', 'val'].forEach(k => {
      $('#in-' + k).addEventListener('input', e => {
        S[k] = +e.target.value;
        $('#' + k + '-out').textContent = k === 'hue' ? S[k] + '°' : S[k].toFixed(2) + '×';
        renderAll();
      });
    });
    $('#sel-scalemode').addEventListener('change', e => {
      S.scaleMode = e.target.value;
      $('#manualscale').style.display = S.scaleMode === 'manual' ? '' : 'none';
      renderAll();
    });
    $('#in-vmin').addEventListener('change', e => { S.manualMin = +e.target.value; renderAll(); });
    $('#in-vmax').addEventListener('change', e => { S.manualMax = +e.target.value; renderAll(); });
    $('#in-tilecols').addEventListener('change', renderStage);
    $('#in-tilegap').addEventListener('change', renderStage);

    $('#sel-binop').addEventListener('change', renderBinParams);
    $('#sel-a').addEventListener('change', renderBenchPreview);
    $('#sel-b').addEventListener('change', renderBenchPreview);
    $('#btn-swap').addEventListener('click', () => {
      const a = $('#sel-a').value;
      $('#sel-a').value = $('#sel-b').value;
      $('#sel-b').value = a;
      renderBenchPreview();
    });
    $('#btn-keep').addEventListener('click', () => {
      const res = combineNow();
      if (!res) return;
      const shortA = res.a.replace(/^[▶Σ⌸#]\s*/, '').slice(0, 26);
      const shortB = res.b.replace(/^[▶Σ⌸#]\s*/, '').slice(0, 26);
      S.bench.push({
        id: S.benchSeq++, img: res.img,
        name: `${res.op.name}(${shortA}, ${shortB})`,
      });
      fillOperands(); renderBench();
    });
    $('#btn-clearbench').addEventListener('click', () => {
      S.bench = []; fillOperands(); renderBench();
    });

    $('#btn-png').addEventListener('click', () => {
      const a = el('a');
      a.download = 'chew-spectrogram.png';
      a.href = $('#stage').toDataURL('image/png');
      a.click();
    });

    document.addEventListener('keydown', e => {
      if (e.target.matches('input, select, textarea')) return;
      const n = activeIndices().length;
      if (e.key === ' ') { e.preventDefault(); setPlaying(!S.playing); }
      else if (e.key === 'ArrowRight' && n) { S.frameIdx = (S.frameIdx + 1) % n; renderStage(); highlightStrip(); }
      else if (e.key === 'ArrowLeft' && n) { S.frameIdx = (S.frameIdx + n - 1) % n; renderStage(); highlightStrip(); }
    });
  }

  fillOpPicker();
  wire();
  renderBinParams();
  loadCatalog();
})();
