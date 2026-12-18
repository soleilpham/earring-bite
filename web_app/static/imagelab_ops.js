/* Computer-vision operations on chew spectrograms, for /image-lab.
 *
 * Everything here works on a plain grayscale image:
 *     { w, h, data: Float32Array }   // row-major, row 0 = highest frequency
 *
 * Float, not uint8, and deliberately NOT clamped between ops. A spectrogram
 * difference is legitimately negative and an unsharp mask legitimately
 * overshoots past 1; clamping at every step would quietly destroy exactly the
 * quantity the user is trying to look at. Values are mapped to a colormap only
 * at render time, where the display range is an explicit choice.
 *
 * Ops come in two kinds:
 *   UNARY   fn(img, params) -> img          chained into a pipeline
 *   BINARY  fn(a, b, params) -> img         one image against another
 *
 * Each entry carries its own parameter schema so imagelab.js can build the
 * controls generically -- adding an operation here is the only edit needed to
 * make it appear in the UI.
 *
 * No dependencies, no external requests: this file is the whole toolbox.
 */
(function (global) {
  'use strict';

  // -----------------------------------------------------------------------
  // Image primitives
  // -----------------------------------------------------------------------

  function mk(w, h, fill) {
    const d = new Float32Array(w * h);
    if (fill) d.fill(fill);
    return { w: w, h: h, data: d };
  }
  function clone(img) {
    return { w: img.w, h: img.h, data: Float32Array.from(img.data) };
  }
  function like(img) { return mk(img.w, img.h); }
  function at(img, x, y) {           // clamped ("replicate") edge handling
    const x2 = x < 0 ? 0 : (x >= img.w ? img.w - 1 : x);
    const y2 = y < 0 ? 0 : (y >= img.h ? img.h - 1 : y);
    return img.data[y2 * img.w + x2];
  }
  function range(img) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < img.data.length; i++) {
      const v = img.data[i];
      if (!isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    return [lo, hi];
  }
  function norm01(img) {
    const [lo, hi] = range(img), span = (hi - lo) || 1, out = like(img);
    for (let i = 0; i < img.data.length; i++) out.data[i] = (img.data[i] - lo) / span;
    return out;
  }
  function stats(img) {
    const n = img.data.length;
    let s = 0, s2 = 0;
    for (let i = 0; i < n; i++) { s += img.data[i]; s2 += img.data[i] * img.data[i]; }
    const mean = s / n;
    return { mean: mean, std: Math.sqrt(Math.max(s2 / n - mean * mean, 0)) };
  }
  // Resample any image onto another's grid, so ops never fail on a size
  // mismatch (a cropped image against a full one, say).
  function conform(img, w, h) {
    return (img.w === w && img.h === h) ? img : resample(img, w, h, 'bilinear');
  }

  // -----------------------------------------------------------------------
  // Sampling / warping -- one inverse-mapped 3x3 homography serves every
  // geometric transform, so translate/rotate/scale/shear/perspective all
  // share identical interpolation behaviour.
  // -----------------------------------------------------------------------

  function cubic(t, a, b, c, d) {
    // Catmull-Rom; the standard bicubic used for image resampling.
    return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
  }
  function sampleAt(img, x, y, interp) {
    if (interp === 'nearest') return at(img, Math.round(x), Math.round(y));
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
    if (interp === 'bicubic') {
      const col = [];
      for (let m = -1; m <= 2; m++) {
        col.push(cubic(fx, at(img, x0 - 1, y0 + m), at(img, x0, y0 + m),
                       at(img, x0 + 1, y0 + m), at(img, x0 + 2, y0 + m)));
      }
      return cubic(fy, col[0], col[1], col[2], col[3]);
    }
    const a = at(img, x0, y0), b = at(img, x0 + 1, y0);
    const c = at(img, x0, y0 + 1), d = at(img, x0 + 1, y0 + 1);
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
  }
  function resample(img, w, h, interp) {
    const out = mk(w, h);
    const sx = img.w / w, sy = img.h / h;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        out.data[y * w + x] = sampleAt(img, (x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5, interp);
      }
    }
    return out;
  }
  function matInv3(m) {
    const [a, b, c, d, e, f, g, h, i] = m;
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C;
    if (!det) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const k = 1 / det;
    return [A * k, (c * h - b * i) * k, (b * f - c * e) * k,
            B * k, (a * i - c * g) * k, (c * d - a * f) * k,
            C * k, (b * g - a * h) * k, (a * e - b * d) * k];
  }
  function matMul3(m, n) {
    const o = new Array(9);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      o[r * 3 + c] = m[r * 3] * n[c] + m[r * 3 + 1] * n[3 + c] + m[r * 3 + 2] * n[6 + c];
    }
    return o;
  }
  /* Apply a forward homography by inverse-mapping every destination pixel.
     `fill` is what lands outside the source: 'zero', 'replicate' or 'wrap'. */
  function warp(img, M, interp, fill) {
    const inv = matInv3(M), out = like(img);
    for (let y = 0; y < img.h; y++) {
      for (let x = 0; x < img.w; x++) {
        const den = inv[6] * x + inv[7] * y + inv[8] || 1e-12;
        let sx = (inv[0] * x + inv[1] * y + inv[2]) / den;
        let sy = (inv[3] * x + inv[4] * y + inv[5]) / den;
        if (fill === 'wrap') {
          sx = ((sx % img.w) + img.w) % img.w;
          sy = ((sy % img.h) + img.h) % img.h;
        } else if (fill !== 'replicate' &&
                   (sx < -0.5 || sy < -0.5 || sx > img.w - 0.5 || sy > img.h - 0.5)) {
          out.data[y * img.w + x] = 0;
          continue;
        }
        out.data[y * img.w + x] = sampleAt(img, sx, sy, interp);
      }
    }
    return out;
  }
  /* Homography mapping the image corners onto four moved corners. Offsets are
     fractions of width/height, so the same numbers mean the same distortion on
     any grid size. Solves the standard 8x8 DLT system. */
  function perspectiveMatrix(w, h, off) {
    const src = [[0, 0], [w, 0], [w, h], [0, h]];
    const dst = [
      [off.tlx * w, off.tly * h], [w + off.trx * w, off.try_ * h],
      [w + off.brx * w, h + off.bry * h], [off.blx * w, h + off.bly * h],
    ];
    const A = [], bvec = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); bvec.push(u);
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); bvec.push(v);
    }
    // Gaussian elimination with partial pivoting on the 8x9 augmented matrix.
    for (let i = 0; i < 8; i++) A[i].push(bvec[i]);
    for (let c = 0; c < 8; c++) {
      let p = c;
      for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      const t = A[c]; A[c] = A[p]; A[p] = t;
      if (Math.abs(A[c][c]) < 1e-12) continue;
      for (let r = 0; r < 8; r++) {
        if (r === c) continue;
        const f = A[r][c] / A[c][c];
        for (let k = c; k <= 8; k++) A[r][k] -= f * A[c][k];
      }
    }
    const s = A.map((row, i) => (Math.abs(row[i]) < 1e-12 ? 0 : row[8] / row[i]));
    return [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], 1];
  }

  // -----------------------------------------------------------------------
  // Convolution + kernels
  // -----------------------------------------------------------------------

  function convolve(img, k, kw, kh) {
    const out = like(img), ax = (kw - 1) >> 1, ay = (kh - 1) >> 1;
    for (let y = 0; y < img.h; y++) {
      for (let x = 0; x < img.w; x++) {
        let s = 0;
        for (let j = 0; j < kh; j++) {
          for (let i = 0; i < kw; i++) s += k[j * kw + i] * at(img, x + i - ax, y + j - ay);
        }
        out.data[y * img.w + x] = s;
      }
    }
    return out;
  }
  function convolveSep(img, kx, ky) {   // separable: two 1-D passes, O(k) not O(k^2)
    const ax = (kx.length - 1) >> 1, ay = (ky.length - 1) >> 1;
    const tmp = like(img), out = like(img);
    for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) {
      let s = 0;
      for (let i = 0; i < kx.length; i++) s += kx[i] * at(img, x + i - ax, y);
      tmp.data[y * img.w + x] = s;
    }
    for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) {
      let s = 0;
      for (let j = 0; j < ky.length; j++) s += ky[j] * at(tmp, x, y + j - ay);
      out.data[y * img.w + x] = s;
    }
    return out;
  }
  function gaussKernel(sigma) {
    const r = Math.max(1, Math.ceil(sigma * 3)), k = new Float64Array(2 * r + 1);
    let s = 0;
    for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
    for (let i = 0; i < k.length; i++) k[i] /= s;
    return k;
  }
  function gaussianBlur(img, sigma) {
    if (sigma <= 0) return clone(img);
    const k = gaussKernel(sigma);
    return convolveSep(img, k, k);
  }
  const SOBEL_X = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
  const SOBEL_Y = [-1, -2, -1, 0, 0, 0, 1, 2, 1];
  const PREWITT_X = [-1, 0, 1, -1, 0, 1, -1, 0, 1];
  const PREWITT_Y = [-1, -1, -1, 0, 0, 0, 1, 1, 1];
  const SCHARR_X = [-3, 0, 3, -10, 0, 10, -3, 0, 3];
  const SCHARR_Y = [-3, -10, -3, 0, 0, 0, 3, 10, 3];
  const LAPLACIAN = [0, 1, 0, 1, -4, 1, 0, 1, 0];
  const LAPLACIAN8 = [1, 1, 1, 1, -8, 1, 1, 1, 1];

  function gradient(img, kx, ky, dir) {
    const gx = convolve(img, kx, 3, 3), gy = convolve(img, ky, 3, 3);
    if (dir === 'x') return gx;
    if (dir === 'y') return gy;
    const out = like(img);
    for (let i = 0; i < out.data.length; i++) {
      out.data[i] = dir === 'angle'
        ? Math.atan2(gy.data[i], gx.data[i])
        : Math.hypot(gx.data[i], gy.data[i]);
    }
    return out;
  }

  // -----------------------------------------------------------------------
  // Histogram-based point ops
  // -----------------------------------------------------------------------

  function histogram(img, bins, lo, hi) {
    const h = new Float64Array(bins), span = (hi - lo) || 1;
    for (let i = 0; i < img.data.length; i++) {
      let b = Math.floor((img.data[i] - lo) / span * bins);
      if (b < 0) b = 0; else if (b >= bins) b = bins - 1;
      h[b]++;
    }
    return h;
  }
  function otsuThreshold(img, bins) {
    const [lo, hi] = range(img), h = histogram(img, bins, lo, hi);
    const total = img.data.length;
    let sum = 0;
    for (let i = 0; i < bins; i++) sum += i * h[i];
    let sumB = 0, wB = 0, best = -1, bestI = 0;
    for (let i = 0; i < bins; i++) {
      wB += h[i];
      if (!wB) continue;
      const wF = total - wB;
      if (!wF) break;
      sumB += i * h[i];
      const between = wB * wF * Math.pow(sumB / wB - (sum - sumB) / wF, 2);
      if (between > best) { best = between; bestI = i; }
    }
    return lo + (bestI + 0.5) / bins * ((hi - lo) || 1);
  }
  function equalize(img, bins) {
    const [lo, hi] = range(img), h = histogram(img, bins, lo, hi);
    const cdf = new Float64Array(bins);
    let acc = 0;
    for (let i = 0; i < bins; i++) { acc += h[i]; cdf[i] = acc; }
    const cmin = cdf.find(v => v > 0) || 0, denom = (acc - cmin) || 1;
    const out = like(img), span = (hi - lo) || 1;
    for (let i = 0; i < img.data.length; i++) {
      let b = Math.floor((img.data[i] - lo) / span * bins);
      if (b < 0) b = 0; else if (b >= bins) b = bins - 1;
      out.data[i] = (cdf[b] - cmin) / denom;
    }
    return out;
  }
  /* CLAHE: equalise inside tiles, clip each tile's histogram to stop flat
     regions being amplified into noise, then bilinearly interpolate between
     the four surrounding tile mappings so no tile seams appear. */
  function clahe(img, tiles, clip, bins) {
    const [lo, hi] = range(img), span = (hi - lo) || 1;
    const tw = Math.max(1, Math.floor(img.w / tiles)), th = Math.max(1, Math.floor(img.h / tiles));
    const maps = [];
    for (let ty = 0; ty < tiles; ty++) {
      maps.push([]);
      for (let tx = 0; tx < tiles; tx++) {
        const h = new Float64Array(bins);
        const x0 = tx * tw, y0 = ty * th;
        const x1 = (tx === tiles - 1) ? img.w : x0 + tw;
        const y1 = (ty === tiles - 1) ? img.h : y0 + th;
        let n = 0;
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
          let b = Math.floor((img.data[y * img.w + x] - lo) / span * bins);
          if (b < 0) b = 0; else if (b >= bins) b = bins - 1;
          h[b]++; n++;
        }
        const limit = Math.max(1, clip * n / bins);
        let excess = 0;
        for (let i = 0; i < bins; i++) if (h[i] > limit) { excess += h[i] - limit; h[i] = limit; }
        const share = excess / bins;
        const cdf = new Float64Array(bins);
        let acc = 0;
        for (let i = 0; i < bins; i++) { acc += h[i] + share; cdf[i] = acc; }
        for (let i = 0; i < bins; i++) cdf[i] /= (acc || 1);
        maps[ty].push(cdf);
      }
    }
    const out = like(img);
    for (let y = 0; y < img.h; y++) {
      const gy = Math.min(tiles - 1, Math.max(0, (y - th / 2) / th));
      const ty0 = Math.floor(gy), ty1 = Math.min(tiles - 1, ty0 + 1), fy = gy - ty0;
      for (let x = 0; x < img.w; x++) {
        const gx = Math.min(tiles - 1, Math.max(0, (x - tw / 2) / tw));
        const tx0 = Math.floor(gx), tx1 = Math.min(tiles - 1, tx0 + 1), fx = gx - tx0;
        let b = Math.floor((img.data[y * img.w + x] - lo) / span * bins);
        if (b < 0) b = 0; else if (b >= bins) b = bins - 1;
        const v = (maps[ty0][tx0][b] * (1 - fx) + maps[ty0][tx1][b] * fx) * (1 - fy)
                + (maps[ty1][tx0][b] * (1 - fx) + maps[ty1][tx1][b] * fx) * fy;
        out.data[y * img.w + x] = v;
      }
    }
    return out;
  }

  // -----------------------------------------------------------------------
  // Morphology (grayscale; on a thresholded image this is binary morphology)
  // -----------------------------------------------------------------------

  function structElem(k, shape) {
    const r = (k - 1) / 2, se = [];
    for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) {
      const dx = i - r, dy = j - r;
      let on = true;
      if (shape === 'ellipse') on = (dx * dx) / (r * r || 1) + (dy * dy) / (r * r || 1) <= 1.0001;
      else if (shape === 'cross') on = (dx === 0 || dy === 0);
      if (on) se.push([dx, dy]);
    }
    return se;
  }
  function morph(img, k, shape, mode) {
    const se = structElem(k, shape), out = like(img), take = mode === 'dilate' ? Math.max : Math.min;
    for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) {
      let v = mode === 'dilate' ? -Infinity : Infinity;
      for (let s = 0; s < se.length; s++) v = take(v, at(img, x + se[s][0], y + se[s][1]));
      out.data[y * img.w + x] = v;
    }
    return out;
  }
  function morphOp(img, k, shape, op) {
    switch (op) {
      case 'erode': return morph(img, k, shape, 'erode');
      case 'dilate': return morph(img, k, shape, 'dilate');
      case 'open': return morph(morph(img, k, shape, 'erode'), k, shape, 'dilate');
      case 'close': return morph(morph(img, k, shape, 'dilate'), k, shape, 'erode');
      case 'gradient': return sub(morph(img, k, shape, 'dilate'), morph(img, k, shape, 'erode'));
      case 'tophat': return sub(img, morphOp(img, k, shape, 'open'));
      case 'blackhat': return sub(morphOp(img, k, shape, 'close'), img);
      default: return clone(img);
    }
  }
  function sub(a, b) {
    const o = like(a);
    for (let i = 0; i < o.data.length; i++) o.data[i] = a.data[i] - b.data[i];
    return o;
  }
  /* Zhang-Suen thinning. Operates on whatever is above `t`, so it is only
     meaningful after a threshold -- which is true of skeletonisation in
     general, not a limitation of this implementation. */
  function skeletonize(img, t) {
    const w = img.w, h = img.h;
    let b = new Uint8Array(w * h);
    for (let i = 0; i < b.length; i++) b[i] = img.data[i] > t ? 1 : 0;
    const P = (x, y) => (x < 0 || y < 0 || x >= w || y >= h) ? 0 : b[y * w + x];
    let changed = true, guard = 0;
    while (changed && guard++ < 200) {
      changed = false;
      for (let step = 0; step < 2; step++) {
        const del = [];
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          if (!P(x, y)) continue;
          const n = [P(x, y - 1), P(x + 1, y - 1), P(x + 1, y), P(x + 1, y + 1),
                     P(x, y + 1), P(x - 1, y + 1), P(x - 1, y), P(x - 1, y - 1)];
          let B = 0, A = 0;
          for (let i = 0; i < 8; i++) {
            B += n[i];
            if (n[i] === 0 && n[(i + 1) % 8] === 1) A++;
          }
          if (B < 2 || B > 6 || A !== 1) continue;
          const c1 = step === 0 ? n[0] * n[2] * n[4] : n[0] * n[2] * n[6];
          const c2 = step === 0 ? n[2] * n[4] * n[6] : n[0] * n[4] * n[6];
          if (c1 === 0 && c2 === 0) del.push(y * w + x);
        }
        if (del.length) { changed = true; del.forEach(i => { b[i] = 0; }); }
      }
    }
    const out = like(img);
    for (let i = 0; i < b.length; i++) out.data[i] = b[i];
    return out;
  }

  // -----------------------------------------------------------------------
  // Canny
  // -----------------------------------------------------------------------

  function canny(img, sigma, lowT, highT) {
    const n = norm01(gaussianBlur(img, sigma));
    const gx = convolve(n, SOBEL_X, 3, 3), gy = convolve(n, SOBEL_Y, 3, 3);
    const w = img.w, h = img.h;
    const mag = new Float32Array(w * h), ang = new Float32Array(w * h);
    let gmax = 0;
    for (let i = 0; i < mag.length; i++) {
      mag[i] = Math.hypot(gx.data[i], gy.data[i]);
      if (mag[i] > gmax) gmax = mag[i];
      ang[i] = Math.atan2(gy.data[i], gx.data[i]);
    }
    if (gmax > 0) for (let i = 0; i < mag.length; i++) mag[i] /= gmax;

    // Non-maximum suppression: keep a pixel only if it is the local peak along
    // the gradient direction, quantised to the four available pixel axes.
    const nms = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      let a = ang[i] * 180 / Math.PI; if (a < 0) a += 180;
      let dx = 1, dy = 0;
      if (a >= 22.5 && a < 67.5) { dx = 1; dy = 1; }
      else if (a >= 67.5 && a < 112.5) { dx = 0; dy = 1; }
      else if (a >= 112.5 && a < 157.5) { dx = -1; dy = 1; }
      const g = mag[i];
      const p = (x + dx < 0 || y + dy < 0 || x + dx >= w || y + dy >= h) ? 0 : mag[(y + dy) * w + x + dx];
      const q = (x - dx < 0 || y - dy < 0 || x - dx >= w || y - dy >= h) ? 0 : mag[(y - dy) * w + x - dx];
      nms[i] = (g >= p && g >= q) ? g : 0;
    }
    // Hysteresis: strong edges seed a flood fill through weak ones.
    const out = like(img), stack = [];
    for (let i = 0; i < nms.length; i++) if (nms[i] >= highT) { out.data[i] = 1; stack.push(i); }
    while (stack.length) {
      const i = stack.pop(), x = i % w, y = (i / w) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const j = ny * w + nx;
        if (out.data[j] === 0 && nms[j] >= lowT) { out.data[j] = 1; stack.push(j); }
      }
    }
    return out;
  }

  // -----------------------------------------------------------------------
  // Frequency domain
  // -----------------------------------------------------------------------

  function nextPow2(n) { let p = 1; while (p < n) p <<= 1; return p; }
  function fft1d(re, im, inverse) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {          // bit reversal
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (inverse ? 2 : -2) * Math.PI / len;
      const wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const ur = re[i + k], ui = im[i + k];
          const vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
          const vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
          re[i + k] = ur + vr; im[i + k] = ui + vi;
          re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
          const ncr = cr * wr - ci * wi;
          ci = cr * wi + ci * wr; cr = ncr;
        }
      }
    }
    if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
  }
  /* 2-D FFT on a power-of-two padded copy. Padding rather than a mixed-radix
     transform keeps this short, and zero-padding a spectrum before filtering is
     standard practice anyway -- the result is cropped back at the end. */
  function fft2(img) {
    const W = nextPow2(img.w), H = nextPow2(img.h);
    const re = new Float64Array(W * H), im = new Float64Array(W * H);
    for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) re[y * W + x] = img.data[y * img.w + x];
    const rr = new Float64Array(W), ri = new Float64Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { rr[x] = re[y * W + x]; ri[x] = im[y * W + x]; }
      fft1d(rr, ri, false);
      for (let x = 0; x < W; x++) { re[y * W + x] = rr[x]; im[y * W + x] = ri[x]; }
    }
    const cr = new Float64Array(H), ci = new Float64Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { cr[y] = re[y * W + x]; ci[y] = im[y * W + x]; }
      fft1d(cr, ci, false);
      for (let y = 0; y < H; y++) { re[y * W + x] = cr[y]; im[y * W + x] = ci[y]; }
    }
    return { re: re, im: im, W: W, H: H };
  }
  function ifft2(F, w, h) {
    const { re, im, W, H } = F;
    const rr = new Float64Array(W), ri = new Float64Array(W);
    const cr = new Float64Array(H), ci = new Float64Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { cr[y] = re[y * W + x]; ci[y] = im[y * W + x]; }
      fft1d(cr, ci, true);
      for (let y = 0; y < H; y++) { re[y * W + x] = cr[y]; im[y * W + x] = ci[y]; }
    }
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { rr[x] = re[y * W + x]; ri[x] = im[y * W + x]; }
      fft1d(rr, ri, true);
      for (let x = 0; x < W; x++) { re[y * W + x] = rr[x]; im[y * W + x] = ri[x]; }
    }
    const out = mk(w, h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out.data[y * w + x] = re[y * W + x];
    return out;
  }
  function fftMagnitude(img, logScale) {
    const F = fft2(img), { W, H } = F, out = mk(W, H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      // fftshift: DC moved to the centre, the way a spectrum is normally shown.
      const sx = (x + W / 2) % W, sy = (y + H / 2) % H;
      const i = sy * W + sx;
      const m = Math.hypot(F.re[i], F.im[i]);
      out.data[y * W + x] = logScale ? Math.log(1 + m) : m;
    }
    return out;
  }
  function fftFilter(img, mode, r0, r1) {
    const F = fft2(img), { W, H } = F;
    const maxR = Math.hypot(W / 2, H / 2);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const dx = Math.min(x, W - x), dy = Math.min(y, H - y);   // distance to DC
      const r = Math.hypot(dx, dy) / maxR;
      let keep = 1;
      if (mode === 'low') keep = r <= r0 ? 1 : 0;
      else if (mode === 'high') keep = r >= r0 ? 1 : 0;
      else if (mode === 'band') keep = (r >= Math.min(r0, r1) && r <= Math.max(r0, r1)) ? 1 : 0;
      else if (mode === 'notch') keep = (r >= Math.min(r0, r1) && r <= Math.max(r0, r1)) ? 0 : 1;
      if (!keep) { const i = y * W + x; F.re[i] = 0; F.im[i] = 0; }
    }
    return ifft2(F, img.w, img.h);
  }
  const _dctCache = {};
  function dctMatrix(n) {
    if (_dctCache[n]) return _dctCache[n];
    const m = new Float64Array(n * n);
    for (let k = 0; k < n; k++) {
      const c = k === 0 ? Math.sqrt(1 / n) : Math.sqrt(2 / n);
      for (let i = 0; i < n; i++) m[k * n + i] = c * Math.cos(Math.PI * (2 * i + 1) * k / (2 * n));
    }
    _dctCache[n] = m;
    return m;
  }
  function dct2(img, inverse) {
    const { w, h } = img, Mw = dctMatrix(w), Mh = dctMatrix(h);
    const tmp = mk(w, h), out = mk(w, h);
    for (let y = 0; y < h; y++) for (let k = 0; k < w; k++) {
      let s = 0;
      for (let i = 0; i < w; i++) s += (inverse ? Mw[i * w + k] : Mw[k * w + i]) * img.data[y * w + i];
      tmp.data[y * w + k] = s;
    }
    for (let x = 0; x < w; x++) for (let k = 0; k < h; k++) {
      let s = 0;
      for (let j = 0; j < h; j++) s += (inverse ? Mh[j * h + k] : Mh[k * h + j]) * tmp.data[j * w + x];
      out.data[k * w + x] = s;
    }
    return out;
  }

  // -----------------------------------------------------------------------
  // Deterministic RNG -- so a "random" erase looks the same on every redraw
  // and while scrubbing the video, instead of flickering frame to frame.
  // -----------------------------------------------------------------------

  function rng(seed) {
    let s = (seed | 0) || 1;
    return function () {
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
      return ((s >>> 0) % 100000) / 100000;
    };
  }

  // -----------------------------------------------------------------------
  // UNARY operations
  // -----------------------------------------------------------------------

  const N = (k, label, def, min, max, step) =>
    ({ k: k, label: label, type: 'num', def: def, min: min, max: max, step: step });
  const S = (k, label, def, options) =>
    ({ k: k, label: label, type: 'select', def: def, options: options });
  const INTERP = ['bilinear', 'nearest', 'bicubic'];

  const UNARY = [
    // ---- 1. Point operations -------------------------------------------
    { id: 'brightness', name: 'Brightness / contrast', cat: 'Point',
      doc: 'I·α + β — the linear ramp every other point op is a departure from.',
      params: [N('alpha', 'contrast α', 1.2, 0, 5, 0.05), N('beta', 'brightness β', 0, -1, 1, 0.02)],
      fn: (img, p) => {
        const o = like(img);
        for (let i = 0; i < o.data.length; i++) o.data[i] = img.data[i] * p.alpha + p.beta;
        return o;
      } },
    { id: 'threshold', name: 'Threshold (global / Otsu)', cat: 'Point',
      doc: 'Binarise at a fixed cut, or let Otsu pick the cut that maximises between-class variance.',
      params: [N('t', 'threshold', 0.5, 0, 1, 0.01),
               S('mode', 'type', 'binary', ['binary', 'binary_inv', 'trunc', 'tozero', 'tozero_inv']),
               S('auto', 'pick t', 'fixed', ['fixed', 'otsu', 'mean'])],
      fn: (img, p) => {
        let t = p.t;
        if (p.auto === 'otsu') t = otsuThreshold(img, 256);
        else if (p.auto === 'mean') t = stats(img).mean;
        const o = like(img);
        for (let i = 0; i < o.data.length; i++) {
          const v = img.data[i];
          o.data[i] = p.mode === 'binary' ? (v > t ? 1 : 0)
                    : p.mode === 'binary_inv' ? (v > t ? 0 : 1)
                    : p.mode === 'trunc' ? Math.min(v, t)
                    : p.mode === 'tozero' ? (v > t ? v : 0)
                    : (v > t ? 0 : v);
        }
        return o;
      } },
    { id: 'adaptive', name: 'Adaptive threshold', cat: 'Point',
      doc: 'Cut against a local mean/Gaussian average — survives the strong low-frequency ramp every spectrogram has.',
      params: [S('method', 'local average', 'gaussian', ['gaussian', 'mean']),
               N('block', 'block (px)', 9, 3, 41, 2), N('C', 'offset C', 0.02, -0.5, 0.5, 0.01),
               S('mode', 'type', 'binary', ['binary', 'binary_inv'])],
      fn: (img, p) => {
        const k = Math.max(3, p.block | 1);
        const bg = p.method === 'gaussian' ? gaussianBlur(img, k / 6) : boxBlur(img, k);
        const o = like(img);
        for (let i = 0; i < o.data.length; i++) {
          const on = img.data[i] > bg.data[i] - p.C;
          o.data[i] = (p.mode === 'binary' ? on : !on) ? 1 : 0;
        }
        return o;
      } },
    { id: 'gamma', name: 'Gamma (power law)', cat: 'Point',
      doc: 'I^γ on the 0-1 normalised image. γ<1 lifts the quiet bins, γ>1 crushes them.',
      params: [N('g', 'γ', 0.5, 0.05, 5, 0.05)],
      fn: (img, p) => {
        const n = norm01(img), o = like(img);
        for (let i = 0; i < o.data.length; i++) o.data[i] = Math.pow(Math.max(n.data[i], 0), p.g);
        return o;
      } },
    { id: 'histeq', name: 'Histogram equalisation', cat: 'Point',
      doc: 'Flatten the intensity histogram — maximum global contrast, at the cost of any absolute meaning.',
      params: [N('bins', 'bins', 256, 8, 1024, 8)],
      fn: (img, p) => equalize(img, Math.round(p.bins)) },
    { id: 'clahe', name: 'CLAHE', cat: 'Point',
      doc: 'Equalise per tile with a clip limit, then interpolate — local contrast without amplifying flat noise.',
      params: [N('tiles', 'tiles / axis', 4, 2, 16, 1), N('clip', 'clip limit', 2.5, 1, 20, 0.5),
               N('bins', 'bins', 128, 8, 512, 8)],
      fn: (img, p) => clahe(img, Math.round(p.tiles), p.clip, Math.round(p.bins)) },
    { id: 'invert', name: 'Invert / negate', cat: 'Point',
      doc: 'max − I, computed against the image\'s own range.',
      params: [], fn: (img) => {
        const [lo, hi] = range(img), o = like(img);
        for (let i = 0; i < o.data.length; i++) o.data[i] = hi - (img.data[i] - lo);
        return o;
      } },
    { id: 'quantize', name: 'Quantise / posterise', cat: 'Point',
      doc: 'Collapse to N levels — makes the banding structure of a smooth ridge visible.',
      params: [N('levels', 'levels', 6, 2, 64, 1)],
      fn: (img, p) => {
        const n = norm01(img), L = Math.max(2, Math.round(p.levels)), o = like(img);
        for (let i = 0; i < o.data.length; i++) o.data[i] = Math.round(n.data[i] * (L - 1)) / (L - 1);
        return o;
      } },
    { id: 'bitnot', name: 'Bitwise NOT', cat: 'Point',
      doc: 'True bit-level NOT on the 8-bit quantisation of the image — the mask-building primitive.',
      params: [], fn: (img) => {
        const n = norm01(img), o = like(img);
        for (let i = 0; i < o.data.length; i++) o.data[i] = (~Math.round(n.data[i] * 255) & 255) / 255;
        return o;
      } },
    { id: 'normalize', name: 'Normalise', cat: 'Point',
      doc: 'Min-max to 0-1, or z-score to zero mean / unit variance (what a CNN\'s input layer expects).',
      params: [S('mode', 'mode', 'minmax', ['minmax', 'zscore', 'percentile'])],
      fn: (img, p) => {
        if (p.mode === 'minmax') return norm01(img);
        if (p.mode === 'zscore') {
          const s = stats(img), o = like(img);
          for (let i = 0; i < o.data.length; i++) o.data[i] = (img.data[i] - s.mean) / (s.std || 1);
          return o;
        }
        const sorted = Float32Array.from(img.data).sort();
        const lo = sorted[Math.floor(0.02 * (sorted.length - 1))];
        const hi = sorted[Math.floor(0.98 * (sorted.length - 1))];
        const span = (hi - lo) || 1, o = like(img);
        for (let i = 0; i < o.data.length; i++) o.data[i] = Math.min(1, Math.max(0, (img.data[i] - lo) / span));
        return o;
      } },
    { id: 'math', name: 'Pointwise math', cat: 'Point',
      doc: 'log / sqrt / abs / square / exp, applied elementwise.',
      params: [S('f', 'function', 'log', ['log', 'sqrt', 'abs', 'square', 'exp', 'sign'])],
      fn: (img, p) => {
        const n = p.f === 'abs' || p.f === 'sign' || p.f === 'square' ? img : norm01(img);
        const o = like(img);
        for (let i = 0; i < o.data.length; i++) {
          const v = n.data[i];
          o.data[i] = p.f === 'log' ? Math.log(1 + Math.max(v, 0))
                    : p.f === 'sqrt' ? Math.sqrt(Math.max(v, 0))
                    : p.f === 'abs' ? Math.abs(v)
                    : p.f === 'square' ? v * v
                    : p.f === 'exp' ? Math.exp(v) - 1
                    : Math.sign(v);
        }
        return o;
      } },

    // ---- 2. Spatial / neighbourhood -------------------------------------
    { id: 'box', name: 'Box / mean blur', cat: 'Spatial',
      doc: 'Unweighted neighbourhood average. Cheapest blur, harshest ringing.',
      params: [N('k', 'kernel', 3, 3, 21, 2)],
      fn: (img, p) => boxBlur(img, Math.max(3, p.k | 1)) },
    { id: 'gauss', name: 'Gaussian blur', cat: 'Spatial',
      doc: 'Separable Gaussian — the low-pass every multi-scale method is built on.',
      params: [N('sigma', 'σ (px)', 1.2, 0, 12, 0.1)],
      fn: (img, p) => gaussianBlur(img, p.sigma) },
    { id: 'median', name: 'Median filter', cat: 'Spatial',
      doc: 'Rank filter — removes isolated speckle without smearing an edge.',
      params: [N('k', 'kernel', 3, 3, 11, 2)],
      fn: (img, p) => {
        const k = Math.max(3, p.k | 1), r = (k - 1) >> 1, o = like(img), buf = [];
        for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) {
          buf.length = 0;
          for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) buf.push(at(img, x + i, y + j));
          buf.sort((a, b) => a - b);
          o.data[y * img.w + x] = buf[(buf.length - 1) >> 1];
        }
        return o;
      } },
    { id: 'bilateral', name: 'Bilateral filter', cat: 'Spatial',
      doc: 'Blur weighted by both distance AND intensity difference — smooths within a ridge, not across its edge.',
      params: [N('ss', 'σ space', 2, 0.5, 10, 0.1), N('sr', 'σ range', 0.15, 0.01, 1, 0.01)],
      fn: (img, p) => {
        const n = norm01(img), r = Math.max(1, Math.ceil(p.ss * 2)), o = like(img);
        const sp = [];
        for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) {
          sp.push([i, j, Math.exp(-(i * i + j * j) / (2 * p.ss * p.ss))]);
        }
        for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) {
          const c = n.data[y * img.w + x];
          let acc = 0, wsum = 0;
          for (let s = 0; s < sp.length; s++) {
            const v = at(n, x + sp[s][0], y + sp[s][1]);
            const wgt = sp[s][2] * Math.exp(-((v - c) * (v - c)) / (2 * p.sr * p.sr));
            acc += wgt * v; wsum += wgt;
          }
          o.data[y * img.w + x] = acc / (wsum || 1);
        }
        return o;
      } },
    { id: 'sharpen', name: 'Sharpen (Laplacian)', cat: 'Spatial',
      doc: 'I − amount·∇²I. High-pass added back onto the original.',
      params: [N('amount', 'amount', 1, 0, 5, 0.1), S('kernel', 'kernel', '4-neighbour', ['4-neighbour', '8-neighbour'])],
      fn: (img, p) => {
        const lap = convolve(img, p.kernel === '8-neighbour' ? LAPLACIAN8 : LAPLACIAN, 3, 3), o = like(img);
        for (let i = 0; i < o.data.length; i++) o.data[i] = img.data[i] - p.amount * lap.data[i];
        return o;
      } },
    { id: 'unsharp', name: 'Unsharp mask', cat: 'Spatial',
      doc: 'I + amount·(I − blur(I)). Sharpening defined by what a blur throws away.',
      params: [N('sigma', 'σ', 1.5, 0.2, 12, 0.1), N('amount', 'amount', 1, 0, 5, 0.1)],
      fn: (img, p) => {
        const b = gaussianBlur(img, p.sigma), o = like(img);
        for (let i = 0; i < o.data.length; i++) o.data[i] = img.data[i] + p.amount * (img.data[i] - b.data[i]);
        return o;
      } },
    { id: 'sobel', name: 'Sobel', cat: 'Spatial',
      doc: 'First derivative, 3×3. On a spectrogram: x = change over time, y = change over frequency.',
      params: [S('dir', 'direction', 'mag', ['mag', 'x', 'y', 'angle'])],
      fn: (img, p) => gradient(img, SOBEL_X, SOBEL_Y, p.dir) },
    { id: 'prewitt', name: 'Prewitt', cat: 'Spatial',
      doc: 'Same derivative, uniform weights instead of Sobel\'s centre emphasis.',
      params: [S('dir', 'direction', 'mag', ['mag', 'x', 'y', 'angle'])],
      fn: (img, p) => gradient(img, PREWITT_X, PREWITT_Y, p.dir) },
    { id: 'scharr', name: 'Scharr', cat: 'Spatial',
      doc: 'The rotationally-optimal 3×3 derivative — more accurate gradient angles than Sobel.',
      params: [S('dir', 'direction', 'mag', ['mag', 'x', 'y', 'angle'])],
      fn: (img, p) => gradient(img, SCHARR_X, SCHARR_Y, p.dir) },
    { id: 'laplacian', name: 'Laplacian', cat: 'Spatial',
      doc: 'Second derivative — zero crossings sit on edges.',
      params: [S('kernel', 'kernel', '4-neighbour', ['4-neighbour', '8-neighbour'])],
      fn: (img, p) => convolve(img, p.kernel === '8-neighbour' ? LAPLACIAN8 : LAPLACIAN, 3, 3) },
    { id: 'canny', name: 'Canny edges', cat: 'Spatial',
      doc: 'Blur → gradient → non-maximum suppression → hysteresis. Thin, connected, one-pixel edges.',
      params: [N('sigma', 'blur σ', 1, 0, 6, 0.1), N('low', 'low T', 0.08, 0, 1, 0.01),
               N('high', 'high T', 0.2, 0, 1, 0.01)],
      fn: (img, p) => canny(img, p.sigma, Math.min(p.low, p.high), Math.max(p.low, p.high)) },
    { id: 'convolve', name: 'Custom convolution', cat: 'Spatial',
      doc: 'Any kernel you type. Rows separated by ";", values by spaces or commas.',
      params: [{ k: 'kernel', label: 'kernel', type: 'text', def: '0 -1 0; -1 5 -1; 0 -1 0' },
               S('norm', 'normalise', 'no', ['no', 'sum', 'abs-sum'])],
      fn: (img, p) => {
        const rows = String(p.kernel).split(';').map(r => r.trim().split(/[\s,]+/).map(Number)).filter(r => r.length);
        if (!rows.length) return clone(img);
        const kw = rows[0].length, kh = rows.length;
        let k = [].concat.apply([], rows.map(r => {
          const c = r.slice(0, kw);
          while (c.length < kw) c.push(0);
          return c;
        })).map(v => (isFinite(v) ? v : 0));
        if (p.norm !== 'no') {
          const s = k.reduce((a, v) => a + (p.norm === 'sum' ? v : Math.abs(v)), 0) || 1;
          k = k.map(v => v / s);
        }
        return convolve(img, k, kw, kh);
      } },

    // ---- 3. Geometric ---------------------------------------------------
    { id: 'translate', name: 'Translate', cat: 'Geometric',
      doc: 'Shift in pixels. On a spectrogram, dx is a time offset and dy a frequency offset.',
      params: [N('dx', 'dx (px)', 4, -160, 160, 1), N('dy', 'dy (px)', 0, -160, 160, 1),
               S('fill', 'outside', 'zero', ['zero', 'replicate', 'wrap']), S('interp', 'interp', 'bilinear', INTERP)],
      fn: (img, p) => warp(img, [1, 0, p.dx, 0, 1, p.dy, 0, 0, 1], p.interp, p.fill) },
    { id: 'rotate', name: 'Rotate', cat: 'Geometric',
      doc: 'Rotation about the image centre.',
      params: [N('deg', 'degrees', 15, -180, 180, 1), S('fill', 'outside', 'zero', ['zero', 'replicate', 'wrap']),
               S('interp', 'interp', 'bilinear', INTERP)],
      fn: (img, p) => {
        const a = p.deg * Math.PI / 180, cx = img.w / 2, cy = img.h / 2;
        const R = [Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a), 0, 0, 0, 1];
        const T1 = [1, 0, cx, 0, 1, cy, 0, 0, 1], T2 = [1, 0, -cx, 0, 1, -cy, 0, 0, 1];
        return warp(img, matMul3(matMul3(T1, R), T2), p.interp, p.fill);
      } },
    { id: 'scale', name: 'Scale (about centre)', cat: 'Geometric',
      doc: 'Zoom each axis independently, keeping the output grid — a time-stretch / frequency-stretch.',
      params: [N('sx', 'scale x', 1.2, 0.1, 6, 0.05), N('sy', 'scale y', 1.2, 0.1, 6, 0.05),
               S('fill', 'outside', 'zero', ['zero', 'replicate', 'wrap']), S('interp', 'interp', 'bilinear', INTERP)],
      fn: (img, p) => {
        const cx = img.w / 2, cy = img.h / 2;
        const M = [p.sx, 0, cx - p.sx * cx, 0, p.sy, cy - p.sy * cy, 0, 0, 1];
        return warp(img, M, p.interp, p.fill);
      } },
    { id: 'shear', name: 'Shear', cat: 'Geometric',
      doc: 'Slant one axis along the other — turns a horizontal ridge into a chirp.',
      params: [N('shx', 'shear x', 0.2, -2, 2, 0.02), N('shy', 'shear y', 0, -2, 2, 0.02),
               S('fill', 'outside', 'zero', ['zero', 'replicate', 'wrap']), S('interp', 'interp', 'bilinear', INTERP)],
      fn: (img, p) => warp(img, [1, p.shx, -p.shx * img.h / 2, p.shy, 1, -p.shy * img.w / 2, 0, 0, 1],
                           p.interp, p.fill) },
    { id: 'flip', name: 'Flip / mirror', cat: 'Geometric',
      doc: 'Reverse an axis. Flipping time reverses the chew; flipping frequency does not mean anything physical.',
      params: [S('axis', 'axis', 'horizontal', ['horizontal', 'vertical', 'both'])],
      fn: (img, p) => {
        const o = like(img);
        for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) {
          const sx = (p.axis === 'vertical') ? x : img.w - 1 - x;
          const sy = (p.axis === 'horizontal') ? y : img.h - 1 - y;
          o.data[y * img.w + x] = img.data[sy * img.w + sx];
        }
        return o;
      } },
    { id: 'crop', name: 'Crop ROI + resize', cat: 'Geometric',
      doc: 'Slice a region (fractions of the image) and stretch it back to full size.',
      params: [N('x', 'x0', 0.25, 0, 1, 0.01), N('y', 'y0', 0.25, 0, 1, 0.01),
               N('w', 'width', 0.5, 0.02, 1, 0.01), N('h', 'height', 0.5, 0.02, 1, 0.01),
               S('interp', 'interp', 'bilinear', INTERP)],
      fn: (img, p) => {
        const x0 = Math.floor(p.x * img.w), y0 = Math.floor(p.y * img.h);
        const cw = Math.max(2, Math.round(p.w * img.w)), chh = Math.max(2, Math.round(p.h * img.h));
        const c = mk(cw, chh);
        for (let y = 0; y < chh; y++) for (let x = 0; x < cw; x++) c.data[y * cw + x] = at(img, x0 + x, y0 + y);
        return resample(c, img.w, img.h, p.interp);
      } },
    { id: 'perspective', name: 'Perspective warp', cat: 'Geometric',
      doc: 'Move the four corners independently (fractions of size). Parallel lines converge — a true homography.',
      params: [N('tlx', 'TL dx', 0.15, -1, 1, 0.01), N('tly', 'TL dy', 0, -1, 1, 0.01),
               N('trx', 'TR dx', -0.15, -1, 1, 0.01), N('try_', 'TR dy', 0, -1, 1, 0.01),
               N('brx', 'BR dx', 0, -1, 1, 0.01), N('bry', 'BR dy', 0, -1, 1, 0.01),
               N('blx', 'BL dx', 0, -1, 1, 0.01), N('bly', 'BL dy', 0, -1, 1, 0.01),
               S('interp', 'interp', 'bilinear', INTERP)],
      fn: (img, p) => warp(img, perspectiveMatrix(img.w, img.h, p), p.interp, 'zero') },
    { id: 'resize', name: 'Resize (interpolation demo)', cat: 'Geometric',
      doc: 'Down- then up-sample, so the interpolator\'s own signature is what you see.',
      params: [N('factor', 'downsample ×', 4, 1, 16, 1), S('interp', 'interp', 'bilinear', INTERP)],
      fn: (img, p) => {
        const f = Math.max(1, Math.round(p.factor));
        const small = resample(img, Math.max(2, Math.round(img.w / f)), Math.max(2, Math.round(img.h / f)), p.interp);
        return resample(small, img.w, img.h, p.interp);
      } },
    { id: 'pyramid', name: 'Image pyramid', cat: 'Geometric',
      doc: 'Gaussian pyramid = blur+halve, N times, re-expanded. Laplacian = what each level threw away.',
      params: [N('levels', 'levels', 2, 1, 5, 1), S('kind', 'kind', 'gaussian', ['gaussian', 'laplacian'])],
      fn: (img, p) => {
        let cur = clone(img);
        const lv = Math.max(1, Math.round(p.levels));
        for (let i = 0; i < lv; i++) {
          const blurred = gaussianBlur(cur, 1);
          const down = resample(blurred, Math.max(2, cur.w >> 1), Math.max(2, cur.h >> 1), 'bilinear');
          if (p.kind === 'laplacian' && i === lv - 1) {
            const up = resample(down, cur.w, cur.h, 'bilinear');
            return resample(sub(cur, up), img.w, img.h, 'bilinear');
          }
          cur = down;
        }
        return resample(cur, img.w, img.h, 'bilinear');
      } },

    // ---- 4. Morphology ---------------------------------------------------
    { id: 'morph', name: 'Morphology', cat: 'Morphology',
      doc: 'Erode / dilate and their compositions. Grayscale morphology; threshold first for the binary version.',
      params: [S('op', 'operation', 'open', ['erode', 'dilate', 'open', 'close', 'gradient', 'tophat', 'blackhat']),
               N('k', 'kernel', 3, 3, 15, 2), S('shape', 'element', 'rect', ['rect', 'ellipse', 'cross'])],
      fn: (img, p) => morphOp(img, Math.max(3, p.k | 1), p.shape, p.op) },
    { id: 'skeleton', name: 'Skeletonise (Zhang-Suen)', cat: 'Morphology',
      doc: 'Thin everything above the threshold to a 1-pixel spine — the ridge lines of the spectrogram.',
      params: [N('t', 'threshold', 0.5, 0, 1, 0.01)],
      fn: (img, p) => skeletonize(norm01(img), p.t) },

    // ---- 7. Frequency domain --------------------------------------------
    { id: 'fftmag', name: 'FFT magnitude', cat: 'Frequency',
      doc: 'The 2-D spectrum of the spectrogram, DC centred. Periodic texture shows up as bright off-centre lobes.',
      params: [S('scale', 'scale', 'log', ['log', 'linear'])],
      fn: (img, p) => resample(fftMagnitude(img, p.scale === 'log'), img.w, img.h, 'bilinear') },
    { id: 'fftfilter', name: 'FFT filter', cat: 'Frequency',
      doc: 'Zero a radial band of the 2-D spectrum and transform back — blurring or sharpening done exactly.',
      params: [S('mode', 'mode', 'low', ['low', 'high', 'band', 'notch']),
               N('r0', 'radius 0', 0.25, 0, 1, 0.01), N('r1', 'radius 1', 0.6, 0, 1, 0.01)],
      fn: (img, p) => fftFilter(img, p.mode, p.r0, p.r1) },
    { id: 'dctmag', name: 'DCT coefficients', cat: 'Frequency',
      doc: 'DCT-II magnitude, log-scaled. Energy piles into the top-left corner — that is why JPEG works.',
      params: [],
      fn: (img) => {
        const c = dct2(img, false), o = like(img);
        for (let i = 0; i < o.data.length; i++) o.data[i] = Math.log(1 + Math.abs(c.data[i]));
        return o;
      } },
    { id: 'dctcompress', name: 'DCT compression', cat: 'Frequency',
      doc: 'Keep the lowest-frequency fraction of DCT coefficients and invert — JPEG\'s core, with the knob exposed.',
      params: [N('keep', 'keep fraction', 0.15, 0.01, 1, 0.01)],
      fn: (img, p) => {
        const c = dct2(img, false);
        const kw = Math.max(1, Math.round(p.keep * img.w)), kh = Math.max(1, Math.round(p.keep * img.h));
        for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) {
          if (x >= kw || y >= kh) c.data[y * img.w + x] = 0;
        }
        return dct2(c, true);
      } },

    // ---- 8. Augmentation -------------------------------------------------
    { id: 'cutout', name: 'Random erasing / cutout', cat: 'Augment',
      doc: 'Blank rectangular patches, forcing a model to use context instead of one bright bin.',
      params: [N('n', 'patches', 2, 1, 12, 1), N('size', 'size (frac)', 0.2, 0.02, 0.8, 0.01),
               N('seed', 'seed', 7, 1, 999, 1), S('fill', 'fill', 'zero', ['zero', 'mean', 'noise'])],
      fn: (img, p) => {
        const o = clone(img), r = rng(Math.round(p.seed)), m = stats(img).mean;
        for (let k = 0; k < Math.round(p.n); k++) {
          const pw = Math.max(1, Math.round(p.size * img.w)), ph = Math.max(1, Math.round(p.size * img.h));
          const x0 = Math.floor(r() * (img.w - pw)), y0 = Math.floor(r() * (img.h - ph));
          for (let y = y0; y < y0 + ph; y++) for (let x = x0; x < x0 + pw; x++) {
            o.data[y * img.w + x] = p.fill === 'mean' ? m : p.fill === 'noise' ? r() : 0;
          }
        }
        return o;
      } },
    { id: 'noise', name: 'Add noise', cat: 'Augment',
      doc: 'Gaussian or salt-and-pepper — the control for "does this filter survive noise".',
      params: [S('kind', 'kind', 'gaussian', ['gaussian', 'salt-pepper']),
               N('amount', 'amount', 0.05, 0, 1, 0.01), N('seed', 'seed', 3, 1, 999, 1)],
      fn: (img, p) => {
        const n = norm01(img), o = clone(n), r = rng(Math.round(p.seed));
        for (let i = 0; i < o.data.length; i++) {
          if (p.kind === 'gaussian') {
            // Box-Muller from the same deterministic stream.
            const u1 = Math.max(r(), 1e-6), u2 = r();
            o.data[i] += p.amount * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
          } else if (r() < p.amount) {
            o.data[i] = r() < 0.5 ? 0 : 1;
          }
        }
        return o;
      } },
    { id: 'randcrop', name: 'Random crop + resize', cat: 'Augment',
      doc: 'Scale augmentation: take a random sub-window and stretch it back to full size.',
      params: [N('scale', 'crop scale', 0.7, 0.2, 1, 0.01), N('seed', 'seed', 11, 1, 999, 1)],
      fn: (img, p) => {
        const r = rng(Math.round(p.seed));
        const cw = Math.max(2, Math.round(p.scale * img.w)), ch = Math.max(2, Math.round(p.scale * img.h));
        const x0 = Math.floor(r() * (img.w - cw)), y0 = Math.floor(r() * (img.h - ch));
        const c = mk(cw, ch);
        for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) c.data[y * cw + x] = at(img, x0 + x, y0 + y);
        return resample(c, img.w, img.h, 'bilinear');
      } },
  ];

  function boxBlur(img, k) {
    const kk = new Float64Array(k).fill(1 / k);
    return convolveSep(img, kk, kk);
  }

  // -----------------------------------------------------------------------
  // BINARY operations -- image A against image B
  // -----------------------------------------------------------------------

  function bitwise(a, b, op) {
    const na = norm01(a), nb = norm01(b), o = like(a);
    for (let i = 0; i < o.data.length; i++) {
      const x = Math.round(na.data[i] * 255) & 255, y = Math.round(nb.data[i] * 255) & 255;
      const v = op === 'and' ? (x & y) : op === 'or' ? (x | y) : (x ^ y);
      o.data[i] = v / 255;
    }
    return o;
  }

  const BINARY = [
    { id: 'add', name: 'Add', cat: 'Arithmetic', doc: 'A + B·weight.',
      params: [N('w', 'B weight', 1, -3, 3, 0.05)],
      fn: (a, b, p) => zip(a, b, (x, y) => x + p.w * y) },
    { id: 'subtract', name: 'Subtract', cat: 'Arithmetic',
      doc: 'A − B. The background-subtraction primitive: what is in this chew that is not in that one.',
      params: [], fn: (a, b) => zip(a, b, (x, y) => x - y) },
    { id: 'absdiff', name: 'Absolute difference', cat: 'Arithmetic',
      doc: '|A − B|, sign-blind — a plain distance map between two spectrograms.',
      params: [], fn: (a, b) => zip(a, b, (x, y) => Math.abs(x - y)) },
    { id: 'multiply', name: 'Multiply', cat: 'Arithmetic',
      doc: 'A·B on the normalised images — an AND with soft edges.',
      params: [], fn: (a, b) => zip(norm01(a), norm01(b), (x, y) => x * y) },
    { id: 'divide', name: 'Divide', cat: 'Arithmetic',
      doc: 'A / B — illumination normalisation, if B is an estimate of the nuisance gain.',
      params: [N('eps', 'ε', 0.01, 0.0001, 1, 0.001)],
      fn: (a, b, p) => zip(norm01(a), norm01(b), (x, y) => x / (y + p.eps)) },
    { id: 'blend', name: 'Alpha blend', cat: 'Arithmetic',
      doc: 'α·A + (1−α)·B — the cross-fade, and the thing "averaging two chews" actually is.',
      params: [N('alpha', 'α', 0.5, 0, 1, 0.01)],
      fn: (a, b, p) => zip(a, b, (x, y) => p.alpha * x + (1 - p.alpha) * y) },
    { id: 'minmax', name: 'Min / max', cat: 'Arithmetic',
      doc: 'Elementwise extremum — brightest-pixel stacking, applied to a pair.',
      params: [S('mode', 'mode', 'max', ['max', 'min'])],
      fn: (a, b, p) => zip(a, b, (x, y) => (p.mode === 'max' ? Math.max(x, y) : Math.min(x, y))) },
    { id: 'bitand', name: 'Bitwise AND', cat: 'Bitwise', doc: '8-bit AND — the masking primitive.',
      params: [], fn: (a, b) => bitwise(a, b, 'and') },
    { id: 'bitor', name: 'Bitwise OR', cat: 'Bitwise', doc: '8-bit OR.',
      params: [], fn: (a, b) => bitwise(a, b, 'or') },
    { id: 'bitxor', name: 'Bitwise XOR', cat: 'Bitwise',
      doc: '8-bit XOR — lights up exactly where the two images disagree bit for bit.',
      params: [], fn: (a, b) => bitwise(a, b, 'xor') },
    { id: 'mask', name: 'Mask (A through binary B)', cat: 'Bitwise',
      doc: 'Threshold B into a stencil, then keep A only where the stencil is set.',
      params: [N('t', 'B threshold', 0.5, 0, 1, 0.01), S('invert', 'invert mask', 'no', ['no', 'yes'])],
      fn: (a, b, p) => {
        const nb = norm01(b), o = like(a);
        for (let i = 0; i < o.data.length; i++) {
          let on = nb.data[i] > p.t;
          if (p.invert === 'yes') on = !on;
          o.data[i] = on ? a.data[i] : 0;
        }
        return o;
      } },
    { id: 'mixup', name: 'Mixup', cat: 'Augment',
      doc: 'λ·A + (1−λ)·B as a training sample — the label mixes in the same proportion.',
      params: [N('lam', 'λ', 0.6, 0, 1, 0.01)],
      fn: (a, b, p) => zip(a, b, (x, y) => p.lam * x + (1 - p.lam) * y) },
    { id: 'cutmix', name: 'CutMix', cat: 'Augment',
      doc: 'Paste a patch of B into A. Forces a model to localise rather than average.',
      params: [N('frac', 'patch size', 0.4, 0.05, 1, 0.01), N('seed', 'seed', 5, 1, 999, 1)],
      fn: (a, b, p) => {
        const o = clone(a), r = rng(Math.round(p.seed));
        const pw = Math.max(1, Math.round(p.frac * a.w)), ph = Math.max(1, Math.round(p.frac * a.h));
        const x0 = Math.floor(r() * (a.w - pw)), y0 = Math.floor(r() * (a.h - ph));
        const bb = conform(b, a.w, a.h);
        for (let y = y0; y < y0 + ph; y++) for (let x = x0; x < x0 + pw; x++) {
          o.data[y * a.w + x] = bb.data[y * a.w + x];
        }
        return o;
      } },
    { id: 'template', name: 'Template match (NCC)', cat: 'Matching',
      doc: 'Slide the centre patch of B over A, scoring normalised cross-correlation. Bright = best alignment.',
      params: [N('size', 'patch (frac of B)', 0.4, 0.1, 1, 0.05)],
      fn: (a, b, p) => {
        const bb = conform(norm01(b), a.w, a.h), na = norm01(a);
        const tw = Math.max(2, Math.round(p.size * a.w)), th = Math.max(2, Math.round(p.size * a.h));
        const tx = (a.w - tw) >> 1, ty = (a.h - th) >> 1;
        const tpl = [];
        let tm = 0;
        for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) {
          const v = bb.data[(ty + y) * a.w + tx + x];
          tpl.push(v); tm += v;
        }
        tm /= tpl.length;
        let tss = 0;
        for (let i = 0; i < tpl.length; i++) { tpl[i] -= tm; tss += tpl[i] * tpl[i]; }
        tss = Math.sqrt(tss) || 1;
        const o = like(a);
        for (let cy = 0; cy < a.h; cy++) for (let cx = 0; cx < a.w; cx++) {
          let m = 0;
          for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) m += at(na, cx + x - (tw >> 1), cy + y - (th >> 1));
          m /= tpl.length;
          let num = 0, ss = 0, i = 0;
          for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++, i++) {
            const d = at(na, cx + x - (tw >> 1), cy + y - (th >> 1)) - m;
            num += d * tpl[i]; ss += d * d;
          }
          o.data[cy * a.w + cx] = num / ((Math.sqrt(ss) || 1) * tss);
        }
        return o;
      } },
    { id: 'flow', name: 'Optical flow (Lucas-Kanade)', cat: 'Matching',
      doc: 'Apparent motion from A to B, per pixel. On a chew video this is where energy MOVED between chews.',
      params: [N('win', 'window', 5, 3, 15, 2), S('show', 'show', 'magnitude', ['magnitude', 'u (time)', 'v (freq)'])],
      fn: (a, b, p) => {
        const na = norm01(a), nb = conform(norm01(b), a.w, a.h);
        const Ix = convolve(na, SOBEL_X, 3, 3), Iy = convolve(na, SOBEL_Y, 3, 3);
        const It = sub(nb, na);
        const r = Math.max(1, (p.win | 1) >> 1), o = like(a);
        for (let y = 0; y < a.h; y++) for (let x = 0; x < a.w; x++) {
          let sxx = 0, sxy = 0, syy = 0, sxt = 0, syt = 0;
          for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) {
            const gx = at(Ix, x + i, y + j), gy = at(Iy, x + i, y + j), gt = at(It, x + i, y + j);
            sxx += gx * gx; sxy += gx * gy; syy += gy * gy; sxt += gx * gt; syt += gy * gt;
          }
          // Solve only where the structure tensor is well conditioned. The
          // standard LK corner test: if the smaller eigenvalue is near zero the
          // window is flat or a single edge, the system is ill-posed, and the
          // "solution" is a huge number pointing nowhere -- which would then
          // set the display scale for the whole image. Report no flow instead.
          const det = sxx * syy - sxy * sxy, tr = sxx + syy;
          const disc = Math.sqrt(Math.max(tr * tr / 4 - det, 0));
          const lmin = tr / 2 - disc;
          let u = 0, v = 0;
          if (lmin > 1e-4 * (p.win * p.win)) {
            u = (-syy * sxt + sxy * syt) / det;
            v = (sxy * sxt - sxx * syt) / det;
          }
          o.data[y * a.w + x] = p.show === 'u (time)' ? u : p.show === 'v (freq)' ? v : Math.hypot(u, v);
        }
        return o;
      } },
    { id: 'disparity', name: 'Disparity (block match along time)', cat: 'Matching',
      doc: 'Per-pixel horizontal shift that best matches B to A — a local time-lag map, the stereo idea applied to time.',
      params: [N('max', 'max shift (px)', 8, 1, 40, 1), N('win', 'block', 5, 3, 15, 2)],
      fn: (a, b, p) => {
        const na = norm01(a), nb = conform(norm01(b), a.w, a.h);
        const r = Math.max(1, (p.win | 1) >> 1), D = Math.round(p.max), o = like(a);
        for (let y = 0; y < a.h; y++) for (let x = 0; x < a.w; x++) {
          let best = Infinity, bestD = 0;
          for (let d = -D; d <= D; d++) {
            let sad = 0;
            for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) {
              sad += Math.abs(at(na, x + i, y + j) - at(nb, x + i + d, y + j));
            }
            if (sad < best) { best = sad; bestD = d; }
          }
          o.data[y * a.w + x] = bestD;
        }
        return o;
      } },
  ];

  function zip(a, b, f) {
    const bb = conform(b, a.w, a.h), o = like(a);
    for (let i = 0; i < o.data.length; i++) o.data[i] = f(a.data[i], bb.data[i]);
    return o;
  }

  // -----------------------------------------------------------------------
  // Reductions -- collapse a stack of frames into one image.
  //
  // This is image stacking, and the reason it belongs on this page: many noisy
  // exposures of the same subject average into one clean one, because the
  // signal is common and the noise is not. Each chew (or each participant) is
  // an "exposure" of the same food.
  // -----------------------------------------------------------------------

  const REDUCERS = [
    { id: 'mean', name: 'Mean', doc: 'Classic stacking; independent noise falls as √N.' },
    { id: 'median', name: 'Median', doc: 'Robust — one bad chew cannot drag the result.' },
    { id: 'max', name: 'Max', doc: 'Brightest-pixel: shows what ANY frame in the group produced.' },
    { id: 'min', name: 'Min', doc: 'Darkest-pixel: only what EVERY frame had.' },
    { id: 'std', name: 'Std dev', doc: 'Where the group disagrees — the variability map, not the average.' },
    { id: 'range', name: 'Range (max−min)', doc: 'Total spread per pixel.' },
    { id: 'norm_mean', name: 'Normalised mean',
      doc: 'Each frame min-max scaled BEFORE averaging. Absolute PPG/accelerometer level is dominated by skin tone, '
         + 'fit and coupling; normalising first throws that nuisance away so only shared structure survives.' },
    { id: 'sum', name: 'Sum', doc: 'Unnormalised total.' },
    { id: 'first', name: 'First frame', doc: 'No reduction — the earliest chew in the group.' },
    { id: 'last', name: 'Last frame', doc: 'No reduction — the latest chew in the group.' },
  ];

  function reduce(imgs, mode) {
    if (!imgs.length) return mk(1, 1);
    const w = imgs[0].w, h = imgs[0].h, n = imgs.length;
    if (mode === 'first') return clone(imgs[0]);
    if (mode === 'last') return clone(imgs[n - 1]);
    const src = mode === 'norm_mean' ? imgs.map(norm01) : imgs.map(i => conform(i, w, h));
    const out = mk(w, h);
    const buf = new Float64Array(n);
    for (let i = 0; i < w * h; i++) {
      for (let k = 0; k < n; k++) buf[k] = src[k].data[i];
      let v;
      if (mode === 'median') {
        const s = Array.from(buf).sort((a, b) => a - b);
        v = n % 2 ? s[(n - 1) >> 1] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
      } else if (mode === 'max') { v = -Infinity; for (let k = 0; k < n; k++) if (buf[k] > v) v = buf[k]; }
      else if (mode === 'min') { v = Infinity; for (let k = 0; k < n; k++) if (buf[k] < v) v = buf[k]; }
      else if (mode === 'range') {
        let lo = Infinity, hi = -Infinity;
        for (let k = 0; k < n; k++) { if (buf[k] < lo) lo = buf[k]; if (buf[k] > hi) hi = buf[k]; }
        v = hi - lo;
      } else {
        let s = 0;
        for (let k = 0; k < n; k++) s += buf[k];
        if (mode === 'sum') v = s;
        else if (mode === 'std') {
          const m = s / n;
          let s2 = 0;
          for (let k = 0; k < n; k++) s2 += (buf[k] - m) * (buf[k] - m);
          v = Math.sqrt(s2 / n);
        } else v = s / n;   // mean, norm_mean
      }
      out.data[i] = v;
    }
    return out;
  }

  /* Montage: lay a stack out as tiles of one bigger image, so a whole group is
     a single picture that every operation above then applies to as a unit --
     which is what "tile them and then work on the tiling" means. */
  function tile(imgs, cols, gap) {
    if (!imgs.length) return mk(1, 1);
    const w = imgs[0].w, h = imgs[0].h;
    const c = Math.max(1, Math.min(cols || Math.ceil(Math.sqrt(imgs.length)), imgs.length));
    const r = Math.ceil(imgs.length / c);
    const g = Math.max(0, gap | 0);
    const out = mk(c * w + (c - 1) * g, r * h + (r - 1) * g);

    // Gaps and any unfilled cells in the last row are painted with the stack's
    // MINIMUM, not 0. Zero sits mid-range on a dB image and would draw the
    // padding as bright blocks that look like data; the floor value reads as
    // background, which is what it is.
    let floor = Infinity;
    imgs.forEach(im => { floor = Math.min(floor, range(im)[0]); });
    if (!isFinite(floor)) floor = 0;
    out.data.fill(floor);

    for (let k = 0; k < imgs.length; k++) {
      const im = conform(imgs[k], w, h);
      // render() flips vertically on the way to the canvas, so rows are laid
      // out bottom-up here in order to READ top-left first -- frame 1 of the
      // montage must be the first chew, not the last.
      const ox = (k % c) * (w + g);
      const oy = (r - 1 - Math.floor(k / c)) * (h + g);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        out.data[(oy + y) * out.w + ox + x] = im.data[y * w + x];
      }
    }
    return out;
  }

  // -----------------------------------------------------------------------
  // 6. Colour: pseudocolouring, plus real colour-space work on the result.
  //
  // The source is single-channel, so RGB->gray has nothing to undo. What IS
  // meaningful is the other direction: apply a colormap (a lookup table), then
  // manipulate the resulting RGB in HSV / LAB / YCbCr.
  // -----------------------------------------------------------------------

  const COLORMAPS = {
    gray: [[0, 0, 0], [255, 255, 255]],
    viridis: [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142],
              [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]],
    magma: [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
            [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]],
    inferno: [[0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85],
              [227, 89, 51], [249, 140, 10], [249, 201, 50], [252, 255, 164]],
    plasma: [[13, 8, 135], [75, 3, 161], [125, 3, 168], [168, 34, 150], [203, 70, 121],
             [229, 107, 93], [248, 148, 65], [253, 195, 40], [240, 249, 33]],
    turbo: [[48, 18, 59], [70, 107, 227], [40, 187, 210], [77, 228, 128], [174, 235, 47],
            [246, 191, 39], [251, 108, 25], [204, 32, 6], [122, 4, 3]],
    hot: [[0, 0, 0], [178, 0, 0], [255, 110, 0], [255, 226, 0], [255, 255, 255]],
    coolwarm: [[59, 76, 192], [123, 157, 240], [193, 210, 240], [242, 203, 183],
               [230, 130, 100], [180, 4, 38]],
    bone: [[0, 0, 0], [58, 58, 80], [122, 138, 138], [199, 213, 199], [255, 255, 255]],
  };

  function colormapRGB(name, t) {
    const cm = COLORMAPS[name] || COLORMAPS.viridis;
    const x = Math.min(1, Math.max(0, t)) * (cm.length - 1);
    const i = Math.min(cm.length - 2, Math.floor(x)), f = x - i;
    const a = cm[i], b = cm[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }

  function rgb2hsv(r, g, b) {
    r /= 255; g /= 255; b /= 255;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
    let h = 0;
    if (d) {
      h = mx === r ? ((g - b) / d + (g < b ? 6 : 0)) : mx === g ? ((b - r) / d + 2) : ((r - g) / d + 4);
      h /= 6;
    }
    return [h, mx ? d / mx : 0, mx];
  }
  function hsv2rgb(h, s, v) {
    const i = Math.floor(h * 6), f = h * 6 - i;
    const p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
    let r, g, b;
    switch (i % 6) {
      case 0: r = v; g = t; b = p; break;
      case 1: r = q; g = v; b = p; break;
      case 2: r = p; g = v; b = t; break;
      case 3: r = p; g = q; b = v; break;
      case 4: r = t; g = p; b = v; break;
      default: r = v; g = p; b = q;
    }
    return [r * 255, g * 255, b * 255];
  }
  function rgb2ycbcr(r, g, b) {
    return [0.299 * r + 0.587 * g + 0.114 * b,
            128 - 0.168736 * r - 0.331264 * g + 0.5 * b,
            128 + 0.5 * r - 0.418688 * g - 0.081312 * b];
  }
  function rgb2lab(r, g, b) {
    const f = c => { c /= 255; return c > 0.04045 ? Math.pow((c + 0.055) / 1.055, 2.4) : c / 12.92; };
    const R = f(r), G = f(g), B = f(b);
    const X = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047;
    const Y = (R * 0.2126 + G * 0.7152 + B * 0.0722);
    const Z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
    const t = v => (v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116);
    const fx = t(X), fy = t(Y), fz = t(Z);
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
  }

  /* Render an image to RGBA. `view` picks what the colour pipeline emits:
     the colormapped RGB itself, or one channel of a converted colour space --
     which is the honest way to show a colour-space conversion when the source
     data has no colour of its own. */
  function render(img, opts) {
    const w = img.w, h = img.h;
    const rgba = new Uint8ClampedArray(w * h * 4);
    const lo = opts.vmin, hi = opts.vmax, span = (hi - lo) || 1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        let t = (img.data[i] - lo) / span;
        if (!isFinite(t)) t = 0;
        t = Math.min(1, Math.max(0, t));
        if (opts.invert) t = 1 - t;
        let [r, g, b] = colormapRGB(opts.colormap, t);
        if (opts.hue || opts.sat !== 1 || opts.val !== 1) {
          const [hh, ss, vv] = rgb2hsv(r, g, b);
          const c = hsv2rgb(((hh + (opts.hue || 0) / 360) % 1 + 1) % 1,
                            Math.min(1, ss * opts.sat), Math.min(1, vv * opts.val));
          r = c[0]; g = c[1]; b = c[2];
        }
        if (opts.space && opts.space !== 'rgb') {
          let c;
          if (opts.space === 'hsv') {
            const v = rgb2hsv(r, g, b);
            c = [v[0] * 255, v[1] * 255, v[2] * 255];
          } else if (opts.space === 'ycbcr') c = rgb2ycbcr(r, g, b);
          else if (opts.space === 'lab') {
            const v = rgb2lab(r, g, b);
            c = [v[0] * 2.55, v[1] + 128, v[2] + 128];
          } else if (opts.space === 'gray') {
            const y2 = 0.299 * r + 0.587 * g + 0.114 * b;
            c = [y2, y2, y2];
          }
          if (c) {
            if (opts.channel === 'all') { r = c[0]; g = c[1]; b = c[2]; }
            else {
              const ci = { c0: 0, c1: 1, c2: 2 }[opts.channel] || 0;
              r = g = b = c[ci];
            }
          }
        }
        // Row 0 of the array is the HIGHEST frequency; a spectrogram is read
        // with low frequency at the bottom, so flip vertically on the way out.
        const o = ((h - 1 - y) * w + x) * 4;
        rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 255;
      }
    }
    return new ImageData(rgba, w, h);
  }

  // -----------------------------------------------------------------------

  function applyPipeline(img, steps) {
    let cur = img;
    for (let i = 0; i < steps.length; i++) {
      const s = steps[i];
      if (s.off) continue;
      const op = UNARY.find(o => o.id === s.op);
      if (!op) continue;
      try {
        cur = op.fn(cur, s.params);
      } catch (e) {
        console.error('op failed:', s.op, e);
      }
    }
    return cur;
  }

  global.ImageLabOps = {
    mk: mk, clone: clone, like: like, range: range, norm01: norm01, stats: stats,
    resample: resample, conform: conform, histogram: histogram, otsuThreshold: otsuThreshold,
    UNARY: UNARY, BINARY: BINARY, REDUCERS: REDUCERS, COLORMAPS: COLORMAPS,
    reduce: reduce, tile: tile, render: render, colormapRGB: colormapRGB,
    applyPipeline: applyPipeline, sub: sub,
  };
})(window);
