"use strict";
// Chew Review — client.  All times are VIDEO time (s).  wav_time = video_time - S.offset.

const $ = (q) => document.querySelector(q);
const vid = $("#vid"), cv = $("#tl"), ctx = cv.getContext("2d");
const FRAME = 1 / 30;

let SESSIONS = [];          // list rows from /api/sessions
let S = null;               // current session payload
let R = null;               // review: {base, events:[{id,t,o,st,t0}], notes, done, reviewer}
let SPEC = null, ENV = null;
let specChunks = [];        // offscreen canvases of the spectrogram
let sel = null;             // selected review event id
let view = { t0: 0, span: 10 };
let undoStack = [], redoStack = [];
let loop = null;            // {a, b}
let drag = null;            // {id, startX, moved}
let downOnChew = false;     // the first click of the current (double-)click landed on a reviewed chew
let dirty = false, saveTimer = null;
let hover = null;
let baseRev = -1;           // rev of the review file this tab last loaded / saved (-1 = none on disk)

function localStorageGet(k) { try { return localStorage.getItem("chewreview." + k); } catch { return null; } }
function localStorageSet(k, v) { try { localStorage.setItem("chewreview." + k, v); } catch {} }
// view tab: "review" (edit the review track), "audio" / "video" (compare a detector with the key presses)
const TABS = ["review", "audio", "video"];
let TAB = TABS.includes(localStorageGet("tab")) ? localStorageGet("tab") : "review";
let FEAT = {};               // "<sid>|audio" / "<sid>|video" -> feature list from /api/session/<sid>/features (null while loading)
const featList = () => (S && TAB !== "review" && FEAT[S.sid + "|" + TAB]) || [];
// ---- tracks (timeline lanes): which lanes each tab offers, grouped for the "Tracks ▾" menu; choice remembered per tab
// [id, group, label, shown by default]; feature lanes ("f:<key>") are added from the session's feature list
const TRACKS = {
  review: [["spec", "Contact mic (.wav)", "Contact mic spectrogram", 1], ["wave", "Contact mic (.wav)", "Contact mic waveform", 1], ["hear", "Contact mic (.wav)", "🎧 what you hear", 1],
           ["audio", "Contact mic (.wav)", "Audio chew detector", 1], ["face", "Video", "Jaw + video chews", 1],
           ["labels", "Annotation", "Key presses", 1], ["review", "Annotation", "REVIEW", 1]],
  audio: [["spec", "Contact mic (.wav)", "Contact mic spectrogram", 0], ["wave", "Contact mic (.wav)", "Contact mic waveform", 0], ["hear", "Contact mic (.wav)", "🎧 what you hear", 1],
          ["audio", "Contact mic (.wav)", "Audio chew detector", 1], ["keys", "Annotation", "Key presses", 1], ["match", "Annotation", "Match", 1]],
  video: [["face", "Video", "Jaw + video chews", 1], ["spec", "Contact mic (.wav)", "Contact mic spectrogram", 0], ["wave", "Contact mic (.wav)", "Contact mic waveform", 0],
          ["keys", "Annotation", "Key presses", 1], ["match", "Annotation", "Match", 1]],
};
const trkSaved = (() => { try { const v = JSON.parse(localStorageGet("tracks") || "null"); if (v) return v; } catch {}
  // carry over the old Lanes card choice (review tab)
  try { const o = JSON.parse(localStorageGet("lanes") || "null"); if (o) return { review: { spec: o.spec, wave: o.wave, audio: o.audio, face: o.face, labels: o.labels } }; } catch {}
  return {}; })();
function trackList(tab = TAB) {   // [{id, group, label, def}] for a tab, feature lanes included
  const base = TRACKS[tab].map(([id, group, label, def]) => ({ id, group, label, def: !!def }));
  if (tab === "review") return base;
  const fl = (S && FEAT[S.sid + "|" + tab]) || [];
  const feats = fl.map((f) => ({ id: "f:" + f.key, group: tab === "video" ? "Video" : "Features", label: featShort(f), def: false, f }));
  const pipes = tab === TAB ? pipeLaneList().map((p) => ({ id: "p:" + p.id, group: "Pipeline", label: p.name, def: false, pipe: p })) : [];
  const at = base.findIndex((t) => t.id === (tab === "audio" ? "audio" : "face"));
  return tab === "audio" ? [...base.slice(0, at), ...feats, ...pipes, ...base.slice(at)] : [...pipes, base[0], ...feats, ...base.slice(1)];
}
const trackOn = (id, tab = TAB) => { const v = trkSaved[tab]?.[id]; return v ?? (trackList(tab).find((t) => t.id === id)?.def ?? false); };
function setTrack(id, on, tab = TAB) { (trkSaved[tab] ||= {})[id] = on; localStorageSet("tracks", JSON.stringify(trkSaved)); }

// ------------------------------------------------------------------ helpers
const fmtT = (t) => { if (!isFinite(t)) return "–"; const neg = t < -0.0005, s = Math.abs(t), m = Math.floor(s / 60);
  return `${neg ? "−" : ""}${m}:${(s - m * 60).toFixed(3).padStart(6, "0")}`; };
// displayed time: the Audio tab shows wav (contact-mic) time everywhere, the other tabs video time (internals: video time)
const dispT = (t) => TAB === "audio" && S ? t - S.offset : t;
const fmtD = (t) => fmtT(dispT(t));
const pct = (x) => x == null ? "–" : (100 * x).toFixed(1);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const uid = () => Math.random().toString(36).slice(2, 10);
const TAB_ID = uid();   // names this tab's conflict file if one of its saves is refused (409)
function lowerBound(arr, x) { let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < x) lo = m + 1; else hi = m; } return lo; }
function nearest(arr, t) { if (!arr || !arr.length) return null; const i = lowerBound(arr, t);
  let best = null; for (const j of [i - 1, i]) if (j >= 0 && j < arr.length && (best === null || Math.abs(arr[j] - t) < Math.abs(best - t))) best = arr[j]; return best; }
function f1cls(f) { return f == null ? "" : f >= 0.85 ? "f1good" : f >= 0.65 ? "f1mid" : "f1bad"; }

// one-to-one matching, the same rule as the project's Python scorer (chew_detection/audio/common.py match()):
// all pairs within ±tol (inclusive), taken closest first. With the full-precision times the server now sends, the
// counts equal the Python recompute exactly (no extra float slack: Python adds none either).
function matchCount(pred, ref, tol) {
  const p = [...pred].sort((a, b) => a - b), r = [...ref].sort((a, b) => a - b);
  const pairs = [];
  let lo = 0;
  for (let i = 0; i < p.length; i++) {
    while (lo < r.length && r[lo] < p[i] - tol) lo++;
    for (let j = lo; j < r.length && r[j] <= p[i] + tol; j++) pairs.push([Math.abs(r[j] - p[i]), i, j]);
  }
  pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const up = new Set(), ur = new Set(), pairsOut = [];
  for (const [, i, j] of pairs) if (!up.has(i) && !ur.has(j)) { up.add(i); ur.add(j); pairsOut.push([i, j]); }
  return { tp: up.size, matchedPred: up, matchedRef: ur, pairs: pairsOut, p, r };
}
function prf(pred, ref, tol) {
  const { tp } = matchCount(pred, ref, tol);
  const P = pred.length ? tp / pred.length : 0, Rr = ref.length ? tp / ref.length : 0;
  return { n: pred.length, tp, P, R: Rr, F: P + Rr ? 2 * P * Rr / (P + Rr) : 0 };
}
const tol = () => parseFloat($("#tolSel").value);
const audioName = () => $("#audioModel").value || "ensemble";
const audioPreds = () => (S && (PIPEOV[S.sid + "|audio:" + audioName()] || S.audio_preds[audioName()])) || [];
// comparisons with video chews use only the span the video covers ([max(0, offset), min(video end, offset + wav length)],
// as chew_detection/video/run_detect_all.py scores); audio vs key presses use the whole wav
const clipV = (a) => { const sp = S && S.video_span; return sp ? a.filter((t) => t >= sp[0] && t <= sp[1]) : a; };
const reviewTimes = () => R ? R.events.map((e) => e.t) : [];
// ---- methods: the audio method (shared selector) and the video method (variants of the face detector)
const AM_DESC = { ensemble: "average of the CNN and DSP detectors (best overall)", cnn: "convolutional network on the log-mel spectrogram (out-of-fold)",
  dsp: "hand-tuned band-energy peak picking", rules: "hand-built interpretable rules + tempo, from the label analysis (held out)" };
const AM_CURVE = { ensemble: "avg score", cnn: "CNN score", dsp: "detection fn", rules: "evidence r" };
const MCURVE = {};          // "<sid>|<method>" -> {arr} | {stems} | null (loading): each audio method's own detection function
async function loadMethodCurve() {
  if (!S) return; const m = audioName(), k = S.sid + "|" + m; if (k in MCURVE) return;
  MCURVE[k] = null;
  try {
    const r = await fetch(`/api/session/${S.sid}/pipeline`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: m, params: {}, lanes: true }) });
    const j = await r.json().catch(() => ({ ok: false, error: `server error ${r.status}` })); if (!j.ok) { MCURVE[k] = { err: j.error }; return; }
    const want = { dsp: "median", rules: "cand", ensemble: "avg", cnn: "avg" }[m], ln = (j.result.lanes || []).find((x) => x.id === want);
    if (!ln) { MCURVE[k] = { err: "no curve" }; return; }
    if (ln.kind === "stems") MCURVE[k] = { stems: ln };
    else { const v = f16(ln.v); const smp = []; for (let i = 0; i < v.length; i += Math.max(1, Math.floor(v.length / 4000))) if (isFinite(v[i])) smp.push(v[i]); smp.sort((a, b) => a - b);
      const lo = m === "dsp" ? smp[Math.floor(0.01 * (smp.length - 1))] : 0, hi = m === "dsp" ? smp[Math.floor(0.995 * (smp.length - 1))] : 1;
      MCURVE[k] = { arr: { t0: ln.t0, dt: ln.dt, v, lo, hi: hi > lo ? hi : lo + 1 }, hline: ln.hline }; }
  } catch (e) { MCURVE[k] = { err: String(e) }; }
  draw();
}
function drawMethodCurve(l, col) {   // the audio lane's curve = the selected method's own detection function
  const c = S && MCURVE[S.sid + "|" + audioName()];
  if (!c || c.err) { if (audioName() === "cnn" || audioName() === "ensemble" || !c) drawCurve(S.audio_score, l, col + (c ? "" : "55"), { fill: true }); return; }
  if (c.arr) { drawCurve(c.arr, l, col, { lo: c.arr.lo, hi: c.arr.hi, fill: true }); return; }
  const st = c.stems, hi = Math.max(1, ...st.r.slice(0, 3000)); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
  const a = lowerBound(st.t, view.t0 - 0.1), b = lowerBound(st.t, view.t0 + view.span + 0.1);
  for (let i = a; i < b; i++) { const x = Math.round(X(st.t[i])) + 0.5; ctx.moveTo(x, l.y + l.h - 2); ctx.lineTo(x, l.y + l.h - 2 - clamp(st.r[i] / hi, 0, 1) * (l.h - 18)); }
  ctx.stroke();
}
const amLabel = (k) => k === "rules" ? "rules (interpretable)" : k;
const audio2 = () => { const v = $("#audio2").value; return v && v !== audioName() && S?.audio_preds[v] ? v : ""; };
let VM = {};                 // sid -> [{key, name, desc, chews, open, jaw}] from /api/session/<sid>/video_methods
const vmKey = () => { const l = S && VM[S.sid]; const v = $("#videoMethod").value; return l && l.some((m) => m.key === v) ? v : "current"; };
const vmLabel = () => (S && VM[S.sid]?.find((m) => m.key === vmKey())?.name) || "current detector";
async function loadVideoMethods() {
  if (!S) return; const sid = S.sid;
  if (!(sid in VM)) {
    VM[sid] = null;
    try { const r = await fetch(`/api/session/${sid}/video_methods`); VM[sid] = r.ok ? (await r.json()).methods : []; } catch (e) { console.error(e); VM[sid] = []; }
  }
  if (S && S.sid === sid) { renderMethods(); applyVideoMethod(); }
}
function applyVideoMethod() {   // the chosen variant replaces the video chews / open peaks / jaw wave everywhere
  if (!S) return;
  if (!S._v0) S._v0 = { chews: S.video_chews, open: S.video_open, jaw: S.jaw };
  const m = (VM[S.sid] || []).find((x) => x.key === vmKey());
  const ov = PIPEOV[S.sid + "|video:" + vmKey()];
  if (ov) { S.video_chews = ov; S.video_open = m && m.key !== "current" ? m.open : S._v0.open; S.jaw = m && m.key !== "current" && S._v0.jaw ? { ...S._v0.jaw, v: m.jaw.v } : S._v0.jaw; }
  else if (m && m.key !== "current") { S.video_chews = m.chews; S.video_open = m.open; S.jaw = S._v0.jaw ? { ...S._v0.jaw, v: m.jaw.v } : { ...m.jaw }; }
  else { S.video_chews = S._v0.chews; S.video_open = S._v0.open; S.jaw = S._v0.jaw; }
  CMP = null; renderMethods(); renderScores(); resizeCanvas();
}
function renderMethods() {
  if (!S) return;
  const T = tol(), f1 = (arr) => arr && arr.length && S.labels.length ? pct(prf(arr, S.labels, T).F) : "–";
  const am = audioName(); $("#audioModel").title = `${amLabel(am)}: ${AM_DESC[am] || ""}`;
  const chip = (w) => pipeModified(w) ? ` <span class="modChip" data-pipereset="${w}" title="pipeline steps changed: these chews are used everywhere; click to reset">⚙ modified ✕</span>` : "";
  $("#amF1").innerHTML = "F1 " + f1(audioPreds()) + chip("audio");
  $("#amF1").className = "mono small " + f1cls(audioPreds().length ? prf(audioPreds(), S.labels, T).F : null);
  const a2 = $("#audio2"), prev = a2.value;
  a2.innerHTML = `<option value="">none</option>` + Object.keys(S.audio_preds).filter((k) => k !== am).map((k) => `<option value="${k}">${amLabel(k)}</option>`).join("");
  a2.value = [...a2.options].some((o) => o.value === prev) ? prev : "";
  $("#a2F1").textContent = audio2() ? "F1 " + f1(S.audio_preds[audio2()]) : "";
  const vs = $("#videoMethod"), list = VM[S.sid];
  const want = localStorageGet("videoMethod") || "current";
  if (!S.has_face) { vs.innerHTML = `<option value="current">no face-model output</option>`; vs.disabled = true; $("#vmF1").textContent = ""; return; }
  vs.disabled = false;
  if (list === undefined || list === null) { vs.innerHTML = `<option value="current">current detector (loading variants…)</option>`; }
  else if (!list.length) { vs.innerHTML = `<option value="current">current detector</option>`; }
  else if (vs.options.length !== list.length || vs.dataset.sid !== S.sid) { vs.innerHTML = list.map((m) => `<option value="${m.key}">${m.name}</option>`).join(""); vs.dataset.sid = S.sid; }
  vs.value = [...vs.options].some((o) => o.value === want) ? want : "current";
  const m = (list || []).find((x) => x.key === vs.value);
  vs.title = `${m ? m.name : "current detector"}: ${m ? m.desc : "chin-to-nose distance + jawOpen, fused"}`;
  const vc = clipV(S.video_chews), vl = clipV(S.labels);
  $("#vmF1").innerHTML = "F1 " + (vc.length && vl.length ? pct(prf(vc, vl, T).F) : "–") + chip("video");
  $("#vmF1").className = "mono small " + f1cls(vc.length && vl.length ? prf(vc, vl, T).F : null);
}

// ------------------------------------------------------------------ session list
async function loadSessions() {
  SESSIONS = await (await fetch("/api/sessions")).json();
  const sel_ = $("#sessSelect"); sel_.innerHTML = "";
  for (const s of SESSIONS) {
    const o = document.createElement("option"); o.value = s.sid;
    const rv = s.review ? (s.review.done ? " ✓" : " ✎") : "";
    o.textContent = `${s.sid}${rv}${s.has_video ? "" : " (no video)"}`; sel_.appendChild(o);
  }
  renderSessTable();
}
let sessSort = { key: "sid", dir: 1 };
let sessView = "all";
function renderLostTable(rows) {   // second tab of the Sessions pop-up
  const L = (s) => s.scores?.lost, sh = (n, d) => d ? n / d : -1;
  const val = (s, k) => { const l = L(s) || {}; return { sid: [parseInt(s.pid.slice(1)), s.food], lostf: l.frames ?? -1, lkeys: l.keys ?? -1, lcur: sh(l.cur, l.keys), llf: l.lf == null ? -1 : sh(l.lf, l.keys), laud: l.audio == null ? -1 : sh(l.audio, l.keys) }[k]; };
  if (!(["sid", "lostf", "lkeys", "lcur", "llf", "laud"].includes(sessSort.key))) sessSort = { key: "lostf", dir: -1 };
  rows = rows.filter((s) => L(s));
  rows.sort((a, b) => { const x = val(a, sessSort.key), y = val(b, sessSort.key); const c = Array.isArray(x) ? (x[0] - y[0] || x[1].localeCompare(y[1])) : x - y; return c * sessSort.dir; });
  const arrow = (k) => sessSort.key === k ? (sessSort.dir > 0 ? " ▲" : " ▼") : "", th = (k, l, tip, ex = "") => `<th data-k="${k}" title="${tip}" ${ex}>${l}${arrow(k)}</th>`;
  let html = `<tr>${th("sid", "session", "", 'rowspan="2"')}${th("lostf", "full face<br>lost", "share of video frames where the full-face model found no face", 'rowspan="2"')}${th("lkeys", "key presses in<br>lost stretches", "chews the annotator marked while the face was lost (of all key presses within the video)", 'rowspan="2"')}<th colspan="3" class="grp" title="of the key presses in lost stretches, how many each detector finds within ±0.15 s">of those, found by</th></tr>` +
    `<tr>${th("lcur", "current video model", "needs the whole face, so this is about 0")}${th("llf", "lower-face tracker", "mouth + chin motion; – = not run on this session")}${th("laud", "audio model", "contact mic ensemble: does not depend on the camera")}</tr>`;
  const cell = (n, d) => n == null ? '<span class="muted">–</span>' : !d ? '<span class="muted">n/a</span>' : `<span class="${f1cls(n / d)}">${n} (${Math.round(100 * n / d)} %)</span>`;
  for (const s of rows) { const l = L(s);
    html += `<tr data-sid="${s.sid}" class="${S && S.sid === s.sid ? "current" : ""}"><td>${s.sid}</td><td class="${l.frames > 0.2 ? "f1bad" : ""}">${pct(l.frames)}%</td><td>${l.keys} of ${l.keys_all}</td><td>${cell(l.cur, l.keys)}</td><td>${cell(l.lf, l.keys)}</td><td>${cell(l.audio, l.keys)}</td></tr>`; }
  $("#sessTable").innerHTML = html;
}
function renderSessTable() {
  const q = ($("#sessFilter").value || "").toLowerCase().trim();
  const rows = SESSIONS.filter((s) => {
    if (!q) return true;
    if (q === "todo") return !(s.review && s.review.done);
    if (q === "done") return s.review && s.review.done;
    if (/^p\d+$/.test(q)) return s.pid.toLowerCase() === q;   // "p1" means P1, not P10-P14
    return s.sid.toLowerCase().includes(q);
  });
  document.querySelectorAll("#sessTabs button").forEach((b) => b.classList.toggle("on", b.dataset.sv === sessView)); $("#sessLostNote").hidden = sessView !== "lost";
  if (sessView === "lost") return renderLostTable(rows);
  if (["lostf", "lkeys", "lcur", "llf", "laud"].includes(sessSort.key)) sessSort = { key: "sid", dir: 1 };
  const val = (s, k) => ({
    sid: [parseInt(s.pid.slice(1)), s.food], video: s.scores?.video?.f1 ?? -1, vlf: s.scores?.video_lf?.f1 ?? -1, audio: s.scores?.audio?.f1 ?? -1,
    agree: s.scores?.agree?.f1 ?? -1, face: s.face_found ?? -1, lface: s.lower_face_found ?? -1, labels: s.scores?.n_labels ?? 0, z: syncRank(s),
    review: s.review ? (s.review.done ? 2 : 1) + s.review.accepted / Math.max(1, s.review.n) : 0 }[k]);
  rows.sort((a, b) => { const x = val(a, sessSort.key), y = val(b, sessSort.key);
    const c = Array.isArray(x) ? (x[0] - y[0] || x[1].localeCompare(y[1])) : x - y; return c * sessSort.dir; });
  const h = [["sid", "session", ""], ["labels", "key presses", "number of chews the annotator marked by pressing a key (the P#_food.txt label file) — not model output"],
    ["video", "", "current video detector (needs the whole face, eyes to chin): how well its chews match the key presses, ±0.15 s, 0–100"],
    ["vlf", "", "lower-face tracker (mouth + chin motion, works with eyes/forehead out of frame): how well its chews match the key presses. – = not run on this session yet"],
    ["audio", "audio model F1", "how well the contact-mic chew detector (ensemble) matches the key presses, ±0.15 s"],
    ["agree", "video ↔ audio", "how well the two models match each other (no key presses involved)"],
    ["face", "full face %", "share of video frames where the face model found the whole face (eyes to chin). Red under 80 %: the video model is blind for the rest"],
    ["lface", "lower face %", "share of video frames where the mouth-and-chin tracker outputs a signal. It is near 100 % even when it is on the wrong thing, so judge it by its F1. – = tracker not run on this session yet"],
    ["z", "sync", "how trustworthy the video ↔ audio time offset is"], ["review", "review", "review progress"]];
  const arrow = (k) => sessSort.key === k ? (sessSort.dir > 0 ? " ▲" : " ▼") : "", tipOf = Object.fromEntries(h.map(([k, , tip]) => [k, tip]));
  const th = (k, l, extra = "") => `<th data-k="${k}" title="${tipOf[k] || ""}" ${extra}>${l}${arrow(k)}</th>`;
  // two header rows: group names on top, the columns of each group below
  let html = `<tr>${th("sid", "session", 'rowspan="2"')}${th("labels", "key<br>presses", 'rowspan="2"')}<th colspan="2" class="grp" title="F1 against the key presses, ±0.15 s">video model F1</th>${th("audio", "audio<br>model F1", 'rowspan="2"')}${th("agree", "video ↔<br>audio", 'rowspan="2"')}<th colspan="2" class="grp" title="share of video frames each tracker has a signal for">frames tracked</th>${th("z", "sync", 'rowspan="2"')}${th("review", "review", 'rowspan="2"')}</tr>` +
    `<tr>${th("video", "full face")}${th("vlf", "lower face")}${th("face", "full face")}${th("lface", "lower face")}</tr>`;
  for (const s of rows) {
    const sc = s.scores || {};
    const f = (o) => o ? `<span class="${f1cls(o.f1)}">${pct(o.f1)}</span>` : "–";
    const rv = !s.review ? "" : s.review.error ? `⚠ ${s.review.error}` : `${s.review.done ? "✓ done" : "in progress"} · ${s.review.accepted}/${s.review.n}`;
    html += `<tr data-sid="${s.sid}" class="${S && S.sid === s.sid ? "current" : ""}"><td>${s.sid}${s.has_video ? "" : ' <span class="muted">(no video)</span>'}</td>
      <td>${sc.n_labels ?? "–"}</td><td>${f(sc.video)}</td><td>${sc.video_lf ? f(sc.video_lf) : '<span class="muted">–</span>'}</td><td>${f(sc.audio)}</td><td>${f(sc.agree)}</td><td class="${s.face_found != null && s.face_found < 0.8 ? "f1bad" : ""}">${s.face_found == null ? "–" : pct(s.face_found) + "%"}</td><td>${s.lower_face_found == null ? '<span class="muted">–</span>' : pct(s.lower_face_found) + "%"}</td>
      <td class="${!s.offset_known ? "muted" : syncRank(s) < 2 ? "f1bad" : syncRank(s) < 3 ? "f1mid" : ""}" title="${(s.sync || "") + (s.tap ? " · " + s.tap : "")}">${s.offset_known ? (s.sync || "?").replace("_", " ") : "n/a"}</td><td>${rv}</td></tr>`;
  }
  $("#sessTable").innerHTML = html;
}

// sync trust: 3 verified (audio, or video chews agree with the audio estimate), 2 recovered from video, 1 unverified, 0 none
function syncRank(s) {
  if (!s.offset_known) return 0;
  return ["confirmed", "supported", "corrected_audio", "corrected_tap", "auto_reliable"].includes(s.sync) ? 3 : s.sync === "corrected_video" ? 2 : 1;
}

// ------------------------------------------------------------------ open a session
let openTok = 0, restore = null;   // restore: {R, dirty} of the shown session while a load is in flight
async function openSession(sid) {
  clearTimeout(saveTimer);
  let ok = await saveChain;     // every queued save / reset of the old session has landed
  // keep saving until clean: an edit made while a save was in flight would otherwise be dropped
  while (dirty && R && S) { ok = await saveNow(); if (!ok) break; }
  if (dirty && ok === false && S &&
      !confirm("Saving this session's review failed. Switch anyway? (If another tab changed it, this tab's edits are kept in reviews/history/<session>-conflict-*.json; otherwise they are lost.)")) {
    $("#sessSelect").value = S.sid; history.replaceState(null, "", "#" + S.sid); return;
  }
  if (!restore) restore = { R, dirty };   // what S had before the first of any overlapping loads
  const tok = ++openTok;
  R = null; dirty = false; editSeq++;   // no edits while the next session loads
  $("#sessModal").hidden = true;
  $("#sessSelect").value = sid;
  let d, rv, spec, env;
  try {
    const ck = (r) => { if (!r.ok) throw new Error(`${r.url}: ${r.status}`); return r; };
    [d, rv, spec, env] = await Promise.all([
      fetch(`/api/session/${sid}`).then(ck).then((r) => r.json()),
      fetch(`/api/review/${sid}`).then(ck).then((r) => r.json()),
      fetch(`/api/session/${sid}/spectrogram`).then(ck).then((r) => r.arrayBuffer()),
      fetch(`/api/session/${sid}/envelope?band=${waveBand()}`).then(ck).then((r) => r.arrayBuffer()),
    ]);
  } catch (e) {
    console.error(e);
    if (tok === openTok) {               // stay on the old session, as it was
      R = restore.R; dirty = restore.dirty; restore = null; if (S) { $("#sessSelect").value = S.sid; history.replaceState(null, "", "#" + S.sid); }
      setSaveState("err", `could not load ${sid}`); refreshReviewUI(); draw();
    }
    return;
  }
  if (tok !== openTok) return;          // a later openSession() superseded this one
  restore = null;
  history.replaceState(null, "", "#" + sid);
  clearTimeout(saveTimer);
  S = d; R = rv; baseRev = rv ? (rv.rev ?? 0) : -1; SPEC = new Uint8Array(spec); ENV = new Uint8Array(env);
  sel = null; hover = null; undoStack = []; redoStack = []; loop = null; kindPending = null; dirty = false; CMP = null; cmpCur = null; cmpSel = null;
  buildSpecChunks();
  // audio model selector
  const am = $("#audioModel"), prev = am.value; am.innerHTML = "";
  for (const k of Object.keys(S.audio_preds)) { const o = document.createElement("option"); o.value = k; o.textContent = k === "rules" ? "rules (interpretable)" : k; am.appendChild(o); }
  S.labelCat = new Map((S.label_cats || []).map((c, i) => [S.labels[i], c]).filter(([, c]) => c));   // key-press time -> {cat, reason}
  if ([...am.options].some((o) => o.value === prev)) am.value = prev;
  else if (S.audio_preds.ensemble) am.value = "ensemble";
  // media
  const kind = $("#vidKind").value === "annotated" && S.has_annotated ? "annotated" : "original";
  $("#noVideo").hidden = S.has_video; vid.hidden = !S.has_video;
  vid.pause(); mic.pause();   // removing src does not stop the old video (round 13)
  if (S.has_video) vid.src = `/media/video/${sid}?kind=${kind}`; else { vid.removeAttribute("src"); vid.load(); }
  micUrl = mic.src = `/media/audio/${sid}`; updatePlayBtn();
  view = { t0: Math.max(tMin(), (S.labels[0] ?? 0) - 2), span: 10 };
  $("#sessInfo").textContent = `${S.labels.length} key presses`;
  $("#sessInfo").title = `${S.pid} ${S.food}: the annotator marked ${S.labels.length} chews by key press · the video model found ${S.video_chews.length} · the video starts ${Math.abs(S.offset).toFixed(3)} s ${S.offset >= 0 ? "before" : "after"} the contact-mic audio (offset used to line them up)`;
  $("#offsetNote").innerHTML = S.sync === "no_overlap" ? "ⓘ the video and the contact-mic audio of this session are different takes (they do not overlap in time): reviewed as audio only."
    : !S.has_video ? "ⓘ audio-only session (no usable video): the video↔audio offset is not used."
    : !S.offset_known ? "⚠ no video↔audio offset for this session (assumed 0)."
    : S.sync === "ambiguous" || S.sync === "auto_unreliable" ? `⚠ video↔audio sync unverified (${S.sync.replace("_", " ")}): labels/audio may be shifted.`
    : S.sync === "corrected_video" ? "ⓘ sync recovered from the video chews (audio cross-correlation failed): video-vs-label scores here are optimistic." : "";
  const off0 = R ? (R.offset_first ?? R.offset) : null;
  if (typeof off0 === "number" && Math.abs(off0 - S.offset) > 0.001)
    $("#offsetNote").innerHTML += `<br>⚠ this review was started with offset ${off0.toFixed(3)} s; the current offset is ${S.offset.toFixed(3)} s. Reviewed chews keep their video times (export uses the current offset); labels / audio are now drawn ${((S.offset - off0) * 1000).toFixed(0)} ms later than when it was started.`;
  $("#reviewer").value = localStorageGet("reviewer") || (R && R.reviewer) || "";
  $("#notes").value = (R && R.notes) || ""; $("#doneChk").checked = !!(R && R.done);
  $("#expCsv").href = `/api/review/${sid}/export?fmt=csv`; $("#expTxt").href = `/api/review/${sid}/export?fmt=txt`;
  setSaveState(R ? "ok" : "none");
  if (hasVid()) vid.currentTime = view.t0 + 1;
  else micSeek(view.t0 + 1);
  CHIN = null; CUES = null;
  fetch(`/api/session/${sid}/chin`).then((r) => r.ok ? r.json() : null).then((j) => { if (j && S && S.sid === sid) CHIN = { sid, ...j }; }).catch(() => {});
  if (!navigator.userActivation || navigator.userActivation.hasBeenActive) {   // autoplay: start the session playing
    const el = hasVid() ? vid : mic;
    el.addEventListener("canplay", () => { if (S && S.sid === sid && !playing()) togglePlay(); }, { once: true });
  }
  S._v0 = null; PIPE = null; loadVideoMethods(); loadCands(); hearReset(); loadPipeline(); loadMethodCurve();
  if (TAB !== "review") { loadFeatures(); }
  resizeCanvas(); refreshReviewUI(); renderSessTable(); draw();
}

function buildSpecChunks() {
  specChunks = [];
  if (!SPEC || !SPEC.length) return;
  const N = SPEC.length / 64, CW = 4096;
  const lut = colormap();
  for (let c0 = 0; c0 < N; c0 += CW) {
    const w = Math.min(CW, N - c0), oc = document.createElement("canvas"); oc.width = w; oc.height = 64;
    const g = oc.getContext("2d"), im = g.createImageData(w, 64);
    for (let x = 0; x < w; x++) for (let b = 0; b < 64; b++) {
      const v = SPEC[(c0 + x) * 64 + b], k = ((63 - b) * w + x) * 4;
      im.data[k] = lut[v * 3]; im.data[k + 1] = lut[v * 3 + 1]; im.data[k + 2] = lut[v * 3 + 2]; im.data[k + 3] = 255;
    }
    g.putImageData(im, 0, 0); specChunks.push({ c0, w, canvas: oc });
  }
}
function colormap() { // magma-like
  const stops = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 253, 191]];
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) { const x = i / 255 * (stops.length - 1), a = Math.floor(x), f = x - a, b = Math.min(a + 1, stops.length - 1);
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = stops[a][c] + (stops[b][c] - stops[a][c]) * f; }
  return lut;
}

// ------------------------------------------------------------------ audio: contact mic in sync with video
const mic = new Audio(); mic.preload = "auto";
// no pitch-preserving time-stretch: it delays the mic by ~25 ms (media time) at 0.25x-2x, i.e. ~100 ms of
// wall time at 0.25x (round 13). Slowed audio drops in pitch instead, like slow-motion tape.
mic.preservesPitch = false; vid.preservesPitch = false;
let actx = null, gainNode = null;
let analyser = null, micNode = null, hearNodes = [], micUrl = "";
// mic element -> [hear filter: live band-pass] -> gain (volume slider) -> analyser (visualizer) -> speakers
function ensureAudioGraph() {
  if (actx) return;
  try { actx = new AudioContext(); micNode = actx.createMediaElementSource(mic); mic.volume = 1; gainNode = actx.createGain();   // the gain node now carries the slider value (round 14)
    analyser = actx.createAnalyser(); analyser.fftSize = 8192; analyser.smoothingTimeConstant = 0;
    gainNode.connect(analyser).connect(actx.destination); wireHear(); applyVolumes(); } catch (e) { console.warn(e); }
}
function wireHear() {   // (re)connect the live band-pass for the "low" / "crack" hear modes (A side only)
  if (!actx || !micNode) return;
  try { micNode.disconnect(); } catch {}
  hearNodes.forEach((n) => { try { n.disconnect(); } catch {} }); hearNodes = [];
  const band = hearAudible() === "low" ? [30, 250] : hearAudible() === "crack" ? [1000, 7900] : null;
  if (!band) { micNode.connect(gainNode); return; }
  const mk = (type, f) => { const b = actx.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = 0.707; return b; };
  hearNodes = [mk("highpass", band[0]), mk("highpass", band[0]), mk("lowpass", band[1]), mk("lowpass", band[1])];
  let n = micNode; for (const h of hearNodes) { n.connect(h); n = h; } n.connect(gainNode);
}
function setMicUrl(url) {   // swap the contact-mic source (processed "hear" audio) without losing the place
  if (!S || micUrl === url) return;
  const t = now(), p = playing(); micUrl = url; mic.src = url;
  mic.addEventListener("loadedmetadata", () => { if (!S) return; if (hasVid()) syncMic(); else { micSeek(t); if (p) mic.play().catch(() => {}); } updatePlayBtn(); }, { once: true });
}
function applyVolumes() {
  const g = parseFloat($("#volMic").value); $("#micGain").textContent = g + "×";
  if (gainNode) gainNode.gain.value = g; else mic.volume = Math.min(1, g / 4);
  vid.volume = parseFloat($("#volVideo").value); vid.muted = vid.volume === 0 || TAB === "audio";   // audio tab: no video, no video mic
}
// "now" = video clock if there is a video, else the mic clock
const hasVid = () => S && S.has_video && TAB !== "audio";   // Audio tab: no video, the contact mic is the clock
const tMin = () => hasVid() || !S ? 0 : Math.min(0, S.offset);   // earliest reachable time (wav 0 can be before video 0)
const now = () => hasVid() ? vid.currentTime : mic.currentTime + (S ? S.offset : 0);
const playing = () => hasVid() ? !vid.paused : !mic.paused;
function micSeek(tVideo) { const w = tVideo - S.offset; if (isFinite(w)) mic.currentTime = Math.max(0, w); }
function syncMic(tol = 0.03) {
  if (!S || !hasVid()) return;
  const want = vid.currentTime - S.offset;
  mic.playbackRate = vid.playbackRate;
  if (want < 0 || (mic.duration && want > mic.duration)) { if (!mic.paused) mic.pause(); return; }
  if (!vid.paused) {
    if (mic.paused) { mic.currentTime = want; mic.play().catch(() => {}); }
    else if (Math.abs(mic.currentTime - want) > tol) mic.currentTime = want;   // 60 ms let a ~50 ms start lead persist (round 12)
  } else { if (!mic.paused) mic.pause(); if (Math.abs(mic.currentTime - want) > 0.02) mic.currentTime = want; }
}
function togglePlay() {
  ensureAudioGraph(); if (actx && actx.state === "suspended") actx.resume();
  if (hasVid()) { if (vid.paused) vid.play().catch(() => {}); else vid.pause(); }   // a quick play-then-pause rejects play()
  else { if (mic.paused) mic.play().catch(() => {}); else mic.pause(); }
}
function seek(t) {
  if (!S) return; t = clamp(t, tMin(), duration());
  if (loop && (t < loop.a - 0.01 || t > loop.b + 0.01)) loop = null;   // leaving the loop cancels it
  if (hasVid()) vid.currentTime = t; else micSeek(t);
  syncMic(); ensureVisible(t); draw();
}
const duration = () => (hasVid() && isFinite(vid.duration) ? vid.duration : S ? S.duration : 1);
function ensureVisible(t, frac = 0.3) {
  if (t < view.t0 || t > view.t0 + view.span) view.t0 = Math.max(tMin(), t - view.span * frac);
}
// after a play / seek / rate change the video clock takes a few hundred ms to settle: re-sync once more then,
// with a tight tolerance, so the mic does not stay up to 30 ms off until the next seek (round 13)
let settleTimers = [];
function settleSync() { settleTimers.forEach(clearTimeout); settleTimers = [350, 900].map((ms) => setTimeout(() => syncMic(0.012), ms)); }
["play", "playing", "pause", "seeked", "ratechange"].forEach((ev) => vid.addEventListener(ev, () => { syncMic(); updatePlayBtn(); if (ev !== "pause") settleSync(); }));
mic.addEventListener("play", updatePlayBtn); mic.addEventListener("pause", updatePlayBtn);
function updatePlayBtn() { $("#btnPlay").textContent = playing() ? "❚❚" : "▶"; }

// ------------------------------------------------------------------ review model
function snapshot() { return JSON.stringify([R.events, R.decisions || {}]); }
function restoreSnap(j) { const v = JSON.parse(j); R.events = v[0]; R.decisions = v[1]; }
function pushUndo() { undoStack.push(snapshot()); if (undoStack.length > 300) undoStack.shift(); redoStack = []; }
function undo() { if (!undoStack.length) return; redoStack.push(snapshot()); restoreSnap(undoStack.pop()); changed(); }
function redo() { if (!redoStack.length) return; undoStack.push(snapshot()); restoreSnap(redoStack.pop()); changed(); }
function sortEvents() { R.events.sort((a, b) => a.t - b.t); }
function changed() { if (R && !$("#reviewer").value.trim() && !askedInitials) { askedInitials = true; askInitials(false); }
  sortEvents(); dirty = true; editSeq++; setSaveState("dirty"); clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 1200); refreshReviewUI(); draw(); }
const selEvent = () => R && sel ? R.events.find((e) => e.id === sel) : null;

// Reviewer initials: every logged change is attributed to them (reviews/log/<session>__<initials>.jsonl).
function askInitials(always) {
  let v = $("#reviewer").value.trim();
  if (always || !v) v = (prompt("Your initials (saved with every change you make to this review):", v || localStorageGet("reviewer") || "") || "").trim();
  if (!v) return false;
  $("#reviewer").value = v; localStorageSet("reviewer", v); return true;
}
function beginReview(base) {   // every Start review button goes through here
  if (!S || R) return;
  if (!askInitials(true)) { flash("review not started: initials are needed", "#ff6b6b"); return; }
  startReview(base);
}
let askedInitials = false;
function startReview(base) {
  const T = tol(), auto = $("#autoAccept").checked;
  const V = S.video_chews, A = audioPreds(), L = S.labels;
  let ev = [];
  const confirmedBy = (t, srcs) => srcs.some((arr) => { const n = nearest(arr, t); return n !== null && Math.abs(n - t) <= T; });
  if (base === "union") {
    const m = matchCount(V, A, T);   // pred = video, ref = audio
    for (const [i, j] of m.pairs) ev.push({ t: m.r[j], o: "both", st: "a", t0: m.r[j] });   // audio time is closer to the sound
    m.p.forEach((t, i) => { if (!m.matchedPred.has(i)) ev.push({ t, o: "video", st: auto && confirmedBy(t, [L]) ? "a" : "p", t0: t }); });
    m.r.forEach((t, j) => { if (!m.matchedRef.has(j)) ev.push({ t, o: "audio", st: auto && confirmedBy(t, [L]) ? "a" : "p", t0: t }); });
  } else if (base === "video") ev = V.map((t) => ({ t, o: "video", st: auto && confirmedBy(t, [A, L]) ? "a" : "p", t0: t }));
  else if (base === "audio") ev = A.map((t) => ({ t, o: "audio", st: auto && confirmedBy(t, [V, L]) ? "a" : "p", t0: t }));
  else if (base === "labels") ev = L.map((t) => ({ t, o: "label", st: auto && confirmedBy(t, [V, A]) ? "a" : "p", t0: t }));
  ev.forEach((e) => (e.id = e.o[0] + Math.round(e.t0 * 1000).toString(36)));   // same id for the same base chew on every machine: independent reviews merge by id
  R = { base: base + (base === "audio" || base === "union" ? ":" + audioName() : "") + ((base === "video" || base === "union") && vmKey() !== "current" ? ":video=" + vmKey() : ""), events: ev, notes: "", done: false,
        reviewer: $("#reviewer").value };
  $("#notes").value = R.notes; $("#doneChk").checked = R.done;   // a reset review must not inherit the old tick / notes (round 16)
  undoStack = []; redoStack = []; changed();
}

function addAt(t, origin = "manual") {
  if (!R) return; pushUndo();
  const e = { id: uid(), t, o: origin, st: "a", t0: null, c: 1 }; R.events.push(e); sel = e.id; changed();
}
function del() {
  const e = selEvent(); if (!e) return; pushUndo();
  const i = R.events.indexOf(e); R.events.splice(i, 1);
  sel = R.events[Math.min(i, R.events.length - 1)]?.id ?? null; changed();
}
function moveTo(t) { const e = selEvent(); if (!e) return; pushUndo(); e.t = t; e.st = "a"; changed(); }
function nudge(dt) { const e = selEvent(); if (!e) return; pushUndo(); e.t = clamp(e.t + dt, 0, duration()); changed(); seek(e.t); }
function snapTo(arr, maxD = 0.3) {
  const e = selEvent(); if (!e) return; const n = nearest(arr, e.t);
  if (n === null || Math.abs(n - e.t) > maxD) { flash("nothing within 0.3 s", "#888"); return; }
  pushUndo(); e.t = n; changed(); seek(n);
}
function audioPeaks() {   // local maxima of the audio-model score above 0.2, video time
  const a = S.audio_score; if (!a) return [];
  const out = []; for (let i = 1; i < a.v.length - 1; i++) if (a.v[i] > 0.2 && a.v[i] >= a.v[i - 1] && a.v[i] > a.v[i + 1]) out.push(a.t0 + i * a.dt);
  return out;
}
function accept(goNext = true) {
  const e = selEvent(); if (!e) { if (goNext) gotoPending(1); return; }
  if (e.st !== "a" || !e.c) { pushUndo(); e.st = "a"; e.c = 1; changed(); }   // c = a person looked at this chew
  if (goNext) gotoPending(1);
}
function selectEvent(e, doSeek = true, preroll = 0.6, keepView = false) {
  if (!e) return; sel = e.id;
  if (doSeek) { const t = Math.max(tMin(), e.t - preroll);
    if (loop && (e.t < loop.a || e.t > loop.b)) loop = null;   // selecting a chew outside the loop cancels it (else tick() jumps back)
    if (hasVid()) vid.currentTime = t; else micSeek(t); if (!keepView) view.t0 = Math.max(tMin(), e.t - view.span * 0.4); syncMic(); }
  refreshReviewUI(); draw();
}
function gotoPending(dir) {
  if (!R) return; const t = selEvent()?.t ?? now();
  const mode = $("#stepSel").value;   // which chews N steps through
  const list = R.events.filter(mode === "amber" ? (e) => e.st !== "a" : mode === "green" ? (e) => e.st === "a" && !e.c : (e) => !e.c || e.st !== "a");
  if (!list.length) { flash(mode === "amber" ? "no amber (disagreed) chews left 🎉" : mode === "green" ? "every green (agreed) chew is checked 🎉" : "everything is checked 🎉", "#3ecf8e"); return; }
  const e = dir > 0 ? (list.find((e) => e.t > t + 1e-4) || list[0]) : ([...list].reverse().find((e) => e.t < t - 1e-4) || list[list.length - 1]);
  selectEvent(e); loop = { a: Math.max(tMin(), e.t - 0.75), b: e.t + 0.75 };
  if (hasVid() ? vid.paused : mic.paused) togglePlay();
}
function gotoEvent(dir) {
  if (!R || !R.events.length) return; const t = selEvent()?.t ?? now();
  const e = dir > 0 ? R.events.find((e) => e.t > t + 1e-4) : [...R.events].reverse().find((e) => e.t < t - 1e-4);
  if (e) selectEvent(e, true, 0.3);
}
function gotoMissed() {   // next place where a label / video / audio tick has no reviewed chew within tol
  if (!R) return; const T = tol(), rt = reviewTimes(), p = now();
  // pressed again on the gap it just showed (playhead still 0.6 s before it): continue after that gap
  const t0 = hover && p >= hover.t - 0.7 && p <= hover.t + T ? hover.t + T : p + 0.05;
  const cands = [...S.labels.map((t) => [t, "label"]), ...S.video_chews.map((t) => [t, "video"]), ...audioPreds().map((t) => [t, "audio"])]
    .filter(([t]) => t > t0).sort((a, b) => a[0] - b[0]);
  for (const [t, src] of cands) { const n = nearest(rt, t); if (n === null || Math.abs(n - t) > T) {
    sel = null; seek(Math.max(tMin(), t - 0.6)); view.t0 = Math.max(tMin(), t - view.span * 0.4);
    hover = { t, src }; flash(`gap: ${src} chew without a reviewed chew`, "#f5b942"); refreshReviewUI(); draw(); return; } }
  flash("no more gaps after the playhead", "#3ecf8e");
}

// ------------------------------------------------------------------ save
function setSaveState(s, msg) {
  const el = $("#saveState");
  el.className = "pill " + ({ ok: "ok", dirty: "busy", saving: "busy", err: "err" }[s] || "");
  el.textContent = msg || { ok: "saved", dirty: "unsaved…", saving: "saving…", err: "save failed!", none: "not started" }[s];
  if (msg && /another tab/.test(msg)) { el.textContent = "⚠ changed in another tab "; const b = document.createElement("button"); b.textContent = "Reload"; b.title = "Reload this session from the server (this tab's unsaved edits are kept in reviews/history/*-conflict-*.json)";
    b.onclick = () => { dirty = false; location.reload(); }; el.appendChild(b); }
}
// Saves are serialised (one PUT in flight at a time) and snapshot the session + body when
// they start, so an edit made during a save is never marked clean, and a timer that fires
// after a session switch cannot write one session's data under another's id.
let editSeq = 0, saveChain = Promise.resolve();
function saveNow(opts = {}) {
  if (!R || !S) return saveChain; clearTimeout(saveTimer);
  R.reviewer = $("#reviewer").value; R.notes = $("#notes").value; R.done = $("#doneChk").checked;
  const sid = S.sid, body = JSON.stringify(R), seq = editSeq, snap = R;
  setSaveState("saving");
  saveChain = saveChain.then(async () => {
    try {
      const r = await fetch(`/api/review/${sid}`, { method: "PUT", headers: { "Content-Type": "application/json", "X-Review-Rev": String(baseRev), "X-Tab-Id": TAB_ID }, body, keepalive: !!opts.keepalive && body.length < 60000 });   // browsers cap keepalive bodies at 64 KB
      if (r.status === 409) { if (S && S.sid === sid) setSaveState("err", "changed in another tab — reload"); return false; }
      if (!r.ok) throw new Error(r.status); const j = await r.json(); baseRev = j.rev;
      const row = SESSIONS.find((s) => s.sid === sid);
      if (row) row.review = { n: snap.events.length, accepted: snap.events.filter((e) => e.st === "a").length, done: snap.done };
      if (S && S.sid === sid && editSeq === seq) { dirty = false; setSaveState("ok", "saved " + j.updated.slice(11)); }
      return true;
    } catch (e) { if (S && S.sid === sid) setSaveState("err"); console.error(e); return false; }
  });
  return saveChain;
}
window.addEventListener("beforeunload", (e) => { if (dirty) { saveNow({ keepalive: true }); e.preventDefault(); e.returnValue = ""; } });

// ------------------------------------------------------------------ side panel
function refreshReviewUI() {
  $("#startReview").hidden = !!R; $("#reviewTools").hidden = !R; $("#btnStartTop").hidden = !S || !!R;
  if (R) {
    const n = R.events.length, a = R.events.filter((e) => e.st === "a").length;
    const ck = R.events.filter((e) => e.st === "a" && e.c).length;
    $("#progress").textContent = `${ck}/${n} checked · ${a - ck} green unchecked · ${n - a} amber`; $("#progress").title = `checked = accepted by a person · green unchecked = both models agreed, accepted automatically · amber = only one model fired, pending · base: ${R.base}`;
    const e = selEvent();
    if (e) {
      const i = R.events.indexOf(e) + 1;
      const d = (arr) => { const x = nearest(arr, e.t); return x === null ? "–" : `${((x - e.t) * 1000).toFixed(0).padStart(5)} ms`; };
      $("#selInfo").textContent =
        `chew ${i}/${n}  ${e.st !== "a" ? "• amber: pending (models disagree)" : e.c ? "✓ checked by a person" : "○ green: models agree, not checked yet"}  origin: ${e.o}\n` +
        `video ${fmtT(e.t)}   wav ${fmtT(e.t - S.offset)}${e.t0 != null && Math.abs(e.t0 - e.t) > 1e-3 ? `   moved ${((e.t - e.t0) * 1000).toFixed(0)} ms` : ""}\n` +
        `nearest  label ${d(S.labels)}   video ${d(S.video_chews)}   audio ${d(audioPreds())}`;
    } else $("#selInfo").textContent = "No chew selected — click one on the Review lane, or press N for the next one in the Step-through set.";
  } else $("#progress").textContent = "";
  renderScores();
}
// Key-press timing: how far each key press is from the chew a detector found, and how steady that is.
// Pairs are matched one-to-one within a wide ±0.4 s window (the ±tolerance used for scoring would cut the
// spread off and make every session look consistent).
const LAGW = 0.4;
function lagStats(det, keys) {
  const m = matchCount(det, keys, LAGW); if (m.pairs.length < 20) return { n: m.pairs.length };
  const pts = m.pairs.map(([i, j]) => [m.p[i], m.r[j] - m.p[i]]), d = pts.map((p) => p[1]).sort((a, b) => a - b), n = d.length;
  const q = (p) => d[Math.min(n - 1, Math.floor((n - 1) * p + 0.5))], mean = d.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(d.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)), med = q(0.5);
  const mt = pts.reduce((a, p) => a + p[0], 0) / n; let sxy = 0, sxx = 0;
  for (const [t, o] of pts) { sxy += (t - mt) * (o - mean); sxx += (t - mt) ** 2; }
  const slope = sxx ? sxy / sxx : 0, span = pts.reduce((a, p) => Math.max(a, p[0]), -1e9) - pts.reduce((a, p) => Math.min(a, p[0]), 1e9);
  return { n, med, sd, q25: q(0.25), q75: q(0.75), within: d.filter((x) => Math.abs(x - med) <= 0.1).length / n, slope, driftTotal: slope * span, frac: n / Math.max(1, keys.length) };
}
function lagVerdict(x) {
  if (!x || x.med == null) return ["–", "too few matched pairs to tell"];
  const spread = x.sd < 0.08 ? "consistent" : x.sd < 0.13 ? "moderate spread" : "scattered";
  const bias = Math.abs(x.med) < 0.04 ? "on time" : x.med > 0 ? "keys late" : "keys early";
  const drift = Math.abs(x.driftTotal) > 0.08;
  return [`${bias}, ${spread}${drift ? ", drifts" : ""}`, ""];
}
function renderLag() {
  const el = $("#lagNote"); if (!el) return;
  if (!S || !S.labels.length) { el.innerHTML = ""; return; }
  const ms = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 1000).toFixed(0)}`, K = clipV(S.labels), V = clipV(S.video_chews), A = audioPreds();
  const rows = [["video", "key − video", V.length ? lagStats(V, K) : null], ["audio", "key − audio", A.length ? lagStats(A, S.labels) : null], ["va", "audio − video", V.length && A.length ? lagStats(V, clipV(A)) : null]];
  let h = `<table class="tbl"><tr><th title="matched one-to-one within ±${LAGW * 1000} ms">timing</th><th title="median offset, ms">median</th><th title="standard deviation, ms">SD</th><th title="share of pairs within ±100 ms of the median">±100</th><th title="trend over the session, ms per minute">drift</th><th></th></tr>`;
  for (const [, name, x] of rows) {
    if (!x) continue;
    if (x.med == null) { h += `<tr><td>${name}</td><td colspan="5" class="muted">only ${x.n} pairs</td></tr>`; continue; }
    const cls = x.sd < 0.08 ? "f1good" : x.sd < 0.13 ? "f1mid" : "f1bad";
    h += `<tr title="${x.n} pairs · middle half ${ms(x.q25)}…${ms(x.q75)} ms · total drift ${ms(x.driftTotal)} ms"><td>${name}</td><td>${ms(x.med)}</td><td class="${cls}">${(x.sd * 1000).toFixed(0)}</td><td>${Math.round(x.within * 100)}%</td><td>${ms(x.slope * 60)}</td><td class="small muted">${lagVerdict(x)[0]}</td></tr>`;
  }
  h += "</table>";
  // why: compare the two detectors with each other and with the key presses
  const [v, a, va] = rows.map((r) => r[2]), ok = (x) => x && x.med != null, why = [];
  const ks = [v, a].filter(ok);
  if (ks.length) {
    const med = ks.reduce((s, x) => s + x.med, 0) / ks.length, sd = Math.min(...ks.map((x) => x.sd));
    const same = ok(v) && ok(a) && Math.abs(v.med - a.med) < 0.05, detAgree = ok(va) && va.sd < 0.08;
    if (Math.abs(med) >= 0.04) why.push(same || ks.length === 1
      ? `Key presses are ${med > 0 ? "late" : "early"} by about ${Math.abs(med * 1000).toFixed(0)} ms against ${ks.length === 2 ? "both detectors" : "the detector"}: ${med > 0 ? "the annotator’s reaction time (press after hearing/seeing the chew)" : "the annotator tapping ahead in the chewing rhythm"}.`
      : `The lag differs by detector (video ${ms(v.med)} ms, audio ${ms(a.med)} ms): the two mark different moments of the chew${ok(va) ? ` (audio − video ${ms(va.med)} ms)` : ""}, or the video–audio sync is off by that much.`);
    else why.push("Key presses sit on the detected chews (no systematic lag).");
    if (sd < 0.08) why.push(Math.abs(med) >= 0.04 ? "The lag is steady, so it is a fixed delay: shifting the key presses by the median would line them up; the ± tolerance, not the labels, is what loses matches." : "Timing is steady.");
    else if (detAgree) why.push("The two detectors agree with each other tightly but the key presses scatter around them: the spread comes from the key presses (uneven reaction, tapping the rhythm rather than each chew).");
    else if (sd >= 0.13) why.push("Offsets are scattered about as much as unrelated events would be: key presses and detections are probably not following the same chews here (rhythm tapping, wrong sync, or poor detections). Do not trust the F1 of this session.");
    else why.push("Moderate spread: some presses are a cycle-fraction off; a wider tolerance (±0.25 s) is fairer for this session.");
    const dr = ks.find((x) => Math.abs(x.driftTotal) > 0.08);
    if (dr) why.push(`The offset drifts ${ms(dr.driftTotal)} ms from start to end: ${ok(v) && ok(a) && Math.abs(v.driftTotal - a.driftTotal) > 0.08 ? "only one detector drifts, which points at the video–audio sync (clock drift)" : "the annotator getting faster/slower (fatigue, anticipation) or a clock drift between recordings"}.`);
    const fr = Math.min(...ks.map((x) => x.frac)); if (fr < 0.6) why.push(`Only ${Math.round(fr * 100)} % of key presses have a detection within ±${LAGW * 1000} ms, so the statistics cover part of the session.`);
  }
  el.innerHTML = h + (why.length ? `<div class="small muted" style="margin-top:4px">${why.join(" ")}</div>` : "");
}
let scoreTimer = null;
function renderScores() {
  clearTimeout(scoreTimer);
  scoreTimer = setTimeout(() => {
    if (!S) return;
    const T = tol(), refName = $("#refSel").value;
    const ref = refName === "review" ? reviewTimes() : S.labels;
    const rows = [["labels", "Annotated labels", S.labels, "--label"], ["video", `Video (${vmLabel()})`, S.video_chews, "--video"],
                  ["audio", `Audio model (${audioName()})`, audioPreds(), "--audio"]];
    renderMethods();
    if (R) rows.push(["review", "Reviewed chews", reviewTimes(), "--ok"]);
    let h = "<tr><th>track</th><th>n</th><th>P</th><th>R</th><th>F1</th></tr>";
    for (const [k, name, arr, col] of rows) {
      if (k === refName) { h += `<tr><td><span class="swatch" style="background:var(${col})"></span>${name}</td><td>${arr.length}</td><td colspan="3" class="muted">reference</td></tr>`; continue; }
      if (!ref.length || (!arr.length && k !== "review")) { h += `<tr><td><span class="swatch" style="background:var(${col})"></span>${name}</td><td>${arr.length}</td><td colspan="3" class="muted">n/a</td></tr>`; continue; }
      const s = k === "video" ? prf(clipV(arr), clipV(ref), T) : prf(arr, ref, T);   // video: only where the video exists
      h += `<tr><td><span class="swatch" style="background:var(${col})"></span>${name}</td><td${k === "video" && S.video_span ? ` title="within the video (${fmtT(S.video_span[0])}–${fmtT(S.video_span[1])})"` : ""}>${s.n}</td><td>${pct(s.P)}</td><td>${pct(s.R)}</td><td class="${f1cls(s.F)}"><b>${pct(s.F)}</b></td></tr>`;
    }
    if (S.video_chews.length && audioPreds().length) { const s = prf(clipV(S.video_chews), clipV(audioPreds()), T);
      h += `<tr><td class="muted">video ↔ audio agreement</td><td></td><td></td><td></td><td class="${f1cls(s.F)}">${pct(s.F)}</td></tr>`; }
    $("#scoreTable").innerHTML = h;
    renderLag();
    renderCompare();
  }, 60);
}

// ------------------------------------------------------------------ timeline
const OVERVIEW_H = 30, AXIS_H = 18;
// timeline height: drag the handle above it (double-click = reset); the lanes scale, the video takes the rest
const TL_MIN = 0.6, TL_MAX = 4;
const scaleKey = () => TAB === "review" ? "tlScale" : "tlScale." + TAB;   // each tab remembers its own timeline height
const scaleDefault = () => TAB === "video" ? 0.75 : 1;                      // video tab: keep the picture large
let tlScale = clamp(parseFloat(localStorageGet(scaleKey())) || scaleDefault(), TL_MIN, TL_MAX);
const WAVEBAND = { full: "all frequencies", low: "30–250 Hz (jaw thump)", mid: "250–1000 Hz", high: "above 1 kHz (crunch)" };
const waveBand = () => (localStorageGet("waveBand") in WAVEBAND ? localStorageGet("waveBand") : "full");
const waveGain = () => localStorageGet("waveGain") || "auto", waveTall = () => localStorageGet("waveTall") === "1";
const LANE = {   // lane id -> height (px at scale 1) and short name shown on the lane (meaning: hover / (?) guide)
  spec: [80, "Contact mic · spectrogram"], wave: [46, "Contact mic · sound waveform"], hear: [46, "🎧"], audio: [60, "Audio model"], face: [70, "Jaw"],
  labels: [30, "Key presses"], review: [64, "REVIEW"], keys: [34, "Key presses"], match: [50, "Match"],
};
function layout() {
  const L = [{ k: "overview", h: OVERVIEW_H }, { k: "axis", h: AXIS_H }];
  if (TAB === "review" && trackOn("review")) L.push({ k: "review", id: "review", h: LANE.review[0], name: LANE.review[1] });   // always in view
  for (const tr of trackList()) {
    if (!trackOn(tr.id)) continue;
    if (tr.f) { L.push({ k: "feat", f: tr.f, id: tr.id, h: tr.f.key === "face" ? 20 : 36, name: featShort(tr.f) }); continue; }
    if (tr.pipe) { L.push({ k: "pipe", id: tr.id, h: 40, name: tr.label }); continue; }
    if (tr.id === "hear" && !hearMode()) continue;          // only while a hear filter is on
    if (tr.id === "review") continue;                       // pinned under the axis (above)
    const [h, name] = LANE[tr.id];
    const l = { k: tr.id, id: tr.id, h, name };
    if (TAB !== "review" && (tr.id === "audio" || tr.id === "face")) { l.det = true; l.h = tr.id === "face" ? 100 : 64; }
    if (tr.id === "hear") l.name = hearLaneName();
    if (tr.id === "wave") l.name = `Contact mic · sound waveform · ${WAVEBAND[waveBand()]}`;
    if (tr.id === "audio") l.name = `Audio model’s chews (ticks) + its confidence curve, not sound · ${amLabel(audioName())}${pipeModified("audio") ? " ⚙" : ""} · ${AM_CURVE[audioName()] || "score"}` + (audio2() ? ` ⇄ ${amLabel(audio2())}` : "");
    if (tr.id === "face") l.name = `Jaw · ${vmLabel()}${pipeModified("video") ? " ⚙" : ""}`;
    L.push(l);
  }
  for (const l of L) if (l.name) l.h = Math.round(l.h * tlScale * (l.k === "wave" && waveTall() ? 3.5 : 1));   // signal lanes follow the drag handle
  let y = 0; for (const l of L) { l.y = y; y += l.h + (l.k === "overview" ? 6 : 2); }
  return { lanes: L, H: y };
}
let LAY = { lanes: [], H: 0 };   // filled by resizeCanvas() (layout() needs functions defined further down)
function resizeCanvas() {
  LAY = layout();
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth;
  cv.style.height = LAY.H + "px"; cv.width = Math.round(w * dpr); cv.height = Math.round(LAY.H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw();
}
const W = () => cv.clientWidth;
const X = (t) => (t - view.t0) / view.span * W();
const Tx = (x) => view.t0 + x / W() * view.span;
const lane = (k) => LAY.lanes.find((l) => l.k === k);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

// The waveform lane shows the REAL signed waveform (min..max of the samples per pixel, from /wave), fetched for the
// span in view. Auto gain scales to the typical loud level in view (95th percentile), not the single loudest bang,
// so an occasional knock does not flatten everything else; samples above the lane are drawn amber.
let WAVE = null, waveTimer = null, waveWant = "";
function waveKey() { return [S.sid, waveBand(), view.t0.toFixed(3), view.span.toFixed(3), W()].join("|"); }
function waveRequest() {
  const key = waveKey(); if ((WAVE && WAVE.key === key) || waveWant === key) return;
  waveWant = key; clearTimeout(waveTimer);
  waveTimer = setTimeout(() => { const sid = S.sid, n = W(), t0 = view.t0 - S.offset, t1 = t0 + view.span;
    fetch(`/api/session/${sid}/wave?band=${waveBand()}&t0=${t0}&t1=${t1}&n=${n}`).then((r) => r.ok ? r.arrayBuffer() : null).then((b) => {
      if (!b || !S || S.sid !== sid) return; const v = new Float32Array(b), mags = [];
      for (let i = 0; i < v.length; i += 2) mags.push(Math.max(Math.abs(v[i]), Math.abs(v[i + 1])));
      mags.sort((a, b) => a - b); WAVE = { key, v, p95: mags[Math.floor(mags.length * 0.95)] || 1e-6 }; if (waveKey() === key) draw(); }).catch(() => {}); }, 120);
}
function drawWave(l) {
  const key = waveKey(); waveRequest();
  if (!WAVE || WAVE.key !== key) return false;
  const v = WAVE.v, n = v.length / 2, mid = l.y + l.h / 2, half = l.h / 2 - 2;
  const g = waveGain() === "auto" ? 0.8 / Math.max(WAVE.p95, 1e-6) : (parseFloat(waveGain()) || 1) * 0.5;
  ctx.strokeStyle = "#ffffff18"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, mid + 0.5); ctx.lineTo(W(), mid + 0.5); ctx.stroke();
  let pl = 0, ph = 0;
  for (let px = 0; px < n; px++) {
    let lo = v[2 * px] * g, hi = v[2 * px + 1] * g; const clip = lo < -1 || hi > 1;
    if (px) { lo = Math.min(lo, ph); hi = Math.max(hi, pl); }   // join neighbouring columns into one continuous trace
    pl = v[2 * px] * g; ph = v[2 * px + 1] * g;
    const y0 = mid - clamp(hi, -1, 1) * half, y1 = mid - clamp(lo, -1, 1) * half;
    ctx.fillStyle = clip ? "#f5b942" : "#7fb3d5"; ctx.fillRect(px, y0, 1, Math.max(1.2, y1 - y0));
  }
  ctx.fillStyle = "#cfd6df"; ctx.font = "10px -apple-system, sans-serif"; ctx.textAlign = "right";
  ctx.fillText(waveGain() === "auto" ? "auto scale (typical level, not peaks)" : `×${waveGain()}`, W() - 6, l.y + 12); ctx.textAlign = "left";
  return true;
}
function drawEnv(l, E, color) {   // envelope bytes (100 fps, wav time) as a mirrored waveform
  const w = W(), mid = l.y + l.h / 2; ctx.fillStyle = color;
  // amplification (main waveform lane): a fixed factor, or "auto" = the loudest point in view fills the lane,
  // so zooming into a quiet segment magnifies it
  let g = 1;
  if (E === ENV) {
    if (waveGain() === "auto") { let mx = 1; const i0 = Math.max(0, Math.floor((view.t0 - S.offset) * 100)), i1 = Math.min(E.length, Math.ceil((view.t0 + view.span - S.offset) * 100));
      for (let i = i0; i < i1; i++) if (E[i] > mx) mx = E[i]; g = 255 / mx; } else g = parseFloat(waveGain()) || 1;
  }
  for (let px = 0; px < w; px++) {
    const a = Math.floor((Tx(px) - S.offset) * 100 + 0.5), b = Math.max(a + 1, Math.floor((Tx(px + 1) - S.offset) * 100 + 0.5));   // frame k centred on k/100
    if (b <= 0 || a >= E.length) continue; let m = 0; for (let i = Math.max(0, a); i < Math.min(b, E.length); i++) m = Math.max(m, E[i]);
    const hh = Math.min(1, m / 255 * g) * (l.h / 2 - 2); ctx.fillStyle = m / 255 * g > 1 ? "#f5b942" : color; ctx.fillRect(px, mid - hh, 1, Math.max(1, 2 * hh));   // amber = clipped at this gain
  }
  if (g !== 1) { ctx.fillStyle = "#cfd6df"; ctx.font = "10px -apple-system, sans-serif"; ctx.textAlign = "right"; ctx.fillText(`×${g.toFixed(g < 10 ? 1 : 0)}${waveGain() === "auto" ? " auto" : ""}`, w - 6, l.y + 12); ctx.textAlign = "left"; }
}
function drawTicks(arr, l, color, { top = 0, h = null, w = 1.5 } = {}) {
  if (!arr || !arr.length) return;
  const a = lowerBound(arr, view.t0 - 0.1), b = lowerBound(arr, view.t0 + view.span + 0.1);
  ctx.strokeStyle = color; ctx.lineWidth = w; ctx.beginPath();
  for (let i = a; i < b; i++) { const x = Math.round(X(arr[i])) + 0.5; ctx.moveTo(x, l.y + top); ctx.lineTo(x, l.y + top + (h ?? l.h - top)); }
  ctx.stroke();
}
function drawCurve(sig, l, color, { lo = 0, hi = 1, fill = false } = {}) {
  if (!sig) return;
  const n = sig.v.length, i0 = clamp(Math.floor((view.t0 - sig.t0) / sig.dt) - 1, 0, n), i1 = clamp(Math.ceil((view.t0 + view.span - sig.t0) / sig.dt) + 1, 0, n);
  if (i1 <= i0) return;
  const y = (v) => l.y + l.h - 3 - (clamp(v, lo, hi) - lo) / (hi - lo) * (l.h - 6);
  const step = Math.max(1, Math.floor((i1 - i0) / (W() * 2)));
  ctx.beginPath();
  for (let i = i0; i < i1; i += step) { let v = sig.v[i]; if (step > 1) for (let j = i; j < Math.min(i + step, i1); j++) v = Math.max(v, sig.v[j]);
    const x = X(sig.t0 + i * sig.dt); if (i === i0) ctx.moveTo(x, y(v)); else ctx.lineTo(x, y(v)); }
  if (fill) { ctx.lineTo(X(sig.t0 + (i1 - 1) * sig.dt), l.y + l.h); ctx.lineTo(X(sig.t0 + i0 * sig.dt), l.y + l.h); ctx.closePath(); ctx.fillStyle = color + "40"; ctx.fill(); }
  ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.stroke();
}

function draw() {
  { const b = $("#btnLoopOff"); if (b.hidden !== !loop) b.hidden = !loop; }
  const w = W(); ctx.clearRect(0, 0, w, LAY.H);
  if (!S) return;
  const T = now(), dur = duration();
  const cLabel = css("--label"), cVideo = css("--video"), cAudio = css("--audio"), cBite = css("--bite"), cMuted = css("--muted");
  const C = cmpLive();   // comparison of the current tab (null on Review, or when the tab shows a message instead)
  for (const l of LAY.lanes) {
    if (l.k === "overview") {
      ctx.fillStyle = "#0d1014"; ctx.fillRect(0, l.y, w, l.h);
      const ox = (t) => t / dur * w;
      ctx.fillStyle = "#2b3a4f"; for (const [a, b] of S.bouts) ctx.fillRect(ox(a), l.y, Math.max(1, ox(b) - ox(a)), l.h);
      ctx.fillStyle = cLabel + "55"; for (const t of S.labels) ctx.fillRect(ox(t), l.y + 2, 1, 8);
      if (C) { for (const it of C.items) if (it.type !== "match") { ctx.fillStyle = CMPCOL[it.type]; ctx.fillRect(ox(it.t), l.y + (it.type === "missed" ? 11 : 20), 1.5, 8); } }
      else if (R) for (const e of R.events) { ctx.fillStyle = e.st === "a" ? css("--ok") : css("--warn"); ctx.fillRect(ox(e.t), l.y + 12, 1, e.st === "a" ? 8 : 16); }
      ctx.strokeStyle = css("--accent"); ctx.lineWidth = 1.5; ctx.strokeRect(ox(view.t0), l.y + 1, Math.max(3, ox(view.span)), l.h - 2);
      ctx.fillStyle = "#fff"; ctx.fillRect(ox(T), l.y, 1.5, l.h);
      continue;
    }
    if (l.k === "axis") {
      ctx.fillStyle = cMuted; ctx.font = "11px -apple-system, sans-serif";
      const steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120]; const st = steps.find((s) => view.span / s <= w / 70) || 300;
      const sh = dispT(0);   // axis labels in the tab's clock (wav time in the Audio tab)
      for (let d = Math.ceil((view.t0 + sh) / st) * st; d < view.t0 + sh + view.span; d += st) {
        const x = X(d - sh); ctx.fillRect(x, l.y + 12, 1, 6); ctx.fillText(st < 1 ? fmtT(d).slice(0, -1) : fmtT(d).replace(/\.\d+$/, ""), x + 3, l.y + 11); }
      continue;
    }
    ctx.fillStyle = l.k === "review" ? "#1d2a24" : "#151a20"; ctx.fillRect(0, l.y, w, l.h);
    // bouts shading (face pipeline) behind every lane
    if (l.k === "face" || l.k === "review") { ctx.fillStyle = "#c78bff14"; for (const [a, b] of S.bouts) if (b > view.t0 && a < view.t0 + view.span) ctx.fillRect(X(a), l.y, X(b) - X(a), l.h); }
    if (loop) { ctx.fillStyle = "#4ea1ff18"; ctx.fillRect(X(loop.a), l.y, X(loop.b) - X(loop.a), l.h); }

    if (l.k === "spec" && specChunks.length) {
      ctx.imageSmoothingEnabled = view.span > 20;
      const f0 = (view.t0 - S.offset) * 100, f1 = f0 + view.span * 100;
      for (const c of specChunks) {
        const a = Math.max(f0, c.c0), b = Math.min(f1, c.c0 + c.w); if (b <= a) continue;
        ctx.drawImage(c.canvas, a - c.c0, 0, b - a, 64, X(a / 100 + S.offset - 0.005), l.y, (b - a) / 100 / view.span * w, l.h);   // frame k centred on k/100
      }
    }
    if (l.k === "wave" && ENV && !drawWave(l)) drawEnv(l, ENV, "#7fb3d5");   // envelope only until the real waveform arrives
    if (l.k === "hear") { const e = HEARENV[S.sid + "|" + hearMode()]; if (e) drawEnv(l, e, hearAB === "A" ? "#f5b942" : "#f5b94266"); }
    if (l.k === "audio") { drawMethodCurve(l, cAudio); drawTicks(audioPreds(), l, cAudio, { w: 2, top: 0, h: 14 });
      if (audio2()) drawTicks(S.audio_preds[audio2()], l, "#ffffff66", { w: 1.5, top: l.h - 12, h: 12 });
      if (C && C.removed && C.removed.length) { ctx.setLineDash([2, 3]); drawTicks(C.removed, l, "#8b95a3", { w: 1.5 }); ctx.setLineDash([]); } }
    if (l.k === "face") {
      drawCurve(S.jaw, l, cVideo + "cc", { lo: -3, hi: 3 });
      if (S.jaw && S.jaw.face) { ctx.fillStyle = "#ff6b6b55"; const j = S.jaw;   // face lost
        for (let i = Math.max(0, Math.floor((view.t0 - j.t0) / j.dt)); i < Math.min(j.face.length, (view.t0 + view.span - j.t0) / j.dt); i++)
          if (!j.face[i]) ctx.fillRect(X(j.t0 + i * j.dt), l.y + l.h - 4, Math.max(1, j.dt / view.span * w), 4); }
      drawTicks(S.video_chews, l, cVideo, { w: 2, top: 0, h: 14 });
      drawTicks(S.video_open, l, cVideo + "66", { w: 1, top: 0, h: 6 });
      drawTicks(S.bites, l, cBite, { w: 3 });
    }
    if (l.k === "labels") drawTicks(S.labels, l, cLabel, { w: 2 });
    if (l.k === "review") drawReviewLane(l);
    if (C && l.det) drawTicks(C.extraD, l, CMPCOL.extra, { w: 3 });
    if (l.k === "keys") { if (C) drawKeysLane(l, C, cLabel); else drawTicks(S.labels, l, cLabel, { w: 2 }); }
    if (C && l.k === "match") drawMatchLane(l, C);
    if (l.k === "feat") drawFeatLane(l, C);
    if (l.k === "pipe") drawPipeLane(l);

    // lane name
    ctx.font = "11px -apple-system, sans-serif"; const tw = ctx.measureText(l.name).width;
    ctx.fillStyle = "#000a"; ctx.fillRect(2, l.y + 2, tw + 8, 15); ctx.fillStyle = l.k === "review" ? css("--ok") : "#cfd6df"; ctx.fillText(l.name, 6, l.y + 13);
  }
  // selected-chew guide + playhead across all lanes
  const first = LAY.lanes[2] ?? LAY.lanes[1], top = first.y, bot = LAY.H;
  if (C) { drawCmpGuides(C, top); drawStrip(C); }
  const e = TAB === "review" ? selEvent() : null;
  if (e) { ctx.strokeStyle = "#3ecf8e88"; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(e.t) + .5, top); ctx.lineTo(X(e.t) + .5, bot); ctx.stroke(); ctx.setLineDash([]); }
  if (rng) { const xa = Math.min(rng.x0, rng.x1), xb = Math.max(rng.x0, rng.x1); ctx.fillStyle = "rgba(78,161,255,.22)"; ctx.fillRect(xa, rng.y, xb - xa, rng.h); ctx.strokeStyle = "#4ea1ff"; ctx.lineWidth = 1; ctx.strokeRect(xa + .5, rng.y + .5, xb - xa, rng.h - 1);
    const pt = peakIn(rng.k, Math.min(Tx(rng.x0), Tx(rng.x1)), Math.max(Tx(rng.x0), Tx(rng.x1))); if (pt !== null && xb - xa >= 4) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(pt), rng.y); ctx.lineTo(X(pt), rng.y + rng.h); ctx.stroke(); } }
  if (hover && TAB === "review") { ctx.strokeStyle = "#f5b942aa"; ctx.setLineDash([2, 4]); ctx.beginPath(); ctx.moveTo(X(hover.t) + .5, top); ctx.lineTo(X(hover.t) + .5, bot); ctx.stroke(); ctx.setLineDash([]); }
  ctx.fillStyle = "#fff"; ctx.fillRect(Math.round(X(T)), top, 1.5, bot - top);
}
function drawReviewLane(l) {
  if (!R) { ctx.fillStyle = css("--muted"); ctx.font = "12px -apple-system, sans-serif"; ctx.fillText("No review yet — choose a starting track in the Review panel and press “Start review”.", 10, l.y + 38); return; }
  const a = lowerBound(reviewTimes(), view.t0 - 0.2), b = lowerBound(reviewTimes(), view.t0 + view.span + 0.2);
  const oc = { both: "B", video: "V", audio: "A", label: "L", manual: "+" };
  ctx.font = "bold 10px -apple-system, sans-serif"; ctx.textAlign = "center";
  for (let i = a; i < b; i++) {
    const e = R.events[i], x = X(e.t), isSel = e.id === sel;
    const col = e.st === "a" ? css("--ok") : css("--warn");
    ctx.strokeStyle = col; ctx.lineWidth = isSel ? 3 : 1.5; ctx.beginPath(); ctx.moveTo(x, l.y + 18); ctx.lineTo(x, l.y + l.h); ctx.stroke();
    const hollow = e.st === "a" && !e.c;   // green, accepted automatically, nobody has checked it yet: outline only
    ctx.fillStyle = hollow ? css("--panel") : col; ctx.beginPath(); ctx.moveTo(x - 7, l.y + 18); ctx.lineTo(x + 7, l.y + 18); ctx.lineTo(x, l.y + 30); ctx.closePath(); ctx.fill();
    if (hollow && !isSel) { ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke(); }
    if (isSel) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke(); }
    if (view.span < 40) { ctx.fillStyle = hollow ? col : "#000"; ctx.fillText(oc[e.o] || "?", x, l.y + 27); }
  }
  ctx.textAlign = "left";
}

// ------------------------------------------------------------------ timeline interaction
function laneAt(y) { return LAY.lanes.find((l) => y >= l.y && y < l.y + l.h + 2); }
function hitReview(x) {
  if (!R) return null; let best = null, bd = 8;
  const a = lowerBound(reviewTimes(), Tx(x - 10)), b = lowerBound(reviewTimes(), Tx(x + 10));
  for (let i = a; i < b; i++) { const d = Math.abs(X(R.events[i].t) - x); if (d < bd) { bd = d; best = R.events[i]; } }
  return best;
}
function hitTick(arr, x) { const t = nearest(arr, Tx(x)); return t !== null && Math.abs(X(t) - x) <= 6 ? t : null; }
function laneTrack(k) { return { labels: [S.labels, "label"], keys: [S.labels, "label"], face: [S.video_chews, "video"], audio: [audioPreds(), "audio"] }[k]; }

// ---- range → peak: Shift+drag across a signal lane marks a stretch; on release the app finds that lane's peak inside
// it and puts a chew there (moves the selected chew if it lies inside the stretch, otherwise adds one).
// ---- scrub: a plain drag on the timeline drags the playhead with the mouse.
let rng = null, scrub = null;
const PEAKLANE = { wave: "the loudest point of the contact-mic waveform", spec: "the loudest point of the contact-mic sound", hear: "the loudest point of the contact-mic sound",
  audio: "the highest point of the audio model’s curve", face: "the lowest point of the jaw curve (jaw closed, teeth meet)" };
function peakIn(k, a, b) {   // video time of lane k's peak between a and b, or null
  const curve = (sig, sign) => { if (!sig || !sig.v) return null; let bi = -1, bv = -Infinity;
    for (let i = Math.max(0, Math.ceil((a - sig.t0) / sig.dt)); i <= Math.min(sig.v.length - 1, Math.floor((b - sig.t0) / sig.dt)); i++) if (sign * sig.v[i] > bv) { bv = sign * sig.v[i]; bi = i; }
    return bi < 0 ? null : sig.t0 + bi * sig.dt; };
  if (k === "face") return curve(S.jaw, -1);
  if (k === "audio") { const c = MCURVE[S.sid + "|" + audioName()]; return curve(c && c.arr ? c.arr : S.audio_score, 1); }
  if (!ENV) return null;   // waveform / spectrogram: the 10 ms envelope of the band on show
  let bi = -1, bv = -1; for (let i = Math.max(0, Math.ceil((a - S.offset) * 100)); i <= Math.min(ENV.length - 1, Math.floor((b - S.offset) * 100)); i++) if (ENV[i] > bv) { bv = ENV[i]; bi = i; }
  return bi < 0 ? null : bi / 100 + S.offset;
}
function rngFinish() {
  const q = rng; rng = null; if (!q) return; const a = Math.min(Tx(q.x0), Tx(q.x1)), b = Math.max(Tx(q.x0), Tx(q.x1));
  if (Math.abs(q.x1 - q.x0) < 4) { draw(); return; }
  const t = peakIn(q.k, a, b); if (t === null) { flash("no signal in that stretch", "#ff6b6b"); draw(); return; }
  const e = selEvent();
  if (e && e.t >= a && e.t <= b) { pushUndo(); e.t = t; e.st = "a"; e.c = 1; changed(); flash("moved to the peak", "#3ecf8e"); }
  else { addAt(t, "manual"); flash("added at the peak", "#3ecf8e"); }
  seek(Math.max(tMin(), t - 0.3));
}
cv.addEventListener("mousedown", (ev) => {
  // right / Ctrl-click opens a context menu, which (macOS) swallows the mouseup: a drag started here would never end
  if (!S || ev.button !== 0 || ev.ctrlKey) return; const r = cv.getBoundingClientRect(), x = ev.clientX - r.left - cv.clientLeft, y = ev.clientY - r.top - cv.clientTop, l = laneAt(y);
  if (!l) return;
  if (l.k === "overview") { const go = (cx) => { view.t0 = clamp((cx - r.left - cv.clientLeft) / W() * duration() - view.span / 2, 0, Math.max(tMin(), duration() - view.span)); draw(); };
    go(ev.clientX); const mm = (e) => { if (e.buttons & 1) go(e.clientX); else mu(); }, mu = () => { removeEventListener("mousemove", mm); removeEventListener("mouseup", mu); };
    addEventListener("mousemove", mm); addEventListener("mouseup", mu); return; }
  if (TAB === "review") hover = null;
  if (TAB !== "review" && (l.k === "match" || l.k === "keys" || l.det)) { const i = cmpHit(x, l); if (i !== null) { cmpGo(i); return; } }
  if (l.k === "review") {
    const e = hitReview(x); if (ev.detail <= 1) downOnChew = !!e;
    if (e) { sel = e.id; drag = { id: e.id, x0: x, moved: false }; refreshReviewUI(); draw(); return; }
  }
  const tr = laneTrack(l.k);
  if (tr && ev.shiftKey && R && TAB === "review") { const t = hitTick(tr[0], x); if (t !== null) { addAt(t, tr[1]); seek(t - 0.3); return; } }
  if (ev.shiftKey && R && TAB === "review" && PEAKLANE[l.k]) { rng = { k: l.k, x0: x, x1: x, y: l.y, h: l.h }; draw(); return; }
  if (tr) { const t = hitTick(tr[0], x); if (t !== null) { seek(t - 0.3); return; } }
  seek(Tx(x)); scrub = { x0: x, moved: false, was: playing() };
});
addEventListener("mousemove", (ev) => {
  if (!rng && !scrub) return; const r = cv.getBoundingClientRect(), x = clamp(ev.clientX - r.left - cv.clientLeft, 0, W());
  if (!(ev.buttons & 1)) { if (rng) rngFinish(); scrub = null; return; }
  if (rng) { rng.x1 = x; draw(); return; }
  if (!scrub.moved && Math.abs(x - scrub.x0) < 3) return;
  if (!scrub.moved) { scrub.moved = true; if (scrub.was) togglePlay(); }   // pause while dragging, resume on release
  if (!scrub.raf) scrub.raf = requestAnimationFrame(() => { if (scrub) { scrub.raf = 0; seek(Tx(scrub.x)); } });
  scrub.x = x;
});
addEventListener("mouseup", () => { if (rng) rngFinish(); if (scrub) { const q = scrub; scrub = null; if (q.moved && q.was && !playing()) togglePlay(); } });
addEventListener("mousemove", (ev) => {
  if (!drag) return;
  if (!(ev.buttons & 1)) { const d = drag; drag = null; if (d.moved) changed(); return; }   // the mouseup was lost
  const r = cv.getBoundingClientRect(), x = ev.clientX - r.left - cv.clientLeft;
  if (!drag.moved && Math.abs(x - drag.x0) < 3) return;
  const e = R.events.find((e) => e.id === drag.id); if (!e) return;
  if (!drag.moved) { pushUndo(); drag.moved = true; }
  e.t = clamp(Tx(x), 0, duration()); e.st = "a"; sortEvents(); draw();   // keep sorted: lanes binary-search
});
addEventListener("mouseup", () => {
  if (!drag) return; const d = drag; drag = null;
  if (d.moved) changed(); else { const e = R.events.find((e) => e.id === d.id); if (e) selectEvent(e, true, 0.4, true); }   // keep the view: the chew stays under the mouse (a 2nd click of a double-click must hit it, not add one)
});
cv.addEventListener("dblclick", (ev) => {
  if (!S || !R) return; const r = cv.getBoundingClientRect(), l = laneAt(ev.clientY - r.top - cv.clientTop);
  // a double-click that began on a chew never adds one, even if the view scrolled under the mouse in between (follow while playing)
  if (l && l.k === "review" && !downOnChew && !hitReview(ev.clientX - r.left - cv.clientLeft)) addAt(Tx(ev.clientX - r.left - cv.clientLeft));
});
cv.addEventListener("wheel", (ev) => {
  if (!S) return; ev.preventDefault();
  const r = cv.getBoundingClientRect(), x = ev.clientX - r.left - cv.clientLeft;
  if (ev.shiftKey || Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) {
    const d = (ev.shiftKey ? ev.deltaY : ev.deltaX) / W() * view.span; view.t0 = clamp(view.t0 + d, 0, Math.max(tMin(), duration() - view.span));
    $("#follow").checked = false;
  } else zoom(Math.exp(ev.deltaY * 0.0015), Tx(x));
  draw();
}, { passive: false });
function zoom(f, at = now()) {
  const ns = clamp(view.span * f, 1, Math.max(5, duration()));
  view.t0 = clamp(at - (at - view.t0) * ns / view.span, 0, Math.max(tMin(), duration() - ns)); view.span = ns; draw();
}

// ------------------------------------------------------------------ keyboard
addEventListener("keydown", (ev) => {
  // in a text field only Cmd/Ctrl-S reaches the app (Cmd-Z must undo the typing, not the review track)
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName) &&
      !((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "s")) {
    if (ev.key === "Escape") { document.activeElement.blur(); const m = document.querySelector(".modal:not([hidden])"); if (m) m.hidden = true; } return; }
  // a button / link reached with Tab: Enter / Space activate it (mouse clicks drop focus, see below)
  // (a held Enter would re-click it ~10 times: let only the first press through)
  if ((ev.key === "Enter" && document.activeElement.matches("button, a[href]")) || (ev.key === " " && document.activeElement.tagName === "BUTTON")) { if (ev.repeat) ev.preventDefault(); return; }
  if (!S) return;
  const k = ev.key, cmd = ev.metaKey || ev.ctrlKey;
  if (cmd && k.toLowerCase() !== "s" && document.querySelector(".modal:not([hidden])")) return;   // no undo / redo behind a dialog
  if (cmd && k.toLowerCase() === "z") { ev.preventDefault(); ev.shiftKey ? redo() : undo(); return; }
  if (cmd && k.toLowerCase() === "y") { ev.preventDefault(); redo(); return; }
  if (cmd && k.toLowerCase() === "s") { ev.preventDefault(); saveNow(); return; }
  if (cmd) return;
  // a dialog is open: keys must not edit the review hidden behind it (typing "cabbage" after clicking a column
  // header added two chews); a typed character goes to the session filter instead
  const modal = document.querySelector(".modal:not([hidden])");
  if (modal && k !== "Escape") { if (modal.id === "sessModal" && k.length === 1 && !ev.altKey) $("#sessFilter").focus(); return; }
  // a held key auto-repeats: one press must make one edit (a held A stacked ~10 identical chews; Enter / Del ran
  // through ~10 chews unseen). Stepping, nudging and zooming may repeat.
  const repeatOk = ["ArrowLeft", "ArrowRight", "[", "]", "{", "}", "z", "Z"].includes(k);
  // comparison tabs: N / Shift+N / O work on the disagreement list; review-editing keys do nothing (the review lane is not shown)
  // comparison tabs: Y / N decide (chew / not a chew) and advance, J / K step, Space replays the loop;
  // the Review tab's editing keys do nothing here (its lane is not shown)
  const cmpAct = TAB === "review" ? null : {
    y: () => cmpDecide("chew"), n: () => cmpDecide("not"), j: () => cmpStep(1), k: () => cmpStep(-1),
    Y: () => cmpDecide("chew"), N: () => cmpDecide("not"), J: () => cmpStep(1), K: () => cmpStep(-1),
    " ": () => cmpReplay(), o: () => { if (loop) { loop = null; draw(); } else if (cmpCur !== null) cmpGo(cmpCur); },
  }[k] || ([",", ".", "g", "N", "Enter", "a", "Delete", "Backspace", "x", "m", "[", "]", "{", "}", "s", "v"].includes(k)
    ? () => flash("switch to the Review tab (T) to use that key", "#8b95a3") : null);
  const act = cmpAct || {
    " ": () => togglePlay(),
    ArrowLeft: () => { if (playing()) togglePlay(); seek(now() - (ev.shiftKey ? 1 : FRAME)); },
    ArrowRight: () => { if (playing()) togglePlay(); seek(now() + (ev.shiftKey ? 1 : FRAME)); },
    ",": () => gotoEvent(-1), ".": () => gotoEvent(1),
    n: () => gotoPending(1), N: () => gotoPending(-1), g: () => gotoMissed(),
    Enter: () => accept(true), y: () => accept(true),
    a: () => addAt(now()), Delete: () => del(), Backspace: () => del(), x: () => del(),
    m: () => moveTo(now()),
    "[": () => nudge(-0.01), "]": () => nudge(0.01), "{": () => nudge(-0.05), "}": () => nudge(0.05),
    s: () => snapTo(audioPeaks()), v: () => snapTo(S.video_chews), k: () => snapTo(S.labels),
    o: () => toggleLoop(),
    z: () => zoom(1 / 1.5), Z: () => zoom(1.5),
    1: () => setRate(0.25), 2: () => setRate(0.5), 3: () => setRate(1), 4: () => setRate(2),
    t: () => setTab(TABS[(TABS.indexOf(TAB) + 1) % TABS.length]),
    b: () => toggleTimeline(), h: () => hearToggleAB(),
    "?": () => ($("#helpModal").hidden = false), Escape: () => { loop = null; hover = null; document.querySelectorAll(".modal").forEach((m) => (m.hidden = true)); toggleTracksMenu(false); draw(); },
  }[k];
  if (ev.repeat && !repeatOk) { if (act) ev.preventDefault(); return; }   // unmapped keys (scrolling, Tab) still repeat
  if (act) { ev.preventDefault(); act(); }
});
function setRate(r) { vid.defaultPlaybackRate = mic.defaultPlaybackRate = r; vid.playbackRate = r; mic.playbackRate = r; $("#rate").value = String(r); }   // default* survives src changes (round 15)
function toggleLoop() { const e = selEvent(); if (loop) loop = null; else if (e) { loop = { a: Math.max(tMin(), e.t - 0.75), b: e.t + 0.75 }; seek(loop.a); if (!playing()) togglePlay(); } draw(); }
// ---- the chew cue: ONE word, "chew", always in the same place (just under the chin), coloured by who found the chew:
//   green = both models (it pulses when the key press agrees too) · blue = one model + the key press
//   orange = one model alone · white = key press alone
const CUECOL = { all: "#3ecf8e", models: "#3ecf8e", modelkey: "#4ea1ff", model: "#ff9f43", key: "#ffffff" };
let CHIN = null, CUES = null;
function cueList() {
  const V = S.video_chews || [], A = audioPreds() || [], K = S.labels || [], T = tol(), key = [S.sid, audioName(), vmKey(), T, V.length, A.length].join("|");
  if (CUES && CUES.key === key) return CUES;
  const m = matchCount(V, A, T), D = [];
  for (const [i, j] of m.pairs) D.push({ t: m.r[j], v: 1, a: 1 });
  m.p.forEach((t, i) => { if (!m.matchedPred.has(i)) D.push({ t, v: 1 }); }); m.r.forEach((t, j) => { if (!m.matchedRef.has(j)) D.push({ t, a: 1 }); });
  D.sort((x, y) => x.t - y.t);
  const mk = matchCount(D.map((d) => d.t), K, T); for (const [i] of mk.pairs) D[i].k = 1;
  mk.r.forEach((t, j) => { if (!mk.matchedRef.has(j)) D.push({ t, k: 1 }); });
  D.sort((x, y) => x.t - y.t);
  for (const d of D) d.kind = d.v && d.a ? (d.k ? "all" : "models") : (d.v || d.a) ? (d.k ? "modelkey" : "model") : "key";
  return (CUES = { key, items: D, t: D.map((d) => d.t) });
}
function cuePlace() {   // under the chin, where the annotated video prints its own CHEW (this covers it)
  const el = $("#chewTint").firstElementChild, wrap = $("#videoWrap").getBoundingClientRect();
  let fx = 0.5, fy = 0.72, box = { left: 0, top: 0, width: wrap.width, height: wrap.height };
  if (hasVid() && vid.videoWidth) {
    const r = vid.getBoundingClientRect(), sc = Math.min(r.width / vid.videoWidth, r.height / vid.videoHeight), w = vid.videoWidth * sc, h = vid.videoHeight * sc;
    box = { left: r.left - wrap.left + (r.width - w) / 2, top: r.top - wrap.top + (r.height - h) / 2, width: w, height: h };
    if (CHIN && CHIN.sid === S.sid) { const i = clamp(Math.round((now() - CHIN.t0) / CHIN.dt), 0, CHIN.x.length - 1); fx = CHIN.x[i]; fy = Math.min(CHIN.y[i] + 46 / 540, 332 / 540); }
  }
  const fs = clamp(box.height * 0.085, 18, 54);
  el.style.fontSize = fs + "px"; el.style.left = clamp(box.left + fx * box.width, box.left + fs * 2, box.left + box.width - fs * 2) + "px"; el.style.top = (box.top + fy * box.height) + "px";
}
function chewCue(kind) {
  const f = $("#chewTint"), el = f.firstElementChild; el.textContent = "chew"; el.style.color = CUECOL[kind]; cuePlace();
  f.classList.remove("on", "pulse"); void f.offsetWidth; f.classList.add("on"); if (kind === "all") f.classList.add("pulse");
  clearTimeout(f._t); f._t = setTimeout(() => f.classList.remove("on"), kind === "all" ? 260 : 200);
}
function flash(text, color) { const f = $("#flash"); f.textContent = text; f.style.background = color; f.style.color = "#000"; f.style.opacity = 1; clearTimeout(f._t); f._t = setTimeout(() => (f.style.opacity = 0), 700); }

// ------------------------------------------------------------------ comparison tabs: Audio ↔ Key press, Video ↔ Key press
// Matching is the Scores card's: greedy one-to-one, pred = detections, ref = key presses, ±tol (so the counts agree).
// offset = key press − detection (the stored detections are already in the key-press convention: ≈ 0 ms).  Verdicts (Y / N) edit the REVIEW track
// and are kept in R.decisions so progress survives reloads: id "k:<wav ms>" (key press), "a:<wav ms>" (audio
// detection) or "v:<video ms>" (video chew).
const CMPCOL = { match: "#3ecf8e", missed: "#ff6b6b", extra: "#ff8a3d" };
const CMPWORD = { match: "MATCH", missed: "MISSED", extra: "NO KEY" };
const CMPNAME = { match: "matched", missed: "missed by detector", extra: "no key press" };
const CMPSHORT = { match: "Matched", missed: "Missed", extra: "Extra" };
const FEAT_SHORT = { low: "Rumble", crack: "Crack", dip: "Burst→dip", rstr: "Rhythm", rper: "Period", lx_decay_db: "Decay", lx_evidence: "Evidence",
  lip: "Mouth open", face: "Face", pitch: "Pitch", yaw: "Yaw" };
const featShort = (f) => FEAT_SHORT[f.key] || f.name;
let CMP = null, cmpCur = null, cmpForce = {};
let cmpSel = null;   // identity of the selected row {id, type, t}: survives CMP rebuilds (features / filters / pipeline / method reloads)
const HINT_REVIEW = "N next · ↵ ✓ · A add · Del ✕ · drag = scrub · ⇧drag a lane = chew at its peak", HINT_CMP = "Y chew · N not · J/K next";

function setTab(t) {
  if (!TABS.includes(t) || t === TAB) return;
  if (TAB === "audio" && t !== "audio" && hearMode() && localStorageGet("hearOnlyAudio") === "1") { hearState = { mode: "", feat: "" }; hearAB = "A"; hearApply(); }
  const tNow = S ? now() : 0, wasPlaying = S ? playing() : false, wasHas = S ? hasVid() : false;
  TAB = t; cmpSel = null; cmpCur = null; CMP = null;   // each tab has its own rows
  if (S && S.has_video && wasHas !== hasVid()) {   // the clock changes between the video and the contact mic
    if (hasVid()) { mic.pause(); vid.currentTime = Math.max(0, tNow); if (wasPlaying) vid.play().catch(() => {}); }
    else { vid.pause(); micSeek(tNow); if (wasPlaying) mic.play().catch(() => {}); else mic.pause(); }   // a 'pause' event still in flight from the video tab would no longer stop the mic
    updatePlayBtn();
  } localStorageSet("tab", t); $("#right").scrollTop = 0; applyTab();
}
function applyTab() {
  document.body.dataset.tab = TAB; applyVolumes();
  document.querySelectorAll("#tabs button").forEach((b) => { b.classList.toggle("on", b.dataset.tab === TAB); b.setAttribute("aria-selected", b.dataset.tab === TAB); });
  drag = null;
  tlScale = clamp(parseFloat(localStorageGet(scaleKey())) || scaleDefault(), TL_MIN, TL_MAX);
  $("#keyStrip").textContent = TAB === "review" ? HINT_REVIEW : HINT_CMP;
  $("#chewTint").firstElementChild.textContent = "chew";
  if (TAB !== "review") loadFeatures();
  if (S) { $("#clock").textContent = fmtD(now()); $("#clock").title = TAB === "audio" ? "wav (contact-mic) time" : "video time"; }
  toggleTracksMenu(false); placeViz(); applyTlHidden(); renderLegend(); resizeCanvas(); renderCompare(); renderCF(); renderHear(); loadPipeline(); renderPipe();
}
function renderLegend() {   // (the legend banner was removed: the (?) guide explains everything; a one-time tiny hint points to it)
  const show = TAB !== "review" && localStorageGet("hintGuide") !== "0";
  $("#tlBarInfo").innerHTML = show ? `← guide <a href="#" id="hintClose" title="hide this hint">✕</a>` : "";
}

// ---- data
async function loadFeatures() {
  if (!S || TAB === "review") return;
  const k = S.sid + "|" + TAB; if (k in FEAT) return;
  FEAT[k] = null;
  try { const r = await fetch(`/api/session/${S.sid}/features?kind=${TAB}`); if (!r.ok) throw new Error(r.status);
    FEAT[k] = (await r.json()).features; }
  catch (e) { console.error(e); delete FEAT[k]; return; }
  if (S && S.sid + "|" + TAB === k) { CMP = null; resizeCanvas(); renderCompare(); }
}
const faceFound = () => SESSIONS.find((s) => s.sid === S?.sid)?.face_found ?? null;
function cmpBlock() {
  if (!S || TAB === "review") return null;
  if (!S.labels.length) return { msg: "No key presses", long: "This session has no key-press labels, so there is nothing to compare." };
  if (TAB === "audio") return audioPreds().length ? null : { msg: "No audio chews", long: `There are no ${amLabel(audioName())} predictions for this session.` };
  if (S.sync === "no_overlap") return { msg: "Different takes", long: "The video and the contact-mic audio of this session are different takes (they do not overlap in time), so the video chews cannot be compared with the key presses. Use the Audio ↔ Key press tab." };
  if (!S.has_video) return { msg: "No video", long: "This session has no usable video, so there are no video chews to compare. Use the Audio ↔ Key press tab." };
  if (!S.has_face) return { msg: "No face output", long: "The face model has no output for this session (no video chews). Use the Audio ↔ Key press tab." };
  if (cmpForce[S.sid]) return null;
  if (!S.offset_known) return { soft: true, msg: "No sync offset", long: "There is no video↔audio offset for this session, so the key presses cannot be placed on the video's clock." };
  if (S.sync === "ambiguous" || S.sync === "auto_unreliable")
    return { soft: true, msg: "Sync unverified", long: `The video↔audio sync of this session is unverified (${S.sync.replace("_", " ")}): the key presses may be shifted against the video, so matches and timing offsets here are not trustworthy.` };
  const ff = faceFound();
  if (ff != null && ff < 0.5) return { soft: true, msg: `Face found ${pct(ff)} %`, long: `The face model found the face in only ${pct(ff)} % of the frames, so most video chews are missing: the video model will look far worse than it is.` };
  return null;
}
const cmpLive = () => (S && TAB !== "review" && !cmpBlock()) ? cmpData() : null;
const decId = (it) => it.type === "extra"
  ? (TAB === "audio" ? "a:" + Math.round((it.d - S.offset) * 1000) : "v:" + Math.round(it.d * 1000))
  : "k:" + Math.round((it.k - S.offset) * 1000);
function cmpData() {
  if (!S || TAB === "review") return null;
  const T = tol(), det0 = TAB === "audio" ? audioPreds() : clipV(S.video_chews), keys = TAB === "audio" ? S.labels : clipV(S.labels);   // Video tab: the span the video covers
  const flt = TAB === "audio" ? cfFilter(det0) : null, det = flt ? flt.kept : det0;
  const key = `${S.sid}|${TAB}|${audioName()}|${vmKey()}|${T}|${det.length}|${S.labels.length}|${cfKey()}`;
  if (CMP && CMP.key === key) return CMP;
  const prevId = CMP && cmpCur !== null ? CMP.items[cmpCur]?.id : null;
  const m = matchCount(det, keys, T);   // pred = detections, ref = key presses (as in the Scores card)
  const items = [];
  for (const [i, j] of m.pairs) items.push({ type: "match", d: m.p[i], k: m.r[j], t: m.p[i], off: m.r[j] - m.p[i] });
  const missedK = m.r.filter((_, j) => !m.matchedRef.has(j)), extraD = m.p.filter((_, i) => !m.matchedPred.has(i));
  for (const k of missedK) { const n = nearest(m.p, k); items.push({ type: "missed", k, t: k, near: n === null ? null : k - n }); }
  for (const d of extraD) { const n = nearest(m.r, d); items.push({ type: "extra", d, t: d, near: n === null ? null : n - d }); }
  items.sort((a, b) => a.t - b.t);
  const j = S.jaw;
  for (const it of items) { it.id = decId(it); it.before = TAB === "video" && it.t < 0;   // before the video starts: not reachable here
    if (TAB === "video" && j && j.face && it.type === "missed") { const fi = Math.round((it.k - j.t0) / j.dt); it.faceLost = fi >= 0 && fi < j.face.length && !j.face[fi]; } }
  const offs = items.filter((it) => it.type === "match").map((it) => it.off).sort((a, b) => a - b);
  const q = (p) => { if (!offs.length) return null; const x = (offs.length - 1) * p, lo = Math.floor(x); return offs[lo] + (offs[Math.min(lo + 1, offs.length - 1)] - offs[lo]) * (x - lo); };
  const total = Math.max(S.duration, ...(items.length ? [items[items.length - 1].t + 1] : [0]));
  const BIN = 10, bins = Array.from({ length: Math.ceil(total / BIN) }, () => ({ match: 0, missed: 0, extra: 0 }));
  for (const it of items) bins[clamp(Math.floor(it.t / BIN), 0, bins.length - 1)][it.type]++;   // (t < 0: wav starts before the video)
  let base = null, newMiss = new Set();
  if (flt) { const m0 = matchCount(det0, S.labels, T); base = { nDet: det0.length, tp: m0.tp };
    const was = new Set([...m0.matchedRef].map((j) => m0.r[j])); for (const k of missedK) if (was.has(k)) newMiss.add(k); }
  for (const it of items) if (it.type === "missed" && newMiss.has(it.k)) it.byFilter = true;
  CMP = { key, tol: T, nDet: det.length, removed: flt ? flt.removed : [], base, newMiss, nKey: keys.length, nOutside: S.labels.length - keys.length, tp: m.tp, items, itT: items.map((it) => it.t), missedK, extraD, offs,
          med: q(0.5), q25: q(0.25), q75: q(0.75), bins, BIN, total };
  const want = cmpSel || (prevId ? { id: prevId } : null);
  cmpCur = null;
  if (want) {
    cmpCur = items.findIndex((it) => it.id === want.id);
    if (cmpCur < 0 && want.t != null) {   // gone (e.g. a filter removed it): nearest row of the same type, else nearest row
      let best = -1, bd = Infinity;
      items.forEach((it, i) => { const d = Math.abs(it.t - want.t) + (it.type === want.type ? 0 : 1e3); if (d < bd) { bd = d; best = i; } });
      cmpCur = best >= 0 && bd < 2 ? best : null;
      if (cmpCur !== null) cmpSel = { id: items[cmpCur].id, type: items[cmpCur].type, t: items[cmpCur].t };
    }
    if (cmpCur === null || cmpCur < 0) { cmpCur = null; if (cmpSel) { cmpSel = null; loop = null; } }
  }
  return CMP;
}

// ---- event-locked feature values
function featVal(f, t) {
  const n = f.v.length; if (!n) return null;
  if (f.agg === "at") { const i = Math.round((t - f.t0) / f.dt); return i >= 0 && i < n ? f.v[i] : null; }
  const a = clamp(Math.floor((t - 0.2 - f.t0) / f.dt), 0, n - 1), b = clamp(Math.ceil((t + 0.15 - f.t0) / f.dt), 0, n - 1);
  if ((t + 0.15 - f.t0) / f.dt < 0 || (t - 0.2 - f.t0) / f.dt > n - 1) return null;
  let v = f.v[a]; for (let i = a + 1; i <= b; i++) v = f.agg === "min" ? Math.min(v, f.v[i]) : Math.max(v, f.v[i]);
  return v;
}
const anchor = (it) => it.d ?? it.k;
const median = (a) => { const v = a.filter((x) => x != null && isFinite(x)).sort((x, y) => x - y); return v.length ? v[v.length >> 1] : null; };
let featTypCache = { key: null, typ: {} };
function featTyp(C) {   // per feature: median at matched chews, and between chews (midpoints of key-press gaps > 0.8 s)
  const fl = featList(), key = C.key + "|" + fl.length;
  if (featTypCache.key === key) return featTypCache.typ;
  const chews = C.items.filter((it) => it.type === "match").map(anchor), gaps = [];
  for (let i = 1; i < S.labels.length; i++) if (S.labels[i] - S.labels[i - 1] > 0.8) gaps.push((S.labels[i] + S.labels[i - 1]) / 2);
  const typ = {}; for (const f of fl) typ[f.key] = { chew: median(chews.map((t) => featVal(f, t))), gap: median(gaps.map((t) => featVal(f, t))) };
  featTypCache = { key, typ }; return typ;
}
const fmtV = (v, f) => v == null ? "–" : Math.abs(f.hi - f.lo) < 2 ? v.toFixed(2) : v.toFixed(1);

// ---- timeline lanes
// key-press evidence categories from the label-explain analysis, grouped for colouring
const CATGRP = { a_clear: "aud", a_busy: "aud", d_double: "aud", b_weak_rhy: "weak", b_weak_off: "weak", c_none_vid: "none", c_none_novid: "none",
                 c_none_unk: "none", e_tap: "noise", e_long: "noise", f_timing: "timing" };
const GRP = { aud: ["audible chew", "#f2f2f2"], weak: ["weak burst", "#ffd166"], none: ["no sound", "#8b95a3"], noise: ["inside a non-chew sound", "#ff5fd2"], timing: ["timing outlier", "#5ee6c2"] };
const CATTXT = { a_clear: "a clear chew burst, the loudest event in its chew cycle", a_busy: "a clear chew burst, but there is a comparable non-chew sound in the same cycle",
  d_double: "a clear burst plus a second, similar click in the same cycle", b_weak_rhy: "only a weak burst (3–8 dB), but it falls in the chewing rhythm",
  b_weak_off: "only a weak burst, and it is off the chewing rhythm", c_none_vid: "no chew sound, but the video shows a chew",
  c_none_novid: "no chew sound and no video chew (maybe pressed by rhythm)", c_none_unk: "no chew sound; no video to check",
  e_tap: "inside a very loud earring tap / handling noise", e_long: "inside a sustained non-chew sound (speech, handling)", f_timing: "a timing outlier or extra key press" };
const RECHECK = new Set(["b_weak_off", "c_none_vid", "c_none_novid", "c_none_unk", "e_tap", "e_long", "f_timing"]);
const catOf = (k) => (k != null && S?.labelCat) ? S.labelCat.get(k) || null : null;
const catColorOn = () => TAB === "audio" && !!S?.label_cats && localStorageGet("catColor") !== "0";
function drawKeysLane(l, C, cLabel) {
  drawKeysLane0(l, C, cLabel);
  if (TAB === "video" && S.video_span) {   // key presses outside the video: greyed, not compared
    const out = S.labels.filter((t) => t < S.video_span[0] || t > S.video_span[1]);
    drawTicks(out, l, "#5a626d", { w: 2 });
  }
}
function drawKeysLane0(l, C, cLabel) {
  if (!catColorOn()) { drawTicks(S.labels, l, cLabel, { w: 2 }); drawTicks(C.missedK, l, CMPCOL.missed, { w: 3 }); return; }
  const a = lowerBound(S.labels, view.t0 - 0.1), b = lowerBound(S.labels, view.t0 + view.span + 0.1);
  for (let i = a; i < b; i++) { const t = S.labels[i], c = catOf(t), x = Math.round(X(t)) + 0.5;
    ctx.strokeStyle = c ? GRP[CATGRP[c.cat]]?.[1] || cLabel : cLabel; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(x, l.y + 4); ctx.lineTo(x, l.y + l.h - 7); ctx.stroke(); }
  ctx.fillStyle = CMPCOL.missed; const m0 = lowerBound(C.missedK, view.t0 - 0.1), m1 = lowerBound(C.missedK, view.t0 + view.span + 0.1);
  for (let i = m0; i < m1; i++) ctx.fillRect(X(C.missedK[i]) - 3, l.y + l.h - 6, 6, 5);   // red foot = no detection nearby
}
function drawMatchLane(l, C) {
  const a = lowerBound(C.itT, view.t0 - 1), b = lowerBound(C.itT, view.t0 + view.span + 1);
  const mid = l.y + l.h * 0.45, txt = view.span <= 25, big = view.span <= 60;
  ctx.font = "bold 11px -apple-system, sans-serif"; ctx.textAlign = "center";
  const dcol = TAB === "audio" ? css("--audio") : css("--video");
  let lastTx = -1e9;   // skip a label that would overlap the previous one
  const label = (s, x, y) => { if (x - lastTx < 44) return; ctx.fillText(s, x, y); lastTx = x; };
  for (let i = a; i < b; i++) {
    const it = C.items[i], cur = i === cmpCur, dec = R?.decisions?.[it.id];
    ctx.globalAlpha = dec ? 0.45 : 1;
    if (it.type === "match") {
      const x1 = X(it.d), x2 = X(it.k);
      ctx.strokeStyle = CMPCOL.match; ctx.lineWidth = cur ? 5 : 3; ctx.beginPath(); ctx.moveTo(x1, mid); ctx.lineTo(x2, mid); ctx.stroke();
      if (big) { ctx.fillStyle = dcol; ctx.beginPath(); ctx.arc(x1, mid, 4, 0, 7); ctx.fill(); ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(x2, mid, 4, 0, 7); ctx.fill(); }
      if (txt) { ctx.fillStyle = CMPCOL.match; label(`${it.off >= 0 ? "+" : "−"}${Math.abs(it.off * 1000).toFixed(0)}`, (x1 + x2) / 2, mid + 17); }
    } else {
      const x = X(it.t), up = it.type === "extra", c = CMPCOL[it.type], s = cur ? 10 : 8;
      ctx.fillStyle = c; ctx.beginPath();
      if (up) { ctx.moveTo(x, mid - s); ctx.lineTo(x - s, mid + s * 0.7); ctx.lineTo(x + s, mid + s * 0.7); }
      else { ctx.moveTo(x, mid + s); ctx.lineTo(x - s, mid - s * 0.7); ctx.lineTo(x + s, mid - s * 0.7); }
      ctx.closePath(); ctx.fill(); if (cur) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke(); }
      if (txt) label(up ? "no key" : "missed", x, mid + 22);
    }
    if (dec && big) { ctx.globalAlpha = 1; ctx.fillStyle = dec === "chew" ? CMPCOL.match : "#cfd6df"; ctx.fillText(dec === "chew" ? "✓" : "✕", X(it.t), l.y + 10); }
  }
  ctx.globalAlpha = 1; ctx.textAlign = "left";
}
function drawFeatLane(l, C) {
  const f = l.f; drawCurve(f, l, f.color, { lo: f.lo, hi: f.hi, fill: true });
  if (!C) return;
  const ty = featTyp(C)[f.key]; if (!ty || ty.chew == null || f.key === "face") return;
  const y = (v) => l.y + l.h - 3 - (clamp(v, f.lo, f.hi) - f.lo) / (f.hi - f.lo) * (l.h - 6);
  ctx.setLineDash([5, 4]); ctx.lineWidth = 1; ctx.strokeStyle = "#3ecf8ecc"; ctx.beginPath(); ctx.moveTo(0, y(ty.chew)); ctx.lineTo(W(), y(ty.chew)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.font = "10px -apple-system, sans-serif"; ctx.fillStyle = "#3ecf8e"; ctx.textAlign = "right";
  ctx.fillText(`chew ≈ ${fmtV(ty.chew, f)}`, W() - 6, Math.max(l.y + 11, y(ty.chew) - 3)); ctx.textAlign = "left";
}
function drawCmpGuides(C, top) {   // ±tol window behind each disagreement, from the signal lanes down to the key-press lane
  const keys = lane("keys"), bot = keys ? keys.y + keys.h : LAY.H, a = lowerBound(C.itT, view.t0 - 1), b = lowerBound(C.itT, view.t0 + view.span + 1);
  for (let i = a; i < b; i++) { const it = C.items[i]; if (it.type === "match") continue;
    ctx.fillStyle = CMPCOL[it.type] + (i === cmpCur ? "30" : "18"); ctx.fillRect(X(it.t - C.tol), top, X(it.t + C.tol) - X(it.t - C.tol), bot - top); }
  const it = cmpCur !== null ? C.items[cmpCur] : null;
  if (it) { ctx.strokeStyle = "#ffffffaa"; ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
    for (const t of [it.d, it.k]) if (t != null) { ctx.beginPath(); ctx.moveTo(X(t) + .5, top); ctx.lineTo(X(t) + .5, LAY.H); ctx.stroke(); }
    ctx.setLineDash([]); }
}
function cmpHit(x, l) {   // the item under the mouse in the match / key-press / detector lane
  const C = cmpLive(); if (!C) return null;
  const t = Tx(x), a = lowerBound(C.itT, t - C.tol - 0.5), b = lowerBound(C.itT, t + C.tol + 0.5);
  let best = null, bd = 9;
  for (let i = a; i < b; i++) { const it = C.items[i];
    const xs = l.k === "keys" ? [it.k] : l.det ? [it.d] : it.type === "match" ? [it.d, it.k, (it.d + it.k) / 2] : [it.t];
    for (const tt of xs) if (tt != null) { const d = Math.abs(X(tt) - x); if (d < bd) { bd = d; best = i; } } }
  return best;
}

// ---- navigation and verdicts
const cmpFilt = () => $("#cmpFilter").value;
const cmpNav = (it) => !it.before;   // rows J / K / auto-advance may go to
function cmpVisible(it) { const f = cmpFilt(); if (f === "recheck") return RECHECK.has(catOf(it.k)?.cat); if (f === "newmiss") return !!it.byFilter; return f === "all" || (f === "dis" ? it.type !== "match" : f === "todo" ? it.type !== "match" && !R?.decisions?.[it.id] : it.type === f); }
function cmpGo(i) {
  const C = cmpLive(); const it = C?.items[i]; if (!it) return;
  cmpSel = { id: it.id, type: it.type, t: it.t };
  if (it.before) { cmpCur = i; renderCmpList(); renderSelCard(); flash("before the video starts: open it in the Audio tab", "#8b95a3"); return; }
  cmpCur = i; const tc = it.type === "match" ? (it.d + it.k) / 2 : it.t;
  loop = null; if (view.span > 30) view.span = 8;
  seek(Math.max(tMin(), tc - 1)); loop = { a: Math.max(tMin(), tc - 1), b: tc + 1 };
  view.t0 = clamp(tc - view.span / 2, 0, Math.max(tMin(), duration() - view.span));
  if (!playing()) togglePlay();
  renderCmpList(); renderSelCard(); draw();
}
function cmpStep(dir) {
  const C = cmpLive(); if (!C) return;
  const idx = C.items.map((_, i) => i).filter((i) => cmpVisible(C.items[i]) && cmpNav(C.items[i]));
  if (!idx.length) { flash("nothing in this list", "#8b95a3"); return; }
  const ref = cmpCur !== null ? C.items[cmpCur].t : now();
  const i = dir > 0 ? idx.find((i) => C.items[i].t > ref + 1e-4) : [...idx].reverse().find((i) => C.items[i].t < ref - 1e-4);
  if (i === undefined) { flash(dir > 0 ? "end of list" : "start of list", "#8b95a3"); return; }
  cmpGo(i);
}
function cmpReplay() {
  if (playing()) { togglePlay(); return; }
  if (cmpCur !== null && cmpLive()) cmpGo(cmpCur); else togglePlay();
}
function cmpDecide(v) {
  const C = cmpLive(); const it = C && cmpCur !== null ? C.items[cmpCur] : null;
  if (!it) { flash("pick a row first (J = next)", "#8b95a3"); return; }
  if (!R) { flash("start a review first", "#f5b942"); const b = $("#decStart"); b.classList.remove("pulse"); void b.offsetWidth; b.classList.add("pulse"); return; }
  pushUndo();
  R.decisions = R.decisions || {}; R.decisions[it.id] = v;
  const T = tol(), times = [it.d, it.k].filter((x) => x != null);
  if (v === "chew") {   // accept the reviewed chew already there, else add one (at the detection if there is one: closer to the sound)
    let best = null; for (const e of R.events) { const dd = Math.min(...times.map((x) => Math.abs(e.t - x))); if (dd <= T && (!best || dd < best.dd)) best = { e, dd }; }
    if (best) best.e.st = "a";
    else { const t = it.d ?? it.k; R.events.push({ id: uid(), t, o: it.d != null ? (TAB === "audio" ? "audio" : "video") : "label", st: "a", t0: t, c: 1 }); }
  } else {   // remove only the ONE reviewed chew nearest the event (a neighbouring real chew in fast chewing stays)
    let best = null; for (const e of R.events) { const dd = Math.min(...times.map((x) => Math.abs(e.t - x))); if (dd <= T && (!best || dd < best.dd)) best = { e, dd }; }
    if (best) R.events.splice(R.events.indexOf(best.e), 1);
  }
  changed();
  flash(v === "chew" ? "✓ chew" : "✕ not a chew", v === "chew" ? "#3ecf8e" : "#cfd6df");
  // auto-advance to the next undecided row of the list
  const idx = C.items.map((_, i) => i).filter((i) => cmpVisible(C.items[i]) && cmpNav(C.items[i]) && !R.decisions[C.items[i].id]);
  const nx = idx.find((i) => C.items[i].t > it.t + 1e-4) ?? idx[0];
  if (nx === undefined) { loop = null; flash("everything in this list is decided 🎉", "#3ecf8e"); renderCompare(); }
  else cmpGo(nx);
}

// ---- side panel
function syncCmpSelects() {
  const mirror = (src, dst) => { if (dst.options.length !== src.options.length || [...src.options].some((o, i) => dst.options[i]?.value !== o.value))
    dst.innerHTML = src.innerHTML; dst.value = src.value; };
  mirror($("#tolSel"), $("#cmpTol"));
}
function renderCompare() {
  if (!S || TAB === "review") return;
  syncCmpSelects(); renderLegend();
  const blk = cmpBlock();
  document.body.classList.toggle("cmpBlocked", !!blk);
  if (blk) {
    const h = `<div><b>${blk.msg}</b> <button class="qh" data-help="block" title="Why?">?</button>` +
      (blk.soft ? ` <button class="cmpForceBtn" title="Show the comparison anyway">Show anyway</button>` : "") + `</div>`;
    $("#cmpBlock").innerHTML = h; draw(); return;
  }
  const C = cmpData(), nMiss = C.missedK.length, nExtra = C.extraD.length;
  const P = C.nDet ? C.tp / C.nDet : 0, Rc = C.nKey ? C.tp / C.nKey : 0, F = P + Rc ? 2 * P * Rc / (P + Rc) : 0;
  $("#cmpTitle").textContent = "Agreement";
  const ff = faceFound();
  const warn = TAB === "video" && cmpForce[S.sid] ? (S.sync === "ambiguous" || S.sync === "auto_unreliable" ? "⚠ Sync unverified" : `⚠ Face ${pct(ff)} %`)
    : TAB === "video" && ff != null && ff < 0.8 ? `⚠ Face ${pct(ff)} %` : "";
  $("#cmpWarn").hidden = !warn; $("#cmpWarn").innerHTML = warn ? `${warn} <button class="qh" data-help="facewarn" title="Why?">?</button>` : "";
  $("#cmpCounts").innerHTML = `<div title="key presses${C.nOutside ? ` (+${C.nOutside} outside the video, not counted)` : ""}"><b>${C.nKey}</b><span>Keys${C.nOutside ? "*" : ""}</span></div><div title="detections"><b>${C.nDet}</b><span>Chews</span></div>` +
    `<div class="ok" title="matched pairs"><b>${C.tp}</b><span>Matched</span></div><div class="bad" title="key press, no detection"><b>${nMiss}</b><span>Missed</span></div><div class="ext" title="detection, no key press"><b>${nExtra}</b><span>Extra</span></div>` +
    `<div title="precision ${pct(P)} % · recall ${pct(Rc)} %"><b class="${f1cls(F)}">${pct(F)}</b><span>F1</span></div>`;
  const ms = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x * 1000).toFixed(0)}`;
  $("#cmpOffTxt").innerHTML = C.offs.length ? `<span title="key press − detection: median (middle half)">Offset <b>${ms(C.med)} ms</b> <span class="muted">(${ms(C.q25)}…${ms(C.q75)})</span></span>` : "";
  renderCmpList(); renderSelCard(); renderFeatCard(); drawHist(C); drawStrip(C);
}
function renderCmpList() {
  const C = cmpLive(); if (!C) return;
  const ms = (x) => x == null ? "–" : `${x >= 0 ? "+" : "−"}${Math.abs(x * 1000).toFixed(0)}`;
  let h = `<tr><th>time</th><th></th><th title="key press − detection (ms); ↔ = to the nearest one">Δ ms</th><th title="your verdict">✓/✕</th></tr>`, nDis = 0, nDec = 0, nM = 0, nMDec = 0, nBefore = 0;
  C.items.forEach((it, i) => {
    const dec = R?.decisions?.[it.id];
    if (it.before) nBefore++;
    else if (it.type === "match") { nM++; if (dec) nMDec++; } else { nDis++; if (dec) nDec++; }
    if (!cmpVisible(it)) return;
    const off = it.type === "match" ? ms(it.off) : `<span class="muted" title="to the nearest ${it.type === "missed" ? "detection" : "key press"}">${it.near == null || Math.abs(it.near) > 2 ? "–" : "↔ " + ms(it.near)}</span>`;
    h += `<tr data-i="${i}" class="${i === cmpCur ? "current" : ""}${dec ? " decided" : ""}"><td class="mono">${fmtD(it.t)}</td><td><span class="tag ${it.type}">${CMPSHORT[it.type]}</span>${it.before ? ' <span class="muted small" title="before the video starts: reachable in the Audio tab; not counted">before video</span>' : ""}${it.byFilter ? ' <span class="small" style="color:var(--warn)" title="matched before the feature filters removed its detection">filter</span>' : ""}${it.faceLost ? ' <span class="muted small">face lost</span>' : ""}</td><td class="mono">${off}</td><td>${dec === "chew" ? '<span class="f1good">✓ chew</span>' : dec === "not" ? "✕ not" : ""}</td></tr>`;
  });
  $("#cmpList").innerHTML = h;
  const prog = `<span title="disagreements with a verdict">Decided <b>${nDec}/${nDis}</b></span> · <span title="matched pairs with a verdict">matches ${nMDec}/${nM}</span>` + (nBefore ? ` · <span title="before the video starts: not counted here (use the Audio tab)">${nBefore} before video</span>` : "");
  $("#cmpProgress").innerHTML = `<div class="bar"><i style="width:${nDis ? 100 * nDec / nDis : 0}%"></i></div><span>${prog}</span>`;
  $("#decProg").innerHTML = `<b>${nDec}/${nDis}</b>`; $("#decProg").title = `decided ${nDec} of ${nDis} disagreements · matches ${nMDec}/${nM}` + (nBefore ? ` · ${nBefore} before video` : "");
  // keep the current row in view by scrolling the list box only (scrollIntoView would also scroll the side panel)
  const box = $(".cmpListBox"), cur = $("#cmpList tr.current");
  if (cur) { const y = cur.offsetTop, bh = box.clientHeight; if (y < box.scrollTop + 24 || y > box.scrollTop + bh - 24) box.scrollTop = Math.max(0, y - bh / 3); }
}
function renderSelCard() {
  const C = cmpLive(); const it = C && cmpCur !== null ? C.items[cmpCur] : null;
  $("#decStart").hidden = !!R; $("#decBtns").hidden = !R;
  if (!it) { $("#cmpSelHead").innerHTML = `<span class="muted">— press <b>J</b></span>`; $("#cmpFeatTbl").innerHTML = ""; drawSnippet(null); return; }
  const dec = R?.decisions?.[it.id];
  const ms = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x * 1000).toFixed(0)} ms`;
  $("#cmpSelHead").innerHTML = `<span class="tag ${it.type}">${CMPSHORT[it.type]}</span> <span class="mono" title="${TAB === "audio" ? "wav time (video " + fmtT(it.t) + ")" : "video time (wav " + fmtT(it.t - S.offset) + ")"}">${fmtD(it.t)}</span>` +
    (it.type === "match" ? ` <span class="mono" title="key press − detection">${ms(it.off)}</span>` : "") + (dec ? ` <b>${dec === "chew" ? "✓" : "✕"}</b>` : "") +
    ((c) => c ? ` <span class="catLine" title="Key-press evidence (${c.cat}): ${CATTXT[c.cat] || ""}. ${String(c.reason || "").replace(/[<>&"]/g, "")}"><span class="swatch" style="background:${GRP[CATGRP[c.cat]]?.[1] || "#fff"}"></span>${GRP[CATGRP[c.cat]]?.[0] || c.cat}</span>` : "")(catOf(it.k));
  const typ = featTyp(C), fl = featList();
  let h = `<tr><th></th><th title="value here">here</th><th title="typical at matched chews">chew</th><th title="typical between chews">gap</th><th title="white = here · green = chew · grey = gap"></th></tr>`;
  for (const f of fl) {
    const v = featVal(f, anchor(it)), ty = typ[f.key] || {}, fr = (x) => x == null ? null : clamp((x - f.lo) / (f.hi - f.lo), 0, 1) * 100;
    const mk = (x, cls) => x == null ? "" : `<i class="${cls}" style="left:${fr(x)}%"></i>`;
    h += `<tr title="${f.help}"><td><span class="swatch" style="background:${f.color}"></span>${featShort(f)}</td><td class="mono"><b>${fmtV(v, f)}</b></td><td class="mono f1good">${fmtV(ty.chew, f)}</td><td class="mono muted">${fmtV(ty.gap, f)}</td>` +
      `<td><span class="fbar">${mk(ty.gap, "g")}${mk(ty.chew, "c")}${mk(v, "v")}</span></td></tr>`;
  }
  $("#cmpFeatTbl").innerHTML = fl.length ? h : `<tr><td class="muted">${FEAT[S.sid + "|" + TAB] === null ? "loading…" : ""}</td></tr>`;
  drawSnippet(it);
}
function renderFeatCard() {   // the folded "Average chew" card (lane toggles moved to the Tracks menu)
  const fl = featList();
  const sel = $("#avgFeat"), prev = sel.value;
  sel.innerHTML = fl.filter((f) => f.agg !== "at" && f.key !== "face").map((f) => `<option value="${f.key}">${featShort(f)}</option>`).join("");
  if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  drawAvg();
}

// ---- small canvases
function fitCanvas(c, h) { const dpr = devicePixelRatio || 1, w = c.clientWidth || 300;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); } const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); return [g, w, h]; }
function drawHist(C) {
  const [g, w, h] = fitCanvas($("#cmpHist"), 56); g.clearRect(0, 0, w, h);
  const T = C.tol, bw = 0.01, nb = Math.round(2 * T / bw), cnt = new Array(nb).fill(0);
  for (const o of C.offs) cnt[clamp(Math.floor((o + T) / bw), 0, nb - 1)]++;
  const mx = Math.max(1, ...cnt), x = (o) => 4 + (o + T) / (2 * T) * (w - 8), ph = h - 14;
  g.fillStyle = "#3ecf8eaa"; cnt.forEach((c, i) => { const bh = c / mx * (ph - 4); g.fillRect(x(-T + i * bw) + 0.5, ph - bh, Math.max(1, x(bw) - x(0) - 1), bh); });
  g.fillStyle = "#cfd6df"; g.fillRect(x(0), 0, 1, ph);
  if (C.med != null) { g.fillStyle = "#fff"; g.fillRect(x(C.med) - 1, 0, 2, ph); }
  g.fillStyle = "#8b95a3"; g.font = "10px -apple-system, sans-serif";
  g.textAlign = "left"; g.fillText(`−${(T * 1000).toFixed(0)} ms`, 2, h - 2); g.textAlign = "center"; g.fillText("0 (same time)", x(0), h - 2); g.textAlign = "right"; g.fillText(`+${(T * 1000).toFixed(0)} ms`, w - 2, h - 2);
}
function stripColor(b) { const n = b.match + b.missed + b.extra; if (!n) return "#2a313b"; const a = b.match / n; return a >= 0.85 ? css("--ok") : a >= 0.65 ? css("--warn") : css("--bad"); }
function drawStrip(C) {
  const cvs = $("#cmpStrip"); if (!C || !cvs.clientWidth) return;
  const [g, w, h] = fitCanvas(cvs, 26), n = C.bins.length, bw = w / n;
  C.bins.forEach((b, i) => { g.fillStyle = stripColor(b); g.fillRect(i * bw, 0, Math.max(1, bw - 1), h - 6); });
  g.strokeStyle = css("--accent"); g.lineWidth = 1.5; g.strokeRect(view.t0 / C.total * w, 0.75, Math.max(3, view.span / C.total * w), h - 7);
  g.fillStyle = "#fff"; g.fillRect(now() / C.total * w, h - 6, 2, 6);
}
function drawSnippet(it) {
  const [g, w, h] = fitCanvas($("#cmpSnip"), 84); g.fillStyle = "#0d1014"; g.fillRect(0, 0, w, h);
  if (!it || !S) return;
  const c = anchor(it), t0 = c - 0.3, sx = (t) => (t - t0) / 0.6 * w, sh = 54;
  const f0 = (t0 - S.offset) * 100, f1 = f0 + 60;
  for (const ch of specChunks) { const a = Math.max(f0, ch.c0), b = Math.min(f1, ch.c0 + ch.w); if (b > a) g.drawImage(ch.canvas, a - ch.c0, 0, b - a, 64, (a - f0) / 60 * w, 0, (b - a) / 60 * w, sh); }
  if (ENV) { g.fillStyle = "#7fb3d5"; const mid = sh + (h - sh) / 2;
    for (let px = 0; px < w; px++) { const i = Math.floor(f0 + px / w * 60); if (i < 0 || i >= ENV.length) continue; const hh = ENV[i] / 255 * ((h - sh) / 2 - 1); g.fillRect(px, mid - hh, 1, Math.max(1, 2 * hh)); } }
  const line = (t, col, lab) => { if (t == null) return; const x = sx(t); g.fillStyle = col; g.fillRect(x - 1, 0, 2, h); g.font = "bold 10px -apple-system, sans-serif"; g.fillText(lab, Math.min(w - 40, x + 3), 11); };
  line(it.d, TAB === "audio" ? css("--audio") : css("--video"), "detection");
  line(it.k, "#fff", "key press");
  g.fillStyle = "#8b95a3"; g.font = "10px -apple-system, sans-serif"; g.fillText("−0.3 s", 2, h - 2); g.textAlign = "right"; g.fillText("+0.3 s", w - 2, h - 2); g.textAlign = "left";
}
function drawAvg() {
  const cvs = $("#avgCanvas"), C = cmpLive(), f = featList().find((x) => x.key === $("#avgFeat").value);
  const [g, w, h] = fitCanvas(cvs, 90); g.clearRect(0, 0, w, h);
  if (!C || !f) { $("#avgNote").textContent = ""; return; }
  const N = 41, span = 0.5, y = (v) => h - 12 - (clamp(v, f.lo, f.hi) - f.lo) / (f.hi - f.lo) * (h - 18), x = (k) => k / (N - 1) * w;
  const groups = { match: [], missed: [], extra: [] };
  for (const it of C.items) groups[it.type].push(anchor(it));
  g.fillStyle = "#cfd6df55"; g.fillRect(w / 2, 0, 1, h - 12);
  const notes = [];
  for (const [type, ts] of Object.entries(groups)) {
    if (!ts.length) continue;
    const acc = new Array(N).fill(0), cnt = new Array(N).fill(0);
    for (const t of ts) for (let k = 0; k < N; k++) { const i = Math.round((t - span + k * 2 * span / (N - 1) - f.t0) / f.dt); if (i >= 0 && i < f.v.length) { acc[k] += f.v[i]; cnt[k]++; } }
    g.strokeStyle = CMPCOL[type]; g.lineWidth = 2; g.beginPath(); for (let k = 0; k < N; k++) { const v = cnt[k] ? acc[k] / cnt[k] : f.lo; k ? g.lineTo(x(k), y(v)) : g.moveTo(x(k), y(v)); } g.stroke();
    notes.push(`<span style="color:${CMPCOL[type]}">${CMPNAME[type]} (${ts.length})</span>`);
  }
  g.fillStyle = "#8b95a3"; g.font = "10px -apple-system, sans-serif"; g.fillText("−0.5 s", 2, h - 1); g.textAlign = "center"; g.fillText("event", w / 2, h - 1); g.textAlign = "right"; g.fillText("+0.5 s", w - 2, h - 1); g.textAlign = "left";
  $("#avgNote").innerHTML = "mean " + f.name + " around: " + notes.join(" · ");
}

// ---- wiring
document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
$("#cmpTol").onchange = () => { $("#tolSel").value = $("#cmpTol").value; $("#tolSel").onchange(); draw(); };
$("#cmpFilter").onchange = () => renderCmpList();
$("#cmpPrev").onclick = () => cmpStep(-1); $("#cmpNext").onclick = () => cmpStep(1);
$("#cmpList").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-i]"); if (tr) cmpGo(+tr.dataset.i); });
document.addEventListener("click", (e) => { if (e.target.closest && e.target.closest(".cmpForceBtn") && S) { cmpForce[S.sid] = true; CMP = null; renderCompare(); resizeCanvas(); } });
$("#cmpStrip").addEventListener("click", (e) => { const C = cmpLive(); if (!C) return; const r = e.target.getBoundingClientRect(), i = Math.floor((e.clientX - r.left) / r.width * C.bins.length);
  const t = i * C.BIN; view.t0 = clamp(t - 1, 0, Math.max(tMin(), duration() - view.span)); seek(t); });
$("#cmpStrip").addEventListener("mousemove", (e) => { const C = cmpLive(); if (!C) return; const r = e.target.getBoundingClientRect(), i = clamp(Math.floor((e.clientX - r.left) / r.width * C.bins.length), 0, C.bins.length - 1), b = C.bins[i];
  e.target.title = `${fmtD(i * C.BIN).slice(0, -4)}–${fmtD((i + 1) * C.BIN).slice(0, -4)}: ${b.match} matched, ${b.missed} missed by detector, ${b.extra} no key press`; });
$("#avgFeat").onchange = drawAvg;
// the small panel canvases are drawn at their CSS width: redraw them after a resize (else they stretch)
let cmpResizeT = null;
addEventListener("resize", () => { clearTimeout(cmpResizeT); cmpResizeT = setTimeout(() => { const C = cmpLive(); if (C) { drawHist(C); drawAvg(); renderSelCard(); } }, 120); });
// the Selected card folds (click its title); remembered per browser
// foldable cards: click the title (not its controls); remembered per card; data-fold="1" = folded by default
document.querySelectorAll(".card.fold").forEach((c) => {
  const v = localStorageGet("fold." + c.id); c.classList.toggle("collapsed", v === null ? c.dataset.fold === "1" : v === "1");
  c.querySelector("h3").addEventListener("click", (e) => { if (e.target.closest("select, button, input, label")) return;
    const f = c.classList.toggle("collapsed"); localStorageSet("fold." + c.id, f ? "1" : "0");
    if (!f) { if (c.id === "cmpSelCard") renderSelCard(); if (c.id === "avgCard") drawAvg(); } });
});
document.querySelectorAll("[data-cmp]").forEach((b) => (b.onclick = () => ({ chew: () => cmpDecide("chew"), not: () => cmpDecide("not"), prev: () => cmpStep(-1), next: () => cmpStep(1), replay: cmpReplay, undo, redo })[b.dataset.cmp]()));
document.querySelectorAll("[data-start]").forEach((b) => (b.onclick = () => { if (!S || R) return; beginReview(b.dataset.start); renderCompare(); }));

// ------------------------------------------------------------------ "hear it": what a feature listens to
// mode: low / crack (live band-pass in the browser) or transient / bgsub (server-rendered audio). A/B: A = filtered, B = original.
let hearState = { mode: "", feat: "" }, hearAB = "A";
const HEARENV = {};
const HEAR_SHORT = { low: "Rumble", crack: "Crack", transient: "Transients", bgsub: "No background" };
const HEAR_NAME = { low: "rumble band 30–250 Hz", crack: "crack band 1–8 kHz", transient: "transients: short bursts that fall fast", bgsub: "rumble minus its 2 s background" };
const hearMode = () => hearState.mode;
const hearAudible = () => hearAB === "A" ? hearState.mode : "";
const hearLaneName = () => `🎧 ${HEAR_SHORT[hearMode()] || ""}` + (hearAB === "B" ? " (B: original playing)" : "");
function hearReset() { hearState = { mode: "", feat: "" }; hearAB = "A"; hearApply(); }
function hearSet(feat, mode) {
  hearState = hearState.feat === feat ? { mode: "", feat: "" } : { mode, feat }; hearAB = "A"; hearApply();
}
$("#hearChip").onclick = () => { hearState = { mode: "", feat: "" }; hearAB = "A"; hearApply(); };
$("#hearOnlyAudio").onchange = (e) => localStorageSet("hearOnlyAudio", e.target.checked ? "1" : "0");
function hearToggleAB() { if (!hearMode()) { flash("pick a 🎧 Hear filter first", "#8b95a3"); return; } hearAB = hearAB === "A" ? "B" : "A"; hearApply(); flash(hearAB === "A" ? "A: filtered" : "B: original", "#f5b942"); }
async function hearApply() {
  if (!S) return;
  const m = hearAudible(), server = m === "transient" || m === "bgsub";
  setMicUrl(server ? `/media/hear/${S.sid}?mode=${m}` : `/media/audio/${S.sid}`);
  wireHear(); renderHear(); resizeCanvas();
  const k = S.sid + "|" + hearMode();
  if (hearMode() && !(k in HEARENV)) { HEARENV[k] = null;
    try { const r = await fetch(`/api/session/${S.sid}/hear_env?mode=${hearMode()}`); HEARENV[k] = r.ok ? new Uint8Array(await r.arrayBuffer()) : null; } catch (e) { console.error(e); } }
  renderHear(); resizeCanvas();
}

// ------------------------------------------------------------------ chew features ranked by AUC: per-detection filters
let CANDS = {}, cfOn = new Set();
async function loadCands() {
  if (!S) return; const sid = S.sid; cfOn = new Set();
  if (!(sid in CANDS)) { CANDS[sid] = null;
    try { const r = await fetch(`/api/session/${sid}/cands`); CANDS[sid] = r.ok ? await r.json() : { features: [], cands: null }; } catch (e) { console.error(e); CANDS[sid] = { features: [], cands: null }; } }
  if (S && S.sid === sid) { CMP = null; renderCF(); renderCompare(); }
}
const cfData = () => (S && CANDS[S.sid]) || null;
const cfKey = () => [...cfOn].sort().join(",");
const cfPass = (f, v) => v != null && (f.op === "<" ? v < f.thr : v >= f.thr);
let cfMapCache = { key: "", idx: null };
function cfIndex(dets) {   // detection -> its burst candidate: highest-hL candidate in [t-0.20, t+0.05] s (as the label analysis ties labels to bursts)
  const D = cfData(); if (!D || !D.cands) return null;
  const key = S.sid + "|" + dets.length + "|" + (dets[0] ?? "") + "|" + (dets[dets.length - 1] ?? "");
  if (cfMapCache.key === key) return cfMapCache.idx;
  const ct = D.cands.t, hl = D.cands.hL, idx = dets.map((t) => { let b = -1; for (let i = lowerBound(ct, t - 0.2); i < ct.length && ct[i] <= t + 0.05; i++) if (b < 0 || hl[i] > hl[b]) b = i; return b; });
  cfMapCache = { key, idx }; return idx;
}
function cfFilter(dets, on = cfOn) {   // {kept, removed} or null when no filter is on
  const D = cfData(); if (!on.size || !D || !D.cands) return null;
  const idx = cfIndex(dets), fs = D.features.filter((f) => on.has(f.key)), kept = [], removed = [];
  dets.forEach((t, n) => { const i = idx[n]; (i >= 0 && fs.every((f) => cfPass(f, D.cands[f.key][i])) ? kept : removed).push(t); });
  return { kept, removed };
}
function cfF1(dets) { const s = prf(dets, S.labels, tol()); return s; }
function renderCF() {   // Filters card: features ranked by AUC; ☑ keeps detections whose burst passes the threshold
  const box = $("#cfBody"); if (!box || !S) return;
  const D = cfData();
  if (!D) { box.innerHTML = `<div class="small muted">loading…</div>`; return; }
  if (!D.features.length || !D.cands) { box.innerHTML = `<div class="small muted">No data <button class="qh" data-help="filters">?</button></div>`; return; }
  let h = "";
  for (const f of D.features) {
    const u = f.key === "w6" ? " s" : f.key === "rel" || f.key === "phres" ? "" : " dB";
    h += `<label class="cfRow" title="${f.plain} (AUC ${f.auc.toFixed(3)}; keep if ${f.key} ${f.op} ${f.thr}${u})"><input type="checkbox" data-cf="${f.key}" ${cfOn.has(f.key) ? "checked" : ""}>` +
      `<span class="cfName">${CF_SHORT[f.key] || f.key} <small>${f.op === "<" ? "<" : "≥"} ${f.thr}${u}</small></span><span class="cfAuc"><i style="width:${(f.auc - 0.5) / 0.5 * 100}%"></i><span>${f.auc.toFixed(2)}</span></span></label>`;
  }
  h += `<div id="cfStats" class="small"></div><canvas id="cfStep" title="F1 as the ticked filters are added (AUC order)"></canvas>`;
  box.innerHTML = h; renderCFStats();
}
const CF_SHORT = { dec: "Decay", dom: "Dominant", rel: "Level", promL: "Prominence", hL: "Above bg", w6: "Short", dip: "Dip after", phres: "Rhythm", crack: "Crack" };
function renderCFStats() {
  const el = $("#cfStats"); if (!el || !S) return;
  const D = cfData(), dets = audioPreds(); if (!D || !D.cands) { el.textContent = ""; return; }
  const s0 = cfF1(dets), fl = cfFilter(dets);
  if (!fl) { el.innerHTML = `<span class="muted">${dets.length} chews · F1 ${pct(s0.F)}</span>`; drawCFStep([]); return; }
  const s1 = cfF1(fl.kept), C = cmpLive();
  el.innerHTML = `<span title="detections kept / all">Kept <b>${fl.kept.length}</b>/${dets.length}</span> · <span title="key presses that lost their detection">Missed <b>+${C ? C.newMiss.size : 0}</b></span> · ` +
    `<span title="P ${pct(s0.P)} → ${pct(s1.P)} · R ${pct(s0.R)} → ${pct(s1.R)}">F1 ${pct(s0.F)} → <b class="${f1cls(s1.F)}">${pct(s1.F)}</b></span>`;
  const order = D.features.filter((f) => cfOn.has(f.key)), steps = [{ k: "none", F: s0.F }]; const on = new Set();
  for (const f of order) { on.add(f.key); const r = cfFilter(dets, on); steps.push({ k: CF_SHORT[f.key] || f.key, F: cfF1(r.kept).F }); }
  drawCFStep(steps);
}
function drawCFStep(steps) {
  const c = $("#cfStep"); if (!c) return; c.hidden = steps.length < 2; if (c.hidden) return;
  const [g, w, h] = fitCanvas(c, 70); g.clearRect(0, 0, w, h);
  const lo = Math.max(0, Math.min(...steps.map((s) => s.F)) - 0.05), hi = Math.min(1, Math.max(...steps.map((s) => s.F)) + 0.03);
  const bw = w / steps.length, y = (F) => h - 14 - (F - lo) / (hi - lo) * (h - 26);
  g.font = "10px -apple-system, sans-serif"; g.textAlign = "center";
  steps.forEach((s, i) => { const x = i * bw;
    g.fillStyle = i === 0 ? "#8b95a3" : s.F >= steps[i - 1].F ? "#3ecf8e" : "#ff6b6b"; g.fillRect(x + 4, y(s.F), bw - 8, h - 14 - y(s.F));
    g.fillStyle = "#e6e9ee"; g.fillText((100 * s.F).toFixed(1), x + bw / 2, y(s.F) - 2); g.fillStyle = "#8b95a3"; g.fillText(i ? "+" + s.k : "none", x + bw / 2, h - 2); });
  g.textAlign = "left";
}
document.addEventListener("change", (e) => { const k = e.target.dataset?.cf; if (!k) return; e.target.checked ? cfOn.add(k) : cfOn.delete(k); CMP = null; renderCFStats(); renderCompare(); draw(); });
document.addEventListener("click", (e) => { const b = e.target.closest && e.target.closest("[data-hearmode]"); if (b) { ensureAudioGraph(); hearSet(b.dataset.hearmode, b.dataset.hearmode); return; }
  if (e.target.closest && e.target.closest("#hearAB")) hearToggleAB(); });
function renderHear() {
  const chip = $("#hearChip"); chip.hidden = !hearMode();
  chip.textContent = hearMode() ? `🎧 ${HEAR_SHORT[hearMode()]}${hearAB === "B" ? " (B)" : ""} ✕` : "";
  $("#hearOnlyAudio").checked = localStorageGet("hearOnlyAudio") === "1";
  document.querySelectorAll("[data-hearmode]").forEach((b) => b.classList.toggle("on", hearState.mode === b.dataset.hearmode));
  const ab = $("#hearAB"); ab.disabled = !hearMode(); ab.textContent = hearMode() ? (hearAB === "A" ? "A filtered" : "B original") : "A/B"; ab.classList.toggle("on", hearAB === "B");
}

// ------------------------------------------------------------------ live audio visualizer (what the contact mic plays)
let vizBuf = null, vizTime = null, vizLut = null;
function placeViz() { const home = TAB === "audio" ? $("#vizHome") : $("#vizCardHome"); if ($("#viz").parentElement !== home) home.appendChild($("#viz")); }
// the visualizer is a player view: a log-frequency spectrogram of the session around the playhead (past left,
// upcoming right of the NOW line at 1/3), the key presses / detections as markers that approach NOW, a flash when one
// crosses it, and the live band meters + oscilloscope of what you hear in a slim strip below. Click = seek.
const VIZ_SPAN = 6, VIZ_NOW = 1 / 3;
let vizPrevT = null, vizFlash = null, vizLast = null, logChunks = null, logSid = "";
const VIZSPEC = {};   // "<sid>|<mode>" -> {fps, rows, chunks} | null (loading): STFT log-frequency spectrogram (mode = hear filter or "")
const vizSpecKey = () => S ? `${S.sid}|${hearAudible()}` : "";
async function loadVizSpec() {
  const k = vizSpecKey(); if (!k || k in VIZSPEC) return; const [sid, mode] = k.split("|"); VIZSPEC[k] = null;
  try { const r = await fetch(`/api/session/${sid}/vizspec?mode=${mode}`); if (!r.ok) throw new Error(r.status);
    const rows = +r.headers.get("X-Rows") || 128, fps = +r.headers.get("X-Fps") || 50, B = new Uint8Array(await r.arrayBuffer()), N = B.length / rows, lut = vizLut || (vizLut = colormap()), chunks = [];
    for (let c0 = 0; c0 < N; c0 += 4096) { const w = Math.min(4096, N - c0), oc = document.createElement("canvas"); oc.width = w; oc.height = rows;
      const g = oc.getContext("2d"), im = g.createImageData(w, rows);
      for (let x = 0; x < w; x++) for (let y = 0; y < rows; y++) { const v = B[(c0 + x) * rows + (rows - 1 - y)], q = (y * w + x) * 4; im.data[q] = lut[v * 3]; im.data[q + 1] = lut[v * 3 + 1]; im.data[q + 2] = lut[v * 3 + 2]; im.data[q + 3] = 255; }
      g.putImageData(im, 0, 0); chunks.push({ c0, w, canvas: oc }); }
    VIZSPEC[k] = { rows, fps, chunks }; vizKey = "";
  } catch (e) { console.error(e); delete VIZSPEC[k]; }
}
const MEL = (f) => 2595 * Math.log10(1 + f / 700);
const VIZ_ROWS = 160;
function buildLogChunks() {   // log-frequency (20 Hz-8 kHz) copies of the log-mel spectrogram chunks
  logChunks = []; logSid = S.sid; if (!specChunks.length) return;
  const m0 = MEL(20), m1 = MEL(8000), lut = vizLut || (vizLut = colormap());
  const rowBin = Array.from({ length: VIZ_ROWS }, (_, y) => clamp(Math.round((MEL(20 * Math.pow(400, (VIZ_ROWS - 1 - y) / (VIZ_ROWS - 1))) - m0) / (m1 - m0) * 63), 0, 63));
  const N = SPEC.length / 64;
  for (const c of specChunks) {
    const oc = document.createElement("canvas"); oc.width = c.w; oc.height = VIZ_ROWS;
    const g = oc.getContext("2d"), im = g.createImageData(c.w, VIZ_ROWS);
    for (let x = 0; x < c.w; x++) { const fr = c.c0 + x; if (fr >= N) break;
      for (let y = 0; y < VIZ_ROWS; y++) { const v = SPEC[fr * 64 + rowBin[y]], k = (y * c.w + x) * 4; im.data[k] = lut[v * 3]; im.data[k + 1] = lut[v * 3 + 1]; im.data[k + 2] = lut[v * 3 + 2]; im.data[k + 3] = 255; } }
    g.putImageData(im, 0, 0); logChunks.push({ c0: c.c0, w: c.w, canvas: oc });
  }
}
function vizEvents(t0, t1) {   // [time, colour, word, row] of the comparison items (or key presses) with time in (t0, t1]
  const C = cmpLive(), out = [];
  if (C) { for (let i = lowerBound(C.itT, t0 + 1e-6); i < C.itT.length && C.itT[i] <= t1; i++) out.push([C.items[i].t, CMPCOL[C.items[i].type], CMPWORD[C.items[i].type], C.items[i]]); }
  else if (S) for (let i = lowerBound(S.labels, t0 + 1e-6); i < S.labels.length && S.labels[i] <= t1; i++) out.push([S.labels[i], "#f2f2f2", "KEY", null]);
  return out;
}
let vizKey = "", vizLastDraw = 0;
function drawViz(force = false) {
  const v = $("#viz"); if (!v || v.offsetParent === null || !S) return;
  const sc = $("#vizSpec"), dpr = devicePixelRatio || 1, w = Math.round(sc.clientWidth * dpr), h = Math.round(sc.clientHeight * dpr);
  if (!w || !h) return;
  const pl = playing(), key = `${S.sid}|${now()}|${w}x${h}|${hearAudible()}|${CMP?.key}|${VIZSPEC[vizSpecKey()] ? 1 : 0}|${TAB}`;
  if (!pl && !force && key === vizKey && !(vizFlash && performance.now() < vizFlash.until + 50)) return;   // paused and nothing changed
  if (pl && performance.now() - vizLastDraw < 30) return;   // ~30 fps while playing is enough for the visualizer
  vizLastDraw = performance.now();
  vizKey = key; v.classList.toggle("paused", !pl);
  if (sc.width !== w || sc.height !== h) { sc.width = w; sc.height = h; }
  if (!vizLut) vizLut = colormap();
  loadVizSpec();
  const VS = VIZSPEC[vizSpecKey()] || VIZSPEC[S.sid + "|"];
  if (!VS && (logSid !== S.sid || !logChunks)) buildLogChunks();
  const g = sc.getContext("2d"), gut = Math.round(40 * dpr), ww = w - gut, t = now(), t0 = t - VIZ_SPAN * VIZ_NOW;
  const X_ = (tt) => (tt - t0) / VIZ_SPAN * ww, fy = (f) => (h - 1) - Math.log(f / 20) / Math.log(400) * (h - 1);
  g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = "#05070a"; g.fillRect(0, 0, w, h);
  g.imageSmoothingEnabled = true;
  // frame k is centred on k / fps (wav time): it covers [k − 0.5, k + 0.5) / fps
  const fps = VS ? VS.fps : 100, rows = VS ? VS.rows : VIZ_ROWS, f0 = (t0 - S.offset) * fps + 0.5, f1 = f0 + VIZ_SPAN * fps;
  for (const c of (VS ? VS.chunks : logChunks)) { const a = Math.max(f0, c.c0), b = Math.min(f1, c.c0 + c.w); if (b <= a) continue;
    g.drawImage(c.canvas, a - c.c0, 0, b - a, rows, (a - f0) / (f1 - f0) * ww, 0, (b - a) / (f1 - f0) * ww, h); }
  const fe0 = (t0 - S.offset) * 100;
  // what you hear: dim outside a live band; the processed envelope for the rendered modes
  const hm = hearAudible();
  if (hm && !VIZSPEC[vizSpecKey()] && (hm === "low" || hm === "crack")) { const [lo, hi] = hm === "low" ? [30, 250] : [1000, 8000]; g.fillStyle = "rgba(0,0,0,.6)"; g.fillRect(0, 0, ww, fy(hi)); g.fillRect(0, fy(lo), ww, h - fy(lo)); }
  else if (hm && !VIZSPEC[vizSpecKey()] && HEARENV[S.sid + "|" + hm]) { const E = HEARENV[S.sid + "|" + hm]; g.fillStyle = "rgba(245,185,66,.85)";
    for (let px = 0; px < ww; px += 2) { const fr = Math.floor(fe0 + 0.5 + px / ww * VIZ_SPAN * 100); if (fr < 0 || fr >= E.length) continue; const hh = E[fr] / 255 * h * 0.35; g.fillRect(px, h - hh, 2, hh); } }
  g.fillStyle = "#ffffff26"; for (const bf of [30, 250, 1000, 8000]) g.fillRect(0, Math.round(fy(bf)), ww, Math.max(1, dpr));
  // past shading, markers, NOW line
  g.fillStyle = "rgba(0,0,0,.28)"; g.fillRect(0, 0, X_(t), h);
  const ft = Math.round(11 * dpr); g.font = `bold ${ft}px -apple-system, sans-serif`;
  const keys = S.labels, dets = TAB === "video" ? S.video_chews : audioPreds(), dcol = TAB === "video" ? css("--video") : css("--audio");
  for (let i = lowerBound(keys, t0); i < keys.length && keys[i] < t0 + VIZ_SPAN; i++) { const x = X_(keys[i]); g.fillStyle = "#fff"; g.fillRect(x - dpr, 0, 2 * dpr, 16 * dpr); }
  for (let i = lowerBound(dets, t0); i < dets.length && dets[i] < t0 + VIZ_SPAN; i++) { const x = X_(dets[i]); g.fillStyle = dcol; g.fillRect(x - dpr, h - 16 * dpr, 2 * dpr, 16 * dpr); }
  for (const [et, c, word, it] of vizEvents(t0, t0 + VIZ_SPAN)) { if (!it || it.type === "match") continue; const x = X_(et); g.fillStyle = c + "aa"; g.fillRect(x - dpr, 16 * dpr, 2 * dpr, h - 32 * dpr); }
  if (vizPrevT !== null && t > vizPrevT && t - vizPrevT < 0.5 && playing()) { const ev = vizEvents(vizPrevT, t); if (ev.length) { const [, c, word] = ev[ev.length - 1]; vizFlash = { c, word, until: performance.now() + 450 }; } }
  vizPrevT = t;
  const nx = X_(t);
  if (vizFlash && performance.now() < vizFlash.until) { g.fillStyle = vizFlash.c; g.font = `800 ${Math.round(26 * dpr)}px -apple-system, sans-serif`; g.textAlign = "left"; g.fillText(vizFlash.word, nx + 8 * dpr, h * 0.5); g.font = `bold ${ft}px -apple-system, sans-serif`; }
  g.fillStyle = "#fff"; g.fillRect(nx - 1.5 * dpr, 0, 3 * dpr, h);
  const tShow = dispT(t), lab = fmtT(tShow), tw = g.measureText(lab).width; g.fillStyle = "#fff"; g.fillRect(nx - tw / 2 - 4 * dpr, h - 18 * dpr, tw + 8 * dpr, 16 * dpr);
  g.fillStyle = "#000"; g.textAlign = "center"; g.fillText(lab, nx, h - 6 * dpr); g.textAlign = "left";
  // frequency gutter
  g.fillStyle = "#0d1014"; g.fillRect(ww, 0, gut, h); g.font = `${Math.round(10 * dpr)}px -apple-system, sans-serif`;
  for (const [f, l_, c] of [[30, "30", "#ffb347"], [250, "250", "#ffb347"], [1000, "1k", "#7ee0ff"], [8000, "8k", "#7ee0ff"]]) { g.fillStyle = c; g.fillText(l_, ww + 4 * dpr, clamp(fy(f) + 4 * dpr, 10 * dpr, h - 2)); }
  vizLast = { t0, span: VIZ_SPAN, ww: ww / dpr, nowX: nx / dpr, t };
  $("#vizTitle").textContent = `Contact mic: now ${fmtT(tShow)}`; $("#vizTitle").title = TAB === "audio" ? "wav (contact-mic) time" : "video time";
  $("#vizHearTag").innerHTML = hm ? `🎧 <b>${HEAR_SHORT[hm]}</b>` : hearMode() ? `🎧 <b>original</b> (B)` : "🎧 original";
  if (!analyser) return;
  const n = analyser.frequencyBinCount, sr = actx.sampleRate;
  if (!vizBuf || vizBuf.length !== n) { vizBuf = new Float32Array(n); vizTime = new Float32Array(2048); }
  analyser.getFloatFrequencyData(vizBuf);
  // band meters
  const bandDb = (lo, hi) => { let p = 0, c = 0; for (let b = Math.max(1, Math.floor(lo / (sr / 2) * n)); b <= Math.min(n - 1, Math.ceil(hi / (sr / 2) * n)); b++) { p += Math.pow(10, vizBuf[b] / 10); c++; } return c ? 10 * Math.log10(p + 1e-14) : -140; };
  const [gm, mw, mh] = fitCanvas($("#vizMeters"), $("#vizMeters").clientHeight || 70); gm.clearRect(0, 0, mw, mh);
  [["rumble 30–250", bandDb(30, 250), "#ffb347"], ["crack 1–8k", bandDb(1000, 8000), "#7ee0ff"], ["all", bandDb(20, 8000), "#cfd6df"]].forEach(([lab, db, c], i) => {
    const y = 4 + i * (mh - 8) / 3, fr = clamp((db + 90) / 70, 0, 1);
    const bh = Math.min(12, (mh - 8) / 3 - 2);
    gm.fillStyle = "#1a1f26"; gm.fillRect(76, y, mw - 120, bh); gm.fillStyle = c; gm.fillRect(76, y, (mw - 120) * fr, bh);
    gm.fillStyle = "#cfd6df"; gm.font = "10px -apple-system, sans-serif"; gm.fillText(lab, 2, y + bh - 2); gm.fillText(isFinite(db) && db > -139 ? db.toFixed(0) + " dB" : "–", mw - 40, y + bh - 2); });
  // oscilloscope
  analyser.getFloatTimeDomainData(vizTime);
  const [go, ow, oh] = fitCanvas($("#vizScope"), $("#vizScope").clientHeight || 70); go.clearRect(0, 0, ow, oh);
  go.strokeStyle = "#2e3742"; go.beginPath(); go.moveTo(0, oh / 2); go.lineTo(ow, oh / 2); go.stroke();
  let pk = 1e-4; for (const x of vizTime) pk = Math.max(pk, Math.abs(x));
  go.strokeStyle = "#7fb3d5"; go.lineWidth = 1.2; go.beginPath();
  for (let i = 0; i < vizTime.length; i++) { const x = i / (vizTime.length - 1) * ow, y = oh / 2 - vizTime[i] / Math.max(pk, 0.05) * (oh / 2 - 3); i ? go.lineTo(x, y) : go.moveTo(x, y); }
  go.stroke(); go.fillStyle = "#8b95a3"; go.font = "10px -apple-system, sans-serif"; go.fillText(`${(vizTime.length / sr * 1000).toFixed(0)} ms`, 3, 11);
}

// ------------------------------------------------------------------ timeline bar: Tracks menu, hide / show, guide
const tlHidden = () => localStorageGet("tlHidden." + TAB) === "1";
function applyTlHidden() {
  const hid = tlHidden(); document.body.classList.toggle("tlHidden", hid);
  $("#btnTlHide").textContent = hid ? "▴ Show" : "▾ Hide";
  if (!hid) resizeCanvas();
}
function toggleTimeline() { localStorageSet("tlHidden." + TAB, tlHidden() ? "0" : "1"); applyTlHidden(); }
function renderTracksMenu() {
  const groups = {};
  for (const t of trackList()) (groups[t.group] ||= []).push(t);
  let h = "";
  for (const g of ["Audio", "Features", "Video", "Pipeline", "Annotation"]) { if (!groups[g]) continue;
    h += `<h4>${g}</h4>` + groups[g].map((t) => `<label><input type="checkbox" data-track="${t.id}" ${trackOn(t.id) ? "checked" : ""}> ${t.label}</label>`).join("");
    if (g === "Annotation" && TAB === "audio" && S?.label_cats) h += `<label title="colour each key press by what the label analysis found at it"><input type="checkbox" id="catColor" ${localStorageGet("catColor") !== "0" ? "checked" : ""}> colour key presses by evidence</label>`; }
  if (TAB !== "review" && FEAT[S?.sid + "|" + TAB] === null) h += `<div class="small muted">feature lanes loading…</div>`;
  h += `<div class="tmFoot small"><a href="#" data-tm="all">show all</a><a href="#" data-tm="reset">reset to default</a><span class="spacer"></span><a href="#" data-tm="close">close</a></div>`;
  $("#tracksMenu").innerHTML = h;
}
function toggleTracksMenu(open) { const m = $("#tracksMenu"); m.hidden = open === undefined ? !m.hidden : !open;
  if (!m.hidden) { renderTracksMenu(); m.style.maxHeight = Math.max(120, $("#tlBar").getBoundingClientRect().top - 12) + "px"; } }
$("#vizSpec").addEventListener("click", (e) => { if (!vizLast || !S) return; const r = e.target.getBoundingClientRect(), x = e.clientX - r.left;
  if (x > vizLast.ww) return; seek(vizLast.t0 + x / vizLast.ww * vizLast.span); });
$("#btnTracks").onclick = (e) => { e.stopPropagation(); toggleTracksMenu(); };
$("#btnTlHide").onclick = toggleTimeline;
$("#tracksMenu").addEventListener("change", (e) => {
  if (e.target.id === "catColor") { localStorageSet("catColor", e.target.checked ? "1" : "0"); resizeCanvas(); return; }
  const id = e.target.dataset.track; if (id) { setTrack(id, e.target.checked); resizeCanvas(); if (id.startsWith("p:")) { loadPipeline(); renderPipe(); } }
});
$("#tracksMenu").addEventListener("click", (e) => { const a = e.target.closest("[data-tm]"); if (!a) return; e.preventDefault();
  if (a.dataset.tm === "close") { toggleTracksMenu(false); return; }
  trkSaved[TAB] = {}; if (a.dataset.tm === "all") for (const t of trackList()) trkSaved[TAB][t.id] = true;
  localStorageSet("tracks", JSON.stringify(trkSaved)); renderTracksMenu(); resizeCanvas(); });
document.addEventListener("mousedown", (e) => { if (!$("#tracksMenu").hidden && !e.target.closest("#tracksMenu, #btnTracks")) toggleTracksMenu(false); });

// ---- guide: every symbol drawn as it appears, the visible tracks, mouse and keys
const svg = (inner, w = 64, h = 18) => `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${inner}</svg>`;
const tri = (x, up, c) => up ? `<path d="M${x} 3 L${x - 7} 15 L${x + 7} 15 Z" fill="${c}"/>` : `<path d="M${x} 15 L${x - 7} 3 L${x + 7} 3 Z" fill="${c}"/>`;
const gtick = (x, c, y1 = 1, y2 = 17, w = 2) => `<line x1="${x}" y1="${y1}" x2="${x}" y2="${y2}" stroke="${c}" stroke-width="${w}"/>`;
function guideSymbols(all) {
  const cmp = TAB !== "review", vis = (id) => all || LAY.lanes.some((l) => l.k === id || l.id === id);
  const rows = [];
  const R_ = (on, icon, text) => { if (all || on) rows.push(`<div class="gRow">${icon}<div>${text}</div></div>`); };
  R_(cmp, svg(`<line x1="14" y1="7" x2="44" y2="7" stroke="#3ecf8e" stroke-width="3"/><circle cx="14" cy="7" r="4" fill="#4ec3ff"/><circle cx="44" cy="7" r="4" fill="#fff"/><text x="29" y="17" fill="#3ecf8e" font-size="9" text-anchor="middle" font-weight="bold">+5</text>`),
    `<b>match</b>: the detector (coloured dot) and the key press (annotator, white dot) agree; the number is key press − detection in ms (≈ 0 is normal${medTxt()})`);
  R_(cmp, svg(tri(14, false, "#ff6b6b") + `<text x="26" y="13" fill="#ff6b6b" font-size="9">missed</text>`), "<b>missed by detector</b>: you pressed a key but the detector found nothing within ±tolerance (click to loop)");
  R_(cmp, svg(tri(14, true, "#ff8a3d") + `<text x="26" y="13" fill="#ff8a3d" font-size="9">no key</text>`), "<b>no key press</b>: the detector fired but there is no key press within ±tolerance");
  R_(cmp, svg(gtick(20, "#f2f2f2", 1, 12) + `<rect x="17" y="13" width="6" height="5" fill="#ff6b6b"/>`), "<b>red foot</b> under a key press (evidence colours on): no detection near this key press");
  R_(TAB === "audio" && vis("keys"), svg(Object.values(GRP).map(([, c], i) => gtick(6 + i * 12, c, 2, 16, 3)).join("")),
    "key-press <b>evidence colours</b>: " + Object.values(GRP).map(([n, c]) => `<span style="color:${c}">■</span> ${n}`).join(" · "));
  R_(cmp, svg(`<rect x="10" y="0" width="40" height="18" fill="#ff6b6b30"/>` + gtick(30, "#ff6b6b")), "<b>tolerance band</b>: the ±tolerance window around a disagreement where a match was looked for");
  R_(TAB === "review" && vis("review"), svg(`<path d="M14 3 L22 3 L18 10 Z" fill="#3ecf8e"/>${gtick(18, "#3ecf8e", 3, 17, 1.5)}<path d="M42 3 L50 3 L46 10 Z" fill="#f5b942"/>${gtick(46, "#f5b942", 3, 17, 1.5)}`),
    "<b>reviewed chews</b>: amber = only one model found it (pending) · hollow green = both models agree, nobody has checked it · solid green = accepted by a person; the letter in the triangle is its origin: B both models · V video · A audio · L label · + manual");
  R_(vis("audio"), svg(`<path d="M2 16 Q12 2 22 16 T42 16 T62 16" fill="#4ec3ff40" stroke="#4ec3ff"/>` + gtick(12, "#4ec3ff", 1, 8) + gtick(52, "#ffffff66", 12, 18, 1.5)),
    "<b>audio method</b>: the CNN score curve and a short blue tick per detected chew; faint white ticks at the bottom = the 'compare with' method; grey dashed = removed by feature filters");
  R_(vis("face"), svg(`<path d="M2 12 Q12 2 22 12 T42 12 T62 12" fill="none" stroke="#c78bffcc"/>` + gtick(14, "#c78bff", 1, 8) + gtick(26, "#c78bff66", 1, 4, 1) + gtick(44, "#ff8a3d", 1, 17, 3) + `<rect x="50" y="14" width="12" height="4" fill="#ff6b6b55"/>`),
    "<b>video</b>: jaw wave; tall purple tick = chew (jaw closing), short faint tick = jaw-open peak; thick orange = bite; red bar at the bottom = face lost; purple shading = chewing bout");
  R_(vis("feat"), svg(`<line x1="0" y1="8" x2="64" y2="8" stroke="#3ecf8ecc" stroke-dasharray="5 4"/>`), "<b>typical chew</b> (dashed green) on a feature lane: this session's median value at matched chews");
  R_(true, svg(gtick(20, "#fff", 0, 18, 1.5) + `<line x1="42" y1="0" x2="42" y2="18" stroke="#3ecf8e88" stroke-dasharray="3 3"/>`), "<b>playhead</b> (white) · dashed = the selected chew / row");
  R_(true, svg(`<rect x="0" y="2" width="64" height="14" fill="#0d1014"/><rect x="20" y="3" width="16" height="12" fill="none" stroke="#4ea1ff" stroke-width="1.5"/>`), "<b>overview strip</b> (top): the whole session; the blue box is the part shown below — click or drag it to move");
  R_(cmp, svg(`<rect x="0" y="2" width="20" height="12" fill="#3ecf8e"/><rect x="22" y="2" width="20" height="12" fill="#f5b942"/><rect x="44" y="2" width="20" height="12" fill="#ff6b6b"/>`), "<b>agreement strip</b> (summary card): each 10 s block — green ≥ 85 % agree, amber 65–85 %, red below, dark = no chews");
  return rows.join("");
}
const LANEHELP = {
  spec: "contact-mic .wav (not the video's own sound): spectrogram (low frequencies at the bottom); a chew is a short bright vertical stripe",
  wave: "contact-mic .wav (not the video's own sound): waveform (peak level per 10 ms); chews are short spikes",
  hear: "the filtered sound you are hearing (A) for the active 🎧 feature",
  audio: "chews detected from the contact-mic .wav: score curve (0–1) and one tick per detected chew",
  face: "jaw movement from the face landmarks: one up/down cycle per chew; ticks = video chews",
  labels: "key presses (annotator)", keys: "key presses (annotator)",
  review: "the editable review track", match: "how detections and key presses pair up (green link / red ▼ / orange ▲)",
};
function laneHelp(l) { return l.k === "feat" ? l.f.help : LANEHELP[l.k] || ""; }
function openGuide() {
  $("#guideAllWrap").hidden = false; const all = $("#guideAll").checked;
  $("#guideTitle").textContent = `Timeline guide — ${{ review: "Review", audio: "Audio ↔ Key press", video: "Video ↔ Key press" }[TAB]}`;
  const tracks = LAY.lanes.filter((l) => l.name).map((l) => `<div class="gTrack" data-lane="${l.k}"><b>${l.name}</b> — ${laneHelp(l)}</div>`).join("");
  const keys = TAB === "review" ? "N / Shift+N next / previous in the Step-through set (amber / green / all) · Enter accept + mark checked · A add · Del delete · M move · S/V/K snap · G next gap"
    : "J / K next / previous row · Y = chew · N = not a chew · Space replay · O loop again";
  const T = tol().toFixed(2), det = TAB === "audio" ? `the <b style="color:#4ec3ff">blue ticks</b> are the audio method's chews (${amLabel(audioName())})` : `the <b style="color:#c78bff">purple ticks</b> on the jaw wave are the video method's chews (${vmLabel()})`;
  const flow = TAB === "review" ? "" : `<h4>How this tab works</h4><div class="small">${det}; the <b>white ticks</b> are the key presses (annotator). Detections and key presses within <b>±${T} s</b> (the tolerance, set in the Agreement card) are paired one-to-one, closest first (as in the Python evaluation). ` +
    `<b style="color:#3ecf8e">Green link</b> = they agree (number = key press − detection in ms; <b>≈ 0 ms</b> is normal${medTxt()}) · <b style="color:#ff6b6b">▼ red</b> = key press without a detection (<i>missed by detector</i>) · <b style="color:#ff8a3d">▲ orange</b> = detection without a key press (<i>no key press</i>).<br>` +
    `<b>Workflow</b>: press <b>J</b> (or click a row / marker) to jump to the next disagreement and hear it in a ±1 s loop, then <b>Y</b> = it is a chew or <b>N</b> = not a chew; the verdict goes into the Review track and the next row plays. <b>K</b> = previous, <b>Space</b> = replay, ⌘Z = undo.</div>`;
  $("#guideBody").innerHTML = `${flow}<h4>Symbols</h4>${guideSymbols(all)}<h4>Tracks shown now</h4>${tracks || '<div class="small muted">timeline hidden or no tracks</div>'}` +
    `<h4>Mouse & keys</h4><div class="small">wheel = zoom · shift+wheel = pan · click = seek${TAB !== "review" ? " (on a marker: select + loop ±1 s)" : " · drag a reviewed chew = move · dbl-click Review lane = add · shift+click a tick = copy into Review"} · ` +
    `<b>${keys}</b> · B = hide / show timeline · T = next tab · H = hear A/B · Z zoom · Esc closes. <a href="#" id="guideKeysLink">All keys…</a></div>`;
  $("#guideModal").hidden = false;
}
$("#btnGuide").onclick = () => { localStorageSet("hintGuide", "0"); renderLegend(); openGuide(); };
$("#tlBar").addEventListener("click", (e) => { if (e.target.id === "hintClose") { e.preventDefault(); localStorageSet("hintGuide", "0"); renderLegend(); } });
$("#guideAll").onchange = openGuide;
$("#guideToKeys").onclick = () => { $("#guideModal").hidden = true; $("#helpModal").hidden = false; };
$("#guideModal").addEventListener("click", (e) => { if (e.target.id === "guideKeysLink") { e.preventDefault(); $("#guideModal").hidden = true; $("#helpModal").hidden = false; } });
$("#helpToGuide").onclick = () => { $("#helpModal").hidden = true; openGuide(); };
// tooltips: lane names and comparison markers
cv.addEventListener("mousemove", (ev) => {
  if (!S) return; const r = cv.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top, l = laneAt(y); let tip = "";
  if (l && l.name && x < 300 && y < l.y + 18) tip = `${l.name}: ${laneHelp(l)}`;
  else if (l && TAB !== "review" && (l.k === "match" || l.k === "keys" || l.det)) { const i = cmpHit(x, l), C = cmpLive();
    if (i !== null && C) { const it = C.items[i], T = C.tol.toFixed(2);
      tip = it.type === "match" ? `matched: key press − detection ${(it.off * 1000).toFixed(0)} ms; click to loop` : it.type === "missed" ? `key press with no detection within ±${T} s; click to loop` : `detection with no key press within ±${T} s; click to loop`;
      const c = catOf(it.k); if (c) tip += ` · evidence: ${GRP[CATGRP[c.cat]]?.[0] || c.cat}`; } }
  if (cv.title !== tip) cv.title = tip;
});
// ------------------------------------------------------------------ pipeline: each detector as its steps (layers + adjustable filters)
// Video tab: the face detector of the chosen video method; Audio tab: the chosen audio method (dsp / rules / cnn / ensemble).
// Changing a step recomputes the chews on the server (cached by parameters); at the defaults the stored chews are used.
let PIPE = null, pipeTimer = null, pipeSeq = 0;
const PIPEPARAMS = {};        // pipeline id -> changed parameters (kept across tab / method / card changes until Reset)
const PIPEOV = {};            // "<sid>|audio:<method>" / "<sid>|video:<method>" -> overriding chews (video time) while a step is changed
const pipeKind = () => TAB === "video" ? "video" : TAB === "audio" ? audioName() : null;
const pipeId = () => S && pipeKind() ? `${S.sid}|${pipeKind()}|${TAB === "video" ? vmKey() : ""}` : "";
function f16(b64) {   // base64 float16 -> Float32Array
  if (!b64) return null; const bin = atob(b64), u = new Uint16Array(bin.length / 2);
  for (let i = 0; i < u.length; i++) u[i] = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) { const h = u[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    out[i] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * Math.pow(2, e - 15); }
  return out;
}
const VLANES = [   // video pipeline lanes: [id, step, short name, kind, colour]
  ["raw_chin", 1, "Chin–nose", "curve", "#c78bff"], ["raw_jo", 1, "jawOpen", "curve", "#f78fb3"],
  ["z_chin", 2, "Chin z", "curve", "#c78bff"], ["z_jo", 2, "jawOpen z", "curve", "#f78fb3"],
  ["jaw", 3, "Jaw (fused)", "curve", "#e0c3ff"], ["rhythm", 4, "Rhythm", "curve", "#b8e986"], ["tracked", 4, "Face tracked", "fill", "#3ecf8e"],
  ["bout", 5, "Bouts", "shade", "#c78bff"], ["peaks", 6, "Peaks vs threshold", "peaks", "#e0c3ff"], ["lip", 7, "Mouth open", "curve", "#ffb347"],
];
const VSTEPS = [   // video pipeline steps: their switch / constant (param label = what the slider sets)
  { id: 1, name: "Raw signals", tip: "chin–nasion distance / eye distance (30 s median) and the jawOpen blendshape" },
  { id: 2, name: "Band-pass + z", tip: "0.7–2.5 Hz band-pass, robust z, / 20 s RMS" },
  { id: 3, name: "Fuse", tip: "average of the two channels = the jaw wave" },
  { id: 4, name: "Rhythm gate", tip: "rhythm strength (2 s autocorrelation) above the threshold, face tracked", params: [{ sw: "rhythm_on", k: "rhythm_th", label: "threshold", min: 0, max: 0.9, step: 0.005 }] },
  { id: 5, name: "Bouts", tip: "bouts shorter than the minimum are dropped; each is extended by k × its median chew interval",
    params: [{ sw: "minseg_on", k: "minseg", label: "min length s", min: 0, max: 5, step: 0.1 }, { sw: "ext_on", k: "ext_k", label: "extend ×", min: 0, max: 2, step: 0.05 }] },
  { id: 6, name: "Peaks", tip: "a peak must stand out by k × the local RMS; chews at least the min gap apart",
    params: [{ sw: "prom_on", k: "prom_k", label: "× RMS", min: 0, max: 2, step: 0.05 }, { sw: "gap_on", k: "min_gap", label: "min gap s", min: 0.1, max: 0.8, step: 0.01 }] },
  { id: 7, name: "Mouth open", tip: "cycles whose inner-lip gap exceeds the maximum are bites / talking", params: [{ sw: "mouth_on", k: "mouth_max", label: "max gap", min: 0.01, max: 0.2, step: 0.005 }] },
  { id: 8, name: "Chews", tip: "jaw-closing trough − 0.08 s" },
];
function pipeLaneList() {   // [{id, step, name, kind, color, arr?, ...}] of the current pipeline
  const r = PIPE?.res; if (!r) return [];
  if (PIPE.kind === "video") return VLANES.map(([id, step, name, kind, color]) => ({ id, step, name: `${step} ${name}`, kind, color }));
  return (r.lanes || []).map((l) => ({ id: l.id, step: l.step, name: l.name.replace(/^([\d–]+) · /, "$1 "), kind: l.kind || "curve", color: l.color || "#fff", src: l }));
}
function pipeArr(id) {   // {t0, dt, v, lo, hi} for a pipeline curve lane (decoded once)
  const r = PIPE?.res; if (!r) return null; PIPE.arr ||= {};
  if (PIPE.arr[id]) return PIPE.arr[id];
  let v, t0, dt;
  if (PIPE.kind === "video") { if (!r.lanes || !r.lanes[id]) return null; v = f16(r.lanes[id]); t0 = r.t0; dt = r.dt; }
  else { const l = (r.lanes || []).find((x) => x.id === id); if (!l || !l.v) return null; v = f16(l.v); t0 = l.t0; dt = l.dt; }
  const smp = []; for (let i = 0; i < v.length; i += Math.max(1, Math.floor(v.length / 4000))) if (isFinite(v[i])) smp.push(v[i]);
  smp.sort((a, b) => a - b); const q = (p) => smp.length ? smp[Math.floor(p * (smp.length - 1))] : 0;
  let lo = q(0.01), hi = q(0.995); if (hi <= lo) hi = lo + 1;
  return (PIPE.arr[id] = { t0, dt, v, lo, hi });
}
const pipeLanesOn = () => trackList().some((t) => t.id.startsWith("p:") && trackOn(t.id));
async function loadPipeline(force = false) {
  const kind = pipeKind(); if (!S || !kind || (kind === "video" && !S.has_face)) { PIPE = null; renderPipe(); return; }
  const id = pipeId();
  if (!PIPE || PIPE.id !== id) PIPE = { id, kind, params: { ...(PIPEPARAMS[id] || {}) }, res: null, arr: null };
  const want = pipeLanesOn(), params = { ...PIPE.params }, seq = ++pipeSeq, sid = S.sid;
  if (!force && PIPE.res && PIPE.lanes === want && PIPE.sent === JSON.stringify(params)) return;
  PIPE.busy = true; renderPipe();
  try {
    const r = await fetch(`/api/session/${sid}/pipeline`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, method: TAB === "video" ? vmKey() : undefined, params, lanes: want }) });
    const j = await r.json().catch(() => ({ ok: false, error: `server error ${r.status}` }));
    if (seq !== pipeSeq || !S || S.sid !== sid || pipeId() !== id) return;
    PIPE.busy = false;
    if (!j.ok) { PIPE.err = j.error || "failed"; renderPipe(); return; }
    PIPE.err = null; PIPE.res = j.result; PIPE.arr = null; PIPE.lanes = want; PIPE.sent = JSON.stringify(params);
    PIPE.params = { ...j.result.params };
    const ok = (kind === "video" ? "video:" + vmKey() : "audio:" + kind);
    if (j.result.is_default) delete PIPEOV[sid + "|" + ok]; else PIPEOV[sid + "|" + ok] = j.result.chews;
    if (kind === "video") applyVideoMethod(); else { CMP = null; renderScores(); }
    renderPipe(); resizeCanvas();
  } catch (e) { console.error(e); if (PIPE) { PIPE.busy = false; PIPE.err = String(e); renderPipe(); } }
}
function pipeSet(k, v) { if (!PIPE) return; PIPE.params[k] = v; PIPEPARAMS[PIPE.id] = { ...PIPE.params }; clearTimeout(pipeTimer); pipeTimer = setTimeout(() => loadPipeline(), 180); renderPipeStats(); }
function pipeReset() { if (!PIPE?.res) return; delete PIPEPARAMS[PIPE.id]; PIPE.params = { ...PIPE.res.defaults }; loadPipeline(); renderPipe(); }
function pipeResetKind(which) {   // the "⚙ modified ✕" chip: drop the changes of the current audio / video pipeline
  if (!S) return; const id = which === "video" ? `${S.sid}|video|${vmKey()}` : `${S.sid}|${audioName()}|`;
  delete PIPEPARAMS[id]; delete PIPEOV[S.sid + "|" + (which === "video" ? "video:" + vmKey() : "audio:" + audioName())];
  if (PIPE && PIPE.id === id) { PIPE.params = PIPE.res ? { ...PIPE.res.defaults } : {}; loadPipeline(true); }
  if (which === "video") applyVideoMethod(); else { CMP = null; renderScores(); resizeCanvas(); }
  renderPipe();
}
const pipeModified = (which) => !!S && !!PIPEOV[S.sid + "|" + (which === "video" ? "video:" + vmKey() : "audio:" + audioName())];
document.addEventListener("click", (e) => { const c = e.target.closest && e.target.closest("[data-pipereset]"); if (c) pipeResetKind(c.dataset.pipereset); });
function pipeSteps() {   // [{id, name, tip, lanes, params: [{sw, k, label, min, max, step}]}]
  if (!PIPE?.res) return [];
  if (PIPE.kind === "video") return VSTEPS.map((s) => ({ ...s, params: s.params || [], lanes: VLANES.filter((l) => l[1] === s.id).map((l) => l[0]) }));
  const L = PIPE.res.lanes || [];
  return PIPE.res.steps.map((st, n) => ({ id: n + 1, name: st.name, tip: st.meaning, lanes: L.filter((l) => l.step === st.id).map((l) => l.id),
    params: (st.params || []).map((p) => ({ sw: p.switch, k: p.key, label: p.label, min: p.min, max: p.max, step: p.step })) }));
}
function renderPipe() {
  const box = $("#pipeBody"); if (!box) return;
  if (!S || !pipeKind()) { box.innerHTML = ""; return; }
  if (pipeKind() === "video" && !S.has_face) { box.innerHTML = `<div class="small muted">No face output <button class="qh" data-help="pipeline">?</button></div>`; return; }
  if (!PIPE?.res) { box.innerHTML = `<div class="small muted">${PIPE?.err ? "Error: " + PIPE.err : "loading…"}</div>`; return; }
  const P = PIPE.params, D = PIPE.res.defaults;
  let h = `<div class="pipeTop"><span id="pipeStats" class="small"></span><button id="pipeReset" title="Reset every step to the pipeline's values" ${PIPE.res.is_default && JSON.stringify(P) === JSON.stringify(D) ? "disabled" : ""}>Reset</button></div>`;
  for (const s of pipeSteps()) {
    const laneOn = s.lanes.length && s.lanes.some((id) => trackOn("p:" + id));
    const changed = s.params.some((q) => P[q.k] !== D[q.k] || (q.sw && P[q.sw] !== D[q.sw]));
    h += `<div class="pStep${changed ? " changed" : ""}" title="${s.tip}"><span class="pNum">${s.id}</span><span class="pName">${s.name}</span>` +
      (s.lanes.length ? `<button class="pEye${laneOn ? " on" : ""}" data-plane="${s.lanes.join(",")}" title="show / hide this step's lane">👁</button>` : "") + `</div>`;
    for (const q of s.params) {
      const v = +P[q.k], dig = q.step < 0.01 ? 3 : 2;
      h += `<div class="pRow" title="${s.name} · ${q.label}: default ${D[q.k]}${q.sw ? (D[q.sw] ? " (on)" : " (off)") : ""}">` +
        (q.sw ? `<input type="checkbox" data-psw="${q.sw}" ${P[q.sw] ? "checked" : ""} title="${q.label} on / off">` : `<span></span>`) +
        `<span class="pName">${q.label}</span><input type="range" data-pk="${q.k}" min="${q.min}" max="${q.max}" step="${q.step}" value="${v}" ${q.sw && !P[q.sw] ? "disabled" : ""}>` +
        `<span class="pVal mono">${v.toFixed(dig)}</span></div>`;
    }
  }
  h += `<canvas id="pipeFall" title="chews left after each step"></canvas>`;
  box.innerHTML = h; renderPipeStats();
}
function renderPipeStats() {
  const el = $("#pipeStats"); if (!el || !PIPE?.res || !S) return;
  const isV = PIPE.kind === "video", L = isV ? clipV(S.labels) : S.labels, cl = (a) => isV ? clipV(a) : a;
  const dets = isV ? S.video_chews : audioPreds(), s1 = prf(cl(dets), L, tol());
  const base = isV ? (S._v0 && (VM[S.sid]?.find((m) => m.key === vmKey())?.chews || S._v0.chews)) : S.audio_preds[PIPE.kind];
  const s0 = base ? prf(cl(base), L, tol()) : s1, d = s1.F - s0.F;
  el.innerHTML = `<b class="${f1cls(s1.F)}">F1 ${pct(s1.F)}</b> <span class="${d > 0.0005 ? "f1good" : d < -0.0005 ? "f1bad" : "muted"}">${d >= 0 ? "+" : "−"}${Math.abs(100 * d).toFixed(1)}</span> · ${dets.length} chews` + (PIPE.busy ? " …" : "");
  const c = $("#pipeFall"); if (!c) return;
  const steps = [...(PIPE.res.counts || []), ["final", PIPE.res.chews.length]];
  const [g, w, hh] = fitCanvas(c, 64); g.clearRect(0, 0, w, hh);
  const mx = Math.max(1, ...steps.map((x) => x[1])), bw = w / steps.length;
  g.font = "10px -apple-system, sans-serif"; g.textAlign = "center";
  steps.forEach(([lab, n], i) => { const bh = n / mx * (hh - 26); g.fillStyle = i === steps.length - 1 ? "#3ecf8e" : "#4ea1ff99"; g.fillRect(i * bw + 3, hh - 13 - bh, bw - 6, bh);
    g.fillStyle = "#e6e9ee"; g.fillText(n, i * bw + bw / 2, hh - 15 - bh); g.fillStyle = "#8b95a3"; g.fillText(lab.slice(0, 11), i * bw + bw / 2, hh - 2); });
  g.textAlign = "left";
}
$("#right").addEventListener("input", (e) => { const k = e.target.dataset?.pk; if (!k) return; const v = parseFloat(e.target.value);
  const sp = e.target.nextElementSibling; if (sp) sp.textContent = v.toFixed(parseFloat(e.target.step) < 0.01 ? 3 : 2); pipeSet(k, v); });
$("#right").addEventListener("change", (e) => { const k = e.target.dataset?.psw; if (!k) return; pipeSet(k, e.target.checked); renderPipe(); });
$("#right").addEventListener("click", (e) => {
  if (e.target.id === "pipeReset") { pipeReset(); return; }
  const b = e.target.closest && e.target.closest("[data-plane]"); if (!b) return;
  const ids = b.dataset.plane.split(","), on = !ids.some((id) => trackOn("p:" + id));
  ids.forEach((id) => setTrack("p:" + id, on)); resizeCanvas(); loadPipeline(); renderPipe();
});
// pipeline lanes on the timeline
function drawPipeLane(l) {
  const r = PIPE?.res; if (!r) return;
  const id = l.id.slice(2), P = PIPE.params;
  if (PIPE.kind === "video") {
    if (id === "bout") { const b = pipeArr("bout"), e = pipeArr("ext"); for (const [a, c] of [[e, "#c78bff33"], [b, "#c78bff88"]]) if (a) drawShade(a, l, c); return; }
    if (id === "peaks") { const j = pipeArr("jaw"), th = pipeArr("thr"); if (j) drawCurve(j, l, "#e0c3ff", { lo: j.lo, hi: j.hi });
      if (th) { ctx.setLineDash([4, 3]); drawCurve(th, l, "#ffffff88", { lo: j.lo, hi: j.hi }); ctx.setLineDash([]); }
      drawTicks(r.marks.cand_pass, l, "#3ecf8e", { top: 0, h: 10, w: 2 }); drawTicks(r.marks.cand_fail, l, "#8b95a3", { top: 0, h: 10, w: 1.5 });
      drawTicks(r.marks.out_of_bout, l, "#f5b942", { top: 10, h: 8, w: 2 }); return; }
    const a = pipeArr(id); if (!a) return;
    if (id === "tracked") { drawShade(a, l, "#3ecf8e55"); return; }
    drawCurve(a, l, VLANES.find((x) => x[0] === id)[4], { lo: a.lo, hi: a.hi });
    if (id === "rhythm") hLine(l, a, P.rhythm_on ? P.rhythm_th : null);
    if (id === "lip") { hLine(l, a, P.mouth_on ? P.mouth_max : null); drawTicks(r.marks.mouth_rej, l, "#ff6b6b", { top: 0, h: 12, w: 3 }); }
    return;
  }
  const src = (r.lanes || []).find((x) => x.id === id); if (!src) return;
  if (src.kind === "marks") { drawTicks(src.kept, l, "#3ecf8e", { w: 2 }); drawTicks(src.rejA, l, "#8b95a3", { top: l.h / 2, w: 1.5 }); drawTicks(src.rejB, l, "#ff6b6b", { top: l.h / 2, w: 2 }); return; }
  if (src.kind === "stems") { const hi = Math.max(1, ...src.r.slice(0, 2000)); ctx.strokeStyle = "#7ee0ff"; ctx.lineWidth = 2; ctx.beginPath();
    const a = lowerBound(src.t, view.t0 - 0.1), b = lowerBound(src.t, view.t0 + view.span + 0.1);
    for (let i = a; i < b; i++) { const x = Math.round(X(src.t[i])) + 0.5, y = l.y + l.h - 2 - clamp(src.r[i] / hi, 0, 1) * (l.h - 4); ctx.moveTo(x, l.y + l.h - 2); ctx.lineTo(x, y); }
    ctx.stroke(); drawTicks(src.rej, l, "#8b95a3", { top: l.h - 8, h: 8, w: 1.5 });
    if (src.hline != null) { const y = l.y + l.h - 2 - clamp(src.hline / hi, 0, 1) * (l.h - 4); ctx.setLineDash([4, 3]); ctx.strokeStyle = "#f5b942"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W(), y); ctx.stroke(); ctx.setLineDash([]); }
    return; }
  const a = pipeArr(id); if (!a) return;
  drawCurve(a, l, src.color, { lo: a.lo, hi: a.hi }); if (src.hline != null) hLine(l, a, src.hline);
}
function hLine(l, a, v) { if (v == null) return; const y = l.y + l.h - 3 - (clamp(v, a.lo, a.hi) - a.lo) / (a.hi - a.lo) * (l.h - 6);
  ctx.setLineDash([4, 3]); ctx.strokeStyle = "#f5b942"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W(), y); ctx.stroke(); ctx.setLineDash([]); }
function drawShade(a, l, color) { const i0 = clamp(Math.floor((view.t0 - a.t0) / a.dt), 0, a.v.length), i1 = clamp(Math.ceil((view.t0 + view.span - a.t0) / a.dt), 0, a.v.length);
  ctx.fillStyle = color; let s0 = -1; for (let i = i0; i <= i1; i++) { const on = i < i1 && a.v[i] > 0.5; if (on && s0 < 0) s0 = i; if (!on && s0 >= 0) { ctx.fillRect(X(a.t0 + s0 * a.dt), l.y, X(a.t0 + i * a.dt) - X(a.t0 + s0 * a.dt), l.h); s0 = -1; } } }
// ------------------------------------------------------------------ section help: every card's (?) opens its explanation
const medTxt = () => { const C = cmpLive(); return C && C.med != null ? `; this session: median ${C.med >= 0 ? "+" : "−"}${Math.abs(C.med * 1000).toFixed(0)} ms` : ""; };
const HELP = {
  methods: ["Methods", () => `<p><b>🎙 Audio</b> picks the audio chew detector used everywhere (audio lane, Audio tab, Scores, review start); F1 = agreement with the key presses at ±${tol().toFixed(2)} s.</p><ul>${Object.entries(AM_DESC).map(([k, v]) => `<li><b>${amLabel(k)}</b>: ${v}</li>`).join("")}</ul>
    <p><b>vs</b> draws a second audio method as faint ticks at the bottom of the audio lane.</p>
    <p><b>🎥 Video</b> picks the face-detector variant: ${(VM[S?.sid] || []).map((m) => `<b>${m.name}</b> (${m.desc})`).join(" · ") || "current detector"}. "current detector" is identical to the pipeline's chews.csv.</p>`],
  hear: ["🎧 Hear", () => `<p>Changes what the player plays (and what the visualizer, meters and the 🎧 lane show):</p><ul><li><b>Rumble</b>: band-pass 30–250 Hz (jaw closing), live.</li><li><b>Crack</b>: band-pass 1–8 kHz (food crack), live.</li><li><b>Transients</b>: only short bursts that stand out and fall fast — what the decay / dominance / width features reward (rendered on the server).</li><li><b>No background</b>: the rumble with its 2 s background removed — what the hL feature measures.</li></ul><p><b>A/B</b> (or H) switches between the filtered (A) and the original (B) sound. The mic stays in sync with the video clock.</p>`],
  filters: ["Filters", () => `<p>Interpretable features from the label analysis, ranked by <b>AUC</b> (how well the feature alone separates key-pressed bursts from other rumble peaks; 0.5 = chance). The threshold was chosen leave-one-participant-out.</p><p>☑ keeps only the audio method's detections whose burst (highest rumble peak in [t−0.20, t+0.05] s) passes. Several stack in AUC order; the chart shows F1 after each. Removed detections are grey dashed in the audio lane; key presses that lose their detection are listed under "Newly missed". The Scores card is not filtered.</p><ul>${(cfData()?.features || []).map((f) => `<li><b>${CF_SHORT[f.key] || f.key}</b> (${f.key} ${f.op} ${f.thr}, AUC ${f.auc.toFixed(3)}): ${f.plain}</li>`).join("")}</ul>`],
  pipeline: ["Pipeline", () => `<p>The selected detector broken into its steps. Each row is one step: 👁 shows its lane on the timeline (also in Tracks ▾ → Pipeline), ☑ switches a filter step off, the slider changes its constant. The chews are recomputed on the server and used everywhere until you press <b>Reset</b> (then the stored chews are used again). The chart shows how many chews survive each step; F1 and its change from the default are at the top.</p>` +
    (PIPE?.kind === "video" ? `<ol>${VSTEPS.map((s) => `<li value="${s.id}"><b>${s.name}</b>: ${s.tip}</li>`).join("")}</ol>` : PIPE?.res ? `<ol>${PIPE.res.steps.map((s) => `<li><b>${s.name}</b>: ${s.meaning}</li>`).join("")}</ol>` : "")],
  summary: ["Agreement", () => `<p>Detections vs key presses (annotator), paired one-to-one within ±tolerance, closest first (as in the Python evaluation). <b>Keys</b> key presses · <b>Chews</b> detections · <b>Matched</b> pairs · <b>Missed</b> key press without detection · <b>Extra</b> detection without key press · <b>F1</b> (hover for precision / recall).</p><p><b>Offset</b>: key press − detection of the matched pairs, median (middle half); ≈ 0 ms is normal (the detections are already in the key-press convention)${medTxt()}. The histogram shows all offsets; the strip below shows agreement per 10 s (green ≥ 85 %, amber 65–85 %, red below; click to jump).</p>`],
  list: ["Disagreements", () => `<p>Every missed key press and extra detection (filter to change). Click a row or press <b>J</b>/<b>K</b> to jump there and loop ±1 s; decide with <b>Y</b> (chew) or <b>N</b> (not a chew); the next undecided row follows. "Re-check keys" lists key presses the label analysis flags; "Newly missed" those lost to a filter. The bar shows how many are decided.</p>`],
  selected: ["Selected", () => `<p>The row you are on: type, time (hover: wav time), offset, verdict and the key-press evidence category. <b>✓ Chew</b> (Y) accepts the reviewed chew there or adds one; <b>✕ Not</b> (N) removes the one reviewed chew nearest to it; both go to the next undecided row. ⟲ replays (Space), ◀ ▶ step (K/J), ↶ undoes. Verdicts are saved in the Review track. The snippet is ±0.3 s of spectrogram / waveform; the table shows each feature here vs its typical value at chews and between chews.</p>`],
  avg: ["Average chew", () => `<p>The mean of a feature ±0.5 s around matched chews (green), missed key presses (red) and extra detections (orange): shows what the detector misses.</p>`],
  scores: ["Scores", () => `<p>Precision / recall / F1 of each track against the reference (key presses or your review) at ±tolerance; updates live while you edit.</p>`],
  review: ["Review", () => `<p>Your corrected chew track. Start it from the models, one source or empty; <b>▶ Start review</b> (here or top right) asks for your initials. Amber = only one model found the chew; hollow green = both models agree but nobody has checked it; solid green = accepted by a person. <b>Step through</b> chooses what <b>N</b> visits (amber, green unchecked, or all); N loops ±0.75 s around the chew (Esc, O or the amber “looping · stop” button ends the loop). <b>Enter</b> accepts and marks it checked, <b>Del</b> deletes, <b>M</b> moves it to the playhead, <b>S/V/K</b> snap to the nearest audio / video / key press, <b>A</b> adds. Autosaves; every change is also appended to <code>reviews/log/&lt;session&gt;__&lt;initials&gt;.jsonl</code>, one file per reviewer, so reviews made on different git branches merge. "done" marks the session reviewed; export as CSV or Audacity labels.</p>
    <p><b>During playback</b> one word, <b>chew</b>, appears under the chin: <b style="color:#3ecf8e">green</b> = both models (pulses when the key press agrees too) · <b style="color:#4ea1ff">blue</b> = one model + key press · <b style="color:#ff9f43">orange</b> = one model alone · <b>white</b> = key press alone.</p>`],
  viz: ["Visualizer", () => `<p>The contact mic around the playhead: a 6 s spectrogram (log frequency 20 Hz–8 kHz; rumble 30–250 Hz and crack 1–8 kHz marked) with the white <b>NOW</b> line 1/3 from the left — past on the left, upcoming on the right. White ticks (top) = key presses, coloured ticks (bottom) = detections; MATCH / MISSED / NO KEY flashes as one crosses NOW. Click = jump there. With a 🎧 hear filter on (A) it shows the filtered sound. The time is <b>${TAB === "audio" ? "wav (contact-mic) time" : "video time"}</b>. While playing, the strip below shows live band levels and the waveform of what you hear.</p>`],
  sessions: ["Sessions", () => `<p>F1 vs key presses at ±0.15 s. <b>agree</b> = video vs audio model. <b>face found</b> &lt; 80 % = the face model lost the face (video chews unreliable). <b>sync</b>: confirmed / corrected = audio-verified; corrected tap = from the 3 calibration slaps; supported = checked by audio, video chews or taps (hover); corrected video = recovered from the video chews (video scores optimistic); ambiguous = unverified; n/a = no video offset. Type "todo" / "done" to filter by review state; "p3" = participant 3.</p>`],
  block: ["Nothing to compare", () => `<p>${cmpBlock()?.long || ""}</p>`],
  facewarn: ["Face tracking", () => `<p>The face model found the face in ${pct(faceFound())} % of the frames. Where the face is lost (red bar under the jaw wave) the video detector cannot find chews, so misses there are not its fault.</p>`],
};
function openHelp(k) {
  const h = HELP[k]; if (!h) return;
  $("#guideTitle").textContent = h[0]; $("#guideBody").innerHTML = `<div class="helpText">${h[1]()}</div>`; $("#guideAllWrap").hidden = true; $("#guideModal").hidden = false;
}
document.addEventListener("click", (e) => { const b = e.target.closest && e.target.closest(".qh"); if (!b) return; e.preventDefault(); e.stopPropagation(); openHelp(b.dataset.help); }, true);
// video picker as an icon toggle
$("#vidKindBtn").onclick = () => { const k = $("#vidKind"); k.value = k.value === "annotated" ? "original" : "annotated"; k.onchange(); vidKindTitle(); };
function vidKindTitle() { $("#vidKindBtn").textContent = $("#vidKind").value === "annotated" ? "◐" : "○"; $("#vidKindBtn").title = `Video: ${$("#vidKind").value === "annotated" ? "annotated (face overlay)" : "original"} — click to switch`; }
// player / adjust panel divider (remembered)
(function colSplitter() {
  const h = $("#colSplit"), main = $("main"); let drag = null;
  const set = (pct_) => { const v = clamp(pct_, 22, 50); main.style.setProperty("--rightW", v.toFixed(1) + "%"); return v; };
  const saved = parseFloat(localStorageGet("rightW")); if (saved) set(saved);
  h.addEventListener("pointerdown", (e) => { if (e.button !== 0) return; e.preventDefault(); h.setPointerCapture(e.pointerId); drag = true; h.classList.add("drag"); });
  h.addEventListener("pointermove", (e) => { if (!drag) return; const r = main.getBoundingClientRect(); set((r.right - 12 - e.clientX) / r.width * 100); });
  const end = () => { if (!drag) return; drag = null; h.classList.remove("drag"); const v = parseFloat(main.style.getPropertyValue("--rightW")); if (v) localStorageSet("rightW", String(v)); resizeCanvas(); };
  h.addEventListener("pointerup", end); h.addEventListener("pointercancel", end); h.addEventListener("lostpointercapture", end);
  h.addEventListener("dblclick", () => { main.style.removeProperty("--rightW"); localStorageSet("rightW", ""); resizeCanvas(); });
})();
// ------------------------------------------------------------------ main loop
let lastSync = 0, prevT = 0, tickLastT = null;
function tick(ts) {
  if (S) {
    const t = now();
    if (loop && playing() && t >= loop.b) seek(loop.a);
    if (playing() && $("#follow").checked && (t > view.t0 + view.span * 0.85 || t < view.t0)) view.t0 = Math.max(tMin(), t - view.span * 0.25);
    if (ts - lastSync > 200) { syncMic(); lastSync = ts; }
    // flash when the playhead crosses a reviewed chew
    if (playing() && t > prevT && t - prevT < 0.5) { const Q = cueList(), i = lowerBound(Q.t, prevT + 1e-6);
      if (i < Q.t.length && Q.t[i] <= t) chewCue(Q.items[i].kind); }
    prevT = t;
    // redraw only while playing or when the playhead moved (paused + idle = no work; every other change draws itself)
    const pl = playing();
    if (pl || t !== tickLastT) {
      $("#clock").textContent = fmtD(t); $("#clock").title = TAB === "audio" ? "wav (contact-mic) time" : "video time";
      if (!document.body.classList.contains("tlHidden")) draw(); else drawStrip(cmpLive());
    }
    tickLastT = t;
    drawViz();
  }
  requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ wiring
$("#sessSelect").addEventListener("change", (e) => openSession(e.target.value));
$("#btnPrevSess").onclick = () => { const i = SESSIONS.findIndex((s) => s.sid === S?.sid); if (i > 0) openSession(SESSIONS[i - 1].sid); };
$("#btnNextSess").onclick = () => { const i = SESSIONS.findIndex((s) => s.sid === S?.sid); if (i < SESSIONS.length - 1) openSession(SESSIONS[i + 1].sid); };
$("#btnSessions").onclick = () => { renderSessTable(); $("#sessModal").hidden = false; $("#sessFilter").focus(); };
$("#btnHelp").onclick = () => ($("#helpModal").hidden = false);
document.querySelectorAll("[data-close]").forEach((b) => (b.onclick = () => (b.closest(".modal").hidden = true)));
document.querySelectorAll(".modal").forEach((m) => m.addEventListener("click", (e) => { if (e.target === m) m.hidden = true; }));
$("#sessFilter").addEventListener("input", renderSessTable);
$("#sessTable").addEventListener("click", (e) => {
  const th = e.target.closest("th"); if (th) { const k = th.dataset.k; if (!k) return; sessSort = { key: k, dir: sessSort.key === k ? -sessSort.dir : 1 }; renderSessTable(); return; }
  const tr = e.target.closest("tr[data-sid]"); if (tr) openSession(tr.dataset.sid);
});
$("#btnPlay").onclick = togglePlay;
$("#btnBack").onclick = () => seek(now() - 1); $("#btnFwd").onclick = () => seek(now() + 1);
$("#rate").onchange = (e) => setRate(parseFloat(e.target.value));
// a pending kind switch remembers where to resume; ignored if the session changed before the new file loaded (round 16)
let kindPending = null;
$("#vidKind").onchange = () => { if (!S || !S.has_video) return;
  if (!kindPending) kindPending = { sid: S.sid, t: now(), p: playing() };
  mic.pause();   // changing src pauses the video without a 'pause' event
  vid.src = `/media/video/${S.sid}?kind=${$("#vidKind").value}`; localStorageSet("vidKind", $("#vidKind").value); };
vid.addEventListener("loadedmetadata", () => { const k = kindPending; kindPending = null;
  if (!k || !S || S.sid !== k.sid) return; vid.currentTime = k.t; if (k.p) vid.play(); });
$("#volMic").oninput = applyVolumes; $("#volVideo").oninput = applyVolumes;
$("#refSel").onchange = renderScores; $("#tolSel").onchange = renderScores;
$("#audioModel").onchange = () => { CMP = null; renderScores(); resizeCanvas(); loadPipeline(); loadMethodCurve(); };
$("#audio2").onchange = () => { renderMethods(); resizeCanvas(); };
$("#videoMethod").onchange = () => { localStorageSet("videoMethod", $("#videoMethod").value); applyVideoMethod(); loadPipeline(); };
$("#reviewer").onchange = () => { localStorageSet("reviewer", $("#reviewer").value); if (R) changed(); };
$("#notes").oninput = () => { if (R) { dirty = true; editSeq++; setSaveState("dirty"); clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 1500); } };
$("#doneChk").onchange = () => { if (R) { R.done = $("#doneChk").checked; dirty = true; editSeq++; saveNow().then(renderSessTable); } };
// export links read the server file: save pending edits first so the download is current
for (const id of ["#expCsv", "#expTxt"]) $(id).addEventListener("click", async (ev) => {
  if (!dirty) return; ev.preventDefault(); const href = $(id).href;
  if (await saveNow()) location.href = href; else flash("not exported: this tab's edits are not saved", "#ff6b6b");
});
$("#btnStart").onclick = () => beginReview($("#baseSel").value);
$("#btnStartTop").onclick = () => beginReview($("#baseSel").value);
// ---- Annotation data pop-up: the saved review as a table, as JSON, and its change log
let annoView = "table", annoText = "";
async function renderAnno() {
  if (!S) return; const sid = S.sid;
  document.querySelectorAll("#annoTabs button[data-av]").forEach((b) => b.classList.toggle("on", b.dataset.av === annoView));
  $("#annoSid").textContent = sid; const T = $("#annoTable"), P = $("#annoPre"); T.hidden = annoView !== "table"; P.hidden = annoView === "table";
  if (dirty) await saveNow();
  const rv = await fetch(`/api/review/${sid}`).then((r) => r.json()).catch(() => null);
  if (!rv) { $("#annoSum").textContent = ""; T.hidden = true; P.hidden = false; P.textContent = annoText = "No review saved for this session yet — press ▶ Start review."; return; }
  const ev = rv.events, acc = ev.filter((e) => e.st === "a").length, ck = ev.filter((e) => e.c).length;
  $("#annoSum").textContent = `${ev.length} chews · ${ck} checked · ${acc - ck} green unchecked · ${ev.length - acc} amber · reviewer ${rv.reviewer || "–"} · saved ${rv.updated || "–"}${rv.done ? " · done" : ""}`;
  const ON = { both: "both models", video: "video model", audio: "audio model", label: "key press", manual: "added by hand" };
  if (annoView === "table") {
    let h = "<tr><th>#</th><th>video time</th><th>contact-mic time</th><th>found by</th><th>status</th><th>moved</th><th>id</th></tr>", txt = "chew\tvideo_t\twav_t\tfound_by\tstatus\tmoved_ms\tid\n";
    ev.forEach((e, i) => { const st = e.st !== "a" ? ["amber: pending", "f1mid"] : e.c ? ["checked by a person", "f1good"] : ["green: models agree, unchecked", ""], mv = e.t0 != null && Math.abs(e.t - e.t0) > 1e-3 ? Math.round((e.t - e.t0) * 1000) : "";
      h += `<tr data-t="${e.t}" style="cursor:pointer"><td>${i + 1}</td><td>${fmtT(e.t)}</td><td>${fmtT(e.t - S.offset)}</td><td>${ON[e.o] || e.o}</td><td class="${st[1]}">${st[0]}</td><td>${mv === "" ? "" : (mv > 0 ? "+" : "") + mv + " ms"}</td><td class="muted">${e.id}</td></tr>`;
      txt += [i + 1, e.t.toFixed(4), (e.t - S.offset).toFixed(4), e.o, st[0], mv, e.id].join("\t") + "\n"; });
    T.innerHTML = h; annoText = txt;
  } else if (annoView === "json") P.textContent = annoText = JSON.stringify(rv, null, 2);
  else { const lg = await fetch(`/api/review/${sid}/log`).then((r) => r.json()).catch(() => ({ files: [], lines: [] }));
    P.textContent = annoText = `// ${lg.lines.length} changes from ${lg.files.join(", ") || "no log files"} (oldest first)\n` + lg.lines.map((l) => JSON.stringify(l.op === "start" || l.op === "snapshot" ? { ...l, events: `[${(l.events || []).length} chews]` } : l)).join("\n"); }
}
$("#btnAnno").onclick = () => { $("#annoModal").hidden = false; renderAnno(); };
document.querySelectorAll("#annoTabs button[data-av]").forEach((b) => (b.onclick = () => { annoView = b.dataset.av; renderAnno(); }));
$("#annoCopy").onclick = () => navigator.clipboard.writeText(annoText).then(() => flash("copied", "#3ecf8e")).catch(() => flash("copy failed", "#ff6b6b"));
$("#annoTable").onclick = (e) => { const tr = e.target.closest("tr[data-t]"); if (tr) { $("#annoModal").hidden = true; seek(Math.max(tMin(), parseFloat(tr.dataset.t) - 0.4)); } };
document.querySelectorAll("#sessTabs button").forEach((b) => (b.onclick = () => { sessView = b.dataset.sv; renderSessTable(); }));
$("#waveGain").value = waveGain(); $("#waveGain").onchange = () => { localStorageSet("waveGain", $("#waveGain").value); draw(); };
$("#waveBand").value = waveBand(); $("#waveBand").onchange = () => { localStorageSet("waveBand", $("#waveBand").value); const sid = S && S.sid; if (!sid) return;
  fetch(`/api/session/${sid}/envelope?band=${waveBand()}`).then((r) => r.arrayBuffer()).then((b) => { if (S && S.sid === sid) { ENV = new Uint8Array(b); WAVE = null; resizeCanvas(); } }); };
$("#waveTall").checked = waveTall(); $("#waveTall").onchange = () => { localStorageSet("waveTall", $("#waveTall").checked ? "1" : "0"); resizeCanvas(); };
$("#btnLoopOff").onclick = () => { loop = null; draw(); };
$("#stepSel").value = localStorageGet("stepSel") || "amber"; $("#stepSel").onchange = () => localStorageSet("stepSel", $("#stepSel").value);
document.querySelectorAll("[data-act]").forEach((b) => (b.onclick = () => ({
  accept: () => accept(true), delete: del, add: () => addAt(now()), move: () => moveTo(now()),
  snapA: () => snapTo(audioPeaks()), snapV: () => snapTo(S.video_chews), snapL: () => snapTo(S.labels), loop: toggleLoop,
  prevPending: () => gotoPending(-1), nextPending: () => gotoPending(1), nextMissed: gotoMissed, undo, redo,
  acceptAll: () => { if (!R) return; pushUndo(); R.events.forEach((e) => (e.st = "a")); changed(); },
  reset: () => {
    if (!R || !confirm("Discard this session's review track and start over? (A snapshot is kept in reviews/history/.)")) return;
    clearTimeout(saveTimer); const sid = S.sid;
    // the review is cleared only after the server confirms (a stale tab's reset is refused with 409 and keeps it)
    saveChain = saveChain.then(() => fetch(`/api/review/${sid}`, { method: "DELETE", headers: { "X-Review-Rev": String(baseRev), "X-Reviewer": $("#reviewer").value.trim() } })
      .then((r) => { if (r.status === 409) { if (S && S.sid === sid) setSaveState("err", "changed in another tab — reload"); return false; }
        if (!r.ok) throw new Error(r.status);
        if (S && S.sid === sid) { R = null; sel = null; dirty = false; editSeq++; undoStack = []; redoStack = []; baseRev = -1; setSaveState("none"); refreshReviewUI(); draw(); }
        const row = SESSIONS.find((s) => s.sid === sid); if (row) row.review = null; renderSessTable(); return true; })
      .catch((e) => { console.error(e); if (S && S.sid === sid) setSaveState("err", "reset failed"); return false; }));
  },
}[b.dataset.act]?.())));
addEventListener("resize", resizeCanvas);
(function timelineSplitter() {
  const h = $("#tlSplit"); let drag = null;
  const setScale = (v) => { tlScale = clamp(v, TL_MIN, TL_MAX); resizeCanvas(); };
  h.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault(); h.setPointerCapture(e.pointerId);
    const fixed = LAY.lanes.filter((l) => !l.name).reduce((a, l) => a + l.h, 0);
    drag = { y: e.clientY, s: tlScale, H: LAY.H - fixed };   // height of the scalable part
    h.classList.add("drag");
  });
  h.addEventListener("pointermove", (e) => { if (drag) setScale(drag.s * Math.max(20, drag.H + drag.y - e.clientY) / drag.H); });
  const end = () => { if (!drag) return; drag = null; h.classList.remove("drag"); localStorageSet(scaleKey(), String(tlScale)); };
  h.addEventListener("pointerup", end); h.addEventListener("pointercancel", end); h.addEventListener("lostpointercapture", end);
  h.addEventListener("dblclick", () => { setScale(scaleDefault()); localStorageSet(scaleKey(), String(scaleDefault())); });
})();
// a page scrollbar appearing / disappearing changes the canvas width without a window resize
if (window.ResizeObserver) new ResizeObserver(() => { if (cv.width !== Math.round(cv.clientWidth * (devicePixelRatio || 1))) resizeCanvas(); }).observe(cv);
// a session id typed / pasted into the URL hash opens that session
addEventListener("hashchange", () => { const sid = location.hash.slice(1); if (sid !== S?.sid && SESSIONS.some((s) => s.sid === sid)) openSession(sid); });
// a clicked checkbox / slider / dropdown keeps focus (Chrome, Firefox) and would swallow every shortcut
// a mouse-clicked button / link would keep focus and turn the next Space / Enter into a second click
document.addEventListener("click", (e) => { const el = e.target.closest && e.target.closest("button, a[href]"); if (el && e.detail > 0) el.blur(); });
// a slider clicked without moving fires no 'change': drop its focus on release too
document.addEventListener("pointerup", (e) => { if (e.target.matches && e.target.matches("input[type=range]")) e.target.blur(); });
document.addEventListener("change", (e) => { if (e.target.matches && e.target.matches("select, input[type=checkbox], input[type=range]")) e.target.blur(); });

(async function init() {
  const vk = localStorageGet("vidKind"); if (vk) $("#vidKind").value = vk; vidKindTitle();
  applyVolumes(); applyTab();
  setRate(parseFloat($("#rate").value) || 1);   // Firefox restores form values on reload
  await loadSessions();
  const want = location.hash.slice(1);
  openSession(SESSIONS.some((s) => s.sid === want) ? want : SESSIONS.find((s) => s.has_video)?.sid || SESSIONS[0].sid);
  requestAnimationFrame(tick);
})();
