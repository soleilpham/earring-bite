// Chew annotation v2 — correct the VIDEO CHEWS against the key presses, with synced video + audio.
// All times in the browser are VIDEO time (video_time = wav_time + offset). Key presses are read-only.
"use strict";
const $ = (s) => document.querySelector(s);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const FRAME = 1 / 30;
const PEAK_WIN = 0.25, PEAK_PROM = 0.3, KEY_LEAD_DEFAULT = 0.16;
const keyLead = () => (S && S.key_lead != null ? S.key_lead : KEY_LEAD_DEFAULT);   // reviewer chew sits this far before its key press   // placement: nearest mouth-open peak within ±0.25 s; key-based search centre = key − 0.16 s
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};

// last playback position per reviewer + video (this browser), so reopening a video resumes where you left off
const posKey = (sid, who = WHO) => `v2.pos.${who || "anon"}.${sid}`;
let posWho = null;   // whose position the open session belongs to (initials can change while it is open)
let _posSaved = 0;
function savePos(force = false) {
  if (!S || !vid || !isFinite(vid.currentTime) || vid.readyState < 1) return;
  const now = Date.now(); if (!force && now - _posSaved < 1000) return;
  _posSaved = now; store.set(posKey(S.sid, posWho), vid.currentTime.toFixed(3));
}
let WHO = (store.get("v2.who") || "").toUpperCase();
if (!/^[A-Z]{2,4}$/.test(WHO)) WHO = "";
let S = null;            // session payload
let chews = [];          // corrected video chews [{id, t, by?}]
let decisions = {};      // flag id -> {a, by, at, ...}
let reviewed = [];       // stretches this reviewer marked as reviewed: [[t0, t1], ...] (R = reviewed up to the playhead)
let flagNotes = {};      // flag id -> {unsure: true, note, by, at}   (flags marked unsure)
let ulog = [];           // unsure mark / unmark / note edits
let annotators = [];
let rev = null, fi = -1, sel = null;
let loop = null, loopOn = false, lastLoop = null, loopPending = null;
let undoStack = [], saveTimer = null, saving = false, dirty = false;
const view = { t0: 0, span: 8 };
const vid = $("#vid");
const mic = new Audio(); mic.preload = "auto";
mic.preservesPitch = false; vid.preservesPitch = false;   // pitch-preserving stretch delays audio (v1 round 13)
let actx = null, gain = null;
let audioMode = store.get("v2.audio") || "earring";
const CUE_MODES = ["video", "key", "both", "none"];
let cueMode = CUE_MODES.includes(store.get("v2.cue")) ? store.get("v2.cue") : "both";
let FACE = null;

// ------------------------------------------------------------------ api
async function api(method, url, body) {
  const r = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(j.error || r.statusText); e.status = r.status; throw e; }
  return j;
}
const q = () => (WHO ? `?who=${WHO}` : "");
function toast(msg, ms = 2200) {
  const d = document.createElement("div"); d.className = "toast"; d.textContent = msg; document.body.appendChild(d);
  setTimeout(() => d.remove(), ms);
}

// ------------------------------------------------------------------ initials
function showWho() {
  const b = $("#bWho"); b.textContent = WHO || "Initials?"; b.classList.toggle("missing", !WHO);
  $("#needWho").hidden = !!WHO;
}
function askWho() {
  $("#whoModal").hidden = false; $("#whoErr").textContent = ""; const i = $("#whoInput"); i.value = WHO; setTimeout(() => i.focus(), 0);
}
function needWho() { if (WHO) return true; toast("Enter your initials first"); askWho(); return false; }
$("#whoForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const v = $("#whoInput").value.trim().toUpperCase();
  if (!/^[A-Z]{2,4}$/.test(v)) { $("#whoErr").textContent = "2–4 letters"; return; }
  $("#whoModal").hidden = true;
  if (v === WHO) return;
  try {   // typo guard: unknown initials are not blind and see every video
    const R = await api("GET", "/api/reviewers");
    if (R.length && !R.includes(v) && !confirm(`${v} is not an assigned reviewer (${R.join(", ")}).\nContinue as ${v}? (Not blind: you will see every video and everyone's progress.)`)) return;
  } catch {}
  if (!(await flushSave()) && !confirm(`Edits by ${WHO} could not be saved. Switch to ${v} anyway and lose them?`)) return;
  WHO = v; store.set("v2.who", v); showWho();
  const cur = S && S.sid; await loadSessionList(cur);
  const sid = SESS.some((s) => s.sid === cur) ? cur : firstTodo();
  if (sid) await openSession(sid);   // your own state (an assigned reviewer gets their own list)
});
$("#whoCancel").addEventListener("click", () => { $("#whoModal").hidden = true; });

// ------------------------------------------------------------------ sessions
let SESS = [];
async function loadSessionList(keep) {
  SESS = await api("GET", "/api/sessions" + q());
  const s_ = $("#session"); s_.innerHTML = "";
  const add = (parent, s) => { const o = document.createElement("option"); o.value = s.sid; o.textContent = optText(s); parent.appendChild(o); };
  if (SESS.some((s) => s.mine === true)) {       // assigned reviewer: my queue, then every other video
    for (const [label, rows] of [["My videos", SESS.filter((s) => s.mine)], ["Other videos", SESS.filter((s) => !s.mine)]]) {
      const g = document.createElement("optgroup"); g.label = `${label} (${rows.length})`; rows.forEach((s) => add(g, s)); s_.appendChild(g);
    }
  } else SESS.forEach((s) => add(s_, s));
  if (keep) s_.value = keep;
}
function optText(s) {
  return `${s.done && s.started ? "✓" : "  "} ${s.sid}   ${s.total ? `${s.left} left / ${s.total}` : "no flags"}${s.warning ? "  ⚠" : ""}`;
}
function updateOption(sum) {
  const i = SESS.findIndex((s) => s.sid === sum.sid); if (i < 0) return;
  SESS[i] = { ...sum, mine: SESS[i].mine }; const o = [...$("#session").options].find((o) => o.value === sum.sid); if (o) o.textContent = optText(sum);
  annotators = sum.annotators || annotators; headerStats();
}

async function openSession(sid) {
  savePos(true);
  if (!(await flushSave()) && !confirm(`Your latest edits in ${S ? S.sid : "this video"} could not be saved (${$("#save").textContent}).\nOpen ${sid} anyway and lose them?`)) {
    if (S) $("#session").value = S.sid; return;
  }
  conflict = false;
  S = await api("GET", `/api/session/${sid}` + q());
  store.set("v2.sid", sid); history.replaceState(null, "", "#" + sid);
  $("#session").value = sid;
  const a = S.annotation;
  if (S.rebased) toast("The predictions were updated since your last save: your chews were kept and the new predictions fill the rest (backup saved).", 7000);
  chews = (a ? a.chews : S.chews).map((c) => ({ ...c })); chewVer++;
  decisions = a ? a.decisions || {} : {};
  reviewed = a ? a.reviewed || [] : [];
  flagNotes = a ? a.flag_notes || {} : {}; ulog = a ? a.log || [] : []; closeNote(false);
  annotators = S.annotators || [];
  rev = a ? a.rev : null; undoStack = []; sel = null; loop = null; loopOn = false; loopPending = null; fi = -1; dirty = false; setSave("saved");
  const w = $("#warn"); w.hidden = !S.warning; w.textContent = "⚠ sync uncertain"; w.title = S.warning;
  if (!vid.src.endsWith(`/media/video/${sid}`)) { vid.src = `/media/video/${sid}`; mic.src = `/media/audio/${sid}`; }   // same video: keep it loaded
  else vid.pause();
  FACE = null; cuePos = null; api("GET", `/api/session/${sid}/face`).then((f) => { if (S && S.sid === sid) FACE = f; }).catch(() => {});
  applyRate(parseFloat(store.get("v2.rate") || "1"));
  await new Promise((res) => { if (vid.readyState >= 1) res(); else vid.addEventListener("loadedmetadata", res, { once: true }); setTimeout(res, 4000); });
  posWho = WHO;
  const saved = parseFloat(store.get(posKey(sid)));
  if (isFinite(saved) && saved > 0) {           // resume where this reviewer last was in this video
    const its = items(); fi = -1;
    fi = its.findIndex((it) => centreOf(it) >= saved - 0.01);   // the panel shows the next flag after here
    if (fi < 0) fi = its.length - 1;
    { const c = fi >= 0 ? chewOf(its[fi]) : null; sel = c ? c.id : null; }
    view.span = Math.min(view.span, 12); view.t0 = saved - view.span * 0.3;
    seek(saved); toast(`Resumed at ${fmtT(saved)}`);
  } else {
    const first = nextUndecided(-1);
    if (first >= 0) goto(first, false); else { view.t0 = Math.max(0, S.span[0]); seek(S.span[0]); }
  }
  refresh();
}


// ------------------------------------------------------------------ live key-vs-video stats (same rule as core.agreement)
function matchPairs(keys, ch, tol) {
  const cs = ch.slice().sort((a, b) => a - b), cand = [];
  const lb = (x) => { let lo = 0, hi = cs.length; while (lo < hi) { const m = (lo + hi) >> 1; if (cs[m] < x) lo = m + 1; else hi = m; } return lo; };
  keys.forEach((k, i) => { for (let j = lb(k - tol); j < cs.length && cs[j] <= k + tol; j++) cand.push([Math.abs(cs[j] - k), i, j]); });
  cand.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const uk = new Set(), uc = new Set(), out = [];
  for (const [, i, j] of cand) if (!uk.has(i) && !uc.has(j)) { uk.add(i); uc.add(j); out.push(keys[i] - cs[j]); }
  return out;
}
function agreement() {
  const [a, b] = S.span, k = S.keys.filter((t) => t >= a && t <= b), c = chews.map((x) => x.t).filter((t) => t >= a && t <= b);
  const lead = S.key_lead || 0, lags = matchPairs(k.map((t) => t - lead), c, S.match_tol).map((x) => x + lead), n = lags.length;
  const med = n ? median(lags) : 0, mean = n ? lags.reduce((s, x) => s + x, 0) / n : 0;
  const sd = n > 1 ? Math.sqrt(lags.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1)) : 0;
  const rsd = n ? median(lags.map((x) => Math.abs(x - med))) * 1.4826 : 0;
  return { nk: k.length, nc: c.length, n, f1: k.length + c.length ? 2 * n / (k.length + c.length) : 0, med, sd, rsd };
}
function median(v) { const s = v.slice().sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; }
function headerStats() {
  if (!S) return;
  const g = agreement(), ms = (x) => Math.round(x * 1000);
  const ppl = annotators.map((p) => `${p.who} ${p.done ? "✓" : `${p.total - p.left}/${p.total}`}`).join(" · ");
  $("#hstats").innerHTML = `<span><b>${g.n}</b>/${g.nk} keys matched</span><span>F1 <b>${g.f1.toFixed(2)}</b></span>` +
    `<span>lag <b>${ms(g.med) >= 0 ? "+" : ""}${ms(g.med)}</b> ms</span><span>SD <b>${ms(g.sd)}</b> ms</span>` +
    (ppl ? `<span class="who">${ppl}</span>` : "");
  $("#hstats").title = `Key press − video chew, matched within ±${S.match_tol} s, on ${WHO ? WHO + "'s corrected" : "the original"} chews.\n` +
    `${g.nc} video chews, ${g.nk} key presses in the video. Robust SD (MAD×1.4826): ${ms(g.rsd)} ms.` + (ppl ? `\nAnnotators (flags checked): ${ppl}` : "");
}

// ------------------------------------------------------------------ audio sync (from v1: re-sync on play/seek/rate, settle, 200 ms check)
function ensureAudio() {
  if (actx) return;
  try { actx = new AudioContext(); const src = actx.createMediaElementSource(mic); gain = actx.createGain(); src.connect(gain).connect(actx.destination); mic.volume = 1; }
  catch (e) { console.warn(e); }
  applyVolumes();
}
function applyVolumes() {
  const v = parseFloat($("#vol").value), ear = audioMode !== "video" ? v : 0;
  if (gain) gain.gain.value = ear; else mic.volume = Math.min(1, ear / 4);
  vid.muted = audioMode === "earring"; vid.volume = 1;
  document.querySelectorAll("#audioSrc button").forEach((b) => b.classList.toggle("on", b.dataset.v === audioMode));
  $("#vol").disabled = audioMode === "video";
}
function syncMic(tol = 0.03) {
  if (!S) return;
  const want = vid.currentTime - S.offset;
  mic.playbackRate = vid.playbackRate;
  if (want < 0 || (mic.duration && want > mic.duration)) { if (!mic.paused) mic.pause(); return; }
  if (!vid.paused) {
    if (mic.paused) { mic.currentTime = want; mic.play().catch(() => {}); }
    else if (Math.abs(mic.currentTime - want) > tol) mic.currentTime = want;
  } else { if (!mic.paused) mic.pause(); if (Math.abs(mic.currentTime - want) > 0.02) mic.currentTime = want; }
}
let settle = [];
function settleSync() { settle.forEach(clearTimeout); settle = [350, 900].map((ms) => setTimeout(() => syncMic(0.012), ms)); }
["play", "playing", "pause", "seeked", "ratechange"].forEach((ev) => vid.addEventListener(ev, () => { syncMic(); updatePlayBtn(); if (ev !== "pause") settleSync(); }));
setInterval(() => { if (!vid.paused) syncMic(0.03); }, 200);
function play() { ensureAudio(); if (actx && actx.state === "suspended") actx.resume(); vid.play().catch(() => {}); }
function togglePlay() { if (vid.paused) play(); else vid.pause(); }
function seek(t) {
  if (!S) return;
  vid.currentTime = clamp(t, 0, isFinite(vid.duration) ? vid.duration : S.video_end);
  syncMic(); ensureVisible(vid.currentTime); draw();
}
function applyRate(r) {
  vid.defaultPlaybackRate = mic.defaultPlaybackRate = r; vid.playbackRate = mic.playbackRate = r; store.set("v2.rate", r);
  document.querySelectorAll("#rate button").forEach((b) => b.classList.toggle("on", parseFloat(b.dataset.v) === r));
}
function updatePlayBtn() { $("#btnPlay").textContent = vid.paused ? "▶" : "❚❚"; }

// ------------------------------------------------------------------ flags
// every flag is one individual mismatch (server order = time order). Items of a run of same-kind
// mismatches carry run / run_n / run_t / run_t_end for the bulk actions (⇧D / ⇧A / ⇧S).
const items = () => (S ? S.items : []);
// a flag is done when you decided it, it lies in a stretch you marked reviewed (R), or your own chews
// already settle it (same rules as core.resolved_by_chews on the server)
const inReviewed = (t) => reviewed.some(([a, b]) => t >= a - 1e-6 && t <= b + 1e-6);
// placed or moved by the reviewer (not an untouched prediction): only these can settle a mismatch
const touched = (c) => { if (!/^o\d+$/.test(c.id)) return true; const i = +c.id.slice(1); const o = S.chews[i]; return !o || Math.abs(c.t - o.t) > 0.001; };
function resolvedByChews(it) {
  const lead = S.key_lead || 0, tol = S.match_tol || 0.25;
  const nearKey = (w) => it.key_t != null && chews.some((c) => touched(c) && Math.abs(c.t - (it.key_t - lead)) <= w);
  if (it.kind === "nochew") return nearKey(tol);
  const oc = it.chew != null ? chews.find((c) => c.id === "o" + it.chew) : null;
  const goneOrMoved = it.chew != null && (!oc || Math.abs(oc.t - it.chew_t) > 0.001);
  return it.kind === "nokey" ? goneOrMoved : goneOrMoved || nearKey(0.08);
}
const doneWhy = (it) => (!it ? null : decisions[it.id] ? "decided" : inReviewed(it.t) ? "reviewed" : resolvedByChews(it) ? "resolved" : null);
const isDone = (it) => !!doneWhy(it);
const unitOfChew = (id) => { if (!id || id[0] !== "o") return null; const it = items().find((x) => x.chew === +id.slice(1)); return it ? it.id : null; };
const runMembers = (it) => (it && it.run ? items().filter((x) => x.run === it.run) : []);
const curItem = () => items()[fi] || null;
const chewOf = (it) => (it && it.chew != null ? chews.find((c) => c.id === "o" + it.chew) : null);
function nextUndecided(from) {
  const n = items().length;
  for (let s = 1; s <= n; s++) { const i = (from + s + n) % n; if (!isDone(items()[i])) return i; }
  return -1;
}
const loopLen = () => clamp((S && S.settings && S.settings.loop_s) || 1.2, 0.6, 4);
// loop centre: the mismatch itself; for a timing mismatch the midpoint between key press and chew
const centreOf = (it) => (it.key_t != null && it.chew_t != null ? (it.key_t + it.chew_t) / 2 : it.t);
function setLoop(a, b) { loop = { a: Math.min(a, b), b: Math.max(a, b) }; lastLoop = loop; loopOn = true; loopPending = null; }
function goto(i, autoplay = true) {
  if (!items().length) return;
  fi = clamp(i, 0, items().length - 1);
  const it = curItem(), c = chewOf(it); sel = c ? c.id : null;
  const m = centreOf(it), L = loopLen();
  setLoop(m - L / 2, m + L / 2);
  view.span = Math.min(view.span, 12); view.t0 = m - view.span / 2;
  seek(m - L / 2);
  if (autoplay) play();
  refresh();
}
function advance() { const n = nextUndecided(fi); if (n >= 0) goto(n); else { vid.pause(); refresh(); } }
function decide(it, d) { if (it) decideId(it.id, d); }
function decideId(id, d) { if (id) decisions[id] = { ...d, by: WHO, at: new Date().toISOString() }; }

// ------------------------------------------------------------------ edits (all need initials)
function snapState() { return JSON.stringify([chews, decisions, fi, sel, flagNotes, ulog, reviewed]); }
function pushUndo() { undoStack.push(snapState()); if (undoStack.length > 300) undoStack.shift(); }
function undo() {
  if (!undoStack.length || !needWho()) return;
  const [c, d, f, s, fn, lg, rv] = JSON.parse(undoStack.pop()); chews = c; decisions = d; sel = s; flagNotes = fn || {}; ulog = lg || []; reviewed = rv || []; closeNote(false);
  changed(); if (f !== fi && f >= 0) goto(f, false); else refresh();
  toast("Undone", 900);
}
function changed() { chewVer++; chews.sort((a, b) => a.t - b.t); dirty = true; setSave("dirty"); clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 700); refresh(); }
let newId = 0;
const mkChew = (p) => ({ id: `n${Date.now().toString(36)}${(newId++).toString(36)}`, t: p.t, anchor: p.anchor, by: WHO });

function actAccept() {
  const it = curItem(); if (!it || !needWho()) return;
  pushUndo(); decide(it, { a: "accept" }); changed(); advance();
}
function actSnap() {
  const it = curItem(); if (!it || it.key_t == null || !needWho()) return;
  pushUndo();
  const p = place(it.key_t - keyLead()), to = p.t, c = chewOf(it);
  if (c) { decide(it, { a: "snap", from: c.t, to }); c.t = to; c.anchor = p.anchor; c.by = WHO; sel = c.id; }
  else { const n = mkChew(p); chews.push(n); sel = n.id; decide(it, { a: "add", to }); }
  changed(); advance();
}
function actDelete() {
  if (!needWho()) return;
  const it = curItem();
  const target = chews.find((c) => c.id === sel) || chewOf(it); if (!target) return;
  pushUndo();
  chews = chews.filter((c) => c !== target); sel = null;
  const unit = unitOfChew(target.id);       // only the flag of this very chew is decided
  if (unit) decideId(unit, { a: "delete", from: target.t });
  changed();
  if (it && isDone(it)) advance();
}
// bulk: decide every still-undecided item of the current run at once (one undo step); decisions stay per item
function bulk(kind) {
  const it = curItem(), M = runMembers(it).filter((x) => !isDone(x)); if (!it || !M.length || !needWho()) return;
  if ((kind === "delete" && it.kind !== "nokey") || (kind === "add" && it.kind !== "nochew")) return;
  pushUndo();
  for (const x of M) {
    if (kind === "keep") decide(x, { a: "accept", bulk: x.run });
    else if (kind === "delete") { const c = chewOf(x); if (c) { chews = chews.filter((y) => y !== c); decide(x, { a: "delete", from: c.t, bulk: x.run }); } }
    else { const p = place(x.key_t - keyLead()); chews.push(mkChew(p)); decide(x, { a: "add", to: p.t, bulk: x.run }); }
  }
  sel = null; changed();
  toast(`${kind === "keep" ? "Kept" : kind === "delete" ? "Deleted" : "Added chews at"} ${M.length} ${kind === "add" ? "key presses" : "items"}`, 1500);
  fi = items().indexOf(M[M.length - 1]); advance();
}
function addChewAt(t0, how, exact = false) {
  if (!S || !needWho()) return;
  pushUndo();
  const p = exact ? place(t0) : placePeak(t0), t = p.t;
  const n = mkChew(p); chews.push(n); sel = n.id;
  const it = curItem();      // decide the current flag only if this chew answers its key press
  if (it && !decisions[it.id] && it.key_t != null && it.kind !== "nokey" && Math.abs(t - (it.key_t - keyLead())) <= (S.match_tol || 0.25))
    decide(it, { a: "add", to: t, how });
  changed();
}
// R: everything from the start up to the red line counts as reviewed (one undo step)
function actReviewed() {
  if (!S || !needWho()) return;
  const t = vid.currentTime;
  const nOpen = items().filter((x) => x.t <= t && !isDone(x)).length;
  if (nOpen >= 3 && !confirm(`Mark everything up to ${fmtT(t)} as reviewed?\n${nOpen} open flags before this point will count as done (Z undoes).`)) return;
  pushUndo();
  const start = S.span[0];
  reviewed = reviewed.filter(([a, b]) => b > t + 1e-3 || a < start - 1e-3);   // swallowed by the new stretch
  reviewed.push([Math.min(start, t), t]); reviewed.sort((x, y) => x[0] - y[0]);
  const m = []; for (const r of reviewed) { if (m.length && r[0] <= m[m.length - 1][1] + 1e-3) m[m.length - 1][1] = Math.max(m[m.length - 1][1], r[1]); else m.push([...r]); }
  reviewed = m; logU("reviewed", null, `0–${t.toFixed(2)} s`);
  toast(`Marked reviewed up to ${fmtT(t)}`); changed();
}
const actInsert = () => addChewAt(vid.currentTime, "playhead-exact", true);   // I = exactly at the red line (no peak snap)

// ------------------------------------------------------------------ unsure (chew, or the current flag) + note
// target: the selected chew, else the current flag's chew, else the current flag itself
function unsureTarget() {
  const c = chews.find((x) => x.id === sel) || chewOf(curItem());
  if (c) return { chew: c };
  const it = curItem(); return it ? { flag: it } : null;
}
const isUnsure = (tg) => (tg.chew ? !!tg.chew.unsure : !!flagNotes[tg.flag.id]);
const noteOf = (tg) => (tg.chew ? tg.chew.note || "" : (flagNotes[tg.flag.id] || {}).note || "");
const tgName = (tg) => (!tg ? "" : tg.chew ? tg.chew.id : tg.flag.id);
let noteTg = null;
function logU(a, tg, note) { ulog.push({ a, target: tgName(tg), note: note || "", by: WHO, at: new Date().toISOString() }); }
function actUnsure() {
  const tg = unsureTarget(); if (!tg || !needWho()) return;
  if (!isUnsure(tg)) {
    pushUndo();
    const at = new Date().toISOString();
    if (tg.chew) Object.assign(tg.chew, { unsure: true, note: "", unsure_by: WHO, unsure_at: at });
    else flagNotes[tg.flag.id] = { unsure: true, note: "", by: WHO, at };
    logU("mark", tg); changed();
  }
  openNote(tg);
}
function openNote(tg) {
  noteTg = { chewId: tg.chew ? tg.chew.id : null, flagId: tg.flag ? tg.flag.id : null };
  $("#noteBox").hidden = false; const i = $("#noteIn"); i.value = noteOf(tg); i.focus(); i.select();
}
function noteTarget() {
  if (!noteTg) return null;
  if (noteTg.chewId) { const c = chews.find((x) => x.id === noteTg.chewId); return c ? { chew: c } : null; }
  const it = (S ? S.items : []).concat(items()).find((x) => x.id === noteTg.flagId); return it ? { flag: it } : null;
}
function closeNote(save) {
  const tg = noteTarget(), v = $("#noteIn").value.trim();
  if (save && tg && isUnsure(tg) && v !== noteOf(tg)) {
    pushUndo();
    if (tg.chew) tg.chew.note = v; else flagNotes[tg.flag.id].note = v;
    logU("note", tg, v); changed();
  }
  noteTg = null; $("#noteBox").hidden = true; $("#noteIn").blur(); if (S) refresh();
}
function unmarkUnsure() {
  const tg = noteTarget() || unsureTarget(); if (!tg || !isUnsure(tg) || !needWho()) return;
  pushUndo();
  if (tg.chew) { delete tg.chew.unsure; delete tg.chew.note; delete tg.chew.unsure_by; delete tg.chew.unsure_at; }
  else delete flagNotes[tg.flag.id];
  logU("unmark", tg); noteTg = null; $("#noteBox").hidden = true; $("#noteIn").blur(); changed();
}
function nextUnsure() {     // Shift+U: next unsure chew / flag after the playhead (wraps)
  const ts = chews.filter((c) => c.unsure).map((c) => ({ t: c.t, c }))
    .concat(items().filter((it) => flagNotes[it.id]).map((it) => ({ t: it.t, it })))
    .concat((S ? S.items : []).filter((it) => flagNotes[it.id] && !items().includes(it)).map((it) => ({ t: it.t, it })))
    .sort((a, b) => a.t - b.t);
  if (!ts.length) { toast("No unsure chews in this session"); return; }
  const now = vid.currentTime + loopLen() / 2 + 0.01;
  const n = ts.find((x) => x.t > now) || ts[0];
  if (n.it) { const i = items().indexOf(n.it); if (i >= 0) { goto(i, false); return; } }
  sel = n.c ? n.c.id : null; vid.pause(); const L = loopLen(); setLoop(n.t - L / 2, n.t + L / 2); view.t0 = n.t - view.span / 2; seek(n.t - L / 2); refresh();
}
$("#noteIn").addEventListener("keydown", (e) => {
  if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); closeNote(true); }
  else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeNote(false); }
});
$("#bUnmark").addEventListener("mousedown", (e) => e.preventDefault());
$("#bUnmark").addEventListener("click", (e) => { e.currentTarget.blur(); unmarkUnsure(); });
$("#unsureLine").addEventListener("click", () => { const tg = unsureTarget(); if (tg && isUnsure(tg)) openNote(tg); });

// loop: L = start here (any current loop stops), L again = end here (loop on). Button = loop on/off, Esc = cancel a started loop.
function keyLoop() {
  const t = vid.currentTime;
  if (loopPending != null) { const a = Math.min(loopPending, t), b = Math.max(loopPending, t); setLoop(a, b - a < 0.2 ? a + 0.2 : b); toast(`Loop ${fmtT(loop.a)} – ${fmtT(loop.b)}`); }
  else { loop = null; loopOn = false; loopPending = t; toast("Loop start set — press L again at the end"); }
  refresh();
}
function buttonLoop() {
  loopPending = null;
  if (loop && loopOn) { loopOn = false; loop = null; }
  else { const t = vid.currentTime, L = loopLen(); const l = lastLoop && t >= lastLoop.a - 0.05 && t <= lastLoop.b ? lastLoop : { a: t - L / 2, b: t + L / 2 }; setLoop(l.a, l.b); }
  refresh();
}

// ------------------------------------------------------------------ saving
function setSave(s, msg) { const e = $("#save"); e.className = s === "saved" ? "" : s; e.textContent = msg || (s === "dirty" ? "saving…" : s === "err" ? "not saved" : WHO ? `saved · ${WHO}` : "saved"); }
let conflict = false;       // the file changed elsewhere (409): never overwrite it, ask to reload
async function saveNow() {
  if (!S || !dirty || saving || !posWho || conflict) return;
  saving = true; dirty = false; clearTimeout(saveTimer);
  const sid = S.sid, who = posWho;           // the reviewer this session was opened for, even if initials change
  try {
    const r = await api("PUT", `/api/annotation/${sid}?who=${who}`, { rev, by: who, chews, decisions, flag_notes: flagNotes, log: ulog, reviewed });
    if (S && S.sid === sid) { rev = r.rev; } updateOption(r.summary); setSave(dirty ? "dirty" : "saved");
  } catch (e) {
    dirty = true; if (e.status === 409) conflict = true;
    setSave("err", e.status === 409 ? "changed elsewhere — reload the page" : "not saved — retrying");
    if (e.status === 409) toast("This video's file was changed elsewhere (another tab?). Reload the page; edits made here since the last save will not be saved.", 8000);
    if (e.status !== 409) saveTimer = setTimeout(saveNow, 3000);
  } finally { saving = false; if (dirty && $("#save").className !== "err") saveTimer = setTimeout(saveNow, 300); }
}
// save until nothing is pending; returns true when everything is on disk
async function flushSave() {
  for (let i = 0; i < 200 && (dirty || saving); i++) {
    if (saving) { await new Promise((r) => setTimeout(r, 50)); continue; }
    if (conflict) break;
    await saveNow();
    if (dirty && !saving && $("#save").className === "err") break;   // server refused / unreachable
  }
  return !dirty && !saving;
}
window.addEventListener("beforeunload", (e) => { if (dirty) { saveNow(); e.preventDefault(); } });

async function exportCsv() {
  if (!S || !needWho()) return;
  await flushSave();
  try { const r = await api("POST", `/api/export/${S.sid}` + q()); toast(`Exported ${r.n} chews → ${r.path} (+ ${r.keys_path.split("/").pop()})`, 4500); }
  catch (e) { toast("Export failed: " + e.message); }
}

// ------------------------------------------------------------------ panel
function fmtT(t) { const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s.toFixed(2).padStart(5, "0")}`; }
const VERB = { accept: "accepted", snap: "snapped to key", delete: "chew deleted", add: "chew added", move: "chew moved" };
function refresh() {
  const it = curItem(), n = items().length;
  $("#cur").textContent = n ? fi + 1 : 0; $("#tot").textContent = n;
  const nLeft = items().filter((x) => !isDone(x)).length;
  $("#left").textContent = n ? `${nLeft} left` : "";
  $("#what").textContent = !n ? "No flags in this session" : it ? it.text : "";
  const d = it && decisions[it.id];
  const why = doneWhy(it);
  $("#state").textContent = d ? `✓ ${VERB[d.a] || d.a}${d.bulk ? " (all in a row)" : ""}${d.by ? " · " + d.by : ""}` :
    why === "reviewed" ? "✓ in your reviewed stretch" : why === "resolved" ? "✓ settled by your edits" : "";
  const rTo = reviewed.length ? Math.max(...reviewed.map((r) => r[1])) : null;
  $("#revLine").textContent = rTo != null ? `Reviewed up to ${fmtT(rTo)}` : "";
  const c = chewOf(it), selC = chews.find((x) => x.id === sel);
  const lab = (id, txt) => { $(id).querySelector("span").textContent = txt; };
  $("#bAccept").disabled = !it || !WHO;
  lab("#bAccept", it && it.kind === "nochew" ? "Keep as is (no chew)" : "Accept chew");
  $("#bSnap").disabled = !it || it.key_t == null || !WHO;
  lab("#bSnap", it && !c && it.key_t != null ? "Add chew at key press" : "Snap chew to key");
  $("#bDelete").disabled = !(selC || c) || !WHO;
  // run of same-kind mismatches: optional bulk actions
  const rl = $("#runLine"), M = runMembers(it), mLeft = M.filter((x) => !isDone(x)).length;
  rl.hidden = !M.length;
  if (M.length) {
    $("#runTxt").textContent = `part of ${it.run_n} in a row (${it.run_t.toFixed(1)}–${it.run_t_end.toFixed(1)} s)${mLeft < M.length ? ` · ${mLeft} open` : ""}`;
    $("#bBulkDel").hidden = it.kind !== "nokey"; $("#bBulkAdd").hidden = it.kind !== "nochew";
    $("#bBulkDel").firstChild.textContent = `Delete all ${mLeft} `; $("#bBulkAdd").firstChild.textContent = `Add at all ${mLeft} key presses `;
    $("#bBulkKeep").firstChild.textContent = `Keep all ${mLeft} `;
    ["#bBulkDel", "#bBulkAdd", "#bBulkKeep"].forEach((id) => { $(id).disabled = !mLeft || !WHO; });
  }
  const ut = unsureTarget(), un = ut && isUnsure(ut);
  $("#bUnsure").disabled = !ut || !WHO; $("#bUnsure").classList.toggle("on", !!un);
  lab("#bUnsure", !ut ? "? Unsure" : un ? "? Edit note" : ut.chew ? "? Unsure chew" : "? Unsure flag");
  const ul = $("#unsureLine"); ul.hidden = !un || !$("#noteBox").hidden;
  if (un) ul.textContent = `? unsure ${ut.chew ? "chew" : "flag"}${noteOf(ut) ? " — " + noteOf(ut) : " (no note)"}  ✎`;
  $("#bInsert").disabled = !S || !WHO; $("#bReviewed").disabled = !S || !WHO;
  $("#bPrev").disabled = $("#bNext").disabled = !n;
  $("#bUndo").disabled = !undoStack.length || !WHO;
  $("#bLoop").classList.toggle("on", !!(loop && loopOn));
  $("#done").hidden = !(n && nLeft === 0);
  showWho(); headerStats(); draw();
}

// ------------------------------------------------------------------ graph: jaw wave + chews + key presses
const cv = $("#tl"), g = cv.getContext("2d");
let W = 0, H = 0;
function resize() {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  W = r.width; H = r.height; cv.width = W * dpr; cv.height = H * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0); draw();
}
window.addEventListener("resize", resize);
const X = (t) => (t - view.t0) / view.span * W;
const T = (x) => view.t0 + x / W * view.span;
const WAVE = [16, 92], KEYS = [106, 126];
function ensureVisible(t) { if (t < view.t0 || t > view.t0 + view.span) view.t0 = t - view.span * 0.3; }
function jawAt(t) {
  const j = S && S.jaw; if (!j) return null;
  const x = (t - j.t0) / j.dt, i = Math.floor(x);
  if (i < 0 || i + 1 >= j.v.length) return null;
  return j.v[i] + (j.v[i + 1] - j.v[i]) * (x - i);
}
function yJ(v) {
  const j = S.jaw; if (v == null || !j) return (WAVE[0] + WAVE[1]) / 2;
  return clamp(WAVE[1] - (v - j.lo) / (j.hi - j.lo || 1) * (WAVE[1] - WAVE[0]), WAVE[0] - 2, WAVE[1] + 2);
}
const dotY = (t) => yJ(jawAt(t));
// Placement: a chew goes at the mouth-open PEAK of the jaw wave (local maximum, prominence ≥ 0.3)
// nearest the target within ±0.25 s, + peak_offset_ms (⚙, default 50 ms). No peak (face lost / flat
// wave) → exactly at the target, anchor "exact".
function peakNear(target) {
  const j = S && S.jaw; if (!j) return null;
  const n = j.v.length, w = Math.round(0.6 / j.dt);
  const i0 = Math.max(1, Math.floor((target - PEAK_WIN - j.t0) / j.dt)), i1 = Math.min(n - 2, Math.ceil((target + PEAK_WIN - j.t0) / j.dt));
  let best = null, bd = Infinity;
  for (let i = i0; i <= i1; i++) {
    const v = j.v[i];
    if (!(v > j.v[i - 1] && v >= j.v[i + 1])) continue;
    let lo = v, ro = v;      // lowest point on each side before the wave rises above this peak (≤ 0.6 s)
    for (let k = i - 1; k >= Math.max(0, i - w) && j.v[k] <= v; k--) lo = Math.min(lo, j.v[k]);
    for (let k = i + 1; k <= Math.min(n - 1, i + w) && j.v[k] <= v; k++) ro = Math.min(ro, j.v[k]);
    if (v - Math.max(lo, ro) < PEAK_PROM) continue;
    const ti = j.t0 + i * j.dt, d = Math.abs(ti - target);
    if (d < bd) { bd = d; best = ti; }
  }
  return best;
}
const peakOff = () => ((S && S.settings && S.settings.peak_offset_ms != null ? S.settings.peak_offset_ms : 50) / 1000);
// No automatic snapping: chews go exactly where you put them. Alt (double-click / drag) = snap to the peak.
function placePeak(target) {
  const pk = peakNear(target);
  return pk == null ? { t: target, anchor: "exact" } : { t: pk + peakOff(), anchor: "peak" };
}
function place(target) { return { t: target, anchor: "exact" }; }

function draw() {
  if (!W) return;
  g.clearRect(0, 0, W, H);
  if (!S) return;
  g.fillStyle = "rgba(0,0,0,.35)";   // outside the part where video and earring audio overlap
  if (S.span[0] > view.t0) g.fillRect(0, 0, X(S.span[0]), H);
  if (S.span[1] < view.t0 + view.span) g.fillRect(X(S.span[1]), 0, W - X(S.span[1]), H);
  g.fillStyle = "rgba(80,200,120,.55)";   // stretches you marked reviewed (R): green bar along the bottom
  for (const [a, b] of reviewed) if (b > view.t0 && a < view.t0 + view.span) g.fillRect(X(Math.max(a, view.t0)), H - 4, X(Math.min(b, view.t0 + view.span)) - X(Math.max(a, view.t0)), 4);
  const step = view.span > 40 ? 10 : view.span > 15 ? 5 : 1;
  g.font = "10px -apple-system, sans-serif";
  for (let s = Math.ceil(view.t0 / step) * step; s < view.t0 + view.span; s += step) {
    const x = X(s); g.fillStyle = "rgba(255,255,255,.07)"; g.fillRect(x, WAVE[0], 1, WAVE[1] - WAVE[0]);
    g.fillStyle = "rgba(255,255,255,.4)"; g.fillText(fmtT(s).replace(/\.00$/, ""), x + 3, 102);
  }
  if (loop && loopOn) {
    const a = X(loop.a), b = X(loop.b);
    g.fillStyle = "rgba(255,154,46,.13)"; g.fillRect(a, 0, b - a, H);
    g.fillStyle = "rgba(255,154,46,.85)"; g.fillRect(a - 1, 0, 2, H); g.fillRect(b - 1, 0, 2, H);
    g.fillRect(a - 4, H / 2 - 8, 3, 16); g.fillRect(b + 1, H / 2 - 8, 3, 16);   // grab handles
  }
  if (loopPending != null) { g.setLineDash([3, 3]); g.strokeStyle = "#ff9a2e"; g.beginPath(); g.moveTo(X(loopPending), 0); g.lineTo(X(loopPending), H); g.stroke(); g.setLineDash([]); }
  // jaw wave
  const j = S.jaw;
  if (j) {
    const i0 = Math.max(0, Math.floor((view.t0 - j.t0) / j.dt)), i1 = Math.min(j.v.length - 1, Math.ceil((view.t0 + view.span - j.t0) / j.dt));
    const st = Math.max(1, Math.floor((i1 - i0) / (W * 1.5)));
    g.strokeStyle = "#aab3c5"; g.lineWidth = 1.5; g.beginPath();
    for (let i = i0; i <= i1; i += st) { const x = X(j.t0 + i * j.dt), y = yJ(j.v[i]); i === i0 ? g.moveTo(x, y) : g.lineTo(x, y); }
    g.stroke(); g.lineWidth = 1;
  }
  // ghosts of original chews that were moved or deleted
  const now = new Map(chews.map((c) => [c.id, c.t]));
  g.strokeStyle = "rgba(170,179,197,.7)";
  for (const o of S.chews) {
    const t = now.get(o.id); if (t != null && Math.abs(t - o.t) < 1e-4) continue;
    const x = X(o.t); if (x < -5 || x > W + 5) continue;
    g.beginPath(); g.arc(x, dotY(o.t), 3, 0, 7); g.stroke();
  }
  // flags
  const it0 = curItem();
  for (const it of items()) {
    if (it.run && it.run_t === it.t) {     // first item of a run: a faint orange bar spanning the run
      const a = X(it.run_t), b2 = Math.max(X(it.run_t_end), a + 6);
      if (b2 > -10 && a < W + 10) { g.fillStyle = "rgba(255,154,46,.35)"; g.fillRect(a - 3, 0, b2 - a + 6, 4); }
    }
    const x = X(it.t); if (x < -10 || x > W + 10) continue;
    const cur = it === it0;
    if (flagNotes[it.id]) { g.fillStyle = "#c9a7ff"; g.font = "bold 11px -apple-system, sans-serif"; g.fillText("?", x + 7, 10); }
    g.fillStyle = isDone(it) ? "rgba(140,200,140,.95)" : "#ff9a2e";
    g.beginPath(); g.moveTo(x - (cur ? 7 : 5), 0); g.lineTo(x + (cur ? 7 : 5), 0); g.lineTo(x, cur ? 10 : 8); g.fill();
    if (cur) { g.fillStyle = "rgba(255,154,46,.22)"; g.fillRect(x - 1, 10, 2, H - 10); }
  }
  // key presses (reference) along the bottom
  g.fillStyle = "#fff";
  for (const k of S.keys) { const x = X(k); if (x >= -2 && x <= W + 2) g.fillRect(x - 1, KEYS[0], 2, KEYS[1] - KEYS[0]); }
  // video chews as dots on the wave
  for (const c of chews) {
    const x = X(c.t); if (x < -6 || x > W + 6) continue;
    const s = c.id === sel || (drag && c.id === drag.id);
    const y = dotY(c.t), r = s ? 6 : 4.5;
    if (c.unsure) {      // unsure: hollow ring + "?"
      g.beginPath(); g.arc(x, y, r + 1, 0, 7); g.fillStyle = "#262b36"; g.fill();
      g.lineWidth = 2.5; g.strokeStyle = s ? "#ffd84a" : "#c9a7ff"; g.stroke(); g.lineWidth = 1;
      g.fillStyle = "#c9a7ff"; g.font = "bold 11px -apple-system, sans-serif"; g.fillText("?", x + r + 2, y - r);
      continue;
    }
    g.beginPath(); g.arc(x, y, r, 0, 7);
    g.fillStyle = s ? "#ffd84a" : "#4c9bff"; g.fill(); g.lineWidth = 2; g.strokeStyle = "#262b36"; g.stroke(); g.lineWidth = 1;
  }
  lastDrawT = vid.currentTime;
  const px = X(vid.currentTime); g.fillStyle = "#ff4d4d"; g.fillRect(px - 1, 0, 2, H);
  $("#time").textContent = fmtT(vid.currentTime);
}

let drag = null, pan = null, loopDrag = null, lastDrawT = -1;
function hitChew(x, y) {
  let best = null, bd = 8;
  for (const c of chews) { const dx = Math.abs(X(c.t) - x); if (dx < bd && Math.abs(dotY(c.t) - y) < 14) { bd = dx; best = c; } }
  return best;
}
function hitFlag(x, y) {
  if (y > 13) return -1;
  let best = -1, bd = 8;
  items().forEach((it, i) => {
    const d = Math.abs(X(it.t) - x);
    if (d < bd) { bd = d; best = i; } });
  return best;
}
function hitLoop(x) {
  if (!loop || !loopOn) return null;
  if (Math.abs(x - X(loop.a)) < 6) return "a";
  if (Math.abs(x - X(loop.b)) < 6) return "b";
  return null;
}
const pos = (e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
cv.addEventListener("pointerdown", (e) => {
  if (!S || e.button !== 0) return; const [x, y] = pos(e); cv.setPointerCapture(e.pointerId);
  const f = hitFlag(x, y); if (f >= 0) { goto(f); return; }
  const le = hitLoop(x); if (le) { loopDrag = le; return; }
  const c = hitChew(x, y);
  if (c) { drag = { id: c.id, x0: x, t0: c.t, moved: false, snap: snapState() }; sel = c.id; refresh(); return; }
  pan = { x0: x, v0: view.t0, moved: false };
});
cv.addEventListener("pointermove", (e) => {
  const [x, y] = pos(e);
  if (loopDrag) { loop[loopDrag] = T(x); if (loop.a > loop.b) { [loop.a, loop.b] = [loop.b, loop.a]; loopDrag = loopDrag === "a" ? "b" : "a"; } lastLoop = loop; draw(); return; }
  if (drag) {
    if (Math.abs(x - drag.x0) > 2) {
      if (!drag.moved && !needWho()) { drag = null; return; }
      drag.moved = true;
    }
    if (drag.moved) { const c = chews.find((c) => c.id === drag.id); if (c) { c.t = drag.t0 + (x - drag.x0) / W * view.span; chewVer++; draw(); } }
    return;
  }
  if (pan) { if (Math.abs(x - pan.x0) > 3) pan.moved = true; if (pan.moved) { view.t0 = pan.v0 - (x - pan.x0) / W * view.span; draw(); } return; }
  const hc = hitChew(x, y), hf = hitFlag(x, y), hfi = hf >= 0 ? items()[hf] : null;
  cv.title = hc && hc.unsure ? `Unsure${hc.note ? ": " + hc.note : ""}` : hfi && flagNotes[hfi.id] ? `Unsure flag${flagNotes[hfi.id].note ? ": " + flagNotes[hfi.id].note : ""}` : "";
  cv.style.cursor = hf >= 0 ? "pointer" : hitLoop(x) ? "col-resize" : hc ? "ew-resize" : "crosshair";
});
cv.addEventListener("pointercancel", () => { if (drag) { const d = drag; drag = null; const c = chews.find((c) => c.id === d.id); if (c && d.moved) { c.t = d.t0; chewVer++; } } pan = null; loopDrag = null; refresh(); });
cv.addEventListener("pointerup", (e) => {
  const [x] = pos(e);
  if (loopDrag) { loopDrag = null; refresh(); return; }
  if (drag) {
    const d = drag; drag = null;
    const c = chews.find((c) => c.id === d.id);
    if (d.moved && c) {
      undoStack.push(d.snap); c.by = WHO;
      const p = e.altKey ? placePeak(c.t) : place(c.t); c.t = p.t; c.anchor = p.anchor;   // drag = exactly where released (Alt+drag = snap to peak)
      const unit = unitOfChew(d.id) || (curItem() && chewOf(curItem()) === c ? curItem().id : null);
      if (unit) decideId(unit, { a: "move", from: d.t0, to: c.t });
      changed();
    } else if (c) { seek(c.t); refresh(); }
    return;
  }
  if (pan) { const p = pan; pan = null; if (!p.moved) { sel = null; seek(T(x)); refresh(); } }
});
cv.addEventListener("dblclick", (e) => {
  if (!S) return; const [x, y] = pos(e);
  if (y < 14 || hitChew(x, y)) return;
  addChewAt(T(x), e.altKey ? "graph-peak" : "graph", !e.altKey);   // double-click = exact; Alt+double-click = snap to peak
});
cv.addEventListener("wheel", (e) => {
  e.preventDefault(); if (!S) return;
  const [x] = pos(e);
  if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) view.t0 += e.deltaX / W * view.span;
  else {
    const tm = T(x), f = Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.002));
    view.span = clamp(view.span * f, 1, Math.max(30, (S.video_end || 600) + 10)); view.t0 = tm - x / W * view.span;
  }
  draw();
}, { passive: false });

// ------------------------------------------------------------------ on-video CHEW cue (driven by the video clock every frame)
const CUE_DUR = 0.2;
let cuePos = null;
function recent(arr, t) {   // arr sorted: is there an event in (t - CUE_DUR, t]?
  let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] <= t) lo = m + 1; else hi = m; }
  return lo > 0 && t - arr[lo - 1] < CUE_DUR;
}
function videoRect() {   // where the picture is inside the <video> box (object-fit: contain)
  const bw = vid.clientWidth, bh = vid.clientHeight, vw = vid.videoWidth || 16, vh = vid.videoHeight || 9;
  const s = Math.min(bw / vw, bh / vh); return { x: (bw - vw * s) / 2, y: (bh - vh * s) / 2, w: vw * s, h: vh * s };
}
function faceAt(t) {     // interpolated face box (normalised), or null
  if (!FACE) return null;
  const x = t * FACE.hz, i = Math.floor(x), f = x - i, A = (k) => (k >= 0 && k < FACE.cx.length && FACE.cx[k] != null ? k : -1);
  const a = A(i), b = A(i + 1); if (a < 0 && b < 0) return null;
  const g = (key) => (a >= 0 && b >= 0 ? FACE[key][a] * (1 - f) + FACE[key][b] * f : FACE[key][a >= 0 ? a : b]);
  return { cx: g("cx"), cy: g("cy"), x0: g("x0"), x1: g("x1"), y0: g("y0") };
}
function faceBoxPx(t) { const fc = faceAt(t), r = videoRect(); if (!fc) return null;
  return { l: r.x + fc.x0 * r.w, r: r.x + fc.x1 * r.w, t: r.y + fc.y0 * r.h, b: r.y + fc.cy * r.h, cx: r.x + fc.cx * r.w, cy: r.y + fc.cy * r.h }; }
function updateCue() {
  const el = $("#cue");
  if (!S || cueMode === "none") { el.hidden = true; return; }
  el.hidden = false;
  const t = vid.currentTime, V = el.querySelector(".cueV"), K = el.querySelector(".cueK");
  const both = cueMode === "both";
  V.classList.toggle("off", cueMode === "key"); K.classList.toggle("off", cueMode === "video");
  const vOn = cueMode !== "key" && recent(chewTimes(), t), kOn = cueMode !== "video" && recent(S.keys, t);
  V.classList.toggle("on", vOn); K.classList.toggle("on", kOn);
  const cq = V.querySelector(".cq"); if (cq) cq.classList.toggle("show", vOn && chews.some((c) => c.unsure && c.t <= t && c.t > t - CUE_DUR));
  V.classList.toggle("ph", !vOn); K.classList.toggle("ph", !kOn);   // always a faint placeholder: the word brightens in place, never pops in
  // position: hugging the right edge of the jaw (left edge if no room), top line at chin height; no easing
  const r = videoRect(), w = el.offsetWidth, h = el.offsetHeight, fb = faceBoxPx(t);
  if (fb) {
    const gap = 6;
    let x = fb.r + gap;
    if (x + w > r.x + r.w - 4) x = fb.l - gap - w;   // not enough room on the right
    const y = both ? fb.cy - h / 2 : fb.cy - h * 0.6;
    cuePos = { x: clamp(x, r.x + 4, r.x + r.w - w - 4), y: clamp(y, r.y + 4, r.y + r.h - h - 4) };
  } else if (!cuePos) cuePos = { x: r.x + r.w - w - 24, y: r.y + r.h * 0.7 - h / 2 };
  el.style.transform = `translate(${Math.round(cuePos.x)}px, ${Math.round(cuePos.y)}px)`;
}
let _ct = null, _cv = -1, chewVer = 0;   // chewVer: bumped on every chew edit
function chewTimes() { if (_cv !== chewVer) { _cv = chewVer; _ct = chews.map((c) => c.t).sort((a, b) => a - b); } return _ct; }
function setCueMode(m) {
  cueMode = m; store.set("v2.cue", m);
  document.querySelectorAll("#cueMode button").forEach((b) => b.classList.toggle("on", b.dataset.v === m)); updateCue();
}

function tick() {
  if (S && !vid.paused) {
    const t = vid.currentTime;
    if (loop && loopOn && t >= loop.b && t < loop.b + 0.3) vid.currentTime = loop.a;   // only wraps when it ran into the end
    if (!drag && !pan && !loopDrag && (t > view.t0 + view.span * 0.9 || t < view.t0)) view.t0 = t - view.span * 0.2;
    draw();
  }
  else if (S && Math.abs(vid.currentTime - lastDrawT) > 1e-4) draw();   // paused seek / frame step
  updateCue();
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// ------------------------------------------------------------------ popovers
function popover(tplId, onOpen) {
  const p = $("#pop");
  if (!p.hidden && p.dataset.tpl === tplId) { p.hidden = true; return; }
  p.innerHTML = ""; p.appendChild($(tplId).content.cloneNode(true)); p.dataset.tpl = tplId; p.hidden = false;
  if (onOpen) onOpen(p);
}
function openHelp() {
  popover("#helpTpl", () => {
    if (!S) return; const s = S.stats;
    $("#statsLine").textContent = `This session's flags: typical lag (key − video) ${s.median_lag_ms} ms, spread ${s.spread_ms} ms → flagged beyond ±${s.threshold_ms} ms from it.`;
  });
}
function openSettings() {
  popover("#setTpl", async () => {
    const st = await api("GET", "/api/settings");
    $("#sK").value = st.k; $("#sF").value = st.floor_ms; $("#sP").value = st.peak_offset_ms; $("#sL").value = st.loop_s;
    $("#sApply").onclick = async () => {
      await api("PUT", "/api/settings", { k: parseFloat($("#sK").value), floor_ms: parseFloat($("#sF").value), peak_offset_ms: parseFloat($("#sP").value), loop_s: clamp(parseFloat($("#sL").value) || 1.2, 0.6, 4), by: WHO });
      $("#pop").hidden = true;
      const sid = S && S.sid; await loadSessionList(sid); if (sid) await openSession(sid);
      toast("Flags recomputed");
    };
  });
}
document.addEventListener("pointerdown", (e) => {
  const p = $("#pop"); if (!p.hidden && !p.contains(e.target) && !e.target.closest("#bHelp,#bSettings,#bMine")) p.hidden = true;
});

// ------------------------------------------------------------------ overview: all participants
let OV = null, OV_BLIND = false, ovOpen = new Set();
async function openOverview() {
  await flushSave();
  $("#overview").hidden = false; $("#ovTable").innerHTML = '<p class="muted">Loading…</p>';
  const ov = await api("GET", "/api/overview" + q()); OV = ov.groups; OV_BLIND = ov.blind;
  if (S) ovOpen.add(S.sid.split("_")[0]);
  $("#ovNote").textContent = WHO ? `stats on ${WHO}'s corrected chews (original where not started)` : "stats on the original video chews";
  drawOvChart(); drawOvTable();
}
const fms = (x) => `${x >= 0 ? "+" : ""}${Math.round(x)}`;
function drawOvChart() {
  const w = 940, h = 150, l = 44, r = 10, t = 12, b = 24, n = OV.length;
  const lo = Math.min(-150, ...OV.map((p) => p.median_lag_ms - p.sd_ms)), hi = Math.max(150, ...OV.map((p) => p.median_lag_ms + p.sd_ms));
  const y = (v) => t + (hi - v) / (hi - lo) * (h - t - b), x = (i) => l + (i + 0.5) * (w - l - r) / n;
  let s = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Median lag key minus video per participant, with ± 1 SD">`;
  for (const v of [-200, -100, 0, 100, 200]) if (v >= lo && v <= hi)
    s += `<line x1="${l}" x2="${w - r}" y1="${y(v)}" y2="${y(v)}" stroke="${v ? "#eef0f4" : "#c9ced8"}"/><text x="${l - 6}" y="${y(v) + 4}" text-anchor="end" font-size="10" fill="#6b7385">${v}</text>`;
  s += `<text x="${l}" y="9" font-size="10" fill="#6b7385">median lag key − video (ms), bar = ±1 SD</text>`;
  OV.forEach((p, i) => {
    const cx = x(i);
    s += `<g class="ovdot" data-i="${i}"><rect x="${cx - 16}" y="${t}" width="32" height="${h - t - b}" fill="transparent"/>` +
      `<line x1="${cx}" x2="${cx}" y1="${y(p.median_lag_ms + p.sd_ms)}" y2="${y(p.median_lag_ms - p.sd_ms)}" stroke="#4c9bff" stroke-width="2" stroke-linecap="round"/>` +
      `<circle cx="${cx}" cy="${y(p.median_lag_ms)}" r="5" fill="#2a78e4" stroke="#fff" stroke-width="2"/>` +
      `<text x="${cx}" y="${h - 8}" text-anchor="middle" font-size="11" fill="#4a5162">${p.pid}</text></g>`;
  });
  $("#ovChart").innerHTML = s + "</svg>";
  const tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true; $("#ovChart").appendChild(tip);
  $("#ovChart").querySelectorAll(".ovdot").forEach((el) => {
    el.addEventListener("mousemove", (e) => { const p = OV[+el.dataset.i]; tip.hidden = false; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px";
      tip.textContent = `${p.pid}: lag ${fms(p.median_lag_ms)} ms, SD ${Math.round(p.sd_ms)} ms, F1 ${p.f1.toFixed(2)}, ${p.matched}/${p.n_keys} matched`; });
    el.addEventListener("mouseleave", () => { tip.hidden = true; });
  });
}
function ppl(list) { return (list || []).map((p) => `${p.who} ${p.done ? "✓" : `${p.total - p.left}/${p.total}`}`).join(", "); }
function drawOvTable() {
  const ann = !OV_BLIND;   // assigned reviewers never see who else worked on a session
  let h = `<table><thead><tr><th class="l">Participant / session</th>${ann ? '<th class="l">Annotators</th>' : ""}<th>Key presses</th><th>Video chews (orig → corr.)</th>` +
    `<th>Matched</th><th>F1</th><th>Median lag</th><th>SD</th><th>Flags left${WHO ? " (" + WHO + ")" : ""}</th><th title="Chews / flags you marked unsure">Unsure</th><th></th></tr></thead><tbody>`;
  for (const p of OV) {
    const open = ovOpen.has(p.pid);
    h += `<tr class="p" data-pid="${p.pid}"><td>${open ? "▾" : "▸"} ${p.pid} <span class="muted">· ${p.sessions.length}</span></td>${ann ? "<td></td>" : ""}<td>${p.n_keys}</td>` +
      `<td>${p.n_chews_orig} → ${p.n_chews}</td><td>${p.matched}</td><td>${p.f1.toFixed(2)}</td><td>${fms(p.median_lag_ms)} ms</td><td>${Math.round(p.sd_ms)} ms</td>` +
      `<td>${p.left} / ${p.total}</td><td>${p.n_unsure ? "? " + p.n_unsure : ""}</td><td></td></tr>`;
    if (!open) continue;
    for (const s of p.sessions) {
      h += `<tr class="s${S && s.sid === S.sid ? " cur" : ""}" data-sid="${s.sid}"><td>${s.sid.split("_")[1]}${s.warning ? " ⚠" : ""}</td>${ann ? `<td class="l">${ppl(s.annotators) || '<span class="muted">–</span>'}</td>` : ""}` +
        `<td>${s.n_keys}</td><td>${s.n_chews_orig} → ${s.n_chews}</td><td>${s.matched}</td><td>${s.f1.toFixed(2)}</td>` +
        `<td>${fms(s.median_lag_ms)} ms</td><td>${Math.round(s.sd_ms)} ms</td><td>${s.total ? (s.left ? `${s.left} / ${s.total}` : "✓") : "–"}</td><td>${s.n_unsure ? "? " + s.n_unsure : ""}</td>` +
        `<td>${ann && (s.annotators || []).length > 1 ? `<button class="mbtn" data-merge="${s.sid}" title="Combine annotators (agreements applied, conflicts listed)">Merge</button>` : ""}</td></tr>`;
    }
  }
  $("#ovTable").innerHTML = h + "</tbody></table>";
}
$("#ovTable").addEventListener("click", async (e) => {
  const m = e.target.closest("[data-merge]");
  if (m) { e.stopPropagation(); const r = await api("POST", `/api/merge/${m.dataset.merge}` + q()); toast(`Merged ${r.annotators.join(", ")}: ${r.n_agree} agreed, ${r.n_conflicts} conflicts → ${r.path}`, 5000); return; }
  const p = e.target.closest("tr.p"); if (p) { const id = p.dataset.pid; ovOpen.has(id) ? ovOpen.delete(id) : ovOpen.add(id); drawOvTable(); return; }
  const s = e.target.closest("tr.s"); if (s) { $("#overview").hidden = true; await openSession(s.dataset.sid); }
});
$("#ovClose").addEventListener("click", () => { $("#overview").hidden = true; });
$("#overview").addEventListener("pointerdown", (e) => { if (e.target.id === "overview") $("#overview").hidden = true; });

// ------------------------------------------------------------------ my videos: the reviewer's queue (all videos for non-assigned initials)
const mineList = () => SESS.filter((s) => s.mine !== false);
const firstTodo = () => (mineList().find((s) => !(s.done && s.started)) || mineList()[0] || {}).sid;
function openMine() {
  popover("#mineTpl", (p) => {
    const box = p.querySelector("#mineList");
    const L = mineList();
    p.querySelector("#mineHead").textContent = WHO ? `${WHO} · ${L.length} videos` : `All videos (${L.length})`;
    const done = L.filter((s) => s.done && s.started).length;
    p.querySelector("#mineSum").textContent = `${done} done`;
    box.innerHTML = L.map((s, i) => `<div class="mrow${S && s.sid === S.sid ? " cur" : ""}" data-sid="${s.sid}"><span class="mi">${i + 1}</span>` +
      `<span class="ms">${s.sid}${s.warning ? " ⚠" : ""}</span><span class="mp">${s.total ? `${s.total - s.left} / ${s.total}` : "no flags"}</span>` +
      `<span class="mu">${s.n_unsure ? "? " + s.n_unsure : ""}</span><span class="md">${s.done && s.started ? "✓" : ""}</span></div>`).join("");
    const cur = box.querySelector(".cur"); if (cur) cur.scrollIntoView({ block: "center" });
    box.onclick = async (e) => { const r = e.target.closest(".mrow"); if (!r) return; $("#pop").hidden = true; await openSession(r.dataset.sid); };
  });
}

// ------------------------------------------------------------------ wiring
const on = (id, f) => $(id).addEventListener("click", (e) => { e.currentTarget.blur(); f(); });
on("#btnPlay", togglePlay);
on("#bBulkDel", () => bulk("delete")); on("#bBulkKeep", () => bulk("keep")); on("#bBulkAdd", () => bulk("add")); on("#bUnsure", actUnsure); on("#bAccept", actAccept); on("#bSnap", actSnap); on("#bDelete", actDelete); on("#bInsert", actInsert); on("#bReviewed", actReviewed);
const nextF = () => items().length && goto((fi + 1) % items().length), prevF = () => items().length && goto((fi - 1 + items().length) % items().length);
on("#bNext", nextF); on("#bPrev", prevF);
on("#bUndo", undo); on("#bLoop", buttonLoop); on("#bExport", exportCsv);
on("#bMine", openMine); on("#bHelp", openHelp); on("#bSettings", openSettings); on("#bAll", openOverview); on("#bWho", askWho);
$("#needWho").addEventListener("click", askWho);
document.querySelectorAll("#rate button").forEach((b) => b.addEventListener("click", () => { b.blur(); applyRate(parseFloat(b.dataset.v)); }));
document.querySelectorAll("#audioSrc button").forEach((b) => b.addEventListener("click", () => {
  b.blur(); ensureAudio(); audioMode = b.dataset.v; store.set("v2.audio", audioMode); applyVolumes();
}));
$("#vol").addEventListener("input", applyVolumes);
document.querySelectorAll("#cueMode button").forEach((b) => b.addEventListener("click", () => { b.blur(); setCueMode(b.dataset.v); }));
$("#session").addEventListener("change", (e) => { e.target.blur(); openSession(e.target.value); });
vid.addEventListener("click", togglePlay);

document.addEventListener("keydown", (e) => {
  if (!$("#whoModal").hidden) { if (e.key === "Escape") $("#whoModal").hidden = true; return; }
  if (!$("#overview").hidden) { if (e.key === "Escape") $("#overview").hidden = true; return; }
  if (e.target.matches("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z" && !e.target.matches("input")) { e.preventDefault(); undo(); }
    return;
  }
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  const step = (d) => { vid.pause(); seek(vid.currentTime + d); };
  const map = {
    " ": togglePlay, ArrowRight: nextF, ArrowLeft: prevF,
    ",": () => step(-FRAME), ".": () => step(FRAME), "<": () => step(-0.1), ">": () => step(0.1),
    a: actAccept, s: actSnap, d: actDelete, Delete: actDelete, Backspace: actDelete, i: actInsert, r: actReviewed, z: undo, l: keyLoop,
    "1": () => applyRate(0.25), "2": () => applyRate(0.5), "3": () => applyRate(1),
    v: openMine, c: () => setCueMode(CUE_MODES[(CUE_MODES.indexOf(cueMode) + 1) % 4]), "?": openHelp, Escape: () => { $("#pop").hidden = true; loopPending = null; draw(); },
  };
  if (e.shiftKey && (k === "d" || k === "a" || k === "s")) { e.preventDefault(); bulk(k === "d" ? "delete" : k === "a" ? "keep" : "add"); return; }
  if (k === "u") { e.preventDefault(); if (e.shiftKey) nextUnsure(); else actUnsure(); return; }
  const f = map[k]; if (!f) return;
  e.preventDefault(); f();
});

(async function init() {
  resize(); applyVolumes(); showWho(); setCueMode(cueMode);
  $("#cue .cueV").innerHTML = 'CHEW<span class="cq">?</span>';
  await loadSessionList();
  const want = location.hash.slice(1) || store.get("v2.sid");
  const sid = SESS.some((s) => s.sid === want) ? want : firstTodo();
  if (sid) await openSession(sid);
  if (!WHO) askWho();
})();

// remember position: while playing (≤1/s), on pause/seek, and when leaving the page
vid.addEventListener("timeupdate", () => savePos(false));
vid.addEventListener("pause", () => savePos(true));
vid.addEventListener("seeked", () => savePos(true));
window.addEventListener("pagehide", () => savePos(true));
window.addEventListener("beforeunload", () => savePos(true));
