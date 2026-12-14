"""Build a local HTML player that overlays each synced shot on the game video.

Usage: python -m src.viewer --game-id 0022400123 --video data/video/game.mp4
Input:  data/<game_id>/sync.csv (from sync_clock), data/<game_id>/contest.csv (optional, src.contest)
Output: data/<game_id>/viewer.html (open it in a browser; it plays the local video)
"""
import argparse
import json
import logging
import os

import pandas as pd

from src.utils import game_dir, validate_game_id, validate_video_path

log = logging.getLogger(__name__)

FIELDS = ["GAME_EVENT_ID", "PLAYER_NAME", "TEAM_NAME", "PERIOD", "MINUTES_REMAINING",
          "SECONDS_REMAINING", "ACTION_TYPE", "SHOT_TYPE", "SHOT_DISTANCE", "SHOT_MADE_FLAG",
          "video_ts", "window_start", "window_end"]
CONTEST_FIELDS = ["status", "defender_ft", "defenders_seen", "contest", "xfg", "zone_fg", "zone_makes", "zone_attempts",
                  "contest_factor", "type_factor", "league_xfg", "difficulty", "difficulty_label",
                  "pts_above_expected"]


def shots_for_viewer(sync_df, contest_df=None):
    """Synced shots only, in video order, as plain dicts for the page (with contest data if any)."""
    df = sync_df[sync_df["video_ts"].notna()].sort_values("video_ts")[FIELDS]
    if contest_df is not None:
        cols = ["GAME_EVENT_ID"] + [c for c in CONTEST_FIELDS if c in contest_df.columns]
        df = df.merge(contest_df[cols], on="GAME_EVENT_ID", how="left")
    return json.loads(df.to_json(orient="records"))


def build_viewer(game_id, video):
    gdir = game_dir(game_id)
    contest_file = gdir / "contest.csv"
    contest = pd.read_csv(contest_file) if contest_file.exists() else None
    shots = shots_for_viewer(pd.read_csv(gdir / "sync.csv"), contest)
    overlay_file = gdir / "overlay.json"
    overlay = overlay_file.read_text(encoding="utf-8") if overlay_file.exists() else "{}"
    out = gdir / "viewer.html"
    video_src = os.path.relpath(video, gdir)
    html = (PAGE.replace("__GAME_ID__", game_id)
                .replace("__VIDEO_SRC__", json.dumps(video_src))
                .replace("__SHOTS__", json.dumps(shots))
                .replace("__OVERLAY__", overlay))
    out.write_text(html, encoding="utf-8")
    log.info("Wrote %s (%d shots)", out, len(shots))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-id", required=True)
    p.add_argument("--video", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_viewer(validate_game_id(args.game_id), validate_video_path(args.video))


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Shotmeter · __GAME_ID__</title>
<style>
  :root { --bg:#0e0f12; --panel:#17191e; --line:#2a2d35; --text:#e8e9ec; --dim:#8b8f99;
          --made:#3ecf8e; --miss:#ff5d5d; --accent:#f5b942; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:14px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         display:grid; grid-template-columns:1fr 340px; height:100vh; }
  main { display:flex; flex-direction:column; min-width:0; padding:16px; gap:12px; }
  .stage { position:relative; background:#000; border-radius:10px; overflow:hidden; }
  video { display:block; width:100%; max-height:calc(100vh - 150px); }
  #ov { position:absolute; inset:0; pointer-events:none; }
  .toggle { display:inline-flex; align-items:center; gap:4px; margin-right:10px; color:var(--text); cursor:pointer; }
  .card { position:absolute; top:16px; left:16px; max-width:420px; zoom:.8; background:rgba(14,15,18,.86);
          border:1px solid var(--line); border-left:4px solid var(--accent); border-radius:8px;
          padding:12px 16px; min-width:260px; backdrop-filter:blur(6px);
          opacity:0; transform:translateY(-6px); transition:opacity .2s, transform .2s; pointer-events:none; }
  .card.on { opacity:1; transform:none; }
  .card .who { font-size:18px; font-weight:650; }
  .card .what { color:var(--dim); margin-top:2px; }
  .card .row { display:flex; gap:10px; align-items:center; margin-top:10px; }
  .badge { font-weight:700; font-size:12px; letter-spacing:.06em; padding:3px 8px; border-radius:4px;
           background:var(--line); color:var(--dim); }
  .badge.made { background:var(--made); color:#04130c; }
  .badge.miss { background:var(--miss); color:#1a0505; }
  .card .pct { color:var(--dim); font-variant-numeric:tabular-nums; }
  .diff { display:grid; grid-template-columns:auto 1fr; gap:2px 12px; margin-top:10px; align-items:baseline; }
  .diff .x { grid-row:span 5; font-size:64px; font-weight:800; font-variant-numeric:tabular-nums; line-height:.9; }
  .diff .x span { font-size:20px; font-weight:600; color:var(--dim); }
  .diff .x small { display:block; margin-top:6px; font-size:11px; font-weight:600; color:var(--dim); letter-spacing:.1em; }
  .diff .lbl { font-size:22px; font-weight:700; line-height:1.1; }
  .diff .l { color:var(--dim); font-size:12px; font-variant-numeric:tabular-nums; }
  .diff .l b { color:var(--text); font-weight:600; }
  .meter { height:6px; border-radius:3px; background:var(--line); margin-top:8px; overflow:hidden; }
  .meter i { display:block; height:100%; border-radius:3px; }
  .stats { display:grid; grid-template-columns:repeat(auto-fit, minmax(160px, 1fr)); gap:10px; }
  .stat { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px 14px; }
  .stat .label { color:var(--dim); font-size:12px; text-transform:uppercase; letter-spacing:.06em; }
  .stat .val { font-size:22px; font-weight:650; font-variant-numeric:tabular-nums; }
  .stat .sub { color:var(--dim); font-size:12px; font-variant-numeric:tabular-nums; }
  aside { background:var(--panel); border-left:1px solid var(--line); display:flex; flex-direction:column; min-height:0; }
  aside header { padding:16px; border-bottom:1px solid var(--line); }
  aside header h1 { margin:0; font-size:15px; }
  aside header p { margin:4px 0 0; color:var(--dim); font-size:12px; }
  ol { list-style:none; margin:0; padding:0; overflow-y:auto; flex:1; }
  li { display:grid; grid-template-columns:44px 1fr auto; gap:8px; align-items:center;
       padding:9px 16px; border-bottom:1px solid var(--line); cursor:pointer; }
  li:hover { background:#1e2027; }
  li.active { background:#252830; box-shadow:inset 3px 0 0 var(--accent); }
  li .clock { color:var(--dim); font-variant-numeric:tabular-nums; font-size:12px; }
  li .name { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  li .type { color:var(--dim); font-size:12px; }
  li .dot { width:8px; height:8px; border-radius:50%; background:var(--line); }
  li.done .dot.made { background:var(--made); } li.done .dot.miss { background:var(--miss); }
  .hint { color:var(--dim); font-size:12px; }
  kbd { background:var(--line); border-radius:3px; padding:0 5px; font:inherit; }
</style>
</head>
<body>
<main>
  <div class="stage">
    <video id="v" controls preload="auto"></video>
    <canvas id="ov"></canvas>
    <div class="card" id="card">
      <div class="who" id="cWho"></div>
      <div class="what" id="cWhat"></div>
      <div class="diff" id="cDiff"></div>
      <div class="row"><span class="badge" id="cBadge">IN THE AIR</span><span class="pct" id="cPct"></span></div>
    </div>
  </div>
  <div class="stats" id="stats"></div>
  <div class="hint"><label class="toggle"><input type="checkbox" id="cv" checked> Court vision</label><kbd>C</kbd> toggle · <kbd>N</kbd> next shot · <kbd>P</kbd> previous · <kbd>Space</kbd> play/pause · Difficulty 1–10 (5 = a typical jump shot) goes up with a closer defender, a harder shot type (pull-up, step-back, fadeaway…), a longer, lower-percentage spot (threes) and the shooter's weaker zones. Points vs expected = actual points − expected points.</div>
</main>
<aside>
  <header><h1>Jump shots · __GAME_ID__</h1><p id="count"></p></header>
  <ol id="list"></ol>
</aside>
<script>
const SHOTS = __SHOTS__;
const OVERLAY = __OVERLAY__;   // per shot: sampled frames with court fit, landmarks, shooter, closest defender
// smooth the live distance (median of 3 neighbouring samples): single-frame detection glitches
// otherwise make it jump around
for (const frames of Object.values(OVERLAY)) {
  const raw = frames.map(f => f.ft);
  frames.forEach((f, k) => {
    const w = raw.slice(Math.max(0, k - 1), k + 2).filter(x => x != null).sort((a, b) => a - b);
    if (f.ft != null && w.length && !f.release) f.ft = w[Math.floor(w.length / 2)];  // release = measured value
  });
}
const v = document.getElementById("v");
v.src = __VIDEO_SRC__;
const REVEAL_AFTER = 1.5;          // seconds after video_ts before showing MADE/MISSED
const HOLD_AFTER = 2.5;            // keep the card up a little past the window end
const teams = [...new Set(SHOTS.map(s => s.TEAM_NAME))];
const clock = s => `Q${s.PERIOD} ${s.MINUTES_REMAINING}:${String(s.SECONDS_REMAINING).padStart(2, "0")}`;
const ptsLabel = s => s.SHOT_TYPE.startsWith("3") ? "3PT" : "2PT";
const pct = (m, a) => a ? `${Math.round(100 * m / a)}%` : "–";

document.getElementById("count").textContent = `${SHOTS.length} synced shots · click one to jump to it`;
const list = document.getElementById("list");
SHOTS.forEach((s, i) => {
  const li = document.createElement("li");
  li.innerHTML = `<span class="clock">${clock(s).slice(3)}</span>
    <span><div class="name">${s.PLAYER_NAME}</div><div class="type">${s.ACTION_TYPE} · ${s.SHOT_DISTANCE} ft</div></span>
    <span class="dot ${s.SHOT_MADE_FLAG ? "made" : "miss"}"></span>`;
  if (s.difficulty != null) li.querySelector(".type").textContent += ` · difficulty ${s.difficulty.toFixed(1)}`;
  li.onclick = () => seekTo(i);
  list.appendChild(li);
});
const items = [...list.children];

function seekTo(i) {
  if (i < 0 || i >= SHOTS.length) return;
  v.currentTime = SHOTS[i].window_start;
  v.play();
}

function tally(t, pred) {
  let m = 0, a = 0;
  for (const s of SHOTS) if (s.video_ts + REVEAL_AFTER <= t && pred(s)) { a++; m += s.SHOT_MADE_FLAG; }
  return [m, a];
}

function statBox(label, [m, a]) {
  return `<div class="stat"><div class="label">${label} FG%</div><div class="val">${pct(m, a)}</div><div class="sub">${m}/${a} jumpers</div></div>`;
}
function paeBox(label, t, pred) {
  let pae = 0, n = 0, xsum = 0;
  for (const s of SHOTS) if (s.xfg != null && s.video_ts + REVEAL_AFTER <= t && pred(s)) { pae += s.pts_above_expected; xsum += s.difficulty; n++; }
  const v = n ? `${pae >= 0 ? "+" : ""}${pae.toFixed(1)}` : "–";
  return `<div class="stat"><div class="label">${label} pts vs expected</div><div class="val" style="color:${!n ? "inherit" : pae >= 0 ? "var(--made)" : "var(--miss)"}">${v}</div><div class="sub">${n ? `avg difficulty ${(xsum / n).toFixed(1)} · ${n} shots` : "no measured shots yet"}</div></div>`;
}
const CONTEST_COLOR = {"Very tight": "var(--miss)", "Tight": "#ff9f43", "Open": "var(--accent)", "Wide open": "var(--made)"};
const LEVEL_COLOR = {"Easy": "var(--made)", "Medium": "var(--accent)", "Hard": "#ff9f43", "Very hard": "var(--miss)"};
function shotTypeLabel(action) {
  if (!action || action === "Jump Shot") return "catch-and-shoot";
  return action.replace(/\s*jump shot$/i, "").replace(/pull-?up/i, "pull-up").toLowerCase();
}
const WHY_NOT = {
  no_shooter: n => `${n} couldn't be picked out at the shot spot in the video (hidden behind other players or off camera)`,
  no_court: () => "the court isn't visible in this part of the video (replay or close-up)",
  no_defender: () => "no defenders were found in view",
};
function difficulty(s) {
  const name = s.PLAYER_NAME.split(" ").slice(-1)[0];
  if (s.difficulty == null) {
    const why = WHY_NOT[s.status] ? WHY_NOT[s.status](name) : "this shot hasn't been measured";
    return `<div class="l" style="grid-column:span 2">Difficulty not available: ${why}.</div>`;
  }
  const c = LEVEL_COLOR[s.difficulty_label];
  return `<div class="x" style="color:${c}">${s.difficulty.toFixed(1)}<span>/10</span><small>DIFFICULTY</small></div>
    <div class="lbl" style="color:${c}">${s.difficulty_label}</div>
    <div class="l">${s.contest} · closest defender <b>${s.defender_ft.toFixed(1)} ft</b>${s.defenders_seen < 5 ? ` <span style="opacity:.7">(${s.defenders_seen}/5 defenders in view)</span>` : ""}</div>
    <div class="l">Shot type <b>${shotTypeLabel(s.ACTION_TYPE)}</b></div>
    <div class="l">Average NBA player makes it <b>${Math.round(100 * s.league_xfg)}%</b> · ${name} <b>${Math.round(100 * s.xfg)}%</b></div>
    <div class="meter" style="grid-column:2"><i style="width:${10 * s.difficulty}%;background:${c}"></i></div>`;
}

let lastKey = "";
function render() {
  const t = v.currentTime;
  const cur = SHOTS.findIndex(s => t >= s.window_start && t <= s.window_end + HOLD_AFTER);
  const key = `${cur}|${SHOTS.filter(s => s.video_ts + REVEAL_AFTER <= t).length}`;
  if (key === lastKey) return;
  lastKey = key;

  const short = tm => tm.split(" ").slice(-1)[0];
  document.getElementById("stats").innerHTML =
    statBox("All", tally(t, () => true)) + teams.map(tm => statBox(short(tm), tally(t, s => s.TEAM_NAME === tm))).join("") +
    teams.map(tm => paeBox(short(tm), t, s => s.TEAM_NAME === tm)).join("");

  items.forEach((li, i) => {
    li.classList.toggle("active", i === cur);
    li.classList.toggle("done", SHOTS[i].video_ts + REVEAL_AFTER <= t);
  });

  const card = document.getElementById("card");
  if (cur < 0) { card.classList.remove("on"); return; }
  const s = SHOTS[cur];
  if (items[cur]) items[cur].scrollIntoView({ block: "nearest" });
  const revealed = t >= s.video_ts + REVEAL_AFTER;
  const [m, a] = tally(t, x => x.PLAYER_NAME === s.PLAYER_NAME);
  document.getElementById("cWho").textContent = s.PLAYER_NAME;
  document.getElementById("cWhat").textContent = `${s.ACTION_TYPE} · ${s.SHOT_DISTANCE} ft ${ptsLabel(s)} · ${clock(s)} · ${s.TEAM_NAME}`;
  document.getElementById("cDiff").innerHTML = difficulty(s);
  const b = document.getElementById("cBadge");
  b.textContent = revealed ? (s.SHOT_MADE_FLAG ? "MADE" : "MISSED") : "SHOT UP";
  b.className = "badge" + (revealed ? (s.SHOT_MADE_FLAG ? " made" : " miss") : "");
  document.getElementById("cPct").textContent = `${s.PLAYER_NAME.split(" ").slice(-1)[0]} jumpers: ${pct(m, a)} (${m}/${a})`;
  card.classList.add("on");
}

// ---------- court vision overlay ----------
const ov = document.getElementById("ov"), ctx = ov.getContext("2d"), cvBox = document.getElementById("cv");
const COURT = (() => {   // court lines in feet (x 0..94, y 0..50), as polylines
  const L = [[[0, 0], [94, 0], [94, 50], [0, 50], [0, 0]]];
  const arc = (cx, cy, r, a0, a1) => Array.from({length: 41}, (_, i) => { const a = a0 + (a1 - a0) * i / 40; return [cx + r * Math.cos(a), cy + r * Math.sin(a)]; });
  for (const m of [x => x, x => 94 - x]) {
    const mir = pts => pts.map(([x, y]) => [m(x), y]);
    const a = Math.asin(22 / 23.75);
    L.push(mir([[0, 17], [19, 17], [19, 33], [0, 33]]));                       // lane
    L.push(mir(arc(19, 25, 6, -Math.PI / 2, Math.PI / 2)));                     // free-throw circle
    L.push(mir([[0, 3], [14, 3], ...arc(5.25, 25, 23.75, -a, a), [14, 47], [0, 47]]));  // three-point line
  }
  return L;
})();
const HALF = [[47, 0], [47, 50]];
const LEVEL = ft => ft < 2 ? ["Very tight", "#ff5d5d"] : ft < 4 ? ["Tight", "#ff9f43"] : ft < 6 ? ["Open", "#f5b942"] : ["Wide open", "#3ecf8e"];
const lerp = (a, b, f) => a + (b - a) * f;
const lerpArr = (a, b, f) => a && b ? a.map((x, i) => lerp(x, b[i], f)) : (f < .5 ? a : b) || null;

function overlayAt(t) {
  for (const [id, frames] of Object.entries(OVERLAY)) {
    if (!frames.length || t < frames[0].t - 0.05 || t > frames[frames.length - 1].t + 0.1) continue;
    let k = frames.findIndex(f => f.t > t);
    if (k === -1) return {id, frames, a: frames[frames.length - 1], b: null, f: 0};
    if (k === 0) return {id, frames, a: frames[0], b: null, f: 0};
    const a = frames[k - 1], b = frames[k];
    return {id, frames, a, b, f: (t - a.t) / (b.t - a.t)};
  }
  return null;
}
function project(G, [x, y]) {
  const w = G[6] * x + G[7] * y + G[8];
  return w > 1e-6 ? [(G[0] * x + G[1] * y + G[2]) / w, (G[3] * x + G[4] * y + G[5]) / w] : null;
}
function pill(x, y, text, color) {
  ctx.font = "600 15px -apple-system, sans-serif";
  const w = ctx.measureText(text).width + 16;
  ctx.fillStyle = "rgba(14,15,18,.85)"; ctx.strokeStyle = color; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.roundRect(x - w / 2, y - 13, w, 26, 13); ctx.fill(); ctx.stroke();
  ctx.fillStyle = color; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(text, x, y + 1);
}
function drawOverlay() {
  const W = v.clientWidth, H = v.clientHeight, dpr = window.devicePixelRatio || 1;
  if (ov.width !== Math.round(W * dpr) || ov.height !== Math.round(H * dpr)) { ov.width = W * dpr; ov.height = H * dpr; ov.style.width = W + "px"; ov.style.height = H + "px"; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  if (!cvBox.checked || !v.videoWidth) return;
  const o = overlayAt(v.currentTime);
  if (!o) return;
  const s = Math.min(W / v.videoWidth, H / v.videoHeight), ox = (W - v.videoWidth * s) / 2, oy = (H - v.videoHeight * s) / 2;
  const P = ([x, y]) => [ox + x * s, oy + y * s];
  const {a, b, f} = o, near = !b || f < .5 ? a : b;
  // court fit
  const G = lerpArr(a.G, b && b.G, f) || near.G;
  if (G) {
    const line = (pts, color, width) => {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); let pen = false;
      for (const c of pts) { const p = project(G, c); if (!p) { pen = false; continue; } const [x, y] = P(p); pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true; }
      ctx.stroke();
    };
    ctx.save(); ctx.beginPath(); ctx.rect(ox, oy, v.videoWidth * s, v.videoHeight * s); ctx.clip();
    for (const pl of COURT) line(pl, "rgba(255,59,107,.85)", 2.5);
    line(HALF, "rgba(212,245,60,.95)", 3);
    ctx.restore();
  }
  // landmarks the court model found
  for (const [, x, y] of near.kp || []) {
    const [px, py] = P([x, y]);
    ctx.fillStyle = "#ff3b6b"; ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill();
  }
  // shooter, closest defender and the live distance
  const sh = lerpArr(a.shooter, b && b.shooter, f), df = lerpArr(a.defender, b && b.defender, f);
  if (sh) {
    const [x1, y1] = P([sh[0], sh[1]]), [x2, y2] = P([sh[2], sh[3]]);
    ctx.strokeStyle = "#f5b942"; ctx.lineWidth = 2.5; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    pill((x1 + x2) / 2, y1 - 16, "SHOOTER", "#f5b942");
  }
  const ft = a.ft != null && b && b.ft != null ? lerp(a.ft, b.ft, f) : near.ft;
  if (sh && df && ft != null) {
    const [lvl, col] = LEVEL(ft);
    const [d1, e1] = P([df[0], df[1]]), [d2, e2] = P([df[2], df[3]]);
    ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.strokeRect(d1, e1, d2 - d1, e2 - e1);
    const [sx, sy] = P([(sh[0] + sh[2]) / 2, sh[3]]), [dx, dy] = P([(df[0] + df[2]) / 2, df[3]]);
    ctx.setLineDash([8, 6]); ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(dx, dy); ctx.stroke(); ctx.setLineDash([]);
    // closing or backing off: compare with ~0.3 s earlier
    const i = o.frames.indexOf(near), prev = o.frames.slice(Math.max(0, i - 3), i).find(p => p.ft != null);
    const trend = prev ? (ft < prev.ft - 0.3 ? " ↓ closing" : ft > prev.ft + 0.3 ? " ↑" : "") : "";
    pill((sx + dx) / 2, (sy + dy) / 2, `${ft.toFixed(1)} ft · ${lvl}${trend}`, col);
  }
  if (near.release) {
    const shot = SHOTS.find(x => String(x.GAME_EVENT_ID) === o.id);
    const txt = shot && shot.defender_ft != null ? `RELEASE · contest measured ${shot.defender_ft.toFixed(1)} ft` : "RELEASE";
    pill(ox + 150, oy + v.videoHeight * s - 70, txt, "#e8e9ec");
  }
}
cvBox.onchange = drawOverlay;

v.addEventListener("timeupdate", render);
v.addEventListener("seeked", render);
(function loop() { render(); drawOverlay(); requestAnimationFrame(loop); })();
render();

document.addEventListener("keydown", e => {
  if (e.key === "c" || e.key === "C") { cvBox.checked = !cvBox.checked; drawOverlay(); return; }
  if (e.target.tagName === "INPUT") return;
  const t = v.currentTime;
  if (e.key === "n" || e.key === "N") seekTo(SHOTS.findIndex(s => s.window_start > t + 0.1));
  if (e.key === "p" || e.key === "P") {
    let i = -1; SHOTS.forEach((s, j) => { if (s.window_start < t - 1) i = j; }); seekTo(i);
  }
  if (e.key === " ") { e.preventDefault(); v.paused ? v.play() : v.pause(); }
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
