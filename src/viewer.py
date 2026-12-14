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
                  "contest_factor", "type_factor", "pts_above_expected"]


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
    out = gdir / "viewer.html"
    video_src = os.path.relpath(video, gdir)
    html = (PAGE.replace("__GAME_ID__", game_id)
                .replace("__VIDEO_SRC__", json.dumps(video_src))
                .replace("__SHOTS__", json.dumps(shots)))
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
  .card { position:absolute; top:16px; left:16px; max-width:420px; background:rgba(14,15,18,.86);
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
  .diff .x { grid-row:span 3; font-size:34px; font-weight:700; font-variant-numeric:tabular-nums; line-height:1; }
  .diff .x small { display:block; font-size:11px; font-weight:500; color:var(--dim); letter-spacing:.06em; }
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
    <div class="card" id="card">
      <div class="who" id="cWho"></div>
      <div class="what" id="cWhat"></div>
      <div class="diff" id="cDiff"></div>
      <div class="row"><span class="badge" id="cBadge">IN THE AIR</span><span class="pct" id="cPct"></span></div>
    </div>
  </div>
  <div class="stats" id="stats"></div>
  <div class="hint"><kbd>N</kbd> next shot · <kbd>P</kbd> previous · <kbd>Space</kbd> play/pause · Make chance = the shooter's season FG% from that spot, adjusted for how closely they were guarded and the shot type (pull-up, step-back, catch-and-shoot…). Higher = easier shot. Points vs expected = actual points − expected points, for shots with a make chance.</div>
</main>
<aside>
  <header><h1>Jump shots · __GAME_ID__</h1><p id="count"></p></header>
  <ol id="list"></ol>
</aside>
<script>
const SHOTS = __SHOTS__;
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
  if (s.xfg != null) li.querySelector(".type").textContent += ` · make ${Math.round(100 * s.xfg)}%`;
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
  for (const s of SHOTS) if (s.xfg != null && s.video_ts + REVEAL_AFTER <= t && pred(s)) { pae += s.pts_above_expected; xsum += s.xfg; n++; }
  const v = n ? `${pae >= 0 ? "+" : ""}${pae.toFixed(1)}` : "–";
  return `<div class="stat"><div class="label">${label} pts vs expected</div><div class="val" style="color:${!n ? "inherit" : pae >= 0 ? "var(--made)" : "var(--miss)"}">${v}</div><div class="sub">${n ? `avg make chance ${Math.round(100 * xsum / n)}% · ${n} shots` : "no measured shots yet"}</div></div>`;
}
const CONTEST_COLOR = {"Very tight": "var(--miss)", "Tight": "#ff9f43", "Open": "var(--accent)", "Wide open": "var(--made)"};
function signedPct(f) {
  const d = Math.round(100 * (f - 1));
  return d === 0 ? "±0%" : `${d > 0 ? "+" : "−"}${Math.abs(d)}%`;
}
function shotTypeLabel(action) {
  if (!action || action === "Jump Shot") return "catch-and-shoot";
  return action.replace(/\s*jump shot$/i, "").replace(/pull-?up/i, "pull-up").toLowerCase();
}
function difficulty(s) {
  if (s.xfg == null) return `<div class="l" style="grid-column:span 2">Difficulty not measured${s.status && s.status !== "ok" ? ` (${s.status.replace("_", " ")})` : ""}</div>`;
  const x = Math.round(100 * s.xfg), usual = Math.round(100 * s.zone_fg);
  const name = s.PLAYER_NAME.split(" ").slice(-1)[0];
  const diff = x - usual;
  const tag = diff >= 1 ? ["Easier", "var(--made)"] : diff <= -1 ? ["Harder", "var(--miss)"] : ["About the same as", "var(--dim)"];
  const steps = [`${s.contest.toLowerCase()} <b>${signedPct(s.contest_factor)}</b>`];
  if (s.type_factor != null) steps.push(`${shotTypeLabel(s.ACTION_TYPE)} <b>${signedPct(s.type_factor)}</b>`);
  return `<div class="x">${x}%<small>make chance</small></div>
    <div class="l"><b style="color:${tag[1]}">${tag[0]}${tag[0].startsWith("About") ? "" : " than"} ${name}'s usual shot from here</b></div>
    <div class="l">${name}'s usual from here <b>${usual}%</b> <span style="opacity:.7">(${s.zone_makes}/${s.zone_attempts} this season)</span> → ${steps.join(" → ")}</div>
    <div class="l">Contest <b style="color:${CONTEST_COLOR[s.contest]}">${s.contest}</b> · closest D <b>${s.defender_ft.toFixed(1)} ft</b>${s.defenders_seen < 5 ? ` <span style="opacity:.7">(${s.defenders_seen}/5 defenders in view: may be closer)</span>` : ""}</div>
    <div class="meter" style="grid-column:2"><i style="width:${x}%;background:${CONTEST_COLOR[s.contest]}"></i></div>`;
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

v.addEventListener("timeupdate", render);
v.addEventListener("seeked", render);
(function loop() { render(); requestAnimationFrame(loop); })();
render();

document.addEventListener("keydown", e => {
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
