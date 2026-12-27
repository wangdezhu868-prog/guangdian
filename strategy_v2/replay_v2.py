"""Interactive dual-perspective HTML replay for Strategy V2 matches.

Visualizes true board state, persistent 32-piece belief map (confidence opacity +
LiDAR-disturbed rings), 1.35 m camera FOV, 6 VOI hotspots, online 6-archetype
opponent posterior bars, and active 4-face skill switches.
"""
import argparse
import json
from pathlib import Path

from strategy_v2.match_runner import MatchRunner
from strategy_v2.opponent_model import ARCHETYPES
from strategy_v2.skills import SKILL_NAMES


HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Strategy V2 对抗与信念回放</title>
<style>
body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 16px; }
.wrap { display: flex; gap: 18px; flex-wrap: wrap; align-items: flex-start; }
canvas { background: #1e293b; border: 2px solid #475569; border-radius: 8px; }
.panel { width: 340px; background: #1e293b; padding: 14px; border-radius: 8px; border: 1px solid #334155; }
.controls { display: flex; gap: 8px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }
button, select { background: #334155; color: #f8fafc; border: 1px solid #475569; padding: 6px 10px; border-radius: 6px; cursor: pointer; }
button:hover { background: #475569; }
.bar-row { display: flex; align-items: center; gap: 6px; margin: 4px 0; font-size: 12px; }
.bar-label { width: 118px; color: #cbd5e1; }
.bar-bg { flex: 1; height: 10px; background: #0f172a; border-radius: 4px; overflow: hidden; }
.bar-fill { height: 100%; background: #38bdf8; }
.kpi { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 8px 0; font-size: 13px; }
.card { background: #0f172a; padding: 8px; border-radius: 6px; }
h3 { margin: 10px 0 6px; font-size: 14px; color: #94a3b8; }
</style>
</head>
<body>
<h2>Strategy V2 对抗与深度视觉信念回放 — <span id="title"></span></h2>
<div class="controls">
  <button id="playBtn">播放 / 暂停</button>
  <input id="slider" type="range" min="0" max="1" value="0" style="width: 320px;"/>
  <span id="clock">0.00 s</span>
  <select id="viewMode">
    <option value="god">全景裁判视角</option>
    <option value="red">红车信念视角（含 VOI / 扰动）</option>
    <option value="white">白车信念视角</option>
  </select>
  <select id="speedSel">
    <option value="1">1x</option>
    <option value="2" selected>2x</option>
    <option value="4">4x</option>
  </select>
</div>
<div class="wrap">
  <canvas id="board" width="900" height="600"></canvas>
  <div class="panel">
    <div class="kpi">
      <div class="card">红方得分：<b id="scR" style="color:#f87171">0</b></div>
      <div class="card">白方得分：<b id="scW" style="color:#f8fafc">0</b></div>
      <div class="card">红方技能：<b id="skR">-</b></div>
      <div class="card">白方技能：<b id="skW">-</b></div>
    </div>
    <h3>在线对手风格后验（红车视角）</h3>
    <div id="archBars"></div>
    <h3>视觉信息增益 VOI 热点（红车）</h3>
    <div id="voiBars"></div>
    <p style="font-size:12px;color:#94a3b8;margin-top:10px;">
      红车信念视图说明：半透明棋子=离开视野后的持久记忆；黄圈=二维雷达扫掠标记为受扰动待复核；虚线圆=1.35 m 四面相机有效半径。
    </p>
  </div>
</div>
<script>
const DATA = __DATA_JSON__;
const ARCHS = __ARCHS_JSON__;
const SKILLS = __SKILLS_JSON__;
const VOIS = ["敌门 VOI","己门 VOI","中场 VOI","北翼 VOI","南翼 VOI","雷达扰动"];

document.getElementById("title").textContent = `${DATA.red_name} (红) vs ${DATA.white_name} (白) | 种子 ${DATA.seed} | 终场 ${DATA.final_score[0]}:${DATA.final_score[1]}`;
const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const slider = document.getElementById("slider");
slider.max = Math.max(0, DATA.frames.length - 1);
const S = 0.3; // 3000 mm -> 900 px

function renderBars(containerId, labels, vals, maxVal, color) {
  const el = document.getElementById(containerId);
  el.innerHTML = labels.map((lb, i) => {
    const pct = Math.min(100, Math.max(0, (vals[i] / maxVal) * 100));
    return `<div class="bar-row"><span class="bar-label">${lb}</span><div class="bar-bg"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color}"></div></div><span style="width:36px;text-align:right">${vals[i].toFixed(2)}</span></div>`;
  }).join("");
}

function drawFrame(idx) {
  const f = DATA.frames[idx];
  const mode = document.getElementById("viewMode").value;
  ctx.clearRect(0, 0, 900, 600);
  // Field & goals
  ctx.fillStyle = "#162032"; ctx.fillRect(0, 0, 900, 600);
  ctx.fillStyle = "rgba(239,68,68,0.18)"; ctx.fillRect(0, 700*S, 400*S, 600*S);
  ctx.strokeStyle = "#ef4444"; ctx.strokeRect(0, 700*S, 400*S, 600*S);
  ctx.fillStyle = "rgba(248,250,252,0.16)"; ctx.fillRect(2600*S, 700*S, 400*S, 600*S);
  ctx.strokeStyle = "#e2e8f0"; ctx.strokeRect(2600*S, 700*S, 400*S, 600*S);
  ctx.strokeStyle = "#334155"; ctx.beginPath(); ctx.moveTo(450,0); ctx.lineTo(450,600); ctx.stroke();

  // Pieces
  if (mode === "god" || !f.bt) {
    for (let i = 0; i < 32; i++) {
      const px = f.q[4 + 3*i] * 1000 * S, py = f.q[5 + 3*i] * 1000 * S;
      ctx.beginPath(); ctx.arc(px, py, 33.5*S, 0, Math.PI*2);
      ctx.fillStyle = "#111827"; ctx.fill();
      ctx.strokeStyle = DATA.colors[i] === 1 ? "#f87171" : "#f8fafc"; ctx.lineWidth = 2; ctx.stroke();
      ctx.fillStyle = DATA.colors[i] === 1 ? "#fca5a5" : "#f8fafc";
      ctx.font = "bold 9px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(DATA.values[i], px, py);
    }
  } else {
    const sIdx = mode === "red" ? 0 : 1;
    const cx = f.q[2*sIdx]*1000*S, cy = f.q[2*sIdx+1]*1000*S;
    ctx.save(); ctx.setLineDash([6,4]); ctx.strokeStyle = "rgba(56,189,248,0.45)";
    ctx.beginPath(); ctx.arc(cx, cy, 1350*S, 0, Math.PI*2); ctx.stroke(); ctx.restore();
    const tr = f.bt[sIdx];
    for (let j = 0; j < tr.length; j++) {
      const t = tr[j];
      ctx.save(); ctx.globalAlpha = Math.max(0.25, t[4]);
      ctx.beginPath(); ctx.arc(t[0]*S, t[1]*S, 33.5*S, 0, Math.PI*2);
      ctx.fillStyle = "#0f172a"; ctx.fill();
      ctx.strokeStyle = t[2] === 0 ? "#f87171" : (t[2] === 1 ? "#f8fafc" : "#a855f7");
      ctx.lineWidth = 2; ctx.stroke();
      if (t[5] > 0.5) { ctx.beginPath(); ctx.arc(t[0]*S, t[1]*S, 48*S, 0, Math.PI*2); ctx.strokeStyle="#facc15"; ctx.stroke(); }
      ctx.fillStyle = "#e2e8f0"; ctx.font = "9px sans-serif"; ctx.textAlign="center"; ctx.textBaseline="middle";
      ctx.fillText(t[3] > 0 ? t[3] : "?", t[0]*S, t[1]*S);
      ctx.restore();
    }
  }

  // Cars (300x300 mm)
  for (let c = 0; c < 2; c++) {
    const cx = f.q[2*c]*1000*S, cy = f.q[2*c+1]*1000*S;
    ctx.fillStyle = c === 0 ? "rgba(239,68,68,0.35)" : "rgba(248,250,252,0.30)";
    ctx.strokeStyle = c === 0 ? "#ef4444" : "#f8fafc"; ctx.lineWidth = 2.5;
    ctx.fillRect(cx - 150*S, cy - 150*S, 300*S, 300*S);
    ctx.strokeRect(cx - 150*S, cy - 150*S, 300*S, 300*S);
  }

  document.getElementById("clock").textContent = f.t.toFixed(2) + " s";
  document.getElementById("scR").textContent = f.ls[0];
  document.getElementById("scW").textContent = f.ls[1];
  document.getElementById("skR").textContent = (f.sk && f.sk[0] >= 0) ? SKILLS[f.sk[0]] : "legacy/idle";
  document.getElementById("skW").textContent = (f.sk && f.sk[1] >= 0) ? SKILLS[f.sk[1]] : "legacy/idle";
  if (f.op) renderBars("archBars", ARCHS, f.op[0], 1.0, "#38bdf8");
  if (f.vs) renderBars("voiBars", VOIS, f.vs[0], 3.0, "#f59e0b");
}

let playing = false, cur = 0, lastTs = 0;
document.getElementById("playBtn").onclick = () => { playing = !playing; };
slider.oninput = () => { cur = Number(slider.value); drawFrame(cur); };
document.getElementById("viewMode").onchange = () => drawFrame(cur);
function tick(ts) {
  if (playing) {
    const spd = Number(document.getElementById("speedSel").value);
    if (ts - lastTs >= 300 / spd) {
      cur = (cur + 1) % DATA.frames.length;
      slider.value = cur;
      drawFrame(cur);
      lastTs = ts;
    }
  }
  requestAnimationFrame(tick);
}
drawFrame(0);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def generate_replay(red_spec: str, white_spec: str, seed: int, out_html: Path, lidar_opponent: bool = True):
    runner = MatchRunner(nworld=1, lidar_opponent=lidar_opponent)
    res = runner.play_matches([seed], [(red_spec, white_spec)], play_golden_on_tie=False, record_trace=True)
    frames = []
    for item in res["trace"]:
        bt_pack = None
        if item["belief_tracks"] is not None:
            bt_pack = []
            for side in range(2):
                side_list = []
                tr = item["belief_tracks"][side]
                for j in range(32):
                    if tr[j, 4] >= 0.0 and tr[j, 5] >= 0.12:
                        side_list.append([
                            round(float(tr[j, 0]), 1), round(float(tr[j, 1]), 1),
                            int(tr[j, 2]), int(round(float(tr[j, 3]))),
                            round(float(tr[j, 5]), 2), int(tr[j, 6] > 0.5),
                        ])
                bt_pack.append(side_list)
        frames.append({
            "t": item["t"],
            "q": [round(float(v), 4) for v in item["q"]],
            "ls": [int(item["live_score"][0]), int(item["live_score"][1])],
            "sk": [int(item["exec_skill"][0]), int(item["exec_skill"][1])] if item["exec_skill"] is not None else None,
            "op": [[round(float(x), 3) for x in item["opp_post"][s]] for s in range(2)] if item["opp_post"] is not None else None,
            "vs": [[round(float(x), 2) for x in item["belief_summary"][s, 10:16]] for s in range(2)] if item["belief_summary"] is not None else None,
            "bt": bt_pack,
        })
    payload = {
        "red_name": Path(red_spec).name if ":" in red_spec else red_spec,
        "white_name": Path(white_spec).name if ":" in white_spec else white_spec,
        "seed": seed,
        "final_score": [int(res["score"][0, 0]), int(res["score"][0, 1])],
        "colors": [int(x) for x in res["disc_colors"][0]],
        "values": [int(x) for x in res["disc_values"][0]],
        "frames": frames,
    }
    html = (
        HTML_TEMPLATE
        .replace("__DATA_JSON__", json.dumps(payload, separators=(",", ":")))
        .replace("__ARCHS_JSON__", json.dumps(list(ARCHETYPES)))
        .replace("__SKILLS_JSON__", json.dumps(list(SKILL_NAMES)))
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf8")
    return out_html


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--red", required=True)
    p.add_argument("--white", default="legacy_switch_gate_race")
    p.add_argument("--seed", type=int, default=7000001)
    p.add_argument("--out", type=Path, default=Path("strategy_v2/results/replay_v2.html"))
    p.add_argument("--no-lidar", action="store_true")
    a = p.parse_args()
    out = generate_replay(a.red, a.white, a.seed, a.out, lidar_opponent=not a.no_lidar)
    print(f"Replay saved to {out}", flush=True)


if __name__ == "__main__":
    main()
