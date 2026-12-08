"use strict";
const $ = (id) => document.getElementById(id);

const STEER_PRESETS = {
  "Pirate": [
    "Arr matey, hoist the sails and split the treasure, ye scurvy dogs!\nAye captain, the sea be rough and the rum be gone, arr!\nShiver me timbers, there be gold on yonder island!",
    "Hello, here is a clear and neutral explanation of the topic.\nThe report summarises the main findings in plain language.\nPlease find the requested information below.",
  ],
  "Old-fashioned verse": [
    "O gentle moon, thou art a silver lamp above the sleeping vale.\nHark, the lark doth sing where morning breaks upon the hill.\nSweet is the hour when twilight folds her wings.",
    "The meeting is at three and the agenda is attached.\nRestart the router and check the cable.\nThe total comes to forty dollars including tax.",
  ],
  "Over-excited": [
    "WOW, this is absolutely incredible, I can't believe how amazing it is!!\nBest day ever!! Everything about this is fantastic!\nYes yes yes! This is so exciting I could burst!",
    "It was fine. Nothing much happened.\nThe result was about average.\nThere is not a lot to say about it.",
  ],
  "Cautious lawyer": [
    "Subject to the foregoing, the party shall not be held liable except as expressly provided herein.\nNothing in this clause shall be construed as a waiver of any right.\nThe aforementioned obligations remain in force unless terminated in writing.",
    "Yeah sure, no problem, go for it!\nLol that's fine, whatever works.\nCool, see you later then.",
  ],
};

const state = {
  ready: false, busy: "", layers: 0, cuts: new Map(), sweep: null,
  tokens: [], lastCuts: "[]", lastSteer: 0, steer: { toward: "", away: "", strength: 0 },
};
let ws;

/* ---------- colour: one damage hue, mixed toward the surface ---------- */
const heat = (bits) => Math.min(1, Math.log2(1 + bits) / Math.log2(17));
const tint = (t, max = 100) => `color-mix(in oklab, var(--damage) ${(t * max).toFixed(0)}%, transparent)`;
const fmt = (v) => (v >= 10 ? v.toFixed(1) : v.toFixed(2));
const show = (s) => JSON.stringify(s).slice(1, -1);

/* ---------- socket ---------- */
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onmessage = (e) => on(JSON.parse(e.data));
  ws.onclose = () => { setStatus("Disconnected, retrying…", "error"); setTimeout(connect, 1500); };
}
const send = (msg) => ws && ws.readyState === 1 && ws.send(JSON.stringify(msg));

function on(m) {
  switch (m.t) {
    case "hello":
      state.ready = m.ready; state.busy = m.busy || "";
      fillModels(m.models, m.model);
      state.public = !!m.public;
      $("model").closest("label").hidden = state.public;
      $("maxTokens").max = m.max_tokens; if (+$("maxTokens").value > m.max_tokens) $("maxTokens").value = m.max_tokens;
      if (m.ready) { applyState(m); $("device").textContent = m.device; if (m.sweep) applySweep(m.sweep); }
      setStatus(m.ready ? (state.busy ? "Working…" : "Ready") : m.status, m.ready && !state.busy ? "" : "live");
      refreshButtons();
      break;
    case "state": applyState(m); break;
    case "queue":
      setStatus(m.ahead ? `In the queue: ${m.ahead} ahead of you` : "Starting…", "live");
      break;
    case "status": setStatus(m.msg, "live"); break;
    case "start": beginRun(); break;
    case "tok": addToken(m); break;
    case "end": state.busy = ""; setStatus("Ready"); refreshButtons(); break;
    case "idle": state.busy = ""; if (state.ready && !state.failed) setStatus("Ready"); state.failed = false; refreshButtons(); break;
    case "sweep_progress":
      state.busy = "sweep"; refreshButtons();
      setStatus(`Sweep ${Math.round((100 * m.done) / m.total)}% · ${m.msg}`, "live");
      break;
    case "sweep": applySweep(m); break;
    case "error": state.failed = true; setStatus(m.msg, "error"); break;
  }
}

function setStatus(text, cls = "") { const el = $("status"); el.textContent = text; el.className = `chip status ${cls}`; }

function fillModels(models, current) {
  const sel = $("model");
  if (sel.options.length !== models.length) sel.innerHTML = models.map((m) => `<option>${m}</option>`).join("");
  if (current) sel.value = current;
}

/* ---------- layer rail ---------- */
function buildRail(n) {
  state.layers = n; state.sweep = null;
  const box = $("layers"); box.innerHTML = "";
  for (let i = 0; i < n; i++) {
    const row = document.createElement("div");
    row.className = "layer"; row.dataset.i = i;
    row.innerHTML = `<button class="idx" data-act="both" data-tip="Remove or restore the whole layer">${String(i).padStart(2, "0")}</button>
      <button class="tog" data-act="attn" aria-label="Layer ${i} attention">A</button>
      <button class="tog" data-act="mlp" aria-label="Layer ${i} MLP">M</button>
      <div class="cells"><span class="cell"></span><span class="cell"></span><span class="cell"></span></div>
      <span class="tag none">–</span><span class="lens"></span><span class="work"><i></i></span>`;
    box.appendChild(row);
  }
  $("sweepNote").textContent = "No sweep yet";
  buildPresets();
}

$("layers").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-act]"); if (!btn) return;
  const layer = +btn.closest(".layer").dataset.i;
  let [a, m] = state.cuts.get(layer) || [0, 0];
  if (btn.dataset.act === "attn") a = a ? 0 : 1;
  else if (btn.dataset.act === "mlp") m = m ? 0 : 1;
  else { const off = !(a && m); a = m = off ? 1 : 0; }
  send({ op: "cut", layer, attn: !!a, mlp: !!m });
});

function applyState(m) {
  if (m.layers !== state.layers || $("layers").children.length !== m.layers) buildRail(m.layers);
  state.cuts = new Map(m.cuts.map(([l, a, b]) => [l, [a, b]]));
  for (const row of $("layers").children) {
    const [a, b] = state.cuts.get(+row.dataset.i) || [0, 0];
    row.classList.toggle("cut", !!(a || b));
    const [ta, tm] = row.querySelectorAll(".tog");
    ta.classList.toggle("off", !!a); ta.textContent = a ? "✕" : "A";
    tm.classList.toggle("off", !!b); tm.textContent = b ? "✕" : "M";
    ta.dataset.tip = a ? "Attention removed. Click to restore" : "Attention on. Click to remove";
    tm.dataset.tip = b ? "MLP removed. Click to restore" : "MLP on. Click to remove";
  }
  $("cutSummary").textContent = describeCuts(m.cuts) + (m.steer.strength ? ` · steer ${m.steer.strength > 0 ? "+" : ""}${m.steer.strength}` : "");
  state.steer = m.steer;
  if (document.activeElement !== $("steerStrength")) { $("steerStrength").value = m.steer.strength; showSteer(m.steer.strength); }
}

function describeCuts(cuts) {
  if (!cuts.length) return "nothing removed";
  const label = ([l, a, m]) => `L${l}${a && m ? "" : a ? " attn" : " MLP"}`;
  return cuts.length > 6 ? `${cuts.length} layers lesioned` : "removed: " + cuts.map(label).join(", ");
}

function applySweep(m) {
  state.sweep = m;
  const rows = $("layers").children;
  ["attn", "mlp", "both"].forEach((mode, col) => m.kl[mode].forEach((bits, i) => {
    const cell = rows[i] && rows[i].querySelectorAll(".cell")[col]; if (!cell) return;
    cell.style.background = tint(heat(bits));
    cell.dataset.tip = `Layer ${i}, ${mode === "both" ? "whole layer" : mode === "attn" ? "attention" : "MLP"} removed\n${fmt(bits)} bits of divergence\n${Math.round(100 * m.agree[mode][i])}% next-token agreement with intact`;
  }));
  m.kl.both.forEach((bits, i) => {
    const tag = rows[i] && rows[i].querySelector(".tag"); if (!tag) return;
    const [level, name] = bits >= 4 ? ["critical", "critical"] : bits >= 0.6 ? ["matters", "matters"] : ["low", "low impact"];
    const a = m.kl.attn[i], p = m.kl.mlp[i];
    const part = level === "low" ? "" : a >= 2 * p ? " · attention" : p >= 2 * a ? " · MLP" : "";
    tag.className = "tag " + level; tag.textContent = name + part;
    tag.dataset.tip = `Removing layer ${i} costs ${fmt(bits)} bits on this prompt` +
      (part ? `\nMost of that comes from its ${part.slice(3)} (${fmt(Math.max(a, p))} bits alone)` : "") +
      `\nMeasured, not a built-in name: rerun the sweep for another prompt`;
  });
  $("sweepNote").textContent = `Swept on “${m.prompt.length > 26 ? m.prompt.slice(0, 26) + "…" : m.prompt}”`;
  buildPresets();
}

/* ---------- run ---------- */
function beginRun() {
  state.busy = "run"; state.tokens = [];
  state.lastCuts = null; state.lastSteer = null;
  $("control").textContent = ""; $("patient").textContent = ""; $("bars").textContent = "";
  $("statKl").textContent = "–"; $("statAgree").textContent = "–"; $("statTok").textContent = "0";
  setStatus("Generating…", "live"); refreshButtons();
}

function marker(text, heal) {
  const el = document.createElement("span");
  el.className = "mark" + (heal ? " heal" : ""); el.textContent = text; return el;
}

function addToken(m) {
  const patient = $("patient"), control = $("control");
  const cutsKey = JSON.stringify(m.cuts);
  let eventHere = false;
  if (state.lastCuts !== null && (cutsKey !== state.lastCuts || m.steer !== state.lastSteer) && m.p) {
    const before = new Map(JSON.parse(state.lastCuts).map(([l, a, b]) => [l, a + 2 * b]));
    const after = new Map(m.cuts.map(([l, a, b]) => [l, a + 2 * b]));
    const gone = [...after.keys()].filter((l) => after.get(l) !== before.get(l));
    const back = [...before.keys()].filter((l) => !after.has(l));
    if (gone.length) patient.appendChild(marker(`✂ ${gone.length > 3 ? gone.length + " layers" : gone.map((l) => "L" + l).join(" ")} removed`));
    if (back.length) patient.appendChild(marker(`↺ ${back.length > 3 ? back.length + " layers" : back.map((l) => "L" + l).join(" ")} restored`, true));
    if (m.steer !== state.lastSteer) patient.appendChild(marker(m.steer ? `steer ${m.steer > 0 ? "+" : ""}${m.steer}` : "steer off", !m.steer));
    eventHere = true;
  }
  state.lastCuts = cutsKey; state.lastSteer = m.steer;

  if (m.c) { control.append(m.c.s); control.scrollTop = control.scrollHeight; }
  if (m.p) {
    const span = document.createElement("span");
    span.className = "t"; span.textContent = m.p.s;
    span.style.background = tint(heat(m.p.kl), 55);
    span.dataset.tip = tokenTip(m.p);
    patient.appendChild(span); patient.scrollTop = patient.scrollHeight;

    state.tokens.push({ kl: m.p.kl, s: m.p.s, alt: m.p.alt, event: eventHere });
    drawBars();
    $("statKl").textContent = fmt(m.mean_kl);
    $("statAgree").textContent = Math.round(m.agree * 100) + "%";
    $("statTok").textContent = state.tokens.length;

    const rows = $("layers").children;
    m.lens.forEach((l, i) => {
      const row = rows[i]; if (!row) return;
      const lens = row.querySelector(".lens");
      lens.textContent = show(l.s); lens.style.opacity = 0.35 + 0.65 * l.p;
      lens.dataset.tip = `If the model stopped after layer ${i} it would say “${show(l.s)}” (${Math.round(l.p * 100)}% sure)`;
      row.querySelector(".work > i").style.width = Math.min(100, (m.upd[i] / 1.5) * 100) + "%";
    });
  }
}

const tokenTip = (p) => `“${show(p.s)}”\n${fmt(p.kl)} bits from the intact model` +
  (p.alt === p.s ? "\nAlso the intact model's first choice" : `\nIntact model would have said “${show(p.alt)}”`);

function drawBars() {
  const top = Math.max(2, ...state.tokens.map((t) => t.kl));
  const scale = Math.ceil(top);
  $("axisMax").textContent = scale;
  const box = $("bars");
  while (box.children.length < state.tokens.length) {
    const b = document.createElement("div"); b.className = "bar"; b.appendChild(document.createElement("i")); box.appendChild(b);
  }
  state.tokens.forEach((t, i) => {
    const b = box.children[i];
    b.firstChild.style.height = (100 * t.kl) / scale + "%";
    b.classList.toggle("event", t.event && i > 0);
    b.dataset.tip = `Token ${i + 1}: ${tokenTip(t)}`;
  });
}

/* ---------- experiments ---------- */
function buildPresets() {
  const n = state.layers, third = Math.floor(n / 3);
  const range = (a, b) => Array.from({ length: b - a }, (_, k) => a + k);
  const whole = (ls) => ls.map((l) => [l, 1, 1]);
  const list = [
    ["Intact (reset)", []],
    ["Remove layer 0", whole([0])],
    ["Remove middle third", whole(range(third, 2 * third))],
    ["Remove final third", whole(range(n - third, n))],
    ["Every other layer", whole(range(0, n).filter((l) => l % 2))],
    ["No attention in top half", range(Math.floor(n / 2), n).map((l) => [l, 1, 0])],
  ];
  if (state.sweep) {
    const order = state.sweep.kl.both.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
    list.push(["5 least important layers", whole(order.slice(0, 5))], ["Most important layer", whole(order.slice(-1))]);
  }
  const box = $("presets"); box.innerHTML = "";
  for (const [name, cuts] of list) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "btn"; b.textContent = name;
    b.onclick = () => send({ op: "cuts", cuts });
    box.appendChild(b);
  }
}

/* ---------- steering ---------- */
const showSteer = (v) => { $("steerValue").textContent = +v ? (v > 0 ? "+" : "") + (+v).toFixed(2) : "off"; };
function sendSteer() {
  send({ op: "steer", toward: $("steerToward").value, away: $("steerAway").value, strength: +$("steerStrength").value });
}
function initSteer() {
  const sel = $("steerPreset");
  sel.innerHTML = Object.keys(STEER_PRESETS).map((k) => `<option>${k}</option>`).join("") + "<option>Custom</option>";
  const load = () => { const p = STEER_PRESETS[sel.value]; if (p) { $("steerToward").value = p[0]; $("steerAway").value = p[1]; } };
  load();
  sel.onchange = () => { load(); if (+$("steerStrength").value) sendSteer(); };
  $("steerStrength").oninput = (e) => showSteer(e.target.value);
  $("steerStrength").onchange = sendSteer;
  for (const id of ["steerToward", "steerAway"]) $(id).onchange = () => { sel.value = "Custom"; if (+$("steerStrength").value) sendSteer(); };
}

/* ---------- controls ---------- */
function refreshButtons() {
  const run = $("runBtn"), running = state.busy === "run";
  run.textContent = running ? "Stop" : "Run";
  run.classList.toggle("stop", running);
  run.disabled = !state.ready || (state.busy && !running);
  $("sweepBtn").disabled = !state.ready || !!state.busy;
  $("model").disabled = !!state.busy && state.ready;
}

$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  if (state.busy === "run") return send({ op: "stop" });
  const prompt = $("prompt").value.trim(); if (!prompt) return;
  state.busy = "run"; refreshButtons(); setStatus("Starting…", "live");
  send({ op: "run", prompt, max_tokens: +$("maxTokens").value, temperature: +$("temp").value });
});
$("sweepBtn").onclick = () => {
  const prompt = $("prompt").value.trim(); if (!prompt) return;
  state.busy = "sweep"; refreshButtons(); setStatus("Sweep starting…", "live");
  send({ op: "sweep", prompt });
};
$("model").onchange = (e) => { state.ready = false; refreshButtons(); setStatus(`Loading ${e.target.value}…`, "live"); send({ op: "load", model: e.target.value }); };
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && state.busy === "run") send({ op: "stop" }); });

/* ---------- tooltip ---------- */
const tip = $("tip");
document.addEventListener("mousemove", (e) => {
  const el = e.target.closest && e.target.closest("[data-tip]");
  if (!el) { tip.hidden = true; return; }
  tip.textContent = el.dataset.tip; tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = Math.min(e.clientX + 14, innerWidth - r.width - 8) + "px";
  tip.style.top = (e.clientY + 18 + r.height > innerHeight ? e.clientY - r.height - 10 : e.clientY + 18) + "px";
});

$("control").innerHTML = $("patient").innerHTML = '<span class="placeholder">Press Run. Both models answer the same prompt; toggle layers on the left at any time, even mid-sentence.</span>';
initSteer();
connect();
