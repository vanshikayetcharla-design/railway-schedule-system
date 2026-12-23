"use strict";
/* RailSamay front end. Plain JavaScript, no libraries, so the demo also works offline. */

const $ = (sel, root = document) => root.querySelector(sel);
const SVG_NS = "http://www.w3.org/2000/svg";
const TYPE_COLOR = { Superfast: "var(--superfast)", Express: "var(--express)", Passenger: "var(--passenger)" };
let META = null;
const redraw = {};   // panel name -> function that redraws its charts (used on window resize)

/* ---------- tiny helpers ---------- */
function build(el, attrs, kids) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.setAttribute("class", v);
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) if (kid != null && kid !== false) el.append(kid);
  return el;
}
const h = (tag, attrs, ...kids) => build(document.createElement(tag), attrs, kids);
const s = (tag, attrs, ...kids) => build(document.createElementNS(SVG_NS, tag), attrs, kids);

async function api(path, body) {
  let res;
  try {
    res = await fetch(path, body
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
      : undefined);
  } catch (e) {
    throw new Error("Cannot reach the server. Is app.py still running?");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "Something went wrong. Please try again.");
  return data;
}

function fmtMin(m) {
  m = Math.round(m);
  return m < 100 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}
function clock(minutes) {
  const t = ((Math.round(minutes) % 1440) + 1440) % 1440;
  return String(Math.floor(t / 60)).padStart(2, "0") + ":" + String(t % 60).padStart(2, "0");
}
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1e-9))));
  return [1, 2, 5, 10].map(k => k * p).find(v => v >= raw);
}
function status(delay) {
  if (delay <= 5) return { label: "On time", color: "var(--good)" };
  if (delay <= 15) return { label: "Slightly late", color: "var(--warning)" };
  if (delay <= 45) return { label: "Late", color: "var(--serious)" };
  return { label: "Very late", color: "var(--critical)" };
}
const statusChip = d => { const st = status(d); return h("span", { class: "status" }, h("i", { style: `background:${st.color}` }), st.label); };
const typeDot = type => h("span", { class: "dot", style: `background:${TYPE_COLOR[type]}`, title: type });
const options = (select, items) => select.replaceChildren(...items.map(([value, text]) => h("option", { value }, text)));

/* ---------- tooltip shared by all charts ---------- */
const tip = $("#tip");
function showTip(evt, title, lines) {
  tip.replaceChildren(h("b", {}, title), ...lines.map(l => h("span", {}, l, h("br"))));
  tip.hidden = false;
  const pad = 14, r = tip.getBoundingClientRect();
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - pad;
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}
const hideTip = () => { tip.hidden = true; };

/* ---------- horizontal bar list ---------- */
function barList(rows, unit) {
  const max = Math.max(...rows.map(r => r.value), 1e-9);
  const box = h("div", { class: "bars" });
  for (const r of rows) {
    const track = h("div", { class: "track" },
      h("div", { class: "bar", style: `width:${Math.max(0, r.value) / max * 82}%` }),
      h("span", { class: "val" }, r.text));
    track.addEventListener("mousemove", e => showTip(e, r.name, [`${r.text} ${unit}`, r.note || ""].filter(Boolean)));
    track.addEventListener("mouseleave", hideTip);
    box.append(h("div", { class: "name" }, r.name, r.tag ? h("small", {}, ` (${r.tag})`) : null), track);
  }
  return box;
}

/* ====================================================================
   TAB 1: PREDICT
   ==================================================================== */
function fillStations() {
  const train = META.trains.find(t => t.no === $("#p-train").value);
  const keep = $("#p-from").value;
  options($("#p-from"), META.stations.slice(0, -1).map((st, i) =>
    [i, `${st.name} (timetable ${train.sched_dep[i]})`]));
  if (keep) $("#p-from").value = keep;
}

function initPredict() {
  options($("#p-train"), META.trains.map(t => [t.no, `${t.no} ${t.name} (${t.type})`]));
  options($("#p-weather"), META.weather.map(w => [w, w]));
  options($("#p-day"), META.days.map(d => [d, d]));
  $("#p-train").value = "SF101";
  fillStations();
  $("#p-from").value = "2";
  $("#p-weather").value = "Fog";
  $("#p-day").value = META.today;
  $("#p-train").addEventListener("change", fillStations);
  $("#predict-form").addEventListener("submit", e => { e.preventDefault(); runPredict(); });
  runPredict();
}

async function runPredict() {
  const err = $("#p-error"), btn = $("#predict-form button");
  err.hidden = true;
  const delay = $("#p-delay").value.trim();
  if (delay === "" || isNaN(delay) || +delay < 0 || +delay > META.max_delay) {
    err.textContent = `Please type a delay between 0 and ${META.max_delay} minutes.`;
    err.hidden = false;
    return;
  }
  const body = {
    train: $("#p-train").value, from: +$("#p-from").value, delay: +delay,
    weather: $("#p-weather").value, day: $("#p-day").value,
    track_work: $("#p-work").checked, special: $("#p-special").checked,
  };
  btn.disabled = true;
  try {
    renderPredict(await api("/api/predict", body), body);
  } catch (e) {
    err.textContent = e.message; err.hidden = false;
  } finally { btn.disabled = false; }
}

function renderPredict(d, input) {
  const out = $("#predict-out");
  if (d.special) {
    redraw.predict = null;
    out.replaceChildren(h("div", { class: "card special" },
      h("h2", {}, "Special case: no prediction"),
      h("p", { style: "margin-top:6px" }, d.message)));
    return;
  }
  const n = d.next;
  const hero = h("div", { class: "card" },
    h("p", { class: "eyebrow" }, `${d.train.no} ${d.train.name} · next station: ${n.station}${n.halts ? "" : " (does not stop)"}`),
    h("div", { class: "hero" },
      h("div", { class: "big" }, n.delay <= 0 ? "On time" : fmtMin(n.delay), n.delay > 0 ? h("small", {}, "late") : null),
      statusChip(n.delay)),
    h("div", { class: "facts" },
      h("span", {}, "Likely range ", h("b", {}, `${n.low} to ${n.high} min`)),
      h("span", {}, "Expected ", h("b", {}, n.expected)),
      h("span", {}, "Timetable ", h("b", {}, n.scheduled)),
      h("span", {}, "Now ", h("b", {}, `${d.clock}${d.peak_hour ? " (busy hour)" : ""}`))),
    h("div", { class: "message" },
      h("p", { class: "eyebrow" }, "Message for passengers"),
      h("p", {}, d.message + " " + d.final_message)));

  const total = d.reasons.reduce((a, r) => a + r.minutes, 0);
  const sign = v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1).replace(/\.0$/, "") + " min";
  const why = h("div", { class: "card" },
    h("h2", {}, "Why this number?"),
    h("p", { class: "hint" }, "Each line shows how much one reason adds to (or takes off) the delay at the next station."),
    h("ul", { class: "reasons" },
      d.reasons.map(r => h("li", {}, h("span", {}, r.label), h("span", { class: "num" }, sign(r.minutes)))),
      h("li", {}, h("span", {}, `Expected delay at ${n.station}`), h("span", { class: "num" }, `${total.toFixed(0)} min`))));

  const pts = [{ code: META.stations[input.from].code, station: d.from, delay: input.delay, low: input.delay, high: input.delay, scheduled: "", expected: d.clock, now: true }, ...d.stops];
  const chartBox = h("div", { class: "chart" });
  const journey = h("div", { class: "card" },
    h("h2", {}, "Rest of the journey"),
    h("p", { class: "hint" }, "Expected minutes late at each station ahead. The shaded band is the likely range (about 8 in 10 trips land inside it). It gets wider further ahead because small errors add up. Assumes the weather stays the same."),
    chartBox,
    h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["Station", "Timetable", "Expected", "Late by", "Likely range"].map((t, i) => h("th", { class: i > 2 ? "num" : null }, t)))),
      h("tbody", {}, d.stops.map(st => h("tr", {},
        h("td", {}, st.station + (st.halts ? "" : " (no stop)")),
        h("td", {}, st.scheduled), h("td", {}, st.expected),
        h("td", { class: "num" }, fmtMin(st.delay)),
        h("td", { class: "num" }, `${st.low} to ${st.high} min`)))))));

  out.replaceChildren(hero, why, journey);
  redraw.predict = () => drawForecast(chartBox, pts);
  redraw.predict();
}

function drawForecast(box, pts) {
  const W = Math.max(box.clientWidth, 280), H = 250, m = { l: 40, r: 62, t: 14, b: 30 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b, n = pts.length;
  const maxV = Math.max(10, ...pts.map(p => p.high));
  const step = niceStep(maxV / 4), top = Math.ceil(maxV / step) * step;
  const x = i => m.l + (n === 1 ? iw / 2 : iw * i / (n - 1));
  const y = v => m.t + ih * (1 - v / top);
  const svg = s("svg", { width: W, height: H, role: "img", "aria-label": "Line chart of expected delay at each station ahead. The table below has the same numbers." });

  for (let v = 0; v <= top + 1e-9; v += step) {
    svg.append(s("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }),
      s("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, String(v)));
  }
  const every = iw / Math.max(n - 1, 1) < 44 ? 2 : 1;
  pts.forEach((p, i) => { if (i % every === 0 || i === n - 1) svg.append(s("text", { x: x(i), y: H - 8, "text-anchor": "middle" }, p.code)); });

  const band = pts.map((p, i) => `${x(i)},${y(p.high)}`).concat(pts.map((p, i) => `${x(i)},${y(p.low)}`).reverse()).join(" ");
  svg.append(
    s("polygon", { points: band, fill: "var(--accent)", opacity: 0.12 }),
    s("polyline", { points: pts.map((p, i) => `${x(i)},${y(p.delay)}`).join(" "), fill: "none", stroke: "var(--accent)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  const cross = s("line", { y1: m.t, y2: m.t + ih, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" });
  svg.append(cross);
  const dots = pts.map((p, i) => s("circle", { cx: x(i), cy: y(p.delay), r: 4, fill: "var(--accent)", stroke: "var(--surface)", "stroke-width": 2 }));
  svg.append(...dots);
  const last = pts[n - 1];
  svg.append(s("text", { class: "strong", x: x(n - 1) + 9, y: y(last.delay) + 4 }, fmtMin(last.delay)));

  const hit = s("rect", { x: m.l - 10, y: m.t, width: iw + 20, height: ih, fill: "transparent" });
  hit.addEventListener("mousemove", e => {
    const mx = e.clientX - svg.getBoundingClientRect().left;
    const i = Math.max(0, Math.min(n - 1, Math.round((mx - m.l) / iw * (n - 1))));
    const p = pts[i];
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    dots.forEach((dot, j) => dot.setAttribute("r", j === i ? 6 : 4));
    showTip(e, p.station, p.now
      ? [`Now: ${fmtMin(p.delay)} late`]
      : [`Expected ${fmtMin(p.delay)} late`, `Likely ${p.low} to ${p.high} min`, `Arrives about ${p.expected} (timetable ${p.scheduled})`]);
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); dots.forEach(dot => dot.setAttribute("r", 4)); hideTip(); });
  svg.append(hit);
  box.replaceChildren(svg);
}

/* ====================================================================
   TAB 2: SCHEDULE
   ==================================================================== */
// The same 10 situations as data/sample_schedules.csv, in the same order.
const PRESETS = [
  { name: "Late passenger train", shift: "morning", weather: "Clear", day: "Wednesday", work: "none", delays: { PS301: 35 } },
  { name: "Late express", shift: "morning", weather: "Clear", day: "Wednesday", work: "none", delays: { EX201: 30 } },
  { name: "Late superfast", shift: "morning", weather: "Clear", day: "Thursday", work: "none", delays: { SF101: 45 } },
  { name: "Foggy Monday morning", shift: "morning", weather: "Fog", day: "Monday", work: "none", delays: { PS301: 20, EX201: 15 } },
  { name: "Track work and a late MEMU", shift: "morning", weather: "Rain", day: "Friday", work: "2", delays: { PS302: 40 } },
  { name: "Storm day", shift: "morning", weather: "Storm", day: "Saturday", work: "none", delays: { EX202: 25 } },
  { name: "Rainy Sunday evening", shift: "evening", weather: "Heavy Rain", day: "Sunday", work: "none", delays: { PS303: 30, EX203: 90 } },
  { name: "Hot afternoon and a late passenger train", shift: "evening", weather: "Heat", day: "Tuesday", work: "none", delays: { PS303: 40 } },
  { name: "Evening track work", shift: "evening", weather: "Clear", day: "Friday", work: "6", delays: { PS303: 25, EX204: 20 } },
  { name: "Normal day", shift: "morning", weather: "Clear", day: "Wednesday", work: "none", delays: {} },
];

function fillDelayInputs(values = {}) {
  const shift = $("#s-shift").value;
  $("#s-delays").replaceChildren(...META.trains.filter(t => t.shift === shift).map(t =>
    h("label", {},
      h("span", { class: "tname" }, typeDot(t.type), `${t.no} ${t.name} · ${t.sched_dep[0]}`),
      h("input", { type: "number", min: 0, max: META.max_delay, step: 1, value: values[t.no] || 0, "data-train": t.no, inputmode: "numeric" }))));
}

function applyPreset(p, button) {
  $("#s-shift").value = p.shift; $("#s-weather").value = p.weather; $("#s-day").value = p.day; $("#s-work").value = p.work;
  fillDelayInputs(p.delays);
  for (const b of $("#s-presets").children) b.setAttribute("aria-pressed", b === button ? "true" : "false");
  runSchedule();
}

function initSchedule() {
  options($("#s-shift"), Object.entries(META.shifts));
  options($("#s-weather"), META.weather.map(w => [w, w]));
  options($("#s-day"), META.days.map(d => [d, d]));
  options($("#s-work"), [["none", "No track work"], ...META.stations.slice(0, -1).map((st, i) => [i, `${st.name} → ${META.stations[i + 1].name}`])]);
  $("#s-presets").replaceChildren(...PRESETS.map((p, i) => {
    const b = h("button", { type: "button", "aria-pressed": "false" }, `${i + 1}. ${p.name}`);
    b.addEventListener("click", () => applyPreset(p, b));
    return b;
  }));
  $("#s-shift").addEventListener("change", () => { fillDelayInputs(); runSchedule(); });
  $("#schedule-form").addEventListener("input", () => { for (const b of $("#s-presets").children) b.setAttribute("aria-pressed", "false"); });
  $("#schedule-form").addEventListener("submit", e => { e.preventDefault(); runSchedule(); });
  applyPreset(PRESETS[0], $("#s-presets").children[0]);
}

async function runSchedule() {
  const err = $("#s-error"), btn = $("#schedule-form button.primary");
  err.hidden = true;
  const delays = {};
  for (const inp of $("#s-delays").querySelectorAll("input")) {
    const v = inp.value.trim() === "" ? 0 : +inp.value;
    if (isNaN(v) || v < 0 || v > META.max_delay) {
      err.textContent = `Delay for ${inp.dataset.train} must be between 0 and ${META.max_delay} minutes.`;
      err.hidden = false;
      return;
    }
    delays[inp.dataset.train] = v;
  }
  btn.disabled = true;
  try {
    renderSchedule(await api("/api/schedule", {
      shift: $("#s-shift").value, weather: $("#s-weather").value, day: $("#s-day").value,
      track_work_seg: $("#s-work").value, delays,
    }));
  } catch (e) {
    err.textContent = e.message; err.hidden = false;
  } finally { btn.disabled = false; }
}

function tile(label, value, unit, was, better) {
  return h("div", { class: "tile" },
    h("div", { class: "label" }, label),
    h("div", { class: /^[\d+−-]/.test(value) ? "value" : "value words" }, value, unit ? h("small", {}, " " + unit) : null),
    h("div", { class: "was" }, was, better ? h("span", { class: better.good ? "delta-good" : "delta-bad" }, " " + better.text) : null));
}

function renderSchedule(d) {
  const a = d.fcfs.summary, b = d.plan.summary, out = $("#schedule-out");
  const last = d.stations[d.stations.length - 1].name;
  const diff = (before, after, lowerIsBetter = true) => {
    if (before === after) return null;
    const good = lowerIsBetter ? after < before : after > before;
    return { good, text: good ? "better" : "worse" };
  };
  const headline = d.improved
    ? `The priority plan cuts the total delay at ${last} from ${fmtMin(a.total_delay)} to ${fmtMin(b.total_delay)}.`
    : `No changes needed: first come, first served is already the best order here (total delay ${fmtMin(a.total_delay)}).`;

  const tiles = h("div", { class: "tiles" },
    tile("Total delay, all trains", fmtMin(b.total_delay), "", `First come, first served: ${fmtMin(a.total_delay)}.`, diff(a.total_delay, b.total_delay)),
    tile("Trains on time (5 min or less)", `${b.on_time} of ${b.trains}`, "", `First come, first served: ${a.on_time} of ${a.trains}.`, diff(a.on_time, b.on_time, false)),
    tile("Worst single delay", fmtMin(b.worst_delay), "", `First come, first served: ${fmtMin(a.worst_delay)}.`, diff(a.worst_delay, b.worst_delay)),
    tile("Importance-weighted delay", String(b.weighted_delay), "points", `First come, first served: ${a.weighted_delay}.`, diff(a.weighted_delay, b.weighted_delay)));

  const advice = h("div", { class: "card" },
    h("h2", {}, d.improved ? "Suggested changes for the controller" : "Suggested changes"),
    d.suggestions.length
      ? h("ol", { class: "suggest" }, d.suggestions.map(sg => h("li", {}, sg.text)))
      : h("p", { class: "hint" }, "Nothing to change. Trains are not getting in each other's way."),
    h("p", { class: "note" }, `Rules used: trains cannot overtake between stations, and need a ${d.headway_min}-minute gap. One minute of delay counts 3 points for a Superfast, 2 for an Express and 1 for a Passenger train. No train is held more than about 25 minutes at one station. These are suggestions; a human controller decides.`));

  const tmin = Math.min(...d.fcfs.trains.concat(d.plan.trains).map(t => Math.min(t.dep[0], t.sched_dep[0])));
  const tmax = Math.max(...d.fcfs.trains.concat(d.plan.trains).map(t => Math.max(t.arr[t.arr.length - 1], t.sched_arr[t.arr.length - 1])));
  const dom = [Math.floor((tmin - 10) / 60) * 60, Math.ceil((tmax + 10) / 60) * 60];
  const boxA = h("div", { class: "chart" }), boxB = h("div", { class: "chart" });
  const graphs = h("div", { class: "card" },
    h("h2", {}, "Train paths: where and when each train runs"),
    h("p", { class: "hint" }, "Time runs left to right, stations top to bottom. A steep line is a fast train; a flat step is a train waiting at a station. Lines can only cross at stations. Hover a line for details."),
    h("div", { class: "legend" },
      Object.keys(TYPE_COLOR).map(ty => h("span", {}, h("i", { class: "key", style: `border-color:${TYPE_COLOR[ty]}` }), ty)),
      h("span", {}, h("i", { class: "key dash" }), "Timetable")),
    h("div", { class: "chart-title" }, h("h3", {}, "First come, first served"), h("span", { class: "sub" }, `Total delay ${fmtMin(a.total_delay)}`)),
    boxA,
    h("div", { class: "chart-title" }, h("h3", {}, d.improved ? "Priority plan" : "Priority plan (same as above)"), h("span", { class: "sub" }, `Total delay ${fmtMin(b.total_delay)}`)),
    boxB);

  const table = h("div", { class: "card" },
    h("h2", {}, `Delay at ${last}, train by train`),
    h("p", { class: "hint" }, "The plan is honest about who pays: slower trains usually wait a little longer so that faster trains are not stuck behind them."),
    h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["Train", "Type", "Late at start", "First come, first served", "Priority plan", "Change"].map((t, i) => h("th", { class: i > 1 ? "num" : null }, t)))),
      h("tbody", {}, d.effects.map(e => h("tr", {},
        h("td", {}, `${e.no} ${e.name}`),
        h("td", {}, h("span", { style: "display:inline-flex;align-items:center;gap:6px" }, typeDot(e.type), e.type)),
        h("td", { class: "num" }, fmtMin(e.origin_delay)),
        h("td", { class: "num" }, fmtMin(e.fcfs_delay)),
        h("td", { class: "num" }, fmtMin(e.plan_delay)),
        h("td", { class: "num" }, e.change === 0 ? "same"
          : h("span", { class: e.change < 0 ? "delta-good" : "delta-bad" }, `${fmtMin(Math.abs(e.change))} ${e.change < 0 ? "sooner" : "later"}`))))))));

  out.replaceChildren(h("div", { class: "card" }, h("h2", {}, headline),
    h("p", { class: "hint" }, "Delays are measured at the last station. The delay model predicts how each train runs in this weather; the scheduler then decides who goes first when trains get in each other's way.")),
    tiles, advice, graphs, table);
  boxA.classList.add("wide"); boxB.classList.add("wide");
  redraw.schedule = () => { drawGraph(boxA, d.fcfs.trains, dom, d.stations); drawGraph(boxB, d.plan.trains, dom, d.stations); };
  redraw.schedule();
}

function drawGraph(box, trains, dom, stations) {
  // On a narrow phone the chart keeps a readable width and scrolls sideways inside its card.
  const W = Math.max(box.clientWidth, 640), H = 398, m = { l: 108, r: 24, t: 52, b: 26 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b, kmMax = stations[stations.length - 1].km;
  const x = t => m.l + iw * (t - dom[0]) / (dom[1] - dom[0]);
  const y = km => m.t + ih * km / kmMax;
  const svg = s("svg", { width: W, height: H, role: "img", "aria-label": "Time and distance chart of train paths. The table below lists each train's delay." });

  const hours = (dom[1] - dom[0]) / 60, stepH = [1, 2, 3, 4, 6].find(k => iw / (hours / k) >= 52) || 6;
  for (let t = dom[0]; t <= dom[1]; t += stepH * 60) {
    svg.append(s("line", { x1: x(t), x2: x(t), y1: m.t, y2: m.t + ih, stroke: "var(--grid)", "stroke-width": 1 }),
      s("text", { x: x(t), y: H - 8, "text-anchor": "middle" }, clock(t)));
  }
  stations.forEach(st => {
    svg.append(s("line", { x1: m.l, x2: W - m.r, y1: y(st.km), y2: y(st.km), stroke: "var(--grid)", "stroke-width": 1 }),
      s("text", { x: m.l - 8, y: y(st.km) + 4, "text-anchor": "end", style: "font-size:11.5px" }, st.name));
  });

  const pathOf = (arr, dep) => stations.flatMap((st, i) => [[x(arr[i]), y(st.km)], [x(dep[i]), y(st.km)]]);
  const toD = pts => "M" + pts.map(p => p[0].toFixed(1) + " " + p[1].toFixed(1)).join("L");
  for (const t of trains) {
    svg.append(s("path", { d: toD(pathOf(t.sched_arr, t.sched_dep)), fill: "none", stroke: "var(--text-2)", "stroke-width": 1, "stroke-dasharray": "4 4", opacity: 0.55 }));
  }
  const lines = trains.map(t => {
    const pts = pathOf(t.arr, t.dep);
    const el = s("path", { d: toD(pts), fill: "none", stroke: TYPE_COLOR[t.type], "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
    svg.append(el);
    return { t, pts, el };
  });

  // train numbers above the starting point; moved up a row when two would overlap
  const lastX = [-1e9, -1e9, -1e9];
  [...lines].sort((p, q) => p.pts[0][0] - q.pts[0][0]).forEach(L => {
    const lx = Math.min(Math.max(L.pts[0][0], m.l + 18), W - m.r - 18);
    let row = lastX.findIndex(v => lx - v >= 46);
    if (row < 0) row = lastX.indexOf(Math.min(...lastX));
    lastX[row] = lx;
    L.label = s("text", { class: "strong", x: lx, y: m.t - 8 - row * 14, "text-anchor": "middle", style: "font-size:11.5px" }, L.t.no);
    svg.append(L.label);
  });

  const distToPath = (pts, px, py) => {
    let best = Infinity;
    for (let i = 0; i < pts.length - 1; i++) {
      const [x1, y1] = pts[i], [x2, y2] = pts[i + 1], dx = x2 - x1, dy = y2 - y1;
      const len2 = dx * dx + dy * dy;
      const u = len2 ? Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / len2)) : 0;
      best = Math.min(best, Math.hypot(px - x1 - u * dx, py - y1 - u * dy));
    }
    return best;
  };
  const focus = which => lines.forEach(L => {
    const dim = which && L !== which;
    L.el.setAttribute("opacity", dim ? 0.2 : 1);
    L.el.setAttribute("stroke-width", L === which ? 3 : 2);
    L.label.setAttribute("opacity", dim ? 0.35 : 1);
  });
  svg.addEventListener("mousemove", e => {
    const r = svg.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    let near = null, bestD = 14;
    for (const L of lines) { const dist = distToPath(L.pts, px, py); if (dist < bestD) { bestD = dist; near = L; } }
    focus(near);
    if (!near) return hideTip();
    const t = near.t;
    let i = 0;
    stations.forEach((st, j) => { if (Math.abs(y(st.km) - py) < Math.abs(y(stations[i].km) - py)) i = j; });
    const late = Math.max(0, Math.round(t.arr[i] - t.sched_arr[i]));
    const wait = Math.round(t.dep[i] - t.arr[i]);
    showTip(e, `${t.no} ${t.name}`, [
      t.type,
      i === 0 ? `Leaves ${stations[0].name} at ${clock(t.dep[0])}` : `${stations[i].name}: arrives ${clock(t.arr[i])}, ${late ? fmtMin(late) + " late" : "on time"}`,
      i > 0 && i < stations.length - 1 && wait >= 1 ? `Waits ${fmtMin(wait)} here` : "",
      `Reaches ${stations[stations.length - 1].name} ${t.final_delay ? fmtMin(t.final_delay) + " late" : "on time"}`,
    ].filter(Boolean));
  });
  svg.addEventListener("mouseleave", () => { focus(null); hideTip(); });
  box.replaceChildren(svg);
}

/* ====================================================================
   TAB 3: MODEL AND DATA
   ==================================================================== */
async function initModel() {
  const out = $("#model-out");
  let d;
  try { d = await api("/api/model"); }
  catch (e) { out.replaceChildren(h("p", { class: "error" }, e.message)); return; }
  const best = d.results.find(r => r.name === d.best_model), base = d.results[0];
  const num = v => v.toLocaleString("en-IN");

  const tiles = h("div", { class: "tiles" },
    tile("Model chosen", d.best_model, "", "Best of 3 models on validation days."),
    tile("Average error, unseen days", best.test.mae.toFixed(2), "min", `Guessing "delay stays the same": ${base.test.mae.toFixed(2)} min.`),
    tile("Predictions within 5 min", best.test.within_5_min_pct.toFixed(0) + "%", "", `Likely range held the real delay ${d.range_coverage_pct.toFixed(0)}% of the time.`),
    tile("Journey sections used", num(d.rows_used), "", `${d.days} days of sample data; ${d.rows_special} special cases left out.`));

  const compareCard = h("div", { class: "card" },
    h("h2", {}, "Which model is best?"),
    h("p", { class: "hint" }, "Average error in minutes on test days the models never saw. Shorter is better."),
    barList(d.results.map(r => ({ name: r.name, value: r.test.mae, text: r.test.mae.toFixed(2), tag: r.name === d.best_model ? "chosen" : "", note: `Within 5 min: ${r.test.within_5_min_pct}% · R² ${r.test.r2}` })), "min average error"));

  const importCard = h("div", { class: "card" },
    h("h2", {}, "What does the model look at most?"),
    h("p", { class: "hint" }, "How many minutes the average error grows when one input is scrambled. Longer means the model relies on it more."),
    barList(d.importance.map(r => ({ name: r.label, value: r.mae_increase, text: "+" + r.mae_increase.toFixed(2) })), "min more error when scrambled"));

  const weatherCard = h("div", { class: "card" },
    h("h2", {}, "Weather in the sample data"),
    h("p", { class: "hint" }, "Average minutes of delay added on one section (between two stations), by weather."),
    barList(d.added_by_weather.map(r => ({ name: r.weather, value: r.avg_added_min, text: (r.avg_added_min > 0 ? "+" : r.avg_added_min < 0 ? "−" : "") + Math.abs(r.avg_added_min).toFixed(1), note: `${num(r.rows)} rows` })), "min per section"));

  const specialCard = h("div", { class: "card" },
    h("h2", {}, "Special cases stay outside the model"),
    h("p", { class: "hint" }, `Accidents and breakdowns cannot be predicted from weather or time of day. ${d.rows_special} such rows are flagged in the data and never used for training. In the Predict tab, ticking the incident box gives a clear "no prediction" message instead of a guess.`),
    barList(Object.entries(d.special_reasons).map(([k, v]) => ({ name: k, value: v, text: String(v) })), "flagged rows"),
    h("p", { class: "note" }, `On average these events added about ${fmtMin(d.special_avg_extra_min)} on the section where they happened.`));

  const cols = ["date", "day_of_week", "train_no", "train_type", "from_station", "to_station", "hour", "weather", "track_work", "slack_min", "delay_prev_min", "delay_next_min", "special_case"];
  const dataCard = h("div", { class: "card" },
    h("h2", {}, "The data"),
    h("p", { class: "hint" }, `${num(d.rows_total)} rows in data/train_delays.csv: one row per train, per day, per section. The model learns to predict delay_next_min from the other columns. Split by whole days: ${num(d.split_rows.train)} rows to train, ${num(d.split_rows.val)} to choose the model, ${num(d.split_rows.test)} to test.`),
    h("details", {}, h("summary", {}, "Show sample rows"),
      h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {}, cols.map(c => h("th", {}, c)))),
        h("tbody", {}, d.sample_rows.concat(d.special_rows.slice(0, 2)).map(r => h("tr", {}, cols.map(c => h("td", {}, String(r[c]))))))))));

  const limits = h("div", { class: "card" },
    h("h2", {}, "Honest limitations"),
    h("ul", { class: "plain" }, [
      "The delay history is sample data we generated, not real railway records. The scores above show the method works, not how it would score on real trains.",
      "One route, one direction, 12 invented trains. Real control rooms handle crossings, platforms and both directions.",
      "The forecast assumes the weather stays the same for the rest of the journey.",
      "\"First come, first served\" is a simple comparison point. Real controllers already use priority rules, so real savings would be smaller.",
      "Accidents and breakdowns are outside the model by design.",
    ].map(t => h("li", {}, t))));

  out.replaceChildren(tiles, h("div", { class: "half" }, compareCard, importCard), h("div", { class: "half" }, weatherCard, specialCard), dataCard, limits);
}

/* ====================================================================
   TABS AND START-UP
   ==================================================================== */
const started = { predict: true };
function selectTab(name) {
  for (const tab of document.querySelectorAll('[role="tab"]')) {
    const on = tab.id === "tab-" + name;
    tab.setAttribute("aria-selected", on ? "true" : "false");
    tab.tabIndex = on ? 0 : -1;
    $("#" + tab.getAttribute("aria-controls")).hidden = !on;
  }
  history.replaceState(null, "", "#" + name);
  if (!started[name]) { started[name] = true; (name === "schedule" ? initSchedule : initModel)(); }
  else if (redraw[name]) redraw[name]();
}

async function start() {
  try { META = await api("/api/meta"); }
  catch (e) { $("#predict-out").replaceChildren(h("p", { class: "error" }, e.message)); return; }
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => selectTab(tab.id.slice(4)));
    tab.addEventListener("keydown", e => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus(); selectTab(next.id.slice(4));
    });
  });
  initPredict();
  const wanted = location.hash.slice(1);          // lets you open a tab directly, e.g. /#schedule
  if (wanted === "schedule" || wanted === "model") selectTab(wanted);
  let timer;
  addEventListener("resize", () => {
    clearTimeout(timer);
    timer = setTimeout(() => { for (const [name, fn] of Object.entries(redraw)) if (fn && !$("#panel-" + name).hidden) fn(); }, 120);
  });
}
start();
