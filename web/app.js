const NAMES = { own: "Anuman, on its own", "with-operator": "Anuman", operator: "Grid operator", "last-week": "Same as last week" };
const zone = { timeZone: "Europe/London" };
const clock = new Intl.DateTimeFormat("en-GB", { ...zone, hour: "2-digit", minute: "2-digit" });
const dayName = new Intl.DateTimeFormat("en-GB", { ...zone, weekday: "short", day: "numeric", month: "short" });
const gw = (mw) => `${(mw / 1000).toFixed(1)}\u00a0GW`;
const mw = (value) => `${Math.round(value).toLocaleString("en-GB")} MW`;
const $ = (id) => document.getElementById(id);

const make = (tag, attributes = {}, ...children) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
};

/** A line chart with a shared time axis, an optional band, and a readout under the pointer. */
function chart(holder, { series, band, now, format, ticks, label, zero }) {
  const draw = () => {
    const { clientWidth: width, clientHeight: height } = holder;
    const box = { left: 52, right: width - 4, top: 10, bottom: height - 30 };
    const points = series.flatMap((s) => s.points);
    const values = [...points, ...(band ?? []).flatMap((p) => [{ y: p.low }, { y: p.high }])].map((p) => p.y);
    const times = points.map((p) => p.x);
    const [first, last] = [Math.min(...times), Math.max(...times)];
    const step = [100, 200, 500, 1000, 2000, 5000, 10000].find((s) => (Math.max(...values) - (zero ? 0 : Math.min(...values))) / s <= 6);
    const floor = zero ? 0 : Math.floor(Math.min(...values) / step) * step;
    const roof = Math.ceil(Math.max(...values) / step) * step;
    const x = (t) => box.left + ((t - first) / (last - first)) * (box.right - box.left);
    const y = (v) => box.bottom - ((v - floor) / (roof - floor)) * (box.bottom - box.top);
    const path = (list, get = (p) => p.y) => list.map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(1)} ${y(get(p)).toFixed(1)}`).join("");

    const svg = make("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
    for (let v = floor; v <= roof; v += step) {
      svg.append(make("line", { class: "grid", x1: box.left, x2: box.right, y1: y(v), y2: y(v) }), make("text", { class: "axis", x: 0, y: y(v) + 5 }, format(v)));
    }
    for (const { at, text } of ticks(first, last, width)) svg.append(make("text", { class: "axis", x: x(at), y: height - 6, "text-anchor": at === first ? "start" : "middle" }, text));
    if (band) svg.append(make("path", { d: `${path(band, (p) => p.high)}${path([...band].reverse(), (p) => p.low).replace("M", "L")}Z`, fill: "var(--ours)", opacity: 0.16 }));
    if (now) svg.append(make("line", { class: "now", x1: x(now), x2: x(now), y1: box.top, y2: box.bottom }));
    for (const s of series) svg.append(make("path", { class: "series", d: path(s.points), stroke: s.color, "stroke-dasharray": s.dash ?? "" }));

    const cursor = make("line", { class: "cursor", y1: box.top, y2: box.bottom, visibility: "hidden" });
    svg.append(cursor);
    const tip = Object.assign(document.createElement("div"), { className: "tip", hidden: true });
    const all = [...new Set(times)].sort((a, b) => a - b);
    const lookup = series.map((s) => ({ ...s, at: new Map(s.points.map((p) => [p.x, p.y])) }));
    svg.onpointermove = (event) => {
      const place = first + ((event.offsetX - box.left) / (box.right - box.left)) * (last - first);
      const near = all.reduce((a, b) => (Math.abs(b - place) < Math.abs(a - place) ? b : a));
      const rows = lookup.filter((s) => s.at.has(near)).map((s) => `<div><i style="background:${s.color}"></i>${s.name} <b>${format(s.at.get(near), true)}</b></div>`);
      cursor.setAttribute("x1", x(near));
      cursor.setAttribute("x2", x(near));
      cursor.setAttribute("visibility", "visible");
      tip.innerHTML = `${dayName.format(near)}${ticks.daily ? "" : `, ${clock.format(near)}`}${rows.join("")}`;
      tip.hidden = false;
      tip.style.left = `${Math.min(x(near) + 14, width - tip.offsetWidth)}px`;
    };
    svg.onpointerleave = () => { tip.hidden = true; cursor.setAttribute("visibility", "hidden"); };
    holder.replaceChildren(svg, tip);
  };
  draw();
  new ResizeObserver(draw).observe(holder);
}

const sixHours = (first, last, width) => {
  const every = (width < 600 ? 24 : 12) * 3600e3;
  const out = [];
  for (let at = Math.ceil(first / every) * every; at <= last; at += every) out.push({ at, text: new Date(at).getUTCHours() ? "Noon" : dayName.format(at) });
  return out.filter(({ at }) => at - first > 4 * 3600e3 && last - at > 4 * 3600e3);
};
const months = Object.assign((first, last) => {
  const out = [];
  const day = new Date(first);
  for (day.setUTCDate(1); +day <= last; day.setUTCMonth(day.getUTCMonth() + 1)) if (+day >= first) out.push({ at: +day, text: day.toLocaleString("en-GB", { month: "short", timeZone: "UTC" }) });
  return out;
}, { daily: true });

function bars(scores, chosen) {
  const longest = Math.max(...scores.map(({ mae }) => mae));
  return `<ul class="bars">${scores.map(({ id, mae }) => `<li class="${id === chosen ? "ours" : id === "operator" ? "theirs" : ""}"><span>${id === chosen ? "Anuman" : NAMES[id]}</span><u style="width:${(mae / longest) * 100}%"></u><strong>${mw(mae)}</strong></li>`).join("")}</ul>`;
}

const versus = ({ mw: gap, low, high }, days) => {
  if (low === null) return `${days} ${days === 1 ? "day" : "days"} judged so far`;
  if (high < 0) return `${mw(-gap)} better than the operator, ${days} days`;
  if (low > 0) return `${mw(gap)} worse than the operator, ${days} days`;
  return `Level with the operator, ${days} days`;
};

function show(state) {
  const { forecast, actual, live, backtest, registry, checks } = state;
  const points = forecast.points.map((p) => ({ ...p, x: Date.parse(p.time) }));
  const peak = points.reduce((a, b) => (b.forecast > a.forecast ? b : a));
  $("headline").innerHTML = `Britain will need <b>${gw(peak.forecast)}</b> at ${clock.format(peak.x)} on ${new Date(peak.x).toLocaleDateString("en-GB", { ...zone, weekday: "long" })}`;

  const series = [
    { name: "Measured", color: "var(--ink)", points: actual.map((p) => ({ x: Date.parse(p.time), y: p.demand })) },
    { name: "Grid operator", color: "var(--theirs)", dash: "5 5", points: points.filter((p) => p.operator !== null).map((p) => ({ x: p.x, y: p.operator })) },
    { name: "Anuman", color: "var(--ours)", points: points.map((p) => ({ x: p.x, y: p.forecast })) },
  ];
  $("legend").innerHTML = series.map((s) => `<li><i style="background:${s.color}"></i>${s.name}</li>`).join("") + '<li><i style="background:var(--ours);opacity:.3;height:12px"></i>80% range</li>';
  chart($("demand"), { series, band: points, now: Date.parse(actual.at(-1).time), ticks: sixHours, label: "Measured demand and tomorrow's forecasts", format: (v, exact) => (exact ? gw(v) : `${v / 1000} GW`) });

  const chosen = backtest.chosen;
  const order = [chosen, "operator", "last-week"].map((id) => ({ id, ...backtest.scores[id] }));
  const liveScores = live.ours ? [{ id: chosen, ...live.ours }, { id: "operator", ...live.operator }] : null;
  $("score").innerHTML = `
    <div><h2>Average miss, backtest</h2>${bars(order, chosen)}<p>${versus(backtest.against_operator[chosen], backtest.scores[chosen].days)}</p></div>
    <div><h2>Average miss, live</h2>${liveScores ? `${bars(liveScores, chosen)}<p>${versus(live.difference, live.ours.days)}</p>` : "<p>The first forecast is waiting for its answer.</p>"}</div>`;

  const line = (id) => backtest.daily.map((d) => ({ x: Date.parse(d.day), y: d[id] }));
  const week = (list) => list.slice(6).map((p, i) => ({ x: p.x, y: list.slice(i, i + 7).reduce((n, q) => n + q.y, 0) / 7 }));
  chart($("errors"), {
    series: [{ name: "Grid operator", color: "var(--theirs)", points: week(line("operator")) }, { name: "Anuman", color: "var(--ours)", points: week(line(chosen)) }],
    ticks: months, zero: true, label: "Seven-day average error of Anuman and the operator", format: (v, exact) => (exact ? mw(v) : `${v / 1000} GW`),
  });

  const champion = registry.versions.find((v) => v.version === registry.champion);
  const moved = Object.entries(checks.shift).filter(([, value]) => value > 0.25).map(([name]) => name.replace("_", " "));
  const steps = [
    ["Data", `Up to ${clock.format(Date.parse(checks.newest.demand))}`],
    ["Checks", checks.warnings[0] ?? "All passed", checks.warnings.length],
    ["Drift", moved.length ? `${moved.join(", ")} moved` : "None", moved.length],
    ["Model", `${forecast.model}, trained to ${champion.to}`],
    ["Forecast", `Made ${dayName.format(Date.parse(forecast.made_at))} at ${clock.format(Date.parse(forecast.made_at))}`],
  ];
  $("pipeline").innerHTML = steps.map(([name, text, warn]) => `<li class="${warn ? "warn" : ""}"><b>${name}</b><span>${text}</span></li>`).join("");

  $("models").innerHTML = `<tr><th>Version</th><th>Trained to</th><th>Why</th><th>Challenger</th><th>Champion</th><th>Result</th></tr>${[...registry.versions].reverse().map((v) =>
    `<tr><td>${v.version}</td><td>${v.to}</td><td>${v.why.join(", ")}</td><td>${mw(v.challenger_mae)}</td><td>${mw(v.champion_mae)}</td><td class="${v.promoted ? "won" : "lost"}">${v.promoted ? (v.version === registry.champion ? "In use" : "Promoted") : "Rejected"}</td></tr>`).join("")}`;
}

fetch("state.json", { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(show)
  .catch(() => { $("headline").textContent = "The forecast couldn't be loaded. Try again in a minute."; });
