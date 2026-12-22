import { formatUpdated } from "../api.js";
import { kitColours, lineColour, teamInfo, textOn } from "../teams.js";

const SVG = "http://www.w3.org/2000/svg";
const NEW_TEAM = 1450;   // keep in step with pipeline/elo.py
const RECENT = 5;        // matches in the "Last 5" column
const TICK = 100;        // rating points between gridlines
const LABEL_GAP = 18;    // closest two end labels may sit, in pixels

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function shortDate(iso) {
  return new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", {
    day: "numeric", month: "short", timeZone: "UTC",
  });
}

function signed(points) {
  const n = Math.round(points);
  if (n === 0) return "0";
  return n > 0 ? `+${n}` : `−${-n}`;
}

// The rating before the first match, then after each one: index = matches played.
const seriesOf = (club) => [club.start, ...club.matches.map((m) => m.rating)];

function describeMatch(club, played) {
  if (played === 0) return "Before the first match";
  const m = club.matches[played - 1];
  const verb = m.gf > m.ga ? "Beat" : m.gf === m.ga ? "Drew with" : "Lost to";
  const change = m.rating - seriesOf(club)[played - 1];
  return `${verb} ${m.opponent} ${m.gf}–${m.ga} ${m.venue === "H" ? "at home" : "away"}, ` +
    `${shortDate(m.date)} (${signed(change)})`;
}

function linePath(values, x, y) {
  return values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
}

// ---------- the chart ----------

// Every club as a faint line, with the picked clubs drawn on top in their colours.
// picks: [{ club, color }]; onPoint(matchesPlayed) fires as the reader moves along the chart.
function chart(clubs, onPoint) {
  const wrap = el("div", "elo-chart");
  const longest = Math.max(...clubs.map((c) => c.matches.length));
  const all = clubs.flatMap(seriesOf);
  const low = Math.floor((Math.min(...all) - 10) / TICK) * TICK;
  const high = Math.ceil((Math.max(...all) + 10) / TICK) * TICK;

  let picks = [];
  let at = longest;
  let place = null;   // moves the crosshair without redrawing the lines
  let xAt = null;     // pointer position -> matches played

  function draw() {
    const width = wrap.clientWidth;
    if (!width) return;
    const small = width < 520;
    const height = small ? 300 : 380;
    const box = { left: 40, right: small ? 48 : 116, top: 12, bottom: 44 };
    const x = (i) => box.left + (i / longest) * (width - box.left - box.right);
    const y = (v) => box.top + ((high - v) / (high - low)) * (height - box.top - box.bottom);
    xAt = (px) => Math.round(((px - box.left) / (width - box.left - box.right)) * longest);

    const root = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" });

    for (let v = low; v <= high; v += TICK) {
      root.append(
        svg("line", { class: "grid", x1: box.left, x2: width - box.right, y1: y(v), y2: y(v) }),
        svg("text", { class: "tick", x: box.left - 8, y: y(v) + 4, "text-anchor": "end" }, String(v)),
      );
    }
    const step = longest <= 10 ? 1 : longest <= 20 ? 2 : 5;
    for (let i = 0; i <= longest; i += step) {
      root.append(svg("text", { class: "tick", x: x(i), y: height - box.bottom + 20, "text-anchor": "middle" }, String(i)));
    }
    root.append(svg("text", {
      class: "tick", x: (box.left + width - box.right) / 2, y: height - 4, "text-anchor": "middle",
    }, "Matches played"));

    const picked = new Set(picks.map((p) => p.club));
    for (const club of clubs) {
      if (!picked.has(club)) root.append(svg("path", { class: "other", d: linePath(seriesOf(club), x, y) }));
    }

    const crosshair = svg("line", { class: "crosshair", y1: box.top, y2: height - box.bottom });
    root.append(crosshair);

    // the first pick is drawn last, so it stays on top
    const dots = [...picks].reverse().map(({ club, color }) => {
      root.append(svg("path", { class: "picked", d: linePath(seriesOf(club), x, y), stroke: color }));
      return { club, node: svg("circle", { class: "dot", r: 5, fill: color }) };
    });
    root.append(...dots.map((d) => d.node));

    // end labels: pushed apart evenly when the two clubs finish close together
    const labels = picks.map(({ club }) => ({ club, end: y(club.rating), at: y(club.rating) }));
    if (labels.length === 2) {
      const [upper, lower] = [...labels].sort((a, b) => a.end - b.end);
      const push = Math.max(0, LABEL_GAP - (lower.end - upper.end)) / 2;
      upper.at -= push;
      lower.at += push;
    }
    for (const label of labels) {
      root.append(svg("text", { class: "end-label", x: x(label.club.matches.length) + 10, y: label.at + 5 },
        small ? teamInfo(label.club.team).code : label.club.team));
    }

    place = () => {
      crosshair.setAttribute("x1", x(at));
      crosshair.setAttribute("x2", x(at));
      crosshair.toggleAttribute("hidden", at === longest);
      for (const { club, node } of dots) {
        const i = Math.min(at, club.matches.length);
        node.setAttribute("cx", x(i));
        node.setAttribute("cy", y(seriesOf(club)[i]));
      }
    };
    place();
    wrap.replaceChildren(root);
  }

  function moveTo(i) {
    const next = Math.min(longest, Math.max(0, i));
    if (next === at) return;
    at = next;
    place?.();
    wrap.setAttribute("aria-valuenow", at);
    onPoint(at);
  }

  const track = (event) => xAt && moveTo(xAt(event.clientX - wrap.getBoundingClientRect().left));
  wrap.addEventListener("pointermove", track);
  wrap.addEventListener("pointerdown", track);
  wrap.addEventListener("pointerleave", (event) => {
    if (event.pointerType === "mouse") moveTo(longest);   // a tap keeps its place
  });
  wrap.addEventListener("keydown", (event) => {
    const to = {
      ArrowLeft: at - 1, ArrowDown: at - 1, ArrowRight: at + 1, ArrowUp: at + 1, Home: 0, End: longest,
    }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    moveTo(to);
  });

  wrap.tabIndex = 0;
  wrap.setAttribute("role", "slider");
  wrap.setAttribute("aria-label", "Matches played");
  wrap.setAttribute("aria-valuemin", 0);
  wrap.setAttribute("aria-valuemax", longest);
  wrap.setAttribute("aria-valuenow", at);
  new ResizeObserver(draw).observe(wrap);

  return {
    node: wrap,
    longest,
    describe(text) { wrap.setAttribute("aria-valuetext", text); },
    show(next) { picks = next; draw(); },
  };
}

// ---------- the readout above the chart: legend and values in one ----------

function readout(picks, played) {
  const box = el("div", "elo-readout");
  for (const { club, color } of picks) {
    const i = Math.min(played, club.matches.length);
    const item = el("div", "elo-pick");
    const name = el("div", "elo-name");
    const key = el("i", "elo-key");
    key.style.background = color;
    name.append(key, el("span", "", club.team));
    const value = el("div", "elo-value");
    value.append(
      el("span", "num", String(Math.round(seriesOf(club)[i]))),
      el("span", "when", i === 0 ? "at the start" : `after ${i} match${i === 1 ? "" : "es"}`),
    );
    item.append(name, value, el("div", "elo-match", describeMatch(club, i)));
    box.append(item);
  }
  return box;
}

// ---------- the table: every club's numbers ----------

function sparkline(club, reach) {
  const width = 120;
  const height = 28;
  const values = seriesOf(club);
  const x = (i) => 3 + (i / Math.max(1, values.length - 1)) * (width - 6);
  const y = (v) => height / 2 - ((v - club.start) / reach) * (height / 2 - 3);
  const root = svg("svg", { class: "spark", width, height, viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" });
  root.append(
    svg("line", { class: "grid", x1: 0, x2: width, y1: height / 2, y2: height / 2 }),
    svg("path", { class: "spark-line", d: linePath(values, x, y) }),
    svg("circle", { class: "spark-dot", cx: x(values.length - 1), cy: y(club.rating), r: 3 }),
  );
  return root;
}

function changeCell(points) {
  const td = el("td", "elo-change", signed(points));
  const n = Math.round(points);
  if (n) td.dataset.dir = n > 0 ? "up" : "down";
  return td;
}

function ratingsTable(clubs, onPick) {
  const headRow = el("tr");
  for (const [label, cls] of [
    ["#", ""], ["Team", ""], ["Rating", ""], ["This season", "opt spark-cell"], ["Change", ""], [`Last ${RECENT}`, ""],
  ]) {
    headRow.append(el("th", cls, label));
  }
  const thead = el("thead");
  thead.append(headRow);

  // one shared scale, so a steeper sparkline always means a bigger change
  const reach = Math.max(1, ...clubs.flatMap((c) => seriesOf(c).map((v) => Math.abs(v - c.start))));
  const tbody = el("tbody");
  const rows = new Map();
  clubs.forEach((club, i) => {
    const info = teamInfo(club.team);
    const values = seriesOf(club);
    const tr = el("tr");
    const code = el("span", "code", info.code);
    code.style.background = info.color;
    code.style.color = textOn(info.color);
    code.setAttribute("aria-hidden", "true");
    const button = el("button", "club-pick");
    button.type = "button";
    button.title = `Show ${club.team} on the chart`;
    button.append(code, el("span", "club-name", club.team));
    button.addEventListener("click", () => onPick(club));
    const cell = el("td", "club");
    cell.append(button);
    const spark = el("td", "opt spark-cell");
    spark.append(sparkline(club, reach));
    tr.append(
      el("td", "pos", String(i + 1)),
      cell,
      el("td", "pts", String(Math.round(club.rating))),
      spark,
      changeCell(club.rating - club.start),
      changeCell(club.rating - values[Math.max(0, values.length - 1 - RECENT)]),
    );
    rows.set(club, { tr, button });
    tbody.append(tr);
  });

  const table = el("table", "league elo");
  table.append(thead, tbody);
  const wrap = el("div", "table-wrap");
  wrap.append(table);
  return {
    node: wrap,
    mark(picked) {
      for (const [club, { tr, button }] of rows) {
        const on = picked.includes(club);
        tr.classList.toggle("is-picked", on);
        button.setAttribute("aria-pressed", on);
      }
    },
  };
}

function picker(label, clubs, { none = false } = {}, onChange) {
  const wrap = el("label", "picker");
  wrap.append(el("span", "", label));
  const select = el("select");
  if (none) select.append(new Option("No one", ""));
  for (const name of clubs.map((c) => c.team).sort()) select.append(new Option(name, name));
  select.addEventListener("change", () => onChange(clubs.find((c) => c.team === select.value) ?? null));
  wrap.append(select);
  return { node: wrap, select };
}

export function render(container, data) {
  const { clubs } = data;
  const head = el("div", "view-head");
  const titles = el("div");
  titles.append(
    el("h1", "view-title", "Team ratings"),
    el("p", "view-sub", `How strong each club has looked through the season. Results up to ${shortDate(data.results_up_to)}.`),
  );
  head.append(titles);

  // the two strongest clubs to begin with
  let main = clubs[0];
  let rival = clubs[1] ?? null;
  let picks = [];
  let live = el("div");

  function showPoint(played) {
    const next = readout(picks, played);
    live.replaceWith(next);
    live = next;
    plot.describe(picks.map(({ club }) => {
      const i = Math.min(played, club.matches.length);
      return `${club.team} ${Math.round(seriesOf(club)[i])}: ${describeMatch(club, i)}`;
    }).join(". "));
  }

  const plot = chart(clubs, showPoint);
  const mainPicker = picker("Club", clubs, {}, (club) => choose(club, rival));
  const rivalPicker = picker("Compare with", clubs, { none: true }, (club) => choose(main, club));
  const table = ratingsTable(clubs, (club) => {
    choose(club, rival);
    // the lower rows sit well below the chart, so bring it back into view
    if (plot.node.getBoundingClientRect().top < 0) {
      const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
      controls.scrollIntoView({ behavior: calm ? "auto" : "smooth" });
    }
  });

  // picking the club already on the other side swaps the two
  function choose(nextMain, nextRival) {
    if (nextMain === nextRival) [nextMain, nextRival] = [rival ?? nextMain, main === nextMain ? null : main];
    main = nextMain;
    rival = nextRival;
    update();
  }

  function update() {
    const kits = rival ? kitColours(main.team, rival.team) : { home: teamInfo(main.team).color };
    picks = [{ club: main, color: lineColour(kits.home) }];
    if (rival) picks.push({ club: rival, color: lineColour(kits.away) });
    mainPicker.select.value = main.team;
    rivalPicker.select.value = rival?.team ?? "";
    plot.show(picks);
    table.mark(picks.map((p) => p.club));
    showPoint(plot.longest);
  }

  const controls = el("div", "elo-controls");
  controls.append(mainPicker.node, rivalPicker.node);
  container.append(
    head,
    controls,
    live,
    plot.node,
    table.node,
    el("p", "trust",
      "These are Elo ratings, one of the inputs to the match predictions. A club gains points for winning and loses them " +
      "for losing, and more when the result is a surprise. What one side gains, the other loses. Ratings carry over from " +
      `last season, and a club new to the data starts at ${NEW_TEAM}. The size of the win does not count. Change is since ` +
      `the season began and Last ${RECENT} covers the latest ${RECENT} matches. Pick a club in the table to put it on the ` +
      `chart, where the faint lines are the other clubs. ${formatUpdated(data.generated_at)}.`),
  );
  update();
}
