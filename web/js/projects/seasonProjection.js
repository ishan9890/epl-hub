import { formatUpdated, loadJSON } from "../api.js";
import { teamInfo, textOn } from "../teams.js";

const INDEX_URL = "data/season_history/index.json";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function longDate(iso) {
  return new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", {
    day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
  });
}

function ordinal(n) {
  const tens = n % 100;
  if (tens >= 11 && tens <= 13) return `${n}th`;
  return `${n}${{ 1: "st", 2: "nd", 3: "rd" }[n % 10] ?? "th"}`;
}

// Chances as whole percentages, without claiming certainty the simulation cannot give.
function chance(p) {
  if (p === 0) return "–";
  if (p < 0.005) return "<1%";
  if (p > 0.995) return ">99%";
  return `${Math.round(p * 100)}%`;
}

function chanceCell(p, kind) {
  const td = el("td", `chance ${kind}`, chance(p));
  td.style.setProperty("--p", p);
  if (p === 0) td.classList.add("nil");
  return td;
}

// Twenty small cells, one per finishing position, shaded by how likely each is.
function finishStrip(row, zones) {
  const td = el("td", "strip-cell");
  const strip = el("span", "strip");
  const likely = row.position_probs
    .map((p, i) => [p, i + 1])
    .filter(([p]) => p >= 0.05)
    .map(([, pos]) => pos);
  const lo = Math.min(...likely);
  const hi = Math.max(...likely);
  const span = !likely.length ? "almost anywhere"
    : lo === hi ? ordinal(lo) : `between ${ordinal(lo)} and ${ordinal(hi)}`;
  strip.setAttribute("role", "img");
  strip.setAttribute("aria-label", `${row.team} most likely finishes ${span}`);
  row.position_probs.forEach((p, i) => {
    const cell = el("i");
    cell.style.setProperty("--p", Math.min(1, p * 2.5));
    const pos = i + 1;
    if (pos <= zones.top) cell.dataset.zone = "top";
    if (pos > row.position_probs.length - zones.relegated) cell.dataset.zone = "down";
    strip.append(cell);
  });
  td.append(strip);
  return td;
}

function changeCell(row, previous) {
  const td = el("td", "move");
  const before = previous?.get(row.team);
  if (before === undefined) {
    td.textContent = "";
    return td;
  }
  const diff = before - row.projected_pos;
  if (diff === 0) {
    td.textContent = "–";
    td.setAttribute("aria-label", "no change");
  } else {
    td.textContent = `${diff > 0 ? "▲" : "▼"}${Math.abs(diff)}`;
    td.dataset.dir = diff > 0 ? "up" : "down";
    td.setAttribute("aria-label", `${diff > 0 ? "up" : "down"} ${Math.abs(diff)} since the previous projection`);
  }
  return td;
}

function table(projection, previous) {
  const zones = projection.zones ?? { top: 5, relegated: 3 };
  const n = projection.rows.length;

  const headRow = el("tr");
  const heads = [
    ["#", ""], ["Team", ""], ["Now", "wide-only"], ["Exp. pts", ""], ["Likely finish", "opt strip-cell"],
    ["Title", ""], [`Top ${zones.top}`, ""], ["Down", ""], ["Move", "move"],
  ];
  for (const [label, cls] of heads) {
    const th = el("th", cls);
    if (label === `Top ${zones.top}`) th.title = "Chance of a Champions League place";
    if (label === "Exp. pts") {
      th.append(el("span", "wide-only", "Exp. "), "pts");   // just "pts" on phones
    } else {
      th.textContent = label;
    }
    headRow.append(th);
  }
  const thead = el("thead");
  thead.append(headRow);

  const tbody = el("tbody");
  for (const row of projection.rows) {
    const info = teamInfo(row.team);
    const tr = el("tr");
    if (row.projected_pos === zones.top + 1) tr.classList.add("top-line");
    if (row.projected_pos === n - zones.relegated + 1) tr.classList.add("drop-line");

    tr.append(el("td", "pos", String(row.projected_pos)));

    const club = el("td", "club");
    const code = el("span", "code", info.code);
    code.style.background = info.color;
    code.style.color = textOn(info.color);
    code.setAttribute("aria-hidden", "true");   // the full name is always in the accessible text
    club.append(code, el("span", "club-name", row.team));
    tr.append(club);

    tr.append(el("td", "wide-only", String(row.points)));

    const pts = el("td", "exp");
    pts.append(
      el("span", "exp-num", row.expected_points.toFixed(0)),
      el("span", "exp-range", `${row.points_range[0]}–${row.points_range[1]}`),
    );
    pts.setAttribute("aria-label",
      `${row.expected_points.toFixed(0)} points expected, likely between ${row.points_range[0]} and ${row.points_range[1]}`);
    tr.append(pts);

    const strip = finishStrip(row, zones);
    strip.classList.add("opt");
    tr.append(strip);

    tr.append(
      chanceCell(row.p_title, "title"),
      chanceCell(row.p_champions_league, "top"),
      chanceCell(row.p_relegation, "down"),
      changeCell(row, previous),
    );
    tbody.append(tr);
  }

  const t = el("table", "league season");
  t.append(thead, tbody);
  const wrap = el("div", "table-wrap");
  wrap.append(t);
  return wrap;
}

function subtitle(projection) {
  const total = projection.matches_played + projection.matches_remaining;
  return `Based on results up to ${longDate(projection.results_up_to)}: ` +
    `${projection.matches_played} of ${total} matches played, ${projection.matches_remaining} to go.`;
}

function picker(index, currentFile, onPick) {
  const wrap = el("label", "picker");
  wrap.append(el("span", "", "Projection from"));
  const select = el("select");
  index.projections.forEach((p, i) => {
    const option = el("option", "", `${longDate(p.results_up_to)}${i === 0 ? " (latest)" : ""}`);
    option.value = p.file;
    option.selected = p.file === currentFile;
    select.append(option);
  });
  select.addEventListener("change", () => onPick(select.value));
  wrap.append(select);
  return wrap;
}

function positionsOf(projection) {
  return projection ? new Map(projection.rows.map((r) => [r.team, r.projected_pos])) : null;
}

export function render(container, latest) {
  const head = el("div", "view-head");
  const titles = el("div");
  const sub = el("p", "view-sub", subtitle(latest));
  titles.append(el("h1", "view-title", "Final table forecast"), sub);
  const controls = el("div", "view-controls");
  head.append(titles, controls);

  const body = el("div");
  body.append(table(latest, null));

  const note = el("p", "trust",
    `Each club's chances come from playing the rest of the season ${latest.simulations.toLocaleString("en-GB")} ` +
    "times with the goal model behind the score predictions. Exp. pts is the average final total, with the " +
    "range that covers the middle 80% of outcomes underneath. " +
    `Top ${latest.zones?.top ?? 5} is the chance of a Champions League place. ` +
    "Likely finish shades each of the 20 positions by " +
    `how often the club ended there. Move compares with the previous week's projection. ` +
    `${formatUpdated(latest.generated_at)}.`);

  container.append(head, body, note);

  let index = null;
  let showing = null;

  async function show(file) {
    const at = index.projections.findIndex((p) => p.file === file);
    const prevEntry = index.projections[at + 1];
    try {
      const [projection, previous] = await Promise.all([
        at === 0 ? Promise.resolve(latest) : loadJSON(`data/${file}`),
        prevEntry ? loadJSON(`data/${prevEntry.file}`).catch(() => null) : Promise.resolve(null),
      ]);
      if (!body.isConnected) return;
      showing = file;
      sub.textContent = subtitle(projection);
      body.replaceChildren(table(projection, positionsOf(previous)));
    } catch (err) {
      console.error(err);
      body.replaceChildren(el("div", "notice", "That projection could not be loaded. Pick another week or try again later."));
    }
  }

  // the archive list arrives after the latest table is already on screen
  loadJSON(INDEX_URL)
    .then((loaded) => {
      if (!body.isConnected || !loaded.projections?.length) return;
      index = loaded;
      showing = index.projections[0].file;
      if (index.projections.length > 1) {
        controls.append(picker(index, showing, show));
        show(showing);   // adds the Move column for the latest week
      } else {
        controls.append(el("p", "picker-note", "Earlier weeks will appear here after each weekly update."));
      }
    })
    .catch((err) => console.error(err));
}
