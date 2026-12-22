import { formatUpdated } from "../api.js";
import { kitColours, teamInfo } from "../teams.js";

const KEYS = ["home", "draw", "away"];
const CLOSE_CALL = 0.05;   // top two outcomes within 5 points: too close to call
let firstRender = true;    // the entrance animation plays once per page load

const pct = (x) => Math.round(x * 100);
const clarity = (m) => Math.max(...Object.values(m.probs));
const prefersReducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function utcDate(iso, options) {
  return new Date(iso).toLocaleDateString("en-GB", { ...options, timeZone: "UTC" });
}

function dayLong(iso) {
  return utcDate(iso, { weekday: "long", day: "numeric", month: "long" });
}

function dayShort(iso) {
  return utcDate(iso, { weekday: "short", day: "numeric", month: "short" });
}

function rangeLabel(first, last) {
  if (first === last) return dayLong(first);
  const sameMonth = first.slice(0, 7) === last.slice(0, 7);
  const left = utcDate(first, sameMonth
    ? { weekday: "long", day: "numeric" }
    : { weekday: "long", day: "numeric", month: "long" });
  return `${left} to ${dayLong(last)}`;
}

function verdict(m) {
  const ranked = KEYS.map((k) => [k, m.probs[k]]).sort((a, b) => b[1] - a[1]);
  if (ranked[0][1] - ranked[1][1] < CLOSE_CALL) {
    return { key: null, text: "Too close to call" };
  }
  const key = ranked[0][0];
  const text = key === "draw" ? "Leans towards a draw" : `Leans ${key === "home" ? m.home : m.away}`;
  return { key, text };
}

function teamName(name) {
  const box = el("div", "team", name);
  box.dataset.team = name;
  return box;
}

function ordinal(n) {
  const tens = n % 100;
  if (tens >= 11 && tens <= 13) return `${n}th`;
  return `${n}${{ 1: "st", 2: "nd", 3: "rd" }[n % 10] ?? "th"}`;
}

// ---------- league positions (from the Table tab's data) ----------

const TABLE_URL = "data/league_table.json";

// Returns a Map of team name to league position, or null if the table is unavailable.
async function loadPositions() {
  try {
    const response = await fetch(TABLE_URL);
    if (!response.ok) return null;
    const table = await response.json();
    return new Map((table.rows ?? []).map((r) => [r.team, r.pos]));
  } catch {
    return null;
  }
}

function attachPositions(rows, positions) {
  for (const row of rows) {
    for (const name of row.querySelectorAll(".team[data-team]")) {
      const pos = positions.get(name.dataset.team);
      if (!pos) continue;
      const tag = el("span", "table-pos", ordinal(pos));
      tag.setAttribute("aria-label", `, ${ordinal(pos)} in the table`);
      name.append(tag);
    }
  }
}

function figure(value) {
  const box = el("div", "fig");
  box.append(el("span", "num", String(pct(value))), el("span", "pc", "%"));
  return box;
}

// The bookmakers' view of the same match. Older data files have no market field.
function marketLine(m) {
  const box = el("div", "market");
  box.append(el("span", "lbl", "Bookmakers"));
  const names = { home: teamInfo(m.home).code, draw: "Draw", away: teamInfo(m.away).code };
  for (const key of KEYS) {
    const item = el("span", "tm");
    item.append(el("span", "", names[key]), el("b", "", `${pct(m.market[key])}%`));
    box.append(item);
  }
  return box;
}

function marketNote(matches) {
  const missing = matches.filter((m) => !m.market).length;
  let text = "Bookmakers shows the average pre-match odds as percentages, with the bookmakers' margin removed. " +
    "The model uses these odds as one of its inputs, so the two often agree.";
  if (missing > 0) {
    text += ` Odds were not published yet for ${missing} of these matches.`;
  }
  return el("p", "trust score-note", text);
}

function fixture(m, index) {
  const kit = kitColours(m.home, m.away);
  const v = verdict(m);

  const row = el("article", "fixture");
  row.style.setProperty("--row", index);
  row.style.setProperty("--home", kit.home);
  row.style.setProperty("--away", kit.away);
  row.style.setProperty("--hp", m.probs.home * 100);
  row.style.setProperty("--dp", m.probs.draw * 100);

  const home = el("div", "side home");
  home.append(teamName(m.home), figure(m.probs.home));

  const mid = el("div", "mid");
  mid.append(figure(m.probs.draw), el("small", "", "draw"));

  const away = el("div", "side away");
  away.append(teamName(m.away), figure(m.probs.away));

  const sides = el("div", "sides");
  sides.append(home, mid, away);

  const tape = el("div", "tape");
  tape.setAttribute("role", "img");
  tape.setAttribute(
    "aria-label",
    `${m.home} ${pct(m.probs.home)} percent, draw ${pct(m.probs.draw)} percent, ` +
    `${m.away} ${pct(m.probs.away)} percent. ${v.text}.`
  );
  for (const key of KEYS) {
    const seg = el("i", key === v.key ? "lean" : "");
    seg.dataset.key = key;
    seg.style.setProperty("--p", m.probs[key] * 100);
    tape.append(seg);
  }

  const meta = el("div", "meta");
  meta.append(el("span", "", v.text), el("span", "when", dayShort(m.date)));

  row.append(sides, tape, meta);
  if (m.market) row.append(marketLine(m));
  return row;
}

function groupByDay(entries) {
  const groups = new Map();
  for (const entry of entries) {
    if (!groups.has(entry.m.date)) groups.set(entry.m.date, []);
    groups.get(entry.m.date).push(entry);
  }
  return [...groups.entries()].sort((a, b) => a[0].localeCompare(b[0]));
}

// Moves the existing rows into the chosen layout (it never rebuilds them).
function drawList(list, entries, mode) {
  list.replaceChildren();

  if (mode === "day") {
    for (const [date, group] of groupByDay(entries)) {
      const section = el("section", "day");
      const head = el("div", "day-head");
      head.append(
        el("h2", "", dayLong(date)),
        el("span", "", group.length === 1 ? "1 match" : `${group.length} matches`),
      );
      section.append(head, ...group.map((entry) => entry.row));
      list.append(section);
    }
    return;
  }

  const flat = el("section", "fixtures-flat");
  const ordered = [...entries].sort((a, b) => clarity(b.m) - clarity(a.m));
  flat.append(...ordered.map((entry) => entry.row));
  list.append(flat);
}

// Gives every row a temporary name so the browser can glide each one to its new place.
function withSortTransition(rows, change) {
  if (!document.startViewTransition || prefersReducedMotion()) {
    change();
    return;
  }
  rows.forEach((row, i) => { row.style.viewTransitionName = `fx-${i}`; });
  const clear = () => rows.forEach((row) => { row.style.viewTransitionName = ""; });
  document.startViewTransition(change).finished.then(clear, clear);
}

// True once the day after the round's last match has started (UTC), i.e. every game is over.
function roundIsOver(lastDate, now = new Date()) {
  const dayAfter = new Date(`${lastDate}T00:00:00Z`);
  dayAfter.setUTCDate(dayAfter.getUTCDate() + 1);
  return now >= dayAfter;
}

function trustNote(data) {
  const model = data.model;
  let text = `${formatUpdated(data.generated_at)}.`;
  if (model?.test_matches) {
    text += ` On the latest ${model.test_matches} matches the model picked ${pct(model.accuracy)}% ` +
      `of results correctly, against ${pct(model.baseline_accuracy)}% for always choosing the most ` +
      `common result. Probability score (log loss, lower is better): ${model.log_loss} against ` +
      `${model.baseline_log_loss}.`;
  }
  return el("p", "trust", text);
}
// ---------- experimental score predictions (separate goal model) ----------

const SCORES_URL = "data/score_predictions.json";   // relative to the HTML page, like other fetches
const DASH = "\u2013";

const scoreKey = (m) => `${m.date}|${m.home}|${m.away}`;

// Returns a Map of scores by match, or null when the file is missing or belongs to another run.
async function loadScores(data) {
  try {
    const response = await fetch(SCORES_URL);
    if (!response.ok) return null;
    const scores = await response.json();
    if (!scores.predictions_generated_at || scores.predictions_generated_at !== data.generated_at) return null;
    return new Map((scores.matches ?? []).map((s) => [scoreKey(s), s]));
  } catch {
    return null;
  }
}

function scoreLine(m, s) {
  const box = el("div", "scores");

  const likely = el("div", "likely");
  likely.append(el("span", "lbl", "Likeliest scores"));
  for (const t of s.top_scores) {
    const item = el("span", "sc");
    item.append(el("b", "", `${t.home}${DASH}${t.away}`), el("span", "", `${pct(t.p)}%`));
    likely.append(item);
  }
  box.append(likely);

  if (s.expected_goals) {
    const xg = el("div", "xg");
    xg.append(el("span", "lbl", "Expected goals"));
    for (const [name, value] of [[m.home, s.expected_goals.home], [m.away, s.expected_goals.away]]) {
      const item = el("span", "tm");
      item.append(el("span", "", teamInfo(name).code), el("b", "", value.toFixed(1)));
      xg.append(item);
    }
    box.append(xg);
  }
  return box;
}

function attachScores(entries, scoreMap) {
  let added = 0;
  for (const { m, row } of entries) {
    const s = scoreMap.get(scoreKey(m));
    if (!s || !Array.isArray(s.top_scores) || s.top_scores.length === 0) continue;
    row.append(scoreLine(m, s));
    added += 1;
  }
  return added;
}

function scoreNote() {
  return el("p", "trust score-note",
    "Scores come from a separate goal model (Dixon-Coles), rescaled to agree with the percentages above. " +
    "They are experimental and have not been checked on live matches yet. " +
    "In back-tests, even the likeliest exact score happened in only about one match in ten.");
}
export function render(container, data) {
  const matches = data.matches ?? [];
  const dates = matches.map((m) => m.date).sort();

  const head = el("div", "view-head");
  const titles = el("div");
  titles.append(
    el("h1", "view-title", "Next matchweek"),
    el("p", "view-sub", dates.length ? rangeLabel(dates[0], dates[dates.length - 1]) : "Waiting for fixtures"),
  );
  head.append(titles);
  container.append(head);

  if (matches.length === 0) {
    container.append(
      el("div", "notice", data.message || "No fixtures yet. Predictions appear here once the next round is published."),
      trustNote(data),
    );
    return;
  }

  if (roundIsOver(dates[dates.length - 1])) {
    container.append(el("div", "notice",
      "This round has finished. Predictions for the next round have not been published yet, " +
      "so the matches below are the last ones the model predicted."));
  }

  const entries = matches.map((m, i) => ({ m, row: fixture(m, i) }));
  const rows = entries.map((entry) => entry.row);

  const list = el("div", "fixture-list");
  if (firstRender) list.classList.add("enter");

  let mode = "day";
  const options = [["day", "By day"], ["clarity", "Clearest first"]];

  const buttons = options.map(([value, label]) => {
    const button = el("button", "", label);
    button.type = "button";
    button.addEventListener("click", () => {
      if (mode === value) return;
      mode = value;
      syncPressed();
      list.classList.remove("enter");           // moving a row would replay its sweep
      withSortTransition(rows, () => drawList(list, entries, mode));
    });
    return button;
  });

  const syncPressed = () => {
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(options[i][0] === mode)));
  };
  syncPressed();

  const control = el("div", "seg-control");
  control.setAttribute("role", "group");
  control.setAttribute("aria-label", "Order of matches");
  control.append(...buttons);
  head.append(control);

  drawList(list, entries, mode);
  const trust = trustNote(data);
  container.append(list);
  if (matches.some((m) => m.market)) container.append(marketNote(matches));
  container.append(trust);
  firstRender = false;

  // league positions are extra context; show them if the table data loads
  loadPositions().then((positions) => {
    if (positions && list.isConnected) attachPositions(rows, positions);
  });

  // scores arrive later; if the user has already left this tab, `list` is detached and we stop
  loadScores(data).then((scoreMap) => {
    if (!scoreMap || !list.isConnected) return;
    if (attachScores(entries, scoreMap) === 0) return;
    container.insertBefore(scoreNote(), trust);
  });
}